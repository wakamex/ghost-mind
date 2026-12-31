//! Persistent local per-system spatial atlas (remembered verified shades, star positions,
//! kill zones, hazard zones, and landing lighting).
//!
//! Stored purely in local user configuration (never committed to public mission repositories).
//! Feeds directly into `ghost_world::safety_filter::WorldState` so cross-run escape and routing
//! decisions remember proven safe shade cover and avoid recorded kill/hazard zones.

use crate::safety_filter::{PLAYER_KILL_ZONE_RADIUS_M, WorldState, point_in_hazard_zone, point_in_kill_zone};
use crate::shapes::{Vec3, norm, sub};
use crate::thermal::{is_sunlight, star_external_temp_k};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::path::Path;

/// Current on-disk JSON schema version for `Atlas`.
pub const ATLAS_SCHEMA_VERSION: u32 = 1;
/// Deduplication radius (m) when merging newly verified shade points into a system atlas.
pub const SHADE_DEDUP_RADIUS_M: f64 = 500.0;
/// Default hazard radius (m) around a recorded gun tower or high-danger field.
pub const DEFAULT_HAZARD_RADIUS_M: f64 = 250_000.0;

/// A verified solar shadow parking point observed in live play.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AtlasShade {
    pub point: Vec3,
    #[serde(default)]
    pub occluder_ball_id: String,
    #[serde(default)]
    pub occluder_type_name: String,
    pub external_k: f64,
    pub verified_ms: u64,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub notes: String,
}

/// A recorded kill zone (hostile camp) or hazard zone (gun tower / field).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AtlasZone {
    pub label: String,
    pub position: Vec3,
    pub radius_m: f64,
    pub recorded_ms: u64,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub notes: String,
}

/// A recorded Cast, Slingshot, or Stargate arrival point and its observed lighting.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AtlasLanding {
    pub label: String,
    pub position: Vec3,
    pub sunlit: bool,
    pub external_k: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nearest_shade: Option<Vec3>,
    pub recorded_ms: u64,
}

/// A remembered Stargate link from one solar system to a neighbor (learned automatically on jump).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AtlasGate {
    pub to_system_id: u64,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub to_system_name: String,
    #[serde(default)]
    pub recorded_ms: u64,
}

/// A static system landmark (sun, planet, moon, lagrange, gate, station, dock, watcher, rift)
/// loaded from a shared `landmarks.json` table or observed in live space.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AtlasLandmark {
    pub kind: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub name: String,
    pub position: Vec3,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub to_system_id: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub to_system_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub radius_m: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frostline_m: Option<f64>,
    /// Per-sun frostline (m) on `"sun"` landmarks in multi-sun systems (distance where this sun
    /// alone warms a ship to 150 K). Kept separate from `frostline_m` so older builds ignore it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sun_frostline_m: Option<f64>,
}

/// Per-system entry inside a shared `landmarks.json` file.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SystemLandmarksEntry {
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frostline_m: Option<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub landmarks: Vec<AtlasLandmark>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shades: Vec<AtlasShade>,
}

/// Optional top-level Stargate link entry inside `landmarks.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TopLevelGateEntry {
    pub from_system_id: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub from_system_name: Option<String>,
    pub to_system_id: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub to_system_name: Option<String>,
}

/// Optional top-level landmark entry inside `landmarks.json` carrying its own `solar_system_id`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TopLevelLandmarkEntry {
    pub solar_system_id: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_name: Option<String>,
    pub kind: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub name: String,
    pub position: Vec3,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub to_system_id: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub to_system_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub radius_m: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frostline_m: Option<f64>,
    /// Per-sun frostline (m) on `"sun"` landmarks in multi-sun systems (distance where this sun
    /// alone warms a ship to 150 K). Kept separate from `frostline_m` so older builds ignore it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sun_frostline_m: Option<f64>,
}

/// Shared static landmark table (`landmarks.json`) placed beside `overlay.toml` or `atlas.json`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct LandmarksTable {
    #[serde(default)]
    pub schema_version: u32,
    #[serde(default)]
    pub updated_ms: u64,
    #[serde(default)]
    pub systems: BTreeMap<u64, SystemLandmarksEntry>,
    #[serde(default)]
    pub gates: Vec<TopLevelGateEntry>,
    #[serde(default)]
    pub landmarks: Vec<TopLevelLandmarkEntry>,
}

impl LandmarksTable {
    /// Loads `landmarks.json` from `path`, returning `Ok(None)` when the file is absent.
    pub fn load(path: &Path) -> Result<Option<Self>> {
        if !path.exists() {
            return Ok(None);
        }
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("reading landmarks table {}", path.display()))?;
        let table: Self = serde_json::from_str(&text)
            .with_context(|| format!("parsing landmarks table {}", path.display()))?;
        Ok(Some(table))
    }
}

fn canonical_landmark_kind(raw: &str) -> &'static str {
    match raw.trim().to_ascii_lowercase().as_str() {
        "sun" | "star" => "sun",
        "planet" => "planet",
        "moon" => "moon",
        "lagrange" | "lagrange point" | "l-point" => "lagrange",
        "gate" | "stargate" => "gate",
        "station" | "supply station" => "station",
        "dock" | "fueling dock" | "supply dock" | "access dock" => "dock",
        "watcher" => "watcher",
        "rift" | "crude rift" | "crude matter rift" => "rift",
        _ => "",
    }
}

fn normalize_landmark_gate_label(raw: &str) -> String {
    let lower = raw.trim().to_ascii_lowercase();
    if let Some(rest) = lower.strip_prefix("stargate (")
        && let Some(inner) = rest.strip_suffix(')')
    {
        return inner.trim().to_owned();
    }
    lower
}

/// Two wrecks this near to each other have stood at the same place.
const SAME_PLACE_M: f64 = 1_000.0;
/// What a ship can see of wrecks from one place is one field. The widest seen was 1,400 km long, and others are millions
/// of km away.
pub const FIELD_M: f64 = 2_000_000.0;

/// A field of wrecks. About once an hour the game takes them all away and puts out new ones, at some of the same places.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct WreckField {
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub name: String,
    /// Every place where a wreck has been seen.
    pub places: Vec<Vec3>,
    /// How many wrecks were seen there in all, after so many `exchanges`. One that may have been counts for its chance.
    pub wrecks: f64,
    pub exchanges: f64,
    /// When a ship last came to loot them all (Unix ms).
    #[serde(default)]
    pub emptied_ms: u64,
}

impl WreckField {
    /// Whether `point` is in the field.
    pub fn is_at(&self, point: Vec3) -> bool {
        self.places.iter().any(|&place| norm(sub(place, point)) <= FIELD_M)
    }

    /// How many wrecks an exchange puts out here.
    pub fn wrecks_per_exchange(&self) -> f64 {
        self.wrecks / self.exchanges.max(1.0)
    }

    /// Adds what a ship has seen itself to what `self` tells, which counts no more than one visit.
    pub fn count_with(&mut self, own: &Self) {
        self.wrecks = self.wrecks_per_exchange() + own.wrecks;
        self.exchanges = self.exchanges.min(1.0) + own.exchanges;
        self.emptied_ms = self.emptied_ms.max(own.emptied_ms);
        self.add_places(&own.places);
    }

    fn add_places(&mut self, places: &[Vec3]) {
        for &place in places {
            if self.places.iter().all(|&known| norm(sub(known, place)) > SAME_PLACE_M) {
                self.places.push(place);
            }
        }
    }
}

/// A visit of the ship to a field of wrecks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WreckVisit {
    pub at: Vec3,
    /// When it looked for them (Unix ms).
    pub at_ms: u64,
    /// Where those stood that it could loot, unless it has not looked.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wrecks: Option<Vec<Vec3>>,
}

/// How far apart two looks have to be that tell how strong the sunlight is.
const LIT_LOOKS_APART_M: f64 = 1_000.0;

/// The temperature at `pos` in the light of `suns` (`(star_pos, frostline_m)` pairs).
fn sunlight_k_for_suns(pos: Vec3, suns: &[(Vec3, f64)]) -> f64 {
    let light: Vec<(f64, f64, f64)> = suns
        .iter()
        .map(|&(sun, fl)| (fl, norm(sub(pos, sun)), f64::INFINITY))
        .collect();
    star_external_temp_k(&light)
}

/// The temperature at `pos` in the light of `suns`, each of which warms a ship to 150 K at `frostline_m`.
fn sunlight_k(frostline_m: f64, pos: Vec3, suns: &[Vec3]) -> f64 {
    let light = suns.iter().map(|&sun| (frostline_m, norm(sub(pos, sun)), f64::INFINITY));
    star_external_temp_k(&light.collect::<Vec<_>>())
}

/// Persistent spatial knowledge recorded inside one solar system.
#[derive(Debug, Default, Clone, PartialEq, Serialize, Deserialize)]
pub struct SystemAtlas {
    pub solar_system_id: u64,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub system_name: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stars: Vec<Vec3>,
    /// How far from each of its stars their light warms a ship to 150 K, by the last measurement.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frostline_m: Option<f64>,
    /// A look in the light that waits for a second one to tell the same: where, and the `frostline_m` it gave.
    #[serde(skip)]
    lit_look: Option<(Vec3, f64)>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shades: Vec<AtlasShade>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub kill_zones: Vec<AtlasZone>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub hazard_zones: Vec<AtlasZone>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub landings: Vec<AtlasLanding>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub gates: Vec<AtlasGate>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub landmarks: Vec<AtlasLandmark>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub wreck_fields: Vec<WreckField>,
    #[serde(default)]
    pub updated_ms: u64,
}

impl SystemAtlas {
    /// Returns `(position, radius_m)` tuples for `WorldState::kill_zones`.
    pub fn kill_zone_tuples(&self) -> Vec<(Vec3, f64)> {
        self.kill_zones
            .iter()
            .map(|z| {
                let r = if z.radius_m.is_finite() && z.radius_m > 0.0 {
                    z.radius_m
                } else {
                    PLAYER_KILL_ZONE_RADIUS_M
                };
                (z.position, r)
            })
            .collect()
    }

    /// Returns `(position, radius_m)` tuples for `WorldState::hazard_zones`.
    pub fn hazard_zone_tuples(&self) -> Vec<(Vec3, f64)> {
        self.hazard_zones
            .iter()
            .map(|z| (z.position, z.radius_m))
            .collect()
    }

    /// Returns all remembered shade points that do not fall inside a recorded kill or hazard zone.
    pub fn safe_shades(&self) -> Vec<Vec3> {
        let kz = self.kill_zone_tuples();
        let hz = self.hazard_zone_tuples();
        self.shades
            .iter()
            .map(|s| s.point)
            .filter(|&pt| !point_in_kill_zone(pt, &kz) && !point_in_hazard_zone(pt, &hz))
            .collect()
    }

    /// Returns `(star_pos, frostline_m)` for every star in this system when sunlight is fully
    /// calibrated:
    /// - Single-sun systems use that sun's `sun_frostline_m` if present, else `self.frostline_m`.
    /// - Multi-sun systems (2+ suns) require every sun to have its own positive finite
    ///   `sun_frostline_m` landmark value (failing closed with `None` if any sun is missing one).
    pub fn calibrated_suns(&self) -> Option<Vec<(Vec3, f64)>> {
        let mut unique_stars: Vec<Vec3> = Vec::new();
        for &s in &self.stars {
            if s.iter().all(|c| c.is_finite())
                && !unique_stars.iter().any(|&u| norm(sub(u, s)) <= 1_000.0)
            {
                unique_stars.push(s);
            }
        }
        for lm in &self.landmarks {
            if canonical_landmark_kind(&lm.kind) == "sun"
                && lm.position.iter().all(|c| c.is_finite())
                && !unique_stars
                    .iter()
                    .any(|&u| norm(sub(u, lm.position)) <= 1_000.0)
            {
                unique_stars.push(lm.position);
            }
        }
        if unique_stars.is_empty() {
            return None;
        }
        let find_sun_fl = |pos: Vec3| -> Option<f64> {
            self.landmarks
                .iter()
                .filter(|lm| canonical_landmark_kind(&lm.kind) == "sun")
                .find(|lm| norm(sub(lm.position, pos)) <= 1_000.0)
                .and_then(|lm| lm.sun_frostline_m)
                .filter(|f| f.is_finite() && *f > 0.0)
        };
        if unique_stars.len() == 1 {
            let pos = unique_stars[0];
            let fl = find_sun_fl(pos)
                .or_else(|| self.frostline_m.filter(|f| f.is_finite() && *f > 0.0))?;
            return Some(vec![(pos, fl)]);
        }
        let mut pairs = Vec::with_capacity(unique_stars.len());
        for pos in unique_stars {
            let fl = find_sun_fl(pos)?;
            pairs.push((pos, fl));
        }
        Some(pairs)
    }

    /// True when every sun in this system has a calibrated frostline (1 sun with `frostline_m` or
    /// `sun_frostline_m`, or N >= 2 suns each with `sun_frostline_m`).
    pub fn has_calibrated_sunlight(&self) -> bool {
        self.calibrated_suns().is_some()
    }

    /// Predicts sunlit external temperature (K) at `pos` from this system's calibrated
    /// star frostline(s) via `star_external_temp_k`.
    pub fn predicted_sunlit_k(&self, pos: Vec3) -> Option<f64> {
        let suns = self.calibrated_suns()?;
        Some(sunlight_k_for_suns(pos, &suns))
    }

    /// Merges observed star positions for this system.
    pub fn record_stars(&mut self, stars: &[Vec3], now_ms: u64) {
        if stars.is_empty() {
            return;
        }
        self.stars = stars.to_vec();
        self.updated_ms = self.updated_ms.max(now_ms);
    }

    /// Learns from the temperature outside the ship how strong the sunlight is in a single-sun
    /// system. Skips multi-sun systems because one scalar frostline cannot represent multiple
    /// distinct suns or partial shading of one sun.
    pub fn record_sunlight(&mut self, ws: &WorldState) {
        if !is_sunlight(ws.external_k) || crate::thermal::is_post_landing_sentinel_temp(ws.external_k) {
            return;
        }
        let suns = ws.effective_suns();
        if suns.len() != 1 || self.stars.len() > 1 {
            return;
        }
        let guess_m = 1e12;
        let guess_k = sunlight_k(guess_m, ws.pos, &suns);
        let frostline_m = guess_m * (ws.external_k / guess_k).powi(2);
        match self.lit_look {
            Some((there, told_m)) if (frostline_m / told_m - 1.0).abs() < 0.05 => {
                if norm(sub(ws.pos, there)) > LIT_LOOKS_APART_M {
                    self.frostline_m = Some(frostline_m);
                }
            }
            _ => self.lit_look = Some((ws.pos, frostline_m)),
        }
    }

    /// Records a verified shade point, updating an existing entry within `SHADE_DEDUP_RADIUS_M`
    /// rather than creating duplicate nearby records.
    pub fn record_verified_shade(&mut self, shade: AtlasShade) {
        self.updated_ms = self.updated_ms.max(shade.verified_ms);
        if let Some(existing) = self
            .shades
            .iter_mut()
            .find(|s| norm(sub(s.point, shade.point)) <= SHADE_DEDUP_RADIUS_M)
        {
            if shade.verified_ms >= existing.verified_ms {
                *existing = shade;
            }
            return;
        }
        self.shades.push(shade);
    }

    /// Forgets the shades in which the ship of `ws` found none. Returns whether there were any.
    pub fn forget_shades(&mut self, ws: &WorldState) -> bool {
        let before = self.shades.len();
        self.shades.retain(|shade| !ws.gives_no_shade(shade.point));
        self.shades.len() < before
    }

    /// Records a kill zone (hostile camp), deduplicating entries within 2 km.
    pub fn record_kill_zone(&mut self, mut zone: AtlasZone) {
        if !zone.radius_m.is_finite() || zone.radius_m <= 0.0 {
            zone.radius_m = PLAYER_KILL_ZONE_RADIUS_M;
        }
        self.updated_ms = self.updated_ms.max(zone.recorded_ms);
        if let Some(existing) = self
            .kill_zones
            .iter_mut()
            .find(|z| norm(sub(z.position, zone.position)) <= 2_000.0)
        {
            *existing = zone;
            return;
        }
        self.kill_zones.push(zone);
    }

    /// Records a hazard zone (gun tower or hazardous field), deduplicating entries within 2 km.
    pub fn record_hazard_zone(&mut self, mut zone: AtlasZone) {
        if !zone.radius_m.is_finite() || zone.radius_m <= 0.0 {
            zone.radius_m = DEFAULT_HAZARD_RADIUS_M;
        }
        self.updated_ms = self.updated_ms.max(zone.recorded_ms);
        if let Some(existing) = self
            .hazard_zones
            .iter_mut()
            .find(|z| norm(sub(z.position, zone.position)) <= 2_000.0)
        {
            *existing = zone;
            return;
        }
        self.hazard_zones.push(zone);
    }

    /// Records a landing observation (sunlit or shaded arrival point).
    pub fn record_landing(&mut self, landing: AtlasLanding) {
        self.updated_ms = self.updated_ms.max(landing.recorded_ms);
        if let Some(existing) = self
            .landings
            .iter_mut()
            .find(|l| norm(sub(l.position, landing.position)) <= 5_000.0)
        {
            *existing = landing;
            return;
        }
        self.landings.push(landing);
    }

    /// Records a visit to a field of wrecks. `renewed` tells the chance that the game had put out new ones by then in a
    /// field that was emptied at a time (Unix ms). Of two visits after the same exchange the second only tells of the
    /// wrecks that the first has not seen. One that is recorded already changes nothing.
    pub fn record_wrecks(&mut self, visit: &WreckVisit, renewed: impl Fn(u64) -> f64) {
        let seen = visit.wrecks.as_deref().unwrap_or_default();
        let is_there = |field: &WreckField| field.is_at(visit.at) || seen.iter().any(|&at| field.is_at(at));
        let field = match self.wreck_fields.iter_mut().find(|field| is_there(field)) {
            Some(field) if visit.at_ms <= field.emptied_ms => return,
            Some(field) => field,
            None if seen.is_empty() => return,
            None => {
                self.wreck_fields.push(WreckField::default());
                self.wreck_fields.last_mut().expect("just added")
            }
        };
        if visit.wrecks.is_some() {
            field.exchanges += renewed(field.emptied_ms);
        }
        field.wrecks += seen.len() as f64;
        field.add_places(seen);
        field.emptied_ms = visit.at_ms;
        self.updated_ms = self.updated_ms.max(visit.at_ms);
    }

    /// Records an observed outgoing Stargate neighbor, deduplicating by `to_system_id`.
    pub fn record_gate(&mut self, gate: AtlasGate) {
        if gate.to_system_id == 0 || gate.to_system_id == self.solar_system_id {
            return;
        }
        self.updated_ms = self.updated_ms.max(gate.recorded_ms);
        if let Some(existing) = self
            .gates
            .iter_mut()
            .find(|g| g.to_system_id == gate.to_system_id)
        {
            if !gate.to_system_name.is_empty() {
                existing.to_system_name = gate.to_system_name;
            }
            existing.recorded_ms = existing.recorded_ms.max(gate.recorded_ms);
            return;
        }
        self.gates.push(gate);
    }

    /// Records a static landmark, deduplicating entries of the same canonical kind within 1 km
    /// (or matching name and kind).
    pub fn record_landmark(&mut self, landmark: AtlasLandmark) {
        if !landmark.position.iter().all(|c| c.is_finite()) {
            return;
        }
        let kind = canonical_landmark_kind(&landmark.kind);
        let matches = |existing: &AtlasLandmark| {
            let same_kind = if !kind.is_empty() {
                canonical_landmark_kind(&existing.kind) == kind
            } else {
                existing.kind.eq_ignore_ascii_case(&landmark.kind)
            };
            if !same_kind {
                return false;
            }
            let near = norm(sub(existing.position, landmark.position)) <= 1_000.0;
            let same_name = !landmark.name.trim().is_empty()
                && existing.name.trim().eq_ignore_ascii_case(landmark.name.trim());
            near || same_name
        };
        if let Some(existing) = self.landmarks.iter_mut().find(|e| matches(e)) {
            let prev_frostline = existing.frostline_m;
            let prev_sun_frostline = existing.sun_frostline_m;
            *existing = landmark;
            if existing.frostline_m.is_none() {
                existing.frostline_m = prev_frostline;
            }
            if existing.sun_frostline_m.is_none() {
                existing.sun_frostline_m = prev_sun_frostline;
            }
            return;
        }
        self.landmarks.push(landmark);
    }

    /// Finds a recorded landmark matching `query` (case-insensitive name, normalized gate target
    /// name such as `"Stargate (SYS)"` / `"SYS"`, or kind), optionally restricted to `kind_filter`.
    pub fn find_landmark(&self, query: &str, kind_filter: Option<&str>) -> Option<&AtlasLandmark> {
        let q = query.trim();
        if q.is_empty() {
            return None;
        }
        let q_gate = normalize_landmark_gate_label(q);
        let filter_canon = kind_filter.map(|k| {
            let c = canonical_landmark_kind(k);
            if c.is_empty() { k.trim().to_ascii_lowercase() } else { c.to_owned() }
        });
        let kind_ok = |lm: &AtlasLandmark| match &filter_canon {
            None => true,
            Some(want) => {
                let c = canonical_landmark_kind(&lm.kind);
                if c.is_empty() {
                    lm.kind.trim().eq_ignore_ascii_case(want)
                } else {
                    c == want
                }
            }
        };

        // Prefer exact name or normalized gate destination match first.
        if let Some(hit) = self.landmarks.iter().find(|lm| {
            kind_ok(lm)
                && (lm.name.trim().eq_ignore_ascii_case(q)
                    || (!lm.name.trim().is_empty()
                        && normalize_landmark_gate_label(&lm.name) == q_gate)
                    || lm
                        .to_system_name
                        .as_deref()
                        .is_some_and(|n| n.trim().eq_ignore_ascii_case(&q_gate)))
        }) {
            return Some(hit);
        }

        // Fall back to matching the landmark kind (for example "Supply Station" -> kind "station").
        let q_kind = canonical_landmark_kind(q);
        if !q_kind.is_empty()
            && let Some(hit) = self
                .landmarks
                .iter()
                .find(|lm| kind_ok(lm) && canonical_landmark_kind(&lm.kind) == q_kind)
        {
            return Some(hit);
        }

        // Substring name fallback when unique or unambiguous (for example "Lagrange" or "Ossuary").
        let q_low = q.to_ascii_lowercase();
        self.landmarks
            .iter()
            .find(|lm| kind_ok(lm) && lm.name.to_ascii_lowercase().contains(&q_low))
    }
}

/// Top-level multi-system local Atlas persisted to user config JSON.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Atlas {
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    #[serde(default)]
    pub systems: BTreeMap<u64, SystemAtlas>,
}

fn default_schema_version() -> u32 {
    ATLAS_SCHEMA_VERSION
}

impl Default for Atlas {
    fn default() -> Self {
        Self {
            schema_version: ATLAS_SCHEMA_VERSION,
            systems: BTreeMap::new(),
        }
    }
}

impl Atlas {
    /// Loads an `Atlas` from JSON at `path`, returning an empty `Atlas` if the file does not exist.
    pub fn load(path: &Path) -> Result<Self> {
        if !path.exists() {
            return Ok(Self::default());
        }
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("reading local atlas {}", path.display()))?;
        let atlas: Self = serde_json::from_str(&text)
            .with_context(|| format!("parsing local atlas {}", path.display()))?;
        Ok(atlas)
    }

    /// Atomically writes this `Atlas` as pretty JSON to `path` (temp file + rename).
    pub fn save(&self, path: &Path) -> Result<()> {
        let text = serde_json::to_string_pretty(self).context("serializing local atlas")?;
        crate::atomic_write_file(path, text.as_bytes())
            .with_context(|| format!("writing local atlas {}", path.display()))?;
        Ok(())
    }

    pub fn system(&self, solar_system_id: u64) -> Option<&SystemAtlas> {
        self.systems.get(&solar_system_id)
    }

    pub fn system_mut(&mut self, solar_system_id: u64) -> &mut SystemAtlas {
        self.systems
            .entry(solar_system_id)
            .or_insert_with(|| SystemAtlas {
                solar_system_id,
                ..SystemAtlas::default()
            })
    }

    /// Resolves a solar system ID by case-insensitive system name across recorded systems and gate links.
    pub fn system_id_by_name(&self, name: &str) -> Option<u64> {
        let want = name.trim();
        if want.is_empty() {
            return None;
        }
        if let Some((&id, _)) = self
            .systems
            .iter()
            .find(|(_, sys)| sys.system_name.trim().eq_ignore_ascii_case(want))
        {
            return Some(id);
        }
        for sys in self.systems.values() {
            if let Some(gate) = sys
                .gates
                .iter()
                .find(|g| g.to_system_name.trim().eq_ignore_ascii_case(want))
            {
                return Some(gate.to_system_id);
            }
        }
        None
    }

    /// Finds a recorded landmark in `solar_system_id` matching `query` and optional `kind_filter`.
    pub fn find_landmark(
        &self,
        solar_system_id: u64,
        query: &str,
        kind_filter: Option<&str>,
    ) -> Option<&AtlasLandmark> {
        self.system(solar_system_id)?.find_landmark(query, kind_filter)
    }

    /// Merges a shared `LandmarksTable` (`landmarks.json`) into this `Atlas` idempotently.
    /// Populates system names (when unset), stars (preserving existing live-observed stars first),
    /// bidirectional Stargate edges for `shortest_gate_route`, watcher hazard zones, and static
    /// landmarks for nav/cast/resolve fallback.
    pub fn merge_landmarks(&mut self, table: &LandmarksTable) {
        let mut names_to_ids: HashMap<String, u64> = HashMap::new();
        for (&id, sys) in &self.systems {
            if !sys.system_name.trim().is_empty() {
                names_to_ids.insert(sys.system_name.trim().to_ascii_lowercase(), id);
            }
        }
        for (&id, entry) in &table.systems {
            if !entry.name.trim().is_empty() {
                names_to_ids.insert(entry.name.trim().to_ascii_lowercase(), id);
            }
        }
        for lm in &table.landmarks {
            if let Some(name) = lm.system_name.as_deref().filter(|s| !s.trim().is_empty()) {
                names_to_ids.insert(name.trim().to_ascii_lowercase(), lm.solar_system_id);
            }
        }

        let mut gate_links: Vec<(u64, Option<String>, u64, Option<String>)> = Vec::new();
        let mut apply_landmark =
            |atlas: &mut Atlas, sys_id: u64, sys_name: Option<&str>, lm: &AtlasLandmark| {
                if sys_id == 0 {
                    return;
                }
                let sys = atlas.system_mut(sys_id);
                if sys.system_name.is_empty()
                    && let Some(name) = sys_name.filter(|s| !s.trim().is_empty())
                {
                    sys.system_name = name.trim().to_owned();
                }
                sys.record_landmark(lm.clone());
                match canonical_landmark_kind(&lm.kind) {
                    "sun" => {
                        if lm.position.iter().all(|c| c.is_finite())
                            && !sys.stars.iter().any(|&s| norm(sub(s, lm.position)) <= 1_000.0)
                        {
                            sys.stars.push(lm.position);
                        }
                        if sys.stars.len() <= 1
                            && let Some(f) = lm.frostline_m.filter(|f| f.is_finite() && *f > 0.0)
                        {
                            sys.frostline_m = Some(f);
                        }
                    }
                    "gate" => {
                        let inferred_name = lm
                            .to_system_name
                            .as_deref()
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(str::to_owned)
                            .or_else(|| {
                                let label = normalize_landmark_gate_label(&lm.name);
                                (!label.is_empty()).then_some(label)
                            });
                        let to_id = lm.to_system_id.or_else(|| {
                            inferred_name
                                .as_deref()
                                .and_then(|n| names_to_ids.get(&n.to_ascii_lowercase()).copied())
                        });
                        if let Some(to_id) = to_id.filter(|&id| id != 0 && id != sys_id) {
                            gate_links.push((
                                sys_id,
                                sys_name.map(str::to_owned),
                                to_id,
                                inferred_name,
                            ));
                        }
                    }
                    "watcher" => {
                        sys.record_hazard_zone(AtlasZone {
                            label: if lm.name.trim().is_empty() {
                                "Watcher".to_owned()
                            } else {
                                lm.name.clone()
                            },
                            position: lm.position,
                            radius_m: lm.radius_m.unwrap_or(DEFAULT_HAZARD_RADIUS_M),
                            recorded_ms: table.updated_ms,
                            notes: "landmarks.json".to_owned(),
                        });
                    }
                    _ => {}
                }
            };

        for (&sys_id, entry) in &table.systems {
            let sys_name = (!entry.name.trim().is_empty()).then_some(entry.name.as_str());
            if sys_id != 0 {
                let sys = self.system_mut(sys_id);
                if sys.system_name.is_empty()
                    && let Some(name) = sys_name
                {
                    sys.system_name = name.trim().to_owned();
                }
                let entry_sun_count = entry
                    .landmarks
                    .iter()
                    .filter(|lm| canonical_landmark_kind(&lm.kind) == "sun")
                    .count();
                if entry_sun_count <= 1
                    && sys.stars.len() <= 1
                    && let Some(f) = entry.frostline_m.filter(|f| f.is_finite() && *f > 0.0)
                {
                    sys.frostline_m = Some(f);
                }
                for shade in &entry.shades {
                    if !shade.point.iter().all(|c| c.is_finite()) {
                        continue;
                    }
                    let invalidated_locally = sys.landings.iter().any(|l| {
                        l.sunlit
                            && l.recorded_ms > shade.verified_ms
                            && norm(sub(l.position, shade.point)) <= SHADE_DEDUP_RADIUS_M
                    });
                    if !invalidated_locally {
                        sys.record_verified_shade(shade.clone());
                    }
                }
            }
            for lm in &entry.landmarks {
                apply_landmark(self, sys_id, sys_name, lm);
            }
        }

        for top in &table.landmarks {
            let lm = AtlasLandmark {
                kind: top.kind.clone(),
                name: top.name.clone(),
                position: top.position,
                to_system_id: top.to_system_id,
                to_system_name: top.to_system_name.clone(),
                radius_m: top.radius_m,
                frostline_m: top.frostline_m,
                sun_frostline_m: top.sun_frostline_m,
            };
            apply_landmark(self, top.solar_system_id, top.system_name.as_deref(), &lm);
        }

        for (from_id, from_name, to_id, to_name) in gate_links {
            self.record_gate_link(
                from_id,
                from_name.as_deref(),
                to_id,
                to_name.as_deref(),
                table.updated_ms,
            );
        }

        for gate in &table.gates {
            self.record_gate_link(
                gate.from_system_id,
                gate.from_system_name.as_deref(),
                gate.to_system_id,
                gate.to_system_name.as_deref(),
                table.updated_ms,
            );
        }
    }

    /// Records a bidirectional Stargate edge between `from_id` and `to_id` learned on jump.
    pub fn record_gate_link(
        &mut self,
        from_id: u64,
        from_name: Option<&str>,
        to_id: u64,
        to_name: Option<&str>,
        now_ms: u64,
    ) {
        if from_id == 0 || to_id == 0 || from_id == to_id {
            return;
        }
        let f_name = from_name
            .filter(|s| !s.trim().is_empty())
            .map(str::to_owned)
            .or_else(|| {
                self.systems
                    .get(&from_id)
                    .map(|s| s.system_name.clone())
                    .filter(|s| !s.is_empty())
            })
            .unwrap_or_default();
        let t_name = to_name
            .filter(|s| !s.trim().is_empty())
            .map(str::to_owned)
            .or_else(|| {
                self.systems
                    .get(&to_id)
                    .map(|s| s.system_name.clone())
                    .filter(|s| !s.is_empty())
            })
            .unwrap_or_default();

        {
            let from_sys = self.system_mut(from_id);
            if !f_name.is_empty() {
                from_sys.system_name = f_name.clone();
            }
            from_sys.record_gate(AtlasGate {
                to_system_id: to_id,
                to_system_name: t_name.clone(),
                recorded_ms: now_ms,
            });
        }
        {
            let to_sys = self.system_mut(to_id);
            if !t_name.is_empty() {
                to_sys.system_name = t_name;
            }
            to_sys.record_gate(AtlasGate {
                to_system_id: from_id,
                to_system_name: f_name,
                recorded_ms: now_ms,
            });
        }
    }

    /// Builds a deterministic undirected Stargate adjacency table and system-name map from
    /// remembered `AtlasGate` edges.
    pub(crate) fn gate_graph_and_names(
        &self,
    ) -> (BTreeMap<u64, Vec<u64>>, HashMap<u64, String>) {
        let mut adj: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
        let mut names: HashMap<u64, String> = HashMap::new();
        for (&sys_id, sys) in &self.systems {
            if !sys.system_name.is_empty() {
                names.insert(sys_id, sys.system_name.clone());
            }
            for gate in &sys.gates {
                if gate.to_system_id == 0 || gate.to_system_id == sys_id {
                    continue;
                }
                if !gate.to_system_name.is_empty() {
                    names
                        .entry(gate.to_system_id)
                        .or_insert_with(|| gate.to_system_name.clone());
                }
                adj.entry(sys_id).or_default().push(gate.to_system_id);
                adj.entry(gate.to_system_id).or_default().push(sys_id);
            }
        }
        for nbrs in adj.values_mut() {
            nbrs.sort_unstable();
            nbrs.dedup();
        }
        (adj, names)
    }

    /// Finds the shortest Stargate hop route from `from_id` to `to_id` over remembered `AtlasGate`
    /// edges using BFS, returning ordered `(system_id, system_name)` hops (excluding `from_id`).
    pub fn shortest_gate_route(&self, from_id: u64, to_id: u64) -> Option<Vec<(u64, String)>> {
        if from_id == 0 || to_id == 0 {
            return None;
        }
        if from_id == to_id {
            return Some(Vec::new());
        }
        let (adj, names) = self.gate_graph_and_names();
        let tree = crate::scout::bfs_tree(&adj, from_id);
        tree.get(&to_id)?;
        let raw = crate::scout::reconstruct_bfs_path(&tree, from_id, to_id);
        Some(
            raw.into_iter()
                .map(|id| {
                    let label = names
                        .get(&id)
                        .filter(|s| !s.is_empty())
                        .cloned()
                        .unwrap_or_else(|| id.to_string());
                    (id, label)
                })
                .collect(),
        )
    }

    /// Returns true when `pos` lies within `radius_m` of a recorded star in `solar_system_id`.
    pub fn is_star_position(&self, solar_system_id: u64, pos: Vec3, radius_m: f64) -> bool {
        let Some(sys) = self.system(solar_system_id) else {
            return false;
        };
        let r = radius_m.max(0.0);
        if sys.stars.iter().any(|&s| norm(sub(pos, s)) <= r) {
            return true;
        }
        sys.landmarks.iter().any(|lm| {
            canonical_landmark_kind(&lm.kind) == "sun"
                && norm(sub(pos, lm.position)) <= r.max(lm.radius_m.unwrap_or(0.0))
        })
    }

    /// Predicts sunlit external temperature (K) at `pos` in `solar_system_id` from calibrated
    /// `frostline_m` and recorded stars via `star_external_temp_k`.
    pub fn predicted_sunlit_k(&self, solar_system_id: u64, pos: Vec3) -> Option<f64> {
        self.system(solar_system_id)?.predicted_sunlit_k(pos)
    }

    /// Worst-case sunlit external temperature (K) within `spread_m` of `pos` (moving `spread_m`
    /// closer to each recorded star, clamped to 1 m) via `star_external_temp_k`.
    pub fn worst_case_sunlit_k(
        &self,
        solar_system_id: u64,
        pos: Vec3,
        spread_m: f64,
    ) -> Option<f64> {
        let sys = self.system(solar_system_id)?;
        let suns = sys.calibrated_suns()?;
        let s = spread_m.max(0.0);
        let light: Vec<(f64, f64, f64)> = suns
            .iter()
            .map(|&(star, frostline_m)| {
                let d = (norm(sub(pos, star)) - s).max(1.0);
                (frostline_m, d, f64::INFINITY)
            })
            .collect();
        Some(star_external_temp_k(&light))
    }

    /// Predicts worst-case sunlit external temperature (K) at a landing `point` in `solar_system_id`
    /// (accounting for optional `spread_m`). Returns `Err` when the system has no known stars or
    /// calibrated frostline (fail closed for `trip_heat`).
    pub fn landing_external_k(
        &self,
        solar_system_id: u64,
        point: Vec3,
        spread_m: f64,
    ) -> Result<f64, String> {
        let Some(sys) = self.system(solar_system_id) else {
            return Err(format!("system {solar_system_id} has no atlas entry"));
        };
        if sys.stars.is_empty()
            && !sys
                .landmarks
                .iter()
                .any(|lm| canonical_landmark_kind(&lm.kind) == "sun")
        {
            return Err(format!("system {solar_system_id} has no known stars in atlas"));
        }
        if sys.calibrated_suns().is_none() {
            return Err(format!(
                "system {solar_system_id} has no calibrated frostline for every sun in atlas"
            ));
        }
        self.worst_case_sunlit_k(solar_system_id, point, spread_m)
            .ok_or_else(|| format!("could not predict landing external_k in system {solar_system_id}"))
    }

    /// Predicts worst-case sunlit external temperature (K) at the Stargate matching `gate_query`
    /// (destination system name or gate label) in `solar_system_id`. Returns `Err` when the gate
    /// position, stars, or frostline are missing in the atlas.
    pub fn gate_landing_external_k(
        &self,
        solar_system_id: u64,
        gate_query: &str,
        spread_m: f64,
    ) -> Result<f64, String> {
        let Some(lm) = self.find_landmark(solar_system_id, gate_query, Some("gate")) else {
            return Err(format!(
                "gate '{gate_query}' in system {solar_system_id} has no known position in atlas"
            ));
        };
        self.landing_external_k(solar_system_id, lm.position, spread_m)
    }

    /// Populates a live `WorldState` with remembered stars (when live suns were absent), safe
    /// remembered shade points (`atlas_shades`), kill zones, and hazard zones for `solar_system_id`.
    pub fn populate_world_state(&self, solar_system_id: u64, ws: &mut WorldState) {
        let Some(sys) = self.system(solar_system_id) else {
            return;
        };
        if ws.suns.is_empty() && !sys.stars.is_empty() {
            ws.sun_pos = sys.stars[0];
            ws.suns = sys.stars.clone();
        }
        for (pos, rad) in sys.kill_zone_tuples() {
            if let Some(existing) = ws.kill_zones.iter_mut().find(|(p, _)| norm(sub(*p, pos)) < 1.0) {
                existing.1 = existing.1.max(rad);
            } else {
                ws.kill_zones.push((pos, rad));
            }
        }
        for (pos, rad) in sys.hazard_zone_tuples() {
            if !ws
                .hazard_zones
                .iter()
                .any(|&(p, _)| norm(sub(p, pos)) < 1.0)
            {
                ws.hazard_zones.push((pos, rad));
            }
        }
        for pt in sys.safe_shades() {
            if !ws.atlas_shades.iter().any(|&p| norm(sub(p, pt)) < 50.0) {
                ws.atlas_shades.push(pt);
            }
        }
        if !is_sunlight(ws.external_k) {
            if let Some(suns) = sys.calibrated_suns() {
                ws.sunlit_external_k = sunlight_k_for_suns(ws.pos, &suns);
            } else {
                let effective = ws.effective_suns();
                if effective.len() == 1
                    && let Some(frostline_m) = sys.frostline_m.filter(|f| f.is_finite() && *f > 0.0)
                {
                    ws.sunlit_external_k = sunlight_k(frostline_m, ws.pos, &effective);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_wreck_field_is_learned_from_visits() {
        let at = |km: f64| [128e9 + 1_000.0 * km, 0.0, 0.0];
        let visit = |at_ms, wrecks: &[f64]| {
            WreckVisit { at: at(0.0), at_ms, wrecks: Some(wrecks.iter().map(|&km| at(km)).collect()) }
        };
        let mut system = SystemAtlas::default();
        // What the atlas knows after each: the places, how many wrecks after how many exchanges, and the last visit.
        let mut after = |visit: &WreckVisit, exchanged_ms| {
            system.record_wrecks(visit, |emptied_ms| f64::from(emptied_ms < exchanged_ms));
            let fields = system.wreck_fields.iter();
            fields.map(|f| (f.places.len(), f.wrecks, f.exchanges, f.emptied_ms)).collect::<Vec<_>>()
        };
        assert_eq!(after(&visit(1_000, &[]), 900), [], "nothing is there");
        // Two at one place.
        let first = visit(1_100, &[50.0, 50.4, 1_400.0]);
        assert_eq!(after(&first, 900), [(2, 3.0, 1.0, 1_100)]);
        assert_eq!(after(&first, 900), [(2, 3.0, 1.0, 1_100)], "it is recorded only once");
        // The next lookout in the same field shows one more.
        assert_eq!(after(&WreckVisit { at: at(800.0), ..visit(1_200, &[900.0]) }, 900), [(3, 4.0, 1.0, 1_200)]);
        assert_eq!(after(&visit(2_200, &[50.0, -90.0]), 2_000), [(4, 6.0, 2.0, 2_200)]);
        assert_eq!(after(&visit(3_200, &[]), 3_000), [(4, 6.0, 3.0, 3_200)]);
        // Of a visit that ended before the ship could look, only the time counts.
        let unseen = WreckVisit { wrecks: None, ..visit(4_200, &[]) };
        assert_eq!(after(&unseen, 4_000), [(4, 6.0, 3.0, 4_200)]);
        let elsewhere = WreckVisit { at: at(5_000.0), ..visit(4_300, &[5_100.0]) };
        assert_eq!(after(&elsewhere, 4_000), [(4, 6.0, 3.0, 4_200), (1, 1.0, 1.0, 4_300)]);
        assert_eq!((system.wreck_fields[0].wrecks_per_exchange(), system.updated_ms), (2.0, 4_300));
        system.record_wrecks(&visit(5_200, &[50.0]), |emptied_ms| if emptied_ms == 4_200 { 0.25 } else { 1.0 });
        assert_eq!((system.wreck_fields[0].wrecks, system.wreck_fields[0].exchanges), (7.0, 3.25));

        // Files from before know of no fields, and an atlas without any does not name them.
        let old = r#"{"solar_system_id": 30000001}"#;
        let known: SystemAtlas = serde_json::from_str(old).unwrap();
        assert!(known.wreck_fields.is_empty() && !serde_json::to_string(&known).unwrap().contains("wreck_fields"));
        let kept: SystemAtlas = serde_json::from_str(&serde_json::to_string(&system).unwrap()).unwrap();
        assert_eq!(kept.wreck_fields, system.wreck_fields);
    }

    #[test]
    fn what_others_tell_of_a_wreck_field_counts_as_one_visit() {
        let place = |km: f64| [1_000.0 * km, 0.0, 0.0];
        let told = WreckField {
            name: "north".into(), places: vec![place(0.0), place(70.0)], wrecks: 90.0, exchanges: 10.0, emptied_ms: 500,
        };
        let places = vec![place(0.3), place(30.0)];
        let mut own = WreckField { places, wrecks: 9.0, exchanges: 2.0, ..Default::default() };
        for (own_ms, emptied_ms) in [(400, 500), (600, 600)] {
            own.emptied_ms = own_ms;
            let mut field = told.clone();
            field.count_with(&own);
            let places = vec![place(0.0), place(70.0), place(30.0)];
            assert_eq!(field, WreckField { name: "north".into(), places, wrecks: 18.0, exchanges: 3.0, emptied_ms });
        }
        // Whoever writes the file by hand may not know how often.
        assert_eq!(WreckField { wrecks: 4.0, ..Default::default() }.wrecks_per_exchange(), 4.0);
    }

    #[test]
    fn in_shade_the_atlas_tells_how_hot_the_sun_is_outside() {
        const GM: f64 = 1e9;
        const KM: f64 = 1e-6;
        // Measured in the light of one star; multi-star systems must NOT fit one shared frostline.
        let (suns, at_gm, external_k, shade_gm, sunlit_k) =
            (vec![[0.0; 3]], 16.0, 681.7, 64.0, 340.9);
        {
            let mut atlas = Atlas::default();
            // The sunlight that a ship in shade counts with after looks from these places.
            let mut after = |looks: &[(f64, f64)]| {
                let mut told_k = 0.0;
                for (x_gm, external_k) in looks.iter().copied().chain([(shade_gm, 2.7)]) {
                    let pos = [x_gm * GM, 0.0, 0.0];
                    let mut ws = WorldState { pos, suns: suns.clone(), external_k, ..Default::default() };
                    atlas.system_mut(1).record_sunlight(&ws);
                    atlas.populate_world_state(1, &mut ws);
                    told_k = ws.sunlit_external_k;
                }
                told_k
            };
            let unknown_k = WorldState::default().sunlit_external_k;
            assert_eq!(after(&[]), unknown_k);
            let in_a_station = [(at_gm, 1.5 * external_k), (at_gm + 0.5 * KM, 1.5 * external_k)];
            assert_eq!(after(&in_a_station), unknown_k);
            let known_k = after(&[(at_gm, external_k), (at_gm + 5.0 * KM, external_k)]);
            assert!((known_k - sunlit_k).abs() < 0.1, "{known_k}");
            let past_the_edge = [(at_gm + 9.0 * KM, external_k), (at_gm + 11.0 * KM, 0.3 * external_k)];
            assert!((after(&past_the_edge) - known_k).abs() < 0.1);
            assert!((after(&[(shade_gm + 5.0 * KM, 2.7)]) - known_k).abs() < 0.1, "shade tells nothing");
            let brighter_k = after(&[(at_gm, 1.2 * external_k), (at_gm + 5.0 * KM, 1.2 * external_k)]);
            assert!((brighter_k - 1.2 * sunlit_k).abs() < 0.1, "{brighter_k}");
        }
        // Multi-star system: live record_sunlight must leave frostline_m unset (per-sun landmarks calibrate it).
        {
            let mut atlas = Atlas::default();
            let two_suns = vec![[0.0; 3], [100.0 * GM, 0.0, 0.0]];
            for x_gm in [50.0, 50.0 + 5.0 * KM] {
                let ws = WorldState {
                    pos: [x_gm * GM, 0.0, 0.0],
                    suns: two_suns.clone(),
                    external_k: 300.0,
                    ..Default::default()
                };
                atlas.system_mut(2).record_sunlight(&ws);
            }
            assert!(atlas.system(2).unwrap().frostline_m.is_none());
        }
        // In the sun the ship itself tells.
        let mut atlas = Atlas::default();
        atlas.system_mut(1).frostline_m = Some(1e12);
        let mut ws = WorldState { external_k: 400.0, sunlit_external_k: 400.0, ..Default::default() };
        atlas.populate_world_state(1, &mut ws);
        assert_eq!(ws.sunlit_external_k, 400.0);
    }

    #[test]
    fn atlas_persists_deduplicates_shades_and_filters_kill_zones() {
        let dir = std::env::temp_dir().join(format!(
            "gmind_atlas_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let path = dir.join("atlas.json");

        let mut atlas = Atlas::default();
        let sys = atlas.system_mut(42);
        sys.system_name = "SYS-ATLAS".into();
        sys.record_stars(&[[0.0, 0.0, 0.0]], 1000);
        sys.record_verified_shade(AtlasShade {
            point: [50_000.0, 0.0, 0.0],
            occluder_ball_id: "rock-1".into(),
            occluder_type_name: "Silicate".into(),
            external_k: 2.7,
            verified_ms: 1000,
            notes: String::new(),
        });
        // Within 500 m -> deduplicates into the existing shade entry.
        sys.record_verified_shade(AtlasShade {
            point: [50_200.0, 0.0, 0.0],
            occluder_ball_id: "rock-1".into(),
            occluder_type_name: "Silicate".into(),
            external_k: 2.7,
            verified_ms: 2000,
            notes: "refreshed".into(),
        });
        // A second shade inside a recorded kill zone must be excluded from safe_shades.
        sys.record_verified_shade(AtlasShade {
            point: [10_000.0, 0.0, 0.0],
            occluder_ball_id: "rock-bad".into(),
            occluder_type_name: "Spar".into(),
            external_k: 2.7,
            verified_ms: 1500,
            notes: String::new(),
        });
        sys.record_kill_zone(AtlasZone {
            label: "Hostile Camp".into(),
            position: [12_000.0, 0.0, 0.0],
            radius_m: PLAYER_KILL_ZONE_RADIUS_M,
            recorded_ms: 1600,
            notes: String::new(),
        });

        atlas.save(&path).unwrap();
        let loaded = Atlas::load(&path).unwrap();
        let lsys = loaded.system(42).unwrap();
        assert_eq!(lsys.shades.len(), 2);
        assert_eq!(lsys.safe_shades(), vec![[50_200.0, 0.0, 0.0]]);

        let mut ws = WorldState::default();
        loaded.populate_world_state(42, &mut ws);
        assert_eq!(ws.suns, vec![[0.0, 0.0, 0.0]]);
        assert_eq!(ws.atlas_shades, vec![[50_200.0, 0.0, 0.0]]);
        assert_eq!(ws.kill_zones, vec![([12_000.0, 0.0, 0.0], PLAYER_KILL_ZONE_RADIUS_M)]);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn recorded_kill_zones_enforce_their_saved_radii() {
        let mut atlas = Atlas::default();
        let sys = atlas.system_mut(77);
        let wide_kz = [0.0, 0.0, 0.0];
        let narrow_kz = [200_000.0, 0.0, 0.0];
        let default_kz = [400_000.0, 0.0, 0.0];

        sys.record_kill_zone(AtlasZone {
            label: "Wide Camp".into(),
            position: wide_kz,
            radius_m: 50_000.0,
            recorded_ms: 1000,
            notes: String::new(),
        });
        sys.record_kill_zone(AtlasZone {
            label: "Narrow Camp".into(),
            position: narrow_kz,
            radius_m: 10_000.0,
            recorded_ms: 1000,
            notes: String::new(),
        });
        sys.record_kill_zone(AtlasZone {
            label: "Default Camp".into(),
            position: default_kz,
            radius_m: PLAYER_KILL_ZONE_RADIUS_M,
            recorded_ms: 1000,
            notes: String::new(),
        });

        let shade_in_wide = [40_000.0, 0.0, 0.0]; // 40 km from 50 km zone -> excluded
        let shade_clear_narrow = [220_000.0, 0.0, 0.0]; // 20 km from 10 km zone -> allowed
        let shade_in_default = [420_000.0, 0.0, 0.0]; // 20 km from 25 km zone -> excluded
        let shade_clear_default = [430_000.0, 0.0, 0.0]; // 30 km from 25 km zone -> allowed
        for pt in [shade_in_wide, shade_clear_narrow, shade_in_default, shade_clear_default] {
            sys.record_verified_shade(AtlasShade {
                point: pt,
                occluder_ball_id: String::new(),
                occluder_type_name: String::new(),
                external_k: 2.7,
                verified_ms: 1000,
                notes: String::new(),
            });
        }

        let safe = atlas.system(77).unwrap().safe_shades();
        assert!(!safe.contains(&shade_in_wide), "40 km from 50 km zone must be excluded: {safe:?}");
        assert!(safe.contains(&shade_clear_narrow), "20 km from 10 km zone must be allowed: {safe:?}");
        assert!(!safe.contains(&shade_in_default), "20 km from 25 km zone must be excluded: {safe:?}");
        assert!(safe.contains(&shade_clear_default), "30 km from 25 km zone must be allowed: {safe:?}");

        let mut ws = WorldState::default();
        atlas.populate_world_state(77, &mut ws);
        assert!(point_in_kill_zone(shade_in_wide, &ws.kill_zones));
        assert!(!point_in_kill_zone(shade_clear_narrow, &ws.kill_zones));
        assert!(point_in_kill_zone(shade_in_default, &ws.kill_zones));
        assert!(!point_in_kill_zone(shade_clear_default, &ws.kill_zones));
    }

    #[test]
    fn shortest_gate_route_finds_multi_hop_path_from_recorded_links() {
        let mut atlas = Atlas::default();
        atlas.record_gate_link(100, Some("SYS-A"), 200, Some("SYS-B"), 1000);
        atlas.record_gate_link(200, Some("SYS-B"), 300, Some("SYS-C"), 2000);
        atlas.record_gate_link(300, Some("SYS-C"), 400, Some("SYS-D"), 3000);

        let route = atlas.shortest_gate_route(100, 300).unwrap();
        assert_eq!(
            route,
            vec![(200, "SYS-B".to_string()), (300, "SYS-C".to_string())]
        );
        // Bidirectional link also resolves the return path cleanly.
        let back = atlas.shortest_gate_route(300, 100).unwrap();
        assert_eq!(
            back,
            vec![(200, "SYS-B".to_string()), (100, "SYS-A".to_string())]
        );
        assert_eq!(atlas.shortest_gate_route(100, 100), Some(Vec::new()));
        assert_eq!(atlas.shortest_gate_route(100, 999), None);
    }

    #[test]
    fn landmarks_table_loads_and_merges_stars_gates_watchers_and_lookup() {
        let dir = std::env::temp_dir().join(format!("gmind_landmarks_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("landmarks.json");

        // Missing file returns Ok(None).
        let missing = dir.join("does-not-exist.json");
        assert_eq!(LandmarksTable::load(&missing).unwrap(), None);

        let payload = serde_json::json!({
            "schema_version": 1,
            "updated_ms": 1_700_000_000_000u64,
            "systems": {
                "100": {
                    "name": "SYS-A",
                    "landmarks": [
                        {"kind": "sun", "name": "Star A", "position": [0.0, 0.0, 0.0]},
                        {"kind": "station", "name": "Supply Station", "position": [200_000.0, 0.0, 0.0], "radius_m": 1_200.0},
                        {"kind": "lagrange", "name": "L1 Point", "position": [500_000.0, 100_000.0, 0.0]},
                        {"kind": "gate", "name": "Stargate (SYS-B)", "position": [1_000_000.0, 0.0, 0.0], "to_system_id": 200, "to_system_name": "SYS-B"},
                        {"kind": "watcher", "name": "Watcher Alpha", "position": [0.0, 400_000.0, 0.0], "radius_m": 180_000.0}
                    ]
                },
                "200": {
                    "name": "SYS-B",
                    "landmarks": [
                        {"kind": "gate", "name": "Stargate (SYS-C)", "position": [2_000_000.0, 0.0, 0.0], "to_system_id": 300, "to_system_name": "SYS-C"}
                    ]
                }
            }
        });
        std::fs::write(&path, serde_json::to_string_pretty(&payload).unwrap()).unwrap();

        let table = LandmarksTable::load(&path).unwrap().expect("table loaded");
        let mut atlas = Atlas::default();
        // Existing live-observed star stays first and is not overwritten.
        atlas.system_mut(100).record_stars(&[[10.0, 0.0, 0.0]], 1000);
        atlas.merge_landmarks(&table);
        // Merging a second time is idempotent.
        atlas.merge_landmarks(&table);

        let sys100 = atlas.system(100).unwrap();
        assert_eq!(sys100.system_name, "SYS-A");
        assert_eq!(sys100.stars, vec![[10.0, 0.0, 0.0]], "live star within 1 km preserved without duplicate");
        assert_eq!(sys100.landmarks.len(), 5);
        assert_eq!(sys100.hazard_zones.len(), 1);
        assert_eq!(sys100.hazard_zones[0].radius_m, 180_000.0);

        let route = atlas.shortest_gate_route(100, 300).unwrap();
        assert_eq!(route, vec![(200, "SYS-B".to_string()), (300, "SYS-C".to_string())]);
        assert_eq!(atlas.system_id_by_name("sys-b"), Some(200));

        assert_eq!(
            atlas.find_landmark(100, "Supply Station", None).unwrap().position,
            [200_000.0, 0.0, 0.0]
        );
        assert_eq!(
            atlas.find_landmark(100, "SYS-B", Some("gate")).unwrap().position,
            [1_000_000.0, 0.0, 0.0]
        );
        assert_eq!(
            atlas.find_landmark(100, "L1 Point", None).unwrap().position,
            [500_000.0, 100_000.0, 0.0]
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn predicted_and_worst_case_sunlit_k_follow_star_radiative_law() {
        let mut atlas = Atlas::default();
        let sys = atlas.system_mut(100);
        sys.record_stars(&[[0.0, 0.0, 0.0]], 1_000);
        sys.frostline_m = Some(1.0e11);

        // At 1e11 m (the frostline): 150 K.
        let at_frost = atlas.predicted_sunlit_k(100, [1.0e11, 0.0, 0.0]).unwrap();
        assert!((at_frost - 150.0).abs() < 1e-6, "{at_frost}");

        // Close to the star (1.45e9 m): 150 * sqrt(1e11 / 1.45e9) = 1245.7 K.
        let near_star = atlas.predicted_sunlit_k(100, [1.45e9, 0.0, 0.0]).unwrap();
        assert!((near_star - 1245.7).abs() < 1.0, "{near_star}");

        // A cast landing 5e9 m from the star with 4e9 m spread can land 1e9 m from the star:
        // nominal = 670.8 K, worst-case = 1,500 K.
        let nominal = atlas.predicted_sunlit_k(100, [5.0e9, 0.0, 0.0]).unwrap();
        let worst = atlas.worst_case_sunlit_k(100, [5.0e9, 0.0, 0.0], 4.0e9).unwrap();
        assert!((nominal - 670.82).abs() < 0.5, "{nominal}");
        assert!((worst - 1500.0).abs() < 1.0, "{worst}");
    }

    #[test]
    fn merge_landmarks_imports_frostline_for_unvisited_shaded_systems() {
        let table: LandmarksTable = serde_json::from_str(
            r#"{
                "schema_version": 1,
                "systems": {
                    "201": {
                        "name": "SYS-HOT",
                        "frostline_m": 2.92e10,
                        "landmarks": [
                            {"kind": "sun", "name": "SYS-HOT", "position": [0.0, 0.0, 0.0]}
                        ]
                    },
                    "202": {
                        "name": "SYS-SUN-LM",
                        "landmarks": [
                            {"kind": "sun", "name": "SYS-SUN-LM", "position": [0.0, 0.0, 0.0], "frostline_m": 1.0e11}
                        ]
                    }
                }
            }"#,
        )
        .unwrap();
        let mut atlas = Atlas::default();
        atlas.merge_landmarks(&table);
        let k201 = atlas.predicted_sunlit_k(201, [4.23e8, 0.0, 0.0]).unwrap();
        assert!((k201 - 1246.0).abs() < 2.0, "expected ~1246 K, got {k201}");
        let k202 = atlas.predicted_sunlit_k(202, [1.0e11, 0.0, 0.0]).unwrap();
        assert!((k202 - 150.0).abs() < 1e-6, "expected 150 K, got {k202}");
        assert!(atlas.is_star_position(201, [10_000.0, 0.0, 0.0], 50_000.0));
        assert!(!atlas.is_star_position(201, [1.0e11, 0.0, 0.0], 50_000.0));
    }

    #[test]
    fn merge_landmarks_imports_shared_shades_and_skips_locally_sunlit_spots() {
        let table: LandmarksTable = serde_json::from_str(
            r#"{
                "schema_version": 1,
                "systems": {
                    "301": {
                        "name": "SYS-SHADE",
                        "frostline_m": 2.5e10,
                        "shades": [
                            {
                                "point": [100000.0, 0.0, 0.0],
                                "occluder_ball_id": "occ-1",
                                "occluder_type_name": "Asteroid",
                                "external_k": 2.7,
                                "verified_ms": 1000,
                                "notes": "shared"
                            },
                            {
                                "point": [200000.0, 0.0, 0.0],
                                "occluder_ball_id": "occ-2",
                                "occluder_type_name": "Asteroid",
                                "external_k": 2.7,
                                "verified_ms": 1000,
                                "notes": "later-sunlit"
                            }
                        ]
                    }
                }
            }"#,
        )
        .unwrap();
        let mut atlas = Atlas::default();
        // Record a newer local sunlit observation at [200000, 0, 0] (recorded_ms 2000 > 1000).
        atlas.system_mut(301).record_landing(AtlasLanding {
            label: "sunlit".into(),
            position: [200_050.0, 0.0, 0.0],
            sunlit: true,
            external_k: 650.0,
            nearest_shade: None,
            recorded_ms: 2_000,
        });
        atlas.merge_landmarks(&table);
        atlas.merge_landmarks(&table); // idempotent
        let sys = atlas.system(301).unwrap();
        assert_eq!(sys.shades.len(), 1, "only non-invalidated shade should merge: {:?}", sys.shades);
        assert_eq!(sys.shades[0].point, [100_000.0, 0.0, 0.0]);
    }

    #[test]
    fn landing_and_gate_external_k_fail_closed_without_stars_or_frostline() {
        let mut atlas = Atlas::default();
        assert!(atlas.landing_external_k(401, [1.0e10, 0.0, 0.0], 0.0).is_err());

        let sys = atlas.system_mut(401);
        sys.record_stars(&[[0.0, 0.0, 0.0]], 1_000);
        assert!(
            atlas.landing_external_k(401, [1.0e10, 0.0, 0.0], 0.0).is_err(),
            "missing frostline must return Err"
        );

        let sys = atlas.system_mut(401);
        sys.frostline_m = Some(1.0e10);
        sys.record_landmark(AtlasLandmark {
            kind: "gate".into(),
            name: "Stargate (DEST-1)".into(),
            position: [1.0e10, 0.0, 0.0],
            radius_m: None,
            to_system_id: Some(402),
            to_system_name: Some("DEST-1".into()),
            frostline_m: None,
            sun_frostline_m: None,
        });
        let at_frost = atlas.landing_external_k(401, [1.0e10, 0.0, 0.0], 0.0).unwrap();
        assert!((at_frost - 150.0).abs() < 0.5, "at_frost={at_frost}");
        let gate_k = atlas.gate_landing_external_k(401, "DEST-1", 0.0).unwrap();
        assert!((gate_k - 150.0).abs() < 0.5, "gate_k={gate_k}");
        assert!(atlas.gate_landing_external_k(401, "NO-SUCH-GATE", 0.0).is_err());
    }

    #[test]
    fn multi_sun_sun_frostline_m_handles_one_two_and_three_plus_suns_and_fails_closed() {
        let json = r#"{
            "schema_version": 1,
            "updated_ms": 999999,
            "systems": {
                "101": {
                    "name": "ONE-SUN",
                    "frostline_m": 1.0e11,
                    "landmarks": [
                        {"kind": "sun", "name": "Star A", "position": [0.0, 0.0, 0.0]}
                    ]
                },
                "102": {
                    "name": "TWO-SUN",
                    "landmarks": [
                        {"kind": "sun", "name": "Star A", "position": [0.0, 0.0, 0.0], "sun_frostline_m": 1.0e11},
                        {"kind": "sun", "name": "Star B", "position": [2.0e11, 0.0, 0.0], "sun_frostline_m": 4.0e11}
                    ]
                },
                "103": {
                    "name": "THREE-SUN",
                    "landmarks": [
                        {"kind": "sun", "name": "Star A", "position": [0.0, 0.0, 0.0], "sun_frostline_m": 1.0e11},
                        {"kind": "sun", "name": "Star B", "position": [2.0e11, 0.0, 0.0], "sun_frostline_m": 4.0e11},
                        {"kind": "sun", "name": "Star C", "position": [0.0, 2.0e11, 0.0], "sun_frostline_m": 9.0e11}
                    ]
                },
                "104": {
                    "name": "PARTIAL-TWO-SUN",
                    "frostline_m": 1.0e11,
                    "landmarks": [
                        {"kind": "sun", "name": "Star A", "position": [0.0, 0.0, 0.0], "sun_frostline_m": 1.0e11},
                        {"kind": "sun", "name": "Star B", "position": [2.0e11, 0.0, 0.0]}
                    ]
                }
            }
        }"#;
        let table: LandmarksTable = serde_json::from_str(json).unwrap();
        let mut atlas = Atlas::default();
        atlas.merge_landmarks(&table);

        // 1 sun: at 1e11 m -> 150 K.
        let t1 = atlas.landing_external_k(101, [1.0e11, 0.0, 0.0], 0.0).unwrap();
        assert!((t1 - 150.0).abs() < 1e-6, "1-sun got {t1}");

        // 2 suns at midpoint [1e11, 0, 0]: d_A = 1e11 (T_A = 150 K), d_B = 1e11 (T_B = 300 K) -> (150^4 + 300^4)^(1/4).
        let expected_2 = (150.0_f64.powi(4) + 300.0_f64.powi(4)).powf(0.25);
        let t2 = atlas.landing_external_k(102, [1.0e11, 0.0, 0.0], 0.0).unwrap();
        assert!((t2 - expected_2).abs() < 1e-6, "2-sun got {t2}, expected {expected_2}");
        assert!(atlas.system(102).unwrap().frostline_m.is_none(), "2-sun system must not set scalar frostline_m");

        // 3 suns at [0, 0, 1e11]: d_A = 1e11, d_B = sqrt(5)*1e11, d_C = sqrt(5)*1e11.
        let ta = 150.0_f64;
        let tb = 150.0_f64 * (4.0 / 5.0_f64.sqrt()).sqrt();
        let tc = 150.0_f64 * (9.0 / 5.0_f64.sqrt()).sqrt();
        let expected_3 = (ta.powi(4) + tb.powi(4) + tc.powi(4)).powf(0.25);
        let t3 = atlas.landing_external_k(103, [0.0, 0.0, 1.0e11], 0.0).unwrap();
        assert!((t3 - expected_3).abs() < 1e-6, "3-sun got {t3}, expected {expected_3}");

        // Partial 2-sun system must fail closed (even though top-level frostline_m was present in JSON).
        assert!(
            atlas.landing_external_k(104, [1.0e11, 0.0, 0.0], 0.0).is_err(),
            "multi-sun system missing one sun_frostline_m must fail closed"
        );

        // Live record_sunlight must NOT write a scalar frostline_m on a multi-sun system.
        let mut ws = WorldState {
            pos: [1.0e11, 0.0, 0.0],
            external_k: 310.0,
            suns: vec![[0.0, 0.0, 0.0], [2.0e11, 0.0, 0.0]],
            ..WorldState::default()
        };
        atlas.system_mut(104).record_sunlight(&ws);
        ws.pos = [1.0e11 + 5_000.0, 0.0, 0.0];
        atlas.system_mut(104).record_sunlight(&ws);
        assert!(
            atlas.system(104).unwrap().frostline_m.is_none(),
            "record_sunlight must not calibrate a single frostline_m for multi-sun systems"
        );

        // Live list_landmarks update without sun_frostline_m must NOT erase loaded sun_frostline_m.
        atlas.system_mut(102).record_landmark(AtlasLandmark {
            kind: "Sun".into(),
            name: "Star A".into(),
            position: [0.0, 0.0, 0.0],
            to_system_id: None,
            to_system_name: None,
            radius_m: None,
            frostline_m: None,
            sun_frostline_m: None,
        });
        assert!(
            (atlas.landing_external_k(102, [1.0e11, 0.0, 0.0], 0.0).unwrap() - expected_2).abs() < 1e-6,
            "refreshing sun landmark without sun_frostline_m must preserve loaded sun_frostline_m"
        );
    }

    #[test]
    fn record_sunlight_ignores_post_jump_295k_sentinel_and_merge_landmarks_overrides_stale_frostline() {
        let mut atlas = Atlas::default();
        atlas.system_mut(105).record_stars(&[[0.0, 0.0, 0.0]], 1_000);
        let mut ws = WorldState {
            pos: [9.4e12, 0.0, 0.0],
            external_k: 295.0,
            suns: vec![[0.0, 0.0, 0.0]],
            ..WorldState::default()
        };
        atlas.system_mut(105).record_sunlight(&ws);
        ws.pos = [9.4e12 + 5_000.0, 0.0, 0.0];
        atlas.system_mut(105).record_sunlight(&ws);
        assert!(
            atlas.system(105).unwrap().frostline_m.is_none(),
            "295 K post-jump sentinel must never calibrate frostline_m"
        );

        // Authoritative landmarks.json frostline must heal a previously stale/poisoned local value.
        atlas.system_mut(105).frostline_m = Some(3.6e13);
        let table: LandmarksTable = serde_json::from_str(
            r#"{
                "schema_version": 1,
                "systems": {
                    "105": {
                        "name": "SYS-COLD",
                        "frostline_m": 5.27e10,
                        "landmarks": [
                            {"kind": "sun", "name": "Star", "position": [0.0, 0.0, 0.0]}
                        ]
                    }
                }
            }"#,
        )
        .unwrap();
        atlas.merge_landmarks(&table);
        let fl = atlas.system(105).unwrap().frostline_m.unwrap();
        assert!((fl - 5.27e10).abs() < 1.0, "expected landmarks frostline 5.27e10, got {fl}");
        let cold_k = atlas.worst_case_sunlit_k(105, [2.08e12, 0.0, 0.0], 43_663_000.0).unwrap();
        assert!(cold_k < 30.0, "expected cold ~24 K arrival, got {cold_k}");
    }
}

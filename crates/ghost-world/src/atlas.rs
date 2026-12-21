//! Persistent local per-system spatial atlas (remembered verified shades, star positions,
//! kill zones, hazard zones, and landing lighting).
//!
//! Stored purely in local user configuration (never committed to public mission repositories).
//! Feeds directly into `ghost_world::safety_filter::WorldState` so cross-run escape and routing
//! decisions remember proven safe shade cover and avoid recorded kill/hazard zones.

use crate::safety_filter::{
    DEFAULT_COVER_RADIUS_M, PLAYER_KILL_ZONE_RADIUS_M, WorldState, point_in_hazard_zone,
    point_in_kill_zone,
};
use crate::shapes::{Vec3, norm, sub};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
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

/// Persistent spatial knowledge recorded inside one solar system.
#[derive(Debug, Default, Clone, PartialEq, Serialize, Deserialize)]
pub struct SystemAtlas {
    pub solar_system_id: u64,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub system_name: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stars: Vec<Vec3>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shades: Vec<AtlasShade>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub kill_zones: Vec<AtlasZone>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub hazard_zones: Vec<AtlasZone>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub landings: Vec<AtlasLanding>,
    #[serde(default)]
    pub updated_ms: u64,
}

impl SystemAtlas {
    /// Returns raw kill-zone center positions for `WorldState::kill_zones`.
    pub fn kill_zone_centers(&self) -> Vec<Vec3> {
        self.kill_zones.iter().map(|z| z.position).collect()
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
        let kz = self.kill_zone_centers();
        let hz = self.hazard_zone_tuples();
        self.shades
            .iter()
            .map(|s| s.point)
            .filter(|&pt| !point_in_kill_zone(pt, &kz) && !point_in_hazard_zone(pt, &hz))
            .collect()
    }

    /// Returns the nearest safe remembered shade point from `from`, if any.
    pub fn nearest_safe_shade(&self, from: Vec3) -> Option<(Vec3, f64)> {
        self.safe_shades()
            .into_iter()
            .map(|pt| (pt, norm(sub(pt, from))))
            .min_by(|a, b| a.1.total_cmp(&b.1))
    }

    /// True if `point` lies within `cover_radius_m` (default 20 km) of a safe remembered shade.
    pub fn has_nearby_safe_shade(&self, point: Vec3, cover_radius_m: f64) -> bool {
        let r = if cover_radius_m > 0.0 {
            cover_radius_m
        } else {
            DEFAULT_COVER_RADIUS_M
        };
        self.nearest_safe_shade(point)
            .is_some_and(|(_, d)| d <= r)
    }

    /// Merges observed star positions for this system.
    pub fn record_stars(&mut self, stars: &[Vec3], now_ms: u64) {
        if stars.is_empty() {
            return;
        }
        self.stars = stars.to_vec();
        self.updated_ms = self.updated_ms.max(now_ms);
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
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("creating atlas directory {}", parent.display()))?;
        }
        let tmp = path.with_extension("json.tmp");
        let text = serde_json::to_string_pretty(self).context("serializing local atlas")?;
        std::fs::write(&tmp, text)
            .with_context(|| format!("writing temporary atlas {}", tmp.display()))?;
        std::fs::rename(&tmp, path)
            .with_context(|| format!("renaming atlas into {}", path.display()))?;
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
        for kz in sys.kill_zone_centers() {
            if !ws.kill_zones.iter().any(|&p| norm(sub(p, kz)) < 1.0) {
                ws.kill_zones.push(kz);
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
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        assert_eq!(ws.kill_zones, vec![[12_000.0, 0.0, 0.0]]);

        let _ = std::fs::remove_dir_all(&dir);
    }
}

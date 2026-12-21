//! Local private pilot overlay (never shared or touched by mission import).
//!
//! Holds personal tighter safety bounds, private avoid/kill zones, hostile pilot names,
//! forbidden solar systems, and local coordinate bookmarks. The overlay can only tighten
//! compiled safety limits; it can never loosen them.

use crate::resolve::{norm, sub};
use crate::safety::{SafetyLimits, SafetySnapshot};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// One private avoid zone (for example a known hostile camp or kill zone).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AvoidZone {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solar_system_id: Option<u64>,
    pub position: [f64; 3],
    pub radius_m: f64,
}

/// Private per-pilot overlay stored locally in `~/.config/gmind/overlay.toml` (or `GMIND_OVERLAY`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LocalOverlay {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_player_clearance_m: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_shell_injuries: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_overheat_margin_k: Option<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub avoid_zones: Vec<AvoidZone>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub avoid_pilots: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub avoid_systems: Vec<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub routine_scopes: Vec<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub bookmarks: BTreeMap<String, [f64; 3]>,
}

impl LocalOverlay {
    /// Applies the overlay to `base` limits. Can only tighten limits, never loosen them.
    pub fn tighten_limits(&self, mut base: SafetyLimits) -> SafetyLimits {
        if let Some(clearance) = self.min_player_clearance_m
            && clearance.is_finite()
        {
            base.player_clearance_m = base.player_clearance_m.max(clearance);
        }
        if let Some(shell) = self.max_shell_injuries
            && shell.is_finite()
            && shell >= 0.0
        {
            base.max_shell_injuries = base.max_shell_injuries.min(shell);
        }
        if let Some(margin) = self.min_overheat_margin_k
            && margin.is_finite()
        {
            base.overheat_margin_k = base.overheat_margin_k.max(margin);
        }
        base
    }

    /// Checks whether a candidate 3D destination falls inside a forbidden system or avoid zone.
    pub fn check_destination(&self, solar_system_id: u64, point: [f64; 3]) -> Option<String> {
        if self.avoid_systems.contains(&solar_system_id) {
            return Some(format!(
                "solar system {solar_system_id} is listed in local overlay avoid_systems"
            ));
        }
        for zone in &self.avoid_zones {
            if let Some(sys) = zone.solar_system_id
                && sys != solar_system_id
            {
                continue;
            }
            let d = norm(sub(point, zone.position));
            if d <= zone.radius_m {
                return Some(format!(
                    "destination is {:.1} km from local avoid zone \"{}\" (radius {:.1} km)",
                    d / 1000.0,
                    zone.name,
                    zone.radius_m / 1000.0
                ));
            }
        }
        None
    }

    /// Checks a live safety snapshot against forbidden systems, avoid pilots, and avoid zones.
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
        for p in &snap.nearby_players {
            if self
                .avoid_pilots
                .iter()
                .any(|bad| bad.eq_ignore_ascii_case(&p.name))
            {
                reasons.push(format!(
                    "avoided pilot \"{}\" detected {:.1} km away",
                    p.name,
                    p.distance_m / 1000.0
                ));
            }
        }
        reasons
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

/// Loads the local overlay from `path` (TOML or JSON). Returns `Default` when missing.
pub fn load_overlay_from(path: &Path) -> Result<LocalOverlay> {
    if !path.exists() {
        return Ok(LocalOverlay::default());
    }
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("reading local overlay {}", path.display()))?;
    if path.extension().and_then(|e| e.to_str()) == Some("json") {
        serde_json::from_str(&text)
            .with_context(|| format!("parsing JSON overlay {}", path.display()))
    } else {
        toml::from_str(&text).with_context(|| format!("parsing TOML overlay {}", path.display()))
    }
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

/// Loads the default local persistent `Atlas` if present, else returns an empty `Atlas`.
pub fn load_default_atlas() -> Result<ghost_world::Atlas> {
    let path = default_atlas_path()?;
    ghost_world::Atlas::load(&path)
}

/// Saves `atlas` atomically to the default local atlas path.
pub fn save_default_atlas(atlas: &ghost_world::Atlas) -> Result<PathBuf> {
    let path = default_atlas_path()?;
    atlas.save(&path)?;
    Ok(path)
}

/// Saves `overlay` to `path` as TOML, creating parent directories if needed.
pub fn save_overlay_to(path: &Path, overlay: &LocalOverlay) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("creating overlay directory {}", parent.display()))?;
    }
    let text = toml::to_string_pretty(overlay).context("serializing local overlay")?;
    std::fs::write(path, text)
        .with_context(|| format!("writing local overlay {}", path.display()))
}

/// Returns a commented starter `overlay.toml` template that pilots can customize locally.
pub fn starter_overlay_toml() -> &'static str {
    "# Local private gmind overlay (never shared or touched by mission import).\n\
     # This file can only tighten compiled safety limits, never loosen them.\n\
     \n\
     # min_player_clearance_m = 25000.0\n\
     # max_shell_injuries = 30.0\n\
     # min_overheat_margin_k = 50.0\n\
     \n\
     # Scopes considered routine by `gmind explain` (higher scopes are highlighted).\n\
     routine_scopes = [\"observe\", \"nav\"]\n\
     \n\
     # avoid_pilots = []\n\
     # avoid_systems = []\n\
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
        // 10 K is looser than default 50 K margin, so default 50 K must be preserved.
        assert_eq!(tightened.overheat_margin_k, 50.0);

        let hit = overlay.check_destination(30000001, [12_200.0, 0.0, 0.0]);
        assert!(hit.unwrap().contains("Known Camp"));
        assert!(overlay.check_destination(30000002, [12_200.0, 0.0, 0.0]).is_none());
    }
}

//! External target shield readings (`ghost.shields.v1`).
//!
//! Reads a local JSON file updated by an external observer and resolves each visible player ship's
//! shield state (`raised`, `lowered`, `off`, `none`, or `unknown`), reading age, and remaining
//! power duration. Missing entries, missing or unreadable files, and entries older than
//! [`MAX_SHIELD_AGE_MS`] resolve to [`ShieldState::Unknown`] and never block an attack.

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::SystemTime;

/// Expected schema identifier for target shield readings files.
pub const SHIELDS_SCHEMA: &str = "ghost.shields.v1";
/// Default sibling filename beside `overlay.toml`.
pub const SHIELDS_FILE: &str = "shields.json";
/// Maximum age (ms) of an individual entry's `read_ms` before it counts as `unknown`.
pub const MAX_SHIELD_AGE_MS: u64 = 30_000;
/// Maximum accepted size of a shield readings JSON document (256 KiB).
pub const MAX_SHIELDS_FILE_BYTES: usize = 256 * 1024;

/// Shield state reported for a player ship.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShieldState {
    Raised,
    Lowered,
    Off,
    None,
    #[default]
    Unknown,
}

impl ShieldState {
    pub fn parse_raw(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "raised" => Self::Raised,
            "lowered" => Self::Lowered,
            "off" => Self::Off,
            "none" => Self::None,
            _ => Self::Unknown,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Raised => "raised",
            Self::Lowered => "lowered",
            Self::Off => "off",
            Self::None => "none",
            Self::Unknown => "unknown",
        }
    }

    pub fn is_raised(self) -> bool {
        self == Self::Raised
    }
}

/// One ship entry inside a `ghost.shields.v1` JSON file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShieldEntry {
    pub pilot_id: u64,
    pub ship: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub item_id: Option<String>,
    pub shield: String,
    pub read_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub power_until_ms: Option<u64>,
}

/// Parsed `ghost.shields.v1` JSON file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShieldReadingsFile {
    pub schema: String,
    pub written_ms: u64,
    #[serde(default)]
    pub ships: Vec<ShieldEntry>,
}

/// Validated `ghost.shields.v1` payload parser (used for both local files and relay deliveries).
pub fn parse_shield_readings(text: &str) -> Result<ShieldReadingsFile> {
    ensure!(
        text.len() <= MAX_SHIELDS_FILE_BYTES,
        "shield readings exceed {} bytes",
        MAX_SHIELDS_FILE_BYTES
    );
    let parsed: ShieldReadingsFile =
        serde_json::from_str(text).context("parsing ghost.shields.v1 JSON")?;
    ensure!(
        parsed.schema == SHIELDS_SCHEMA,
        "unsupported shield readings schema \"{}\" (expected \"{SHIELDS_SCHEMA}\")",
        parsed.schema
    );
    Ok(parsed)
}

/// Resolved shield reading for one observed player ship at a given wall-clock instant.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TargetShieldReading {
    pub state: ShieldState,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub age_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub power_left_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub read_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub power_until_ms: Option<u64>,
}

impl TargetShieldReading {
    pub fn unknown() -> Self {
        Self {
            state: ShieldState::Unknown,
            age_s: None,
            power_left_s: None,
            read_ms: None,
            power_until_ms: None,
        }
    }

    /// Compact human-readable summary showing state, reading age, and remaining power duration.
    pub fn summary(&self) -> String {
        if self.state == ShieldState::Unknown {
            return match self.age_s {
                Some(age) => format!("unknown (stale {:.0}s)", age),
                None => "unknown".to_owned(),
            };
        }
        let mut parts = Vec::with_capacity(2);
        if let Some(age) = self.age_s {
            if age < 10.0 {
                parts.push(format!("age {age:.1}s"));
            } else {
                parts.push(format!("age {age:.0}s"));
            }
        }
        if let Some(left) = self.power_left_s {
            parts.push(format!("power {}", format_duration_compact(left)));
        } else if matches!(self.state, ShieldState::Raised | ShieldState::Lowered) {
            parts.push("power unknown".to_owned());
        }
        if parts.is_empty() {
            self.state.as_str().to_owned()
        } else {
            format!("{} ({})", self.state.as_str(), parts.join(", "))
        }
    }
}

fn format_duration_compact(secs: f64) -> String {
    let total = if secs.is_finite() && secs > 0.0 {
        secs.floor() as u64
    } else {
        0
    };
    if total >= 86_400 {
        let days = total / 86_400;
        let hours = (total % 86_400) / 3_600;
        format!("{days}d {hours}h")
    } else if total >= 3_600 {
        let hours = total / 3_600;
        let mins = (total % 3_600) / 60;
        format!("{hours}h {mins}m")
    } else if total >= 60 {
        let mins = total / 60;
        let rem = total % 60;
        format!("{mins}m {rem}s")
    } else {
        format!("{total}s")
    }
}

impl ShieldReadingsFile {
    /// Looks up one player ship by both `pilot_id` and `ship` name at `now_ms`.
    /// Entries older than [`MAX_SHIELD_AGE_MS`] resolve to `unknown` regardless of `written_ms`.
    pub fn lookup(&self, pilot_id: u64, ship_name: &str, now_ms: u64) -> TargetShieldReading {
        let wanted = ship_name.trim();
        if wanted.is_empty() {
            return TargetShieldReading::unknown();
        }
        let Some(entry) = self
            .ships
            .iter()
            .filter(|e| e.pilot_id == pilot_id && e.ship.trim().eq_ignore_ascii_case(wanted))
            .max_by_key(|e| e.read_ms)
        else {
            return TargetShieldReading::unknown();
        };
        let age_ms = now_ms.saturating_sub(entry.read_ms);
        let age_s = (age_ms as f64 / 100.0).round() / 10.0;
        if age_ms > MAX_SHIELD_AGE_MS {
            return TargetShieldReading {
                state: ShieldState::Unknown,
                age_s: Some(age_s),
                power_left_s: None,
                read_ms: Some(entry.read_ms),
                power_until_ms: None,
            };
        }
        let state = ShieldState::parse_raw(&entry.shield);
        let power_left_s = entry
            .power_until_ms
            .map(|until| (until.saturating_sub(now_ms) as f64 / 1000.0).floor());
        TargetShieldReading {
            state,
            age_s: Some(age_s),
            power_left_s,
            read_ms: Some(entry.read_ms),
            power_until_ms: entry.power_until_ms,
        }
    }
}

#[derive(Debug, Default)]
struct CachedShields {
    stamp: Option<(Option<SystemTime>, u64)>,
    readings: Option<ShieldReadingsFile>,
}

/// Live local file reader for `ghost.shields.v1` target shield readings.
#[derive(Debug)]
pub struct ShieldFeed {
    path: PathBuf,
    cache: Mutex<CachedShields>,
}

impl PartialEq for ShieldFeed {
    fn eq(&self, other: &Self) -> bool {
        self.path == other.path
    }
}

impl ShieldFeed {
    pub fn new(path: PathBuf) -> Self {
        Self {
            path,
            cache: Mutex::new(CachedShields::default()),
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Resolves the shield readings path from CLI override, overlay config, `GMIND_SHIELDS`, or
    /// the sibling `shields.json` beside `overlay.toml`.
    pub fn resolve_path(
        cli: Option<&Path>,
        overlay_shields: Option<&str>,
        overlay_path: Option<&Path>,
    ) -> Option<PathBuf> {
        if let Some(p) = cli {
            return Some(p.to_path_buf());
        }
        if let Some(raw) = overlay_shields.map(str::trim).filter(|s| !s.is_empty()) {
            let p = PathBuf::from(raw);
            if p.is_absolute() {
                return Some(p);
            }
            if let Some(parent) = overlay_path.and_then(Path::parent)
                && !parent.as_os_str().is_empty()
            {
                return Some(parent.join(p));
            }
            return Some(p);
        }
        if let Some(env_path) = std::env::var_os("GMIND_SHIELDS").filter(|v| !v.is_empty()) {
            return Some(PathBuf::from(env_path));
        }
        if let Some(ov) = overlay_path {
            return Some(ov.with_file_name(SHIELDS_FILE));
        }
        crate::overlay::default_overlay_path()
            .ok()
            .map(|ov| ov.with_file_name(SHIELDS_FILE))
    }

    /// Reloads the file only when its `(mtime, len)` metadata changes, then looks up the ship.
    pub fn lookup(&self, pilot_id: u64, ship_name: &str, now_ms: u64) -> TargetShieldReading {
        let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(meta) = std::fs::metadata(&self.path) else {
            cache.stamp = None;
            cache.readings = None;
            return TargetShieldReading::unknown();
        };
        let stamp = (meta.modified().ok(), meta.len());
        if cache.stamp != Some(stamp) {
            match std::fs::read_to_string(&self.path)
                .ok()
                .and_then(|text| parse_shield_readings(&text).ok())
            {
                Some(parsed) => {
                    cache.stamp = Some(stamp);
                    cache.readings = Some(parsed);
                }
                None => {
                    cache.stamp = None;
                    cache.readings = None;
                }
            }
        }
        cache
            .readings
            .as_ref()
            .map(|f| f.lookup(pilot_id, ship_name, now_ms))
            .unwrap_or_else(TargetShieldReading::unknown)
    }

    /// Reads the file unconditionally from disk right now (bypassing mtime cache) and looks up the ship.
    pub fn lookup_fresh(&self, pilot_id: u64, ship_name: &str, now_ms: u64) -> TargetShieldReading {
        let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        let stamp = std::fs::metadata(&self.path)
            .ok()
            .map(|meta| (meta.modified().ok(), meta.len()));
        match std::fs::read_to_string(&self.path)
            .ok()
            .and_then(|text| parse_shield_readings(&text).ok())
        {
            Some(parsed) => {
                cache.stamp = stamp;
                let reading = parsed.lookup(pilot_id, ship_name, now_ms);
                cache.readings = Some(parsed);
                reading
            }
            None => {
                cache.stamp = None;
                cache.readings = None;
                TargetShieldReading::unknown()
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parses_matches_pilot_and_ship_handles_null_item_id_and_staleness() {
        let now = 1_800_000_050_000u64;
        let payload = json!({
            "schema": "ghost.shields.v1",
            "written_ms": now,
            "ships": [
                {
                    "pilot_id": 42001,
                    "ship": "Assembly #9E-D754",
                    "item_id": "1000000000001",
                    "shield": "raised",
                    "read_ms": now - 2_400,
                    "power_until_ms": now + 3_660_000
                },
                {
                    "pilot_id": 42002,
                    "ship": "Renamed Hull",
                    "item_id": null,
                    "shield": "lowered",
                    "read_ms": now - 5_000,
                    "power_until_ms": null
                },
                {
                    "pilot_id": 42003,
                    "ship": "Stale Hull",
                    "item_id": "1000000000003",
                    "shield": "raised",
                    "read_ms": now - 31_000,
                    "power_until_ms": now + 900_000
                },
                {
                    "pilot_id": 42004,
                    "ship": "No Shield",
                    "shield": "none",
                    "read_ms": now - 1_000,
                    "power_until_ms": null
                }
            ]
        });
        let parsed = parse_shield_readings(&payload.to_string()).unwrap();

        let raised = parsed.lookup(42001, "Assembly #9E-D754", now);
        assert_eq!(raised.state, ShieldState::Raised);
        assert_eq!(raised.age_s, Some(2.4));
        assert_eq!(raised.power_left_s, Some(3_660.0));
        assert_eq!(raised.summary(), "raised (age 2.4s, power 1h 1m)");

        // Both pilot_id and ship name must match.
        assert_eq!(parsed.lookup(42001, "Other Hull", now).state, ShieldState::Unknown);
        assert_eq!(parsed.lookup(99999, "Assembly #9E-D754", now).state, ShieldState::Unknown);

        // Null item_id still matches cleanly on (pilot_id, ship).
        let renamed = parsed.lookup(42002, "renamed hull", now);
        assert_eq!(renamed.state, ShieldState::Lowered);
        assert_eq!(renamed.power_left_s, None);
        assert_eq!(renamed.summary(), "lowered (age 5.0s, power unknown)");

        // Entry older than 30 s becomes unknown even though written_ms is current.
        let stale = parsed.lookup(42003, "Stale Hull", now);
        assert_eq!(stale.state, ShieldState::Unknown);
        assert_eq!(stale.age_s, Some(31.0));
        assert_eq!(stale.power_left_s, None);
        assert_eq!(stale.summary(), "unknown (stale 31s)");

        let none = parsed.lookup(42004, "No Shield", now);
        assert_eq!(none.state, ShieldState::None);
        assert_eq!(none.summary(), "none (age 1.0s)");
    }

    #[test]
    fn shield_feed_reloads_fresh_and_fails_open_on_missing_or_corrupt_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("shields.json");
        let feed = ShieldFeed::new(path.clone());
        let now = 1_800_000_100_000u64;

        // Missing file -> unknown.
        assert_eq!(feed.lookup(42001, "Hull A", now).state, ShieldState::Unknown);

        // Raised reading on disk.
        let raised = json!({
            "schema": "ghost.shields.v1",
            "written_ms": now,
            "ships": [{"pilot_id": 42001, "ship": "Hull A", "shield": "raised", "read_ms": now - 1_000, "power_until_ms": now + 600_000}]
        });
        std::fs::write(&path, raised.to_string()).unwrap();
        assert_eq!(feed.lookup(42001, "Hull A", now).state, ShieldState::Raised);

        // Same-size overwrite to "lowerd" / "off" or different state read via lookup_fresh.
        let lowered = json!({
            "schema": "ghost.shields.v1",
            "written_ms": now + 500,
            "ships": [{"pilot_id": 42001, "ship": "Hull A", "shield": "lowered", "read_ms": now + 500, "power_until_ms": now + 600_000}]
        });
        std::fs::write(&path, lowered.to_string()).unwrap();
        assert_eq!(feed.lookup_fresh(42001, "Hull A", now + 1_000).state, ShieldState::Lowered);

        // Corrupt JSON fails open to unknown.
        std::fs::write(&path, "{broken").unwrap();
        assert_eq!(feed.lookup_fresh(42001, "Hull A", now + 1_000).state, ShieldState::Unknown);
    }

    #[test]
    fn rejects_wrong_schema() {
        let bad = json!({"schema": "ghost.shields.v9", "written_ms": 0, "ships": []});
        assert!(parse_shield_readings(&bad.to_string()).is_err());
    }
}

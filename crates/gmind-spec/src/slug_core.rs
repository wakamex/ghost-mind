//! Railgun Slug policy, recipe IDs, and inventory counter shared across crates.

use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const SLUG_PRINT: &str = "P1:slug_print";
pub const RAILGUN_SLUG_TYPE_ID: u64 = 98687;
pub const RAILGUN_SLUG_NAME: &str = "Railgun Slug";
pub const RECIPE_RAILGUN_SLUG_ID: u64 = 287;
pub const RECIPE_ROUND_CHARGE_SLUG_ID: u64 = 57;
pub const RECIPE_PROJECTILE_ID: u64 = 72;
pub const RECIPE_PROPELLANT_GRAIN_ID: u64 = 71;
pub const RECIPE_STRUCTURAL_PLATE_ID: u64 = 69;
pub const SLUGS_PER_R287_RUN: u32 = 50;

/// Local pilot Railgun Slug floor policy configured under `[slugs]` in `overlay.toml`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SlugPolicy {
    /// Minimum Railgun Slugs aboard (loaded in weapons plus spare in cargo).
    /// `None` or `Some(0)` disables the floor.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_slugs: Option<u32>,
    /// Materials that background slug printing must leave untouched (for example `["Platinoids", "Tetrataenite"]`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub keep: Vec<String>,
}

impl SlugPolicy {
    pub fn effective_min_slugs(&self) -> Option<u32> {
        self.min_slugs.filter(|&n| n > 0)
    }
}

/// Live Railgun Slug inventory split across loaded weapons and spare cargo.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlugCount {
    pub loaded: u32,
    pub spare: u32,
    pub total: u32,
}

fn is_railgun_slug(entry: &Value) -> bool {
    entry["type_id"].as_u64() == Some(RAILGUN_SLUG_TYPE_ID)
        || entry["type_name"]
            .as_str()
            .is_some_and(|name| name.eq_ignore_ascii_case(RAILGUN_SLUG_NAME))
}

/// Counts Railgun Slugs loaded in fitted weapons (`list_modules`) plus spare in cargo (`list_cargo`).
/// Works whether weapons are online or offline.
pub fn count_slugs_aboard(modules: Option<&Value>, cargo: &Value) -> SlugCount {
    let loaded_f: f64 = modules
        .and_then(|m| m["modules"].as_array())
        .into_iter()
        .flatten()
        .filter_map(|m| m.get("charge"))
        .filter(|charge| is_railgun_slug(charge))
        .filter_map(|charge| charge["quantity"].as_f64())
        .filter(|qty| qty.is_finite() && *qty > 0.0)
        .sum();
    let spare_f: f64 = cargo["items"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|item| is_railgun_slug(item))
        .filter_map(|item| item["quantity"].as_f64())
        .filter(|qty| qty.is_finite() && *qty > 0.0)
        .sum();
    let loaded = loaded_f.floor().max(0.0) as u32;
    let spare = spare_f.floor().max(0.0) as u32;
    SlugCount { loaded, spare, total: loaded.saturating_add(spare) }
}

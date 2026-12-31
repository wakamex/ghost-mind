//! Jettison keep/drop rules shared by steps, overlays, and docking/looting executors.

use crate::mission::format_amounts;
use anyhow::{Result, bail};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// aboard. They are bulky and easy to get again.
pub const JUNK: [(&str, f64); 10] = [
    ("Emergency Container", 0.0),
    ("Iron sulfide", 0.0),
    ("Silica", 1_000.0),
    ("Serpentine", 0.0),
    ("Olivine", 60_000.0),
    ("Pyroxene", 10_000.0),
    ("Feldspar", 1_000.0),
    ("Carbon", 10_000.0),
    ("Organics", 20_000.0),
    ("Water", 15_000.0),
];
/// What goes after all of these, and only as much of it as the next loot needs room: metal, and Debris, of which ten
/// pieces refine into a tonne of metal and more. Whatever is not named in either list stays, such as rare loot, lenses,
/// salves, fuel and modules.
pub const METAL: [(&str, f64); 4] =
    [("Nickel-iron", 80_000.0), ("Copper", 80_000.0), ("Debris", 0.0), ("Cargo Debris", 0.0)];

/// All goods that a ship may throw out, in the order in which they go.
pub fn goods() -> impl Iterator<Item = (&'static str, f64)> {
    JUNK.into_iter().chain(METAL)
}

/// How much of these goods a ship keeps at least when it throws some out, by their names. It keeps no less than it does
/// anyway.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(try_from = "BTreeMap<String, f64>")]
pub struct Keep(pub BTreeMap<String, f64>);

impl TryFrom<BTreeMap<String, f64>> for Keep {
    type Error = anyhow::Error;

    /// Refuses a name that would keep nothing, such as one with a slip in it.
    fn try_from(amounts: BTreeMap<String, f64>) -> Result<Self> {
        for (name, amount) in &amounts {
            if !goods().any(|(good, _)| good == name) {
                let goods = goods().map(|(good, _)| good).collect::<Vec<_>>().join(", ");
                bail!("`keep` names {name:?}, which no ship throws out. It takes these goods: {goods}");
            }
            if amount.is_nan() || *amount < 0.0 {
                bail!("`keep` says {amount} of {name:?}: give an amount, such as 5000");
            }
        }
        Ok(Self(amounts))
    }
}

impl fmt::Display for Keep {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&format_amounts(&self.0))
    }
}

impl Keep {
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Whether `type_name` is explicitly protected in this keep table.
    pub fn contains(&self, type_name: &str) -> bool {
        self.0.contains_key(type_name)
    }

    /// Iterates `(good_name, min_amount)` entries in this keep table.
    pub fn iter(&self) -> impl Iterator<Item = (&str, f64)> {
        self.0.iter().map(|(name, &amount)| (name.as_str(), amount))
    }

    /// Keeps what `other` keeps as well.
    pub fn add(&mut self, other: &Self) {
        for (name, amount) in &other.0 {
            let kept = self.0.entry(name.clone()).or_default();
            *kept = kept.max(*amount);
        }
    }

    /// The place of a good among those that may go, the lowest first, and how much of it stays. `None` when none may go.
    pub fn rule(&self, type_name: &str) -> Option<(usize, f64)> {
        let (place, (_, stays)) = goods().enumerate().find(|(_, (good, _))| *good == type_name)?;
        let kept = self.0.get(type_name).copied().unwrap_or_default();
        Some((place, kept.max(stays)))
    }
}

/// Bulk goods from the jettisonable list that a round or overlay wants left behind (jettisoned even
/// when the hold still has free space, and with floor 0 when making room unless explicitly protected
/// by an owner's `[keep]` entry).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(try_from = "Vec<String>")]
pub struct DropGoods(pub BTreeSet<String>);

impl TryFrom<Vec<String>> for DropGoods {
    type Error = anyhow::Error;

    /// Refuses unknown goods or non-bulk items so typos and precious cargo can never be dropped.
    fn try_from(names: Vec<String>) -> Result<Self> {
        let mut set = BTreeSet::new();
        for raw in names {
            let name = raw.trim();
            if name.is_empty() {
                bail!("`drop` contains an empty good name");
            }
            if !goods().any(|(good, _)| good == name) {
                let allowed = goods().map(|(good, _)| good).collect::<Vec<_>>().join(", ");
                bail!("`drop` names {name:?}, which no ship throws out. It takes these goods: {allowed}");
            }
            set.insert(name.to_owned());
        }
        Ok(Self(set))
    }
}

impl fmt::Display for DropGoods {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let list: Vec<&str> = self.0.iter().map(String::as_str).collect();
        f.write_str(&list.join(","))
    }
}

impl DropGoods {
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn contains(&self, type_name: &str) -> bool {
        self.0.contains(type_name)
    }

    pub fn iter(&self) -> impl Iterator<Item = &str> {
        self.0.iter().map(String::as_str)
    }

    pub fn add(&mut self, other: &Self) {
        self.0.extend(other.0.iter().cloned());
    }

    pub fn clear(&mut self) {
        self.0.clear();
    }
}


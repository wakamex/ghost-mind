//! What our kills leave: whether the ship loots it, and how it learns of a kill, whoever gave the order to fire.

use crate::daemon_core::signals::parse_combat_game_message;
use crate::raid;
use crate::safety::{NearbyShipSummary, SafetyLimits, SafetySnapshot};
use crate::track::place_in_view;
use anyhow::{Result, bail};
use ghost_world::shapes::{norm, sub};
use gmind_client::{GhostClient, KillLeft, Listed, Struck};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::HashSet;
use std::time::Duration;
use tokio::time::Instant;

/// What a destroyed ship leaves lies within so far of where a slug met it, in m.
pub const LEFT_WITHIN_M: f64 = 1_000.0;
/// It is looked for no farther than this from where the ship was last seen, however fast that flew, in m.
const SEARCH_MAX_M: f64 = 5_000.0;
/// A ship that the game no longer lists was destroyed by us only if we hit it so shortly before it was last seen.
const HIT_COUNTS: Duration = Duration::from_secs(20);
/// How long the place of a ship that we hit is taken as known before the game is asked again.
const PLACE_HOLDS: Duration = Duration::from_secs(10);
/// The game lists ships from farther away than this, in m, so one that vanishes within it is gone.
const LISTED_WITHIN_M: f64 = 100_000.0;
/// How many ships that we may have hit are followed at a time, the nearest first.
const FOLLOWS: usize = 6;

/// Whether the ship loots what its kills leave, from how far away, and for how long it tries. Written as `true`, `false`,
/// or a table with `within_m`, `within_s` or both.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(try_from = "Written", into = "Written")]
#[schemars(with = "Written")]
pub struct LootKills {
    pub on: bool,
    pub within_m: f64,
    pub within_s: f64,
}

impl Default for LootKills {
    fn default() -> Self {
        Self { on: true, within_m: 50_000.0, within_s: 600.0 }
    }
}

impl LootKills {
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }
}

#[derive(Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
enum Written {
    Switch(bool),
    Limits(Limits),
}

#[derive(Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Limits {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    within_m: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    within_s: Option<f64>,
}

impl TryFrom<Written> for LootKills {
    type Error = anyhow::Error;

    fn try_from(written: Written) -> Result<Self> {
        let usual = Self::default();
        let limits = match written {
            Written::Switch(on) => return Ok(Self { on, ..usual }),
            Written::Limits(limits) => limits,
        };
        for (name, limit) in [("within_m", limits.within_m), ("within_s", limits.within_s)] {
            if let Some(limit) = limit
                && !(limit.is_finite() && limit > 0.0)
            {
                bail!("loot_kills.{name} must be above 0, got {limit}; `loot_kills = false` turns it off");
            }
        }
        Ok(Self {
            on: true,
            within_m: limits.within_m.unwrap_or(usual.within_m),
            within_s: limits.within_s.unwrap_or(usual.within_s),
        })
    }
}

impl From<LootKills> for Written {
    fn from(set: LootKills) -> Self {
        let usual = LootKills::default();
        if !set.on || set.is_default() {
            return Self::Switch(set.on);
        }
        Self::Limits(Limits {
            within_m: (set.within_m != usual.within_m).then_some(set.within_m),
            within_s: (set.within_s != usual.within_s).then_some(set.within_s),
        })
    }
}

/// Keeps where the ships are that ours has just hit, and books each as a kill once the game lists it no longer. The
/// game's message of a hit names the kind of a raider or the pilot of a player's ship, whoever gave the order to fire:
/// a drill, the daemon, a cutting laser or the pilot by hand. So of several raiders of the kind that was hit, any that
/// vanishes counts, and only what lies there then tells.
pub async fn note_kills(client: &mut impl GhostClient, snap: &SafetySnapshot, limits: &SafetyLimits) {
    let Some(here) = snap.position else { return };
    let messages = client.recent_events("game_message", HIT_COUNTS).unwrap_or_default();
    let hits: Vec<String> = messages.iter().filter_map(|message| whom_we_hit(&message["payload"])).collect();
    let (now, system) = (Instant::now(), snap.solar_system_id);
    let is_partner = |ship: &NearbyShipSummary| limits.spars_with.as_deref() == Some(ship.ball_id.as_str());
    let mut listed: Vec<&NearbyShipSummary> =
        snap.npcs.iter().chain(&snap.all_players).filter(|ship| !ship.friend && !is_partner(ship)).collect();
    listed.sort_by(|a, b| a.distance_m.total_cmp(&b.distance_m));
    let told_as = |ship: &NearbyShipSummary| if ship.npc { ship.type_name.clone() } else { ship.name.clone() };
    let is_listed = |id: &str| listed.iter().any(|ship| ship.ball_id == id);
    // The ships that are gone, each with its last known place. One that a single hit destroyed has none.
    let (gone, followed) = {
        let Some(mut kept) = client.kept() else { return };
        let seen = listed.iter().map(|ship| {
            let what = Listed { name: told_as(ship), type_name: ship.type_name.clone(), solar_system_id: system };
            (ship.ball_id.clone(), what)
        });
        let before = std::mem::replace(&mut kept.listed, seen.collect());
        if hits.is_empty() && kept.struck.is_empty() {
            return;
        }
        let mut gone: Vec<(String, String, Option<Struck>)> = Vec::new();
        for (ball_id, struck) in std::mem::take(&mut kept.struck) {
            if !is_listed(&ball_id) {
                if struck.solar_system_id == system {
                    gone.push((ball_id, struck.type_name.clone(), Some(struck)));
                }
            } else if struck.seen.elapsed() < PLACE_HOLDS {
                kept.struck.insert(ball_id, struck);
            }
        }
        for (ball_id, was) in before {
            let is_gone = was.solar_system_id == system && !is_listed(&ball_id) && hits.contains(&was.name);
            if is_gone && !gone.iter().any(|(id, ..)| *id == ball_id) {
                gone.push((ball_id, was.type_name, None));
            }
        }
        gone.retain(|(id, ..)| !kept.kills.iter().any(|kill| kill.ball_id == *id));
        (gone, kept.struck.keys().cloned().collect::<HashSet<String>>())
    };
    for (ball_id, type_name, struck) in gone.into_iter().take(FOLLOWS) {
        // The game still tells for a while where a destroyed ship was.
        let told = place_in_view(client, &json!({"ball_id": ball_id}), here).await;
        let (at, within_m) = match (told, struck) {
            (Some(at), _) => (at, LEFT_WITHIN_M),
            (None, Some(struck)) => {
                let flown_m = struck.mps * now.duration_since(struck.seen).as_secs_f64();
                (struck.at, (LEFT_WITHIN_M + flown_m).min(SEARCH_MAX_M))
            }
            (None, None) => continue,
        };
        if norm(sub(at, here)) > LISTED_WITHIN_M {
            continue;
        }
        if let Some(mut kept) = client.kept() {
            kept.kills.push(KillLeft { ball_id, type_name, at, within_m, solar_system_id: system, since: now });
        }
    }
    let was_hit = |ship: &&NearbyShipSummary| hits.contains(&told_as(ship));
    let mut asked = HashSet::new();
    let follow = listed.iter().copied().filter(was_hit).filter(|ship| asked.insert(&ship.ball_id)).take(FOLLOWS);
    for ship in follow.filter(|ship| !followed.contains(&ship.ball_id)) {
        let Some(at) = place_in_view(client, &json!({"ball_id": ship.ball_id}), here).await else { continue };
        let mps = if ship.speed_known { ship.speed_mps } else { raid::top_mps(&ship.type_name) };
        let struck = Struck { type_name: ship.type_name.clone(), at, mps, solar_system_id: system, seen: now };
        if let Some(mut kept) = client.kept() {
            kept.struck.insert(ship.ball_id.clone(), struck);
        }
    }
}

/// Whom a hit of ours met, as the game names it: the kind of a raider, or the pilot of a player's ship, whose tribe and
/// ship follow in brackets. `None` for any other message.
fn whom_we_hit(payload: &serde_json::Value) -> Option<String> {
    let told = parse_combat_game_message(payload)?;
    let whom = told["target_type"].as_str().filter(|_| told["direction"] == "dealt" && told["hit"] == true)?;
    Some(whom.split(" [").next().unwrap_or(whom).to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    #[test]
    fn the_setting_is_a_switch_or_limits_and_reads_back_as_it_was_written() {
        let usual = LootKills::default();
        for (written, set) in [
            (json!(true), usual),
            (json!(false), LootKills { on: false, ..usual }),
            (json!({"within_m": 20_000.0}), LootKills { within_m: 20_000.0, ..usual }),
            (json!({"within_m": 20_000.0, "within_s": 60.0}), LootKills { on: true, within_m: 20_000.0, within_s: 60.0 }),
        ] {
            let parsed: LootKills = serde_json::from_value(written.clone()).unwrap();
            assert_eq!(parsed, set, "{written}");
            assert_eq!(serde_json::to_value(set).unwrap(), written);
        }
        for refused in [json!({"within_m": 0}), json!({"within_s": -1}), json!({"within_km": 20}), json!("no")] {
            assert!(serde_json::from_value::<LootKills>(refused.clone()).is_err(), "{refused}");
        }
    }

    #[test]
    fn a_hit_of_ours_names_the_kind_of_a_raider_or_the_pilot() {
        let whom = |text: &str| whom_we_hit(&json!({"kind": "combat", "text": text}));
        assert_eq!(whom("4 to Ostler - Cutting Laser - Hits").as_deref(), Some("Ostler"));
        assert_eq!(whom("570 to Raider [Assembly][TAG](Assembly) - Railgun - Hits").as_deref(), Some("Raider"));
        for other in ["41 from Frail Mycena - Penetrates", "Frail Mycena misses you completely"] {
            assert_eq!(whom(other), None, "{other}");
        }
        assert_eq!(whom_we_hit(&json!({"kind": "notify", "text": "4 to Ostler - Cutting Laser - Hits"})), None::<String>);
        assert_eq!(whom_we_hit(&Value::Null), None);
    }
}

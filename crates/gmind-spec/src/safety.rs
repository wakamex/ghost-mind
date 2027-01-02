//! Preflight, in-flight safety gate, and live `ghost-world` backup planner.
//!
//! Converts live ship telemetry (plus live sun, occluder, and cargo state) into
//! `ghost_world::WorldState`, checks preflight and in-flight safety invariants, certifies actions
//! with `ghost_world::safety_filter`, and selects `BackupPlan` escape trajectories when preempted.

use crate::daemon_core::is_incoming_combat_hit;
use crate::duel::DuelPolicy;
use crate::industry_types::repaired_in_s;
use crate::industry_types::{just_inoculated, just_salved};
use crate::friends::{Partner, know_tribe, set_friends_apart};
use crate::fuel::{missing_whole_tank, tank_fuel_capacity_kg, tank_fuel_kg};
use crate::group_fire::{self, Arms, Company, Exposure, Stronger};
use crate::overlay::{AvoidZone, LocalOverlay, PilotProfile, PilotThreatAction};
use crate::raid::{self, Raid, Target};
use crate::resolve::{
    add, centre_told, norm, normalize, object_ball_id, parse_vec3, reach_told, scale, shades_behind, sub,
};
use crate::run_options::{RunOptions, on_heap};
use crate::shields::{ShieldFeed, TargetShieldReading};
use crate::sightings::Sightings;
use anyhow::{Context, Result};
use ghost_world::cast::ESCAPE_LEAP_MIN_CAP_MJ;
use ghost_world::leap::{LeapShipParams, leaps_drain_mw};
use ghost_world::safety_filter::{
    BEAM_FIRE_PLAYER_MASK_M, BackupPlan, ChainState, LiveOccluder, NearbyPlayer, NearbyRaider, ProposedAction,
    SafetyCalibration, SafetyContact, SafetyDecision, ThreatSnapshot, WorldState, check_beam_corridor,
    evaluate_safety_filter,
};
use ghost_world::shadow::ShadowCandidate;
use ghost_world::shapes::parse_id_string;
use ghost_world::thermal::is_sunlight;
use gmind_client::{GameError, GhostClient, KeptReply, MAX_BATCH_CALLS, RaiderRange};
use serde::Serialize;
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::future::{Future, poll_fn};
use std::pin::Pin;
use std::sync::Arc;
use std::task::Poll;
use std::time::Duration;
use tokio::time::Instant;

/// Close-range hard clearance floor (m) enforced even when `parked_ok` is enabled (matching
/// `ghost-world`'s 5 km beam-fire mask and `ContactTracker`'s close-range evade floor).
pub const PARKED_OK_CLOSE_FLOOR_M: f64 = 5_000.0;

/// Safety thresholds enforced before and during a mission.
///
/// The distances to other players and the parked-player rules decide only where
/// [`SafetySnapshot::danger`] does not.
#[derive(Debug, Clone, PartialEq)]
pub struct SafetyLimits {
    /// Minimum distance in metres to any other player ship.
    pub player_clearance_m: f64,
    /// Whether distances decide even while the Leap could get the ship away, because the pilot's overlay
    /// asks for more distance than the default.
    pub keep_distance: bool,
    /// How far in metres from every ship that somebody else flies a cast starts that is not to take them along. A cast
    /// takes along whoever is right beside the ship, and nobody can take it back once its charge is over.
    pub cast_clearance_m: f64,
    /// How far in metres the farthest weapon reaches. Whoever attacks or locks the ship from farther away is only
    /// watched until a shot hits. The farthest hit in ten days of logs came from 68 km, and a player's ship locks up to
    /// 100 km far.
    pub weapon_reach_m: f64,
    /// Whether raiders who could kill the ship before a cast gets it away are a reason to leave even before they
    /// attack. Only for a harvest that has not cut anything yet, and for steps that extract, take or loot.
    pub flee_raiders: bool,
    /// Whether raiders who could not are no reason to leave even when they hit: for every step and at rest, except
    /// during escapes, spars, `break_on_lock` drills, and at the end of a standalone run.
    pub stands_raiders: bool,
    /// Whether every raider who attacks or locks the ship and could take a hull point from where they are is a reason to
    /// leave, also when they could not kill it. Only while the ship gets away, and for a mission from a drill on that
    /// breaks off at a lock.
    pub flees_locks: bool,
    /// Shell injuries above which the pilot wants no flight to start. None by default: each flight is judged by whether the
    /// Shell survives it, with the injuries it has.
    pub max_shell_injuries: f64,
    /// External temperature (K) at or above which the ship is treated as sunlit.
    pub sunlit_k: f64,
    /// Optional character ID of our own pilot so second owned hulls (e.g. a parked crowned-Shell
    /// ship reporting `pilot_id == self_character_id` or `owner_id == self_character_id`) are
    /// never mistaken for another player.
    pub self_character_id: Option<u64>,
    /// When `true`, flights, casts, and jumps tolerate parked non-hostile pilots
    /// (`speed_mps < CRAFT_PARKED_SPEED_MPS`) beyond `PARKED_OK_CLOSE_FLOOR_M` (5 km), while
    /// still refusing hostiles (`avoid_pilots` / `pilot_profiles`), moving/closing pilots,
    /// attackers/targeters, and any player within 5 km.
    pub parked_ok: bool,
    /// Optional per-step parked-player exception count from `MissionStep.risk.parked_ok` (e.g.
    /// `parked_ok: 12` on a local harvest mission). When `Some(limit)`, up to `limit` verified
    /// parked non-hostile players within `player_clearance_m` are tolerated even inside
    /// `PARKED_OK_CLOSE_FLOOR_M` (5 km), while moving players, hostiles, attackers, count > limit,
    /// and 3D beam-corridor violations remain refused.
    pub parked_ok_limit: Option<usize>,
    /// What other players shoot with, mirrored from `LocalOverlay::arms`.
    pub arms: Arc<Arms>,
    /// What other observers tell of the ships around, which completes what the game lists.
    pub sightings: Option<Arc<Sightings>>,
    /// External `ghost.shields.v1` target shield readings feed, when configured or present beside `overlay.toml`.
    pub shield_feed: Option<Arc<ShieldFeed>>,
    /// The pilot's own odds against other players and their ships, by which `when_attacked = "defend"` in the overlay
    /// fights back, and the ship leaves [stronger ones](Stronger) on sight.
    pub duel_policy: Option<Arc<DuelPolicy>>,
    /// The chance of losing the ship in a whole fight above which it leaves on sight.
    pub leave_on_sight_above: f64,
    /// Hostile pilot handles mirrored from `LocalOverlay::avoid_pilots` for tiered company checks.
    pub avoid_pilots: Vec<String>,
    /// Tiered pilot profiles mirrored from `LocalOverlay::pilot_profiles`.
    pub pilot_profiles: Vec<PilotProfile>,
    /// Whether the ship is inside a structure, through whose walls no Leap gets it away.
    pub indoors: bool,
    /// Whether the ship has a unit that repairs its own hull.
    pub has_repair_unit: bool,
    /// Whether the game has told what is fitted to the ship, and none of it is a weapon.
    pub is_unarmed: bool,
    /// How long the ship takes to turn right round, or 0 when nobody knows.
    pub turn_s: f64,
    /// The ship, by ball id, whose pilot has agreed with ours on a spar. It counts as a friend's, and its locks, its hits
    /// and what these do to the hull are no attack. Only for a step that spars, which also keeps this in its
    /// [progress](crate::arbiter::spars_with).
    pub spars_with: Option<String>,
    /// The ship, by ball id, that a drill broke off from by a line of its moves. It counts as one that locks ours, raider or
    /// player, and its attack as a reason to leave, until the escape has got the ship away. The drill names it in its
    /// [progress](crate::arbiter::breaks_off_from).
    pub breaks_off_from: Option<String>,
    /// The player whom the next `kite_drill` step is about to engage (character number and whether unarmed), resolved for
    /// this look only so a lock or overlay avoidance on that target does not stop the mission before the drill runs.
    pub pilot_target: Option<(u64, bool)>,
    /// Maximum `group_fire` death chance tolerated before escaping (default `MAX_DEATH_CHANCE`, 0.10;
    /// raised up to `MAX_ORDER_DEATH_CHANCE`, 1.0, by `overlay.toml` or a `kite_drill` with `max_death_chance`).
    pub max_death_chance: f64,
    /// The `max_death_chance` of a mission or the overlay for raiders, in every judgement about them. Unlike the one for
    /// players it holds during an escape too. `None` stands for `MAX_DEATH_CHANCE`, 0.10, and for `PROBABLE_LOSS`, 0.50,
    /// where an unarmed ship asks whether to leave those who close in before they open fire.
    pub max_raid_death_chance: Option<f64>,
    /// How much longer such a ship would go on with its work before it leaves, in seconds, when it works out that chance.
    /// At 0 it never leaves before they open fire.
    pub raider_outlook_s: f64,
    /// Whether the ship has cast gear that works, and so can lose it.
    pub has_cast_gear: bool,
    /// The chance of losing the cast gear by then above which such a ship leaves them too, in place of which a mission can
    /// set its own.
    pub max_gear_loss_chance: f64,
    /// True while the ship is actively in an armed player fight (ordered pilot attack, player hunt, or winning
    /// defensive duel). While fighting, a non-attacking newcomer does not pull the ship out of its fight unless
    /// they would probably beat us (`> 50%` loss in `duel_policy` or `> 50%` escape death chance in `group_fire`).
    pub in_fight: bool,
    /// When `true` (explicit `beside_parked: true` on `shield down` or `laid_cast`), stationary
    /// non-attacking player ships beyond 5 km with verified speed `< 5 m/s` are excluded from
    /// passive threat/group-fire refusal; any movement, lock, or attack still triggers refusal/escape.
    pub beside_parked: bool,
    /// When `true` (heat escape above the 800 K cast limit with no shade/motion escape available),
    /// helpful steps such as a short flight or cargo transfer are not aborted for heat while
    /// below critical hull temperature (`1,400 K`) and protected by a Thermal Salve or low grace.
    pub allow_hot_salved_step: bool,
}

impl SafetyLimits {
    /// Takes up a `max_death_chance` that somebody has set, for players and for raiders.
    pub fn accept_death_chance(&mut self, limit: f64) {
        (self.max_death_chance, self.max_raid_death_chance) = (limit, Some(limit));
    }

    /// Whether `ship` is the one that ours spars with.
    pub fn is_partner(&self, ship: &NearbyShipSummary) -> bool {
        self.spars_with.as_ref() == Some(&ship.ball_id)
    }

    /// Whether `ship` is the one that a drill [broke off from](Self::breaks_off_from).
    pub fn is_left(&self, ship: &NearbyShipSummary) -> bool {
        !ship.ball_id.is_empty() && self.breaks_off_from.as_deref() == Some(ship.ball_id.as_str())
    }

    /// Whether `ship` is farther away than any weapon reaches. One whose distance the game does not tell may be near.
    pub fn is_out_of_reach(&self, ship: &NearbyShipSummary) -> bool {
        ship.distance_m.is_finite() && ship.distance_m > self.weapon_reach_m
    }
}

impl Default for SafetyLimits {
    fn default() -> Self {
        Self {
            player_clearance_m: ghost_world::safety_filter::PLAYER_COMPANY_RANGE_M,
            keep_distance: false,
            cast_clearance_m: 2_500.0,
            weapon_reach_m: 100_000.0,
            flee_raiders: false,
            stands_raiders: false,
            flees_locks: false,
            max_shell_injuries: f64::INFINITY,
            sunlit_k: 300.0,
            self_character_id: None,
            parked_ok: false,
            parked_ok_limit: None,
            arms: Arc::default(),
            sightings: None,
            shield_feed: None,
            duel_policy: None,
            leave_on_sight_above: 0.10,
            avoid_pilots: Vec::new(),
            pilot_profiles: Vec::new(),
            indoors: false,
            has_repair_unit: false,
            is_unarmed: false,
            turn_s: 0.0,
            spars_with: None,
            breaks_off_from: None,
            pilot_target: None,
            max_death_chance: crate::group_fire::MAX_DEATH_CHANCE,
            max_raid_death_chance: None,
            raider_outlook_s: raid::RAIDER_OUTLOOK_S,
            has_cast_gear: false,
            max_gear_loss_chance: raid::MAX_GEAR_LOSS_CHANCE,
            in_fight: false,
            beside_parked: false,
            allow_hot_salved_step: false,
        }
    }
}

pub use gmind_client::ObservedShipSample;

/// Summary of another ship observed by `list_ships`.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct NearbyShipSummary {
    pub ball_id: String,
    pub name: String,
    /// The name of the ship itself, which its pilot gave it.
    #[serde(skip)]
    pub ship_name: String,
    /// The character who flies the ship. `None` for a raider and an empty ship, and until the game has told the
    /// pilot's name.
    #[serde(skip)]
    pub pilot_id: Option<u64>,
    pub type_name: String,
    pub npc: bool,
    pub distance_m: f64,
    #[serde(default)]
    pub speed_mps: f64,
    /// False when `list_ships` omits other ships' speed (Sigils 0.8.3.0+), signaling
    /// `ContactTracker` to derive observed speed from consecutive 3D positions / distance deltas.
    pub speed_known: bool,
    /// True when consecutive motion observations show this ship closing toward ours on its own.
    #[serde(skip)]
    pub closing: bool,
    pub targeting_me: bool,
    pub attacking_me: bool,
    /// Whether it does either from farther away than any weapon reaches. It then counts as doing neither.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub attacks_from_afar: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub position: Option<[f64; 3]>,
    /// A friend or a member of the ship's tribe. The lists of players hold one only while they lock or hit the ship.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub friend: bool,
    /// A live member of the ship's own tribe from `list_tribe_members`, independent of any local overlay.
    #[serde(skip)]
    pub tribe_member: bool,
    /// A told non-NPC hull with `pilot_id: null`, which nobody flies.
    #[serde(skip)]
    pub empty_hull: bool,
    /// Resolved target shield reading from the local `ghost.shields.v1` feed, when active.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_shield: Option<TargetShieldReading>,
}

impl NearbyShipSummary {
    /// Whether a fresh `ghost.shields.v1` reading shows this ship's Displacement Shield is raised and it is not
    /// actively locking or attacking us. A shielded ship cannot move or fire weapons, so observed motion (> 5 m/s)
    /// or depleted shield power (`<= 0 s`) overrides a lagging `Raised` feed reading.
    pub fn is_shielded_non_aggressor(&self) -> bool {
        !self.attacking_me
            && !self.targeting_me
            && !(self.speed_known && self.speed_mps > 5.0)
            && self
                .target_shield
                .as_ref()
                .is_some_and(|r| r.state.is_raised() && r.power_left_s.is_none_or(|s| s > 0.0))
    }

    /// One entry of a reply to `list_ships`.
    pub fn read(entry: &Value) -> Self {
        let raw_speed = entry["speed"].as_f64().filter(|v| v.is_finite());
        let told = |detail: &str| entry[detail].as_str().filter(|text| !text.trim().is_empty());
        let pilot = told("pilot_name");
        Self {
            ball_id: parse_id_string(&entry["ball_id"]).unwrap_or_default(),
            name: pilot.or_else(|| told("name")).unwrap_or_default().to_owned(),
            ship_name: told("name").unwrap_or_default().to_owned(),
            pilot_id: character_id(&entry["pilot_id"]),
            type_name: entry["type_name"].as_str().unwrap_or("").to_owned(),
            npc: entry["npc"].as_bool().unwrap_or(false),
            distance_m: entry["distance"].as_f64().unwrap_or(f64::INFINITY),
            speed_mps: raw_speed.unwrap_or(0.0),
            speed_known: raw_speed.is_some(),
            closing: false,
            targeting_me: entry["targeting_me"].as_bool().unwrap_or(false),
            attacking_me: entry["attacking_me"].as_bool().unwrap_or(false),
            attacks_from_afar: false,
            position: None,
            friend: false,
            tribe_member: false,
            empty_hull: is_empty_hull(entry),
            target_shield: None,
        }
    }
}

/// The id of a character, which the game tells as a number or as text.
pub fn character_id(value: &Value) -> Option<u64> {
    value.as_u64().or_else(|| value.as_str()?.parse().ok())
}

/// The ships of the game in a reply to `list_ships`: raiders, and others that leave ours alone.
pub fn npcs_in(ships: &Value) -> impl Iterator<Item = NearbyShipSummary> {
    let entries = ships["ships"].as_array().into_iter().flatten();
    entries.filter(|entry| entry["npc"] == true).map(NearbyShipSummary::read)
}

/// What an entry of `list_ships` tells of the ship itself, and not of this moment.
const SHIP_DETAILS: [&str; 7] = ["name", "npc", "owner_id", "owner_name", "pilot_id", "pilot_name", "type_name"];

/// Whether an entry of `list_ships` tells what the ship is. Its details can come late, and drop out while it is still
/// there. The entry then has no type, and `npc: false` and a missing pilot mean nothing.
pub fn is_told(entry: &Value) -> bool {
    entry["type_name"].as_str().is_some_and(|kind| !kind.trim().is_empty())
}

/// Whether an entry of `list_ships` is a told non-NPC hull that nobody flies (`pilot_id: null`).
pub fn is_empty_hull(entry: &Value) -> bool {
    entry["npc"] != true && is_told(entry) && entry.get("pilot_id").is_some_and(Value::is_null)
}

/// Why fire-back must hold its fire on `target`, by raw `list_ships` entries: a live member of
/// our tribe from `list_tribe_members`, a pilot on `never_attack`, an empty hull that nobody
/// flies, or a ship whose pilot's number is not told (or absent) while tribe or `never_attack`
/// protection holds anybody.
pub fn fire_back_refusal(
    ships: &[Value],
    target: &str,
    never_attack: Option<&[u64]>,
    tribe_members: Option<&std::collections::HashSet<u64>>,
) -> Option<String> {
    let has_never = never_attack.is_some_and(|ids| !ids.is_empty());
    let has_tribe = tribe_members.is_some_and(|ids| !ids.is_empty());
    let guard_label = if has_never { "never_attack" } else { "tribe protection" };
    let Some(ship) = ships.iter().find(|ship| parse_id_string(&ship["ball_id"]).as_deref() == Some(target)) else {
        return (has_never || has_tribe).then(|| format!("target {target} is not in list_ships while {guard_label} is set"));
    };
    if ship["npc"] == true {
        return None;
    }
    if is_empty_hull(ship) {
        return Some(format!("target {target} is an empty hull"));
    }
    let pilot_id = character_id(&ship["pilot_id"]);
    if let Some(id) = pilot_id
        && tribe_members.is_some_and(|ids| ids.contains(&id))
    {
        return Some(format!("pilot {id} is a member of our tribe"));
    }
    if let Some(id) = pilot_id
        && never_attack.is_some_and(|ids| ids.contains(&id))
    {
        return Some(format!("pilot {id} is on never_attack"));
    }
    if (has_never || has_tribe) && pilot_id.is_none() {
        return Some(format!("target {target}'s pilot_id is not told while {guard_label} is set"));
    }
    None
}

/// Whether somebody else than the character `me` flies the ship of this entry of `list_ships`, for all that is known. An
/// empty hull has no pilot, and our own other hulls may still name us as theirs. A ship of which the game does not tell
/// what it is may be a player's: of those within 100 km in five days of logs 47 were, 46 were raiders, which all
/// attacked, and none was an empty hull.
pub fn is_flown_by_another(entry: &Value, me: Option<u64>) -> bool {
    let is_empty = is_empty_hull(entry);
    let (pilot_id, owner_id) = (character_id(&entry["pilot_id"]), character_id(&entry["owner_id"]));
    let is_ours = me.is_some() && (pilot_id == me || owner_id == me && pilot_id.is_none());
    entry["npc"] != true && !is_empty && !is_ours
}

/// Fills in what a reply to `list_ships` leaves out of the ships in `known`, and adds those it tells of.
pub fn recall_ships(ships: &mut Value, known: &mut HashMap<String, Value>) {
    for entry in ships.get_mut("ships").and_then(Value::as_array_mut).into_iter().flatten() {
        let Some(ball_id) = parse_id_string(&entry["ball_id"]) else { continue };
        if is_told(entry) {
            known.insert(ball_id, entry.clone());
        } else if let Some(before) = known.get(&ball_id) {
            for detail in SHIP_DETAILS {
                entry[detail] = before[detail].clone();
            }
        }
    }
}

/// Fills in what this reply to `list_ships` leaves out, as far as the game has told `client` of it before.
pub fn recall(client: &mut impl GhostClient, ships: &mut Value) {
    if let Some(mut kept) = client.kept() {
        recall_ships(ships, &mut kept.ships);
    }
}

/// The ships around, with what the game has told of them so far.
pub async fn list_ships(client: &mut impl GhostClient) -> Result<Value> {
    let mut ships = client.call("list_ships", json!({})).await?;
    recall(client, &mut ships);
    Ok(ships)
}

/// Default player clearance radius (m) for crafting in sunlit space or with moving players.
pub const CRAFT_CLEAR_M: f64 = 100_000.0;
/// Tighter clearance radius (m) for parked non-hostiles when already in verified shade (`< 50 K`).
pub const CRAFT_PARKED_SHADE_CLEAR_M: f64 = 25_000.0;
/// Speed ceiling (m/s) below which a nearby ship counts as parked.
pub const CRAFT_PARKED_SPEED_MPS: f64 = ghost_world::ship_log::MOVING_MPS;
/// External temperature ceiling (K) treated as verified shade for craft holds.
pub const CRAFT_VERIFIED_SHADE_K: f64 = ghost_world::thermal::DEFAULT_SUNLIT_THRESHOLD_K;

/// Returns `Some((distance_m, reason))` when a nearby player contact should hold crafting.
///
/// Aggressors always block. Of the others, those do whom the ship has to leave by its
/// [`SafetySnapshot::danger`]. Where that does not decide, parked non-hostiles beyond 25 km do not block
/// crafting in verified shade (`external_k < 50 K`) or docked, and moving players and sunlit space keep
/// 100 km.
pub fn craft_player_hold(
    snapshot: &SafetySnapshot,
    docked: bool,
    hostile_pilots: &[String],
) -> Option<(f64, &'static str)> {
    craft_player_hold_with_limits(snapshot, docked, hostile_pilots, None)
}

/// Like [`craft_player_hold`], but when `limits` is given, parked non-hostile players rated
/// harmless (`0%` loss against this ship's hull) by the loaded duel policy do not hold crafting by
/// distance alone.
pub fn craft_player_hold_with_limits(
    snapshot: &SafetySnapshot,
    docked: bool,
    hostile_pilots: &[String],
    limits: Option<&SafetyLimits>,
) -> Option<(f64, &'static str)> {
    let in_verified_shade = snapshot.external_k < CRAFT_VERIFIED_SHADE_K || docked;
    let mut worst: Option<(f64, &'static str)> = None;

    for agg in &snapshot.aggressors {
        if !agg.npc && worst.is_none_or(|(d, _)| agg.distance_m < d) {
            worst = Some((agg.distance_m, "an aggressive player in range"));
        }
    }
    if let Some(danger) = &snapshot.danger {
        let nearest = danger.to_leave().next().filter(|_| danger.must_leave());
        let held = nearest.map(|p| (p.distance_m, "players who could kill the ship before it gets away"));
        return worst.or(held);
    }

    for p in &snapshot.nearby_players {
        let is_listed_hostile = !p.name.is_empty()
            && hostile_pilots
                .iter()
                .any(|h| h.eq_ignore_ascii_case(&p.name));
        if !is_listed_hostile
            && limits.is_some_and(|limits| is_parked_harmless_by_duel(p, snapshot.hull_hp, limits))
        {
            continue;
        }
        let reason = if is_listed_hostile || p.attacking_me || p.targeting_me {
            Some("a hostile player in range")
        } else if p.speed_mps >= CRAFT_PARKED_SPEED_MPS {
            (p.distance_m <= CRAFT_CLEAR_M).then_some("a moving player within 100 km")
        } else if in_verified_shade {
            (p.distance_m <= CRAFT_PARKED_SHADE_CLEAR_M).then_some("a parked player within 25 km")
        } else {
            (p.distance_m <= CRAFT_CLEAR_M).then_some("a player within 100 km")
        };
        if let Some(why) = reason
            && worst.is_none_or(|(d, _)| p.distance_m < d)
        {
            worst = Some((p.distance_m, why));
        }
    }
    worst
}

/// Where a cover stands and where it gives shade, kept per solar system because neither changes.
#[derive(Debug, Clone, PartialEq)]
struct CachedOccluder {
    pos: [f64; 3],
    radius_m: f64,
    /// How fast the ship flew when it read the place. The game answers one read after the other, so the
    /// place is off by the way the ship made in between, which at the speed of a Leap is hundreds of metres.
    read_at_mps: f64,
    outline: Outline,
}

impl CachedOccluder {
    /// Whether a ship this fast can read the place much better than it was read.
    fn can_be_placed_better(&self, speed_mps: f64) -> bool {
        self.read_at_mps > PLACE_STANDS_MPS && speed_mps <= self.read_at_mps / 2.0
    }
}

/// What the game tells of the real shape of a cover.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Outline {
    Unread,
    /// The game has none, as for most rocks, which leaves the radius to go by.
    Unknown,
    /// Where it gives shade, from its centre. `None` when it is too thin to give a ship any.
    Shade(Option<[f64; 3]>),
}

/// How far behind a cover the ship is sent.
pub const SHADE_STANDOFF_M: f64 = ghost_world::safety_filter::DEFAULT_ANTI_SUN_STANDOFF_M;
/// Speed below which a ship is still where it was when the game answered the read before.
const PLACE_STANDS_MPS: f64 = 2.0;
/// Speed up to which a ship reads the shape of a structure around it.
const SHAPE_READ_MPS: f64 = 0.5;
/// How long, and how far from where it was asked, a list of the solid things around holds. Structures stay in place.
const SOLIDS_LISTED_FOR: Duration = Duration::from_secs(30);
const SOLIDS_LISTED_WITHIN_M: f64 = 500.0;
/// Speed up to which a ship moves by no more than a few metres from one reply to the next.
const PLACE_HOLDS_MPS: f64 = 100.0;

/// Optional extra replies collected inside the batched 1 Hz live tick RPC (`read_live_tick_batch`)
/// so steady-state ticks make one 10-call batch instead of separate sequential round-trips.
#[derive(Debug, Clone, Default)]
pub struct LiveTickExtras {
    pub dock_status: Option<Value>,
    pub abilities: Option<Value>,
    /// True when `abilities` was freshly read from `list_abilities` on this tick (not reused from
    /// cache), so a `leap_usable` reading can clear a remembered permanent Leap refusal.
    pub abilities_fresh: bool,
    /// Whether the pilot sits in another ship than at the last look. Nothing remembered of that one, such
    /// as its hull damage, holds for this one.
    pub new_ship: bool,
}

/// How long a list of the Sections holds. The pilot may change the hull in the game itself, which no order of ours tells.
const SECTIONS_AGAIN: Duration = Duration::from_secs(60);

type SectionsAnswer = Pin<Box<dyn Future<Output = Result<Value>>>>;

/// The question for the ship's Sections, by whose root it turns. It goes on beside the looks and never in them: after a
/// change of the hull the game is silent for 5 to 15 s and more on the connection that asks it, and answers on others.
#[derive(Default)]
struct SectionsAsked {
    /// The answer that is awaited, and how many changes of the hull the question came after.
    awaited: Option<(u64, SectionsAnswer)>,
    /// Whether something has happened since the last question that may have changed the hull.
    is_stale: bool,
}

impl std::fmt::Debug for SectionsAsked {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let awaited = self.awaited.as_ref().map(|(changes, _)| changes);
        f.debug_struct("SectionsAsked").field("awaited", &awaited).field("is_stale", &self.is_stale).finish()
    }
}

impl SectionsAsked {
    /// Asks once a minute, and at once after something that may have changed the hull, and keeps the answer with the turn
    /// radius of this ship once it is there. Does not wait for it. A step that waits for the Sections itself has asked
    /// already.
    async fn go_on(&mut self, client: &mut impl GhostClient, ship: &str) {
        let Some((changes, is_due)) = client.kept().map(|kept| {
            (kept.hull_changes, self.is_stale || kept.sections_asked.is_none_or(|at| at.elapsed() >= SECTIONS_AGAIN))
        }) else {
            return;
        };
        self.awaited.take_if(|(asked, _)| *asked != changes);
        if is_due && self.awaited.is_none() {
            self.is_stale = false;
            if let Some(mut kept) = client.kept() {
                kept.sections_asked = Some(Instant::now());
            }
            if let Ok(mut other) = client.beside().await {
                self.awaited = Some((changes, Box::pin(async move { other.call("list_sections", json!({})).await })));
            }
        }
        let Some((_, answer)) = &mut self.awaited else { return };
        let Poll::Ready(listed) = poll_fn(|cx| Poll::Ready(answer.as_mut().poll(cx))).await else { return };
        self.awaited = None;
        let Some(mut kept) = client.kept() else { return };
        kept.sections_asked = Some(Instant::now());
        if let Ok(listed) = listed
            && kept.note_sections(&listed, changes)
            && let Some(radius_m) = ghost_world::wire::parse_root_turn_radius(&listed)
        {
            kept.turn_radius_m = Some((ship.to_owned(), radius_m));
        }
    }
}

/// Staggered cache for heavy and static client-side lookups (`list_nearby`, `list_cargo`,
/// `list_landmarks`, `list_modules`, and static occluder `get_direction` / `get_collision_shapes`).
///
/// Reuses the battle-tested backoff cadence: `list_nearby` refreshes every 20 s while parked,
/// 6 s while moving, and within 3 s after `object_added`/`object_removed`; `list_cargo` refreshes
/// every 10 s; both are staggered so they do not fire in the same tick. Static per-system state
/// (`list_landmarks`, `list_modules`, and asteroid/structure geometry) is cached per solar system
/// so steady-state shadow/guard ticks run at ~1 Hz (~150 ms/tick) instead of stalling on repeated
/// `get_collision_shapes` RPCs. `list_ships` is never cached and stays on every 1 Hz tick.
#[derive(Debug, Default)]
pub struct StaggeredPollCache {
    sections: SectionsAsked,
    tick: u64,
    batch_tick: u64,
    subsecond_tick: bool,
    ship_item_id: Option<u64>,
    cached_system_id: Option<u64>,
    last_nearby_tick: Option<u64>,
    last_cargo_tick: Option<u64>,
    last_modules_tick: Option<u64>,
    object_event_pending: bool,
    pub cached_nearby: Option<Value>,
    cached_cargo: Option<Value>,
    cached_suns: Option<Vec<[f64; 3]>>,
    cached_modules: Option<Value>,
    cached_stats: Option<Value>,
    observed_burns: ghost_world::thermal::ShipFuelBurns,
    #[doc(hidden)]
    pub cached_beam_module_id: Option<Value>,
    cached_dock_status: Option<Value>,
    #[doc(hidden)]
    pub cached_flight_input: Option<Value>,
    cached_abilities: Option<Value>,
    pub cached_beam_state: Option<Value>,
    last_speed_mps: f64,
    last_sublight_max_mps: Option<f64>,
    cached_occluders: HashMap<String, CachedOccluder>,
    /// The solid things around, when and from where the game listed them.
    listed_solids: Option<(Instant, [f64; 3], Value)>,
}

impl StaggeredPollCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Marks whether the current `observe()` woke early (< 1 s since the last 1 Hz stagger tick)
    /// so periodic 4 s / 5 s / 10 s / 20 s secondary polls stay on their wall-clock cadence while
    /// cache misses and active-state polls still fire immediately.
    pub fn set_subsecond_tick(&mut self, subsecond: bool) {
        self.subsecond_tick = subsecond;
    }

    /// Returns the cached `list_modules` payload, if already fetched.
    pub fn cached_modules(&self) -> Option<&Value> {
        self.cached_modules.as_ref()
    }

    /// Stores a freshly fetched `list_modules` payload in the cache (for example when `see("ship")`
    /// runs right after an `install` or `set_module_online` step invalidated the cache).
    pub fn store_modules(&mut self, modules: Value, tick: u64) {
        self.cached_modules = Some(modules);
        self.last_modules_tick = Some(tick);
    }

    /// Returns the cached inertia time constant `tau_s` derived from `get_ship_stats`, if available.
    pub fn cached_tau_s(&self) -> Option<f64> {
        let stats = self.cached_stats.as_ref()?;
        let params = LeapShipParams::from_ship_stats_json(stats, 100.0, false, 0)?;
        Some(params.tau_s())
    }

    /// Updates observed per-mode fuel burn rates from a live `get_vitals` reading so engine heat
    /// offsets match the ship's real idle, sublight cruise, Leap, and cast burn rates.
    pub fn record_vitals_burn(
        &mut self,
        speed_mps: f64,
        leaping: bool,
        cast_charging: bool,
        burn_per_min: Option<f64>,
        warp_burn_per_s: Option<f64>,
    ) {
        if let Some(w) = warp_burn_per_s.filter(|v| v.is_finite() && *v > 0.0) {
            self.observed_burns.warp_burn_per_s = Some(w);
        }
        let Some(b) = burn_per_min.filter(|v| v.is_finite() && *v >= 0.0) else {
            return;
        };
        if cast_charging {
            self.observed_burns.cast_per_min = Some(b);
        } else if leaping {
            self.observed_burns.leap_per_min = Some(b);
        } else if speed_mps >= CRAFT_PARKED_SPEED_MPS {
            self.observed_burns.cruise_per_min = Some(b);
        } else {
            self.observed_burns.idle_per_min = Some(b);
        }
    }

    /// Returns a ship-specific `ThermalModel` derived from cached `get_ship_stats` and observed
    /// fuel burn rates, falling back cleanly to starter-hull defaults when stats are absent.
    pub fn cached_thermal_model(&self, sunlit_external_k: f64) -> ghost_world::thermal::ThermalModel {
        let prof = self
            .cached_stats
            .as_ref()
            .and_then(ghost_world::thermal::ShipThermalProfile::from_ship_stats_json);
        ghost_world::thermal::ThermalModel::for_ship(
            prof.as_ref(),
            &self.observed_burns,
            sunlit_external_k,
        )
    }

    /// Returns the last observed persistent `ship_item_id` from `get_ship_state`, if known.
    pub fn ship_item_id(&self) -> Option<u64> {
        self.ship_item_id
    }

    pub fn set_test_ship_fit(&mut self, ship_item_id: u64, modules: Value) {
        self.ship_item_id = Some(ship_item_id);
        self.cached_modules = Some(modules);
    }

    /// Returns the last reply to `list_abilities`, until something may have changed it.
    pub fn cached_abilities(&self) -> Option<&Value> {
        self.cached_abilities.as_ref()
    }

    /// Has the next look read again what the modules can do.
    pub fn forget_abilities(&mut self) {
        self.cached_abilities = None;
    }

    /// Returns the cached online `"Leap"` engine `module_id` from `list_modules`, if any.
    pub fn leap_module_id(&self) -> Option<Value> {
        self.cached_modules
            .as_ref()
            .and_then(|m| ghost_world::wire::parse_fitted_modules(m).leap_module_id)
    }

    /// The longest-range online combat weapon (`Railgun`, `Stuttergun`, or `Needle`) from cached `list_modules`
    /// and `list_abilities`.
    pub fn weapon_module(&self) -> Option<ghost_world::wire::FightWeapon> {
        let known = self.cached_modules.as_ref().zip(self.cached_abilities.as_ref());
        known.and_then(|(modules, abilities)| ghost_world::wire::fight_weapon(modules, abilities))
    }

    /// Returns true when the cached `list_modules` snapshot contains both `"Torchlighter"` and
    /// `"Cast Torch"` online (matching live casting capability).
    pub fn has_casting_gear(&self) -> bool {
        self.cached_modules
            .as_ref()
            .is_some_and(|m| ghost_world::wire::parse_fitted_modules(m).has_casting_gear)
    }

    /// Returns the cached `list_cargo` payload, if already fetched.
    pub fn cached_cargo(&self) -> Option<&Value> {
        self.cached_cargo.as_ref()
    }

    /// How many stacks the hold had at the last look into it.
    pub fn stacks(&self) -> usize {
        self.cached_cargo.as_ref().and_then(|cargo| cargo["items"].as_array()).map_or(0, Vec::len)
    }

    /// Returns `true` when a `list_cargo` item represents loadable fuel rather than a ship module
    /// (such as `"Fuel Bay"`). Honors explicit `is_fuel` booleans from live `list_cargo` replies,
    /// falling back to known fuel type IDs and non-module `"*fuel*"` names for minimal mocks.
    pub fn is_cargo_fuel_item(item: &Value) -> bool {
        if let Some(flag) = item.get("is_fuel").and_then(Value::as_bool) {
            return flag;
        }
        if matches!(item["type_id"].as_u64(), Some(98666 | 98667)) {
            return true;
        }
        let ty = item["type_name"].as_str().unwrap_or("").to_ascii_lowercase();
        ty.contains("fuel")
            && !ty.contains("bay")
            && !ty.contains("tank")
            && !ty.contains("dock")
            && !ty.contains("module")
    }

    /// Returns the fuel (kg) in cargo stacks the game can load, from the most recent cached
    /// `list_cargo` reply (`None` if `list_cargo` has not been polled yet).
    pub fn cached_cargo_fuel_kg(&self) -> Option<f64> {
        let cargo = self.cached_cargo.as_ref()?;
        let total = cargo["items"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|item| Self::is_cargo_fuel_item(item))
            .map(|item| item["quantity"].as_f64().unwrap_or(0.0))
            .filter(|&kg| kg >= crate::fuel::MIN_LOADABLE_FUEL_STACK_KG)
            .sum();
        Some(total)
    }

    /// Clears per-system caches (`suns`, `modules`, `occluders`, `nearby`) when jumping systems.
    pub fn set_system(&mut self, solar_system_id: u64) {
        if solar_system_id == 0 {
            return;
        }
        if self.cached_system_id != Some(solar_system_id) {
            let switched_system = self.cached_system_id.is_some();
            self.cached_system_id = Some(solar_system_id);
            if switched_system {
                self.cached_suns = None;
                self.cached_modules = None;
                self.cached_beam_module_id = None;
                self.cached_beam_state = None;
                self.cached_dock_status = None;
                self.cached_abilities = None;
                self.last_modules_tick = None;
                self.cached_occluders.clear();
                self.listed_solids = None;
                self.cached_nearby = None;
                self.last_nearby_tick = None;
            }
        }
    }

    /// What the game listed a moment ago from about here. The list and the shapes have to wait for each other.
    fn solids_listed_near(&self, here: [f64; 3]) -> Option<Value> {
        let (at, from, listed) = self.listed_solids.as_ref()?;
        let holds = at.elapsed() < SOLIDS_LISTED_FOR && norm(sub(*from, here)) <= SOLIDS_LISTED_WITHIN_M;
        holds.then(|| listed.clone())
    }

    /// Keeps a new list, but no empty one: after a landing it may come before the things themselves.
    fn note_listed_solids(&mut self, here: [f64; 3], listed: &Value) {
        let is_empty = listed["objects"].as_array().is_none_or(Vec::is_empty);
        if !is_empty && self.solids_listed_near(here).is_none() {
            self.listed_solids = Some((Instant::now(), here, listed.clone()));
        }
    }

    /// Notes which ship the pilot sits in, and returns whether it is another one than before. Then only
    /// what is known of the place stays.
    fn set_ship(&mut self, ship: &Value) -> bool {
        let Some(id) = ship["ship_item_id"].as_u64() else {
            return false;
        };
        let another = self.ship_item_id.replace(id).is_some_and(|last| last != id);
        if another {
            *self = Self {
                ship_item_id: self.ship_item_id,
                cached_system_id: self.cached_system_id,
                cached_suns: self.cached_suns.take(),
                cached_occluders: std::mem::take(&mut self.cached_occluders),
                ..Self::default()
            };
        }
        another
    }

    /// Invalidates cached module/dock/ability/stats state (for example after `dock_changed` or fitting changes).
    pub fn invalidate_modules(&mut self) {
        self.sections.is_stale = true;
        self.cached_modules = None;
        self.cached_stats = None;
        self.observed_burns = ghost_world::thermal::ShipFuelBurns::default();
        self.cached_beam_module_id = None;
        self.cached_beam_state = None;
        self.cached_dock_status = None;
        self.cached_abilities = None;
        self.last_modules_tick = None;
    }

    /// Has the next looks read again what a step can change: what is around the ship and in its hold, and whether its
    /// Leap can start.
    pub fn forget_surroundings(&mut self) {
        (self.last_nearby_tick, self.last_cargo_tick) = (None, None);
        (self.cached_dock_status, self.cached_abilities) = (None, None);
    }

    /// Forces the next 1 Hz tick batch to refresh `get_dock_status` and `list_abilities`
    /// immediately (for example after undocking, cancelling docking, or a `docked` refusal).
    pub fn forget_dock_status(&mut self) {
        (self.cached_dock_status, self.cached_abilities) = (None, None);
    }

    /// Has the next look into the hold come soon, after something that has changed what is in it.
    pub fn forget_hold(&mut self) {
        self.last_cargo_tick = None;
    }

    /// Marks that an `object_added` or `object_removed` event arrived so `list_nearby` wakes
    /// within 3 ticks even while parked.
    pub fn notify_object_event(&mut self) {
        self.object_event_pending = true;
    }

    /// Advances the tick counter and decides whether `list_nearby` and/or `list_cargo` should be
    /// refreshed on this tick without firing both in the same tick.
    pub fn plan_refresh(&mut self, speed_mps: f64) -> (bool, bool) {
        if !self.subsecond_tick {
            self.tick = self.tick.saturating_add(1);
        }
        let nearby_period = if self.object_event_pending {
            3
        } else if speed_mps >= CRAFT_PARKED_SPEED_MPS {
            6
        } else {
            20
        };
        let need_nearby = self.cached_nearby.is_none()
            || self
                .last_nearby_tick
                .is_none_or(|t| self.tick.saturating_sub(t) >= nearby_period);
        let need_cargo = self.cached_cargo.is_none()
            || self
                .last_cargo_tick
                .is_none_or(|t| self.tick.saturating_sub(t) >= 10);

        // Stagger heavy queries onto separate ticks once primed.
        if need_nearby && need_cargo && self.last_cargo_tick.is_some() {
            (true, false)
        } else {
            (need_nearby, need_cargo)
        }
    }

    fn need_modules(&self) -> bool {
        self.cached_modules.is_none()
            || self
                .last_modules_tick
                .is_none_or(|t| self.tick.saturating_sub(t) >= 60)
    }

    #[doc(hidden)]
    pub fn record_nearby(&mut self, value: Value) {
        self.last_nearby_tick = Some(self.tick);
        self.object_event_pending = false;
        self.cached_nearby = Some(value);
    }

    #[doc(hidden)]
    pub fn record_cargo(&mut self, value: Value) {
        self.last_cargo_tick = Some(self.tick);
        self.cached_cargo = Some(value);
    }

    fn record_modules(&mut self, value: Value) {
        self.last_modules_tick = Some(self.tick);
        let new_beam = value["modules"]
            .as_array()
            .into_iter()
            .flatten()
            .find(|m| {
                let ty = m["type_name"].as_str().unwrap_or("").to_ascii_lowercase();
                ty.contains("cutting laser") || ty.contains("mining") || ty.contains("extractor")
            })
            .and_then(|m| m.get("module_id").filter(|v| !v.is_null()).cloned());
        if new_beam != self.cached_beam_module_id {
            self.cached_beam_state = None;
        }
        self.cached_beam_module_id = new_beam;
        self.cached_modules = Some(value);
    }

    fn plan_secondary_batch_polls(&mut self) -> (bool, bool, bool, Option<Value>) {
        let periodic = !self.subsecond_tick;
        if periodic {
            self.batch_tick = self.batch_tick.saturating_add(1);
        }
        let t = self.batch_tick;
        let docking_active = self
            .cached_dock_status
            .as_ref()
            .is_some_and(|d| d["docking_mode"] == true);
        let flight_active = self.last_speed_mps >= CRAFT_PARKED_SPEED_MPS
            || self
                .cached_flight_input
                .as_ref()
                .is_some_and(|f| !f["guided"]["flight"].is_null());
        let beam_firing = self
            .cached_beam_state
            .as_ref()
            .is_some_and(|b| b["firing"] == true);

        let poll_dock = self.cached_dock_status.is_none()
            || docking_active
            || (periodic && t.is_multiple_of(5));
        let poll_flight = self.cached_flight_input.is_none()
            || (periodic && ((flight_active && t.is_multiple_of(2)) || t % 4 == 1));
        let poll_abilities = self.cached_abilities.is_none() || (periodic && t % 5 == 2);
        let poll_beam = self.cached_beam_module_id.as_ref().and_then(|mid| {
            let due = self.cached_beam_state.is_none() || beam_firing || (periodic && t % 4 == 3);
            due.then(|| mid.clone())
        });
        (poll_dock, poll_flight, poll_abilities, poll_beam)
    }
}

/// Point-in-time ship, thermal, shell, vitals, and threat snapshot.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SafetySnapshot {
    pub in_space: bool,
    pub ship_ball_id: Option<String>,
    pub ship_name: String,
    pub ship_type: String,
    pub solar_system_id: u64,
    pub position: Option<[f64; 3]>,
    #[serde(default)]
    pub velocity: [f64; 3],
    pub speed: f64,
    pub max_speed: Option<f64>,
    /// Ship bounding radius (m) from `get_ship_state`, when known.
    #[serde(skip)]
    pub ship_radius_m: Option<f64>,
    /// Last known sublight top speed (m/s) when engines are free to move (not shielded or Leaping).
    #[serde(skip)]
    pub sublight_max_mps: Option<f64>,
    /// Ship inertia time constant `tau` (s) from `get_ship_stats`, when known.
    #[serde(skip)]
    pub tau_s: Option<f64>,
    /// How far the throttle is open, from -0.25 for reverse to 1. `None` while the ship has no place in space, as in a cast.
    pub throttle: Option<f64>,
    pub external_k: f64,
    pub internal_k: f64,
    pub overheat_at_k: f64,
    pub shell_points: f64,
    pub shell_points_cap: f64,
    pub heat_grace: f64,
    pub heat_armed: bool,
    pub heat_triggered: bool,
    pub heat_immune: bool,
    pub strain_grace: f64,
    pub strain_armed: bool,
    pub strain_triggered: bool,
    pub corruption_grace: f64,
    pub corruption_armed: bool,
    pub corruption_triggered: bool,
    pub corruption_immune: bool,
    pub hull_hp: f64,
    pub hull_damage: f64,
    pub capacitor: f64,
    pub capacitor_capacity: f64,
    /// Generator power output (MW) reported by `get_vitals`, when known.
    #[serde(skip)]
    pub power_output: Option<f64>,
    /// Current ship power load (MW) reported by `get_vitals`, when known.
    #[serde(skip)]
    pub power_load: Option<f64>,
    /// Live fuel burn rate (kg/min) from `get_vitals`, when known.
    #[serde(skip)]
    pub fuel_burn_per_minute: Option<f64>,
    /// Warp/Leap fuel burn rate (kg/s) from `get_vitals`, when known.
    #[serde(skip)]
    pub warp_burn_per_second: Option<f64>,
    /// Ship-specific `ThermalModel` derived from `get_ship_stats` and observed fuel burns.
    #[serde(skip)]
    pub thermal_model: Option<ghost_world::thermal::ThermalModel>,
    /// Fuel in the bays, in kg. `None` for a moment after the pilot has boarded the ship, until the game
    /// tells it.
    pub fuel: Option<f64>,
    /// Total online fuel tank capacity, in kg, when reported by `get_vitals`.
    #[serde(default)]
    pub fuel_capacity: Option<f64>,
    /// Whether the online fuel tanks are short by at least one whole tank's capacity.
    #[serde(default)]
    pub fuel_missing_tank: bool,
    pub c_fuel_bay_kg: f64,
    pub d_fuel_bay_kg: f64,
    /// The fuel (kg) in each online tank, by its module id.
    #[serde(skip)]
    pub fuel_by_tank: Vec<(String, f64)>,
    /// How fast a Leap started now would carry the ship away from others, in m/s on average. `None` while none can start,
    /// and where nobody around made it matter.
    pub leap_out_mps: Option<f64>,
    /// How long ago the ship has landed from a cast, when the client has seen that.
    pub since_landing_s: Option<f64>,
    /// What the players around the ship could do to it before it got away, if they all opened fire at
    /// once. `None` where distances decide instead: while the Leap cannot start, when the pilot asked for
    /// more distance than the default, or when nobody is near enough for it to matter.
    pub danger: Option<Exposure>,
    /// Those of the players in view, however far away, against whose ships this one would lose a fight too often. Nobody
    /// while it is [held in place](Self::is_held_in_place), or when the odds are for a ship with another hull.
    pub stronger: Vec<Stronger>,
    /// Whether the ship is without power and has the fuel to get it back. The players and raiders around it are then
    /// judged as if it had its power, because it has it back before it leaves.
    #[serde(skip)]
    pub can_power_up: bool,
    /// Whether nothing could get the ship away from the players around it, so that it goes on with what
    /// it does until one of them attacks.
    #[serde(default)]
    pub stranded: bool,
    pub nearby_players: Vec<NearbyShipSummary>,
    /// All non-NPC players seen in `list_ships` at any range (sorted by distance).
    #[serde(default)]
    pub all_players: Vec<NearbyShipSummary>,
    /// Friends within the clearance, whom neither of these lists holds. Only the mining beam goes by them.
    pub friends: Vec<NearbyShipSummary>,
    /// The ships of the game in view, nearest first.
    pub npcs: Vec<NearbyShipSummary>,
    /// What the raiders around the ship could do to it, during an attack, where `SafetyLimits::flee_raiders` asks for it,
    /// and when they close in on a ship that [had better not stay](Raid::must_not_stay).
    pub raid: Option<Raid>,
    /// Whether the raiders in view could destroy the ship, or one of their hits bring Corruption, before it got away, if
    /// they attacked now. Otherwise their attacks are no reason to leave as long as they do not hit.
    pub raiders_are_dangerous: bool,
    /// Whether an attack is no reason to leave where `SafetyLimits::stands_raiders` says so: the raiders in view could not
    /// kill the ship, and nobody else can be behind it. Or where the ship spars, and nobody but its partner can be.
    pub stands_raiders: bool,
    /// Whether somebody hit the ship who is not known to be a raider, for a ship that would stand raiders, while other
    /// players are in view, or not to be its partner, for one that spars.
    pub hit_by_another: bool,
    /// Those who attack or lock the ship, unless it stands that or they do so [in vain](Self::attacks_in_vain).
    pub aggressors: Vec<NearbyShipSummary>,
    /// Whether `aggressors` holds only the ship that a drill broke off from, and the game did not list it as attacking
    /// or locking this one.
    #[serde(skip)]
    pub left_only: bool,
}

/// Maximum distance (m) from a cast landing to a known safe atlas shade that counts as a
/// reachable recovery shade for accepting Shell injuries on a cast.
pub const CAST_RECOVERY_SHADE_RANGE_M: f64 = 200_000.0;

/// Returns `true` when onboard fuel (bays plus optional cargo fuel) covers `cast_fuel_needed_kg`
/// plus one escape cast out (`DEFAULT_ESCAPE_CAST_RESERVE_KG = 200 kg`), and `dest_external_k`
/// stays below `CAST_SAFE_START_K` (800 K) so an escape cast can start after landing.
pub fn has_fuel_for_cast_out(
    bay_fuel_kg: Option<f64>,
    cargo_fuel_kg: f64,
    cast_fuel_needed_kg: f64,
    dest_external_k: f64,
) -> bool {
    if !dest_external_k.is_finite() || dest_external_k >= ghost_world::thermal::CAST_SAFE_START_K {
        return false;
    }
    let Some(bay) = bay_fuel_kg.filter(|v| v.is_finite() && *v >= 0.0) else {
        return false;
    };
    let total = bay + cargo_fuel_kg.max(0.0);
    let needed = cast_fuel_needed_kg.max(0.0) + crate::fuel::DEFAULT_ESCAPE_CAST_RESERVE_KG;
    total >= needed
}

/// Returns `true` when a cast or post-cast destination at `dest_pos` (`dest_external_k`) has a
/// verified thermal recovery path after taking Shell injuries:
/// - the landing/destination is below overheat (`dest_external_k + idle_heat_offset_k < overheat_at_k`), or
/// - a known safe atlas shade lies within `CAST_RECOVERY_SHADE_RANGE_M` (200 km) of `dest_pos`, or
/// - the ship has cast gear and enough fuel for `cast_fuel_needed_kg` plus a cast out below 800 K.
#[allow(clippy::too_many_arguments)]
pub fn cast_can_recover_after_injuries(
    atlas: Option<&ghost_world::Atlas>,
    solar_system_id: u64,
    dest_pos: Option<[f64; 3]>,
    dest_external_k: f64,
    overheat_at_k: f64,
    has_cast_gear: bool,
    bay_fuel_kg: Option<f64>,
    cargo_fuel_kg: f64,
    cast_fuel_needed_kg: f64,
) -> bool {
    let cal = SafetyCalibration::default();
    if dest_external_k.is_finite() && dest_external_k + cal.idle_heat_offset_k < overheat_at_k {
        return true;
    }
    let has_nearby_shade = dest_pos
        .and_then(|tp| atlas.and_then(|a| a.system(solar_system_id)).map(|sys| (tp, sys)))
        .is_some_and(|(tp, sys)| {
            sys.safe_shades().into_iter().any(|pt| {
                let d = ghost_world::shapes::norm(ghost_world::shapes::sub(pt, tp));
                d.is_finite() && d <= CAST_RECOVERY_SHADE_RANGE_M
            })
        });
    if has_nearby_shade {
        return true;
    }
    has_cast_gear
        && has_fuel_for_cast_out(bay_fuel_kg, cargo_fuel_kg, cast_fuel_needed_kg, dest_external_k)
}

/// Returns `(nearest_cover_m, second_cover_m)` for `target_pos` in `solar_system_id` from remembered
/// safe atlas shades. Within 200 km (`CAST_RECOVERY_SHADE_RANGE_M`), deduplicates at 500 m and
/// keeps the 200 km blind fallback as second cover when only one local shade is known. When no
/// shade lies within 200 km but at least one safe shade is known within the same field
/// (`ghost_world::atlas::FIELD_M`, 2,000 km), returns that distance as the second cover only: the
/// cast forecast budgets the real escape Leap instead of assuming 200 km, and the shade does not
/// count as a near one that a ship without fuel for a cast out may rely on. When no safe shade is
/// known within the field, returns `(None, None)` so callers keep the 200 km blind fallback.
pub fn atlas_cast_cover_distances(
    atlas: Option<&ghost_world::Atlas>,
    solar_system_id: u64,
    target_pos: [f64; 3],
) -> (Option<f64>, Option<f64>) {
    let Some(sys) = atlas.and_then(|a| a.system(solar_system_id)) else {
        return (None, None);
    };
    let mut candidates: Vec<([f64; 3], f64)> = sys
        .safe_shades()
        .into_iter()
        .map(|pt| (pt, ghost_world::shapes::norm(ghost_world::shapes::sub(pt, target_pos))))
        .filter(|(_, d)| d.is_finite() && *d <= ghost_world::atlas::FIELD_M)
        .collect();
    candidates.sort_by(|a, b| a.1.total_cmp(&b.1));
    let mut kept: Vec<([f64; 3], f64)> = Vec::new();
    for &(pt, d) in &candidates {
        if d > CAST_RECOVERY_SHADE_RANGE_M {
            break;
        }
        if kept
            .iter()
            .all(|(kpt, _)| ghost_world::shapes::norm(ghost_world::shapes::sub(pt, *kpt)) >= 500.0)
        {
            kept.push((pt, d));
            if kept.len() == 2 {
                break;
            }
        }
    }
    if let Some((_, d0)) = kept.first() {
        // Keep the 200 km blind fallback as second cover when only one local shade is known
        // (so losing the lone rock still budgets 200 km + spread).
        let second = kept.get(1).map_or(CAST_RECOVERY_SHADE_RANGE_M, |(_, d)| *d);
        return (Some(*d0), Some(second));
    }
    (None, candidates.first().map(|(_, d0)| *d0))
}

impl SafetySnapshot {
    /// The ship of `ball_id` in this look, if the game listed it.
    pub fn listed(&self, ball_id: &str) -> Option<&NearbyShipSummary> {
        let mut ships = self.npcs.iter().chain(&self.all_players).chain(&self.friends).chain(&self.aggressors);
        ships.find(|ship| ship.ball_id == ball_id)
    }

    /// Notes that nothing could get the ship away, so that no company is a reason to leave.
    pub fn strand(&mut self) {
        (self.stranded, self.danger, self.stronger) = (true, None, Vec::new());
    }

    /// The same without the ship of `ball_id`, against whom the ship fights a duel. So [`SafetySnapshot::danger`] and
    /// every reason to leave are those of the others in view, as beside the partner of a spar.
    pub fn without_opponent(&self, ball_id: &str, limits: &SafetyLimits) -> Self {
        let mut others = self.clone();
        for ships in [&mut others.all_players, &mut others.nearby_players, &mut others.aggressors] {
            ships.retain(|ship| ship.ball_id != ball_id);
        }
        others.stronger.retain(|ship| ship.ball_id != ball_id);
        if !others.stranded {
            others.danger = group_fire(&others, limits);
        }
        others
    }

    pub fn is_shaded(&self, sunlit_k: f64) -> bool {
        self.external_k < sunlit_k
    }

    /// Whether the ship is actively overheating or building Shell heat grace in sunlight without
    /// active Thermal Salve heat immunity (used for salve wrapping and shield/dodge guards;
    /// flight planning and safety preemption use the coupled grace budget `SAFE_PEAK_GRACE`).
    pub fn is_sunlit_overheating(&self, limits: &SafetyLimits) -> bool {
        if self.is_shaded(limits.sunlit_k) {
            return false;
        }
        if self.heat_immune && self.internal_k < ghost_world::thermal::MAX_SAFE_LEAP_INTERNAL_K {
            return false;
        }
        self.heat_triggered
            || self.heat_grace > 0.0
            || (self.overheat_at_k > 0.0 && self.internal_k >= self.overheat_at_k)
    }

    /// Returns this ship's `ThermalModel` at `sunlit_external_k`, falling back to starter-hull
    /// defaults when ship thermal stats have not been polled yet.
    pub fn thermal_model_for(&self, sunlit_external_k: f64) -> ghost_world::thermal::ThermalModel {
        let mut model = self.thermal_model.unwrap_or_default();
        model.sunlit_external_k = sunlit_external_k;
        model
    }

    /// What the pilot has to know of the ships of the game around.
    pub fn warnings(&self) -> Vec<String> {
        raid::warnings(&self.npcs, self.as_target(&SafetyLimits::default()))
    }

    /// How far Corruption has risen in the pilot's shell, from 0 to 1, if there is any and no inoculation keeps it off.
    /// The game calls it armed from the first hit on, before it has risen, and until it has drained away.
    pub fn corruption(&self) -> Option<f64> {
        let is_there = self.corruption_armed || self.corruption_triggered || self.corruption_grace > 0.0;
        (is_there && !self.corruption_immune).then_some(self.corruption_grace)
    }

    pub fn as_target(&self, limits: &SafetyLimits) -> Target {
        Target {
            hull_left: self.hull_hp - self.hull_damage,
            hull: self.hull_hp,
            repaired_in_s: limits.has_repair_unit.then(|| repaired_in_s(self)),
            leap_out_mps: self.leap_out_mps,
            since_landing_s: self.since_landing_s,
            in_mild_sun: self.is_in_mild_sun(limits.sunlit_k),
            corruption: self.corruption(),
            is_immune: self.corruption_immune,
            turn_s: limits.turn_s,
            has_cast_gear: limits.has_cast_gear,
            max_death_chance: limits.max_raid_death_chance,
        }
    }

    /// What these raiders could do to the ship before it got away from them.
    pub fn raid_by(&self, raiders: impl Iterator<Item = NearbyShipSummary>, limits: &SafetyLimits) -> Raid {
        Raid::new(raiders, self.as_target(limits))
    }

    /// Whether an attack by `who` is no reason to leave as long as it does not hit: one from farther away than any weapon
    /// reaches, or by raiders who are not [dangerous](Self::raiders_are_dangerous). A ship that
    /// [flees locks](SafetyLimits::flees_locks) leaves these as well, unless they hit too little from where they are.
    /// Whoever is at a distance that the game does not tell may be right beside the ship.
    fn is_harmless(&self, who: &NearbyShipSummary, limits: &SafetyLimits) -> bool {
        let is_no_danger = || match limits.flees_locks {
            true => !raid::could_harm(who, &self.as_target(limits)),
            false => !self.raiders_are_dangerous,
        };
        limits.is_out_of_reach(who)
            || limits.is_partner(who)
            || who.npc && who.distance_m.is_finite() && !limits.is_left(who) && is_no_danger()
    }

    /// The ships in view, by ball id, whose attacks are no reason to leave as long as they do not hit. To be asked for
    /// before the friends are [set apart](set_friends_apart), since one who is far away is on no list after that.
    pub fn harmless(&self, limits: &SafetyLimits) -> HashSet<String> {
        let ships = self.npcs.iter().chain(&self.all_players);
        ships.filter(|ship| self.is_harmless(ship, limits)).map(|ship| ship.ball_id.clone()).collect()
    }

    /// Works out what the raiders around the ship could do to it, and so whether their attacks count, and whether it
    /// stands their hits as well. Returns whether it matters if a Leap could get it away from them.
    pub fn judge_raiders(&mut self, limits: &SafetyLimits) -> bool {
        let mut raid = self.raid_by(self.npcs.iter().cloned(), limits);
        let target = self.as_target(limits);
        let under_raider_fire = self.npcs.iter().any(|raider| {
            (raider.attacking_me || raider.targeting_me)
                && !limits.is_out_of_reach(raider)
                && !raid::is_peaceful(raider)
                && raid::is_armed(raider)
                && raid::could_harm(raider, &target)
        });
        let weapon_overheated = under_raider_fire
            && !raid.raiders.is_empty()
            && (self.heat_triggered
                || (self.overheat_at_k > 0.0
                    && self.internal_k >= self.overheat_at_k
                    && self.external_k < self.overheat_at_k));
        if weapon_overheated {
            raid.weapon_overheated = true;
            if self.leap_out_mps.is_some() {
                raid.leap_first = true;
            }
        }
        // A ship behind its raised shield cannot move.
        if limits.is_unarmed && limits.raider_outlook_s > 0.0 && !limits.indoors && !self.cannot_move() {
            let max_death_chance = limits.max_raid_death_chance.unwrap_or(group_fire::PROBABLE_LOSS);
            raid.weigh_staying(&target, limits.raider_outlook_s, max_death_chance, limits.max_gear_loss_chance);
        }
        self.raiders_are_dangerous = raid.is_to_be_avoided() || raid.weapon_overheated || raid.must_not_stay();
        let attack = |raider: &&NearbyShipSummary| raider.attacking_me || raider.targeting_me;
        let (vain, counting): (Vec<_>, Vec<_>) =
            self.npcs.iter().filter(attack).cloned().partition(|raider| self.is_harmless(raider, limits));
        let is_shot_at = !counting.is_empty() || vain.iter().any(|raider| !limits.is_out_of_reach(raider));
        self.aggressors.retain(|who| !who.npc);
        self.aggressors.extend(counting);
        self.aggressors.sort_by(|a, b| a.distance_m.total_cmp(&b.distance_m));
        // (the game may list who attacks only seconds after the first hit)
        let is_told = limits.flee_raiders
            || is_shot_at
            || !self.aggressors.is_empty()
            || self.corruption().is_some()
            || raid.must_not_stay();
        self.stands_raiders = limits.stands_raiders && !raid.must_leave();
        let are_deadly = raid.is_worth_a_leap();
        self.raid = is_told.then_some(raid);
        are_deadly && (is_told || limits.stands_raiders)
    }

    /// Whether the ship has no speed to fly at, as while its Displacement Shield is up, or without fuel or power.
    pub fn cannot_move(&self) -> bool {
        self.max_speed == Some(0.0)
    }

    /// Whether the ship cannot move, and could not with its power back either.
    fn is_held_in_place(&self) -> bool {
        self.cannot_move() && !self.can_power_up
    }

    /// Hull agility and current motion profile for ballistic projectile dodge cutoffs, when sublight
    /// top speed is known. Uses exact `tau_s` from `get_ship_stats` when available and falls back
    /// conservatively by hull radius otherwise.
    pub fn dodge_profile(&self) -> Option<ghost_world::flight::DodgeProfile> {
        let max_speed_mps = self
            .sublight_max_mps
            .or_else(|| self.max_speed.filter(|&v| v.is_finite() && v > 5.0 && v < 500.0))?;
        let radius_m = self.ship_radius_m.filter(|&r| r.is_finite() && r > 0.0).unwrap_or(28.0);
        let tau_s = self.tau_s.filter(|&t| t.is_finite() && t > 0.0).unwrap_or(if radius_m <= 20.0 {
            2.0
        } else if radius_m <= 30.0 {
            4.0
        } else if radius_m <= 38.0 {
            5.5
        } else {
            9.0
        });
        Some(ghost_world::flight::DodgeProfile {
            max_speed_mps,
            tau_s,
            radius_m,
            speed_mps: self.speed,
            held_still: self.is_held_in_place(),
        })
    }

    /// Whether the sun shines on the ship and is too weak to heat it much, so that nothing around needs shade.
    pub fn is_in_mild_sun(&self, sunlit_k: f64) -> bool {
        is_mild_sunlight(self.external_k, sunlit_k)
    }

    /// Projects this live telemetry snapshot (plus optional local overlay avoid zones) into the
    /// shared `ghost_world::WorldState` consumed by `evaluate_safety_filter`.
    pub fn to_world_state(&self, avoid_zones: &[AvoidZone]) -> WorldState {
        let ship_pos = self.position.unwrap_or([0.0, 0.0, 0.0]);
        let kill_zones: Vec<([f64; 3], f64)> = avoid_zones
            .iter()
            .filter(|z| z.solar_system_id.is_none_or(|s| s == self.solar_system_id))
            .map(|z| {
                let radius = if z.radius_m.is_finite() && z.radius_m > 0.0 {
                    z.radius_m
                } else {
                    ghost_world::PLAYER_KILL_ZONE_RADIUS_M
                };
                (z.position, radius)
            })
            .collect();
        let nearby_players: Vec<NearbyPlayer> = self
            .nearby_players
            .iter()
            .map(|p| {
                // Use resolved 3D position when known; otherwise preserve scalar distance along +X
                // so threat geometry never collapses onto our own ship coordinate.
                let fallback_pos = if p.distance_m.is_finite() {
                    [ship_pos[0] + p.distance_m, ship_pos[1], ship_pos[2]]
                } else {
                    ship_pos
                };
                p.at(p.position.unwrap_or(fallback_pos))
            })
            .collect();
        let targeting_me = self.aggressors.iter().any(|a| a.targeting_me);
        let attacking_me = self.aggressors.iter().any(|a| a.attacking_me);
        let nearest_player_m = self
            .nearby_players
            .iter()
            .map(|p| p.distance_m)
            .fold(f64::INFINITY, f64::min);
        let nearby_raiders: Vec<NearbyRaider> = self
            .aggressors
            .iter()
            .filter(|a| a.npc)
            .map(|a| NearbyRaider {
                ball_id: a.ball_id.clone(),
                name: if a.type_name.is_empty() {
                    a.name.clone()
                } else {
                    a.type_name.clone()
                },
                distance_m: a.distance_m,
                targeting_me: a.targeting_me,
                attacking_me: a.attacking_me,
                pos: None,
            })
            .collect();
        let nearest_raider_m = nearby_raiders
            .iter()
            .map(|r| r.distance_m)
            .fold(f64::INFINITY, f64::min);

        // Shade tells nothing about the sun outside. The atlas does, once a ship has been in it.
        let sunlit_external_k =
            if is_sunlight(self.external_k) { self.external_k } else { WorldState::default().sunlit_external_k };
        WorldState {
            pos: self.position.unwrap_or([0.0, 0.0, 0.0]),
            vel: self.velocity,
            speed_mps: self.speed,
            leaping: self.speed > 500.0,
            external_k: self.external_k,
            sunlit_external_k,
            internal_k: self.internal_k,
            overheat_at_k: self.overheat_at_k,
            heat_grace: self.heat_grace,
            heat_triggered: self.heat_triggered,
            heat_immune: self.heat_immune,
            strain_grace: self.strain_grace,
            strain_armed: self.strain_armed,
            strain_triggered: self.strain_triggered,
            corruption_grace: self.corruption_grace,
            corruption_armed: self.corruption_armed,
            corruption_triggered: self.corruption_triggered,
            corruption_immune: self.corruption_immune,
            shell_points: self.shell_points,
            shell_points_cap: self.shell_points_cap.max(1.0),
            hull_hp: self.hull_hp,
            hull_max: self.hull_hp.max(1.0),
            cap_mj: self.capacitor,
            cap_max_mj: self.capacitor_capacity.max(1.0),
            // A level the game has not told yet is no reason to give up a way out.
            fuel_kg: self.fuel.unwrap_or(WorldState::default().fuel_kg),
            ship_params: {
                let mut sp = WorldState::default().ship_params;
                if let Some(sublight) = self
                    .sublight_max_mps
                    .or(self.max_speed.filter(|&v| v > 0.0 && v < 400.0))
                    .filter(|&v| v > 0.0)
                {
                    sp.cruise_speed_mps = sublight;
                }
                sp.cap_mj = self.capacitor;
                sp.cap_max_mj = self.capacitor_capacity.max(1.0);
                sp.fuel_units = self.fuel.unwrap_or(sp.fuel_units);
                sp
            },
            kill_zones,
            nearby_players,
            nearby_raiders,
            threats: ThreatSnapshot {
                under_active_fire: attacking_me,
                attacking_me,
                targeting_me,
                nearest_player_m: if nearest_player_m.is_finite() {
                    Some(nearest_player_m)
                } else {
                    None
                },
                nearest_raider_m: if nearest_raider_m.is_finite() {
                    Some(nearest_raider_m)
                } else {
                    None
                },
                ..ThreatSnapshot::default()
            },
            ..WorldState::default()
        }
    }

    /// Runs the shared `ghost_world::safety_filter` certifier on a proposed Cast commit.
    pub fn certify_cast(
        &self,
        target_pos: Option<[f64; 3]>,
        landing_spread_m: f64,
        dest_external_k: f64,
        dest_external_k_known: bool,
        thermal_salves: u32,
        avoid_zones: &[AvoidZone],
    ) -> SafetyDecision {
        self.certify_cast_with_context(
            target_pos,
            landing_spread_m,
            dest_external_k,
            dest_external_k_known,
            thermal_salves,
            avoid_zones,
            None,
            None,
        )
    }

    /// Runs the shared `ghost_world::safety_filter` certifier on a proposed Cast commit,
    /// supplying known atlas shade cover distances around `target_pos` and fitted
    /// `leap_speed_mps` when available (with strict zero-injury default).
    #[allow(clippy::too_many_arguments)]
    pub fn certify_cast_with_context(
        &self,
        target_pos: Option<[f64; 3]>,
        landing_spread_m: f64,
        dest_external_k: f64,
        dest_external_k_known: bool,
        thermal_salves: u32,
        avoid_zones: &[AvoidZone],
        atlas: Option<&ghost_world::Atlas>,
        leap_speed_mps: Option<f64>,
    ) -> SafetyDecision {
        self.certify_cast_with_budget(
            target_pos,
            landing_spread_m,
            dest_external_k,
            dest_external_k_known,
            thermal_salves,
            avoid_zones,
            atlas,
            leap_speed_mps,
            None,
            0.0,
        )
        .0
    }

    /// Runs the shared `ghost_world::safety_filter` certifier on a proposed Cast commit under an
    /// effective new-Shell-injury budget (`0.0` = strict zero-injury refusal; positive or
    /// `f64::INFINITY` = allow up to that many new injuries while the Shell survives when a
    /// recovery path exists: below-overheat landing, known shade within 200 km, or fuel to cast
    /// out below 800 K), returning both the decision and the blind-arrival thermal forecast.
    #[allow(clippy::too_many_arguments)]
    pub fn certify_cast_with_budget(
        &self,
        target_pos: Option<[f64; 3]>,
        landing_spread_m: f64,
        dest_external_k: f64,
        dest_external_k_known: bool,
        thermal_salves: u32,
        avoid_zones: &[AvoidZone],
        atlas: Option<&ghost_world::Atlas>,
        leap_speed_mps: Option<f64>,
        cast_fuel_kg: Option<f64>,
        max_shell_injuries: f64,
    ) -> (SafetyDecision, ghost_world::safety_filter::CastCommitThermal) {
        let mut ws = self.to_world_state(avoid_zones);
        ws.thermal_salves = thermal_salves;
        ws.max_shell_injuries = max_shell_injuries.max(0.0);
        if let Some(v) = leap_speed_mps.filter(|v| v.is_finite() && *v > 0.0) {
            ws.ship_params.leap_speed_mps = v;
            ws.ship_params.has_online_leap = true;
        }
        let (nearest_atlas_cover_m, second_atlas_cover_m) = target_pos
            .map(|tp| atlas_cast_cover_distances(atlas, self.solar_system_id, tp))
            .unwrap_or((None, None));
        let cal = SafetyCalibration::default();
        let projected_dest_k = if !dest_external_k_known
            && dest_external_k > ghost_world::safety_filter::EXTREME_HEAT_EXTERNAL_K
        {
            ws.sunlit_external_k
                .min(ghost_world::safety_filter::EXTREME_HEAT_EXTERNAL_K)
        } else {
            dest_external_k
        };
        ws.cast_can_escape_by_cast = has_fuel_for_cast_out(
            self.fuel,
            0.0,
            cast_fuel_kg
                .filter(|v| v.is_finite() && *v > 0.0)
                .unwrap_or(crate::fuel::DEFAULT_PER_CAST_FUEL_KG),
            projected_dest_k,
        );
        let cover_dist_m = second_atlas_cover_m
            .or(nearest_atlas_cover_m)
            .unwrap_or(200_000.0)
            + landing_spread_m.max(0.0);
        let forecast = ghost_world::safety_filter::forecast_cast_commit(
            &ws,
            projected_dest_k,
            cover_dist_m,
            &cal,
        );
        let action = ProposedAction::CastCommit {
            target_pos,
            landing_spread_m,
            nearest_atlas_cover_m,
            second_atlas_cover_m,
            dest_external_k,
            dest_external_k_known,
        };
        (evaluate_safety_filter(&ws, &action, &cal), forecast)
    }
}

pub async fn count_salves_quick(client: &mut impl GhostClient) -> u32 {
    let Ok(cargo) = client.call("list_cargo", json!({})).await else {
        return 0;
    };
    let mut salves = 0u64;
    for item in cargo["items"].as_array().into_iter().flatten() {
        let name = item["type_name"].as_str().unwrap_or("");
        if name.eq_ignore_ascii_case("Thermal Salve") {
            salves = salves.saturating_add(item["quantity"].as_f64().unwrap_or(0.0).max(0.0) as u64);
        }
    }
    u32::try_from(salves).unwrap_or(u32::MAX)
}

/// Minimum blind-arrival escape distance (m) assumed on the far side of a hot Stargate when no
/// shade is known within `CAST_RECOVERY_SHADE_RANGE_M` (200 km) and no cast out is available.
const JUMP_BLIND_COVER_DIST_M: f64 = 400_000.0;

/// Looks up the destination system ID, return Stargate position, and predicted external
/// temperature (K) at the return gate in `gate_to` pointing back to `origin_system_id`.
/// Returns `None` when the destination system, return gate position, stars, or frostline are
/// missing from the atlas.
fn far_gate_landing(
    atlas: &ghost_world::Atlas,
    origin_system_id: u64,
    gate_to: &str,
) -> Option<(u64, [f64; 3], f64)> {
    let trimmed = gate_to.trim();
    let stripped = trimmed
        .strip_prefix("Stargate (")
        .and_then(|s| s.strip_suffix(')'))
        .unwrap_or(trimmed)
        .trim();
    if stripped.is_empty() {
        return None;
    }
    let dest_sys = stripped
        .parse::<u64>()
        .ok()
        .or_else(|| atlas.system_id_by_name(stripped))?;
    if dest_sys == origin_system_id {
        return None;
    }
    let sys = atlas.system(dest_sys)?;
    let back_name = atlas
        .system(origin_system_id)
        .map(|s| s.system_name.trim())
        .filter(|n| !n.is_empty());
    let origin_id_str = origin_system_id.to_string();
    let lm = sys
        .landmarks
        .iter()
        .find(|lm| lm.to_system_id == Some(origin_system_id))
        .or_else(|| back_name.and_then(|n| sys.find_landmark(n, Some("gate"))))
        .or_else(|| sys.find_landmark(&origin_id_str, Some("gate")))?;
    let dest_k = back_name
        .and_then(|n| atlas.gate_landing_external_k(dest_sys, n, 0.0).ok())
        .or_else(|| atlas.landing_external_k(dest_sys, lm.position, 0.0).ok())?;
    Some((dest_sys, lm.position, dest_k))
}

/// Runs the shared `ghost_world::safety_filter` certifier on a Stargate jump.
///
/// Fast-paths when shaded (0 extra RPCs); when sunlit, reads live `list_cargo` Thermal Salves
/// first (1 RPC) and falls back to `build_live_world_state` only when salves alone cannot carry
/// sunlit space so steady-state RPC traffic stays minimal.
pub async fn certify_jump_live(
    client: &mut impl GhostClient,
    snapshot: &SafetySnapshot,
    avoid_zones: &[AvoidZone],
) -> SafetyDecision {
    certify_jump_live_to(client, snapshot, avoid_zones, None, None, false).await
}

/// Runs the shared `ghost_world::safety_filter` certifier on a Stargate jump, and when not
/// fleeing (`!is_fleeing`), also checks whether the ship can survive the sun at the return gate
/// on the far side using `atlas` (`gate_landing_external_k`). A destination system or gate that
/// the atlas does not know is never a reason to refuse.
pub async fn certify_jump_live_to(
    client: &mut impl GhostClient,
    snapshot: &SafetySnapshot,
    avoid_zones: &[AvoidZone],
    atlas: Option<&ghost_world::Atlas>,
    gate_to: Option<&str>,
    is_fleeing: bool,
) -> SafetyDecision {
    let cal = SafetyCalibration::default();
    let mut ws = snapshot.to_world_state(avoid_zones);
    let mut live_salves: Option<u32> = None;
    let origin_decision = if snapshot.external_k >= ghost_world::SHADOW_TEMP_K {
        let salves = count_salves_quick(client).await;
        live_salves = Some(salves);
        ws.thermal_salves = salves;
        let first = evaluate_safety_filter(&ws, &ProposedAction::Jump, &cal);
        if matches!(first, SafetyDecision::Allow { .. }) {
            first
        } else {
            ws = build_live_world_state(client, snapshot, avoid_zones).await;
            live_salves = Some(ws.thermal_salves);
            evaluate_safety_filter(&ws, &ProposedAction::Jump, &cal)
        }
    } else {
        evaluate_safety_filter(&ws, &ProposedAction::Jump, &cal)
    };
    if !matches!(origin_decision, SafetyDecision::Allow { .. }) || is_fleeing {
        return origin_decision;
    }
    let Some((dest_sys, dest_pos, dest_k)) = atlas
        .zip(gate_to)
        .and_then(|(at, g)| far_gate_landing(at, snapshot.solar_system_id, g))
    else {
        return origin_decision;
    };
    if dest_k + cal.idle_heat_offset_k < snapshot.overheat_at_k {
        return origin_decision;
    }
    if has_fuel_for_cast_out(snapshot.fuel, 0.0, 0.0, dest_k) {
        return origin_decision;
    }
    let salves = match live_salves {
        Some(n) => n,
        None => count_salves_quick(client).await,
    };
    let (nearest_cover_m, second_cover_m) = atlas_cast_cover_distances(atlas, dest_sys, dest_pos);
    let has_nearby_shade = nearest_cover_m.is_some();
    let cover_dist_m = if has_nearby_shade {
        second_cover_m.or(nearest_cover_m).unwrap_or(CAST_RECOVERY_SHADE_RANGE_M)
    } else {
        JUMP_BLIND_COVER_DIST_M
    };
    let mut dest_ws = snapshot.to_world_state(avoid_zones);
    dest_ws.thermal_salves = salves;
    let thermal = ghost_world::safety_filter::forecast_cast_commit(&dest_ws, dest_k, cover_dist_m, &cal);
    if !thermal.survives {
        let cover_note = if has_nearby_shade {
            format!("nearest shade {:.0} km away", cover_dist_m / 1_000.0)
        } else {
            "no known shade within 200 km and no fuel to cast out".to_owned()
        };
        return SafetyDecision::RejectInfeasible {
            best_backup: None,
            reason: format!(
                "far gate in system {dest_sys} sits in {dest_k:.0} K sun (shell={:.1}/{:.1}, projected={:.1}, new_injuries={:.1}, thermal_salves={salves}, {cover_note})",
                snapshot.shell_points,
                snapshot.shell_points_cap,
                thermal.shell_points,
                thermal.new_shell_injuries,
            ),
        };
    }
    origin_decision
}

/// Runs the shared `ghost_world::safety_filter` certifier on `StartMining`.
pub async fn certify_start_mining_live(
    client: &mut impl GhostClient,
    snapshot: &SafetySnapshot,
    target_ball_id: &str,
    target_pos: Option<[f64; 3]>,
    avoid_zones: &[AvoidZone],
) -> SafetyDecision {
    let action = ProposedAction::StartMining {
        target_ball_id: target_ball_id.to_owned(),
        target_pos,
    };
    certify_beam_live(client, snapshot, &action, avoid_zones).await
}

/// The same for a beam that is on and moves from one point to another.
pub async fn certify_aim_mining_live(
    client: &mut impl GhostClient,
    snapshot: &SafetySnapshot,
    target_ball_id: &str,
    prev_aim_pos: [f64; 3],
    new_aim_pos: [f64; 3],
    avoid_zones: &[AvoidZone],
) -> SafetyDecision {
    let action = ProposedAction::AimMining {
        target_ball_id: target_ball_id.to_owned(),
        prev_aim_pos,
        new_aim_pos,
    };
    certify_beam_live(client, snapshot, &action, avoid_zones).await
}

/// A beam that hits nothing, or that is through its rock, goes on for 14 km.
pub const LONGEST_BEAM_M: f64 = 15_000.0;

/// Who is so near to the line of a beam from the ship through `aim` that it could touch them, in words: a player, a
/// friend or a ship of the game. Without an aim that is everyone within [`BEAM_FIRE_PLAYER_MASK_M`].
pub async fn near_the_beam(
    client: &mut impl GhostClient,
    snapshot: &SafetySnapshot,
    aim: Option<[f64; 3]>,
) -> Option<String> {
    let here = snapshot.position?;
    let ships = snapshot.nearby_players.iter().chain(&snapshot.friends).chain(&snapshot.npcs);
    let within_m = if aim.is_some() { LONGEST_BEAM_M } else { BEAM_FIRE_PLAYER_MASK_M };
    let mut ships: Vec<_> = ships.filter(|ship| ship.distance_m < within_m).cloned().collect();
    ships.sort_by(|a, b| a.distance_m.total_cmp(&b.distance_m));
    let nearest = ships.first()?.label().to_owned();
    let Some(way) = aim.and_then(|aim| normalize(sub(aim, here))) else {
        return Some(format!("the game does not say where the rock is, and {nearest} is near"));
    };
    place_ships(client, here, &mut ships).await;
    let placed: Vec<_> = ships.iter().filter_map(|ship| Some(ship.at(ship.position?))).collect();
    let line = check_beam_corridor(here, add(here, scale(way, LONGEST_BEAM_M)), None, &placed);
    line.blocking_player.map(|name| format!("{name} is {:.0} m from the line of the beam", line.clearance_m))
}

/// Asks only for what the verdict needs: where the nearby players are now, as `snapshot` can be some seconds old, when
/// sunlit the live `list_cargo` Thermal Salves, and all of `build_live_world_state` when salves alone cannot carry sunlit
/// space or the game does not say where a player is.
async fn certify_beam_live(
    client: &mut impl GhostClient,
    snapshot: &SafetySnapshot,
    action: &ProposedAction,
    avoid_zones: &[AvoidZone],
) -> SafetyDecision {
    let cal = SafetyCalibration::default();
    let mut snapshot = snapshot.clone();
    let friends = std::mem::take(&mut snapshot.friends);
    snapshot.all_players.extend(friends.iter().cloned());
    snapshot.nearby_players.extend(friends);
    if let Some(here) = snapshot.position
        && !snapshot.nearby_players.is_empty()
    {
        place_ships(client, here, &mut snapshot.nearby_players).await;
    }
    if snapshot.nearby_players.iter().all(|p| p.position.is_some()) {
        let mut ws = snapshot.to_world_state(avoid_zones);
        let sunlit = snapshot.external_k >= ghost_world::SHADOW_TEMP_K;
        if sunlit {
            ws.thermal_salves = count_salves_quick(client).await;
        }
        let first = evaluate_safety_filter(&ws, action, &cal);
        if !sunlit || matches!(first, SafetyDecision::Allow { .. }) {
            return first;
        }
    }
    let ws = build_live_world_state(client, &snapshot, avoid_zones).await;
    evaluate_safety_filter(&ws, action, &cal)
}

/// Resolves 3D positions and derives observed speed for any `all_players` whose `speed` was
/// omitted (`speed: null`, build 3871971+).
///
/// On first sighting of an unknown-speed player, records their 3D position / distance, waits
/// `sample_wait` (e.g. ~1-2 s live), and takes a second bracketed `get_ship_state`, `list_ships`,
/// and `get_direction` observation before setting `speed_mps` and `speed_known = true`. Subsequent
/// polls compare instantaneously against `samples` with zero extra sleep, immediately catching any
/// ship that starts moving.
pub async fn verify_unknown_player_speeds(
    client: &mut impl GhostClient,
    snap: &mut SafetySnapshot,
    samples: &mut HashMap<String, ObservedShipSample>,
    sample_wait: Duration,
) {
    verify_selected_player_speeds(client, snap, samples, sample_wait, None).await;
}

/// Minimum interval between background tangential `get_direction` re-probes for an
/// already-verified unarmed player whose `list_ships` distance still matches their verified 3D
/// anchor. Radial motion and closing are caught immediately on every tick at zero RPC cost via
/// `|distance_m - norm(prev.pos - here)|`, and at most one stale player is re-probed per poll so
/// multiple unarmed ships never crowd out Leap RPCs.
const UNARMED_REVERIFY_INTERVAL: Duration = Duration::from_secs(6);

// Fetches our own ship position in the same `call_batch` before and after `get_direction`
// (and optionally `list_ships`) so flying or Leaping between separate RPCs cannot turn a
// stationary player into a phantom mover.
async fn sample_positions_batched(
    client: &mut impl GhostClient,
    snap: &mut SafetySnapshot,
    ids: &[String],
    include_list_ships: bool,
) -> HashMap<String, ([f64; 3], f64)> {
    let mut out: HashMap<String, ([f64; 3], f64)> = HashMap::new();
    let mut did_list_ships = !include_list_ships;
    let mut offset = 0usize;
    let bracket_ship_state = include_list_ships || snap.speed >= 1.0 || snap.position.is_none();
    while offset < ids.len() {
        let need_list = !did_list_ships;
        let overhead = match (bracket_ship_state, need_list) {
            (true, true) => 3,
            (true, false) => 2,
            (false, true) => 1,
            (false, false) => 0,
        };
        let chunk_len = MAX_BATCH_CALLS.saturating_sub(overhead).max(1);
        let chunk = &ids[offset..(offset + chunk_len).min(ids.len())];
        offset += chunk.len();

        let mut calls: Vec<(&str, Value)> = Vec::with_capacity(chunk.len() + overhead);
        if bracket_ship_state {
            calls.push(("get_ship_state", json!({})));
        }
        if need_list {
            calls.push(("list_ships", json!({})));
            did_list_ships = true;
        }
        for id in chunk {
            calls.push(("get_direction", json!({"ball_id": id})));
        }
        if bracket_ship_state {
            calls.push(("get_ship_state", json!({})));
        }

        let Ok(mut reps) = client.call_batch(&calls).await else {
            continue;
        };
        if reps.len() < chunk.len() + overhead {
            continue;
        }
        let st_after = if bracket_ship_state {
            reps.pop().and_then(Result::ok)
        } else {
            None
        };
        let mut it = reps.into_iter();
        let st_before = if bracket_ship_state {
            it.next().and_then(Result::ok)
        } else {
            None
        };
        let ships_rep = if need_list {
            it.next().and_then(Result::ok)
        } else {
            None
        };

        if let Some(ships2) = ships_rep {
            let mut dist2: HashMap<String, f64> = HashMap::new();
            for entry in ships2["ships"].as_array().into_iter().flatten() {
                let bid = entry["ball_id"]
                    .as_str()
                    .map(str::to_owned)
                    .or_else(|| entry["ball_id"].as_u64().map(|n| n.to_string()))
                    .unwrap_or_default();
                if let Some(d) = entry["distance"].as_f64().filter(|v| v.is_finite()) {
                    dist2.insert(bid, d);
                }
            }
            for p in &mut snap.nearby_players {
                if let Some(&d) = dist2.get(&p.ball_id) {
                    p.distance_m = d;
                }
            }
            for p in &mut snap.all_players {
                if let Some(&d) = dist2.get(&p.ball_id) {
                    p.distance_m = d;
                }
            }
        }

        let pos_before = st_before.as_ref().and_then(|v| parse_vec3(&v["position"]));
        let pos_after = st_after.as_ref().and_then(|v| parse_vec3(&v["position"]));
        if let Some(pos) = pos_after.or(pos_before) {
            snap.position = Some(pos);
        }
        if let Some(spd) = st_after
            .as_ref()
            .or(st_before.as_ref())
            .and_then(|v| v["speed"].as_f64())
            .filter(|v| v.is_finite())
        {
            snap.speed = spd;
        }

        let prefix = if need_list { 2usize } else { 1usize };
        let span = (chunk.len() + prefix) as f64;
        let batch_err_m = match (pos_before, pos_after) {
            (Some(pb), Some(pa)) => 0.5 * norm(sub(pa, pb)),
            _ => 0.0,
        };

        for (i, (bid, rep)) in chunk.iter().zip(it).enumerate() {
            let ship_pos = match (pos_before, pos_after) {
                (Some(pb), Some(pa)) => {
                    let frac = (prefix + i) as f64 / span;
                    Some(add(pb, scale(sub(pa, pb), frac)))
                }
                _ => pos_after.or(pos_before).or(snap.position),
            };
            if let (Some(sp), Ok(dir_reply)) = (ship_pos, rep)
                && let Some(dir) = parse_vec3(&dir_reply["direction"])
                && let Some(dist) = dir_reply["centre_distance"]
                    .as_f64()
                    .or_else(|| dir_reply["distance"].as_f64())
                && dist.is_finite()
            {
                out.insert(bid.clone(), (add(sp, scale(dir, dist)), batch_err_m));
            }
        }
    }
    out
}

/// Measures speeds for unknown-speed players qualifying for parked odds across consecutive
/// ordinary looks: no sleep, no extra second batch, and no `get_direction` RPCs while a Leap is
/// ordered or under way. On the first look, only records a sample (`speed_known` stays `false`);
/// on the next look, compares against that sample to set `speed_mps`, `speed_known = true`, and
/// `closing`. A distance without a direction only ever shows that they move, never that they are parked, and two places
/// show that only when they are further apart in time than their error could hide. Returns `true` when any player's speed or closing flag was updated.
pub async fn observe_unknown_player_speeds(
    client: &mut impl GhostClient,
    snap: &mut SafetySnapshot,
    samples: &mut HashMap<String, ObservedShipSample>,
    limits: &SafetyLimits,
    leap_active: bool,
) -> bool {
    let active_ids: HashSet<String> = snap
        .nearby_players
        .iter()
        .chain(&snap.all_players)
        .map(|p| p.ball_id.clone())
        .collect();
    samples.retain(|id, _| active_ids.contains(id));

    let now = tokio::time::Instant::now();
    let skip_direction_probe =
        leap_active || snap.speed >= 500.0 || snap.max_speed.is_some_and(|v| v >= 500.0);
    let mut probe_ids: Vec<String> = Vec::new();
    let mut candidate_ids: HashSet<String> = HashSet::new();
    let mut tangential_reprobe_queued = false;

    for p in &snap.all_players {
        if p.speed_known || p.ball_id.is_empty() {
            continue;
        }
        if !may_qualify_for_parked_odds(p, limits, snap.hull_hp) {
            continue;
        }
        candidate_ids.insert(p.ball_id.clone());
        if skip_direction_probe
            || snap.position.is_none()
            || (p.distance_m > 100_000.0 && !snap.danger.as_ref().is_some_and(|d| d.counts(&p.ball_id)))
        {
            continue;
        }
        if let Some(prev) = samples.get(&p.ball_id).copied() {
            let elapsed = now.duration_since(prev.at);
            let dt = elapsed.as_secs_f64().max(0.25);
            let delta = prev.distance_m - p.distance_m;
            let own_move = prev
                .own_pos
                .zip(snap.position)
                .map_or(snap.speed * dt, |(oa, ob)| norm(sub(ob, oa)));
            let radial_moving = ((delta.abs() - own_move) / dt).max(0.0) >= CRAFT_PARKED_SPEED_MPS;
            if !prev.verified {
                // (sooner, the error of the two places could hide that they move)
                if !radial_moving && elapsed.as_secs_f64() >= clear_after_s(&prev) {
                    probe_ids.push(p.ball_id.clone());
                }
            } else if !radial_moving && prev.speed_mps < CRAFT_PARKED_SPEED_MPS {
                let stale = elapsed >= UNARMED_REVERIFY_INTERVAL || prev.pos.is_none();
                if stale && !tangential_reprobe_queued {
                    tangential_reprobe_queued = true;
                    probe_ids.push(p.ball_id.clone());
                }
            }
        } else {
            probe_ids.push(p.ball_id.clone());
        }
    }

    if candidate_ids.is_empty() {
        return false;
    }

    // Cap to at most one `get_direction` probe per look so passive speed observation never crowds
    // out Leap or combat RPCs, except for those on whom a decision to leave rests.
    let must_be_told = |id: &String| snap.danger.as_ref().is_some_and(|danger| danger.must_leave() && danger.counts(id));
    probe_ids.sort_by_key(|id| !must_be_told(id));
    let told_now = probe_ids.iter().filter(|id| must_be_told(id)).count();
    probe_ids.truncate(told_now.max(1));

    let cur_positions = if !probe_ids.is_empty() {
        Box::pin(sample_positions_batched(client, snap, &probe_ids, false)).await
    } else {
        HashMap::new()
    };

    let now1 = tokio::time::Instant::now();
    let mut updated: HashMap<String, (f64, Option<[f64; 3]>, bool)> = HashMap::new();
    for p in &mut snap.all_players {
        if p.speed_known || !candidate_ids.contains(&p.ball_id) {
            continue;
        }
        let queried = cur_positions.get(&p.ball_id).copied();
        let (cur_pos, cur_err_m) = queried.map_or((p.position, 0.0), |(pt, err)| (Some(pt), err));
        let Some(prev) = samples.get(&p.ball_id).copied() else {
            samples.insert(
                p.ball_id.clone(),
                ObservedShipSample {
                    pos: cur_pos,
                    own_pos: snap.position,
                    pos_err_m: cur_err_m,
                    distance_m: p.distance_m,
                    speed_mps: 0.0,
                    closing: false,
                    verified: false,
                    at: now1,
                },
            );
            continue;
        };

        let dt = now1.duration_since(prev.at).as_secs_f64().max(0.25);
        let delta = prev.distance_m - p.distance_m;
        let own_move = prev
            .own_pos
            .zip(snap.position)
            .map_or(snap.speed * dt, |(oa, ob)| norm(sub(ob, oa)));

        // Re-use a verified stationary anchor when we skipped `get_direction` (e.g. while Leaping
        // or between periodic tangential re-probes), still catching radial motion immediately.
        if prev.verified && queried.is_none() {
            let (moved_radially, closing_now) =
                if let (Some(prev_pos), Some(here)) = (prev.pos, snap.position) {
                    let expected_dist = norm(sub(prev_pos, here));
                    let pos_tol_m = prev.pos_err_m + (snap.speed * 0.15).max(5.0);
                    let radial_drift = (p.distance_m - expected_dist).abs();
                    let radial_closing = expected_dist - p.distance_m;
                    let closing = radial_closing > pos_tol_m + 50.0
                        || (radial_closing > pos_tol_m
                            && (radial_closing - pos_tol_m) / dt >= CRAFT_PARKED_SPEED_MPS);
                    (radial_drift > pos_tol_m, closing)
                } else {
                    ((delta.abs() - own_move) > 5.0, (delta - own_move) > 50.0)
                };
            let is_closing = prev.closing || closing_now;
            let spd = if is_closing {
                prev.speed_mps.max(CRAFT_PARKED_SPEED_MPS)
            } else if moved_radially {
                ((delta.abs() - own_move) / dt).max(CRAFT_PARKED_SPEED_MPS)
            } else {
                prev.speed_mps
            };
            let pos = (spd < CRAFT_PARKED_SPEED_MPS).then_some(prev.pos).flatten();
            p.speed_mps = spd;
            p.speed_known = true;
            p.closing |= is_closing;
            p.position = pos;
            if is_closing && !prev.closing {
                samples.insert(p.ball_id.clone(), ObservedShipSample { closing: true, ..prev });
            }
            updated.insert(p.ball_id.clone(), (spd, pos, p.closing));
            continue;
        }

        let (speed_mps, is_closing) = if let (Some(a), Some(b)) = (prev.pos, cur_pos) {
            let moved_vec = sub(b, a);
            let err_tol = prev.pos_err_m + cur_err_m;
            let eff_mps = (norm(moved_vec) - err_tol).max(0.0) / dt;
            let toward_us = snap
                .position
                .and_then(|here| normalize(sub(here, a)))
                .map_or(0.0, |dir| (ghost_world::shapes::dot(moved_vec, dir) - err_tol).max(0.0));
            if eff_mps < CRAFT_PARKED_SPEED_MPS && (norm(moved_vec) + err_tol) / dt >= CRAFT_PARKED_SPEED_MPS {
                // Too little time for the error of the two places: what was known stays, and so does the first place.
                if prev.verified {
                    p.speed_mps = prev.speed_mps;
                    p.speed_known = true;
                    p.closing |= prev.closing;
                    p.position = prev.pos;
                    updated.insert(p.ball_id.clone(), (prev.speed_mps, prev.pos, p.closing));
                } else if cur_err_m > prev.pos_err_m {
                    // (a ship under way sees less exactly than it did at rest, and takes that much longer to tell)
                    samples.insert(p.ball_id.clone(), ObservedShipSample { pos_err_m: cur_err_m, ..prev });
                }
                continue;
            }
            (eff_mps, (eff_mps >= CRAFT_PARKED_SPEED_MPS && toward_us > 0.0) || toward_us > 50.0)
        } else {
            // A way sideways or the ship's own can hide how they move, so this is the least speed they have.
            let least_mps = ((delta.abs() - own_move) / dt).max(0.0);
            let is_closing = (delta - own_move) > 50.0 || (delta - own_move) / dt >= CRAFT_PARKED_SPEED_MPS;
            if least_mps < CRAFT_PARKED_SPEED_MPS && !is_closing {
                // A place seen before stays, so that the next direction can be compared with it.
                if prev.pos.is_none() {
                    samples.insert(
                        p.ball_id.clone(),
                        ObservedShipSample {
                            pos: cur_pos,
                            own_pos: snap.position,
                            pos_err_m: cur_err_m,
                            distance_m: p.distance_m,
                            at: now1,
                            ..prev
                        },
                    );
                }
                continue;
            }
            (least_mps, is_closing)
        };
        p.speed_mps = speed_mps;
        p.speed_known = true;
        p.closing |= is_closing;
        p.position = cur_pos.or(prev.pos);
        samples.insert(
            p.ball_id.clone(),
            ObservedShipSample {
                pos: p.position,
                own_pos: snap.position,
                pos_err_m: cur_err_m,
                distance_m: p.distance_m,
                speed_mps,
                closing: p.closing,
                verified: true,
                at: now1,
            },
        );
        updated.insert(p.ball_id.clone(), (speed_mps, p.position, p.closing));
    }
    if updated.is_empty() {
        return false;
    }
    for p in &mut snap.nearby_players {
        if let Some(&(spd, pos, closing)) = updated.get(&p.ball_id) {
            p.speed_mps = spd;
            p.speed_known = true;
            p.closing |= closing;
            p.position = pos;
        }
    }
    true
}

async fn verify_selected_player_speeds(
    client: &mut impl GhostClient,
    snap: &mut SafetySnapshot,
    samples: &mut HashMap<String, ObservedShipSample>,
    sample_wait: Duration,
    only_exempt: Option<&SafetyLimits>,
) {
    let active_ids: HashSet<String> = snap
        .nearby_players
        .iter()
        .chain(&snap.all_players)
        .map(|p| p.ball_id.clone())
        .collect();
    samples.retain(|id, _| active_ids.contains(id));

    let now_check = tokio::time::Instant::now();
    let is_leaping = snap.speed >= 500.0 || snap.max_speed.is_some_and(|v| v >= 500.0);
    let mut reused: HashMap<String, (f64, Option<[f64; 3]>, bool)> = HashMap::new();
    let mut unknown_ids: Vec<String> = Vec::new();
    let mut tangential_reprobe_queued = false;
    for p in &mut snap.all_players {
        if p.speed_known || p.ball_id.is_empty() {
            continue;
        }
        if let Some(limits) = only_exempt
            && !is_parked_exemption_candidate(p, snap.hull_hp, limits)
        {
            continue;
        }
        // For already-verified unarmed or duel-harmless players, compare `list_ships` distance
        // against their verified 3D anchor from our current position at zero RPC cost. Any closing
        // motion is flagged immediately; stationary anchors skip `get_direction` while Leaping and
        // cap periodic tangential re-checks to at most one stale player per poll.
        if only_exempt.is_some()
            && let Some(prev) = samples.get(&p.ball_id).copied()
            && prev.verified
        {
            let dt = now_check.duration_since(prev.at).as_secs_f64().max(0.25);
            let (moved_radially, closing_now) =
                if let (Some(prev_pos), Some(here)) = (prev.pos, snap.position) {
                    let expected_dist = norm(sub(prev_pos, here));
                    let pos_tol_m = prev.pos_err_m + (snap.speed * 0.15).max(5.0);
                    let radial_drift = (p.distance_m - expected_dist).abs();
                    let radial_closing = expected_dist - p.distance_m;
                    let closing = radial_closing > pos_tol_m + 50.0
                        || (radial_closing > pos_tol_m
                            && (radial_closing - pos_tol_m) / dt >= CRAFT_PARKED_SPEED_MPS);
                    (radial_drift > pos_tol_m, closing)
                } else {
                    let delta = prev.distance_m - p.distance_m;
                    let own_move = prev
                        .own_pos
                        .zip(snap.position)
                        .map_or(snap.speed * dt, |(oa, ob)| norm(sub(ob, oa)));
                    ((delta.abs() - own_move) > 5.0, (delta - own_move) > 50.0)
                };
            let is_closing = prev.closing || closing_now;
            let stale = now_check.duration_since(prev.at) >= UNARMED_REVERIFY_INTERVAL;
            let reuse = is_leaping
                || is_closing
                || (!moved_radially && (!stale || tangential_reprobe_queued));
            if reuse {
                let spd = if is_closing {
                    prev.speed_mps.max(CRAFT_PARKED_SPEED_MPS)
                } else {
                    prev.speed_mps
                };
                p.speed_mps = spd;
                p.speed_known = true;
                p.closing |= is_closing;
                p.position = prev.pos;
                reused.insert(p.ball_id.clone(), (spd, prev.pos, p.closing));
                continue;
            }
            if !moved_radially && stale {
                tangential_reprobe_queued = true;
            }
        }
        unknown_ids.push(p.ball_id.clone());
    }
    if !reused.is_empty() {
        for p in &mut snap.nearby_players {
            if let Some(&(spd, pos, closing)) = reused.get(&p.ball_id) {
                p.speed_mps = spd;
                p.speed_known = true;
                p.closing |= closing;
                p.position = pos;
            }
        }
    }
    if unknown_ids.is_empty() {
        return;
    }
    let query_set: HashSet<&str> = unknown_ids.iter().map(String::as_str).collect();

    // 1. Resolve current 3D positions for selected unknown-speed players in one bracketed batch.
    let mut cur_positions = if snap.position.is_some() {
        Box::pin(sample_positions_batched(client, snap, &unknown_ids, false)).await
    } else {
        HashMap::new()
    };

    // 2. If any selected unknown-speed player has no prior observation yet, seed `samples`, pause
    //    briefly, and take a fresh second reading so `parked_ok` and unarmed checks verify motion.
    let now0 = tokio::time::Instant::now();
    let needs_second_sample = unknown_ids.iter().any(|id| !samples.contains_key(id));
    if needs_second_sample {
        for p in &snap.all_players {
            if !p.speed_known
                && query_set.contains(p.ball_id.as_str())
                && !samples.contains_key(&p.ball_id)
            {
                let (pos, pos_err_m) = cur_positions
                    .get(&p.ball_id)
                    .copied()
                    .map_or((p.position, 0.0), |(pt, err)| (Some(pt), err));
                samples.insert(
                    p.ball_id.clone(),
                    ObservedShipSample {
                        pos,
                        own_pos: snap.position,
                        pos_err_m,
                        distance_m: p.distance_m,
                        speed_mps: 0.0,
                        closing: false,
                        verified: false,
                        at: now0,
                    },
                );
            }
        }
        if !sample_wait.is_zero() {
            let _ = client.wait_event(&[], sample_wait).await;
        }
        cur_positions = Box::pin(sample_positions_batched(client, snap, &unknown_ids, true)).await;
    }

    // 3. Derive observed speed from consecutive positions / distances and update both player lists.
    let now1 = tokio::time::Instant::now();
    let mut derived: HashMap<String, (f64, Option<[f64; 3]>, bool)> = HashMap::new();
    for p in &mut snap.all_players {
        if p.speed_known || !query_set.contains(p.ball_id.as_str()) {
            continue;
        }
        let (cur_pos, cur_err_m) = cur_positions
            .get(&p.ball_id)
            .copied()
            .map_or((p.position, 0.0), |(pt, err)| (Some(pt), err));
        let (speed_mps, closing) = if let Some(prev) = samples.get(&p.ball_id).copied() {
            let raw_dt = now1.duration_since(prev.at).as_secs_f64();
            let dt = if sample_wait.is_zero() && raw_dt < 0.05 {
                1.0
            } else {
                raw_dt.max(0.25)
            };
            let delta = prev.distance_m - p.distance_m;
            let own_move = prev
                .own_pos
                .zip(snap.position)
                .map_or(snap.speed * dt, |(oa, ob)| norm(sub(ob, oa)));
            let excess_rate = ((delta - own_move) / dt).max(0.0);
            let spd = if let (Some(a), Some(b)) = (prev.pos, cur_pos) {
                let raw_move = ghost_world::shapes::norm(ghost_world::shapes::sub(b, a));
                (raw_move - (prev.pos_err_m + cur_err_m)).max(0.0) / dt
            } else if snap.speed < CRAFT_PARKED_SPEED_MPS && own_move < CRAFT_PARKED_SPEED_MPS * dt
            {
                delta.abs() / dt
            } else {
                ((delta.abs() - own_move) / dt).max(0.0)
            };
            let is_closing = if let (Some(a), Some(b)) = (prev.pos, cur_pos) {
                let moved_vec = sub(b, a);
                let err_tol = prev.pos_err_m + cur_err_m;
                let eff_mps = (norm(moved_vec) - err_tol).max(0.0) / dt;
                let toward_us = snap
                    .position
                    .and_then(|here| normalize(sub(here, a)))
                    .map_or(0.0, |dir| (ghost_world::shapes::dot(moved_vec, dir) - err_tol).max(0.0));
                (eff_mps >= CRAFT_PARKED_SPEED_MPS && toward_us > 0.0) || toward_us > 50.0
            } else if snap.speed < CRAFT_PARKED_SPEED_MPS && own_move < CRAFT_PARKED_SPEED_MPS * dt
            {
                delta > 50.0 || (delta / dt).max(0.0) >= CRAFT_PARKED_SPEED_MPS
            } else {
                (delta - own_move) > 50.0 || excess_rate >= CRAFT_PARKED_SPEED_MPS
            };
            (spd, is_closing)
        } else {
            (0.0, false)
        };
        p.speed_mps = speed_mps;
        p.speed_known = true;
        p.closing |= closing;
        p.position = cur_pos;
        samples.insert(
            p.ball_id.clone(),
            ObservedShipSample {
                pos: cur_pos,
                own_pos: snap.position,
                pos_err_m: cur_err_m,
                distance_m: p.distance_m,
                speed_mps,
                closing: p.closing,
                verified: true,
                at: now1,
            },
        );
        derived.insert(p.ball_id.clone(), (speed_mps, cur_pos, p.closing));
    }
    for p in &mut snap.nearby_players {
        if let Some(&(spd, pos, closing)) = derived.get(&p.ball_id) {
            p.speed_mps = spd;
            p.speed_known = true;
            p.closing |= closing;
            p.position = pos;
        }
    }
}

/// Checks consecutive distance/position samples for known-speed unarmed players so a ship that
/// begins closing on ours (even if its reported `speed` lags or stays low) is marked `closing`
/// immediately without adding any RPCs. Returns `true` when any player was marked `closing`.
pub fn track_unarmed_closing(
    snap: &mut SafetySnapshot,
    samples: &mut HashMap<String, ObservedShipSample>,
    arms: &Arms,
) -> bool {
    track_selected_closing(snap, samples, |p, _| arms.is_unarmed(p))
}

fn track_selected_closing(
    snap: &mut SafetySnapshot,
    samples: &mut HashMap<String, ObservedShipSample>,
    mut include: impl FnMut(&NearbyShipSummary, f64) -> bool,
) -> bool {
    let now = tokio::time::Instant::now();
    let hull_hp = snap.hull_hp;
    let mut marked: HashSet<String> = HashSet::new();
    for p in &mut snap.all_players {
        if p.ball_id.is_empty() || !p.speed_known || !include(p, hull_hp) {
            continue;
        }
        let prev_sample = samples.get(&p.ball_id).copied();
        if let Some(prev) = prev_sample {
            let dt = now.duration_since(prev.at).as_secs_f64().max(0.1);
            let delta = prev.distance_m - p.distance_m;
            let own_move = prev
                .own_pos
                .zip(snap.position)
                .map_or(snap.speed * dt, |(oa, ob)| norm(sub(ob, oa)));
            let is_closing = if let (Some(a), Some(b)) = (prev.pos, p.position) {
                let moved_vec = sub(b, a);
                let eff_mps = (norm(moved_vec) - prev.pos_err_m).max(0.0) / dt;
                let toward_us = snap
                    .position
                    .and_then(|here| normalize(sub(here, a)))
                    .map_or(0.0, |dir| (ghost_world::shapes::dot(moved_vec, dir) - prev.pos_err_m).max(0.0));
                (eff_mps >= CRAFT_PARKED_SPEED_MPS && toward_us > 0.0) || toward_us > 50.0
            } else if snap.speed < CRAFT_PARKED_SPEED_MPS && own_move < CRAFT_PARKED_SPEED_MPS * dt
            {
                delta > 50.0 || (delta / dt).max(0.0) >= CRAFT_PARKED_SPEED_MPS
            } else {
                (delta - own_move) > 50.0 || ((delta - own_move) / dt).max(0.0) >= CRAFT_PARKED_SPEED_MPS
            };
            if is_closing {
                p.closing = true;
                marked.insert(p.ball_id.clone());
            }
        }
        if let Some(mut prev) = prev_sample.filter(|s| s.verified) {
            if p.closing && !prev.closing {
                prev.closing = true;
                samples.insert(p.ball_id.clone(), prev);
            }
            continue;
        }
        samples.insert(
            p.ball_id.clone(),
            ObservedShipSample {
                pos: p.position.or_else(|| prev_sample.and_then(|s| s.pos)),
                own_pos: snap.position,
                pos_err_m: prev_sample.map_or(0.0, |s| s.pos_err_m),
                distance_m: p.distance_m,
                speed_mps: p.speed_mps,
                closing: p.closing,
                verified: false,
                at: now,
            },
        );
    }
    if !marked.is_empty() {
        for p in &mut snap.nearby_players {
            if marked.contains(&p.ball_id) {
                p.closing = true;
            }
        }
    }
    !marked.is_empty()
}

/// Converts a `ghost_world::SafetyDecision` into an `anyhow::Result<()>`, returning an error
/// describing why the certifier rejected or preempted the action.
pub fn ensure_certified(label: &str, decision: SafetyDecision) -> Result<()> {
    match decision {
        SafetyDecision::Allow { .. } => Ok(()),
        SafetyDecision::RejectInfeasible { reason, .. } => {
            anyhow::bail!("{label} rejected by ghost-world safety certifier: {reason}")
        }
        SafetyDecision::PreemptForBackup { backup, reason, .. } => {
            anyhow::bail!(
                "{label} preempted by ghost-world safety certifier (backup {:?}): {reason}",
                backup.primitive
            )
        }
    }
}

/// Returns whether one entry from `list_nearby`, `list_overview`, or `list_collision_objects`
/// represents a solid static object that can cast real solar shade (excluding ships, drones,
/// non-occluding Dungeon Decor, clouds, beacons, and small containers).
fn is_solid_occluder_entry(obj: &Value) -> bool {
    let category = obj["category_name"].as_str().unwrap_or("");
    let group = obj["group_name"].as_str().unwrap_or("");
    let type_name = obj["type_name"].as_str().unwrap_or("");
    if category.eq_ignore_ascii_case("Ship")
        || category.eq_ignore_ascii_case("Drone")
        || group.eq_ignore_ascii_case("Dungeon Decor")
        || type_name.eq_ignore_ascii_case("Dungeon Decor")
        || group.eq_ignore_ascii_case("Cloud")
        || group.eq_ignore_ascii_case("Cosmic Anomaly")
        || group.eq_ignore_ascii_case("Effect Beacon")
        || group.eq_ignore_ascii_case("Cargo Container")
        || group.eq_ignore_ascii_case("Spawn Container")
    {
        return false;
    }
    obj["_collision_occluder"] == true
        || obj["_overview_occluder"] == true
        || obj["_lco_occluder"] == true
        || category.eq_ignore_ascii_case("Asteroid")
        || category.eq_ignore_ascii_case("Structure")
        || group.contains("Station")
        || type_name.contains("Station")
        || group.contains("Wreck")
        || type_name.contains("Wreck")
        || group.eq_ignore_ascii_case("Large Collidable Object")
        || group.eq_ignore_ascii_case("Large Collidable Structure")
}

/// Enriches a `SafetySnapshot` into a live `ghost_world::WorldState` by querying star positions,
/// up to 6 nearest solid occluders, cargo consumables, and 3D positions for nearby players.
pub async fn build_live_world_state(
    client: &mut impl GhostClient,
    snapshot: &SafetySnapshot,
    avoid_zones: &[AvoidZone],
) -> WorldState {
    build_live_world_state_inner(client, snapshot, None, None, avoid_zones, None).await
}

/// Builds a live `WorldState` from one batched 1 Hz tick (`read_live_tick_batch`), reusing cached
/// per-system suns, modules, and static occluder geometry (`get_direction` / `get_collision_shapes`
/// queried once per `ball_id` per system) and resolving real 3D positions (`ship_pos + dir * dist`)
/// via one batched `get_direction` call for nearby players and tracked profiled pilots.
pub async fn build_live_world_state_from_tick(
    client: &mut impl GhostClient,
    snapshot: &SafetySnapshot,
    extras: &LiveTickExtras,
    overlay: &LocalOverlay,
    cache: &mut StaggeredPollCache,
) -> WorldState {
    build_live_world_state_inner(
        client,
        snapshot,
        Some(extras),
        Some(overlay),
        &overlay.avoid_zones,
        Some(cache),
    )
    .await
}

async fn build_live_world_state_inner(
    client: &mut impl GhostClient,
    snapshot: &SafetySnapshot,
    extras: Option<&LiveTickExtras>,
    overlay: Option<&LocalOverlay>,
    avoid_zones: &[AvoidZone],
    mut cache: Option<&mut StaggeredPollCache>,
) -> WorldState {
    let mut ws = snapshot.to_world_state(avoid_zones);

    if let Some(c) = cache.as_deref_mut() {
        c.set_system(snapshot.solar_system_id);
    }
    let (refresh_nearby, refresh_cargo) = match cache.as_deref_mut() {
        Some(c) => c.plan_refresh(snapshot.speed),
        None => (true, true),
    };

    // 1. Resolve real 3D positions for nearby players (within clearance), those who could hit the ship
    //    from farther away before it got away, and tracked overlay pilots
    //    (hunters/opportunists/armed_unknown/avoid_pilots at any range) in one batch. A ship that has to
    //    leave asks for the nearest others as well, to end up out of their reach.
    if let Some(ship_pos) = snapshot.position {
        let mut selected: Vec<&NearbyShipSummary> = Vec::new();
        let mut to_resolve: Vec<&NearbyShipSummary> = Vec::new();
        let mut resolved_map: HashMap<&str, [f64; 3]> = HashMap::new();
        let source_players = if snapshot.all_players.is_empty() {
            &snapshot.nearby_players
        } else {
            &snapshot.all_players
        };
        let leaves = snapshot.danger.as_ref().is_some_and(Exposure::must_leave);
        for p in source_players {
            if p.ball_id.is_empty() {
                continue;
            }
            let in_nearby = snapshot
                .nearby_players
                .iter()
                .any(|n| n.ball_id == p.ball_id);
            let tracked = overlay.is_some_and(|ov| ov.is_tracked_pilot(&p.name));
            let counts = snapshot.danger.as_ref().is_some_and(|danger| danger.counts(&p.ball_id))
                || snapshot.stronger.iter().any(|ship| ship.ball_id == p.ball_id);
            let is_next = leaves && selected.len() < MAX_BATCH_CALLS;
            if in_nearby || counts || is_next || tracked || p.attacking_me || p.targeting_me {
                selected.push(p);
                if let Some(pos) = p.position {
                    resolved_map.insert(p.ball_id.as_str(), pos);
                } else {
                    to_resolve.push(p);
                }
            }
        }
        if !to_resolve.is_empty() {
            let calls: Vec<(&str, Value)> = to_resolve
                .iter()
                .map(|p| ("get_direction", json!({"ball_id": p.ball_id})))
                .collect();
            if let Ok(replies) = client.call_batch(&calls).await {
                for (player, reply) in to_resolve.iter().zip(replies) {
                    if let Ok(dir_reply) = reply
                        && let Some(dir) = parse_vec3(&dir_reply["direction"])
                    {
                        let dist = dir_reply["centre_distance"]
                            .as_f64()
                            .or_else(|| dir_reply["distance"].as_f64())
                            .unwrap_or(player.distance_m);
                        if dist.is_finite() {
                            resolved_map
                                .insert(player.ball_id.as_str(), add(ship_pos, scale(dir, dist)));
                        }
                    }
                }
            }
        }
        if !resolved_map.is_empty() {
            // Update existing nearby_players with their resolved 3D positions and include any
            // tracked out-of-25km profiled pilot so threat-avoidance geometry sees them too.
            for np in &mut ws.nearby_players {
                if let Some(&pos) = resolved_map.get(np.ball_id.as_str()) {
                    np.pos = pos;
                }
            }
            for p in &selected {
                if !ws.nearby_players.iter().any(|np| np.ball_id == p.ball_id)
                    && let Some(&pos) = resolved_map.get(p.ball_id.as_str())
                {
                    ws.nearby_players.push(NearbyPlayer {
                        ball_id: p.ball_id.clone(),
                        name: p.name.clone(),
                        pos,
                        radius_m: 30.0,
                        speed_mps: p.speed_mps,
                    });
                }
            }
        }
    }

    // 2. Star landmarks (cached once per solar system when using StaggeredPollCache).
    // Call `list_landmarks {}` unfiltered so every visited system's static landmarks
    // (sun, planet, moon, lagrange, gate, station, dock, watcher, rift) are recorded once per
    // visit in telemetry with zero extra RPC calls, then filter suns locally.
    let suns = if let Some(cached) = cache.as_deref().and_then(|c| c.cached_suns.clone()) {
        cached
    } else if let Ok(landmarks) = client.call("list_landmarks", json!({})).await {
        let parsed: Vec<[f64; 3]> = landmarks["landmarks"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|lm| {
                lm["kind"]
                    .as_str()
                    .is_some_and(|k| k.eq_ignore_ascii_case("sun") || k.eq_ignore_ascii_case("star"))
            })
            .filter_map(|lm| parse_vec3(&lm["position"]))
            .collect();
        if !parsed.is_empty()
            && let Some(c) = cache.as_deref_mut()
        {
            c.cached_suns = Some(parsed.clone());
        }
        parsed
    } else {
        Vec::new()
    };
    if !suns.is_empty() {
        ws.sun_pos = suns[0];
        ws.suns = suns;
    }

    // 3. Cargo consumables (staggered every 10 ticks).
    let cargo_val = if refresh_cargo {
        if let Ok(cargo) = client.call("list_cargo", json!({})).await {
            if let Some(c) = cache.as_deref_mut() {
                c.record_cargo(cargo.clone());
            }
            Some(cargo)
        } else {
            cache.as_deref().and_then(|c| c.cached_cargo.clone())
        }
    } else {
        cache.as_deref().and_then(|c| c.cached_cargo.clone())
    };

    if let Some(cargo) = cargo_val {
        let mut salves = 0u64;
        let mut psyche = 0u64;
        for item in cargo["items"].as_array().into_iter().flatten() {
            let qty = item["quantity"].as_f64().unwrap_or(0.0).max(0.0) as u64;
            match item["type_name"].as_str().unwrap_or("") {
                name if name.eq_ignore_ascii_case("Thermal Salve") => salves += qty,
                name if name.eq_ignore_ascii_case("Psyche Inoculation") => psyche += qty,
                _ => {}
            }
        }
        ws.thermal_salves = u32::try_from(salves).unwrap_or(u32::MAX);
        ws.psyche_inoculations = u32::try_from(psyche).unwrap_or(u32::MAX);
    }

    // 4. Nearby solid occluders (list_nearby staggered; static rock geometry cached by ball_id).
    let nearby_val = if snapshot.position.is_some() {
        if refresh_nearby {
            if let Ok(mut nearby) = client
                .call(
                    "list_nearby",
                    json!({"distance": 300_000.0, "skip_category_ids": [2]}),
                )
                .await
            {
                let push_unique = |objs: &mut Vec<Value>, entry: Value| {
                    let Some(sid) = entry["ball_id"]
                        .as_str()
                        .map(str::to_owned)
                        .or_else(|| entry["ball_id"].as_u64().map(|n| n.to_string()))
                    else {
                        return;
                    };
                    if snapshot.ship_ball_id.as_deref() == Some(sid.as_str()) {
                        return;
                    }
                    match objs.iter_mut().find(|o| {
                        o["ball_id"].as_str() == Some(sid.as_str())
                            || o["ball_id"].as_u64().map(|n| n.to_string()).as_deref()
                                == Some(sid.as_str())
                    }) {
                        // Only the list of collision objects tells the radius.
                        Some(known) if known["radius"].is_null() => known["radius"] = entry["radius"].clone(),
                        Some(_) => {}
                        None => objs.push(entry),
                    }
                };

                // Static structures, stations, ruins, and monoliths are often category 2
                // (Celestial / Large Collidable Object or Structure) so `skip_category_ids: [2]`
                // excludes them. When sunlit, merge static solid objects from `list_overview`, and
                // if still short on cover, query `list_collision_objects` (only real collision
                // meshes, zero non-solid scenery flood) and filtered `list_nearby(group_ids:
                // [226, 319])` before caching.
                if snapshot.external_k >= CRAFT_VERIFIED_SHADE_K
                    && let Some(objs) = nearby["objects"].as_array_mut()
                {
                    let has_any_before_ov = objs.iter().any(is_solid_occluder_entry);
                    let nearest_before_ov_m = objs
                        .iter()
                        .filter(|obj| is_solid_occluder_entry(obj))
                        .filter_map(|obj| obj["distance"].as_f64())
                        .fold(f64::INFINITY, f64::min);
                    if (!has_any_before_ov
                        || (snapshot.speed <= 5.0 && nearest_before_ov_m > 100_000.0))
                        && let Ok(ov) = client
                            .call("list_overview", json!({"limit": 50}))
                            .await
                    {
                        for st in [&ov["objects"], &ov["entries"]]
                            .into_iter()
                            .filter_map(Value::as_array)
                            .flatten()
                        {
                            let within = st["distance"].as_f64().is_some_and(|d| d <= 300_000.0);
                            if !within || st["lootable"] == true {
                                continue;
                            }
                            let category = st["category_name"].as_str().unwrap_or("");
                            let group = st["group_name"].as_str().unwrap_or("");
                            let type_name = st["type_name"].as_str().unwrap_or("");
                            let excluded = category.eq_ignore_ascii_case("Ship")
                                || category.eq_ignore_ascii_case("Drone")
                                || group.eq_ignore_ascii_case("Dungeon Decor")
                                || type_name.eq_ignore_ascii_case("Dungeon Decor")
                                || group.eq_ignore_ascii_case("Cloud")
                                || group.eq_ignore_ascii_case("Cosmic Anomaly")
                                || group.eq_ignore_ascii_case("Effect Beacon")
                                || group.eq_ignore_ascii_case("Wreck")
                                || group.eq_ignore_ascii_case("Cargo Container")
                                || group.eq_ignore_ascii_case("Spawn Container")
                                || type_name.contains("Container");
                            if !excluded {
                                let mut tagged = st.clone();
                                if let Some(map) = tagged.as_object_mut() {
                                    map.insert("_overview_occluder".into(), json!(true));
                                }
                                push_unique(objs, tagged);
                            }
                        }
                    }

                    // Asked also when a wreck or a rock is near: a structure gives more shade than these.
                    let from = snapshot.position.unwrap_or_default();
                    let coll = match cache.as_deref().and_then(|c| c.solids_listed_near(from)) {
                        Some(listed) => Ok(listed),
                        None => client.call("list_collision_objects", json!({"reach": crate::solids::REACH_M})).await,
                    };
                    if let Ok(coll) = coll {
                        if let Some(c) = cache.as_deref_mut() {
                            c.note_listed_solids(from, &coll);
                        }
                        for co in coll["objects"].as_array().into_iter().flatten() {
                            let type_name = co["type_name"].as_str().unwrap_or("");
                            let group = co["group_name"].as_str().unwrap_or("");
                            let category = co["category_name"].as_str().unwrap_or("");
                            let parts = ["boxes", "pieces", "spheres"]
                                .iter()
                                .filter_map(|k| co[k].as_u64())
                                .sum::<u64>();
                            let dist = co["distance"]
                                .as_f64()
                                .or_else(|| co["gap"].as_f64())
                                .unwrap_or(0.0);
                            if parts == 0
                                || dist > 300_000.0
                                || type_name.eq_ignore_ascii_case("Dungeon Decor")
                                || group.eq_ignore_ascii_case("Dungeon Decor")
                                || category.eq_ignore_ascii_case("Ship")
                                || category.eq_ignore_ascii_case("Drone")
                                || type_name.eq_ignore_ascii_case("Assembly")
                            {
                                continue;
                            }
                            let mut tagged = co.clone();
                            if let Some(map) = tagged.as_object_mut() {
                                map.entry("distance").or_insert_with(|| json!(dist));
                                map.insert("_collision_occluder".into(), json!(true));
                            }
                            push_unique(objs, tagged);
                        }
                    }

                    let has_any_solid = objs.iter().any(is_solid_occluder_entry);
                    if !has_any_solid
                        && let Ok(lco) = client
                            .call(
                                "list_nearby",
                                json!({"distance": 300_000.0, "group_ids": [226, 319]}),
                            )
                            .await
                    {
                        for entry in lco["objects"].as_array().into_iter().flatten() {
                            let within = entry["distance"].as_f64().is_none_or(|d| d <= 300_000.0);
                            let type_name = entry["type_name"].as_str().unwrap_or("");
                            let group = entry["group_name"].as_str().unwrap_or("");
                            if !within
                                || type_name.eq_ignore_ascii_case("Dungeon Decor")
                                || group.eq_ignore_ascii_case("Dungeon Decor")
                                || type_name.contains("Invisible")
                                || type_name.contains("Guide Path")
                            {
                                continue;
                            }
                            let mut tagged = entry.clone();
                            if let Some(map) = tagged.as_object_mut() {
                                map.insert("_lco_occluder".into(), json!(true));
                            }
                            push_unique(objs, tagged);
                        }
                    }
                }
                if let Some(c) = cache.as_deref_mut() {
                    c.record_nearby(nearby.clone());
                }
                Some(nearby)
            } else {
                cache.as_deref().and_then(|c| c.cached_nearby.clone())
            }
        } else {
            cache.as_deref().and_then(|c| c.cached_nearby.clone())
        }
    } else {
        None
    };

    if let (Some(ship_pos), Some(nearby)) = (snapshot.position, nearby_val) {
        let mut listed_radii: HashMap<String, f64> = HashMap::new();
        let mut candidates: Vec<(f64, String, String, bool)> = nearby["objects"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|obj| {
                if !is_solid_occluder_entry(obj) {
                    return None;
                }
                let category = obj["category_name"].as_str().unwrap_or("");
                let group = obj["group_name"].as_str().unwrap_or("");
                let type_name = obj["type_name"].as_str().unwrap_or("");
                let ball_id = obj["ball_id"]
                    .as_str()
                    .map(str::to_owned)
                    .or_else(|| obj["ball_id"].as_u64().map(|n| n.to_string()))?;
                if let Some(radius_m) = obj["radius"].as_f64() {
                    listed_radii.insert(ball_id.clone(), radius_m);
                }
                let dist = obj["distance"].as_f64().unwrap_or(f64::INFINITY);
                let despawnable = group.contains("Wreck") || type_name.contains("Wreck");
                let label = if !type_name.is_empty() {
                    type_name.to_owned()
                } else if !group.is_empty() {
                    group.to_owned()
                } else {
                    category.to_owned()
                };
                Some((dist, ball_id, label, despawnable))
            })
            .collect();
        candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
        candidates.truncate(6);

        let looks_again = cache.is_some();
        let mut only_now = HashMap::new();
        let covers = cache.as_deref_mut().map_or(&mut only_now, |c| &mut c.cached_occluders);

        let to_place: Vec<&String> = candidates
            .iter()
            .map(|(_, id, _, _)| id)
            .filter(|id| covers.get(*id).is_none_or(|kept| kept.can_be_placed_better(snapshot.speed)))
            .collect();
        if !to_place.is_empty() {
            let mut calls = vec![("get_ship_state", json!({}))];
            calls.extend(to_place.iter().map(|id| ("get_direction", json!({"ball_id": id}))));
            let mut replies = client.call_batch(&calls).await.unwrap_or_default().into_iter();
            let ship = replies.next().and_then(Result::ok).unwrap_or_default();
            let here = parse_vec3(&ship["position"]).unwrap_or(ship_pos);
            let read_at_mps = ship["speed"].as_f64().unwrap_or(snapshot.speed);
            for (id, way) in to_place.into_iter().zip(replies) {
                // The place in its shade is kept clear of the body by our own hull too.
                let Some(body) = way.ok().and_then(|way| reach_told(&way, here)) else {
                    continue;
                };
                let outline = covers.get(id).map_or(Outline::Unread, |kept| kept.outline);
                // Inside a body the game says that its surface is 0 m away, which makes it look too small.
                let radius_m = body.radius.max(20.0).max(listed_radii.get(id).copied().unwrap_or(0.0));
                covers.insert(id.clone(), CachedOccluder { pos: body.center, radius_m, read_at_mps, outline });
            }
        }

        // The game gives one outline every 0.5 s. So who looks again reads one at each look, and goes on.
        let suns = if ws.suns.is_empty() { vec![ws.sun_pos] } else { ws.suns.clone() };
        let mut unread: Vec<&String> = candidates
            .iter()
            .filter(|(distance_m, _, _, _)| looks_again || *distance_m <= 5_000.0)
            .map(|(_, id, _, _)| id)
            .filter(|id| {
                // A structure takes many pages, which fit together only when they are all read from one place.
                covers.get(*id).is_some_and(|kept| {
                    kept.outline == Outline::Unread
                        && (snapshot.speed <= SHAPE_READ_MPS
                            || !ghost_world::safety_filter::is_inside_hollow(ship_pos, kept.pos, kept.radius_m))
                })
            })
            .collect();
        if looks_again {
            unread.truncate(usize::from(snapshot.speed <= PLACE_HOLDS_MPS));
        }
        for id in unread {
            let radius_m = covers[id].radius_m;
            let shades = shades_behind(client, id, radius_m, ship_pos, &suns, SHADE_STANDOFF_M).await;
            let deep = |shades: Vec<ShadowCandidate>| shades.into_iter().find(|shade| shade.deep_umbra);
            let outline = match shades {
                Some(shades) => Outline::Shade(deep(shades).map(|s| s.point)),
                None if crate::solids::is_begun(client, id) => Outline::Unread,
                None => Outline::Unknown,
            };
            covers.entry(id.clone()).and_modify(|kept| kept.outline = outline);
        }

        for (_, ball_id, name, despawnable) in candidates {
            let Some(kept) = covers.get(&ball_id) else {
                continue;
            };
            let is_inside = ghost_world::safety_filter::is_inside_hollow(ship_pos, kept.pos, kept.radius_m);
            if is_inside && !matches!(kept.outline, Outline::Shade(Some(_))) {
                continue;
            }
            let exact_shade_point = match kept.outline {
                Outline::Shade(from_centre) => from_centre.map(|from_centre| add(kept.pos, from_centre)),
                Outline::Unread | Outline::Unknown => None,
            };
            ws.occluders.push(LiveOccluder {
                ball_id,
                name,
                pos: kept.pos,
                radius_m: kept.radius_m,
                despawnable,
                is_decor: kept.outline == Outline::Shade(None),
                exact_shade_point,
            });
        }
    }

    // 5. Dock and ability status (reused from batched 1 Hz tick when provided).
    let dock_val = match extras.and_then(|e| e.dock_status.clone()) {
        Some(v) => Some(v),
        None if extras.is_some() => None,
        None => client.call("get_dock_status", json!({})).await.ok(),
    };
    if let Some(dock) = dock_val {
        ws.docking_mode = dock["docking_mode"].as_bool().unwrap_or(false);
        ws.docked = dock["docked"].as_bool().unwrap_or(false);
    }

    let (abilities_val, abilities_fresh) = match extras.and_then(|e| e.abilities.clone()) {
        Some(v) => (Some(v), extras.is_some_and(|e| e.abilities_fresh)),
        None if extras.is_some() => (None, false),
        None => {
            let v = client.call("list_abilities", json!({})).await.ok();
            let fresh = v.is_some();
            (v, fresh)
        }
    };
    let mut abilities_no_booster = false;
    if let Some(abilities) = abilities_val {
        let parsed = ghost_world::wire::parse_abilities(&abilities);
        if let Some(powered) = parsed.ship_powered {
            ws.ship_powered = powered;
        }
        if let Some(has_leap) = parsed.has_online_leap {
            ws.ship_params.has_online_leap = has_leap;
        }
        abilities_no_booster = parsed.leap_no_booster;
        if abilities_fresh
            && parsed.leap_usable
            && !parsed.leap_no_booster
            && let Some(mut kept) = client.kept()
        {
            kept.note_leap_usable(snapshot.ship_ball_id.as_deref());
        }
    }

    if extras.is_some_and(|e| e.new_ship)
        && let Some(mut kept) = client.kept()
    {
        kept.note_other_ship();
    }
    if let Some((cache, ship)) = cache.as_deref_mut().zip(snapshot.ship_ball_id.as_deref()) {
        cache.sections.go_on(client, ship).await;
    }

    // 6. Fitted modules and the ship's mass (cached per system / refreshed every 60 ticks or on dock_changed).
    let (mut mods, mut stats) = (None, None);
    if cache.as_deref().is_none_or(StaggeredPollCache::need_modules) {
        let calls = [("list_modules", json!({})), ("get_ship_stats", json!({}))];
        let mut replies = client.call_batch(&calls).await.unwrap_or_default().into_iter().map(Result::ok);
        (mods, stats) = (replies.next().flatten(), replies.next().flatten());
    }
    let fresh_mods = mods.is_some();
    if let Some(c) = cache.as_deref_mut() {
        if let Some(mods) = mods {
            c.record_modules(mods);
        }
        c.cached_stats = stats.or(c.cached_stats.take());
        (mods, stats) = (c.cached_modules.clone(), c.cached_stats.clone());
    }
    let knows_modules = mods.is_some();
    if let Some(mods) = mods {
        let parsed = ghost_world::wire::parse_fitted_modules(&mods);
        ws.ship_params.has_online_leap = parsed.has_online_leap;
        ws.ship_params.online_boosters = parsed.online_boosters;
        ws.ship_params.leap_cap_drain_mw = leaps_drain_mw(parsed.online_leap_engines);
        if parsed.estimated_leap_speed_mps > ws.ship_params.leap_speed_mps {
            ws.ship_params.leap_speed_mps = parsed.estimated_leap_speed_mps;
        }
        if fresh_mods
            && let Some(id) = snapshot.ship_ball_id.as_ref()
            && let Some(mut kept) = client.kept()
        {
            kept.online_leaps = Some((id.clone(), parsed.online_leap_ids.clone()));
            kept.note_leap_fit(Some(id.as_str()), &parsed.online_leap_ids, &parsed.online_booster_ids);
        }
    }
    if abilities_no_booster
        || client
            .kept()
            .is_some_and(|k| k.is_leap_permanently_refused(snapshot.ship_ball_id.as_deref()))
    {
        ws.ship_params.has_online_leap = false;
    }
    let of_this_ship = |told: Option<(String, f64)>| {
        told.filter(|(id, _)| Some(id) == snapshot.ship_ball_id.as_ref()).map(|(_, value)| value)
    };
    let (last_leap, turn_radius_m, hull_changes, kept_online_leaps, kept_release_s, kept_reply_s) = client
        .kept()
        .map(|kept| {
            (
                kept.leap.clone(),
                kept.turn_radius_m.clone(),
                kept.hull_changes,
                kept.online_leaps.clone(),
                kept.leap_release_s.clone(),
                kept.leap_reply_s.clone(),
            )
        })
        .unwrap_or_default();
    count_with(&mut ws.ship_params, stats.as_ref(), of_this_ship(last_leap));
    // Until the Sections of a changed hull or of another ship are listed, the ship counts as one that turns slowly.
    if hull_changes > 0 || turn_radius_m.is_some() {
        ws.turn_radius_m = of_this_ship(turn_radius_m).unwrap_or_else(ghost_world::wire::slowest_turn_radius);
    }
    // Prefer Kept::online_leaps when it matches this ship so trimming spare Leaps from N -> 1
    // updates leap_cap_drain_mw immediately even while cached_modules still holds the 60-tick list.
    let mut online_leaps_count = 1usize;
    if let Some((id, ids)) = kept_online_leaps
        && Some(&id) == snapshot.ship_ball_id.as_ref()
        && !ids.is_empty()
    {
        online_leaps_count = ids.len();
        ws.ship_params.leap_cap_drain_mw = leaps_drain_mw(online_leaps_count);
    }
    if knows_modules {
        note_leap_ship(client, snapshot, &ws.ship_params);
    }
    let release_delay_s = of_this_ship(kept_release_s)
        .filter(|v| v.is_finite() && *v > 0.0)
        .map(|v| v.clamp(ghost_world::leap::DEFAULT_LEAP_RELEASE_DELAY_S, 10.0))
        .unwrap_or_else(|| ghost_world::leap::estimate_leap_release_delay_s(online_leaps_count));
    let reply_delay_s = of_this_ship(kept_reply_s)
        .filter(|v| v.is_finite() && *v > 0.0)
        .map(|v| v.clamp(ghost_world::leap::DEFAULT_LEAP_RELEASE_DELAY_S, 10.0))
        .unwrap_or(ghost_world::leap::DEFAULT_LEAP_RELEASE_DELAY_S);
    ws.leap_min_push_s = ghost_world::leap::leap_min_push_s(release_delay_s.max(reply_delay_s));

    // Populate ship-specific thermal time constant and per-mode engine heat offsets from live
    // `get_ship_stats` and observed `get_vitals` fuel burn rates.
    let thermal_model = if let Some(c) = cache {
        c.record_vitals_burn(
            snapshot.speed,
            ws.leaping,
            ws.cast_plotted,
            snapshot.fuel_burn_per_minute,
            snapshot.warp_burn_per_second,
        );
        c.cached_thermal_model(ws.sunlit_external_k)
    } else {
        let prof = stats
            .as_ref()
            .and_then(ghost_world::thermal::ShipThermalProfile::from_ship_stats_json);
        let mut burns = ghost_world::thermal::ShipFuelBurns {
            warp_burn_per_s: snapshot.warp_burn_per_second,
            ..Default::default()
        };
        if let Some(b) = snapshot.fuel_burn_per_minute.filter(|v| v.is_finite() && *v >= 0.0) {
            if ws.leaping {
                burns.leap_per_min = Some(b);
            } else if snapshot.speed >= CRAFT_PARKED_SPEED_MPS {
                burns.cruise_per_min = Some(b);
            } else {
                burns.idle_per_min = Some(b);
            }
        }
        ghost_world::thermal::ThermalModel::for_ship(prof.as_ref(), &burns, ws.sunlit_external_k)
    };
    ws.tau_heat_s = thermal_model.tau_heat_s;
    ws.tau_cool_s = thermal_model.tau_cool_s;
    ws.flight_offset_k = thermal_model.flight_offset_k;
    ws.idle_offset_k = thermal_model.idle_offset_k;
    ws.leap_offset_k = thermal_model.leap_offset_k;
    ws.cast_offset_k = thermal_model.cast_offset_k;

    ws
}

/// Reads or reuses the ship's live [`ghost_world::thermal::ThermalModel`] at `sunlit_external_k`.
/// Reuses `snapshot.thermal_model` when already populated (zero RPCs); otherwise parses
/// `get_ship_stats` and `snapshot` fuel burns once and falls back cleanly to starter defaults.
pub async fn read_ship_thermal_model(
    client: &mut impl GhostClient,
    snapshot: &SafetySnapshot,
    sunlit_external_k: f64,
) -> ghost_world::thermal::ThermalModel {
    if let Some(mut tm) = snapshot.thermal_model {
        tm.sunlit_external_k = sunlit_external_k;
        return tm;
    }
    let stats = client.call("get_ship_stats", json!({})).await.ok();
    let prof = stats
        .as_ref()
        .and_then(ghost_world::thermal::ShipThermalProfile::from_ship_stats_json);
    let mut burns = ghost_world::thermal::ShipFuelBurns {
        warp_burn_per_s: snapshot.warp_burn_per_second,
        ..Default::default()
    };
    if let Some(b) = snapshot.fuel_burn_per_minute.filter(|v| v.is_finite() && *v >= 0.0) {
        if snapshot.speed >= CRAFT_PARKED_SPEED_MPS {
            burns.cruise_per_min = Some(b);
        } else {
            burns.idle_per_min = Some(b);
        }
    }
    ghost_world::thermal::ThermalModel::for_ship(prof.as_ref(), &burns, sunlit_external_k)
}

/// Has plans count with the mass and inertia of the ship's `stats`, and with how fast its last
/// Leap (or stats-reported Leap velocity) was.
pub fn count_with(ship: &mut LeapShipParams, stats: Option<&Value>, leap_mps: Option<f64>) {
    if let Some(told) = stats.and_then(|stats| LeapShipParams::from_ship_stats_json(stats, 0.0, true, 1)) {
        (ship.mass_kg, ship.agility) = (told.mass_kg, told.agility);
    }
    let stats_leap = stats.and_then(LeapShipParams::leap_speed_from_ship_stats_json);
    ship.leap_speed_mps = leap_mps
        .filter(|&v| v.is_finite() && v > 500.0)
        .or(stats_leap)
        .unwrap_or(ship.leap_speed_mps);
}

/// Resolves the ship's best known Leap speed (m/s) for cast blind-arrival certification, preferring:
/// 1. calibrated observed Leap speed kept on this hull (`client.kept().leap`),
/// 2. live Leap `max_speed` (> 500 m/s) on `snapshot`,
/// 3. `get_ship_stats` reported Leap speed (`"Leap Speed"` / `"Maximum Velocity"` > 500 m/s),
/// 4. `snapshot.leap_out_mps` (> 500 m/s),
/// 5. fitted module booster estimate from `list_modules` (`read_leap_ship_params`).
pub async fn resolve_cast_leap_speed_mps(
    client: &mut impl GhostClient,
    snapshot: &SafetySnapshot,
) -> Option<f64> {
    if let Some(calibrated) = client
        .kept()
        .and_then(|kept| kept.leap.clone())
        .filter(|(id, v)| Some(id) == snapshot.ship_ball_id.as_ref() && v.is_finite() && *v > 500.0)
        .map(|(_, v)| v)
    {
        return Some(calibrated);
    }
    if let Some(live_max) = snapshot.max_speed.filter(|&v| v.is_finite() && v > 500.0) {
        return Some(live_max);
    }
    let stats = client.call("get_ship_stats", json!({})).await.ok();
    if let Some(stats_leap) = stats.as_ref().and_then(LeapShipParams::leap_speed_from_ship_stats_json) {
        return Some(stats_leap);
    }
    if let Some(fitted) = client
        .call("list_modules", json!({}))
        .await
        .ok()
        .map(|m| ghost_world::wire::parse_fitted_modules(&m).estimated_leap_speed_mps)
        .filter(|&v| v.is_finite() && v > 0.0)
    {
        return Some(fitted);
    }
    // `snapshot.leap_out_mps` is the 20 km escape average speed (`top_mps * 4_000 / 6_500`);
    // invert back to top Leap speed only when neither stats nor `list_modules` provided one.
    snapshot
        .leap_out_mps
        .filter(|&v| v.is_finite() && v > 500.0)
        .map(|v| v * (6_500.0 / 4_000.0))
}

/// Reads the ship's live [`LeapShipParams`] (fitted Leap/boosters, ship stats, and last observed
/// Leap speed) for preflight thermal/salve pricing in `plan.rs`, falling back cleanly when mock
/// clients omit module or stats fixtures.
pub async fn read_leap_ship_params(
    client: &mut impl GhostClient,
    snapshot: &SafetySnapshot,
) -> LeapShipParams {
    let mut ship = WorldState::default().ship_params;
    if let Some(sublight) = snapshot.sublight_max_mps.filter(|&v| v > 0.0) {
        ship.cruise_speed_mps = sublight;
    }
    let mods = client.call("list_modules", json!({})).await.ok();
    let stats = client.call("get_ship_stats", json!({})).await.ok();
    let knows_modules = mods.is_some();
    if let Some(mods) = mods {
        let parsed = ghost_world::wire::parse_fitted_modules(&mods);
        ship.has_online_leap = parsed.has_online_leap;
        ship.online_boosters = parsed.online_boosters;
        ship.leap_cap_drain_mw = leaps_drain_mw(parsed.online_leap_engines);
        if parsed.estimated_leap_speed_mps > 0.0 {
            ship.leap_speed_mps = parsed.estimated_leap_speed_mps;
        }
    } else if let Some(leap_mps) = snapshot.leap_out_mps.filter(|&v| v > 500.0) {
        ship.has_online_leap = true;
        ship.online_boosters = ship.online_boosters.max(1);
        ship.leap_speed_mps = leap_mps;
    }
    let last_leap = client
        .kept()
        .and_then(|kept| kept.leap.clone())
        .filter(|(id, _)| Some(id) == snapshot.ship_ball_id.as_ref())
        .map(|(_, value)| value);
    count_with(&mut ship, stats.as_ref(), last_leap);
    if knows_modules {
        note_leap_ship(client, snapshot, &ship);
    }
    ship
}

/// Keeps what the Leaps of the ship count with, so that the choice of how to fly a stretch need not read its modules again.
fn note_leap_ship(client: &mut impl GhostClient, snapshot: &SafetySnapshot, ship: &LeapShipParams) {
    let id = snapshot.ship_ball_id.clone().filter(|_| ship.has_online_leap);
    if let Some(mut kept) = client.kept() {
        kept.leap_ship = id.map(|id| (id, ship.clone()));
    }
}

/// Evaluates `ghost_world::safety_filter` against `world`, returning both the full
/// `SafetyDecision` (for `psf_snapshot` telemetry logging) and the highest-ranked `BackupPlan`.
pub fn evaluate_backup_decision(world: &WorldState) -> (SafetyDecision, Option<BackupPlan>) {
    let cal = SafetyCalibration::default();
    let decision = evaluate_safety_filter(
        world,
        &ProposedAction::PreemptibleStep { target_pos: None },
        &cal,
    );
    let backup = match &decision {
        SafetyDecision::PreemptForBackup { backup, .. } => Some(backup.clone()),
        SafetyDecision::RejectInfeasible { best_backup, .. } => best_backup.clone(),
        SafetyDecision::Allow { best_backup, .. } => Some(best_backup.clone()),
    };
    (decision, backup)
}

/// Decision produced by preflight or in-flight safety evaluation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SafetyVerdict {
    Safe,
    Refuse(Vec<String>),
}

impl SafetyVerdict {
    pub fn is_safe(&self) -> bool {
        matches!(self, SafetyVerdict::Safe)
    }

    pub fn reasons(&self) -> &[String] {
        match self {
            SafetyVerdict::Safe => &[],
            SafetyVerdict::Refuse(reasons) => reasons,
        }
    }
}

/// How long a temperature reading holds for a cool ship that stays steady at its place in the shade.
const COOL_READING_HOLDS: Duration = Duration::from_secs(10);
/// How long a temperature reading holds for a cool ship at rest whose temperature is still changing.
const CHANGING_READING_HOLDS: Duration = Duration::from_secs(2);
/// Minimum delta (K) in internal or external temperature that counts as actively changing.
const TEMP_CHANGE_K: f64 = 0.25;
/// How long a reading holds for any other ship: a little less than the second between two looks of the daemon, each
/// of which is to have one.
const READING_HOLDS: Duration = Duration::from_millis(900);
/// Distance within which a ship is still at the place where its temperature was read.
const SAME_PLACE_M: f64 = 25.0;

/// Distance above which a ship has moved far enough (e.g. cast or jump) that any cached
/// temperature must be invalidated immediately even while still moving.
const TEMP_CACHE_JUMP_M: f64 = 10_000.0;

fn shell_has_heat_active(shell: &Value) -> bool {
    let heat_eff = shell["effects"]
        .as_array()
        .and_then(|arr| {
            arr.iter().find(|e| {
                e["name"]
                    .as_str()
                    .or_else(|| e["effect"].as_str())
                    .or_else(|| e["type"].as_str())
                    .is_some_and(|n| n.eq_ignore_ascii_case("heat"))
            })
        });
    let grace = heat_eff
        .and_then(|e| e["grace"].as_f64())
        .or_else(|| shell["heat_grace"].as_f64())
        .or_else(|| shell["heat"]["grace"].as_f64())
        .unwrap_or(0.0);
    let armed = heat_eff
        .and_then(|e| e["armed"].as_bool())
        .or_else(|| shell["heat_armed"].as_bool())
        .or_else(|| shell["heat"]["armed"].as_bool())
        .unwrap_or(false);
    let triggered = heat_eff
        .and_then(|e| e["triggered"].as_bool())
        .or_else(|| shell["heat_triggered"].as_bool())
        .or_else(|| shell["heat"]["triggered"].as_bool())
        .unwrap_or(false);
    grace > 0.0 || armed || triggered
}

/// The temperature for a look at the ship, read again only when it can have changed. It follows the
/// place and the light, and under attack or after any cast, jump, system change, or heat status
/// effect it always reads immediately.
async fn read_temperature(
    client: &mut impl GhostClient,
    ship: &Value,
    shell: &Value,
    ships: &Value,
    limits: &SafetyLimits,
) -> Result<Value> {
    let place = parse_vec3(&ship["position"]);
    let ship_item_id = ship["ship_item_id"].as_u64();
    let solar_system_id = ship["solar_system_id"].as_u64().unwrap_or(0);
    let moving = ship["speed"].as_f64().unwrap_or(0.0) >= CRAFT_PARKED_SPEED_MPS;
    let heat_active = shell_has_heat_active(shell);
    let mut others = ships["ships"].as_array().into_iter().flatten();
    let attacked = others.any(|s| s["attacking_me"] == true || s["targeting_me"] == true);
    let candidate = client.kept().and_then(|kept| {
        kept.temperature
            .as_ref()
            .filter(|kept| {
                let elapsed = kept.at.elapsed();
                let (here, jumped_far) = match (place, kept.place) {
                    (Some(now), Some(then)) => {
                        let d = norm(sub(now, then));
                        (d < SAME_PLACE_M, d >= TEMP_CACHE_JUMP_M)
                    }
                    (now, then) => (now == then, now != then),
                };
                let same_system = kept.solar_system_id == solar_system_id;
                let below_sunlit = |key: &str| kept.reply[key].as_f64().is_some_and(|k| k < limits.sunlit_k);
                let cool = below_sunlit("external") && below_sunlit("internal");
                let holds = if here && cool && !moving {
                    if kept.changing { CHANGING_READING_HOLDS } else { COOL_READING_HOLDS }
                } else {
                    READING_HOLDS
                };
                let same_ship = kept.ship_item_id == ship_item_id;
                same_ship
                    && same_system
                    && !jumped_far
                    && !attacked
                    && !heat_active
                    && (here || moving)
                    && elapsed < holds
            })
            .map(|kept| (kept.at.elapsed(), kept.reply.clone()))
    });
    if let Some((elapsed, reply)) = candidate {
        let recent_transit = client
            .recent_events("cast_arrived", elapsed + Duration::from_millis(500))
            .is_some_and(|evs| !evs.is_empty())
            || client
                .recent_events("gate_jump", elapsed + Duration::from_millis(500))
                .is_some_and(|evs| !evs.is_empty());
        if !recent_transit {
            return Ok(reply);
        }
    }
    let reply =
        client.call("get_temperature", json!({})).await.context("get_temperature failed")?;
    if let Some(mut kept) = client.kept() {
        let changing = kept.temperature.as_ref().is_some_and(|prev| {
            let moved = |key: &str| {
                prev.reply[key]
                    .as_f64()
                    .zip(reply[key].as_f64())
                    .is_some_and(|(a, b)| (a - b).abs() >= TEMP_CHANGE_K)
            };
            prev.ship_item_id == ship_item_id
                && prev.solar_system_id == solar_system_id
                && (moved("internal") || moved("external"))
        });
        let at = Instant::now();
        kept.temperature = Some(KeptReply {
            at,
            ship_item_id,
            solar_system_id,
            place,
            reply: reply.clone(),
            changing,
        });
    }
    Ok(reply)
}

/// Looks who is behind an attack on a ship that stands raiders. It stands no player who attacks or locks it, or has done so
/// in the present fight and let go of it since. The game lists hardly any of them as attackers, so while one is in view
/// who is no friend, every hit has to be a raider's. A ship that spars stands its partner, too.
#[doc(hidden)]
pub fn see_who_attacks(client: &mut impl GhostClient, snap: &mut SafetySnapshot, limits: &SafetyLimits) {
    let told = attackers_told(client);
    let hit_names: Vec<String> = hits_told(client)
        .unwrap_or_default()
        .into_iter()
        .filter_map(|text| crate::friends::combat_hit_attacker(&text))
        .collect();
    let listed: HashSet<String> = snap.aggressors.iter().map(|who| who.ball_id.clone()).collect();
    let mut restored_shielded = false;
    for who in &mut snap.all_players {
        let locked_or_attacked = told.contains(&who.ball_id);
        let named_in_hit = !who.name.is_empty()
            && hit_names.iter().any(|h| h.eq_ignore_ascii_case(&who.name));
        if (locked_or_attacked || named_in_hit)
            && !listed.contains(&who.ball_id)
            && !limits.is_out_of_reach(who)
        {
            if who.target_shield.as_ref().is_some_and(|r| r.state.is_raised()) {
                restored_shielded = true;
            }
            if locked_or_attacked {
                who.targeting_me = true;
            }
            if named_in_hit {
                who.attacking_me = true;
            }
            snap.aggressors.push(who.clone());
        }
    }
    if restored_shielded {
        rejudge_company(snap, limits);
    }
    let (partner, stands_raiders) = (Partner::of(client, snap, limits), snap.stands_raiders);
    if !stands_raiders && partner.is_none() {
        return;
    }
    /// Maximum displacement (m) within which a recently seen NPC raider still counts as part of
    /// the current fight after dropping out of `list_ships`. Beyond this (for example after a long
    /// Leap into empty space) an unlisted hit forces an escape.
    const RAIDER_MEMORY_RANGE_M: f64 = 250_000.0;
    let saw_raider = !snap.npcs.is_empty()
        || client.kept().and_then(|kept| kept.raider).is_some_and(|(sys, place, seen)| {
            sys == snap.solar_system_id
                && seen.elapsed() <= fight_so_far(client.since_landing())
                && match (place, snap.position) {
                    (Some(a), Some(b)) => norm(sub(a, b)) <= RAIDER_MEMORY_RANGE_M,
                    _ => true,
                }
        });
    let cannot_check_hits =
        partner.is_none() && !snap.all_players.is_empty() && hits_told(client).is_none();
    snap.hit_by_another = was_hit_by_another(client, snap, partner.as_ref());
    snap.stands_raiders = !snap.hit_by_another
        && !cannot_check_hits
        && (partner.is_some() || saw_raider)
        && snap.aggressors.iter().all(|who| stands_raiders && who.npc && !limits.is_left(who));
    if snap.stands_raiders {
        snap.aggressors.clear();
    }
}

/// For how long the present fight can have gone on. Whoever attacked the ship before its last cast was left behind.
pub fn fight_so_far(since_landing: Option<Duration>) -> Duration {
    since_landing.map_or(FIGHT_OVER, |since| since.min(FIGHT_OVER))
}

/// What the game told of each hit on the ship in the present fight. `None` for a client that hears of no events.
pub fn hits_told(client: &impl GhostClient) -> Option<Vec<String>> {
    let messages = client.recent_events("game_message", fight_so_far(client.since_landing()))?;
    let hits = messages.iter().map(|message| &message["payload"]).filter(|message| is_incoming_combat_hit(message));
    Some(hits.filter_map(|hit| hit["text"].as_str()).map(str::to_owned).collect())
}

/// Who has locked or attacked the ship in the present fight, by ball id, as the game has told of it.
fn attackers_told(client: &impl GhostClient) -> HashSet<String> {
    let within = fight_so_far(client.since_landing());
    let told = ["locked_by", "attacked_by"].into_iter().filter_map(|name| client.recent_events(name, within));
    told.flatten().filter_map(|event| parse_id_string(&event["payload"]["ball_id"])).collect()
}

/// Whether a player is in view who is no friend, and a hit of the present fight is not known to be a raider's. The
/// message of a raider's hit names its kind alone, as in "41 from Frail Mycena - Penetrates", and that of a player's hit
/// names the weapon too. For a ship that spars it is whether a hit is not its `partner`'s, nor one of raiders whom the
/// ship stands.
fn was_hit_by_another(client: &mut impl GhostClient, snap: &SafetySnapshot, partner: Option<&Partner>) -> bool {
    if snap.all_players.is_empty() && partner.is_none() {
        return false;
    }
    let Some(hits) = hits_told(client) else {
        return partner.is_some_and(|partner| !partner.is_alone);
    };
    let kept_raiders: Vec<String> = client
        .kept()
        .map(|kept| {
            kept.ships
                .values()
                .filter(|ship| ship["npc"] == true)
                .filter_map(|ship| ship["type_name"].as_str().map(str::to_owned))
                .collect()
        })
        .unwrap_or_default();
    let raiders: HashSet<&str> = snap
        .npcs
        .iter()
        .map(|npc| npc.type_name.as_str())
        .chain(kept_raiders.iter().map(String::as_str))
        .collect();
    let is_raiders = |text: &str| {
        let by = text.split_once(" from ").and_then(|(_, by)| by.split_once(" - "));
        by.is_some_and(|(who, how)| raiders.contains(who) && !how.contains(" - "))
    };
    hits.iter().any(|text| match partner {
        Some(partner) => !(partner.has_hit(text) || snap.stands_raiders && is_raiders(text)),
        None => !is_raiders(text),
    })
}

/// The ball id of `pilot_id`'s ship in raw `ships`, when it may be marked as the next `kite_drill`'s target before the
/// drill runs: for an armed ordered attack any non-tribe matching ship, and for an unarmed rehearsal drill only a known
/// tribe member or `Friend` profile.
fn pilot_target_ball_id(
    client: &mut impl GhostClient,
    ships: &Value,
    pilot_id: u64,
    unarmed: bool,
    limits: &SafetyLimits,
) -> Option<String> {
    let is_theirs = |entry: &&Value| entry["npc"] != true && character_id(&entry["pilot_id"]) == Some(pilot_id);
    let ship = ships["ships"].as_array()?.iter().find(is_theirs)?;
    let is_member = client
        .kept()
        .is_some_and(|kept| kept.tribe.as_ref().is_some_and(|(_, members)| members.contains(&pilot_id)));
    if !unarmed {
        return (!is_member).then(|| parse_id_string(&ship["ball_id"]))?;
    }
    let name = ship["pilot_name"].as_str().unwrap_or("");
    let is_friend_profile = !name.is_empty()
        && limits.pilot_profiles.iter().any(|profile| {
            profile.tier == crate::overlay::PilotThreatTier::Friend && profile.name.eq_ignore_ascii_case(name)
        });
    (is_member || is_friend_profile).then(|| parse_id_string(&ship["ball_id"]))?
}

/// Returns true when non-exempt players alone already require leaving or evading, making any
/// extra `get_direction` probes or 1 s verification wait on unarmed or duel-harmless players moot.
fn non_unarmed_alone_forces_leave(snap: &SafetySnapshot, limits: &SafetyLimits) -> bool {
    let non_unarmed: Vec<NearbyShipSummary> = snap
        .all_players
        .iter()
        .filter(|p| {
            !p.friend
                && (p.attacking_me
                    || p.targeting_me
                    || !is_parked_exemption_candidate(p, snap.hull_hp, limits)
                    || limits.avoid_pilots.iter().any(|h| h.eq_ignore_ascii_case(&p.name)))
        })
        .cloned()
        .collect();
    if non_unarmed.is_empty() {
        return false;
    }
    if non_unarmed.iter().any(|p| p.attacking_me || p.targeting_me) {
        return true;
    }
    if let Some(leap_out_mps) = snap.leap_out_mps.filter(|_| !limits.keep_distance) {
        let hull_left = snap.hull_hp - snap.hull_damage;
        let effective_max_death = if limits.in_fight {
            limits.max_death_chance.max(group_fire::PROBABLE_LOSS)
        } else {
            limits.max_death_chance
        };
        let danger = Exposure::with_odds(
            &non_unarmed,
            &limits.arms,
            hull_left,
            leap_out_mps,
            0.0,
            snap.dodge_profile(),
            |p| player_open_fire_chance(p, limits, snap.hull_hp),
        )
        .with_max_death_chance(effective_max_death)
        .with_heat_death_chance(escape_heat_harm(snap, limits.sunlit_k));
        if danger.must_leave() {
            return true;
        }
    } else if non_unarmed
        .iter()
        .any(|p| !p.is_shielded_non_aggressor() && p.distance_m <= limits.player_clearance_m)
    {
        return true;
    }
    if !snap.is_held_in_place() {
        let is_of_our_hull = |policy: &&Arc<DuelPolicy>| (policy.us_hull_hp - snap.hull_hp).abs() < 0.5;
        if limits.duel_policy.as_ref().filter(is_of_our_hull).is_some()
            && !Stronger::among(&non_unarmed, limits).is_empty()
        {
            return true;
        }
    }
    false
}

/// What these replies tell of the ship and of who is around it. Its abilities and its dock tell whether a Leap could get
/// it away. Where they are not `known`, they are asked for when somebody around could be a danger to the ship.
#[inline(never)]
async fn verify_unarmed_in_surroundings(
    client: &mut impl GhostClient,
    snap: &mut SafetySnapshot,
    limits: &SafetyLimits,
    has_unarmed_unknown: bool,
) {
    if non_unarmed_alone_forces_leave(snap, limits) {
        return;
    }
    let mut samples = client
        .kept()
        .map(|k| k.ship_samples.clone())
        .unwrap_or_default();
    if has_unarmed_unknown {
        verify_selected_player_speeds(
            client,
            snap,
            &mut samples,
            Duration::from_secs(1),
            Some(limits),
        )
        .await;
    }
    track_selected_closing(snap, &mut samples, |p, hull_hp| {
        is_parked_exemption_candidate(p, hull_hp, limits)
    });
    if let Some(mut kept) = client.kept() {
        kept.ship_samples = samples;
    }
    rejudge_company(snap, limits);
}

async fn see_surroundings(
    client: &mut impl GhostClient,
    read: [Value; 4],
    known: Option<(&Value, &Value)>,
    cached_agility: (Option<f64>, Option<f64>),
    limits: &SafetyLimits,
) -> Result<SafetySnapshot> {
    crate::run_options::on_heap(|| {
        see_surroundings_inner(client, read, known, cached_agility, limits)
    })
    .await
}

/// Marks the raiders who close in on the ship, by how much nearer they have come since a look some seconds ago. One that
/// passes by comes nearer more slowly than it flies, and the way that the ship itself has flown since does not count. Who
/// has closed in counts until it moves away again, also while it stays beside the ship and shoots.
fn see_who_closes_in(client: &mut impl GhostClient, snap: &mut SafetySnapshot) {
    /// So long after a look the next one tells how fast a raider comes nearer.
    const TELLS_AFTER_S: f64 = 2.0;
    /// Who comes nearer at this share of its speed heads within 45 degrees of the ship.
    const HEADS_FOR_US: f64 = 0.7;
    /// The ship's own way counts for a tenth more, because the game reads its place and the distances one after the other.
    const OWN_WAY: f64 = 1.1;
    /// Who comes nearer at so many times its top speed has not flown that way, but appeared there.
    const APPEARS: f64 = 5.0;
    let Some(mut kept) = client.kept() else { return };
    let (now, own_pos) = (Instant::now(), snap.position);
    let before = std::mem::take(&mut kept.raider_ranges);
    for raider in snap.npcs.iter_mut().filter(|raider| !raider.ball_id.is_empty() && raider.distance_m.is_finite()) {
        let new = RaiderRange { at: now, own_pos, distance_m: raider.distance_m, closing: false };
        let mut range = before.get(&raider.ball_id).copied().unwrap_or(new);
        let passed_s = now.duration_since(range.at).as_secs_f64();
        if passed_s >= TELLS_AFTER_S {
            let nearer_mps = (range.distance_m - raider.distance_m) / passed_s;
            // Nobody can tell who has come to whom when the ship's own way is unknown.
            let own_mps = range.own_pos.zip(own_pos).map_or(f64::INFINITY, |(from, to)| norm(sub(to, from)) / passed_s);
            let comes_mps = nearer_mps - OWN_WAY * own_mps;
            let top_mps = raid::top_mps(&raider.type_name);
            let flies_mps = if raider.speed_known { raider.speed_mps } else { top_mps };
            let heads_mps = (HEADS_FOR_US * flies_mps).max(CRAFT_PARKED_SPEED_MPS);
            let has_appeared = comes_mps > APPEARS * top_mps.max(flies_mps);
            let closing = !has_appeared && (comes_mps >= heads_mps || range.closing && nearer_mps > -heads_mps);
            range = RaiderRange { closing, ..new };
        }
        raider.closing = range.closing;
        kept.raider_ranges.insert(raider.ball_id.clone(), range);
    }
}

async fn see_surroundings_inner(
    client: &mut impl GhostClient,
    [ship, shell, vitals, mut ships]: [Value; 4],
    known: Option<(&Value, &Value)>,
    cached_agility: (Option<f64>, Option<f64>),
    limits: &SafetyLimits,
) -> Result<SafetySnapshot> {
    let mut resolved;
    let limits = if limits.spars_with.is_none()
        && limits.breaks_off_from.is_none()
        && let Some((pilot_id, unarmed)) = limits.pilot_target
        && let Some(ball_id) = pilot_target_ball_id(client, &ships, pilot_id, unarmed, limits)
    {
        resolved = limits.clone();
        resolved.spars_with = Some(ball_id);
        &resolved
    } else {
        limits
    };
    recall(client, &mut ships);
    if let Some(sightings) = &limits.sightings {
        sightings.complete(client, &ship, &mut ships);
    }
    // The ship that a drill broke off from, raider or player, counts as locking ours on every list that comes of this one.
    let left = limits.breaks_off_from.as_deref().filter(|id| !id.is_empty());
    let is_left = |entry: &Value| left.is_some() && object_ball_id(entry).as_deref() == left;
    let mut left_attacks = false;
    for entry in ships["ships"].as_array_mut().into_iter().flatten().filter(|entry| is_left(entry)) {
        left_attacks |= entry["targeting_me"] == true || entry["attacking_me"] == true;
        entry["targeting_me"] = json!(true);
    }
    let temp = read_temperature(client, &ship, &shell, &ships, limits).await?;
    let mut snap = snapshot_from_values(&ship, &temp, &shell, &vitals, &ships, limits);
    if snap.sublight_max_mps.is_none() {
        snap.sublight_max_mps = cached_agility.0;
    }
    if snap.tau_s.is_none() {
        snap.tau_s = cached_agility.1;
    }
    snap.corruption_immune |= just_inoculated(client);
    snap.heat_immune |= just_salved(client);
    snap.since_landing_s = client.since_landing().map(|since| since.as_secs_f64());
    see_who_closes_in(client, &mut snap);
    let raiders_are_deadly = snap.judge_raiders(limits);
    client.set_harmless(snap.harmless(limits));
    know_tribe(client, &snap, limits).await;
    set_friends_apart(client, &mut snap, limits);
    crate::kills::note_kills(client, &snap, limits).await;
    populate_target_shields(&mut snap, limits);
    if snap.all_players.iter().any(|ship| !ship.friend)
        && let Some(mut kept) = client.kept()
    {
        kept.stranger = Some(Instant::now());
    }
    if !snap.npcs.is_empty()
        && let Some(mut kept) = client.kept()
    {
        kept.raider = Some((snap.solar_system_id, snap.position, Instant::now()));
    }
    if let Some((abilities, dock)) = known {
        judge_company(&mut snap, limits, abilities, dock);
    } else if raiders_are_deadly || !snap.all_players.is_empty() {
        let asked = [("list_abilities", json!({})), ("get_dock_status", json!({}))];
        let mut replies = client.call_batch(&asked).await.unwrap_or_default().into_iter();
        if let (Some(Ok(abilities)), Some(Ok(dock))) = (replies.next(), replies.next()) {
            judge_company(&mut snap, limits, &abilities, &dock);
        }
    }
    // Verify motion and closing state of unarmed or duel-harmless players after judge_company sets
    // leap_out_mps so we skip all probes/waits when non-exempt strangers already force an escape,
    // and reuse kept samples across callers and during Leaps without crowding Leap RPCs.
    let has_unarmed_unknown = snap
        .all_players
        .iter()
        .any(|p| !p.speed_known && is_parked_exemption_candidate(p, snap.hull_hp, limits));
    let has_unarmed_known = snap
        .all_players
        .iter()
        .any(|p| p.speed_known && is_parked_exemption_candidate(p, snap.hull_hp, limits));
    if has_unarmed_unknown || has_unarmed_known {
        Box::pin(verify_unarmed_in_surroundings(client, &mut snap, limits, has_unarmed_unknown))
            .await;
    }
    see_who_attacks(client, &mut snap, limits);
    snap.left_only = !snap.aggressors.is_empty() && !left_attacks && snap.aggressors.iter().all(|who| limits.is_left(who));
    report_group_fire(client, &snap);
    report_contact_shields(client, &snap, limits);
    Ok(snap)
}

/// Whether a cast is plotted, which keeps the Leap from engaging.
pub async fn is_cast_plotted(client: &mut impl GhostClient) -> bool {
    cast_activity(client).await.0
}

/// Returns `(plotted, under_way)` from `get_cast_status`.
///
/// `under_way` is true while a committed cast is charging, forming, or in transit.
pub async fn cast_activity(client: &mut impl GhostClient) -> (bool, bool) {
    let status = client.call("get_cast_status", json!({})).await.unwrap_or_default();
    ghost_world::cast::parse_cast_status(&status)
        .map_or((false, false), |cast| (cast.plotted, cast.under_way()))
}

/// Reads what the guard needs every second (`get_ship_state`, `get_shell_status`, `get_vitals`,
/// `list_ships`) plus staggered secondary polls (`get_dock_status`, `get_flight_input`,
/// `list_abilities`, and `get_beam_state` when a beam `module_id` is cached) in ONE `call_batch` RPC,
/// and the temperature when it can have changed, so steady-state Pipe 3 traffic stays at ~5 req/s,
/// well below Ghost Protocol's ~20 req/s per-connection rate limit.
pub async fn read_live_tick_batch(
    client: &mut impl GhostClient,
    limits: &SafetyLimits,
    cache: &mut StaggeredPollCache,
) -> Result<(SafetySnapshot, LiveTickExtras)> {
    let (mut read, mut abilities_fresh) = read_batch(client, cache).await?;
    let new_ship = cache.set_ship(&read[0]);
    if new_ship {
        (read, abilities_fresh) = read_batch(client, cache).await?;
    }
    if let Some(ms) = read[0]["max_speed"].as_f64().filter(|&v| v.is_finite() && v > 5.0 && v < 500.0) {
        cache.last_sublight_max_mps = Some(ms);
    }
    let known = cache.cached_abilities.as_ref().zip(cache.cached_dock_status.as_ref());
    let agility = (cache.last_sublight_max_mps, cache.cached_tau_s());
    let snap = see_surroundings(client, read, known, agility, limits).await?;
    cache.last_speed_mps = snap.speed;

    let extras = LiveTickExtras {
        dock_status: cache.cached_dock_status.clone(),
        abilities: cache.cached_abilities.clone(),
        abilities_fresh,
        new_ship,
    };

    Ok((snap, extras))
}

/// Whether the game refused to tell about the ship or its company because it still loads the system the
/// ship has come to. It says this for up to 2 s, before it gives the ship neither id nor place.
pub fn is_system_loading(err: &anyhow::Error) -> bool {
    err.downcast_ref::<GameError>().is_some_and(|err| {
        ["is still loading", "has not loaded your ship yet"].iter().any(|text| err.message.contains(text))
    })
}

/// The batch of [`read_live_tick_batch`]: returns ship state, shell status, vitals and ships, and puts
/// the replies to the secondary polls that are due into the cache.
async fn read_batch(
    client: &mut impl GhostClient,
    cache: &mut StaggeredPollCache,
) -> Result<([Value; 4], bool)> {
    let (poll_dock, poll_flight, poll_abilities, poll_beam) = cache.plan_secondary_batch_polls();
    let mut calls: Vec<(&str, Value)> = Vec::with_capacity(10);
    calls.push(("get_ship_state", json!({})));
    calls.push(("get_shell_status", json!({})));
    calls.push(("get_vitals", json!({})));
    calls.push(("list_ships", json!({})));
    if poll_dock {
        calls.push(("get_dock_status", json!({})));
    }
    if poll_flight {
        calls.push(("get_flight_input", json!({})));
    }
    if poll_abilities {
        calls.push(("list_abilities", json!({})));
    }
    if let Some(ref mid) = poll_beam {
        calls.push(("get_beam_state", json!({"module_id": mid})));
    }
    let batch = client
        .call_batch(&calls)
        .await
        .context("reading 1 Hz live telemetry batch")?;

    let mut iter = batch.into_iter();
    let ship = iter
        .next()
        .context("missing get_ship_state reply")?
        .context("get_ship_state failed")?;
    let shell = iter
        .next()
        .context("missing get_shell_status reply")?
        .context("get_shell_status failed")?;
    let vitals = iter
        .next()
        .context("missing get_vitals reply")?
        .context("get_vitals failed")?;
    let ships = match iter.next().context("missing list_ships reply")? {
        // Between two systems the ship has no place yet, and the game refuses to list ships.
        Err(_) if ship["in_space"] == true && ship["position"].is_null() => json!({"ships": []}),
        ships => ships.context("list_ships failed")?,
    };

    if poll_dock && let Some(v) = iter.next().and_then(Result::ok) {
        cache.cached_dock_status = Some(v);
    }
    if poll_flight && let Some(v) = iter.next().and_then(Result::ok) {
        cache.cached_flight_input = Some(v);
    }
    let mut abilities_fresh = false;
    if poll_abilities && let Some(v) = iter.next().and_then(Result::ok) {
        cache.cached_abilities = Some(v);
        abilities_fresh = true;
    }
    if poll_beam.is_some() && let Some(v) = iter.next().and_then(Result::ok) {
        cache.cached_beam_state = Some(v);
    }
    Ok(([ship, shell, vitals, ships], abilities_fresh))
}

/// Reads ship state, shell status, vitals, and nearby ships in one batch, the temperature when it can
/// have changed, and whether the Leap can start when somebody around could be a danger to the ship.
pub async fn read_safety_snapshot(
    client: &mut impl GhostClient,
    limits: &SafetyLimits,
) -> Result<SafetySnapshot> {
    Ok(crate::run_options::on_heap(|| read_safety_snapshot_with(client, limits, &[])).await?.0)
}

/// What [`read_safety_snapshot`] reads, with the calls `also` in the same batch: the snapshot, the ship's state and the
/// ships listed as the game told them, and the replies to `also` in their order.
pub async fn read_safety_snapshot_with(
    client: &mut impl GhostClient,
    limits: &SafetyLimits,
    also: &[(&str, Value)],
) -> Result<(SafetySnapshot, [Value; 2], Vec<Result<Value>>)> {
    let mut calls =
        vec![("get_ship_state", json!({})), ("get_shell_status", json!({})), ("get_vitals", json!({})), ("list_ships", json!({}))];
    calls.extend(also.iter().cloned());
    let mut replies = client.call_batch(&calls).await.context("reading safety snapshot")?.into_iter();
    let mut next = |name: &str| -> Result<Value> {
        replies.next().with_context(|| format!("missing {name} reply"))?.with_context(|| format!("{name} failed"))
    };
    let (ship, shell, vitals, ships) = (next("get_ship_state")?, next("get_shell_status")?, next("get_vitals")?, next("list_ships")?);
    let told = [ship.clone(), ships.clone()];
    let snap = see_surroundings(client, [ship, shell, vitals, ships], None, (None, None), limits).await?;
    Ok((snap, told, replies.collect()))
}

/// [`read_safety_snapshot`] for a step that breaks off by what it tells of the players around the ship.
pub async fn look(client: &mut impl GhostClient, limits: &SafetyLimits, options: &RunOptions) -> Result<SafetySnapshot> {
    let mut snap = read_safety_snapshot(client, limits).await?;
    on_heap(|| judge_players(client, &mut snap, limits, options, false, false)).await;
    Ok(snap)
}

/// Judges the players around the ship by what earlier looks told of how fast they fly, and looks at them once more where
/// that is open. `is_leaping` while the connection has no room for it, and `has_changed` when `snap` has since it was judged.
pub async fn judge_players(
    client: &mut impl GhostClient,
    snap: &mut SafetySnapshot,
    limits: &SafetyLimits,
    options: &RunOptions,
    is_leaping: bool,
    mut has_changed: bool,
) {
    let is_attacked = !snap.aggressors.is_empty()
        || !snap.stronger.is_empty()
        || snap.all_players.iter().any(|p| p.attacking_me || p.targeting_me);
    let verifies = limits.beside_parked && snap.all_players.iter().any(|p| !p.speed_known);
    let observes = !verifies
        && !is_attacked
        && snap.all_players.iter().any(|p| !p.speed_known && may_qualify_for_parked_odds(p, limits, snap.hull_hp));
    let mut samples = options.known_ship_speeds();
    if verifies {
        on_heap(|| verify_unknown_player_speeds(client, snap, &mut samples, Duration::from_secs(1))).await;
        has_changed = true;
    } else if observes {
        has_changed |= on_heap(|| observe_unknown_player_speeds(client, snap, &mut samples, limits, is_leaping)).await;
    }
    if has_changed {
        rejudge_company(snap, limits);
    }
    if observes && !is_leaping {
        wait_for_speeds(snap, limits, &samples);
    }
    for p in &snap.all_players {
        let first = samples.get(&p.ball_id);
        eprintln!("=== {:?} attacked {is_attacked} leaping {is_leaping} observes {observes} {} known {} {:.1} m/s closing {} friend {} at {:.0} m, first {:?}, own speed {:.1}, leave {}", std::thread::current().name().map(|n| n.rsplit("::").next().unwrap_or_default().chars().take(40).collect::<String>()), p.name, p.speed_known, p.speed_mps, p.closing, p.friend, p.distance_m, first.map(|s| (s.at.elapsed().as_secs_f64(), s.pos_err_m, s.verified, s.pos.is_some())), snap.speed, snap.danger.as_ref().is_some_and(Exposure::must_leave));
    }
    if verifies || observes {
        options.keep_ship_speeds(samples);
    }
}

/// How fast a Leap started now would carry the ship away from others, in m/s on average, for a ship with
/// these abilities, dock and charge. `None` while the Leap cannot start.
#[doc(hidden)]
pub fn leap_out_now(abilities: &Value, dock: &Value, capacitor_mj: f64) -> Option<f64> {
    let held = dock["docked"] == true || dock["docking_mode"] == true;
    let usable = ghost_world::wire::parse_abilities(abilities).leap_usable;
    let top_mps = ghost_world::wire::parse_fitted_modules(abilities).estimated_leap_speed_mps;
    (usable && !held && capacitor_mj >= ESCAPE_LEAP_MIN_CAP_MJ && top_mps > 0.0)
        .then(|| group_fire::leap_out_mps(top_mps))
}

/// What [`leap_out_now`] will be once the ship has its power back. Until then the game shows every module as offline.
fn leap_out_once_powered(abilities: &Value, dock: &Value) -> Option<f64> {
    let mut powered = abilities.clone();
    for module in powered["modules"].as_array_mut().into_iter().flatten() {
        module["online"] = json!(true);
        module["abilities"] = json!([{"ability": "activate_effect", "usable": true}]);
    }
    leap_out_now(&powered, dock, ESCAPE_LEAP_MIN_CAP_MJ)
}

/// Judges those around a ship with these abilities and dock: sets [`SafetySnapshot::danger`], [`SafetySnapshot::raid`]
/// and [`SafetySnapshot::stranded`].
pub fn judge_company(
    snapshot: &mut SafetySnapshot,
    limits: &SafetyLimits,
    abilities: &Value,
    dock: &Value,
) {
    let ab = ghost_world::wire::parse_abilities(abilities);
    // A ship whose power is just coming back still shows neither speed nor room for charge.
    let is_dark =
        ab.ship_powered == Some(false) || snapshot.cannot_move() && snapshot.capacitor_capacity <= 0.0;
    snapshot.can_power_up = is_dark && snapshot.fuel.is_some_and(|fuel_kg| fuel_kg > 0.0);
    snapshot.leap_out_mps = if snapshot.can_power_up {
        leap_out_once_powered(abilities, dock)
    } else {
        leap_out_now(abilities, dock, snapshot.capacitor)
    };
    rejudge_company(snapshot, limits);
    snapshot.judge_raiders(limits);
    let fitted = ghost_world::wire::parse_fitted_modules(abilities);
    // In live `list_abilities`, a Leap without boosters reports `reason: "no_booster"`. Minimal
    // mock fixtures may list only an offline Leap (`reason: "offline"`) while `list_modules` holds
    // the boosters, so defer `stranded` for that case to `list_modules`.
    let offline_leap_only_mock =
        ab.has_online_leap == Some(false) && !ab.leap_no_booster && abilities_lists_leap_module(abilities);
    if limits.indoors
        || (ab.leap_no_booster && !fitted.has_casting_gear)
        || (fitted.stranded && !offline_leap_only_mock)
    {
        snapshot.strand();
    }
}

fn abilities_lists_leap_module(abilities: &Value) -> bool {
    let root = abilities.get("result").unwrap_or(abilities);
    let arr = root
        .get("modules")
        .and_then(Value::as_array)
        .or_else(|| root.get("abilities").and_then(Value::as_array));
    arr.into_iter().flatten().any(|entry| {
        let name = entry["name"]
            .as_str()
            .or_else(|| entry["type_name"].as_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        name == "leap" || (name.contains("leap") && !name.contains("booster"))
    })
}

/// Recomputes `snapshot.danger` and `snapshot.stronger` under `limits` using the already-computed
/// `snapshot.leap_out_mps` without making any additional RPCs.
pub fn rejudge_company(snapshot: &mut SafetySnapshot, limits: &SafetyLimits) {
    snapshot.danger = group_fire(snapshot, limits);
    snapshot.stronger = if snapshot.is_held_in_place() {
        Vec::new()
    } else {
        stronger_in_view(snapshot, limits)
    };
}

/// How long after the first look at somebody the error of the two places can no longer hide that they move.
fn clear_after_s(first: &ObservedShipSample) -> f64 {
    (2.0 * first.pos_err_m / CRAFT_PARKED_SPEED_MPS).max(0.5)
}

/// Puts a decision to leave off to a next look where it rests only on players who may be parked and were first seen so
/// lately that nobody can tell yet. Whoever attacks, locks, closes in or is known to be hostile counts at once, and so does
/// somebody whose place the game did not tell.
fn wait_for_speeds(snap: &mut SafetySnapshot, limits: &SafetyLimits, samples: &HashMap<String, ObservedShipSample>) {
    if !snap.danger.as_ref().is_some_and(Exposure::must_leave) {
        return;
    }
    let now = tokio::time::Instant::now();
    // (twice as long, since the second place has an error too)
    let is_open = |first: &ObservedShipSample| {
        !first.verified && first.pos.is_some() && now.duration_since(first.at).as_secs_f64() < 2.0 * clear_after_s(first)
    };
    let mut if_parked = snap.clone();
    for p in &mut if_parked.all_players {
        if !p.speed_known && may_qualify_for_parked_odds(p, limits, snap.hull_hp) && samples.get(&p.ball_id).is_some_and(is_open) {
            (p.speed_known, p.speed_mps) = (true, 0.0);
        }
    }
    let danger = group_fire(&if_parked, limits);
    if !danger.as_ref().is_some_and(Exposure::must_leave) {
        snap.danger = danger;
    }
}

/// Whether `player` is verified stationary (`speed_known && speed_mps < 5 m/s`), non-attacking,
/// not locking us, and beyond the 5 km close-range floor.
pub fn is_quiet_parked(player: &NearbyShipSummary) -> bool {
    !player.attacking_me
        && !player.targeting_me
        && player.speed_known
        && player.speed_mps < CRAFT_PARKED_SPEED_MPS
        && player.distance_m > PARKED_OK_CLOSE_FLOOR_M
}

/// Recent-shot window (ms) during which a player who fired at or near us cannot count as quiet parked.
const QUIET_SHOT_WINDOW_MS: u64 = 300_000;

fn is_explicitly_hostile(player: &NearbyShipSummary, limits: &SafetyLimits) -> bool {
    limits
        .avoid_pilots
        .iter()
        .any(|h| h.eq_ignore_ascii_case(&player.name))
        || limits.pilot_profiles.iter().any(|p| {
            p.name.eq_ignore_ascii_case(&player.name)
                && !matches!(
                    p.tier,
                    crate::overlay::PilotThreatTier::Neutral
                        | crate::overlay::PilotThreatTier::Friend
                )
        })
}

fn fired_recently(player: &NearbyShipSummary, limits: &SafetyLimits) -> bool {
    limits
        .sightings
        .as_ref()
        .and_then(|s| s.recent_shot_ms(&player.ball_id))
        .is_some_and(|at| crate::daemon_core::now_ms().saturating_sub(at) <= QUIET_SHOT_WINDOW_MS)
}

/// Whether `player` is verified at rest (`speed_known && speed_mps < 5 m/s`), not closing, not
/// locking or attacking, not listed as an explicit hostile in the overlay, has not fired recently,
/// and is listed in shared weapon records (`Arms`) as unarmed.
pub fn is_resting_unarmed(player: &NearbyShipSummary, limits: &SafetyLimits) -> bool {
    !player.npc
        && !player.attacking_me
        && !player.targeting_me
        && !player.closing
        && player.speed_known
        && player.speed_mps < CRAFT_PARKED_SPEED_MPS
        && limits.arms.is_unarmed(player)
        && !is_explicitly_hostile(player, limits)
        && !fired_recently(player, limits)
}

/// Whether `player` is a candidate for passive parked-speed verification: either listed unarmed in
/// `limits.arms` or rated harmless (`0%` loss against `hull_hp`) in `limits.duel_policy`.
fn is_parked_exemption_candidate(
    player: &NearbyShipSummary,
    hull_hp: f64,
    limits: &SafetyLimits,
) -> bool {
    if player.npc || player.friend || player.attacking_me || player.targeting_me {
        return false;
    }
    if limits.arms.is_unarmed(player) {
        return true;
    }
    if limits.keep_distance || is_explicitly_hostile(player, limits) {
        return false;
    }
    let Some(policy) = limits.duel_policy.as_ref() else {
        return false;
    };
    (policy.us_hull_hp - hull_hp).abs() < 0.5
        && policy
            .loss_to(&player.ship_name, &player.name)
            .is_some_and(|loss| loss.is_finite() && loss <= 0.0)
}

/// Whether `player` is verified parked, non-hostile, has not fired recently, and is rated harmless
/// (`0%` loss) against this ship's hull by the loaded duel policy.
pub fn is_parked_harmless_by_duel(
    player: &NearbyShipSummary,
    hull_hp: f64,
    limits: &SafetyLimits,
) -> bool {
    if limits.keep_distance
        || player.npc
        || player.attacking_me
        || player.targeting_me
        || player.closing
        || !player.speed_known
        || player.speed_mps >= CRAFT_PARKED_SPEED_MPS
        || is_explicitly_hostile(player, limits)
        || fired_recently(player, limits)
    {
        return false;
    }
    let Some(policy) = limits.duel_policy.as_ref() else {
        return false;
    };
    if (policy.us_hull_hp - hull_hp).abs() >= 0.5 {
        return false;
    }
    policy
        .loss_to(&player.ship_name, &player.name)
        .is_some_and(|loss| loss.is_finite() && loss <= 0.0)
}

/// Filters `players` for threat calculations, excluding verified resting unarmed players (listed
/// unarmed in shared records, at rest, not closing, not locking/attacking) and, when
/// `limits.beside_parked` is set, verified quiet parked ships beyond 5 km that have not fired
/// recently.
pub fn players_for_limits(
    players: &[NearbyShipSummary],
    limits: &SafetyLimits,
) -> Vec<NearbyShipSummary> {
    let now = limits.beside_parked.then(crate::daemon_core::now_ms);
    players
        .iter()
        .filter(|p| {
            if is_resting_unarmed(p, limits) {
                return false;
            }
            if let Some(now) = now {
                let fired_recently = limits
                    .sightings
                    .as_ref()
                    .and_then(|s| s.recent_shot_ms(&p.ball_id))
                    .is_some_and(|at| now.saturating_sub(at) <= QUIET_SHOT_WINDOW_MS);
                return fired_recently || !is_quiet_parked(p);
            }
            true
        })
        .cloned()
        .collect()
}

/// The players in view against whose ships this one would lose a fight too often. Nobody when the odds are for a ship
/// with another hull.
pub fn stronger_in_view(snapshot: &SafetySnapshot, limits: &SafetyLimits) -> Vec<Stronger> {
    let is_of_our_hull = |policy: &&Arc<DuelPolicy>| (policy.us_hull_hp - snapshot.hull_hp).abs() < 0.5;
    let odds = limits.duel_policy.as_ref().filter(is_of_our_hull);
    let active = players_for_limits(&snapshot.all_players, limits);
    odds.map(|_| Stronger::among(&active, limits)).unwrap_or_default()
}

/// Whether `player` is listed as an explicit hostile in `avoid_pilots` or a hostile tier in `pilot_profiles`.
pub fn is_known_hostile_pilot(player: &NearbyShipSummary, limits: &SafetyLimits) -> bool {
    limits
        .avoid_pilots
        .iter()
        .any(|h| h.eq_ignore_ascii_case(&player.name))
        || limits.pilot_profiles.iter().any(|p| {
            p.name.eq_ignore_ascii_case(&player.name)
                && !matches!(
                    p.tier,
                    crate::overlay::PilotThreatTier::Neutral
                        | crate::overlay::PilotThreatTier::Friend
                )
        })
}

/// Probability in `[0.0, 1.0]` that `player` opens fire during a pass through their reach.
/// Any attack, lock, closing, unverified speed, movement, recent shot, known hostile, or
/// duel-policy killer counts as `1.0`. Verified parked, quiet players who have not fired recently
/// use [`group_fire::PARKED_OPEN_FIRE_CHANCE`], scaled down by duel odds when a matching
/// `duel_policy` knows the ship or pilot.
pub fn player_open_fire_chance(
    player: &NearbyShipSummary,
    limits: &SafetyLimits,
    hull_hp: f64,
) -> f64 {
    if player.attacking_me
        || player.targeting_me
        || player.closing
        || !player.speed_known
        || player.speed_mps >= CRAFT_PARKED_SPEED_MPS
        || is_known_hostile_pilot(player, limits)
        || fired_recently(player, limits)
    {
        return 1.0;
    }
    let is_of_our_hull = |policy: &&Arc<DuelPolicy>| (policy.us_hull_hp - hull_hp).abs() < 0.5;
    if let Some(loss) = limits
        .duel_policy
        .as_ref()
        .filter(is_of_our_hull)
        .and_then(|policy| policy.loss_to(&player.ship_name, &player.name))
    {
        let base = if limits.in_fight {
            group_fire::PROBABLE_LOSS.max(limits.leave_on_sight_above)
        } else {
            limits.leave_on_sight_above
        };
        let ceiling = base.max(limits.max_death_chance);
        if ceiling < 1.0 && loss > ceiling {
            return 1.0;
        }
        return group_fire::PARKED_OPEN_FIRE_CHANCE * (0.5 + 0.5 * loss.clamp(0.0, 1.0));
    }
    group_fire::PARKED_OPEN_FIRE_CHANCE
}

/// Whether `player` could qualify for parked-quiet odds once their speed is verified parked
/// (not friend/hostile/locking/attacking/closing, no recent shot, and not above duel-policy ceiling).
pub fn may_qualify_for_parked_odds(
    player: &NearbyShipSummary,
    limits: &SafetyLimits,
    hull_hp: f64,
) -> bool {
    if player.friend
        || player.attacking_me
        || player.targeting_me
        || player.closing
        || is_known_hostile_pilot(player, limits)
        || fired_recently(player, limits)
    {
        return false;
    }
    let is_of_our_hull = |policy: &&Arc<DuelPolicy>| (policy.us_hull_hp - hull_hp).abs() < 0.5;
    if let Some(loss) = limits
        .duel_policy
        .as_ref()
        .filter(is_of_our_hull)
        .and_then(|policy| policy.loss_to(&player.ship_name, &player.name))
    {
        let base = if limits.in_fight {
            group_fire::PROBABLE_LOSS.max(limits.leave_on_sight_above)
        } else {
            limits.leave_on_sight_above
        };
        let ceiling = base.max(limits.max_death_chance);
        return ceiling >= 1.0 || loss <= ceiling;
    }
    true
}

/// The chance that heat kills the ship on a Leap escape into the sun at `snapshot`: that its injuries fill the shell, or it
/// gets too hot, before it is in shade again.
/// Uses `snapshot.external_k` when sunlit, or `snapshot.thermal_model.sunlit_external_k` when in shade
/// with known hot sunlight outside. Returns `0.0` when cold, mild, at post-landing sentinel temperature,
/// or heat-immune.
pub fn escape_heat_harm(snapshot: &SafetySnapshot, sunlit_k: f64) -> f64 {
    if snapshot.heat_immune
        || !snapshot.internal_k.is_finite()
        || !snapshot.overheat_at_k.is_finite()
        || snapshot.overheat_at_k <= 0.0
    {
        return 0.0;
    }
    let outside_k = if snapshot.external_k.is_finite()
        && snapshot.external_k >= sunlit_k
        && !ghost_world::thermal::is_post_landing_sentinel_temp(snapshot.external_k)
    {
        snapshot.external_k
    } else if let Some(model) = snapshot.thermal_model
        && model.sunlit_external_k.is_finite()
        && model.sunlit_external_k >= sunlit_k
        && !ghost_world::thermal::is_post_landing_sentinel_temp(model.sunlit_external_k)
    {
        model.sunlit_external_k
    } else {
        return 0.0;
    };
    // (how long the way to the next shade takes is not known, so it is taken as random with this mean)
    const MEAN_ESCAPE_S: f64 = 20.0;
    let loss = ghost_world::thermal::forecast_heat_loss(
        snapshot.internal_k,
        outside_k,
        snapshot.overheat_at_k,
        snapshot.heat_grace,
        snapshot.heat_triggered,
        0.0,
        snapshot.shell_points,
        snapshot.shell_points_cap,
        snapshot.tau_s.unwrap_or(ghost_world::thermal::DEFAULT_TAU_HEAT_S),
        ghost_world::thermal::DEFAULT_LEAP_HEAT_OFFSET_K,
        0.0,
        0.0,
        false,
        &SafetyCalibration::default(),
    );
    loss.map_or(0.0, |loss| (-loss.death_s / MEAN_ESCAPE_S).exp())
}

fn fire_chances_for(
    players: &[NearbyShipSummary],
    limits: &SafetyLimits,
    hull_hp: f64,
) -> std::collections::HashMap<String, f64> {
    players
        .iter()
        .map(|p| (p.ball_id.clone(), player_open_fire_chance(p, limits, hull_hp)))
        .collect()
}

fn group_fire(snapshot: &SafetySnapshot, limits: &SafetyLimits) -> Option<Exposure> {
    let leap_out_mps = snapshot.leap_out_mps.filter(|_| !limits.keep_distance)?;
    let hull_left = snapshot.hull_hp - snapshot.hull_damage;
    let effective_max_death = if limits.in_fight {
        limits.max_death_chance.max(group_fire::PROBABLE_LOSS)
    } else {
        limits.max_death_chance
    };
    let active = players_for_limits(&snapshot.all_players, limits);
    let danger = Exposure::with_odds(
        &active,
        &limits.arms,
        hull_left,
        leap_out_mps,
        0.0,
        snapshot.dodge_profile(),
        |p| player_open_fire_chance(p, limits, snapshot.hull_hp),
    )
    .with_max_death_chance(effective_max_death)
    .with_heat_death_chance(escape_heat_harm(snapshot, limits.sunlit_k));
    Some(Exposure { held_s: group_fire::hold_left_s(snapshot.since_landing_s), ..danger })
}

/// Asks the game where the first of these ships are, as many as one batch takes, for our own at `here`.
pub async fn place_ships(client: &mut impl GhostClient, here: [f64; 3], ships: &mut [NearbyShipSummary]) {
    let near = ships.iter().take(MAX_BATCH_CALLS);
    let asks: Vec<(&str, Value)> = near.map(|ship| ("get_direction", json!({"ball_id": ship.ball_id}))).collect();
    let ways = client.call_batch(&asks).await.unwrap_or_default();
    for (ship, way) in ships.iter_mut().zip(ways) {
        ship.position = way.ok().and_then(|way| centre_told(&way, here));
    }
}

/// Asks the game where the players around the ship are, to work out the danger at other places. `None` when
/// the ship has no [`SafetySnapshot::danger`] to go by.
pub async fn see_company(
    client: &mut impl GhostClient,
    snap: &SafetySnapshot,
    limits: &SafetyLimits,
) -> Option<Company> {
    let (here, danger) = (snap.position?, snap.danger.as_ref()?);
    let mut players = players_for_limits(&snap.all_players, limits);
    players.sort_by(|a, b| a.distance_m.total_cmp(&b.distance_m));
    place_ships(client, here, &mut players).await;
    let fire_chances = fire_chances_for(&players, limits, snap.hull_hp);
    Some(Company::new(here, players, limits.arms.clone(), danger).with_fire_chances(fire_chances))
}

/// Whether the ship may not go to `place` only as long as nobody knows that some players, whose speed the game does not
/// tell, are parked.
pub fn is_free_if_parked(company: &Company, snap: &SafetySnapshot, limits: &SafetyLimits, place: [f64; 3]) -> bool {
    let mut players = players_for_limits(&snap.all_players, limits);
    if players.iter().any(|p| p.attacking_me || p.targeting_me) || !company.danger_at(place).must_leave() {
        return false;
    }
    for p in players.iter_mut().filter(|p| !p.speed_known && may_qualify_for_parked_odds(p, limits, snap.hull_hp)) {
        (p.speed_known, p.speed_mps) = (true, 0.0);
    }
    let fire_chances = fire_chances_for(&players, limits, snap.hull_hp);
    !company.clone().with_fire_chances(fire_chances).danger_at(place).must_leave()
}

/// The players around the ship where `world` has them, like [`see_company`] without asking the game.
pub fn company_in(
    world: &WorldState,
    snap: &SafetySnapshot,
    limits: &SafetyLimits,
) -> Option<Company> {
    let players = players_for_limits(&players_in(world, snap), limits);
    let fire_chances = fire_chances_for(&players, limits, snap.hull_hp);
    Some(Company::new(snap.position?, players, limits.arms.clone(), snap.danger.as_ref()?).with_fire_chances(fire_chances))
}

/// The players around the ship, each with the position that `world` knows of them.
pub fn players_in(world: &WorldState, snap: &SafetySnapshot) -> Vec<NearbyShipSummary> {
    let mut players = snap.all_players.clone();
    for player in &mut players {
        let known = world.nearby_players.iter().find(|p| p.ball_id == player.ball_id);
        player.position = known.map(|p| p.pos);
    }
    players
}

/// Tells the log when the verdict on the players around the ship changes, or who could hit it, or which friends are near.
fn report_group_fire(client: &mut impl GhostClient, snapshot: &SafetySnapshot) {
    let (verdict, numbers) = match &snapshot.danger {
        Some(danger) if danger.must_leave() => ("leave", json!(danger)),
        Some(danger) => ("stay", json!(danger)),
        None if snapshot.nearby_players.is_empty() => ("stay", json!({"could_fire": []})),
        None if snapshot.stranded => ("stranded", json!({})),
        None => ("by_distance", json!({})),
    };
    let verdict = if snapshot.stronger.is_empty() { verdict } else { "leave" };
    let could_fire = numbers["could_fire"].as_array().into_iter().flatten().filter_map(|p| p["name"].as_str());
    let mut who: Vec<&str> = could_fire.chain(snapshot.stronger.iter().map(|ship| &ship.name[..])).collect();
    who.sort_unstable();
    let mut friends: Vec<&str> = snapshot.friends.iter().map(|ship| ship.name.as_str()).collect();
    friends.sort_unstable();
    let key = match (verdict, who.is_empty() && friends.is_empty()) {
        ("stay", true) => String::new(),
        _ => format!("{verdict} {} beside {}", who.join(", "), friends.join(", ")),
    };
    let mut record = json!({"verdict": verdict, "estimate": true, "friends": friends});
    if !snapshot.stronger.is_empty() {
        record["stronger"] = json!(snapshot.stronger);
    }
    if let (Some(record), Value::Object(numbers)) = (record.as_object_mut(), numbers) {
        record.extend(numbers);
    }
    if let Some(danger) = &snapshot.danger {
        if !danger.attackers.is_empty() {
            record["summary"] = json!(danger.reason());
        }
        if (danger.max_death_chance - group_fire::MAX_DEATH_CHANCE).abs() > 1e-9 {
            record["max_death_chance"] = json!(danger.max_death_chance);
        }
    }
    client.log_change("group_fire", &key, record);
    if let Some(raid) = &snapshot.raid {
        let verdict = if raid.must_leave() { "leave" } else { "stay" };
        let key = match raid.raiders.len() {
            0 => String::new(),
            raiders => format!("{verdict} {raiders} {}", raid.leap_first),
        };
        let mut record = json!(raid);
        record["verdict"] = json!(verdict);
        record["estimate"] = json!(raid.is_estimate());
        if !raid.raiders.is_empty() {
            record["summary"] = json!(raid.reason());
        }
        client.log_change("raid", &key, record);
    }
}

/// Attaches the latest `ghost.shields.v1` target shield reading (or `unknown`) to every visible
/// player ship on `snapshot` whenever `limits.shield_feed` is configured.
fn populate_target_shields(snapshot: &mut SafetySnapshot, limits: &SafetyLimits) {
    let Some(feed) = &limits.shield_feed else {
        return;
    };
    let now_ms = crate::daemon_core::now_ms();
    let resolve = |ship: &mut NearbyShipSummary| {
        if ship.npc || ship.empty_hull {
            return;
        }
        ship.target_shield = Some(match ship.pilot_id {
            Some(pid) => feed.lookup(pid, &ship.ship_name, now_ms),
            None => TargetShieldReading::unknown(),
        });
    };
    snapshot.all_players.iter_mut().for_each(resolve);
    snapshot.nearby_players.iter_mut().for_each(resolve);
    snapshot.friends.iter_mut().for_each(resolve);
    snapshot.aggressors.iter_mut().for_each(resolve);
}

/// Logs `contact_shields` whenever the set of visible player ships, any player's shield state,
/// or a 30 s freshness bucket changes so live telemetry and shared ship logs show every contact's
/// shield status unasked.
fn report_contact_shields(
    client: &mut impl GhostClient,
    snapshot: &SafetySnapshot,
    limits: &SafetyLimits,
) {
    if limits.shield_feed.is_none() {
        return;
    }
    let mut seen: HashSet<&str> = HashSet::new();
    let mut players: Vec<&NearbyShipSummary> = Vec::new();
    for ship in snapshot.all_players.iter().chain(&snapshot.friends) {
        if ship.npc || ship.empty_hull {
            continue;
        }
        if !ship.ball_id.is_empty() && !seen.insert(ship.ball_id.as_str()) {
            continue;
        }
        players.push(ship);
    }
    players.sort_by(|a, b| a.distance_m.total_cmp(&b.distance_m).then_with(|| a.ball_id.cmp(&b.ball_id)));
    if players.is_empty() {
        client.log_change("contact_shields", "", json!({"players": []}));
        return;
    }
    let mut key_parts = Vec::with_capacity(players.len());
    let mut rows = Vec::with_capacity(players.len());
    for ship in &players {
        let reading = ship.target_shield.clone().unwrap_or_else(TargetShieldReading::unknown);
        let bucket = reading.read_ms.map_or(0, |ms| ms / crate::shields::MAX_SHIELD_AGE_MS);
        key_parts.push(format!("{}:{}:{}", ship.ball_id, reading.state.as_str(), bucket));
        rows.push(json!({
            "ball_id": ship.ball_id,
            "pilot_id": ship.pilot_id,
            "name": ship.name,
            "ship": ship.ship_name,
            "distance_m": ship.distance_m.round(),
            "friend": ship.friend,
            "shield": reading.state.as_str(),
            "age_s": reading.age_s,
            "power_left_s": reading.power_left_s,
            "read_ms": reading.read_ms,
            "power_until_ms": reading.power_until_ms,
            "summary": reading.summary(),
        }));
    }
    client.log_change("contact_shields", &key_parts.join(","), json!({"players": rows}));
}

/// The nearest that the ship a drill broke off from may be when the escape casts, as a cast holds ours still for 24 to
/// 30 s.
const LEFT_CASTS_FROM_M: f64 = 13_000.0;

/// Makes the escape Leap away from the ship that a drill broke off from before it casts, raider or player alike, while
/// that ship is within [`LEFT_CASTS_FROM_M`].
pub fn leap_from_left(world: &mut WorldState, snapshot: &SafetySnapshot, limits: &SafetyLimits) {
    let left = snapshot.aggressors.iter().find(|ship| limits.is_left(ship));
    if left.is_some_and(|ship| ship.distance_m <= LEFT_CASTS_FROM_M) {
        world.threats.leap_first = true;
    }
}

/// Marks the nearest player to leave behind as hostile when the ship has to leave, which opens the safety
/// chain and makes the escape Leap away from a laser before anything else, or else [marks the raiders](mark_raid).
pub fn mark_group_fire(client: &mut impl GhostClient, world: &mut WorldState, snapshot: &SafetySnapshot) {
    let danger = snapshot.danger.as_ref().filter(|danger| danger.must_leave());
    let nearest = danger.and_then(|danger| danger.to_leave().next()).map(|player| &player.ball_id);
    if danger.is_some() || !snapshot.stronger.is_empty() {
        let nearest = nearest.or(snapshot.stronger.first().map(|ship| &ship.ball_id));
        let nearest = world.nearby_players.iter().find(|p| Some(&p.ball_id) == nearest);
        world.threats.known_hostile_pos = nearest.map(|p| p.pos);
        world.threats.known_hostile_evade = true;
        world.threats.leap_first |= danger.is_some();
    }
    mark_raid(client, world, snapshot);
}

/// Whether it is as warm outside as in a sun that is too weak to heat a ship much. Not when nobody knows how warm it is.
pub fn is_mild_sunlight(external_k: f64, sunlit_k: f64) -> bool {
    // The game says 295 K inside a station and after a jump/landing until the ship moves or casts.
    is_sunlight(external_k)
        && external_k < sunlit_k
        && !ghost_world::thermal::is_post_landing_sentinel_temp(external_k)
}

/// Opens the safety chain when the ship has to leave raiders behind, and no player. Unless a player attacks, the escape
/// goes by what these raiders could do, whether they attack already or not.
pub fn mark_raid(client: &mut impl GhostClient, world: &mut WorldState, snapshot: &SafetySnapshot) {
    let threats = &mut world.threats;
    let raid = snapshot.raid.as_ref().filter(|raid| !(threats.known_hostile_evade || raid.raiders.is_empty()));
    let Some(raid) = raid else { return };
    threats.known_hostile_evade = raid.must_leave();
    let cannot_check_hits = !snapshot.all_players.is_empty() && hits_told(client).is_none();
    threats.npc_fire_only = !cannot_check_hits
        && snapshot.aggressors.iter().all(|who| who.npc)
        && !was_hit_by_another(client, snapshot, None);
    if threats.npc_fire_only {
        (threats.leap_first, threats.known_hostile_pos) = (raid.leap_first, raid.middle());
    }
}

/// Whether a ship stays in its shade among others that it would leave, because every way out through the
/// sunlight would kill it. An attack drives it out all the same.
pub fn stays_in_shade(chain: &ChainState, snapshot: &SafetySnapshot, limits: &SafetyLimits) -> bool {
    let ChainState::Open { contact: SafetyContact::Company, plan: Some(plan), .. } = chain else {
        return false;
    };
    plan.outcome.is_hold && snapshot.is_shaded(limits.sunlit_k)
}

/// Constructs a `SafetySnapshot` from raw Ghost Protocol command replies.
pub fn snapshot_from_values(
    ship: &Value,
    temp: &Value,
    shell: &Value,
    vitals: &Value,
    ships: &Value,
    limits: &SafetyLimits,
) -> SafetySnapshot {
    let ship_ball_id = ship["ball_id"]
        .as_str()
        .map(str::to_owned)
        .or_else(|| ship["ball_id"].as_u64().map(|n| n.to_string()));
    let self_char_id = limits.self_character_id;
    let self_char_id =
        self_char_id.or_else(|| character_id(&ship["character_id"]).or_else(|| character_id(&ship["owner_id"])));

    let mut nearby_players = Vec::new();
    let mut all_players = Vec::new();
    let mut aggressors = Vec::new();

    for entry in ships["ships"].as_array().into_iter().flatten() {
        let mut summary = NearbyShipSummary::read(entry);
        if !summary.ball_id.is_empty() && Some(&summary.ball_id) == ship_ball_id.as_ref() {
            continue;
        }
        let mut is_aggressive = summary.attacking_me || summary.targeting_me;
        if is_aggressive && limits.is_out_of_reach(&summary) {
            (summary.attacking_me, summary.targeting_me, summary.attacks_from_afar) = (false, false, true);
            is_aggressive = false;
        }
        if is_aggressive && !limits.is_partner(&summary) {
            aggressors.push(summary.clone());
        }
        if is_flown_by_another(entry, self_char_id) || is_aggressive && !summary.npc {
            all_players.push(summary.clone());
            if summary.distance_m <= limits.player_clearance_m {
                nearby_players.push(summary);
            }
        }
    }

    nearby_players.sort_by(|a, b| a.distance_m.total_cmp(&b.distance_m));
    all_players.sort_by(|a, b| a.distance_m.total_cmp(&b.distance_m));
    aggressors.sort_by(|a, b| a.distance_m.total_cmp(&b.distance_m));
    let hull_hp = vitals["hull_hp"].as_f64().unwrap_or(0.0);
    let hull_damage = vitals["hull_damage"].as_f64().unwrap_or(0.0);
    let mut npcs: Vec<_> = npcs_in(ships).collect();
    npcs.sort_by(|a, b| a.distance_m.total_cmp(&b.distance_m));

    let effect_entry = |needle: &str| -> Option<&Value> {
        shell["effects"].as_array()?.iter().find(|e| {
            e["key"]
                .as_str()
                .is_some_and(|k| k.eq_ignore_ascii_case(needle))
                || e["name"]
                    .as_str()
                    .is_some_and(|n| n.eq_ignore_ascii_case(needle))
        })
    };
    let heat_eff = effect_entry("heat");
    let strain_eff = effect_entry("temporal_drift").or_else(|| effect_entry("strain"));
    // Live Stillness reports Corruption under key `"feralization"` (name `"Corruption"`).
    let corr_eff = effect_entry("feralization").or_else(|| effect_entry("corruption"));

    let mut snap = SafetySnapshot {
        in_space: ship["in_space"].as_bool().unwrap_or(false),
        ship_ball_id,
        ship_name: ship["ship_name"].as_str().unwrap_or("").to_owned(),
        ship_type: ship["type_name"].as_str().unwrap_or("").to_owned(),
        solar_system_id: ship["solar_system_id"].as_u64().unwrap_or(0),
        position: parse_vec3(&ship["position"]),
        velocity: parse_vec3(&ship["velocity"]).unwrap_or_default(),
        speed: ship["speed"].as_f64().unwrap_or(0.0),
        max_speed: ship["max_speed"].as_f64(),
        ship_radius_m: ship["radius"].as_f64().filter(|&r| r.is_finite() && r > 0.0),
        sublight_max_mps: ship["max_speed"].as_f64().filter(|&v| v.is_finite() && v > 5.0 && v < 500.0),
        tau_s: None,
        throttle: ship["speed_fraction"].as_f64(),
        external_k: temp["external"].as_f64().unwrap_or(0.0),
        internal_k: temp["internal"].as_f64().unwrap_or(0.0),
        overheat_at_k: temp["overheat_at"].as_f64().unwrap_or(500.0),
        shell_points: shell["shell_points"].as_f64().unwrap_or(0.0),
        shell_points_cap: shell["shell_points_cap"].as_f64().unwrap_or(100.0),
        heat_grace: heat_eff
            .and_then(|e| e["grace"].as_f64())
            .or_else(|| shell["heat_grace"].as_f64())
            .or_else(|| shell["heat"]["grace"].as_f64())
            .unwrap_or(0.0),
        heat_armed: heat_eff
            .and_then(|e| e["armed"].as_bool())
            .or_else(|| shell["heat_armed"].as_bool())
            .or_else(|| shell["heat"]["armed"].as_bool())
            .unwrap_or(true),
        heat_triggered: heat_eff
            .and_then(|e| e["triggered"].as_bool())
            .or_else(|| shell["heat_triggered"].as_bool())
            .or_else(|| shell["heat"]["triggered"].as_bool())
            .unwrap_or(false),
        heat_immune: heat_eff
            .and_then(|e| e["immune"].as_bool())
            .or_else(|| shell["heat_immune"].as_bool())
            .or_else(|| shell["heat"]["immune"].as_bool())
            .unwrap_or(false),
        strain_grace: strain_eff
            .and_then(|e| e["grace"].as_f64())
            .or_else(|| shell["strain_grace"].as_f64())
            .or_else(|| shell["strain"]["grace"].as_f64())
            .unwrap_or(0.0),
        strain_armed: strain_eff
            .and_then(|e| e["armed"].as_bool())
            .or_else(|| shell["strain_armed"].as_bool())
            .unwrap_or(false),
        strain_triggered: strain_eff
            .and_then(|e| e["triggered"].as_bool())
            .or_else(|| shell["strain_triggered"].as_bool())
            .or_else(|| shell["strain"]["triggered"].as_bool())
            .unwrap_or(false),
        corruption_grace: corr_eff
            .and_then(|e| e["grace"].as_f64())
            .or_else(|| shell["corruption_grace"].as_f64())
            .or_else(|| shell["corruption"]["grace"].as_f64())
            .unwrap_or(0.0),
        corruption_armed: corr_eff
            .and_then(|e| e["armed"].as_bool())
            .or_else(|| shell["corruption_armed"].as_bool())
            .unwrap_or(false),
        corruption_triggered: corr_eff
            .and_then(|e| e["triggered"].as_bool())
            .or_else(|| shell["corruption_triggered"].as_bool())
            .or_else(|| shell["corruption"]["triggered"].as_bool())
            .unwrap_or(false),
        corruption_immune: corr_eff
            .and_then(|e| e["immune"].as_bool())
            .or_else(|| shell["corruption_immune"].as_bool())
            .or_else(|| shell["corruption"]["immune"].as_bool())
            .unwrap_or(false),
        hull_hp,
        hull_damage,
        capacitor: vitals["capacitor"].as_f64().unwrap_or(0.0),
        capacitor_capacity: vitals["capacitor_capacity"].as_f64().unwrap_or(0.0),
        power_output: vitals["power_output"].as_f64().filter(|v| v.is_finite() && *v >= 0.0),
        power_load: vitals["power_load"].as_f64().filter(|v| v.is_finite() && *v >= 0.0),
        fuel_burn_per_minute: vitals["fuel_burn_per_minute"]
            .as_f64()
            .filter(|v| v.is_finite() && *v >= 0.0),
        warp_burn_per_second: vitals["warp_burn_per_second"]
            .as_f64()
            .filter(|v| v.is_finite() && *v >= 0.0),
        thermal_model: None,
        fuel: tank_fuel_kg(vitals),
        fuel_capacity: tank_fuel_capacity_kg(vitals),
        fuel_missing_tank: missing_whole_tank(vitals),
        c_fuel_bay_kg: crate::fuel::bay_fuel_by_family(vitals).0,
        d_fuel_bay_kg: crate::fuel::bay_fuel_by_family(vitals).1,
        fuel_by_tank: crate::fuel::fuel_by_tank(vitals),
        leap_out_mps: None,
        since_landing_s: None,
        danger: None,
        stronger: Vec::new(),
        can_power_up: false,
        stranded: false,
        nearby_players,
        all_players,
        friends: Vec::new(),
        npcs,
        raid: None,
        raiders_are_dangerous: false,
        stands_raiders: limits.stands_raiders,
        hit_by_another: false,
        aggressors,
        left_only: false,
    };
    snap.judge_raiders(limits);
    snap
}

impl NearbyShipSummary {
    /// The ship as the geometry wants it.
    pub fn at(&self, pos: [f64; 3]) -> NearbyPlayer {
        let (ball_id, name) = (self.ball_id.clone(), self.label().to_owned());
        NearbyPlayer { ball_id, name, pos, radius_m: 30.0, speed_mps: self.speed_mps }
    }

    /// The pilot's name, or else the kind of ship.
    pub fn label(&self) -> &str {
        if !self.name.is_empty() {
            &self.name
        } else if !self.type_name.is_empty() {
            &self.type_name
        } else {
            "unknown ship"
        }
    }
}

/// Evaluates one observed player ship by distance against `limits` (tiered `avoid_pilots` /
/// `pilot_profiles` plus `parked_ok` gate/traffic tolerance), returning `Some(reason)` when the ship
/// must refuse or abort flight, or `None` when the contact is watch-only.
pub fn player_refusal_reason(
    player: &NearbyShipSummary,
    limits: &SafetyLimits,
) -> Option<String> {
    let label = player.label();

    if player.attacking_me || player.targeting_me {
        return Some(format!(
            "player ship \"{label}\" ({:.1} km) is attacking/targeting your ship",
            player.distance_m / 1000.0
        ));
    }

    if is_resting_unarmed(player, limits) {
        return None;
    }

    if !limits.avoid_pilots.is_empty() || !limits.pilot_profiles.is_empty() {
        let ov = LocalOverlay {
            avoid_pilots: limits.avoid_pilots.clone(),
            pilot_profiles: limits.pilot_profiles.clone(),
            ..LocalOverlay::default()
        };
        let moving = player.speed_mps >= CRAFT_PARKED_SPEED_MPS;
        match ov.evaluate_pilot_threat(player, moving) {
            PilotThreatAction::Evade { reason, .. } => return Some(reason),
            PilotThreatAction::Watch { .. } => {
                if player.distance_m <= PARKED_OK_CLOSE_FLOOR_M
                    && limits.parked_ok_limit.is_none()
                {
                    return Some(format!(
                        "player ship \"{label}\" is {:.1} km away (within {:.0} km close-range floor)",
                        player.distance_m / 1000.0,
                        PARKED_OK_CLOSE_FLOOR_M / 1000.0
                    ));
                }
                return None;
            }
            PilotThreatAction::Ignore => {}
        }
    }

    if player.distance_m > limits.player_clearance_m {
        return None;
    }

    if limits.parked_ok {
        let parked = player.speed_mps < CRAFT_PARKED_SPEED_MPS;
        if parked
            && (player.distance_m > PARKED_OK_CLOSE_FLOOR_M || limits.parked_ok_limit.is_some())
        {
            return None;
        }
    }

    Some(format!(
        "player ship \"{label}\" is {:.1} km away (clearance {:.0} km)",
        player.distance_m / 1000.0,
        limits.player_clearance_m / 1000.0
    ))
}

/// Why the ship must leave or stay away from the players around it: some are [stronger](SafetySnapshot::stronger), its
/// [`SafetySnapshot::danger`] says so, or their distance where that does not decide. A `stranded` ship cannot.
pub fn company_refusals(snapshot: &SafetySnapshot, limits: &SafetyLimits) -> Vec<String> {
    if snapshot.stranded {
        return Vec::new();
    }
    let mut reasons: Vec<String> = snapshot.stronger.iter().map(Stronger::reason).collect();
    if let Some(danger) = &snapshot.danger {
        reasons.extend(danger.must_leave().then(|| danger.reason()));
        return reasons;
    }
    // During an active fight, a non-attacking newcomer does not pull the ship off its target by passive
    // clearance distance alone when the Leap model is briefly unavailable; only a probable loss (`stronger`)
    // or an actual attacker (`aggressors`) does.
    if limits.in_fight && !limits.keep_distance {
        return reasons;
    }
    let players = if snapshot.all_players.is_empty() {
        &snapshot.nearby_players
    } else {
        &snapshot.all_players
    };
    if let Some(limit) = limits.parked_ok_limit {
        let within_clearance = players
            .iter()
            .filter(|p| {
                !p.is_shielded_non_aggressor()
                    && !is_resting_unarmed(p, limits)
                    && !is_parked_harmless_by_duel(p, snapshot.hull_hp, limits)
                    && p.distance_m <= limits.player_clearance_m
            })
            .count();
        if within_clearance > limit {
            reasons.push(format!(
                "{within_clearance} player ships within {:.0} km (exceeds parked_ok={limit})",
                limits.player_clearance_m / 1000.0
            ));
        }
    }
    for player in players.iter().filter(|p| {
        !p.is_shielded_non_aggressor()
            && !is_resting_unarmed(p, limits)
            && !is_parked_harmless_by_duel(p, snapshot.hull_hp, limits)
            && !(limits.beside_parked && is_quiet_parked(p))
    }) {
        if let Some(reason) = player_refusal_reason(player, limits) {
            reasons.push(reason);
        }
    }
    let threatened = players.iter().any(|p| p.attacking_me || p.targeting_me);
    if reasons.len() > snapshot.stronger.len() && !threatened && !limits.keep_distance {
        reasons.push("the Leap is not ready to get the ship away, so distance decides".into());
    }
    reasons
}

/// Evaluates whether it is safe to start a mission.
pub fn evaluate_preflight(snapshot: &SafetySnapshot, limits: &SafetyLimits) -> SafetyVerdict {
    let mut reasons = Vec::new();
    if !snapshot.in_space {
        reasons.push("ship is not in space".into());
    }
    reasons.extend(company_refusals(snapshot, limits));
    reasons.extend(snapshot.raid.as_ref().filter(|raid| raid.must_leave()).map(Raid::reason));
    for agg in &snapshot.aggressors {
        let action = if agg.attacking_me {
            "attacking"
        } else {
            "targeting"
        };
        let label = agg.label();
        reasons.push(format!(
            "{label} ({:.1} km) is {action} your ship",
            agg.distance_m / 1000.0
        ));
    }
    if snapshot.shell_points > limits.max_shell_injuries {
        reasons.push(format!(
            "shell injuries {:.1} exceed limit {:.1}",
            snapshot.shell_points, limits.max_shell_injuries
        ));
    }
    if reasons.is_empty() {
        SafetyVerdict::Safe
    } else {
        SafetyVerdict::Refuse(reasons)
    }
}

/// How long nobody may have hit the ship for the fight to be over. Between two hits of one fight there
/// were up to 34 s, and between two fights more than 1,000 s.
const FIGHT_OVER: Duration = Duration::from_secs(60);

/// Tells when a fight is over from which no cast took the ship away.
#[derive(Debug, Default)]
pub struct Fight {
    /// When the ship was last hit, locked or attacked.
    last: Option<Duration>,
    /// Its hull damage at the last look.
    damage: Option<f64>,
}

impl Fight {
    /// Whether the ship is at rest, and `may_rest` where it is, and nobody has attacked it for `FIGHT_OVER`.
    /// `struck` tells of a hit or a lock since the last look, and `now` is the time of this one.
    pub fn is_over(&mut self, now: Duration, struck: bool, snap: &SafetySnapshot, may_rest: bool) -> bool {
        let last = self.damage.replace(snap.hull_damage);
        let more = last.is_some_and(|last| snap.hull_damage > last + 0.5);
        if struck || more || (!snap.aggressors.is_empty() && !snap.left_only) {
            self.last = Some(now);
        } else if snap.left_only {
            self.last.get_or_insert(now);
        }
        let rests = snap.speed < CRAFT_PARKED_SPEED_MPS && may_rest;
        rests && self.last.take_if(|last| now.saturating_sub(*last) >= FIGHT_OVER).is_some()
    }
}

/// The hull damage that is no new hit: what the ship had when the pilot came aboard, or when it last `got_away` from
/// whoever hit it. A repair takes as much off this as off the damage, because the hits from before it still count. `seen`
/// keeps this and the damage at the last look.
pub fn hull_base(seen: &mut Option<(f64, f64)>, damage: f64, got_away: bool) -> f64 {
    let base = seen.filter(|_| !got_away).map_or(damage, |(base, last)| base - (last - damage).max(0.0));
    seen.insert((base, damage)).0
}


pub fn count_salves_from_value(cargo: &Value) -> u64 {
    cargo["items"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|i| {
            i["type_name"]
                .as_str()
                .is_some_and(|n| n.eq_ignore_ascii_case("Thermal Salve"))
        })
        .map(|i| i["quantity"].as_f64().unwrap_or(0.0).max(0.0) as u64)
        .sum()
}

/// One ship currently holding up a mission step (shield drop or long machine order).
#[derive(Debug, Clone)]
pub struct HoldBlocker {
    pub ball_id: String,
    pub name: String,
    pub distance_m: f64,
    pub position: Option<ghost_world::shapes::Vec3>,
    pub speed_mps: f64,
    pub death_chance: f64,
    pub max_death_chance: f64,
}

pub fn danger_meanwhile_detail(
    players: &[NearbyShipSummary],
    snap: &SafetySnapshot,
    limits: &SafetyLimits,
    busy_s: f64,
) -> Option<(String, Vec<HoldBlocker>)> {
    let now = snap.danger.as_ref()?;
    let danger = Exposure::with_odds(
        players,
        &limits.arms,
        now.hull_left,
        now.leap_out_mps,
        busy_s,
        snap.dodge_profile(),
        |p| player_open_fire_chance(p, limits, snap.hull_hp),
    )
    .with_max_death_chance(limits.max_death_chance);
    if !danger.must_leave() {
        return None;
    }
    let blockers = danger
        .attackers
        .iter()
        .map(|att| {
            let ship = players.iter().find(|p| p.ball_id == att.ball_id);
            HoldBlocker {
                ball_id: att.ball_id.clone(),
                name: att.name.clone(),
                distance_m: att.distance_m,
                position: ship.and_then(|s| s.position),
                speed_mps: ship.map_or(0.0, |s| s.speed_mps),
                death_chance: danger.death_chance,
                max_death_chance: danger.max_death_chance,
            }
        })
        .collect();
    let why = format!("the ship could not leave for {busy_s:.1} s, and {}", danger.reason());
    Some((why, blockers))
}

#[cfg(test)]
mod certify_cast_context_tests {
    use super::*;
    use ghost_world::safety_filter::SafetyDecision;

    #[test]
    fn certify_cast_with_context_uses_atlas_shades_and_fitted_leap_speed() {
        let snap = snapshot_from_values(
            &json!({"in_space": true, "solar_system_id": 999, "position": [0.0, 0.0, 0.0], "speed": 0.0, "max_speed": 78.0}),
            &json!({"external": 73.0, "internal": 158.0, "overheat_at": 500.0}),
            &json!({"shell_points": 0.0, "shell_points_cap": 100.0}),
            &json!({"hull_hp": 2100.0, "hull_damage": 0.0, "capacitor": 260.0, "capacitor_capacity": 260.0, "fuel": 1200.0}),
            &json!({"ships": []}),
            &SafetyLimits::default(),
        );
        let target = [1.0e10, 0.0, 0.0];
        let mut atlas = ghost_world::Atlas::default();
        let shade = |x: f64| ghost_world::AtlasShade {
            point: [x, 0.0, 0.0],
            occluder_ball_id: String::new(),
            occluder_type_name: String::new(),
            external_k: 2.7,
            verified_ms: 1_000,
            notes: String::new(),
        };
        let sys = atlas.system_mut(999);
        sys.record_verified_shade(shade(1.0e10 + 1_000.0));
        // Nearby shade within 500 m of first shade should not mask the distinct second shade.
        sys.shades.push(shade(1.0e10 + 1_100.0));
        sys.record_verified_shade(shade(1.0e10 + 19_000.0));

        // With 260 MJ cap and 500 km spread: without atlas cover + at 2,078 m/s default Leap,
        // 700 km escape drains ~673 MJ > 260 MJ and fails cap shortfall. With atlas cover (19 km)
        // and fitted 6,500 m/s Twin Boosters, 519 km escape drains ~160 MJ and certifies Allow.
        let blind = snap.certify_cast(Some(target), 500_000.0, 681.0, true, 20, &[]);
        assert!(
            !matches!(blind, SafetyDecision::Allow { .. }),
            "blind 2,078 m/s cast on 260 MJ cap should fail cap shortfall: {blind:?}"
        );
        let contextual = snap.certify_cast_with_context(
            Some(target),
            500_000.0,
            681.0,
            true,
            20,
            &[],
            Some(&atlas),
            Some(6_500.0),
        );
        assert!(
            matches!(contextual, SafetyDecision::Allow { .. }),
            "contextual cast with atlas shades and 6,500 m/s Twin Boosters must Allow: {contextual:?}"
        );

        // Distant atlas shades (> 200 km from landing target) must fall back to the 200 km blind
        // estimate rather than demanding a 10,000,000 km or inter-system escape Leap:
        // (1) only start shade known, (2) one shade at target + one at start, (3) inter-system target 3e16 m.
        let full_cap_snap = snapshot_from_values(
            &json!({"in_space": true, "solar_system_id": 999, "position": [0.0, 0.0, 0.0], "speed": 0.0, "max_speed": 78.0}),
            &json!({"external": 2.7, "internal": 60.0, "overheat_at": 500.0}),
            &json!({"shell_points": 0.0, "shell_points_cap": 100.0}),
            &json!({"hull_hp": 2100.0, "hull_damage": 0.0, "capacitor": 745.0, "capacitor_capacity": 745.0, "fuel": 1200.0}),
            &json!({"ships": []}),
            &SafetyLimits::default(),
        );
        for (label, places, dest_x) in [
            ("only_start_shade", vec![0.0], 1.0e10),
            ("one_at_target_one_at_start", vec![0.0, 1.0e10 + 1_000.0], 1.0e10),
            ("inter_system_3e16", vec![1.0e10 + 1_000.0, 1.0e10 + 19_000.0], 3.0e16),
        ] {
            let mut distant_atlas = ghost_world::Atlas::default();
            let dsys = distant_atlas.system_mut(999);
            for x in places {
                dsys.record_verified_shade(shade(x));
            }
            for salves in [5u32, 31] {
                let dec = full_cap_snap.certify_cast_with_context(
                    Some([dest_x, 0.0, 0.0]),
                    20_000.0,
                    681.0,
                    true,
                    salves,
                    &[],
                    Some(&distant_atlas),
                    Some(6_500.0),
                );
                assert!(
                    matches!(dec, SafetyDecision::Allow { .. }),
                    "{label} ({salves} salves) must Allow instead of routing to distant atlas shade: {dec:?}"
                );
            }
        }
    }

    #[test]
    fn atlas_cast_cover_distances_uses_nearest_shade_beyond_200km_within_field() {
        let target = [1.0e10, 0.0, 0.0];
        let shade = |dy: f64| ghost_world::AtlasShade {
            point: [target[0], dy, 0.0],
            occluder_ball_id: String::new(),
            occluder_type_name: String::new(),
            external_k: 2.7,
            verified_ms: 1_000,
            notes: String::new(),
        };

        // 1. No known shade -> (None, None), keeping the 200 km blind assumption.
        let empty = ghost_world::Atlas::default();
        assert_eq!(atlas_cast_cover_distances(Some(&empty), 999, target), (None, None));

        // 2. Nearest known shade at 420 km (beyond 200 km, within 2,000 km field) -> 420 km.
        let mut far = ghost_world::Atlas::default();
        far.system_mut(999).shades.push(shade(420_000.0));
        far.system_mut(999).shades.push(shade(680_000.0));
        assert_eq!(
            atlas_cast_cover_distances(Some(&far), 999, target),
            (None, Some(420_000.0))
        );

        // The forecast covers 420 km and the spread: as much as a blind landing with 220 km more spread.
        let certify = |atlas, spread_m, dest_k, fuel_kg: f64| {
            let snap = snapshot_from_values(
                &json!({"in_space": true, "solar_system_id": 999, "position": [0.0, 0.0, 0.0], "speed": 0.0, "max_speed": 78.0}),
                &json!({"external": 2.7, "internal": 20.0, "overheat_at": 500.0}),
                &json!({"shell_points": 0.0, "shell_points_cap": 100.0}),
                &json!({"hull_hp": 2100.0, "hull_damage": 0.0, "capacitor": 8000.0, "capacitor_capacity": 8000.0, "fuel": fuel_kg}),
                &json!({"ships": []}),
                &SafetyLimits::default(),
            );
            let limit = f64::INFINITY;
            snap.certify_cast_with_budget(Some(target), spread_m, dest_k, true, 0, &[], Some(atlas), Some(2_110.0), None, limit)
        };
        let forecast = |atlas, spread_m| certify(atlas, spread_m, 760.0, 1200.0).1;
        assert_eq!(forecast(&far, 40_000.0), forecast(&empty, 260_000.0));
        let (known, blind) = (forecast(&far, 40_000.0), forecast(&empty, 40_000.0));
        assert!(known.new_shell_injuries > blind.new_shell_injuries + 15.0, "{known:?} {blind:?}");

        // A shade that far is no way out by itself: without fuel for a cast out the landing is refused.
        let allowed = |atlas, fuel_kg| matches!(certify(atlas, 40_000.0, 585.0, fuel_kg).0, SafetyDecision::Allow { .. });
        assert!(allowed(&far, 1200.0));
        assert!(!allowed(&far, 150.0) && !allowed(&empty, 150.0));

        // 3. Single local shade at 50 km still uses 200 km blind fallback as second cover;
        //    two local shades within 200 km use both.
        let mut local = ghost_world::Atlas::default();
        local.system_mut(999).shades.push(shade(50_000.0));
        assert_eq!(
            atlas_cast_cover_distances(Some(&local), 999, target),
            (Some(50_000.0), Some(200_000.0))
        );
        assert!(allowed(&local, 150.0));
        local.system_mut(999).shades.push(shade(120_000.0));
        assert_eq!(
            atlas_cast_cover_distances(Some(&local), 999, target),
            (Some(50_000.0), Some(120_000.0))
        );
    }

    #[tokio::test]
    async fn resolve_cast_leap_speed_uses_calibrated_or_stats_speed_over_one_booster_heuristic() {
        let snap = snapshot_from_values(
            &json!({"in_space": true, "ball_id": "ship-10kt", "solar_system_id": 999, "position": [0.0, 0.0, 0.0], "speed": 0.0, "max_speed": 77.7}),
            &json!({"external": 2.7, "internal": 60.0, "overheat_at": 500.0}),
            &json!({"shell_points": 0.0, "shell_points_cap": 100.0}),
            &json!({"hull_hp": 5000.0, "hull_damage": 0.0, "capacitor": 497.0, "capacitor_capacity": 497.0, "fuel": 1200.0}),
            &json!({"ships": []}),
            &SafetyLimits::default(),
        );
        let one_booster_mods = json!({
            "modules": [
                {"module_id": 102, "type_name": "Leap", "online": true},
                {"module_id": 103, "type_name": "Leap Booster", "online": true},
                {"module_id": 107, "type_name": "Torchlighter", "online": true},
                {"module_id": 108, "type_name": "Cast Torch", "online": true}
            ]
        });
        let stats_2078 = json!({
            "sections": [{
                "name": "Propulsion",
                "stats": [
                    {"label": "Mass", "value": 10_000_000.0},
                    {"label": "Inertia Modifier", "value": 2.1},
                    {"label": "Maximum Velocity", "value": 77.7},
                    {"label": "Leap Speed", "value": 2_078.0}
                ]
            }]
        });

        // 1. Without stats or calibrated Leap speed, 1 plain booster falls back to 1,000 m/s
        //    and fails blind-arrival cap certification on a 200 km spread hot cast (400 km > 497 MJ).
        let mut heuristic_client = gmind_client::MockClient::new();
        heuristic_client.set_default("list_modules", one_booster_mods.clone());
        let h_mps = resolve_cast_leap_speed_mps(&mut heuristic_client, &snap).await;
        assert_eq!(h_mps, Some(1_000.0));
        let (h_dec, _) = snap.certify_cast_with_budget(
            Some([1.0e10, 0.0, 0.0]),
            200_000.0,
            600.0,
            true,
            20,
            &[],
            None,
            h_mps,
            Some(165.0),
            0.0,
        );
        assert!(
            !matches!(h_dec, SafetyDecision::Allow { .. }),
            "1,000 m/s heuristic must fail 400 km blind arrival on 497 MJ cap: {h_dec:?}"
        );

        // 2. With get_ship_stats reporting 2,078 m/s on the 10 kt hull, resolve_cast_leap_speed_mps
        //    returns 2,078 m/s and certify_cast_with_budget Allows the same 200 km spread cast.
        let mut stats_client = gmind_client::MockClient::new();
        stats_client.set_default("list_modules", one_booster_mods.clone());
        stats_client.set_default("get_ship_stats", stats_2078);
        let s_mps = resolve_cast_leap_speed_mps(&mut stats_client, &snap).await;
        assert_eq!(s_mps, Some(2_078.0));
        let (s_dec, _) = snap.certify_cast_with_budget(
            Some([1.0e10, 0.0, 0.0]),
            200_000.0,
            600.0,
            true,
            20,
            &[],
            None,
            s_mps,
            Some(165.0),
            0.0,
        );
        assert!(
            matches!(s_dec, SafetyDecision::Allow { .. }),
            "2,078 m/s stats Leap speed must Allow 400 km blind arrival on 497 MJ cap: {s_dec:?}"
        );

        // 3. With calibrated Kept.leap = 2,078 m/s on the same ship_ball_id, resolve_cast_leap_speed_mps
        //    returns 2,078 m/s directly with zero extra RPCs.
        struct KeptMock {
            inner: gmind_client::MockClient,
            kept: gmind_client::Kept,
        }
        impl gmind_client::GhostClient for KeptMock {
            type Beside = gmind_client::MockClient;
            async fn call(&mut self, command: &str, arguments: Value) -> Result<Value> {
                self.inner.call(command, arguments).await
            }
            async fn beside(&self) -> Result<Self::Beside> {
                self.inner.beside().await
            }
            fn kept(&mut self) -> Option<gmind_client::KeptGuard<'_>> {
                Some(gmind_client::KeptGuard::Borrowed(&mut self.kept))
            }
            fn since_landing(&self) -> Option<std::time::Duration> {
                None
            }
            fn holds_lease(&self) -> bool {
                self.inner.holds_lease()
            }
            async fn try_claim(&mut self, holder: &str, ttl: u32) -> Result<Value> {
                self.inner.try_claim(holder, ttl).await
            }
            async fn release(&mut self) -> Result<()> {
                self.inner.release().await
            }
            async fn wait_event(
                &mut self,
                names: &[&str],
                timeout: std::time::Duration,
            ) -> Result<Option<Value>> {
                self.inner.wait_event(names, timeout).await
            }
            fn recent_events(
                &self,
                name: &str,
                within: std::time::Duration,
            ) -> Option<Vec<Value>> {
                self.inner.recent_events(name, within)
            }
            fn set_harmless(&self, ids: std::collections::HashSet<String>) {
                self.inner.set_harmless(ids)
            }
            fn is_in_front(&self) -> Option<bool> {
                self.inner.is_in_front()
            }
        }
        let mut cal_inner = gmind_client::MockClient::new();
        cal_inner.set_default("list_modules", one_booster_mods);
        let mut cal_client = KeptMock {
            inner: cal_inner,
            kept: gmind_client::Kept {
                leap: Some(("ship-10kt".to_owned(), 2_078.0)),
                ..gmind_client::Kept::default()
            },
        };
        let c_mps = resolve_cast_leap_speed_mps(&mut cal_client, &snap).await;
        assert_eq!(c_mps, Some(2_078.0));
        assert!(
            cal_client.inner.history().is_empty(),
            "calibrated Kept.leap must resolve with zero RPCs: {:?}",
            cal_client.inner.history()
        );
    }
}

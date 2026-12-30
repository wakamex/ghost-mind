//! Preflight, in-flight safety gate, and live `ghost-world` backup planner.
//!
//! Converts live ship telemetry (plus live sun, occluder, and cargo state) into
//! `ghost_world::WorldState`, checks preflight and in-flight safety invariants, certifies actions
//! with `ghost_world::safety_filter`, and selects `BackupPlan` escape trajectories when preempted.

use crate::daemon::is_incoming_combat_hit;
use crate::duel::DuelPolicy;
use crate::exec::repair::repaired_in_s;
use crate::exec::shell::{just_inoculated, just_salved};
use crate::friends::{Partner, know_tribe, set_friends_apart};
use crate::fuel::{missing_whole_tank, tank_fuel_capacity_kg, tank_fuel_kg};
use crate::group_fire::{self, Arms, Company, Exposure, Stronger};
use crate::overlay::{AvoidZone, LocalOverlay, PilotProfile, PilotThreatAction};
use crate::raid::{self, Raid, Target};
use crate::resolve::{add, norm, normalize, object_ball_id, parse_vec3, place_told, scale, shades_behind, sub};
use crate::shields::{ShieldFeed, TargetShieldReading};
use crate::sightings::Sightings;
use anyhow::{Context, Result};
use ghost_world::cast::ESCAPE_LEAP_MIN_CAP_MJ;
use ghost_world::leap::LeapShipParams;
use ghost_world::safety_filter::{
    BEAM_FIRE_PLAYER_MASK_M, BackupPlan, ChainState, LiveOccluder, NearbyPlayer, NearbyRaider, ProposedAction,
    SafetyCalibration, SafetyContact, SafetyDecision, ThreatSnapshot, WorldState, check_beam_corridor,
    evaluate_safety_filter,
};
use ghost_world::shadow::ShadowCandidate;
use ghost_world::shapes::parse_id_string;
use ghost_world::thermal::is_sunlight;
use gmind_client::{GameError, GhostClient, KeptReply, MAX_BATCH_CALLS};
use serde::Serialize;
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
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
    /// Maximum tolerated shell injury points before refusing flight.
    pub max_shell_injuries: f64,
    /// External temperature (K) at or above which the ship is treated as sunlit.
    pub sunlit_k: f64,
    /// Margin below `overheat_at` (K) at which sunlit flight aborts and stops.
    pub overheat_margin_k: f64,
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
    /// Whether `ship` is the one that ours spars with.
    pub(crate) fn is_partner(&self, ship: &NearbyShipSummary) -> bool {
        self.spars_with.as_ref() == Some(&ship.ball_id)
    }

    /// Whether `ship` is the one that a drill [broke off from](Self::breaks_off_from).
    pub(crate) fn is_left(&self, ship: &NearbyShipSummary) -> bool {
        !ship.ball_id.is_empty() && self.breaks_off_from.as_deref() == Some(ship.ball_id.as_str())
    }

    /// Whether `ship` is farther away than any weapon reaches. One whose distance the game does not tell may be near.
    pub(crate) fn is_out_of_reach(&self, ship: &NearbyShipSummary) -> bool {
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
            max_shell_injuries: ghost_world::safety_filter::DEFAULT_MAX_SHELL_INJURIES,
            sunlit_k: 300.0,
            overheat_margin_k: ghost_world::thermal::DEFAULT_THERMAL_SAFETY_MARGIN_K,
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
            spars_with: None,
            breaks_off_from: None,
            pilot_target: None,
            max_death_chance: crate::group_fire::MAX_DEATH_CHANCE,
            in_fight: false,
            beside_parked: false,
            allow_hot_salved_step: false,
        }
    }
}

/// Previous position/distance observation for a ship whose speed is omitted by `list_ships`
/// (build 3871971+), used by `verify_unknown_player_speeds` to distinguish truly parked hulls
/// from moving ships across consecutive samples.
#[derive(Debug, Clone, Copy)]
pub struct ObservedShipSample {
    pub pos: Option<[f64; 3]>,
    pub distance_m: f64,
    pub at: Instant,
}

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
    pub(crate) fn is_shielded_non_aggressor(&self) -> bool {
        !self.attacking_me
            && !self.targeting_me
            && !(self.speed_known && self.speed_mps > 5.0)
            && self
                .target_shield
                .as_ref()
                .is_some_and(|r| r.state.is_raised() && r.power_left_s.is_none_or(|s| s > 0.0))
    }

    /// One entry of a reply to `list_ships`.
    pub(crate) fn read(entry: &Value) -> Self {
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
pub(crate) fn character_id(value: &Value) -> Option<u64> {
    value.as_u64().or_else(|| value.as_str()?.parse().ok())
}

/// The ships of the game in a reply to `list_ships`: raiders, and others that leave ours alone.
pub(crate) fn npcs_in(ships: &Value) -> impl Iterator<Item = NearbyShipSummary> {
    let entries = ships["ships"].as_array().into_iter().flatten();
    entries.filter(|entry| entry["npc"] == true).map(NearbyShipSummary::read)
}

/// What an entry of `list_ships` tells of the ship itself, and not of this moment.
const SHIP_DETAILS: [&str; 7] = ["name", "npc", "owner_id", "owner_name", "pilot_id", "pilot_name", "type_name"];

/// Whether an entry of `list_ships` tells what the ship is. Its details can come late, and drop out while it is still
/// there. The entry then has no type, and `npc: false` and a missing pilot mean nothing.
pub(crate) fn is_told(entry: &Value) -> bool {
    entry["type_name"].as_str().is_some_and(|kind| !kind.trim().is_empty())
}

/// Whether an entry of `list_ships` is a told non-NPC hull that nobody flies (`pilot_id: null`).
pub(crate) fn is_empty_hull(entry: &Value) -> bool {
    entry["npc"] != true && is_told(entry) && entry.get("pilot_id").is_some_and(Value::is_null)
}

/// Why fire-back must hold its fire on `target`, by raw `list_ships` entries: a live member of
/// our tribe from `list_tribe_members`, a pilot on `never_attack`, an empty hull that nobody
/// flies, or a ship whose pilot's number is not told (or absent) while tribe or `never_attack`
/// protection holds anybody.
pub(crate) fn fire_back_refusal(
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
pub(crate) fn is_flown_by_another(entry: &Value, me: Option<u64>) -> bool {
    let is_empty = is_empty_hull(entry);
    let (pilot_id, owner_id) = (character_id(&entry["pilot_id"]), character_id(&entry["owner_id"]));
    let is_ours = me.is_some() && (pilot_id == me || owner_id == me && pilot_id.is_none());
    entry["npc"] != true && !is_empty && !is_ours
}

/// Fills in what a reply to `list_ships` leaves out of the ships in `known`, and adds those it tells of.
pub(crate) fn recall_ships(ships: &mut Value, known: &mut HashMap<String, Value>) {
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
pub(crate) fn recall(client: &mut impl GhostClient, ships: &mut Value) {
    if let Some(mut kept) = client.kept() {
        recall_ships(ships, &mut kept.ships);
    }
}

/// The ships around, with what the game has told of them so far.
pub(crate) async fn list_ships(client: &mut impl GhostClient) -> Result<Value> {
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
pub(crate) const SHADE_STANDOFF_M: f64 = ghost_world::safety_filter::DEFAULT_ANTI_SUN_STANDOFF_M;
/// Speed below which a ship is still where it was when the game answered the read before.
const PLACE_STANDS_MPS: f64 = 2.0;
/// Speed up to which a ship moves by no more than a few metres from one reply to the next.
const PLACE_HOLDS_MPS: f64 = 100.0;

/// Optional extra replies collected inside the batched 1 Hz live tick RPC (`read_live_tick_batch`)
/// so steady-state ticks make one 10-call batch instead of separate sequential round-trips.
#[derive(Debug, Clone, Default)]
pub struct LiveTickExtras {
    pub dock_status: Option<Value>,
    pub abilities: Option<Value>,
    /// Whether the pilot sits in another ship than at the last look. Nothing remembered of that one, such
    /// as its hull damage, holds for this one.
    pub new_ship: bool,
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
#[derive(Debug, Default, Clone)]
pub struct StaggeredPollCache {
    tick: u64,
    batch_tick: u64,
    ship_item_id: Option<u64>,
    cached_system_id: Option<u64>,
    last_nearby_tick: Option<u64>,
    last_cargo_tick: Option<u64>,
    last_modules_tick: Option<u64>,
    object_event_pending: bool,
    pub(crate) cached_nearby: Option<Value>,
    cached_cargo: Option<Value>,
    cached_suns: Option<Vec<[f64; 3]>>,
    cached_modules: Option<Value>,
    cached_stats: Option<Value>,
    observed_burns: ghost_world::thermal::ShipFuelBurns,
    cached_beam_module_id: Option<Value>,
    cached_dock_status: Option<Value>,
    cached_flight_input: Option<Value>,
    cached_abilities: Option<Value>,
    pub(crate) cached_beam_state: Option<Value>,
    last_speed_mps: f64,
    last_sublight_max_mps: Option<f64>,
    cached_occluders: HashMap<String, CachedOccluder>,
}

impl StaggeredPollCache {
    pub fn new() -> Self {
        Self::default()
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
    pub(crate) fn cached_tau_s(&self) -> Option<f64> {
        let stats = self.cached_stats.as_ref()?;
        let params = LeapShipParams::from_ship_stats_json(stats, 100.0, false, 0)?;
        Some(params.tau_s())
    }

    /// Updates observed per-mode fuel burn rates from a live `get_vitals` reading so engine heat
    /// offsets match the ship's real idle, sublight cruise, Leap, and cast burn rates.
    pub(crate) fn record_vitals_burn(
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
    pub(crate) fn cached_thermal_model(&self, sunlit_external_k: f64) -> ghost_world::thermal::ThermalModel {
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

    #[cfg(test)]
    pub(crate) fn set_test_ship_fit(&mut self, ship_item_id: u64, modules: Value) {
        self.ship_item_id = Some(ship_item_id);
        self.cached_modules = Some(modules);
    }

    /// Returns the last reply to `list_abilities`, until something may have changed it.
    pub(crate) fn cached_abilities(&self) -> Option<&Value> {
        self.cached_abilities.as_ref()
    }

    /// Has the next look read again what the modules can do.
    pub(crate) fn forget_abilities(&mut self) {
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
    pub(crate) fn stacks(&self) -> usize {
        self.cached_cargo.as_ref().and_then(|cargo| cargo["items"].as_array()).map_or(0, Vec::len)
    }

    /// Returns `true` when a `list_cargo` item represents loadable fuel rather than a ship module
    /// (such as `"Fuel Bay"`). Honors explicit `is_fuel` booleans from live `list_cargo` replies,
    /// falling back to known fuel type IDs and non-module `"*fuel*"` names for minimal mocks.
    pub(crate) fn is_cargo_fuel_item(item: &Value) -> bool {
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
                self.cached_nearby = None;
                self.last_nearby_tick = None;
            }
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
    pub(crate) fn forget_surroundings(&mut self) {
        (self.last_nearby_tick, self.last_cargo_tick) = (None, None);
        (self.cached_dock_status, self.cached_abilities) = (None, None);
    }

    /// Has the next look into the hold come soon, after something that has changed what is in it.
    pub(crate) fn forget_hold(&mut self) {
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
        self.tick = self.tick.saturating_add(1);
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

    fn record_nearby(&mut self, value: Value) {
        self.last_nearby_tick = Some(self.tick);
        self.object_event_pending = false;
        self.cached_nearby = Some(value);
    }

    fn record_cargo(&mut self, value: Value) {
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
        self.batch_tick = self.batch_tick.saturating_add(1);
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

        let poll_dock =
            self.cached_dock_status.is_none() || docking_active || t.is_multiple_of(5);
        let poll_flight = self.cached_flight_input.is_none()
            || (flight_active && t.is_multiple_of(2))
            || t % 4 == 1;
        let poll_abilities = self.cached_abilities.is_none() || t % 5 == 2;
        let poll_beam = self.cached_beam_module_id.as_ref().and_then(|mid| {
            let due = self.cached_beam_state.is_none() || beam_firing || t % 4 == 3;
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
    /// while it is held in place, as by its Displacement Shield, or when the odds are for a ship with another hull.
    pub stronger: Vec<Stronger>,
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
    /// What the raiders around the ship could do to it, during an attack and where `SafetyLimits::flee_raiders` asks for
    /// it.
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
    pub(crate) left_only: bool,
}

impl SafetySnapshot {
    /// The ship of `ball_id` in this look, if the game listed it.
    pub(crate) fn listed(&self, ball_id: &str) -> Option<&NearbyShipSummary> {
        let mut ships = self.npcs.iter().chain(&self.all_players).chain(&self.friends).chain(&self.aggressors);
        ships.find(|ship| ship.ball_id == ball_id)
    }

    /// Notes that nothing could get the ship away, so that no company is a reason to leave.
    pub(crate) fn strand(&mut self) {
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

    /// Whether the ship is in sunlight hot enough to push internal temperature past
    /// `overheat_at_k` (or is already overheating / building heat grace) AND has reached the
    /// thermal warning margin (`overheat_at_k - limits.overheat_margin_k`), without active
    /// Thermal Salve heat immunity.
    ///
    /// Sunlight whose active-flight equilibrium (`external_k + flight_offset_k`, 20 K) stays
    /// strictly below `overheat_at_k` (for example 465 K outside vs 500 K overheat) cannot
    /// overheat the hull on its own, so it must not abort travel or trigger an escape cast while
    /// `internal_k < overheat_at_k - 5 K` and `heat_grace == 0`.
    pub fn is_at_sunlit_overheat_margin(&self, limits: &SafetyLimits) -> bool {
        if self.is_shaded(limits.sunlit_k) {
            return false;
        }
        if self.heat_immune && self.internal_k < ghost_world::thermal::MAX_SAFE_LEAP_INTERNAL_K {
            return false;
        }
        let heat_limit = (self.overheat_at_k - limits.overheat_margin_k).max(0.0);
        if self.internal_k < heat_limit {
            return false;
        }
        let flight_offset_k = self
            .thermal_model
            .map_or(ghost_world::thermal::DEFAULT_FLIGHT_HEAT_OFFSET_K, |m| m.flight_offset_k);
        let sun_can_overheat = self.external_k + flight_offset_k >= self.overheat_at_k;
        sun_can_overheat
            || self.internal_k >= self.overheat_at_k - 5.0
            || self.heat_grace > 0.0
            || self.heat_triggered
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
    pub(crate) fn corruption(&self) -> Option<f64> {
        let is_there = self.corruption_armed || self.corruption_triggered || self.corruption_grace > 0.0;
        (is_there && !self.corruption_immune).then_some(self.corruption_grace)
    }

    pub(crate) fn as_target(&self, limits: &SafetyLimits) -> Target {
        Target {
            hull_left: self.hull_hp - self.hull_damage,
            hull: self.hull_hp,
            repaired_in_s: limits.has_repair_unit.then(|| repaired_in_s(self)),
            leap_out_mps: self.leap_out_mps,
            since_landing_s: self.since_landing_s,
            in_mild_sun: self.is_in_mild_sun(limits.sunlit_k),
            corruption: self.corruption(),
            is_immune: self.corruption_immune,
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
    pub(crate) fn harmless(&self, limits: &SafetyLimits) -> HashSet<String> {
        let ships = self.npcs.iter().chain(&self.all_players);
        ships.filter(|ship| self.is_harmless(ship, limits)).map(|ship| ship.ball_id.clone()).collect()
    }

    /// Works out what the raiders around the ship could do to it, and so whether their attacks count, and whether it
    /// stands their hits as well. Returns whether it matters if a Leap could get it away from them.
    pub(crate) fn judge_raiders(&mut self, limits: &SafetyLimits) -> bool {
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
        self.raiders_are_dangerous = raid.is_to_be_avoided() || raid.weapon_overheated;
        let attack = |raider: &&NearbyShipSummary| raider.attacking_me || raider.targeting_me;
        let (vain, counting): (Vec<_>, Vec<_>) =
            self.npcs.iter().filter(attack).cloned().partition(|raider| self.is_harmless(raider, limits));
        let is_shot_at = !counting.is_empty() || vain.iter().any(|raider| !limits.is_out_of_reach(raider));
        self.aggressors.retain(|who| !who.npc);
        self.aggressors.extend(counting);
        self.aggressors.sort_by(|a, b| a.distance_m.total_cmp(&b.distance_m));
        // (the game may list who attacks only seconds after the first hit)
        let is_told = limits.flee_raiders || is_shot_at || !self.aggressors.is_empty() || self.corruption().is_some();
        self.stands_raiders = limits.stands_raiders && !raid.must_leave();
        let are_deadly = raid.is_worth_a_leap();
        self.raid = is_told.then_some(raid);
        are_deadly && (is_told || limits.stands_raiders)
    }

    /// Whether the ship has no speed to fly at, as while its Displacement Shield is up, or without fuel.
    pub(crate) fn cannot_move(&self) -> bool {
        self.max_speed == Some(0.0)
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
            held_still: self.cannot_move(),
        })
    }

    /// Whether the sun shines on the ship and is too weak to heat it much, so that nothing around needs shade.
    pub(crate) fn is_in_mild_sun(&self, sunlit_k: f64) -> bool {
        is_mild_sunlight(self.external_k, sunlit_k)
    }

    /// Projects this live telemetry snapshot (plus optional local overlay avoid zones) into the
    /// shared `ghost_world::WorldState` consumed by `evaluate_safety_filter`.
    pub fn to_world_state(&self, avoid_zones: &[AvoidZone]) -> WorldState {
        let ship_pos = self.position.unwrap_or([0.0, 0.0, 0.0]);
        let kill_zones: Vec<[f64; 3]> = avoid_zones
            .iter()
            .filter(|z| z.solar_system_id.is_none_or(|s| s == self.solar_system_id))
            .map(|z| z.position)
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
        let mut ws = self.to_world_state(avoid_zones);
        ws.thermal_salves = thermal_salves;
        let cal = SafetyCalibration::default();
        let action = ProposedAction::CastCommit {
            target_pos,
            landing_spread_m,
            nearest_atlas_cover_m: None,
            second_atlas_cover_m: None,
            dest_external_k,
            dest_external_k_known,
        };
        evaluate_safety_filter(&ws, &action, &cal)
    }
}

pub(crate) async fn count_salves_quick(client: &mut impl GhostClient) -> u32 {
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
    let cal = SafetyCalibration::default();
    let mut ws = snapshot.to_world_state(avoid_zones);
    if snapshot.external_k >= ghost_world::SHADOW_TEMP_K {
        ws.thermal_salves = count_salves_quick(client).await;
        let first = evaluate_safety_filter(&ws, &ProposedAction::Jump, &cal);
        if matches!(first, SafetyDecision::Allow { .. }) {
            return first;
        }
        ws = build_live_world_state(client, snapshot, avoid_zones).await;
    }
    evaluate_safety_filter(&ws, &ProposedAction::Jump, &cal)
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
pub(crate) const LONGEST_BEAM_M: f64 = 15_000.0;

/// Who is so near to the line of a beam from the ship through `aim` that it could touch them, in words: a player, a
/// friend or a ship of the game. Without an aim that is everyone within [`BEAM_FIRE_PLAYER_MASK_M`].
pub(crate) async fn near_the_beam(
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

/// Resolves 3D positions and derives observed speed for any `nearby_players` whose `speed` was
/// omitted (`speed: null`, build 3871971+).
///
/// On first sighting of an unknown-speed player, records their 3D position / distance, waits
/// `sample_wait` (e.g. ~2 s live), and takes a second `list_ships` + `get_direction` observation
/// before setting `speed_mps` and `speed_known = true`. Subsequent polls compare instantaneously
/// against `samples` with zero extra sleep, immediately catching any ship that starts moving.
pub async fn verify_unknown_player_speeds(
    client: &mut impl GhostClient,
    snap: &mut SafetySnapshot,
    samples: &mut HashMap<String, ObservedShipSample>,
    sample_wait: Duration,
) {
    let active_ids: HashSet<String> = snap
        .nearby_players
        .iter()
        .map(|p| p.ball_id.clone())
        .collect();
    samples.retain(|id, _| active_ids.contains(id));

    let resolve_positions = |ship_pos: Option<[f64; 3]>,
                             ids: &[String],
                             replies: Vec<Result<Value>>|
     -> HashMap<String, [f64; 3]> {
        let mut out = HashMap::new();
        let Some(sp) = ship_pos else {
            return out;
        };
        for (bid, rep) in ids.iter().zip(replies) {
            if let Ok(dir_reply) = rep
                && let Some(dir) = parse_vec3(&dir_reply["direction"])
                && let Some(dist) = dir_reply["centre_distance"]
                    .as_f64()
                    .or_else(|| dir_reply["distance"].as_f64())
                && dist.is_finite()
            {
                out.insert(bid.clone(), add(sp, scale(dir, dist)));
            }
        }
        out
    };

    let unknown_ids: Vec<String> = snap
        .nearby_players
        .iter()
        .filter(|p| !p.speed_known && !p.ball_id.is_empty())
        .map(|p| p.ball_id.clone())
        .collect();
    if unknown_ids.is_empty() {
        return;
    }

    // 1. Resolve current 3D positions for unknown-speed nearby players.
    let mut cur_positions = if snap.position.is_some() {
        let calls: Vec<(&str, Value)> = unknown_ids
            .iter()
            .map(|id| ("get_direction", json!({"ball_id": id})))
            .collect();
        match client.call_batch(&calls).await {
            Ok(reps) => resolve_positions(snap.position, &unknown_ids, reps),
            Err(_) => HashMap::new(),
        }
    } else {
        HashMap::new()
    };

    // 2. If any unknown-speed player has no prior observation yet, seed `samples`, pause briefly,
    //    and take a fresh second reading so `parked_ok` is verified against real motion.
    let now0 = Instant::now();
    let needs_second_sample = unknown_ids.iter().any(|id| !samples.contains_key(id));
    if needs_second_sample {
        for p in &snap.nearby_players {
            if !p.speed_known && !p.ball_id.is_empty() && !samples.contains_key(&p.ball_id) {
                samples.insert(
                    p.ball_id.clone(),
                    ObservedShipSample {
                        pos: cur_positions.get(&p.ball_id).copied().or(p.position),
                        distance_m: p.distance_m,
                        at: now0,
                    },
                );
            }
        }
        if !sample_wait.is_zero() {
            let _ = client.wait_event(&[], sample_wait).await;
        }
        let mut ship_pos2 = snap.position;
        if let Ok(st2) = client.call("get_ship_state", json!({})).await {
            if let Some(pos) = parse_vec3(&st2["position"]) {
                ship_pos2 = Some(pos);
                snap.position = Some(pos);
            }
            if let Some(spd) = st2["speed"].as_f64().filter(|v| v.is_finite()) {
                snap.speed = spd;
            }
        }
        if let Ok(ships2) = client.call("list_ships", json!({})).await {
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
        if ship_pos2.is_some() {
            let calls: Vec<(&str, Value)> = unknown_ids
                .iter()
                .map(|id| ("get_direction", json!({"ball_id": id})))
                .collect();
            if let Ok(reps) = client.call_batch(&calls).await {
                cur_positions = resolve_positions(ship_pos2, &unknown_ids, reps);
            }
        }
    }

    // 3. Derive observed speed from consecutive positions / distances and update both player lists.
    let now1 = Instant::now();
    let mut derived: HashMap<String, (f64, Option<[f64; 3]>)> = HashMap::new();
    for p in &mut snap.nearby_players {
        if p.speed_known || p.ball_id.is_empty() {
            continue;
        }
        let cur_pos = cur_positions.get(&p.ball_id).copied().or(p.position);
        let speed_mps = if let Some(prev) = samples.get(&p.ball_id).copied() {
            let raw_dt = now1.duration_since(prev.at).as_secs_f64();
            let dt = if sample_wait.is_zero() && raw_dt < 0.05 {
                1.0
            } else {
                raw_dt.max(0.25)
            };
            if let (Some(a), Some(b)) = (prev.pos, cur_pos) {
                ghost_world::shapes::norm(ghost_world::shapes::sub(b, a)) / dt
            } else if snap.speed < CRAFT_PARKED_SPEED_MPS {
                (p.distance_m - prev.distance_m).abs() / dt
            } else {
                ((prev.distance_m - p.distance_m) / dt - snap.speed).max(0.0)
            }
        } else {
            0.0
        };
        p.speed_mps = speed_mps;
        p.speed_known = true;
        p.position = cur_pos;
        samples.insert(
            p.ball_id.clone(),
            ObservedShipSample {
                pos: cur_pos,
                distance_m: p.distance_m,
                at: now1,
            },
        );
        derived.insert(p.ball_id.clone(), (speed_mps, cur_pos));
    }
    for p in &mut snap.all_players {
        if let Some(&(spd, pos)) = derived.get(&p.ball_id) {
            p.speed_mps = spd;
            p.speed_known = true;
            p.position = pos;
        }
    }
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
        let mut to_resolve: Vec<&NearbyShipSummary> = Vec::new();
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
            let is_next = leaves && to_resolve.len() < MAX_BATCH_CALLS;
            if in_nearby || counts || is_next || tracked || p.attacking_me || p.targeting_me {
                to_resolve.push(p);
            }
        }
        if !to_resolve.is_empty() {
            let calls: Vec<(&str, Value)> = to_resolve
                .iter()
                .map(|p| ("get_direction", json!({"ball_id": p.ball_id})))
                .collect();
            let mut resolved_map: HashMap<&str, [f64; 3]> = HashMap::new();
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
            // Update existing nearby_players with their resolved 3D positions and include any
            // tracked out-of-25km profiled pilot so threat-avoidance geometry sees them too.
            for np in &mut ws.nearby_players {
                if let Some(&pos) = resolved_map.get(np.ball_id.as_str()) {
                    np.pos = pos;
                }
            }
            for p in &to_resolve {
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
                    if !objs.iter().any(|o| {
                        o["ball_id"].as_str() == Some(sid.as_str())
                            || o["ball_id"].as_u64().map(|n| n.to_string()).as_deref()
                                == Some(sid.as_str())
                    }) {
                        objs.push(entry);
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

                    let has_any_before_coll = objs.iter().any(is_solid_occluder_entry);
                    let nearest_solid_m = objs
                        .iter()
                        .filter(|obj| is_solid_occluder_entry(obj))
                        .filter_map(|obj| obj["distance"].as_f64())
                        .fold(f64::INFINITY, f64::min);
                    if (!has_any_before_coll
                        || (snapshot.speed <= 5.0 && nearest_solid_m > 100_000.0))
                        && let Ok(coll) = client.call("list_collision_objects", json!({})).await
                    {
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
                let Some(body) = way.ok().and_then(|way| place_told(&way, here)) else {
                    continue;
                };
                let outline = covers.get(id).map_or(Outline::Unread, |kept| kept.outline);
                let radius_m = body.radius.max(20.0);
                covers.insert(id.clone(), CachedOccluder { pos: body.center, radius_m, read_at_mps, outline });
            }
        }

        // The game gives one outline every 0.5 s. So who looks again reads one at each look, and goes on.
        let suns = if ws.suns.is_empty() { vec![ws.sun_pos] } else { ws.suns.clone() };
        let mut unread: Vec<&String> = candidates
            .iter()
            .filter(|(distance_m, _, _, _)| looks_again || *distance_m <= 5_000.0)
            .map(|(_, id, _, _)| id)
            .filter(|id| covers.get(*id).is_some_and(|kept| kept.outline == Outline::Unread))
            .collect();
        if looks_again {
            unread.truncate(usize::from(snapshot.speed <= PLACE_HOLDS_MPS));
        }
        for id in unread {
            let radius_m = covers[id].radius_m;
            let shades = shades_behind(client, id, radius_m, ship_pos, &suns, SHADE_STANDOFF_M).await;
            let deep = |shades: Vec<ShadowCandidate>| shades.into_iter().find(|shade| shade.deep_umbra);
            let outline = shades.map_or(Outline::Unknown, |shades| Outline::Shade(deep(shades).map(|s| s.point)));
            covers.entry(id.clone()).and_modify(|kept| kept.outline = outline);
        }

        for (_, ball_id, name, despawnable) in candidates {
            let Some(kept) = covers.get(&ball_id) else {
                continue;
            };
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

    let abilities_val = match extras.and_then(|e| e.abilities.clone()) {
        Some(v) => Some(v),
        None if extras.is_some() => None,
        None => client.call("list_abilities", json!({})).await.ok(),
    };
    if let Some(abilities) = abilities_val {
        let parsed = ghost_world::wire::parse_abilities(&abilities);
        if let Some(powered) = parsed.ship_powered {
            ws.ship_powered = powered;
        }
        if let Some(has_leap) = parsed.has_online_leap {
            ws.ship_params.has_online_leap = has_leap;
        }
    }

    // 6. Fitted modules and the ship's mass (cached per system / refreshed every 60 ticks or on dock_changed).
    let (mut mods, mut stats) = (None, None);
    if cache.as_deref().is_none_or(StaggeredPollCache::need_modules) {
        let mut calls = vec![("list_modules", json!({})), ("get_ship_stats", json!({}))];
        if cache.is_some() {
            // Also for the log, and for those to whom its owner shows the ship. The steps go by what is kept of it.
            calls.push(("list_sections", json!({})));
        }
        let mut replies = client.call_batch(&calls).await.unwrap_or_default().into_iter().map(Result::ok);
        (mods, stats) = (replies.next().flatten(), replies.next().flatten());
        let radius_m = replies.next().flatten().as_ref().and_then(ghost_world::wire::parse_root_turn_radius);
        if let Some(told) = snapshot.ship_ball_id.clone().zip(radius_m)
            && let Some(mut kept) = client.kept()
        {
            kept.turn_radius_m = Some(told);
        }
    }
    if let Some(c) = cache.as_deref_mut() {
        if let Some(mods) = mods {
            c.record_modules(mods);
        }
        c.cached_stats = stats.or(c.cached_stats.take());
        (mods, stats) = (c.cached_modules.clone(), c.cached_stats.clone());
    }
    if let Some(mods) = mods {
        let parsed = ghost_world::wire::parse_fitted_modules(&mods);
        ws.ship_params.has_online_leap = parsed.has_online_leap;
        ws.ship_params.online_boosters = parsed.online_boosters;
        if parsed.estimated_leap_speed_mps > ws.ship_params.leap_speed_mps {
            ws.ship_params.leap_speed_mps = parsed.estimated_leap_speed_mps;
        }
    }
    if extras
        .and_then(|e| e.abilities.as_ref())
        .is_some_and(|ab| ghost_world::wire::parse_abilities(ab).leap_no_booster)
    {
        ws.ship_params.has_online_leap = false;
    }
    let of_this_ship = |told: Option<(String, f64)>| {
        told.filter(|(id, _)| Some(id) == snapshot.ship_ball_id.as_ref()).map(|(_, value)| value)
    };
    let (last_leap, turn_radius_m) =
        client.kept().map(|kept| (kept.leap.clone(), kept.turn_radius_m.clone())).unwrap_or_default();
    count_with(&mut ws.ship_params, stats.as_ref(), of_this_ship(last_leap));
    ws.turn_radius_m = of_this_ship(turn_radius_m).unwrap_or(ws.turn_radius_m);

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
pub(crate) async fn read_ship_thermal_model(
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

/// Has plans count with the mass and inertia of the ship's `stats`, and with how fast its last Leap was.
pub(crate) fn count_with(ship: &mut LeapShipParams, stats: Option<&Value>, leap_mps: Option<f64>) {
    if let Some(told) = stats.and_then(|stats| LeapShipParams::from_ship_stats_json(stats, 0.0, true, 1)) {
        (ship.mass_kg, ship.agility) = (told.mass_kg, told.agility);
    }
    ship.leap_speed_mps = leap_mps.unwrap_or(ship.leap_speed_mps);
}

/// Reads the ship's live [`LeapShipParams`] (fitted Leap/boosters, ship stats, and last observed
/// Leap speed) for preflight thermal/salve pricing in `plan.rs`, falling back cleanly when mock
/// clients omit module or stats fixtures.
pub(crate) async fn read_leap_ship_params(
    client: &mut impl GhostClient,
    snapshot: &SafetySnapshot,
) -> LeapShipParams {
    let mut ship = WorldState::default().ship_params;
    if let Some(sublight) = snapshot.sublight_max_mps.filter(|&v| v > 0.0) {
        ship.cruise_speed_mps = sublight;
    }
    let mods = client.call("list_modules", json!({})).await.ok();
    let stats = client.call("get_ship_stats", json!({})).await.ok();
    if let Some(mods) = mods {
        let parsed = ghost_world::wire::parse_fitted_modules(&mods);
        ship.has_online_leap = parsed.has_online_leap;
        ship.online_boosters = parsed.online_boosters;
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
    ship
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
fn see_who_attacks(client: &mut impl GhostClient, snap: &mut SafetySnapshot, limits: &SafetyLimits) {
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
pub(crate) fn fight_so_far(since_landing: Option<Duration>) -> Duration {
    since_landing.map_or(FIGHT_OVER, |since| since.min(FIGHT_OVER))
}

/// What the game told of each hit on the ship in the present fight. `None` for a client that hears of no events.
pub(crate) fn hits_told(client: &impl GhostClient) -> Option<Vec<String>> {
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

/// What these replies tell of the ship and of who is around it. Its abilities and its dock tell whether a Leap could get
/// it away. Where they are not `known`, they are asked for when somebody around could be a danger to the ship.
async fn see_surroundings(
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
    let raiders_are_deadly = snap.judge_raiders(limits);
    client.set_harmless(snap.harmless(limits));
    know_tribe(client, &snap, limits).await;
    set_friends_apart(client, &mut snap, limits);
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
    see_who_attacks(client, &mut snap, limits);
    snap.left_only = !snap.aggressors.is_empty() && !left_attacks && snap.aggressors.iter().all(|who| limits.is_left(who));
    report_group_fire(client, &snap);
    report_contact_shields(client, &snap, limits);
    Ok(snap)
}

/// Whether a cast is plotted, which keeps the Leap from engaging.
pub(crate) async fn is_cast_plotted(client: &mut impl GhostClient) -> bool {
    cast_activity(client).await.0
}

/// Returns `(plotted, under_way)` from `get_cast_status`.
///
/// `under_way` is true while a committed cast is charging, forming, or in transit.
pub(crate) async fn cast_activity(client: &mut impl GhostClient) -> (bool, bool) {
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
    let mut read = read_batch(client, cache).await?;
    let new_ship = cache.set_ship(&read[0]);
    if new_ship {
        read = read_batch(client, cache).await?;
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
        new_ship,
    };

    Ok((snap, extras))
}

/// Whether the game refused to tell about the ship or its company because it still loads the system the
/// ship has come to. It says this for up to 2 s, before it gives the ship neither id nor place.
pub(crate) fn is_system_loading(err: &anyhow::Error) -> bool {
    err.downcast_ref::<GameError>().is_some_and(|err| {
        ["is still loading", "has not loaded your ship yet"].iter().any(|text| err.message.contains(text))
    })
}

/// The batch of [`read_live_tick_batch`]: returns ship state, shell status, vitals and ships, and puts
/// the replies to the secondary polls that are due into the cache.
async fn read_batch(
    client: &mut impl GhostClient,
    cache: &mut StaggeredPollCache,
) -> Result<[Value; 4]> {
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
    if poll_abilities && let Some(v) = iter.next().and_then(Result::ok) {
        cache.cached_abilities = Some(v);
    }
    if poll_beam.is_some() && let Some(v) = iter.next().and_then(Result::ok) {
        cache.cached_beam_state = Some(v);
    }
    Ok([ship, shell, vitals, ships])
}

/// Reads ship state, shell status, vitals, and nearby ships in one batch, the temperature when it can
/// have changed, and whether the Leap can start when somebody around could be a danger to the ship.
pub async fn read_safety_snapshot(
    client: &mut impl GhostClient,
    limits: &SafetyLimits,
) -> Result<SafetySnapshot> {
    Ok(read_safety_snapshot_with(client, limits, &[]).await?.0)
}

/// What [`read_safety_snapshot`] reads, with the calls `also` in the same batch: the snapshot, the ship's state and the
/// ships listed as the game told them, and the replies to `also` in their order.
pub(crate) async fn read_safety_snapshot_with(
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

/// How fast a Leap started now would carry the ship away from others, in m/s on average, for a ship with
/// these abilities, dock and charge. `None` while the Leap cannot start.
fn leap_out_now(abilities: &Value, dock: &Value, capacitor_mj: f64) -> Option<f64> {
    let held = dock["docked"] == true || dock["docking_mode"] == true;
    let usable = ghost_world::wire::parse_abilities(abilities).leap_usable;
    let top_mps = ghost_world::wire::parse_fitted_modules(abilities).estimated_leap_speed_mps;
    (usable && !held && capacitor_mj >= ESCAPE_LEAP_MIN_CAP_MJ && top_mps > 0.0)
        .then(|| group_fire::leap_out_mps(top_mps))
}

/// Judges those around a ship with these abilities and dock: sets [`SafetySnapshot::danger`], [`SafetySnapshot::raid`]
/// and [`SafetySnapshot::stranded`].
pub(crate) fn judge_company(
    snapshot: &mut SafetySnapshot,
    limits: &SafetyLimits,
    abilities: &Value,
    dock: &Value,
) {
    snapshot.leap_out_mps = leap_out_now(abilities, dock, snapshot.capacitor);
    rejudge_company(snapshot, limits);
    snapshot.judge_raiders(limits);
    let ab = ghost_world::wire::parse_abilities(abilities);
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
pub(crate) fn rejudge_company(snapshot: &mut SafetySnapshot, limits: &SafetyLimits) {
    snapshot.danger = group_fire(snapshot, limits);
    snapshot.stronger = if snapshot.cannot_move() {
        Vec::new()
    } else {
        stronger_in_view(snapshot, limits)
    };
}

/// Whether `player` is verified stationary (`speed_known && speed_mps < 5 m/s`), non-attacking,
/// not locking us, and beyond the 5 km close-range floor.
pub(crate) fn is_quiet_parked(player: &NearbyShipSummary) -> bool {
    !player.attacking_me
        && !player.targeting_me
        && player.speed_known
        && player.speed_mps < CRAFT_PARKED_SPEED_MPS
        && player.distance_m > PARKED_OK_CLOSE_FLOOR_M
}

/// Recent-shot window (ms) during which a player who fired at or near us cannot count as quiet parked.
const QUIET_SHOT_WINDOW_MS: u64 = 300_000;

/// Filters `players` for threat calculations when `limits.beside_parked` is set, excluding only
/// verified quiet parked ships beyond 5 km that have not fired recently while keeping moving,
/// locking, attacking, recently-firing, or close ships.
pub(crate) fn players_for_limits(
    players: &[NearbyShipSummary],
    limits: &SafetyLimits,
) -> Vec<NearbyShipSummary> {
    if !limits.beside_parked {
        return players.to_vec();
    }
    let now = crate::daemon::now_ms();
    players
        .iter()
        .filter(|p| {
            let fired_recently = limits
                .sightings
                .as_ref()
                .and_then(|s| s.recent_shot_ms(&p.ball_id))
                .is_some_and(|at| now.saturating_sub(at) <= QUIET_SHOT_WINDOW_MS);
            fired_recently || !is_quiet_parked(p)
        })
        .cloned()
        .collect()
}

/// The players in view against whose ships this one would lose a fight too often. Nobody when the odds are for a ship
/// with another hull.
pub(crate) fn stronger_in_view(snapshot: &SafetySnapshot, limits: &SafetyLimits) -> Vec<Stronger> {
    let is_of_our_hull = |policy: &&Arc<DuelPolicy>| (policy.us_hull_hp - snapshot.hull_hp).abs() < 0.5;
    let odds = limits.duel_policy.as_ref().filter(is_of_our_hull);
    let active = players_for_limits(&snapshot.all_players, limits);
    odds.map(|_| Stronger::among(&active, limits)).unwrap_or_default()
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
    let danger = Exposure::with_dodge(&active, &limits.arms, hull_left, leap_out_mps, 0.0, snapshot.dodge_profile())
        .with_max_death_chance(effective_max_death);
    Some(Exposure { held_s: group_fire::hold_left_s(snapshot.since_landing_s), ..danger })
}

/// Asks the game where the first of these ships are, as many as one batch takes, for our own at `here`.
pub(crate) async fn place_ships(client: &mut impl GhostClient, here: [f64; 3], ships: &mut [NearbyShipSummary]) {
    let near = ships.iter().take(MAX_BATCH_CALLS);
    let asks: Vec<(&str, Value)> = near.map(|ship| ("get_direction", json!({"ball_id": ship.ball_id}))).collect();
    let ways = client.call_batch(&asks).await.unwrap_or_default();
    for (ship, way) in ships.iter_mut().zip(ways) {
        ship.position = way.ok().and_then(|way| place_told(&way, here)).map(|body| body.center);
    }
}

/// Asks the game where the players around the ship are, to work out the danger at other places. `None` when
/// the ship has no [`SafetySnapshot::danger`] to go by.
pub(crate) async fn see_company(
    client: &mut impl GhostClient,
    snap: &SafetySnapshot,
    limits: &SafetyLimits,
) -> Option<Company> {
    let (here, danger) = (snap.position?, snap.danger.as_ref()?);
    let mut players = snap.all_players.clone();
    players.sort_by(|a, b| a.distance_m.total_cmp(&b.distance_m));
    place_ships(client, here, &mut players).await;
    Some(Company::new(here, players, limits.arms.clone(), danger))
}

/// The players around the ship where `world` has them, like [`see_company`] without asking the game.
pub(crate) fn company_in(
    world: &WorldState,
    snap: &SafetySnapshot,
    limits: &SafetyLimits,
) -> Option<Company> {
    Some(Company::new(snap.position?, players_in(world, snap), limits.arms.clone(), snap.danger.as_ref()?))
}

/// The players around the ship, each with the position that `world` knows of them.
pub(crate) fn players_in(world: &WorldState, snap: &SafetySnapshot) -> Vec<NearbyShipSummary> {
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
    let now_ms = crate::daemon::now_ms();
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
pub(crate) fn leap_from_left(world: &mut WorldState, snapshot: &SafetySnapshot, limits: &SafetyLimits) {
    let left = snapshot.aggressors.iter().find(|ship| limits.is_left(ship));
    if left.is_some_and(|ship| ship.distance_m <= LEFT_CASTS_FROM_M) {
        world.threats.leap_first = true;
    }
}

/// Marks the nearest player to leave behind as hostile when the ship has to leave, which opens the safety
/// chain and makes the escape Leap away from a laser before anything else, or else [marks the raiders](mark_raid).
pub(crate) fn mark_group_fire(client: &mut impl GhostClient, world: &mut WorldState, snapshot: &SafetySnapshot) {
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
pub(crate) fn is_mild_sunlight(external_k: f64, sunlit_k: f64) -> bool {
    // The game says 295 K inside a station and for up to 30 s after a landing.
    is_sunlight(external_k) && external_k < sunlit_k && external_k != 295.0
}

/// Opens the safety chain when the ship has to leave raiders behind, and no player. Unless a player attacks, the escape
/// goes by what these raiders could do, whether they attack already or not.
pub(crate) fn mark_raid(client: &mut impl GhostClient, world: &mut WorldState, snapshot: &SafetySnapshot) {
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
pub(crate) fn stays_in_shade(chain: &ChainState, snapshot: &SafetySnapshot, limits: &SafetyLimits) -> bool {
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
        leap_out_mps: None,
        since_landing_s: None,
        danger: None,
        stronger: Vec::new(),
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
    pub(crate) fn at(&self, pos: [f64; 3]) -> NearbyPlayer {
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
pub(crate) fn company_refusals(snapshot: &SafetySnapshot, limits: &SafetyLimits) -> Vec<String> {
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
            .filter(|p| !p.is_shielded_non_aggressor() && p.distance_m <= limits.player_clearance_m)
            .count();
        if within_clearance > limit {
            reasons.push(format!(
                "{within_clearance} player ships within {:.0} km (exceeds parked_ok={limit})",
                limits.player_clearance_m / 1000.0
            ));
        }
    }
    for player in players
        .iter()
        .filter(|p| !p.is_shielded_non_aggressor() && !(limits.beside_parked && is_quiet_parked(p)))
    {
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
pub(crate) struct Fight {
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
pub(crate) fn hull_base(seen: &mut Option<(f64, f64)>, damage: f64, got_away: bool) -> f64 {
    let base = seen.filter(|_| !got_away).map_or(damage, |(base, last)| base - (last - damage).max(0.0));
    seen.insert((base, damage)).0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exec::gate::evaluate_step_safety;
    use crate::exec::leap_game::LeapGame;
    use gmind_client::MockClient;

    fn evaluate_inflight(
        snapshot: &SafetySnapshot,
        baseline_hull_damage: f64,
        limits: &SafetyLimits,
    ) -> SafetyVerdict {
        evaluate_step_safety(snapshot, baseline_hull_damage, limits, None, None)
    }

    #[test]
    fn cargo_fuel_counts_only_stacks_the_game_can_load() {
        let fuel_in_cargo = |stacks_kg: &[f64]| {
            let items: Vec<Value> = stacks_kg
                .iter()
                .map(|kg| json!({"type_id": 98667, "type_name": "D-Fuel", "quantity": kg}))
                .collect();
            let cache = StaggeredPollCache {
                cached_cargo: Some(json!({"items": items})),
                ..StaggeredPollCache::default()
            };
            cache.cached_cargo_fuel_kg()
        };
        // Any amount above zero makes the daemon's low-fuel guard start a refuel.
        assert_eq!(fuel_in_cargo(&[0.9; 23]), Some(0.0));
        assert_eq!(fuel_in_cargo(&[0.9, 40.5]), Some(40.5));
        // Non-fuel items whose name happens to contain "fuel" (such as Fuel Bay modules) must
        // never count as loadable cargo fuel.
        let bays_only = StaggeredPollCache {
            cached_cargo: Some(json!({"items": [
                {"type_name": "Fuel Bay", "quantity": 2.0, "is_fuel": false},
                {"type_name": "Fuel Bay", "quantity": 2.0},
            ]})),
            ..StaggeredPollCache::default()
        };
        assert_eq!(bays_only.cached_cargo_fuel_kg(), Some(0.0));
    }

    #[test]
    fn only_a_reading_from_the_weak_sun_itself_says_that_the_sun_is_mild() {
        // In a shadow, in weak sunlight, inside a station or just after a landing, and in a hot sun.
        for (external_k, mild) in [(0.0, false), (2.7, false), (22.7, true), (295.0, false), (560.0, false)] {
            let snap = SafetySnapshot { external_k, ..safe_snapshot() };
            assert_eq!(snap.is_in_mild_sun(300.0), mild, "{external_k} K");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_ship_stands_raiders_only_while_nobody_else_can_have_hit_it() {
        const RAIDERS: &str = "41 from Frail Mycena - Penetrates";
        const LASER: &str = "9 from Stranger [TAG] - Cutting Laser - Hits";
        const UNNAMED: &str = "9 from Some object - Grazes";
        const NAMESAKE: &str = "9 from Frail Mycena - Cutting Laser - Hits";
        const STRANGER: Option<&str> = Some("Stranger");
        const FRIEND: Option<&str> = Some("Mate");
        type Case = (&'static str, Option<&'static str>, &'static [&'static str], f64, fn(&mut LeapGame), bool);
        let as_it_is: fn(&mut LeapGame) = |_| ();
        let has_cast: fn(&mut LeapGame) = |game| game.landed_s = game.time_s - 1.0;
        let add_hull: fn(&mut LeapGame) = |game| game.laid.hulls.push(("hull", 9_000.0));
        let cases: [Case; 14] = [
            ("nobody hits it", STRANGER, &[], 2.0, as_it_is, true),
            ("a raider's hit", STRANGER, &[RAIDERS], 2.0, as_it_is, true),
            ("the ship's own hit", STRANGER, &["120 to Caird - Railgun - Hits"], 2.0, as_it_is, true),
            ("a player's hit too", STRANGER, &[RAIDERS, LASER], 59.0, as_it_is, false),
            ("a player's hit long ago", STRANGER, &[LASER], 61.0, as_it_is, true),
            ("a player's hit before the last cast", STRANGER, &[LASER], 2.0, has_cast, true),
            ("a player who is called like a raider", STRANGER, &[NAMESAKE], 2.0, as_it_is, false),
            ("a raider that is gone", STRANGER, &[RAIDERS], 2.0, |game| game.raiders.clear(), true),
            ("a kind that was never seen", STRANGER, &["41 from Caird - Hits"], 2.0, as_it_is, false),
            ("a ship that is no raider", STRANGER, &["9 from Assembly - Hits"], 2.0, add_hull, false),
            ("an unnamed hit", STRANGER, &[UNNAMED], 2.0, as_it_is, false),
            ("an unnamed hit with no player in view", None, &[UNNAMED], 2.0, as_it_is, true),
            ("an unnamed hit beside a friend", FRIEND, &[UNNAMED], 2.0, as_it_is, true),
            ("a friend's hit", FRIEND, &["9 from Mate [TAG] - Cutting Laser - Hits"], 2.0, as_it_is, false),
        ];
        let limits = SafetyLimits { stands_raiders: true, ..SafetyLimits::default() };
        for (case, player, hits, later_s, then, stands) in cases {
            let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
            (game.rock, game.landed_s) = (Some(([499_000.0, 0.0, 0.0], 500.0)), -1_000.0);
            game.raiders = vec![("Frail Mycena", [520_000.0, 0.0, 0.0], [0.0; 3])];
            game.players = player.map(|name| (name, [700_000.0, 0.0, 0.0], [0.0; 3])).into_iter().collect();
            game.tribe = FRIEND.map(|name| vec![name]);
            read_safety_snapshot(&mut game, &limits).await.unwrap();
            game.attackers = vec!["Frail Mycena"];
            hits.iter().for_each(|text| game.tell_of_hit(text));
            game.pass(later_s).await;
            then(&mut game);
            let snap = read_safety_snapshot(&mut game, &limits).await.unwrap();
            assert_eq!((snap.stands_raiders, snap.hit_by_another), (stands, !stands), "{case}");
            let verdict = evaluate_inflight(&snap, 0.0, &limits);
            assert_eq!(verdict == SafetyVerdict::Safe, stands, "{case}: {verdict:?}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_player_who_locks_a_ship_that_stands_raiders_counts_also_after_letting_go_of_it() {
        const STRANGER: (&str, f64) = ("Stranger", 40.0);
        let as_it_is: fn(&mut LeapGame) = |_| ();
        let has_cast: fn(&mut LeapGame) = |game| game.landed_s = game.time_s - 1.0;
        let limits = SafetyLimits { stands_raiders: true, ..SafetyLimits::default() };
        for (case, (who, km), event, later_s, then, stands) in [
            ("a lock", STRANGER, "locked_by", 2.0, as_it_is, false),
            ("a shot", STRANGER, "attacked_by", 2.0, as_it_is, false),
            ("a lock long ago", STRANGER, "locked_by", 61.0, as_it_is, true),
            ("a lock before the last cast", STRANGER, "locked_by", 2.0, has_cast, true),
            ("a lock from out of reach", ("Stranger", 101.0), "locked_by", 2.0, as_it_is, true),
            ("a friend's lock", ("Mate", 40.0), "locked_by", 2.0, as_it_is, true),
            ("a raider's lock", ("Frail Mycena", 40.0), "locked_by", 2.0, as_it_is, true),
        ] {
            let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
            (game.rock, game.landed_s) = (Some(([499_000.0, 0.0, 0.0], 500.0)), -1_000.0);
            let ship = (who, [500_000.0 + km * 1_000.0, 0.0, 0.0], [0.0; 3]);
            if who == "Frail Mycena" {
                game.raiders.push(ship);
            } else {
                game.raiders.push(("Frail Mycena", [540_000.0, 0.0, 0.0], [0.0; 3]));
                game.players.push(ship);
            }
            game.tribe = Some(vec!["Mate"]);
            read_safety_snapshot(&mut game, &limits).await.unwrap();
            game.signals.ingest(&json!({"event": event, "payload": {"ball_id": who}}), None);
            game.pass(later_s).await;
            then(&mut game);
            let snap = read_safety_snapshot(&mut game, &limits).await.unwrap();
            assert_eq!((snap.stands_raiders, snap.aggressors.len()), (stands, usize::from(!stands)), "{case}");
            let verdict = evaluate_inflight(&snap, 0.0, &limits);
            assert_eq!(verdict == SafetyVerdict::Safe, stands, "{case}: {verdict:?}");
        }
    }

    /// One of the ships attacks, on 2,100 hull points in the shade.
    #[test]
    fn an_attack_counts_by_what_the_ships_in_view_could_do() {
        let look = |ships: Vec<Value>, limits: &SafetyLimits| {
            let state = json!({"in_space": true, "ball_id": "self-1", "position": [0.0, 0.0, 0.0]});
            let vitals = json!({"hull_hp": 2_100.0, "hull_damage": 0.0});
            let temperature = json!({"external": 2.7, "internal": 100.0});
            snapshot_from_values(&state, &temperature, &json!({}), &vitals, &json!({"ships": ships}), limits)
        };
        const UNTOLD: &str = "";
        // How many there are, from where they attack, whether that counts, and whether it does for one that flees locks.
        for (who, npc, many, km, reach_km, counts, counts_then) in [
            ("Shambler", true, 4, Some(2.0), 100.0, false, true),
            ("Shambler", true, 5, Some(2.0), 100.0, true, true),
            ("Shambler", true, 1, Some(70.0), 100.0, false, true),
            ("Shambler", true, 12, Some(2_567.0), 100.0, false, false),
            ("Frail Mycena", true, 1, Some(15.0), 100.0, false, true),
            ("Frail Mycena", true, 1, Some(30.0), 100.0, false, false),
            // These bring Corruption with a hit, and the kind that nobody has seen could kill the ship as well.
            ("Armilla", true, 1, Some(10.0), 100.0, true, true),
            ("Armilla", true, 1, Some(50.0), 100.0, false, true),
            ("never seen", true, 1, Some(10.0), 100.0, true, true),
            ("never seen", true, 1, Some(99.0), 100.0, false, true),
            ("never seen", true, 1, Some(101.0), 100.0, false, false),
            ("told without a distance", true, 1, None, 100.0, true, true),
            ("Assembly", false, 1, Some(101.0), 100.0, false, false),
            ("Assembly", false, 1, Some(99.0), 100.0, true, true),
            (UNTOLD, false, 1, Some(178.5), 100.0, false, false),
            (UNTOLD, false, 1, Some(178.5), 200.0, true, true),
            (UNTOLD, false, 1, Some(99.0), 100.0, true, true),
            (UNTOLD, false, 1, None, 100.0, true, true),
        ] {
            for (flees_locks, counts) in [(false, counts), (true, counts_then)] {
                let limits = SafetyLimits { weapon_reach_m: reach_km * 1_000.0, flees_locks, ..SafetyLimits::default() };
                for does in ["attacking_me", "targeting_me"] {
                    let case = format!("{many} {who:?} at {km:?} km, one is {does}, flees locks: {flees_locks}");
                    let ship = |i: usize| {
                        json!({"ball_id": format!("p-{i}"), "type_name": who, "npc": npc, does: i == 0,
                            "distance": km.map(|km| km * 1_000.0)})
                    };
                    let snap = look((0..many).map(ship).collect(), &limits);
                    assert_eq!(snap.aggressors.len(), usize::from(counts), "{case}");
                    let verdict = evaluate_inflight(&snap, 0.0, &limits);
                    assert_eq!(verdict != SafetyVerdict::Safe, counts, "{case}: {verdict:?}");
                    assert_eq!(snap.harmless(&limits).contains("p-0"), !counts, "{case}");
                    // It stays in view, and the log tells what raiders could do as soon as somebody within reach attacks.
                    let told: Vec<_> = snap.all_players.iter().map(|ship| ship.attacks_from_afar).collect();
                    assert_eq!(told, if npc { vec![] } else { vec![!counts] }, "{case}");
                    assert_eq!(snap.raid.is_some(), km.is_none_or(|km| km <= reach_km), "{case}");
                }
            }
        }
    }

    /// The simulated game's ball id of a player is their name.
    #[tokio::test(start_paused = true)]
    async fn a_ship_that_spars_stands_its_partner_and_nobody_else() {
        const PARTNERS: &str = "90 from Partner [TAG] - Railgun - Hits";
        const UNNAMED: &str = "90 from Some object - Hits";
        const RAIDERS: &str = "90 from Frail Mycena - Penetrates";
        const STRANGERS: &str = "90 from Stranger - Railgun - Hits";
        const HERE: [f64; 3] = [500_000.0, 0.0, 0.0];
        type Case = (&'static str, &'static [&'static str], &'static [&'static str], fn(&mut LeapGame), bool);
        fn joins(game: &mut LeapGame, name: &'static str) {
            game.players.push((name, [590_000.0, 0.0, 0.0], [0.0; 3]));
        }
        fn raider(game: &mut LeapGame) {
            game.raiders.push(("Frail Mycena", [520_000.0, 0.0, 0.0], [0.0; 3]));
        }
        let goes: fn(&mut LeapGame) = |game| game.players.clear();
        let cases: [Case; 14] = [
            ("nobody hits it", &[], &[], |_| (), true),
            ("the partner locks it", &["Partner"], &[], |_| (), true),
            ("the partner hits it", &["Partner"], &[PARTNERS], |_| (), true),
            ("the partner's hit before it left", &[], &[PARTNERS], goes, true),
            ("the partner's hit beside others", &[], &[PARTNERS], |game| { joins(game, "Stranger"); raider(game) }, true),
            ("an unnamed hit", &[], &[UNNAMED], |_| (), true),
            ("an unnamed hit beside a friend", &[], &[UNNAMED], |game| joins(game, "Mate"), true),
            ("an unnamed hit beside a stranger", &[], &[UNNAMED], |game| joins(game, "Stranger"), false),
            ("an unnamed hit beside a raider", &[], &[UNNAMED], raider, false),
            ("a stranger's hit", &[], &[PARTNERS, STRANGERS], |game| joins(game, "Stranger"), false),
            ("a stranger's lock", &["Stranger"], &[], |game| joins(game, "Stranger"), false),
            ("a raider's hit", &[], &[RAIDERS], raider, false),
            ("a raider's lock", &["Armilla"], &[], |game| game.raiders = vec![("Armilla", HERE, [0.0; 3])], false),
            ("a friend's hit", &[], &["90 from Mate - Railgun - Hits"], |game| joins(game, "Mate"), false),
        ];
        let spars_with = |name: &str| SafetyLimits { spars_with: Some(name.into()), ..SafetyLimits::default() };
        for (case, attackers, hits, then, stands) in cases {
            for (limits, is_partner) in [(spars_with("Partner"), true), (spars_with("Mate"), false)] {
                let mut game = LeapGame::new(HERE, [0.0; 3], 0.0);
                (game.rock, game.landed_s) = (Some(([499_000.0, 0.0, 0.0], 500.0)), -1_000.0);
                (game.players, game.tribe) = (vec![("Partner", [500_000.0, 9_000.0, 0.0], [0.0; 3])], Some(vec!["Mate"]));
                read_safety_snapshot(&mut game, &limits).await.unwrap();
                game.attackers = attackers.to_vec();
                for text in hits {
                    game.ship.hull_damage += 90.0;
                    game.tell_of_hit(text);
                }
                then(&mut game);
                let snap = read_safety_snapshot(&mut game, &limits).await.unwrap();
                let verdict = evaluate_inflight(&snap, 0.0, &limits);
                let is_calm = attackers.is_empty() && hits.is_empty();
                if is_partner {
                    assert_eq!(verdict == SafetyVerdict::Safe, stands, "{case}: {verdict:?}");
                    assert_eq!(snap.stands_raiders, stands, "{case}");
                } else if !case.contains("friend") {
                    assert_eq!(verdict == SafetyVerdict::Safe, is_calm, "{case}, from another partner: {verdict:?}");
                }
            }
        }
    }

    #[tokio::test]
    async fn a_client_that_hears_of_no_events_stands_a_partner_only_while_nobody_else_is_near() {
        for (others, stands) in [(vec![], true), (vec![json!({"ball_id": "p-2", "pilot_name": "Stranger"})], false)] {
            let mut client = MockClient::new();
            let mut ships = vec![json!({"ball_id": "p-1", "pilot_name": "Partner", "targeting_me": true})];
            ships.extend(others);
            ships.iter_mut().for_each(|ship| (ship["npc"], ship["distance"]) = (json!(false), json!(2.0e5)));
            for (command, reply) in [
                ("get_ship_state", json!({"in_space": true, "ball_id": "self-1", "position": [0.0, 0.0, 0.0]})),
                ("get_shell_status", json!({})),
                ("get_vitals", json!({"hull_hp": 2_100.0, "hull_damage": 90.0})),
                ("get_temperature", json!({"external": 2.7, "internal": 100.0})),
                ("list_ships", json!({"ships": ships})),
            ] {
                client.set_default(command, reply);
            }
            let limits = SafetyLimits { spars_with: Some("p-1".into()), ..SafetyLimits::default() };
            let snap = read_safety_snapshot(&mut client, &limits).await.unwrap();
            assert_eq!((snap.stands_raiders, snap.hit_by_another), (stands, !stands));
        }
    }

    #[tokio::test]
    async fn a_client_that_hears_of_no_events_stands_no_raiders_beside_a_player() {
        let mut client = MockClient::new();
        for (command, reply) in [
            ("get_ship_state", json!({"in_space": true, "ball_id": "self-1", "position": [0.0, 0.0, 0.0]})),
            ("get_shell_status", json!({})),
            ("get_vitals", json!({"hull_hp": 2_100.0, "hull_damage": 0.0})),
            ("get_temperature", json!({"external": 2.7, "internal": 100.0})),
            (
                "list_ships",
                json!({"ships": [
                    {"ball_id": "p-1", "pilot_name": "Stranger", "npc": false, "distance": 2.0e5},
                    {"ball_id": "npc-1", "type_name": "Frail Mycena", "npc": true, "distance": 2.0e4},
                ]}),
            ),
        ] {
            client.set_default(command, reply);
        }
        let limits = SafetyLimits { stands_raiders: true, ..SafetyLimits::default() };
        let mut snap = read_safety_snapshot(&mut client, &limits).await.unwrap();
        // Without an event feed, a client cannot stand raiders beside a player, yet an unhit ship
        // beside a peaceful distant player is not falsely marked hit_by_another.
        assert!(!snap.stands_raiders && !snap.hit_by_another);
        assert_eq!(evaluate_inflight(&snap, 0.0, &limits), SafetyVerdict::Safe);
        snap.hull_damage = 10.0;
        assert!(!evaluate_inflight(&snap, 0.0, &limits).is_safe());
    }

    #[test]
    fn a_hit_counts_until_the_ship_has_got_away_also_after_a_repair() {
        let mut seen = None;
        let mut new_at = |damage, got_away| damage - hull_base(&mut seen, damage, got_away);
        assert_eq!([new_at(50.0, false), new_at(85.0, false), new_at(85.0, false)], [0.0, 35.0, 35.0]);
        assert_eq!([new_at(15.0, false), new_at(20.0, false)], [35.0, 40.0], "a repair makes no hit undone");
        assert_eq!([new_at(20.0, true), new_at(5.0, false), new_at(9.0, false)], [0.0, 0.0, 4.0], "after a cast");
    }

    #[test]
    fn a_fight_is_over_60_s_after_the_last_attack_once_the_ship_rests_in_shade() {
        let ends = |change: fn(&mut SafetySnapshot)| {
            let mut fight = Fight::default();
            let mut look = |at_s: u64, struck: bool, snap: &SafetySnapshot| {
                let may_rest = snap.is_shaded(300.0) || snap.cannot_move();
                fight.is_over(Duration::from_secs(at_s), struck, snap, may_rest)
            };
            let resting = safe_snapshot();
            assert!(!look(0, true, &resting) && !look(59, false, &resting), "too early");
            let mut changed = safe_snapshot();
            change(&mut changed);
            [look(60, false, &changed), look(61, false, &resting), look(120, false, &resting)]
        };
        assert_eq!(ends(|_| ()), [true, false, false], "over once");
        assert_eq!(ends(|snap| snap.speed = 80.0), [false, true, false], "in flight");
        assert_eq!(ends(|snap| snap.external_k = 560.0), [false, true, false], "in sunlight");
        let sealed = |snap: &mut SafetySnapshot| (snap.external_k, snap.max_speed) = (560.0, Some(0.0));
        assert_eq!(ends(sealed), [true, false, false], "in sunlight, which it cannot leave");
        assert_eq!(ends(|snap| snap.hull_damage = 30.0), [false, false, true], "a hit nobody told of");
        assert_eq!(ends(|snap| snap.aggressors = among(&[5.0]).all_players), [false, false, true], "listed");

        let (mut fight, mut worn) = (Fight::default(), safe_snapshot());
        worn.hull_damage = 65.3;
        let mut look = |at_s| fight.is_over(Duration::from_secs(at_s), false, &worn, true);
        assert!(!look(0) && !look(60), "nobody has attacked it");
    }

    #[tokio::test(start_paused = true)]
    async fn the_first_look_at_a_ship_just_boarded_tells_its_own_modules_and_temperature() {
        let mut game = LeapGame::with_two_ships().await;
        let (limits, mut cache) = (SafetyLimits::default(), StaggeredPollCache::default());
        for internal_k in [150.0, 40.0, 150.0] {
            let (look, extras) = read_live_tick_batch(&mut game, &limits, &mut cache).await.unwrap();
            let abilities = &game.ship.says[0].1;
            assert_eq!((look.internal_k, extras.abilities.as_ref()), (internal_k, Some(abilities)));
            game.change_ships();
        }
    }

    #[tokio::test(start_paused = true)]
    async fn plans_count_with_how_fast_the_ship_turns() {
        let mut game = LeapGame::with_two_ships().await;
        // Steered from a Section R02, and the other one from a Root 02.
        for type_id in [97_302, 98_357] {
            game.ship.says.push(("list_sections", json!({"sections": [{"root": true, "type_id": type_id}]})));
            game.change_ships();
        }
        let (limits, overlay) = (SafetyLimits::default(), LocalOverlay::default());
        let mut cache = StaggeredPollCache::default();
        for radius_m in [26.65, 11.72, 26.65] {
            let (look, extras) = read_live_tick_batch(&mut game, &limits, &mut cache).await.unwrap();
            let in_a_step = build_live_world_state(&mut game, &look, &[]).await;
            assert_eq!(in_a_step.turn_radius_m, 8.03, "before the game has listed its Sections");
            let told = build_live_world_state_from_tick(&mut game, &look, &extras, &overlay, &mut cache).await;
            let in_a_step = build_live_world_state(&mut game, &look, &[]).await;
            assert_eq!([told.turn_radius_m, in_a_step.turn_radius_m], [radius_m; 2]);
            game.change_ships();
            game.pass(3.0).await;
        }
    }

    fn safe_snapshot() -> SafetySnapshot {
        snapshot_from_values(
            &json!({"in_space": true, "ball_id": "self-1", "ship_name": "Scout", "type_name": "Reflex", "solar_system_id": 1, "position": [0.0, 0.0, 0.0], "speed": 0.0}),
            &json!({"external": 120.0, "internal": 150.0, "overheat_at": 500.0}),
            &json!({"shell_points": 4.0, "shell_points_cap": 100.0}),
            &json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 200.0, "capacitor_capacity": 250.0, "fuel": 500.0}),
            &json!({"ships": [{"ball_id": "self-1", "npc": false, "distance": 0.0}]}),
            &SafetyLimits::default(),
        )
    }

    #[test]
    fn accepts_clean_space_snapshot() {
        let snap = safe_snapshot();
        assert_eq!(evaluate_preflight(&snap, &SafetyLimits::default()), SafetyVerdict::Safe);
    }

    #[test]
    fn snapshot_parses_live_feralization_corruption_key_and_immunity() {
        let snap = snapshot_from_values(
            &json!({"in_space": true, "ball_id": "self-1", "position": [0.0, 0.0, 0.0]}),
            &json!({"external": 2.7, "internal": 150.0, "overheat_at": 500.0}),
            &json!({
                "shell_points": 22.0,
                "shell_points_cap": 100.0,
                "effects": [
                    {"key": "heat", "name": "Heat", "armed": false, "grace": 0.0, "immune": false, "triggered": false},
                    {"key": "feralization", "name": "Corruption", "armed": true, "grace": 0.25, "immune": true, "triggered": false},
                    {"key": "temporal_drift", "name": "Strain", "armed": true, "grace": 0.1, "immune": false, "triggered": false}
                ]
            }),
            &json!({"hull_hp": 2100.0, "hull_damage": 0.0}),
            &json!({"ships": []}),
            &SafetyLimits::default(),
        );
        assert!(snap.corruption_armed);
        assert_eq!(snap.corruption_grace, 0.25);
        assert!(snap.corruption_immune);
        assert!(snap.strain_armed);
        assert_eq!(snap.strain_grace, 0.1);
        let ws = snap.to_world_state(&[]);
        assert!(ws.corruption_armed);
        assert!(ws.corruption_immune);
        assert!(ws.strain_armed);
    }

    #[test]
    fn corruption_counts_from_the_first_hit_until_it_has_drained_unless_an_inoculation_keeps_it_off() {
        for (armed, grace, triggered, immune, expected) in [
            (true, 0.0, false, false, Some(0.0)),
            (true, 0.34, false, false, Some(0.34)),
            (true, 0.7, true, false, Some(0.7)),
            (true, 0.7, true, true, None),
            (false, 0.0, false, false, None),
        ] {
            let shell = json!({"effects": [{
                "key": "feralization", "armed": armed, "grace": grace, "triggered": triggered, "immune": immune
            }]});
            let none = json!({});
            let snap = snapshot_from_values(&none, &none, &shell, &none, &none, &SafetyLimits::default());
            assert_eq!(snap.corruption(), expected, "{shell}");
        }
    }

    #[test]
    fn refuses_nearby_player_aggressor_and_high_shell() {
        let limits = SafetyLimits::default();
        let snap = snapshot_from_values(
            &json!({"in_space": true, "ball_id": "self-1", "position": [0.0, 0.0, 0.0]}),
            &json!({"external": 600.0, "internal": 200.0, "overheat_at": 500.0}),
            &json!({"shell_points": 35.0, "shell_points_cap": 100.0}),
            &json!({"hull_hp": 2000.0, "hull_damage": 0.0}),
            &json!({
                "ships": [
                    {"ball_id": "p-1", "npc": false, "pilot_name": "Stranger", "distance": 18_000.0},
                    {"ball_id": "n-1", "npc": true, "type_name": "Raider", "distance": 40_000.0, "targeting_me": true}
                ]
            }),
            &limits,
        );
        let verdict = evaluate_preflight(&snap, &limits);
        assert!(!verdict.is_safe());
        // The player, why distance decides, the raider and the shell.
        assert_eq!(verdict.reasons().len(), 4, "{:?}", verdict.reasons());
    }

    fn abilities(leap_usable: bool, booster: &str) -> Value {
        json!({"ship_powered": true, "modules": [
            {"module_id": 1, "name": "Leap", "online": true, "abilities": [
                {"ability": "activate_effect", "usable": leap_usable}
            ]},
            {"module_id": 2, "name": booster, "online": true},
            {"module_id": 3, "name": booster, "online": true}
        ]})
    }

    fn judge(snap: &mut SafetySnapshot, limits: &SafetyLimits, leap_usable: bool) {
        let undocked = json!({"docked": false, "docking_mode": false});
        let abilities = abilities(leap_usable, "Leap Twin Booster");
        judge_company(snap, limits, &abilities, &undocked);
    }

    /// A ship with players at these distances, all of them drifting by.
    fn among(km: &[f64]) -> SafetySnapshot {
        let mut snap = safe_snapshot();
        snap.hull_hp = 2_100.0;
        snap.all_players = (km.iter().enumerate())
            .map(|(i, km)| NearbyShipSummary {
                pilot_id: None,
                ball_id: format!("p-{i}"),
                name: format!("Stranger {i}"),
                ship_name: String::new(),
                type_name: "Reflex".into(),
                npc: false,
                distance_m: km * 1_000.0,
                speed_mps: 14.2,
                speed_known: true,
                targeting_me: false,
                attacking_me: false,
                attacks_from_afar: false,
                position: None,
                friend: false,
                tribe_member: false,
                empty_hull: false,
                target_shield: None,
            })
            .collect();
        let near = snap.all_players.iter().filter(|p| p.distance_m <= 25_000.0);
        snap.nearby_players = near.cloned().collect();
        snap
    }

    #[test]
    fn players_count_by_what_they_could_do_before_the_leap_gets_the_ship_away() {
        let hunters = SafetyLimits {
            avoid_pilots: vec!["Stranger 0".into()],
            parked_ok: true,
            parked_ok_limit: Some(12),
            ..SafetyLimits::default()
        };
        for limits in [SafetyLimits::default(), hunters] {
            for (km, safe) in [
                (&[22.9][..], true),
                (&[1.0], true),
                (&[3.0, 3.0], false),
                (&[12.1, 12.1, 12.1, 12.1, 12.1], false),
                (&[24.9, 24.9, 24.9, 24.9, 24.9], true),
            ] {
                let mut snap = among(km);
                judge(&mut snap, &limits, true);
                let verdict = evaluate_inflight(&snap, 0.0, &limits);
                assert_eq!(verdict.is_safe(), safe, "{km:?} km: {:?}", verdict.reasons());
                let held = craft_player_hold(&snap, false, &limits.avoid_pilots);
                assert_eq!(held.is_none(), safe, "{km:?} km: {held:?}");
            }
            let mut damaged = among(&[3.0]);
            damaged.hull_damage = 1_800.0;
            judge(&mut damaged, &limits, true);
            let verdict = evaluate_preflight(&damaged, &limits);
            assert!(!verdict.is_safe());
            let reason = &verdict.reasons()[0];
            assert!(reason.contains("\"Stranger 0\" 3.0 km (assumed Cutting Laser)"), "{reason}");
            assert!(reason.contains("on 300 hull points"), "{reason}");
            assert!(reason.contains("(100% estimated chance of dying)"), "{reason}");
        }
    }

    #[test]
    fn a_ship_that_would_win_a_fight_is_a_reason_to_leave_however_far_away_it_is() {
        let odds = json!({
            "schema": "ghost.duel_policy.v1",
            "us_hull_hp": 2_100.0,
            "ships": {
                "Hammer": {"pilot": "Smith", "hull": 15_000, "loss_as_flown": 0.4},
                "Feather": {"pilot": "Smith", "hull": 900, "loss_as_flown": 0.02}
            }
        });
        let policy = Some(Arc::new(DuelPolicy::from_json_str(&odds.to_string()).unwrap()));
        let limits = SafetyLimits { duel_policy: policy, ..SafetyLimits::default() };
        let seen = |ship: &str, change: fn(&mut SafetySnapshot)| {
            let mut snap = among(&[900.0]);
            (snap.all_players[0].name, snap.all_players[0].ship_name) = ("Smith".into(), ship.into());
            change(&mut snap);
            snap
        };
        for (case, snap, leaves) in [
            ("a stronger ship", seen("Hammer", |_| ()), true),
            ("a weaker one", seen("Feather", |_| ()), false),
            ("another one of the same pilot", seen("Anvil", |_| ()), true),
            ("one of another pilot", seen("Anvil", |snap| snap.all_players[0].name = "Stranger".into()), false),
            ("a friend's", seen("Hammer", |snap| snap.all_players[0].friend = true), false),
            ("odds for another hull", seen("Hammer", |snap| snap.hull_hp = 3_850.0), false),
            ("behind a shield", seen("Hammer", |snap| snap.max_speed = Some(0.0)), false),
        ] {
            for leap_usable in [true, false] {
                let mut snap = snap.clone();
                judge(&mut snap, &limits, leap_usable);
                for verdict in [evaluate_preflight(&snap, &limits), evaluate_inflight(&snap, 0.0, &limits)] {
                    assert_eq!(!verdict.is_safe(), leaves, "{case}: {:?}", verdict.reasons());
                    let why = r#""Smith" (900.0 km) would win a fight against the ship (40% likely)"#;
                    assert!(!leaves || verdict.reasons() == [why], "{case}: {:?}", verdict.reasons());
                }
                let alone = snap.without_opponent("p-0", &limits);
                assert!(company_refusals(&alone, &limits).is_empty(), "{case}, as the opponent in a duel");
            }
        }
    }

    #[test]
    fn a_ship_that_no_way_leads_out_of_the_heat_stays_among_others_only_in_shade() {
        let mut snap = among(&[3.0]);
        (snap.external_k, snap.internal_k, snap.heat_grace, snap.shell_points) = (2.7, 490.0, 0.95, 97.0);
        let mut world = snap.to_world_state(&[]);
        world.threats.known_hostile_evade = true;
        let chain = ghost_world::chain(&world, &Default::default(), &SafetyCalibration::default());
        assert!(stays_in_shade(&chain, &snap, &SafetyLimits::default()));
        snap.external_k = 560.0;
        assert!(!stays_in_shade(&chain, &snap, &SafetyLimits::default()));
    }

    #[test]
    fn a_ship_in_shade_does_not_take_its_temperature_for_that_of_open_space() {
        let mut snap = among(&[]);
        let unknown_k = WorldState::default().sunlit_external_k;
        for (external_k, sunlit_k) in [(2.7, unknown_k), (40.0, 40.0), (681.0, 681.0)] {
            snap.external_k = external_k;
            assert_eq!(snap.to_world_state(&[]).sunlit_external_k, sunlit_k);
        }
    }

    #[test]
    fn a_ship_with_nothing_to_get_away_with_leaves_attackers_only() {
        let bare = json!({"modules": [{"module_id": 1, "name": "Thruster", "online": true}]});
        let undocked = json!({"docked": false, "docking_mode": false});
        let limits = SafetyLimits::default();
        let mut snap = among(&[1.7, 3.0]);
        assert!(!evaluate_preflight(&snap, &limits).is_safe());
        judge_company(&mut snap, &limits, &bare, &undocked);
        assert!(evaluate_preflight(&snap, &limits).is_safe());
        snap.aggressors = snap.all_players[..1].to_vec();
        assert!(!evaluate_preflight(&snap, &limits).is_safe());
    }

    #[tokio::test(start_paused = true)]
    async fn the_ship_has_to_leave_a_player_who_reaches_it_before_a_nearer_one_who_does_not() {
        let here = [500_000.0, 0.0, 0.0];
        let mut game = LeapGame::new(here, [0.0; 3], 0.0);
        let gunner = [500_000.0, 0.0, 30_000.0];
        game.players = vec![("Neighbour", [500_000.0, 20_000.0, 0.0], [0.0; 3]), ("Gunner", gunner, [0.0; 3])];
        let arms = r#"{
            "pilots": {"Gunner": {"Long Gun": 2}},
            "weapons": {"Long Gun": {"range_m": 40000, "damage_by_s": [600, 600, 1200]}}
        }"#;
        let arms = Arc::new(serde_json::from_str(arms).unwrap());
        let limits = SafetyLimits { arms, ..SafetyLimits::default() };
        let snap = read_safety_snapshot(&mut game, &limits).await.unwrap();
        let verdict = evaluate_preflight(&snap, &limits);
        assert!(verdict.reasons()[0].contains("\"Gunner\" 30.0 km with 2 x Long Gun"), "{verdict:?}");
        let mut world = build_live_world_state(&mut game, &snap, &[]).await;
        mark_group_fire(&mut game, &mut world, &snap);
        assert!(world.threats.known_hostile_evade);
        assert!(norm(sub(world.threats.known_hostile_pos.unwrap(), gunner)) < 1.0);
    }

    #[test]
    fn raiders_are_marked_only_where_no_player_has_to_be_left_behind() {
        let ship = |name: &str, npc: bool| NearbyShipSummary {
            ball_id: name.into(),
            npc,
            distance_m: 3_000.0,
            ..NearbyShipSummary::default()
        };
        let group = ["First", "Second", "Third"].map(|name| ship(name, false));
        let group = Exposure::new(&group, &Arms::default(), 2_100.0, 4_000.0);
        let place = Some([500_000.0, 3_000.0, 0.0]);
        let (raider, player) = (NearbyShipSummary { position: place, ..ship("raider", true) }, ship("First", false));
        let raid = |hull| {
            let target = Target { hull_left: hull, hull, ..Target::default() };
            Some(Raid { leap_first: true, ..Raid::new(std::iter::once(raider.clone()), target) })
        };
        let attacks = || vec![raider.clone()];
        for (raid, danger, aggressors, hit_by_another, evade_only_raiders_leap_first) in [
            (raid(0.0), None, vec![], false, [true, true, true]),
            (raid(0.0), None, attacks(), false, [true, true, true]),
            // Raiders who could not kill the ship are no reason to leave by themselves.
            (raid(3_850.0), None, attacks(), false, [false, true, true]),
            (raid(0.0), None, vec![raider.clone(), player.clone()], false, [true, false, false]),
            (raid(0.0), None, attacks(), true, [true, false, false]),
            (raid(0.0), Some(group), attacks(), false, [true, false, true]),
            (None, None, attacks(), false, [false; 3]),
        ] {
            let mut snap = safe_snapshot();
            (snap.raid, snap.danger, snap.aggressors) = (raid, danger, aggressors);
            // This client hears of no events, so somebody else in view may have shot as well.
            snap.all_players = hit_by_another.then(|| player.clone()).into_iter().collect();
            let mut world = WorldState::default();
            mark_group_fire(&mut MockClient::new(), &mut world, &snap);
            let marks = &world.threats;
            let found = [marks.known_hostile_evade, marks.npc_fire_only, marks.leap_first];
            assert_eq!(found, evade_only_raiders_leap_first, "{:?} {hit_by_another}", snap.aggressors);
            assert_eq!(marks.known_hostile_pos, place.filter(|_| marks.npc_fire_only));
        }
    }

    #[test]
    fn the_escape_leaps_away_from_the_ship_that_a_drill_broke_off_from_while_that_is_within_13_km() {
        let limits = SafetyLimits { breaks_off_from: Some("left".into()), ..SafetyLimits::default() };
        let ship = |ball_id: &str, km: f64| NearbyShipSummary {
            ball_id: ball_id.into(),
            npc: true,
            distance_m: km * 1_000.0,
            targeting_me: true,
            ..NearbyShipSummary::default()
        };
        for (aggressors, leaps) in [
            (vec![ship("left", 12.9)], true),
            (vec![ship("other", 5.0), ship("left", 12.9)], true),
            (vec![ship("left", 13.1)], false),
            (vec![ship("other", 5.0)], false),
            (vec![], false),
        ] {
            let mut snap = safe_snapshot();
            snap.aggressors = aggressors;
            let mut world = WorldState::default();
            leap_from_left(&mut world, &snap, &limits);
            assert_eq!(world.threats.leap_first, leaps, "{:?}", snap.aggressors);
        }
    }

    #[tokio::test]
    async fn an_empty_breaks_off_from_marks_no_ship_and_left_only_ends_by_fight_is_over() {
        let empty = SafetyLimits { breaks_off_from: Some(String::new()), ..SafetyLimits::default() };
        let blank_ship = NearbyShipSummary { ball_id: String::new(), distance_m: 5_000.0, ..NearbyShipSummary::default() };
        assert!(!empty.is_left(&blank_ship));

        let mut mock = MockClient::new();
        mock.set_default("get_ship_state", json!({"ball_id": "self-1", "in_space": true, "position": [0.0, 0.0, 0.0], "speed": 0.0}));
        mock.set_default("get_shell_status", json!({"shell_points": 0.0, "shell_points_cap": 100.0}));
        mock.set_default("get_vitals", json!({"hull_hp": 2_100.0, "hull_damage": 0.0, "capacitor": 250.0, "capacitor_capacity": 250.0}));
        mock.set_default("get_temperature", json!({"external": 2.7, "internal": 150.0, "overheat_at": 800.0}));
        mock.set_default("list_ships", json!({"ships": [{"ball_id": "", "npc": true, "type_name": "Frail Mycena", "distance": 5_000.0}]}));
        let snap = read_safety_snapshot(&mut mock, &empty).await.unwrap();
        assert!(snap.aggressors.is_empty(), "empty breaks_off_from marked a ship: {:?}", snap.aggressors);

        // A ship marked only by breaks_off_from starts the fight timer once and ends after FIGHT_OVER at rest.
        let mut fight = Fight::default();
        let mut marked = safe_snapshot();
        marked.left_only = true;
        marked.aggressors = vec![NearbyShipSummary { ball_id: "left".into(), npc: true, distance_m: 70_000.0, targeting_me: true, ..NearbyShipSummary::default() }];
        assert!(!fight.is_over(Duration::from_secs(5), false, &marked, true));
        assert!(!fight.is_over(Duration::from_secs(64), false, &marked, true));
        assert!(fight.is_over(Duration::from_secs(65), false, &marked, true));

        // A real aggressor keeps resetting the timer.
        let mut real = marked.clone();
        real.left_only = false;
        assert!(!fight.is_over(Duration::from_secs(100), false, &real, true));
        assert!(!fight.is_over(Duration::from_secs(159), false, &real, true));
        assert!(!fight.is_over(Duration::from_secs(160), false, &real, true));
    }

    #[test]
    fn an_attack_or_a_lock_counts_however_far_the_ship_could_get() {
        for (attacking_me, targeting_me) in [(true, false), (false, true)] {
            let mut snap = among(&[22.9]);
            snap.all_players[0].attacking_me = attacking_me;
            snap.all_players[0].targeting_me = targeting_me;
            snap.aggressors = snap.all_players.clone();
            let limits = SafetyLimits::default();
            judge(&mut snap, &limits, true);
            assert!(!evaluate_inflight(&snap, 0.0, &limits).is_safe());
            assert!(craft_player_hold(&snap, false, &[]).is_some());
        }
    }

    #[test]
    fn distance_decides_while_the_leap_is_not_ready_or_the_pilot_asks_for_it() {
        let limits = SafetyLimits::default();
        let mut not_ready = among(&[22.9]);
        judge(&mut not_ready, &limits, false);
        let verdict = evaluate_inflight(&not_ready, 0.0, &limits);
        assert!(verdict.reasons()[0].contains("(clearance 25 km)"), "{:?}", verdict.reasons());
        assert!(verdict.reasons()[1].contains("Leap is not ready"), "{:?}", verdict.reasons());
        assert!(craft_player_hold(&not_ready, false, &[]).is_some());

        for (overlay, refused) in [
            ("parked_ok = false", true),
            ("min_player_clearance_m = 30000.0", true),
            ("min_player_clearance_m = 25000.0", false),
            ("parked_ok = true", false),
        ] {
            let overlay: LocalOverlay = toml::from_str(overlay).unwrap();
            let limits = overlay.tighten_limits(SafetyLimits::default());
            let mut snap = among(&[22.9]);
            judge(&mut snap, &limits, true);
            let verdict = evaluate_inflight(&snap, 0.0, &limits);
            assert_eq!(!verdict.is_safe(), refused, "{overlay:?}: {:?}", verdict.reasons());
        }
    }

    #[test]
    fn the_leap_is_ready_when_it_can_start_and_has_the_charge_to_get_clear() {
        let dock = |docked: bool, docking: bool| json!({"docked": docked, "docking_mode": docking});
        let (ready, free) = (abilities(true, "Leap Twin Booster"), dock(false, false));
        assert_eq!(leap_out_now(&ready, &free, 40.0), Some(4_000.0));
        let slower = leap_out_now(&abilities(true, "Leap Booster"), &free, 40.0).unwrap();
        assert!((slower - 4_000.0 * 2.0 / 6.5).abs() < 1e-6, "{slower}");
        assert_eq!(leap_out_now(&ready, &free, 39.0), None);
        assert_eq!(leap_out_now(&ready, &dock(true, false), 250.0), None);
        assert_eq!(leap_out_now(&ready, &dock(false, true), 250.0), None);
        assert_eq!(leap_out_now(&abilities(false, "Leap Twin Booster"), &free, 250.0), None);
        assert_eq!(leap_out_now(&abilities(true, "Thruster"), &free, 250.0), None);
    }

    #[tokio::test(start_paused = true)]
    async fn a_look_asks_about_the_leap_only_beside_a_player_or_dangerous_raiders() {
        let default = SafetyLimits::default;
        let (stands, flees) =
            (SafetyLimits { stands_raiders: true, ..default() }, SafetyLimits { flee_raiders: true, ..default() });
        for (player_km, raiders, attack, limits, asked) in [
            (None, 0, false, default(), 0),
            (Some(140.0), 0, false, default(), 1),
            (Some(22.9), 0, false, default(), 1),
            // Raiders matter to a mission that goes by what they could do, and to each that they attack.
            (None, 8, false, default(), 0),
            (None, 8, true, default(), 1),
            (None, 8, false, stands.clone(), 1),
            (None, 8, false, flees, 1),
            (None, 1, true, stands, 0),
        ] {
            let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
            let beside = |km: f64| [500_000.0, km * 1_000.0, 0.0];
            game.players = player_km.map(|km| ("Drifter", beside(km), [0.0; 3])).into_iter().collect();
            game.raiders = vec![("Shambler", beside(5.0), [0.0; 3]); raiders];
            game.attackers = if attack { vec!["Shambler"] } else { vec![] };
            let snap = read_safety_snapshot(&mut game, &limits).await.unwrap();
            let calls = game.calls.get("list_abilities").copied().unwrap_or_default();
            assert_eq!(calls, asked, "{player_km:?} km, {raiders} raiders, {attack}, {limits:?}");
            assert_eq!([snap.leap_out_mps.is_some(), snap.danger.is_some()], [asked > 0; 2]);
            assert_eq!(snap.raid.is_some_and(|raid| raid.leap_first), raiders == 8 && (attack || limits.flee_raiders));
        }
    }

    /// The first cast after a landing takes longer to come, and the ship has to live that long.
    #[tokio::test(start_paused = true)]
    async fn a_ship_that_has_just_landed_stands_fewer_raiders() {
        let limits = SafetyLimits { stands_raiders: true, ..SafetyLimits::default() };
        for (since_s, stands) in [(None, true), (Some(1.0), false), (Some(21.0), true)] {
            let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
            game.strip();
            game.raiders = vec![("Shambler", [500_000.0, 5_000.0, 0.0], [0.0; 3]); 4];
            game.pass(100.0).await;
            game.landed_s = since_s.map_or(f64::NEG_INFINITY, |since_s| game.time_s - since_s);
            let snap = read_safety_snapshot(&mut game, &limits).await.unwrap();
            assert_eq!(snap.stands_raiders, stands, "{since_s:?} s after a landing, {:?}", snap.since_landing_s);
        }
    }

    #[test]
    fn inflight_aborts_on_hull_damage_or_sunlit_heat() {
        let limits = SafetyLimits::default();
        let mut snap = safe_snapshot();
        snap.hull_damage = 42.0;
        snap.external_k = 620.0;
        snap.internal_k = 460.0;
        let verdict = evaluate_inflight(&snap, 0.0, &limits);
        assert!(!verdict.is_safe());
        assert_eq!(verdict.reasons().len(), 2);
    }

    #[test]
    fn craft_player_hold_shrinks_parked_neutral_clearance_in_verified_shade() {
        let mut shaded = safe_snapshot();
        shaded.external_k = 2.7;
        let neutral = |dist: f64, speed: f64| NearbyShipSummary {
            pilot_id: None,
            ball_id: "p-1".into(),
            name: "Neutral".into(),
            ship_name: String::new(),
            type_name: "Reflex".into(),
            npc: false,
            distance_m: dist,
            speed_mps: speed,
            speed_known: true,
            targeting_me: false,
            attacking_me: false,
            attacks_from_afar: false,
            position: None,
            friend: false,
            tribe_member: false,
            empty_hull: false,
            target_shield: None,
        };

        // Parked neutral at 31.8 km in verified shade (< 50 K): allowed (> 25 km).
        shaded.nearby_players = vec![neutral(31_850.0, 0.0)];
        assert!(craft_player_hold(&shaded, false, &[]).is_none());

        // Parked neutral at 20 km in verified shade: held (<= 25 km).
        shaded.nearby_players = vec![neutral(20_000.0, 0.0)];
        assert!(craft_player_hold(&shaded, false, &[]).is_some());

        // Moving neutral at 60 km in verified shade: held (<= 100 km).
        shaded.nearby_players = vec![neutral(60_000.0, 45.0)];
        assert!(craft_player_hold(&shaded, false, &[]).is_some());

        // Parked neutral at 31.8 km in sunlight: held (100 km rule outside verified shade).
        let mut sunlit = shaded.clone();
        sunlit.external_k = 620.0;
        sunlit.nearby_players = vec![neutral(31_850.0, 0.0)];
        assert!(craft_player_hold(&sunlit, false, &[]).is_some());

        // Listed hostile at 200 km in verified shade: held at any range.
        shaded.nearby_players = vec![neutral(200_000.0, 0.0)];
        assert!(craft_player_hold(&shaded, false, &["Neutral".into()]).is_some());
    }

    #[test]
    fn staggered_poll_cache_backs_off_while_parked_and_wakes_on_object_event() {
        let mut cache = StaggeredPollCache::new();
        let mut nearby_polls = 0usize;
        let mut cargo_polls = 0usize;
        for _ in 0..20 {
            let (n, c) = cache.plan_refresh(0.0);
            if n {
                nearby_polls += 1;
                cache.record_nearby(json!({"objects": []}));
            }
            if c {
                cargo_polls += 1;
                cache.record_cargo(json!({"items": []}));
            }
        }
        assert!(nearby_polls <= 2, "parked nearby polls={nearby_polls}");
        assert!(cargo_polls <= 3, "parked cargo polls={cargo_polls}");

        cache.notify_object_event();
        let mut woke = false;
        for _ in 0..3 {
            let (n, _) = cache.plan_refresh(0.0);
            if n {
                woke = true;
                cache.record_nearby(json!({"objects": []}));
                break;
            }
        }
        assert!(woke, "object event must wake list_nearby within 3 ticks");
    }

    #[tokio::test(start_paused = true)]
    async fn the_temperature_is_read_again_only_when_it_can_have_changed() {
        /// Temperature readings in five looks, `every_s` apart.
        async fn readings(game: &mut LeapGame, every_s: f64) -> usize {
            let count = |game: &LeapGame| game.calls.get("get_temperature").copied().unwrap_or(0);
            let before = count(game);
            let mut cache = StaggeredPollCache::new();
            for _ in 0..5 {
                game.pass(every_s).await;
                read_live_tick_batch(game, &SafetyLimits::default(), &mut cache).await.unwrap();
            }
            count(game) - before
        }
        let ship = |ball_id: &str, attacking: bool| {
            json!({"ships": [{"ball_id": ball_id, "npc": true, "attacking_me": attacking}]})
        };

        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        assert_eq!(readings(&mut game, 0.95).await, 1, "at rest in the shade");
        assert_eq!(readings(&mut game, 0.95).await, 0, "still there");
        assert_eq!(readings(&mut game, 0.95).await, 1, "still there after 10 s");
        // A cast or a jump has brought the ship elsewhere.
        game.position[1] += 9e9;
        assert_eq!(readings(&mut game, 0.95).await, 1, "at rest somewhere else");
        game.mock.set_default("list_ships", ship("raider-1", false));
        assert_eq!(readings(&mut game, 0.95).await, 0, "watched");
        game.mock.set_default("list_ships", ship("raider-1", true));
        assert_eq!(readings(&mut game, 0.95).await, 5, "attacked");
        game.mock.set_default("list_ships", ship("raider-1", false));
        // The only rock is far away, so the ship is in sunlight.
        game.position[1] += 9e9;
        game.rock = Some(([400_000.0, 0.0, 0.0], 300.0));
        assert_eq!(readings(&mut game, 0.95).await, 5, "in sunlight");

        // A ship on its way has a reading a second, however often it looks.
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        game.call("fly_to", json!({"x": 0.0, "y": 0.0, "z": 0.0, "distance": 50.0})).await.unwrap();
        game.pass(5.0).await;
        assert_eq!(readings(&mut game, 0.25).await, 2, "under way");
        // Where it comes to rest, a reading from the way no longer counts.
        let on_the_way = game.calls["get_temperature"];
        game.call("stop", json!({})).await.unwrap();
        game.velocity = [0.0; 3];
        game.position[0] -= 100.0;
        read_safety_snapshot(&mut game, &SafetyLimits::default()).await.unwrap();
        assert_eq!(game.calls["get_temperature"], on_the_way + 1, "come to rest");

        // While internal temperature is actively cooling/changing at rest in shade, polls every ~2 s
        // instead of holding for 10 s, then settles back to 10 s once temperature stabilizes.
        let mut cooling = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        cooling.ship.internal_k = 120.0;
        let mut cache = StaggeredPollCache::new();
        read_live_tick_batch(&mut cooling, &SafetyLimits::default(), &mut cache).await.unwrap();
        cooling.pass(10.5).await;
        cooling.ship.internal_k = 115.0; // changed -> sets changing = true
        read_live_tick_batch(&mut cooling, &SafetyLimits::default(), &mut cache).await.unwrap();
        let before = cooling.calls["get_temperature"];
        cooling.pass(2.1).await;
        cooling.ship.internal_k = 112.0; // still changing after 2.1 s
        read_live_tick_batch(&mut cooling, &SafetyLimits::default(), &mut cache).await.unwrap();
        assert_eq!(cooling.calls["get_temperature"], before + 1, "polls every 2 s while changing");
        cooling.pass(2.1).await; // now steady at 112.0 -> reads once and clears changing
        read_live_tick_batch(&mut cooling, &SafetyLimits::default(), &mut cache).await.unwrap();
        let settled = cooling.calls["get_temperature"];
        cooling.pass(2.5).await; // settled -> holds for 10 s
        read_live_tick_batch(&mut cooling, &SafetyLimits::default(), &mut cache).await.unwrap();
        assert_eq!(cooling.calls["get_temperature"], settled, "returns to 10 s once steady");
    }

    #[tokio::test]
    async fn staggered_cache_caches_suns_modules_and_occluder_shapes_across_ticks() {
        let mut client = gmind_client::MockClient::new();
        client.set_default(
            "get_ship_state",
            json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 42, "position": [10_000.0, 0.0, 0.0], "speed": 0.0}),
        );
        client.set_default(
            "get_temperature",
            json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
        );
        client.set_default(
            "get_shell_status",
            json!({"shell_points": 2.0, "shell_points_cap": 100.0}),
        );
        client.set_default(
            "get_vitals",
            json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 250.0, "fuel": 400.0}),
        );
        client.set_default("list_ships", json!({"ships": []}));
        client.set_default("get_dock_status", json!({"docked": false, "docking_mode": false}));
        client.set_default("get_flight_input", json!({"guided": {"flight": null}}));
        client.set_default("get_cast_status", json!({"plotted": false}));
        client.set_default("list_abilities", json!({"ship_powered": true, "abilities": []}));
        client.set_default(
            "list_landmarks",
            json!({"landmarks": [{"kind": "Sun", "position": [0.0, 0.0, 0.0]}]}),
        );
        client.set_default("list_modules", json!({"modules": []}));
        client.set_default("list_cargo", json!({"items": []}));
        client.set_default(
            "list_nearby",
            json!({"objects": [
                {"ball_id": "ast-1", "category_name": "Asteroid", "type_name": "Silicate", "distance": 1_200.0},
                {"ball_id": "ast-2", "category_name": "Asteroid", "type_name": "Silicate", "distance": 2_400.0}
            ]}),
        );
        client.set_default(
            "get_direction",
            json!({"direction": [1.0, 0.0, 0.0], "centre_distance": 1_400.0, "distance": 1_200.0}),
        );
        client.set_default("get_collision_shapes", json!({"shapes": []}));

        let limits = SafetyLimits::default();
        let overlay = LocalOverlay::default();
        let mut cache = StaggeredPollCache::new();

        for _ in 0..10 {
            let (snap, extras) = read_live_tick_batch(&mut client, &limits, &mut cache)
                .await
                .unwrap();
            let ws = build_live_world_state_from_tick(&mut client, &snap, &extras, &overlay, &mut cache)
                .await;
            assert_eq!(ws.occluders.len(), 2);
            assert_eq!(ws.suns.len(), 1);
            assert!(extras.dock_status.is_some(), "cached dock_status must stay populated");
            assert!(cache.cached_flight_input.is_some(), "cached flight_input must stay populated");
            assert!(extras.abilities.is_some(), "cached abilities must stay populated");
        }

        let count = |cmd: &str| client.history().iter().filter(|c| c.command == cmd).count();
        assert_eq!(count("get_ship_state"), 11, "at every tick, and once where the covers were placed");
        assert_eq!(count("get_cast_status"), 0, "only an escape needs the cast status");
        assert!(
            (2..=4).contains(&count("get_flight_input")),
            "idle get_flight_input must stagger across 10 ticks, got {}",
            count("get_flight_input")
        );
        assert!(
            (2..=3).contains(&count("get_dock_status")),
            "idle get_dock_status must stagger across 10 ticks, got {}",
            count("get_dock_status")
        );
        assert!(
            (2..=3).contains(&count("list_abilities")),
            "idle list_abilities must stagger across 10 ticks, got {}",
            count("list_abilities")
        );
        assert_eq!(count("get_beam_state"), 0, "must skip get_beam_state when no laser is fitted");
        assert_eq!(count("list_landmarks"), 1, "suns must be cached per system");
        assert_eq!(count("list_modules"), 1, "modules must be cached across ticks");
        assert_eq!(count("get_direction"), 2, "static occluder directions must be cached by ball_id");
        assert_eq!(count("get_collision_shapes"), 2, "static occluder collision shapes must be queried once per ball_id");
        assert!(
            client.history().len() <= 80,
            "10 idle ticks must stay well under Ghost Protocol's 20 req/s cap (~7-8 req/s), got {}",
            client.history().len()
        );
    }

    #[tokio::test(start_paused = true)]
    async fn a_cover_seen_at_the_speed_of_a_leap_is_placed_from_where_the_ship_was_then() {
        let rock = [500_000.0, 0.0, 40_000.0];
        let mut game = LeapGame::new([500_000.0, 2_000.0, 0.0], [0.0; 3], 0.0);
        (game.rock, game.velocity, game.reply_gap_s) = (Some((rock, 60.0)), [0.0, 0.0, 6_000.0], 0.02);
        let mut cache = StaggeredPollCache::new();
        let limits = SafetyLimits::default();
        let (snap, extras) = read_live_tick_batch(&mut game, &limits, &mut cache).await.unwrap();
        let overlay = LocalOverlay::default();
        let ws = build_live_world_state_from_tick(&mut game, &snap, &extras, &overlay, &mut cache).await;
        // From one reply to the next the ship flies 120 m, and more than 400 m since the look before.
        let off_m = norm(sub(ws.occluders[0].pos, rock));
        assert!(off_m < 130.0, "{off_m:.0} m off");
    }

    #[tokio::test]
    async fn live_tick_batch_passes_cached_beam_module_id_when_laser_fitted() {
        let mut client = gmind_client::MockClient::new();
        client.set_default(
            "get_ship_state",
            json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 42, "position": [0.0, 0.0, 0.0], "speed": 0.0}),
        );
        client.set_default(
            "get_temperature",
            json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
        );
        client.set_default(
            "get_shell_status",
            json!({"shell_points": 2.0, "shell_points_cap": 100.0}),
        );
        client.set_default(
            "get_vitals",
            json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 250.0, "fuel": 400.0}),
        );
        client.set_default("list_ships", json!({"ships": []}));
        client.set_default("get_dock_status", json!({"docked": false, "docking_mode": false}));
        client.set_default("get_flight_input", json!({"guided": {"flight": null}}));
        client.set_default("get_cast_status", json!({"plotted": false}));
        client.set_default("list_abilities", json!({"ship_powered": true, "abilities": []}));
        client.set_default("get_beam_state", json!({"firing": true}));
        client.set_default("list_landmarks", json!({"landmarks": []}));
        client.set_default("list_cargo", json!({"items": []}));
        client.set_default("list_nearby", json!({"objects": []}));
        client.set_default(
            "list_modules",
            json!({"modules": [{"module_id": 4242, "type_name": "Cutting Laser"}]}),
        );

        let limits = SafetyLimits::default();
        let overlay = LocalOverlay::default();
        let mut cache = StaggeredPollCache::new();

        // Tick 1 primes list_modules without calling empty get_beam_state; tick 2 polls module_id 4242.
        let (snap1, extras1) = read_live_tick_batch(&mut client, &limits, &mut cache)
            .await
            .unwrap();
        assert!(cache.cached_beam_state.is_none());
        let _ = build_live_world_state_from_tick(&mut client, &snap1, &extras1, &overlay, &mut cache)
            .await;
        assert_eq!(cache.cached_beam_module_id, Some(json!(4242)));

        read_live_tick_batch(&mut client, &limits, &mut cache).await.unwrap();
        assert_eq!(cache.cached_beam_state, Some(json!({"firing": true})));
        let beam_calls: Vec<_> = client
            .history()
            .iter()
            .filter(|c| c.command == "get_beam_state")
            .collect();
        assert_eq!(beam_calls.len(), 1);
        assert_eq!(beam_calls[0].arguments, json!({"module_id": 4242}));
    }

    #[tokio::test]
    async fn player_positions_resolved_from_get_direction_instead_of_own_ship_pos() {
        let mut client = gmind_client::MockClient::new();
        let ship_pos = [1_000_000.0, 2_000_000.0, 3_000_000.0];
        client.set_default(
            "get_ship_state",
            json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 42, "position": ship_pos, "speed": 0.0}),
        );
        client.set_default(
            "get_temperature",
            json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
        );
        client.set_default(
            "get_shell_status",
            json!({"shell_points": 2.0, "shell_points_cap": 100.0}),
        );
        client.set_default(
            "get_vitals",
            json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 250.0, "fuel": 400.0}),
        );
        client.set_default(
            "list_ships",
            json!({"ships": [
                {"ball_id": "p-near", "npc": false, "pilot_name": "UnknownPilot", "distance": 12_000.0, "speed": 250.0},
                {"ball_id": "p-far-hunter", "npc": false, "pilot_name": "KnownHunter", "distance": 80_000.0, "speed": 10.0}
            ]}),
        );
        client.push_reply(
            "get_direction",
            json!({"direction": [0.0, 1.0, 0.0], "centre_distance": 12_030.0, "distance": 12_000.0}),
        );
        client.push_reply(
            "get_direction",
            json!({"direction": [0.0, 0.0, -1.0], "centre_distance": 80_030.0, "distance": 80_000.0}),
        );
        client.set_default("list_landmarks", json!({"landmarks": []}));
        client.set_default("list_cargo", json!({"items": []}));
        client.set_default("list_nearby", json!({"objects": []}));
        client.set_default("list_modules", json!({"modules": []}));

        let overlay: LocalOverlay = toml::from_str(
            r#"
[[pilot_profiles]]
name = "KnownHunter"
tier = "hunter"
"#,
        )
        .unwrap();
        let limits = SafetyLimits::default();
        let mut cache = StaggeredPollCache::new();
        let (snap, extras) = read_live_tick_batch(&mut client, &limits, &mut cache)
            .await
            .unwrap();
        let ws = build_live_world_state_from_tick(&mut client, &snap, &extras, &overlay, &mut cache)
            .await;

        assert_eq!(ws.nearby_players.len(), 2);
        let near = ws.nearby_players.iter().find(|p| p.ball_id == "p-near").unwrap();
        assert_ne!(near.pos, ship_pos, "player pos must never collapse onto own ship pos");
        assert!((near.pos[1] - (ship_pos[1] + 12_030.0)).abs() < 1e-3);

        let hunter = ws
            .nearby_players
            .iter()
            .find(|p| p.ball_id == "p-far-hunter")
            .unwrap();
        assert!((hunter.pos[2] - (ship_pos[2] - 80_030.0)).abs() < 1e-3);
    }

    #[test]
    fn ignores_unpiloted_empty_hulls_while_keeping_piloted_ships_and_aggressors() {
        let limits = SafetyLimits::default();
        let snap = snapshot_from_values(
            &json!({"in_space": true, "ball_id": "self-1", "position": [0.0, 0.0, 0.0]}),
            &json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
            &json!({"shell_points": 2.0, "shell_points_cap": 100.0}),
            &json!({"hull_hp": 2000.0, "hull_damage": 0.0}),
            &json!({
                "ships": [
                    {"ball_id": "empty-1", "npc": false, "pilot_id": null, "name": "Empty Hull A", "type_name": "Assembly", "distance": 120.0, "speed": 0.0},
                    {"ball_id": "empty-2", "npc": false, "pilot_id": null, "name": "Empty Hull B", "type_name": "Assembly", "distance": 2_100.0, "speed": 0.0},
                    {"ball_id": "piloted-1", "npc": false, "pilot_id": 9001, "pilot_name": "LivePilot", "distance": 12_000.0, "speed": 0.0},
                    {"ball_id": "turret-1", "npc": false, "pilot_id": null, "name": "HostileDrone", "distance": 4_000.0, "attacking_me": true}
                ]
            }),
            &limits,
        );
        assert_eq!(snap.nearby_players.len(), 2);
        assert!(snap.nearby_players.iter().any(|p| p.ball_id == "piloted-1"));
        assert!(snap.nearby_players.iter().any(|p| p.ball_id == "turret-1"));
        assert!(!snap.all_players.iter().any(|p| p.ball_id == "empty-1"));
        assert!(!snap.all_players.iter().any(|p| p.ball_id == "empty-2"));
    }

    #[tokio::test(start_paused = true)]
    async fn a_ship_stays_what_it_was_when_its_details_drop_out() {
        // Two ways in which the game has listed a ship that it told nothing of.
        let untold = |ball_id: &str, distance: f64, attacks: bool| {
            json!({"ball_id": ball_id, "type_name": "", "name": "", "npc": false, "owner_id": 0, "owner_name": "",
                "pilot_id": null, "pilot_name": null, "resolved": true, "distance": distance, "attacking_me": attacks})
        };
        let unresolved = |ball_id: &str, distance: f64| {
            json!({"ball_id": ball_id, "type_name": null, "name": null, "npc": null, "owner_id": null,
                "owner_name": null, "pilot_id": null, "pilot_name": null, "resolved": false, "distance": distance})
        };
        let told = |ball_id: &str, kind: &str, pilot: Option<&str>| {
            json!({"ball_id": ball_id, "type_name": kind, "name": "", "npc": kind == "Husk", "owner_id": 9_002,
                "owner_name": "", "pilot_id": pilot.map(|_| 9_001), "pilot_name": pilot, "resolved": true,
                "distance": 90_000.0})
        };
        let looks = [
            vec![
                told("raider", "Husk", None),
                told("player", "Assembly", Some("Stranger")),
                told("hull", "Assembly", None),
                told("boarded", "Assembly", None),
            ],
            vec![told("boarded", "Assembly", Some("Boarder"))],
            vec![
                untold("raider", 8_600.0, true),
                untold("hull", 9_000.0, false),
                untold("boarded", 19_000.0, false),
                untold("player", 20_000.0, false),
                untold("new", 21_000.0, false),
                unresolved("newer", 22_000.0),
            ],
        ];
        let limits = SafetyLimits { flee_raiders: true, ..SafetyLimits::default() };
        for of_daemon in [false, true] {
            let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
            let mut cache = StaggeredPollCache::new();
            let mut last = None;
            for ships in &looks {
                game.mock.set_default("list_ships", json!({"ships": ships}));
                game.pass(1.0).await;
                last = Some(if of_daemon {
                    read_live_tick_batch(&mut game, &limits, &mut cache).await.unwrap().0
                } else {
                    read_safety_snapshot(&mut game, &limits).await.unwrap()
                });
            }
            let snap = last.unwrap();
            let players: Vec<_> = snap.all_players.iter().map(|p| (p.ball_id.as_str(), p.name.as_str())).collect();
            let expected = [("boarded", "Boarder"), ("player", "Stranger"), ("new", ""), ("newer", "")];
            assert_eq!(players, expected, "{of_daemon}");
            let attacker = &snap.aggressors[0];
            assert_eq!((attacker.npc, attacker.label(), attacker.distance_m), (true, "Husk", 8_600.0), "{of_daemon}");
            assert_eq!(snap.raid.unwrap().raiders, snap.aggressors, "{of_daemon}");
        }
    }

    #[test]
    fn a_ship_counts_as_flown_by_somebody_else_until_the_game_tells_otherwise() {
        const ME: u64 = 777_001;
        for (what, entry, is_flown) in [
            ("a player", json!({"type_name": "Assembly", "npc": false, "pilot_id": 9_001, "owner_id": 9_001}), true),
            ("somebody in one of our hulls", json!({"type_name": "Assembly", "pilot_id": 9_001, "owner_id": ME}), true),
            ("an empty hull", json!({"type_name": "Assembly", "npc": false, "pilot_id": null, "owner_id": 9_001}), false),
            ("another hull of ours", json!({"type_name": "Assembly", "npc": false, "pilot_id": ME}), false),
            ("one of ours that the game says little of", json!({"npc": false, "owner_id": ME}), false),
            ("a raider", json!({"type_name": "Husk", "npc": true, "pilot_id": null}), false),
            ("a ship without details", json!({"type_name": "", "npc": false, "pilot_id": null, "owner_id": 0}), true),
            ("one of which nothing is known", json!({"type_name": null, "npc": null, "pilot_id": null}), true),
        ] {
            assert_eq!(is_flown_by_another(&entry, Some(ME)), is_flown, "{what}");
        }
    }

    #[test]
    fn ignores_own_character_parked_hulls_reporting_self_pilot_or_owner_id() {
        let limits = SafetyLimits {
            self_character_id: Some(777_001),
            ..SafetyLimits::default()
        };
        let snap = snapshot_from_values(
            &json!({"in_space": true, "ball_id": "self-active", "position": [0.0, 0.0, 0.0]}),
            &json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
            &json!({"shell_points": 2.0, "shell_points_cap": 100.0}),
            &json!({"hull_hp": 2000.0, "hull_damage": 0.0}),
            &json!({
                "ships": [
                    {"ball_id": "own-crowned-hull", "npc": false, "owner_id": 777_001, "pilot_id": 777_001, "pilot_name": "SelfPilot", "distance": 2_400.0, "speed": 0.0},
                    {"ball_id": "own-unpiloted", "npc": false, "owner_id": 777_001, "pilot_id": null, "name": "OwnDepot", "distance": 1_200.0, "speed": 0.0},
                    {"ball_id": "other-player", "npc": false, "owner_id": 888_002, "pilot_id": 888_002, "pilot_name": "OtherPilot", "distance": 15_000.0, "speed": 0.0}
                ]
            }),
            &limits,
        );
        assert_eq!(snap.nearby_players.len(), 1);
        assert_eq!(snap.nearby_players[0].ball_id, "other-player");
        assert!(!snap.all_players.iter().any(|p| p.ball_id == "own-crowned-hull"));
        assert!(!snap.all_players.iter().any(|p| p.ball_id == "own-unpiloted"));
    }

    #[test]
    fn weapon_overheating_under_raider_fire_in_cold_space_drops_stands_raiders_and_leaps_first() {
        let cairds: Vec<Value> = (0..25)
            .map(|i| {
                json!({
                    "ball_id": format!("caird-{i}"),
                    "type_name": "Caird",
                    "npc": true,
                    "distance": 3_500.0,
                    "targeting_me": true,
                    "attacking_me": true
                })
            })
            .collect();
        let limits = SafetyLimits { stands_raiders: true, ..SafetyLimits::default() };
        // Cold space (21.9 K), large hull (5,677 HP) where Raid death_chance is ~0%, but weapon fire cooked
        // internal_k above overheat_at (500 K) to 633.7 K.
        let mut snap = snapshot_from_values(
            &json!({"in_space": true, "ball_id": "self", "position": [0.0, 0.0, 0.0]}),
            &json!({"external": 21.9, "internal": 633.7, "overheat_at": 500.0}),
            &json!({"shell_points": 0.0, "shell_points_cap": 100.0}),
            &json!({"hull_hp": 5_677.0, "hull_damage": 592.0, "capacitor": 250.0, "capacitor_capacity": 250.0}),
            &json!({"ships": cairds}),
            &limits,
        );
        assert!(snap.raiders_are_dangerous, "weapon overheat under raider fire must mark raiders dangerous");
        assert!(!snap.stands_raiders, "weapon overheat under raider fire must drop stands_raiders");
        assert_eq!(snap.aggressors.len(), 25, "attacking raiders must count as aggressors once overheated");

        // When a Leap is available, weapon overheating sets leap_first, must_leave, and mark_raid consistently.
        snap.leap_out_mps = Some(4_000.0);
        snap.judge_raiders(&limits);
        let raid = snap.raid.as_ref().expect("raid summary present");
        assert!(raid.weapon_overheated);
        assert!(raid.must_leave(), "weapon_overheated must make raid.must_leave() true for logs and mark_raid");
        assert!(raid.leap_first, "overheated raider escape must Leap clear first");
        let mut world = WorldState::default();
        mark_raid(&mut MockClient::new(), &mut world, &snap);
        assert!(world.threats.known_hostile_evade);
        assert!(world.threats.npc_fire_only);
        assert!(world.threats.leap_first);

        // An unarmed Dowser targeting an overheated ship (for example cooling after a hot cast) must not trigger
        // a weapon-overheat escape.
        let unarmed_only = snapshot_from_values(
            &json!({"in_space": true, "ball_id": "self", "position": [0.0, 0.0, 0.0]}),
            &json!({"external": 21.9, "internal": 633.7, "overheat_at": 500.0}),
            &json!({"shell_points": 0.0, "shell_points_cap": 100.0}),
            &json!({"hull_hp": 5_677.0, "hull_damage": 0.0}),
            &json!({"ships": [
                {"ball_id": "dowser-1", "type_name": "Dowser", "npc": true, "distance": 3_500.0, "targeting_me": true, "attacking_me": true}
            ]}),
            &limits,
        );
        assert!(unarmed_only.stands_raiders);
        assert!(!unarmed_only.raiders_are_dangerous);
        assert!(unarmed_only.raid.as_ref().is_none_or(|r| !r.weapon_overheated && !r.must_leave()));

        // Below overheat_at (139.8 K) with no Heat triggered, hull-only Raid still decides.
        let cool = snapshot_from_values(
            &json!({"in_space": true, "ball_id": "self", "position": [0.0, 0.0, 0.0]}),
            &json!({"external": 21.9, "internal": 139.8, "overheat_at": 500.0}),
            &json!({"shell_points": 0.0, "shell_points_cap": 100.0}),
            &json!({"hull_hp": 5_677.0, "hull_damage": 0.0}),
            &json!({"ships": cairds}),
            &limits,
        );
        assert!(cool.stands_raiders);
        assert!(cool.aggressors.is_empty());
    }

    #[tokio::test(start_paused = true)]
    async fn shielded_non_aggressor_rejects_moving_or_expired_power_and_see_who_attacks_marks_all_players() {
        use crate::shields::{ShieldState, TargetShieldReading};
        let raised = |power_left_s: Option<f64>| TargetShieldReading {
            state: ShieldState::Raised,
            age_s: Some(1.0),
            power_left_s,
            read_ms: Some(1_000),
            power_until_ms: None,
        };
        let mut ship = NearbyShipSummary::read(&json!({
            "ball_id": "200",
            "pilot_name": "Bystander",
            "npc": false,
            "distance": 45_000.0,
            "speed": 0.0
        }));
        ship.target_shield = Some(raised(Some(120.0)));
        assert!(ship.is_shielded_non_aggressor());

        // Moving (> 5 m/s) disproves a lagging Raised shield reading.
        ship.speed_mps = 12.0;
        assert!(!ship.is_shielded_non_aggressor());
        ship.speed_mps = 0.0;

        // Depleted shield power (<= 0 s) disproves a lagging Raised shield reading.
        ship.target_shield = Some(raised(Some(0.0)));
        assert!(!ship.is_shielded_non_aggressor());

        // see_who_attacks restores a let-go attacker onto BOTH snap.aggressors and snap.all_players,
        // clearing is_shielded_non_aggressor on snap.all_players and rejudging danger/stronger.
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        game.landed_s = -1_000.0;
        game.signals.ingest(&json!({"event": "attacked_by", "payload": {"ball_id": "200"}}), None);
        let limits = SafetyLimits { stands_raiders: true, ..SafetyLimits::default() };
        let mut snap = snapshot_from_values(
            &json!({"in_space": true, "ball_id": "self", "position": [0.0, 0.0, 0.0]}),
            &json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
            &json!({"shell_points": 0.0, "shell_points_cap": 100.0}),
            &json!({"hull_hp": 2_000.0, "hull_damage": 0.0}),
            &json!({"ships": [
                {"ball_id": "200", "pilot_name": "Bystander", "npc": false, "distance": 20_000.0, "speed": 0.0}
            ]}),
            &limits,
        );
        snap.leap_out_mps = Some(4_000.0);
        snap.all_players[0].target_shield = Some(raised(Some(120.0)));
        rejudge_company(&mut snap, &limits);
        assert!(snap.danger.as_ref().is_some_and(|d| d.attackers.is_empty()));

        see_who_attacks(&mut game, &mut snap, &limits);
        assert!(snap.all_players[0].targeting_me, "let-go attacker must be marked on all_players");
        assert!(!snap.all_players[0].is_shielded_non_aggressor());
        assert!(snap.aggressors.iter().any(|a| a.ball_id == "200"));
        assert!(snap.danger.as_ref().is_some_and(|d| d.counts("200")), "rejudge_company must include restored attacker");

        // Tick-1 defensive duel promotion: rejudge_company with in_fight = true clears a 25% stronger opponent
        // while keeping a >50% stronger opponent.
        let duel_policy: Arc<DuelPolicy> = Arc::new(
            serde_json::from_value(json!({
                "schema": "ghost.duel_policy.v1",
                "us_hull_hp": 2000.0,
                "ships": {
                    "Moderate": { "pilot": "Moderate", "loss_as_flown": 0.25 },
                    "Heavy": { "pilot": "Heavy", "loss_as_flown": 0.70 }
                }
            }))
            .unwrap(),
        );
        let mut p_limits = SafetyLimits { duel_policy: Some(duel_policy), ..SafetyLimits::default() };
        let mut p_snap = snapshot_from_values(
            &json!({"in_space": true, "ball_id": "self", "position": [0.0, 0.0, 0.0]}),
            &json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
            &json!({"shell_points": 0.0, "shell_points_cap": 100.0}),
            &json!({"hull_hp": 2_000.0, "hull_damage": 0.0}),
            &json!({"ships": [
                {"ball_id": "300", "pilot_name": "Moderate", "npc": false, "distance": 25_000.0, "speed": 0.0, "attacking_me": true}
            ]}),
            &p_limits,
        );
        p_snap.leap_out_mps = Some(4_000.0);
        rejudge_company(&mut p_snap, &p_limits);
        assert_eq!(p_snap.stronger.len(), 1, "peacetime 10% threshold flags 25% attacker");
        p_limits.in_fight = true;
        rejudge_company(&mut p_snap, &p_limits);
        assert!(p_snap.stronger.is_empty(), "in_fight 50% threshold clears 25% attacker");
    }

    #[tokio::test]
    async fn build_live_world_state_includes_supply_station_from_overview_as_occluder() {
        let mut client = MockClient::new();
        client.set_default("list_suns", json!({"suns": [{"position": [0.0, 0.0, 0.0]}]}));
        client.set_default("list_modules", json!({"modules": []}));
        client.set_default("list_abilities", json!({"modules": [], "ship_powered": true}));
        client.set_default("list_nearby", json!({"objects": []}));
        client.set_default(
            "list_overview",
            json!({"objects": [{
                "ball_id": "9001",
                "type_name": "Supply Station",
                "group_name": "Large Collidable Object",
                "distance": 4_200.0
            }]}),
        );
        client.set_default(
            "get_ship_state",
            json!({"in_space": true, "position": [500_000.0, 0.0, 0.0], "speed": 0.0}),
        );
        client.set_default(
            "get_direction",
            json!({
                "distance": 4_200.0,
                "centre_distance": 4_500.0,
                "direction": [0.0, 0.0, 1.0]
            }),
        );
        client.set_default("list_collision_shapes", json!({"shapes": []}));
        client.set_default("list_cargo", json!({"containers": []}));
        client.set_default("list_ships", json!({"ships": []}));

        let snap = snapshot_from_values(
            &json!({"in_space": true, "ball_id": "self", "position": [500_000.0, 0.0, 0.0], "speed": 0.0}),
            &json!({"external": 457.8, "internal": 460.0, "overheat_at": 500.0}),
            &json!({"shell_points": 0.0, "shell_points_cap": 100.0}),
            &json!({"hull_hp": 2_000.0, "hull_damage": 0.0}),
            &json!({"ships": []}),
            &SafetyLimits::default(),
        );
        let ws = build_live_world_state(&mut client, &snap, &[]).await;
        let station = ws
            .occluders
            .iter()
            .find(|o| o.ball_id == "9001")
            .expect("Supply Station from list_overview must be included as a static occluder");
        assert_eq!(station.name, "Supply Station");
        assert!(!station.despawnable);
        assert!((station.radius_m - 300.0).abs() < 1.0, "expected ~300 m radius, got {}", station.radius_m);
    }

    #[tokio::test]
    async fn staggered_poll_calls_unfiltered_list_landmarks_once_and_filters_suns_locally() {
        let mut client = MockClient::new();
        client.set_default(
            "get_ship_state",
            json!({"in_space": true, "solar_system_id": 30_000_001, "position": [500_000.0, 0.0, 0.0], "speed": 0.0}),
        );
        client.set_default("get_temperature", json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}));
        client.set_default("get_shell_status", json!({"shell_points": 0.0, "shell_points_cap": 100.0}));
        client.set_default(
            "get_vitals",
            json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 250.0, "fuel": 400.0}),
        );
        client.set_default("list_ships", json!({"ships": []}));
        client.set_default("get_dock_status", json!({"docked": false, "docking_mode": false}));
        client.set_default("get_flight_input", json!({"guided": {"flight": null}}));
        client.set_default("list_abilities", json!({"ship_powered": true, "abilities": []}));
        client.set_default("list_modules", json!({"modules": []}));
        client.set_default("list_cargo", json!({"items": []}));
        client.set_default("list_nearby", json!({"objects": []}));
        client.set_default(
            "list_landmarks",
            json!({
                "landmarks": [
                    {"kind": "Sun", "name": "Star A", "position": [0.0, 0.0, 0.0]},
                    {"kind": "Star", "name": "Star B", "position": [10_000_000.0, 0.0, 0.0]},
                    {"kind": "Planet", "name": "Planet I", "position": [1_000_000.0, 0.0, 0.0]},
                    {"kind": "Stargate", "name": "Stargate (SYS-B)", "position": [2_000_000.0, 0.0, 0.0]},
                    {"kind": "Station", "name": "Supply Station", "position": [200_000.0, 0.0, 0.0]},
                    {"kind": "Watcher", "name": "Watcher", "position": [0.0, 500_000.0, 0.0]}
                ]
            }),
        );

        let limits = SafetyLimits::default();
        let overlay = LocalOverlay::default();
        let mut cache = StaggeredPollCache::new();
        for _ in 0..3 {
            let (snap, extras) = read_live_tick_batch(&mut client, &limits, &mut cache).await.unwrap();
            let ws = build_live_world_state_from_tick(&mut client, &snap, &extras, &overlay, &mut cache).await;
            assert_eq!(ws.suns, vec![[0.0, 0.0, 0.0], [10_000_000.0, 0.0, 0.0]]);
        }
        let lm_calls: Vec<_> = client
            .history()
            .iter()
            .filter(|c| c.command == "list_landmarks")
            .collect();
        assert_eq!(lm_calls.len(), 1, "list_landmarks must be called once per solar system");
        assert_eq!(lm_calls[0].arguments, json!({}), "list_landmarks must be unfiltered {{}}");
    }

    #[tokio::test]
    async fn sunlit_ship_discovers_large_category2_ruin_slab_via_collision_without_station_name() {
        let mut client = MockClient::new();
        client.set_default(
            "list_landmarks",
            json!({"landmarks": [{"kind": "Sun", "position": [0.0, 0.0, 0.0]}]}),
        );
        client.set_default("list_modules", json!({"modules": []}));
        client.set_default("list_abilities", json!({"modules": [], "ship_powered": true}));
        client.set_default("list_nearby", json!({"objects": []}));
        client.set_default("list_overview", json!({"objects": []}));
        // Large monolith/ruin slab that is category 2 (skipped by skip_category_ids: [2]) and
        // NOT named Station, plus a Dungeon Decor object that must still be ignored.
        client.set_default(
            "list_collision_objects",
            json!({
                "objects": [
                    {"ball_id": "7701", "type_name": "Dungeon Decor", "boxes": 0, "pieces": 500, "gap": 50.0},
                    {"ball_id": "7702", "type_name": "Monolith Slab", "boxes": 12, "pieces": 180, "gap": 180.0}
                ]
            }),
        );
        client.set_default(
            "get_ship_state",
            json!({"in_space": true, "position": [500_000.0, 0.0, 0.0], "speed": 0.0}),
        );
        client.set_default(
            "get_direction",
            json!({
                "distance": 180.0,
                "centre_distance": 580.0,
                "direction": [0.0, 0.0, 1.0]
            }),
        );
        client.set_default("get_collision_shapes", json!({"shapes": []}));
        client.set_default("list_cargo", json!({"items": []}));
        client.set_default("list_ships", json!({"ships": []}));

        let snap = snapshot_from_values(
            &json!({"in_space": true, "ball_id": "self", "position": [500_000.0, 0.0, 0.0], "speed": 0.0}),
            &json!({"external": 464.8, "internal": 470.0, "overheat_at": 500.0}),
            &json!({"shell_points": 0.0, "shell_points_cap": 100.0}),
            &json!({"hull_hp": 1_891.0, "hull_damage": 0.0}),
            &json!({"ships": []}),
            &SafetyLimits::default(),
        );
        let ws = build_live_world_state(&mut client, &snap, &[]).await;
        assert!(
            ws.occluders.iter().all(|o| o.ball_id != "7701"),
            "Dungeon Decor must remain excluded"
        );
        let slab = ws
            .occluders
            .iter()
            .find(|o| o.ball_id == "7702")
            .expect("large category-2 Monolith Slab from list_collision_objects must be discovered as cover");
        assert_eq!(slab.name, "Monolith Slab");
        assert!((slab.radius_m - 400.0).abs() < 1.0, "got {}", slab.radius_m);
        let ways = crate::exec::shade::ways_into_shade(&ws);
        assert!(!ways.is_empty(), "ship must compute a shade point behind the monolith slab");
    }

    #[test]
    fn sunlit_overheat_margin_ignores_sunlight_that_cannot_reach_overheat_limit() {
        let limits = SafetyLimits::default();
        // 465 K external -> max active-flight equilibrium 485 K < 500 K overheat: cannot overheat.
        let mut snap = safe_snapshot();
        snap.external_k = 465.0;
        snap.internal_k = 455.7;
        snap.overheat_at_k = 500.0;
        assert!(!snap.is_at_sunlit_overheat_margin(&limits));
        assert!(evaluate_inflight(&snap, 0.0, &limits).is_safe());

        // 485 K external -> equilibrium 505 K >= 500 K overheat: warning margin at 450 K applies.
        snap.external_k = 485.0;
        assert!(snap.is_at_sunlit_overheat_margin(&limits));
        assert!(!evaluate_inflight(&snap, 0.0, &limits).is_safe());

        // Even at 465 K external, if internal temp nears 500 K or heat_grace rises (e.g. thermal
        // weapon hit), warning triggers immediately.
        snap.external_k = 465.0;
        snap.internal_k = 496.0;
        assert!(snap.is_at_sunlit_overheat_margin(&limits));
        snap.internal_k = 455.7;
        snap.heat_grace = 0.05;
        assert!(snap.is_at_sunlit_overheat_margin(&limits));

        // Active Thermal Salve heat immunity suppresses the 450 K warning margin until hull-critical
        // heat (>= MAX_SAFE_LEAP_INTERNAL_K), and re-arms immediately once immunity expires.
        snap.external_k = 666.4;
        snap.internal_k = 456.8;
        snap.heat_grace = 0.0;
        snap.heat_immune = true;
        assert!(!snap.is_at_sunlit_overheat_margin(&limits));
        snap.internal_k = 620.0;
        assert!(!snap.is_at_sunlit_overheat_margin(&limits));
        snap.internal_k = 1_050.0;
        assert!(snap.is_at_sunlit_overheat_margin(&limits));
        snap.internal_k = 456.8;
        snap.heat_immune = false;
        assert!(snap.is_at_sunlit_overheat_margin(&limits));
    }

    #[tokio::test]
    async fn wrap_salve_uses_cargo_salve_and_sets_short_heat_immunity_grace() {
        let mut client = LeapGame::new([0.0; 3], [1.0, 0.0, 0.0], 0.0);
        client.mock.set_default(
            "list_cargo",
            json!({"items": [{"item_id": 77, "type_name": "Thermal Salve", "quantity": 4.0}]}),
        );
        client.mock.set_default("use_item", json!({"ok": true}));
        let limits = SafetyLimits::default();
        let options = crate::runner::RunOptions::default();
        let mut snap = safe_snapshot();
        snap.external_k = 666.4;
        snap.internal_k = 456.8;
        snap.overheat_at_k = 500.0;
        assert!(snap.is_at_sunlit_overheat_margin(&limits));
        assert!(crate::exec::shell::wrap_salve(&mut client, &snap, &limits, &options).await);
        assert!(crate::exec::shell::just_salved(&mut client));
        snap.heat_immune = true;
        assert!(!snap.is_at_sunlit_overheat_margin(&limits));
        // Already immune -> does not burn a second salve.
        assert!(!crate::exec::shell::wrap_salve(&mut client, &snap, &limits, &options).await);
        let used_count = client.mock.history().iter().filter(|c| c.command == "use_item").count();
        assert_eq!(used_count, 1);
    }
}

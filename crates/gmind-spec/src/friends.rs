//! Who around the ship is no danger to it: the members of its own tribe, and pilots whom the overlay calls friends.
//! One of them who locks the ship, or has hit it in the present fight, counts like any other player. The pilot whom the
//! ship spars with may do both.

use crate::duel::{is_unknown_attacker_label, normalize_attacker_name};
use crate::overlay::PilotThreatTier;
use crate::run_options::on_heap;
use crate::safety::{CRAFT_PARKED_SPEED_MPS, NearbyShipSummary, SafetyLimits, SafetySnapshot, character_id, hits_told};
use anyhow::{Result, bail};
use gmind_client::{GameError, GhostClient};
use serde_json::json;
use std::collections::HashSet;
use std::time::Duration;
use tokio::time::Instant;

/// How long the list of the tribe's members holds before passive refresh. Short (60 s) so newly
/// joined tribe members are picked up promptly without restarting; player attacks and hunts also
/// force an immediate refresh via [`refresh_tribe_now`].
const TRIBE_HOLDS: Duration = Duration::from_secs(60);

/// Asks who belongs to the ship's tribe, when that is not known or was long ago. The game's own tribes have no such
/// list.
pub async fn know_tribe(client: &mut impl GhostClient, snap: &SafetySnapshot, limits: &SafetyLimits) {
    let is_calm = snap.aggressors.is_empty() && snap.speed < CRAFT_PARKED_SPEED_MPS;
    if !is_calm {
        return;
    }
    let _ = know_tribe_now(client, limits.self_character_id).await;
}

/// Asks who belongs to the ship's tribe now, when that is not known or was long ago, regardless of speed or aggressors.
/// An NPC tribe has no member list and counts as empty. Any other error is returned and leaves what is known as it is, as
/// does a list without the ship's own pilot `me`, where others may be missing as well.
pub async fn know_tribe_now(client: &mut impl GhostClient, me: Option<u64>) -> Result<()> {
    let is_old = |(at, _): &(Instant, _)| at.elapsed() >= TRIBE_HOLDS;
    if !client.kept().is_some_and(|kept| kept.tribe.as_ref().is_none_or(is_old)) {
        return Ok(());
    }
    refresh_tribe_now(client, me).await
}

/// Unconditionally refreshes the live tribe member list via `list_tribe_members` (bypassing
/// [`TRIBE_HOLDS`]) so newly joined tribe members are protected immediately before any player
/// attack or hunt. An NPC tribe counts as empty; transient errors leave the previous cache intact.
pub async fn refresh_tribe_now(client: &mut impl GhostClient, me: Option<u64>) -> Result<()> {
    // Every look at the ship has room for this call, so it is made on the heap.
    let members = match on_heap(|| client.call("list_tribe_members", json!({}))).await {
        Ok(list) => {
            let listed = list["members"].as_array().into_iter().flatten();
            let members: HashSet<u64> = listed.filter_map(|member| character_id(&member["character_id"])).collect();
            if me.is_some_and(|me| !members.contains(&me)) {
                bail!("the game's list of the tribe's members leaves out the ship's own pilot");
            }
            members
        }
        Err(err) if err.chain().any(|e| e.downcast_ref::<GameError>().is_some_and(|e| e.reason == "npc_tribe")) => {
            HashSet::new()
        }
        Err(err) => return Err(err),
    };
    if let Some(mut kept) = client.kept() {
        kept.tribe = Some((Instant::now(), members));
    }
    Ok(())
}

/// Returns the cached live tribe member IDs from `list_tribe_members`, if fetched.
pub fn cached_tribe_members(client: &mut impl GhostClient) -> Option<HashSet<u64>> {
    client.kept().and_then(|kept| kept.tribe.as_ref().map(|(_, members)| members.clone()))
}

/// Whether `pilot_id` is in the live `list_tribe_members` set, independent of any local overlay.
pub fn is_tribe_member(client: &mut impl GhostClient, pilot_id: u64) -> bool {
    client.kept().is_some_and(|kept| kept.tribe.as_ref().is_some_and(|(_, members)| members.contains(&pilot_id)))
}

/// Maximum cumulative hull fraction absorbed as an accidental live-tribe friendly-fire graze
/// before escalating to a full escape (5% of max hull, e.g. ~284 HP on a 5,677 HP hull).
pub const FRIENDLY_GRAZE_MAX_HULL_FRAC: f64 = 0.05;
/// Minimum remaining hull fraction required to treat a live-tribe hit as a harmless graze (70%).
pub const FRIENDLY_GRAZE_MIN_HULL_LEFT_FRAC: f64 = 0.70;
/// Maximum estimated death chance allowed to treat a live-tribe hit as a harmless graze (5%).
pub const FRIENDLY_GRAZE_MAX_DEATH_CHANCE: f64 = 0.05;

/// Details of a minor accidental hit/lock by a live tribe member that poses no real danger to our
/// hull, logged as `friendly_fire_graze` so the pilot/coordinator can warn the member without
/// aborting the active mission or casting away.
#[derive(Debug, Clone, PartialEq)]
pub struct FriendlyGraze {
    pub ball_id: String,
    pub pilot: String,
    pub pilot_id: Option<u64>,
    pub distance_m: f64,
    pub hull_loss_hp: f64,
    pub hull_loss_pct: f64,
    pub hull_left_hp: f64,
    pub hull_hp: f64,
    pub death_chance: f64,
}

impl FriendlyGraze {
    pub fn to_json(&self) -> serde_json::Value {
        json!({
            "ball_id": self.ball_id,
            "pilot": self.pilot,
            "pilot_id": self.pilot_id,
            "distance_m": (self.distance_m * 10.0).round() / 10.0,
            "hull_loss_hp": (self.hull_loss_hp * 10.0).round() / 10.0,
            "hull_loss_pct": (self.hull_loss_pct * 1000.0).round() / 10.0,
            "hull_left_hp": (self.hull_left_hp * 10.0).round() / 10.0,
            "hull_hp": (self.hull_hp * 10.0).round() / 10.0,
            "death_chance": (self.death_chance * 1000.0).round() / 1000.0,
        })
    }

    pub fn summary(&self) -> String {
        format!(
            "friendly fire graze from {} at {:.1} km ({:.0}/{:.0} hull, {:.1}% loss); continuing mission",
            self.pilot,
            self.distance_m / 1_000.0,
            self.hull_loss_hp,
            self.hull_hp,
            self.hull_loss_pct * 100.0,
        )
    }
}

/// Extracts a normalized, non-anonymous attacker pilot name from an incoming combat
/// `game_message` line such as `"30 from PilotA [Assembly][TAG](Assembly) - Cutting Laser - Hits"`.
/// Returns `None` for anonymous or unclear attacker labels (such as `"Some object"`).
pub fn combat_hit_attacker(text: &str) -> Option<String> {
    let (_, by) = text.split_once(" from ")?;
    let who = normalize_attacker_name(by.split(" - ").next().unwrap_or(by));
    (!is_unknown_attacker_label(&who)).then_some(who)
}

/// Returns `true` when every incoming combat hit recorded in the client's recent event buffer
/// positively names a live tribe member in `tribe_names` (never an unclear/anonymous shooter or
/// a stranger). Fails closed when the client has no event buffer and a hit or stranger is present.
pub fn hits_are_tribe_only(
    client: &impl GhostClient,
    snap: &SafetySnapshot,
    tribe_names: &HashSet<&str>,
) -> bool {
    let Some(hits) = hits_told(client) else {
        let has_strangers = snap.all_players.iter().any(|p| !p.tribe_member);
        return !snap.hit_by_another && !has_strangers;
    };
    hits.iter().all(|text| {
        combat_hit_attacker(text).is_some_and(|who| {
            tribe_names
                .iter()
                .any(|name| !name.is_empty() && name.eq_ignore_ascii_case(&who))
        })
    })
}

/// Returns `Some(FriendlyGraze)` when an active hit, lock, or minor hull loss is positively
/// attributed solely to one or more live tribe members (`!snap.aggressors.is_empty()`, every
/// aggressor is `!npc && tribe_member`, no NPC raider is attacking/targeting us), with low
/// estimated danger (`death_chance < 5%`), cumulative hull loss `<= 5%`, and remaining hull
/// `>= 70%`.
///
/// Peaceful non-tribe strangers in view who are neither attacking, locking, nor observed moving
/// toward us do not disqualify the graze on their own; they are judged by `snap.danger` (which
/// accounts for Railguns, dodge cutoffs, and shields) and `snap.stronger` just as without a graze.
/// Never falls back to peaceful non-aggressors in `snap.friends` so unseen snipers, cloakers, or
/// unclear shooters can never be masked by a nearby tribe mate. Sustained damage crossing these
/// bounds returns `None` so the ship escapes normally while still refusing to fire back at a tribe
/// member.
pub fn harmless_tribe_graze(
    snap: &SafetySnapshot,
    baseline_hull_damage: f64,
    limits: &SafetyLimits,
) -> Option<FriendlyGraze> {
    if limits.spars_with.is_some() || snap.hull_hp <= 0.0 {
        return None;
    }
    // Positive evidence of an active live-tribe aggressor is mandatory: never attribute an
    // unattributed hit (distant sniper, cloaker, or unjudged raider) to a peaceful friend.
    if snap.aggressors.is_empty() || !snap.aggressors.iter().all(|a| !a.npc && a.tribe_member) {
        return None;
    }
    if snap.npcs.iter().any(|n| n.attacking_me || n.targeting_me) {
        return None;
    }
    let strangers: Vec<&NearbyShipSummary> =
        snap.all_players.iter().filter(|p| !p.tribe_member).collect();
    if strangers.iter().any(|p| {
        p.attacking_me
            || p.targeting_me
            || (p.speed_known && p.speed_mps >= CRAFT_PARKED_SPEED_MPS)
    }) {
        return None;
    }
    // Require a valid group_fire danger estimate whenever unshielded strangers are in view.
    if strangers.iter().any(|p| !p.is_shielded_non_aggressor()) && snap.danger.is_none() {
        return None;
    }
    let hull_loss_hp = (snap.hull_damage - baseline_hull_damage).max(0.0);
    let hull_left_hp = (snap.hull_hp - snap.hull_damage).max(0.0);
    let hull_loss_frac = hull_loss_hp / snap.hull_hp;
    let hull_left_frac = hull_left_hp / snap.hull_hp;
    if hull_loss_frac > FRIENDLY_GRAZE_MAX_HULL_FRAC
        || hull_left_frac < FRIENDLY_GRAZE_MIN_HULL_LEFT_FRAC
    {
        return None;
    }
    if !snap.stronger.is_empty() || snap.raid.as_ref().is_some_and(|r| r.must_leave()) {
        return None;
    }
    let death_chance = snap.danger.as_ref().map_or(0.0, |d| d.death_chance);
    if snap
        .danger
        .as_ref()
        .is_some_and(|d| d.must_leave() || d.death_chance >= FRIENDLY_GRAZE_MAX_DEATH_CHANCE)
    {
        return None;
    }
    let shooter = snap.aggressors.first()?;

    Some(FriendlyGraze {
        ball_id: shooter.ball_id.clone(),
        pilot: shooter.label().to_owned(),
        pilot_id: shooter.pilot_id,
        distance_m: shooter.distance_m,
        hull_loss_hp,
        hull_loss_pct: hull_loss_frac,
        hull_left_hp,
        hull_hp: snap.hull_hp,
        death_chance,
    })
}

/// Takes the friends out of the players around the ship, all of whom count as ready to attack it. Those who lock or hit
/// it stay among them, marked as [friends](NearbyShipSummary::friend), unless the ship spars with them.
pub fn set_friends_apart(client: &mut impl GhostClient, snap: &mut SafetySnapshot, limits: &SafetyLimits) {
    if snap.all_players.is_empty() {
        return;
    }
    let friends = Friends::of(client, limits);
    snap.all_players.retain(|ship| !friends.is_friend(ship));
    let nearby = std::mem::take(&mut snap.nearby_players).into_iter();
    (snap.friends, snap.nearby_players) = nearby.partition(|ship| friends.is_friend(ship));
    let lists = [&mut snap.all_players, &mut snap.nearby_players, &mut snap.aggressors, &mut snap.friends];
    for ship in lists.into_iter().flatten() {
        if friends.is_known(ship) {
            ship.friend = true;
        }
        if ship.pilot_id.is_some_and(|id| friends.is_live_tribe_member(id)) {
            ship.tribe_member = true;
        }
    }
}

/// Whom the ship's pilot takes for friends.
pub struct Friends<'a> {
    limits: &'a SafetyLimits,
    /// The members of the ship's tribe, when the game has told them.
    members: Option<HashSet<u64>>,
    /// What the game has told of the hits on the ship in the present fight.
    hits: Vec<String>,
}

impl<'a> Friends<'a> {
    pub fn of(client: &mut impl GhostClient, limits: &'a SafetyLimits) -> Self {
        let hits = hits_told(client).unwrap_or_default();
        let members = client.kept().and_then(|kept| kept.tribe.as_ref().map(|(_, members)| members.clone()));
        Self { limits, members, hits }
    }

    /// Whether `pilot_id` is in the live `list_tribe_members` set, independent of overlay overrides.
    pub fn is_live_tribe_member(&self, pilot_id: u64) -> bool {
        self.members.as_ref().is_some_and(|members| members.contains(&pilot_id))
    }

    /// Whether the pilot of `ship` is a friend: one whom the overlay calls so, a member of the ship's tribe whom it does
    /// not avoid, or the partner in a spar.
    pub fn is_known(&self, ship: &NearbyShipSummary) -> bool {
        if self.limits.is_partner(ship) {
            return true;
        }
        let is_named = |name: &String| name.eq_ignore_ascii_case(&ship.name);
        let profile = self.limits.pilot_profiles.iter().find(|profile| is_named(&profile.name));
        ship.pilot_id.is_some_and(|id| match profile {
            Some(profile) => profile.tier == PilotThreatTier::Friend,
            None => {
                self.members.as_ref().is_some_and(|members| members.contains(&id))
                    && !self.limits.avoid_pilots.iter().any(is_named)
            }
        })
    }

    /// Whether `ship` is a friend's, who neither locks the ship nor has hit it in the present fight unless they spar.
    pub fn is_friend(&self, ship: &NearbyShipSummary) -> bool {
        let hits = || !ship.name.is_empty() && self.hits.iter().any(|text| text.contains(&ship.name));
        let attacks = || ship.targeting_me || ship.attacking_me || hits();
        self.is_known(ship) && (self.limits.is_partner(ship) || !attacks())
    }
}

/// The pilot whom the ship [spars with](SafetyLimits::spars_with).
pub struct Partner {
    /// The name, when the game has told it.
    name: Option<String>,
    /// Whether nobody else in view could have hit the ship.
    pub is_alone: bool,
}

impl Partner {
    /// `None` for a ship that does not spar. The friends have to be [set apart](set_friends_apart) in `snap`.
    pub fn of(client: &mut impl GhostClient, snap: &SafetySnapshot, limits: &SafetyLimits) -> Option<Self> {
        let ball_id = limits.spars_with.as_ref()?;
        let name = client
            .kept()
            .and_then(|kept| {
                kept.ships
                    .get(ball_id)?
                    .get("pilot_name")?
                    .as_str()
                    .filter(|name| !name.trim().is_empty())
                    .map(str::to_owned)
            })
            .or_else(|| {
                snap.friends
                    .iter()
                    .chain(&snap.all_players)
                    .find(|ship| ship.ball_id == *ball_id && !ship.name.trim().is_empty())
                    .map(|ship| ship.name.clone())
            });
        let is_alone = snap.all_players.is_empty() && (snap.npcs.is_empty() || snap.stands_raiders);
        Some(Self { name, is_alone })
    }

    /// Whether the pilot made the hit of which the game told this. One for which it names nobody can only be theirs while
    /// they are alone with the ship.
    pub fn has_hit(&self, text: &str) -> bool {
        let by = text.split_once(" from ").map_or("", |(_, by)| by);
        let who = normalize_attacker_name(by.split(" - ").next().unwrap_or(by));
        if is_unknown_attacker_label(&who) {
            return self.is_alone;
        }
        self.name.as_ref().is_some_and(|name| name.eq_ignore_ascii_case(&who))
    }
}


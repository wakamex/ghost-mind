//! Who around the ship is no danger to it: the members of its own tribe, and pilots whom the overlay calls friends.
//! One of them who locks the ship, or has hit it in the present fight, counts like any other player. The pilot whom the
//! ship spars with may do both.

use crate::duel::{is_unknown_attacker_label, normalize_attacker_name};
use crate::overlay::PilotThreatTier;
use crate::runner::on_heap;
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
pub(crate) async fn know_tribe(client: &mut impl GhostClient, snap: &SafetySnapshot, limits: &SafetyLimits) {
    let is_calm = snap.aggressors.is_empty() && snap.speed < CRAFT_PARKED_SPEED_MPS;
    if !is_calm {
        return;
    }
    let _ = know_tribe_now(client, limits.self_character_id).await;
}

/// Asks who belongs to the ship's tribe now, when that is not known or was long ago, regardless of speed or aggressors.
/// An NPC tribe has no member list and counts as empty. Any other error is returned and leaves what is known as it is, as
/// does a list without the ship's own pilot `me`, where others may be missing as well.
pub(crate) async fn know_tribe_now(client: &mut impl GhostClient, me: Option<u64>) -> Result<()> {
    let is_old = |(at, _): &(Instant, _)| at.elapsed() >= TRIBE_HOLDS;
    if !client.kept().is_some_and(|kept| kept.tribe.as_ref().is_none_or(is_old)) {
        return Ok(());
    }
    refresh_tribe_now(client, me).await
}

/// Unconditionally refreshes the live tribe member list via `list_tribe_members` (bypassing
/// [`TRIBE_HOLDS`]) so newly joined tribe members are protected immediately before any player
/// attack or hunt. An NPC tribe counts as empty; transient errors leave the previous cache intact.
pub(crate) async fn refresh_tribe_now(client: &mut impl GhostClient, me: Option<u64>) -> Result<()> {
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
pub(crate) fn cached_tribe_members(client: &mut impl GhostClient) -> Option<HashSet<u64>> {
    client.kept().and_then(|kept| kept.tribe.as_ref().map(|(_, members)| members.clone()))
}

/// Whether `pilot_id` is in the live `list_tribe_members` set, independent of any local overlay.
pub(crate) fn is_tribe_member(client: &mut impl GhostClient, pilot_id: u64) -> bool {
    client.kept().is_some_and(|kept| kept.tribe.as_ref().is_some_and(|(_, members)| members.contains(&pilot_id)))
}

/// Maximum cumulative hull fraction absorbed as an accidental live-tribe friendly-fire graze
/// before escalating to a full escape (5% of max hull, e.g. ~284 HP on a 5,677 HP hull).
pub(crate) const FRIENDLY_GRAZE_MAX_HULL_FRAC: f64 = 0.05;
/// Minimum remaining hull fraction required to treat a live-tribe hit as a harmless graze (70%).
pub(crate) const FRIENDLY_GRAZE_MIN_HULL_LEFT_FRAC: f64 = 0.70;
/// Maximum estimated death chance allowed to treat a live-tribe hit as a harmless graze (5%).
pub(crate) const FRIENDLY_GRAZE_MAX_DEATH_CHANCE: f64 = 0.05;

/// Details of a minor accidental hit/lock by a live tribe member that poses no real danger to our
/// hull, logged as `friendly_fire_graze` so the pilot/coordinator can warn the member without
/// aborting the active mission or casting away.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct FriendlyGraze {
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
    pub(crate) fn to_json(&self) -> serde_json::Value {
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

    pub(crate) fn summary(&self) -> String {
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
pub(crate) fn combat_hit_attacker(text: &str) -> Option<String> {
    let (_, by) = text.split_once(" from ")?;
    let who = normalize_attacker_name(by.split(" - ").next().unwrap_or(by));
    (!is_unknown_attacker_label(&who)).then_some(who)
}

/// Returns `true` when every incoming combat hit recorded in the client's recent event buffer
/// positively names a live tribe member in `tribe_names` (never an unclear/anonymous shooter or
/// a stranger). Fails closed when the client has no event buffer and a hit or stranger is present.
pub(crate) fn hits_are_tribe_only(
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
pub(crate) fn harmless_tribe_graze(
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
pub(crate) fn set_friends_apart(client: &mut impl GhostClient, snap: &mut SafetySnapshot, limits: &SafetyLimits) {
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
pub(crate) struct Friends<'a> {
    limits: &'a SafetyLimits,
    /// The members of the ship's tribe, when the game has told them.
    members: Option<HashSet<u64>>,
    /// What the game has told of the hits on the ship in the present fight.
    hits: Vec<String>,
}

impl<'a> Friends<'a> {
    pub(crate) fn of(client: &mut impl GhostClient, limits: &'a SafetyLimits) -> Self {
        let hits = hits_told(client).unwrap_or_default();
        let members = client.kept().and_then(|kept| kept.tribe.as_ref().map(|(_, members)| members.clone()));
        Self { limits, members, hits }
    }

    /// Whether `pilot_id` is in the live `list_tribe_members` set, independent of overlay overrides.
    pub(crate) fn is_live_tribe_member(&self, pilot_id: u64) -> bool {
        self.members.as_ref().is_some_and(|members| members.contains(&pilot_id))
    }

    /// Whether the pilot of `ship` is a friend: one whom the overlay calls so, a member of the ship's tribe whom it does
    /// not avoid, or the partner in a spar.
    pub(crate) fn is_known(&self, ship: &NearbyShipSummary) -> bool {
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
    pub(crate) fn is_friend(&self, ship: &NearbyShipSummary) -> bool {
        let hits = || !ship.name.is_empty() && self.hits.iter().any(|text| text.contains(&ship.name));
        let attacks = || ship.targeting_me || ship.attacking_me || hits();
        self.is_known(ship) && (self.limits.is_partner(ship) || !attacks())
    }
}

/// The pilot whom the ship [spars with](SafetyLimits::spars_with).
pub(crate) struct Partner {
    /// The name, when the game has told it.
    name: Option<String>,
    /// Whether nobody else in view could have hit the ship.
    pub is_alone: bool,
}

impl Partner {
    /// `None` for a ship that does not spar. The friends have to be [set apart](set_friends_apart) in `snap`.
    pub(crate) fn of(client: &mut impl GhostClient, snap: &SafetySnapshot, limits: &SafetyLimits) -> Option<Self> {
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
    pub(crate) fn has_hit(&self, text: &str) -> bool {
        let by = text.split_once(" from ").map_or("", |(_, by)| by);
        let who = normalize_attacker_name(by.split(" - ").next().unwrap_or(by));
        if is_unknown_attacker_label(&who) {
            return self.is_alone;
        }
        self.name.as_ref().is_some_and(|name| name.eq_ignore_ascii_case(&who))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exec::leap_game::{Change, LeapGame, OUR_PILOT, pilot_id};
    use crate::overlay::LocalOverlay;
    use crate::safety::{certify_start_mining_live, company_refusals, read_safety_snapshot, snapshot_from_values};
    use ghost_world::safety_filter::SafetyDecision;

    /// A ship at rest in shade, and beside it a member of its tribe and a pilot of another, who could kill it together.
    fn beside_two() -> LeapGame {
        let mut game = LeapGame::new([501_505.0, 0.0, 0.0], [600_000.0, 0.0, 0.0], 0.0);
        game.rock = Some(([500_000.0, 0.0, 0.0], 325.0));
        let beside = |(name, y)| (name, [501_505.0, y, 0.0], [0.0; 3]);
        game.players = [("Mate", 2_000.0), ("Pal", -3_000.0)].map(beside).into();
        game.tribe = Some(vec!["Mate"]);
        game
    }

    fn with(overlay: &str) -> SafetyLimits {
        toml::from_str::<LocalOverlay>(overlay).unwrap().tighten_limits(SafetyLimits::default())
    }

    fn profile(name: &str, tier: &str) -> SafetyLimits {
        with(&format!("[[pilot_profiles]]\nname = \"{name}\"\ntier = \"{tier}\"\n"))
    }

    /// Who of those around counts as a danger, and who as a friend.
    async fn sorts(game: &mut LeapGame, limits: &SafetyLimits) -> [Vec<String>; 2] {
        let snap = read_safety_snapshot(game, limits).await.unwrap();
        let near: Vec<_> = snap.nearby_players.iter().map(|ship| &ship.name).collect();
        assert_eq!(near, snap.all_players.iter().map(|ship| &ship.name).collect::<Vec<_>>());
        let leaves = snap.danger.as_ref().is_some_and(|danger| danger.must_leave());
        assert_eq!(leaves, snap.all_players.len() > 1, "two could kill the ship");
        [snap.all_players, snap.friends].map(|ships| ships.into_iter().map(|ship| ship.name).collect())
    }

    #[tokio::test(start_paused = true)]
    async fn members_of_the_tribe_and_whom_the_overlay_names_are_friends() {
        for (limits, others, friends) in [
            (SafetyLimits::default(), vec!["Pal"], vec!["Mate"]),
            (profile("pal", "friend"), vec![], vec!["Mate", "Pal"]),
            // What the overlay says of a member counts first.
            (profile("Mate", "friend"), vec!["Pal"], vec!["Mate"]),
            (profile("Mate", "neutral"), vec!["Mate", "Pal"], vec![]),
            (profile("Mate", "hunter"), vec!["Mate", "Pal"], vec![]),
            (with("avoid_pilots = [\"mate\"]"), vec!["Mate", "Pal"], vec![]),
        ] {
            let sorted = sorts(&mut beside_two(), &limits).await;
            assert_eq!(sorted, [others, friends], "{:?} {:?}", limits.pilot_profiles, limits.avoid_pilots);
        }
        let mut game = beside_two();
        game.tribe = None;
        assert_eq!(sorts(&mut game, &SafetyLimits::default()).await, [vec!["Mate", "Pal"], vec![]], "an NPC tribe");
    }

    #[tokio::test(start_paused = true)]
    async fn a_list_of_the_tribe_without_the_ships_own_pilot_counts_for_nothing() {
        let limits = SafetyLimits { self_character_id: Some(OUR_PILOT), ..SafetyLimits::default() };
        let mut game = beside_two();
        for (without_us, others, friends) in [(true, vec!["Mate", "Pal"], vec![]), (false, vec!["Pal"], vec!["Mate"])] {
            game.leaves_us_out = without_us;
            assert_eq!(sorts(&mut game, &limits).await, [others, friends], "{without_us}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn before_a_pilot_drill_its_target_may_lock_the_ship_only_if_the_drill_may_be_flown_against_them() {
        // Mate is of the ship's tribe, and Pal is not. Armed attacks refuse live tribe members; unarmed rehearsals
        // only target friends or tribe members.
        for (name, unarmed, allowed) in [
            ("Mate", true, true),
            ("Pal", true, false),
            ("Mate", false, false),
            ("Pal", false, true),
        ] {
            let mut game = beside_two();
            let mut limits = SafetyLimits::default();
            read_safety_snapshot(&mut game, &limits).await.unwrap();
            (game.attackers, limits.pilot_target) = (vec![name], Some((pilot_id(name), unarmed)));
            let snap = read_safety_snapshot(&mut game, &limits).await.unwrap();
            assert_eq!(snap.aggressors.is_empty(), allowed, "{name}, unarmed {unarmed}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_friend_who_locks_or_hits_the_ship_is_none_until_the_fight_is_over() {
        let locks: Change = |game| game.attackers = vec!["Mate"];
        let hits: Change = |game| game.tell_of_hit("41 from Mate [TAG] - Cutting Laser - Hits");
        let another_hits: Change = |game| game.tell_of_hit("41 from Pal [TAG] - Cutting Laser - Hits");
        let misses: Change = |game| game.tell_of_hit("Mate [TAG] misses you completely - Cutting Laser");
        let casts: Change = |game| {
            game.tell_of_hit("41 from Mate [TAG] - Cutting Laser - Hits");
            game.landed_s = game.time_s;
        };
        for (case, attack, later_s, is_friend) in [
            ("a lock", locks, 1.0, false),
            ("a hit", hits, 59.0, false),
            ("a hit long ago", hits, 61.0, true),
            ("a hit before the last cast", casts, 1.0, true),
            ("someone else's hit", another_hits, 1.0, true),
            ("a miss", misses, 1.0, true),
        ] {
            let mut game = beside_two();
            sorts(&mut game, &SafetyLimits::default()).await;
            attack(&mut game);
            game.pass(later_s).await;
            let [others, _] = sorts(&mut game, &SafetyLimits::default()).await;
            assert_eq!(!others.contains(&"Mate".to_owned()), is_friend, "{case}: {others:?}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_friend_who_locks_the_ship_from_farther_than_any_weapon_reaches_stays_one() {
        for (km, is_friend) in [(99.0, false), (101.0, true)] {
            let mut game = beside_two();
            game.players = vec![("Mate", [501_505.0, km * 1_000.0, 0.0], [0.0; 3])];
            game.attackers = vec!["Mate"];
            let snap = read_safety_snapshot(&mut game, &SafetyLimits::default()).await.unwrap();
            assert_eq!(snap.all_players.is_empty(), is_friend, "{km} km");
            assert_eq!(game.signals.feed.harmless().contains("Mate"), is_friend, "{km} km");
        }
    }

    #[test]
    fn a_ship_that_only_bears_the_name_of_a_friend_is_none() {
        let limits = profile("Pal", "friend");
        let (pilot, namesake) = (json!({"pilot_name": "Pal", "pilot_id": 7}), json!({"name": "Pal"}));
        for (pilot, friends) in [(pilot, 1), (namesake, 0)] {
            let mut ship = json!({"ball_id": "s-1", "npc": false, "distance": 2_000.0});
            ship.as_object_mut().unwrap().extend(pilot.as_object().unwrap().clone());
            let none = json!({});
            let mut snap = snapshot_from_values(&none, &none, &none, &none, &json!({"ships": [ship]}), &limits);
            set_friends_apart(&mut gmind_client::MockClient::new(), &mut snap, &limits);
            assert_eq!((snap.all_players.len(), snap.friends.len()), (1 - friends, friends), "{pilot}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn the_tribe_is_asked_for_every_minute_and_only_at_rest() {
        let limits = SafetyLimits::default();
        let mut game = beside_two();
        let mut asked = vec![];
        for (velocity, attackers, later_s) in [
            ([90.0, 0.0, 0.0], vec![], 1.0),
            ([0.0; 3], vec!["Pal"], 1.0),
            ([0.0; 3], vec![], 55.0),
            ([0.0; 3], vec![], 10.0),
            ([0.0; 3], vec![], 0.0),
        ] {
            (game.velocity, game.attackers) = (velocity, attackers);
            read_safety_snapshot(&mut game, &limits).await.unwrap();
            asked.push(game.calls.get("list_tribe_members").copied().unwrap_or_default());
            game.velocity = [0.0; 3];
            game.pass(later_s).await;
        }
        assert_eq!(asked, [0, 0, 1, 1, 2]);
    }

    #[tokio::test(start_paused = true)]
    async fn the_mining_beam_spares_a_friend() {
        let mut game = beside_two();
        let limits = profile("Pal", "friend");
        let snap = read_safety_snapshot(&mut game, &limits).await.unwrap();
        assert_eq!((snap.all_players.len(), snap.friends.len()), (0, 2));
        // Mate is on the line to the first, 2 km off.
        for (aim_y, is_free) in [(2_500.0, false), (-1_000.0, true)] {
            let aim = Some([501_505.0, aim_y, 0.0]);
            let verdict = certify_start_mining_live(&mut game, &snap, "ore", aim, &[]).await;
            assert_eq!(matches!(verdict, SafetyDecision::Allow { .. }), is_free, "{verdict:?}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_ship_in_a_duel_leaves_when_the_others_in_view_could_kill_it() {
        // Two of them could, and one alone could not. Without the charge for a Leap away, distance decides.
        for (others, could_kill) in [(&[][..], false), (&["Pal"], false), (&["Pal", "Third"], true)] {
            for (charge_mj, leaves) in [(250.0, could_kill), (1.0, !others.is_empty())] {
                let mut game = beside_two();
                (game.tribe, game.capacitor_mj, game.attackers) = (None, charge_mj, vec!["Mate"]);
                game.players.truncate(1);
                game.players.extend(others.iter().map(|name| (*name, [501_505.0, -3_000.0, 0.0], [0.0; 3])));
                let limits = SafetyLimits::default();
                let mut snap = read_safety_snapshot(&mut game, &limits).await.unwrap();
                let rest = snap.without_opponent("Mate", &limits);
                let why = company_refusals(&rest, &limits).join("; ");
                assert_eq!((!why.is_empty(), why.contains("Mate")), (leaves, false), "{others:?}, {charge_mj} MJ: {why}");
                assert_eq!((snap.aggressors.len(), rest.aggressors.len()), (1, 0));
                snap.strand();
                assert_eq!(snap.without_opponent("Mate", &limits).danger, None);
            }
        }
    }

    #[test]
    fn harmless_tribe_graze_absorbs_minor_tribe_hit_and_escalates_on_sustained_damage_or_stranger() {
        let limits = SafetyLimits::default();
        let mut snap = crate::safety::snapshot_from_values(
            &json!({"in_space": true, "ball_id": "self", "position": [0.0, 0.0, 0.0]}),
            &json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
            &json!({"shell_points": 0.0, "shell_points_cap": 100.0}),
            &json!({"hull_hp": 5_677.0, "hull_damage": 93.0}),
            &json!({"ships": []}),
            &limits,
        );
        let tribe_ship = NearbyShipSummary {
            ball_id: "tribe-1".into(),
            name: "TribeMate".into(),
            ship_name: "MateHull".into(),
            type_name: "Assembly".into(),
            npc: false,
            empty_hull: false,
            distance_m: 2_600.0,
            speed_mps: 20.0,
            speed_known: true,
            attacking_me: true,
            targeting_me: true,
            pilot_id: Some(42),
            friend: true,
            tribe_member: true,
            attacks_from_afar: false,
            position: None,
            target_shield: None,
        };
        snap.aggressors.push(tribe_ship.clone());
        snap.all_players.push(tribe_ship);

        // 93 / 5,677 HP = 1.6% hull loss by a live tribe member -> harmless graze.
        let graze = harmless_tribe_graze(&snap, 0.0, &limits).expect("minor tribe graze must be tolerated");
        assert_eq!(graze.pilot, "TribeMate");
        assert!((graze.hull_loss_hp - 93.0).abs() < 0.1);

        // Sustained tribe fire crossing 5% cumulative hull loss (350 / 5,677 = 6.2%) -> escalates.
        let mut heavy = snap.clone();
        heavy.hull_damage = 350.0;
        assert!(harmless_tribe_graze(&heavy, 0.0, &limits).is_none());

        // Low remaining hull (< 70%) -> escalates even on small new hit.
        let mut battered = snap.clone();
        battered.hull_damage = 1_800.0;
        assert!(harmless_tribe_graze(&battered, 1_750.0, &limits).is_none());

        // Moving stranger in view alongside the hit -> fails closed and escalates.
        let mut with_moving_stranger = snap.clone();
        with_moving_stranger.all_players.push(NearbyShipSummary {
            ball_id: "stranger-1".into(),
            name: "Stranger".into(),
            ship_name: "Hostile".into(),
            type_name: "Assembly".into(),
            npc: false,
            empty_hull: false,
            distance_m: 20_000.0,
            speed_mps: 50.0,
            speed_known: true,
            attacking_me: false,
            targeting_me: false,
            pilot_id: Some(99),
            friend: false,
            tribe_member: false,
            attacks_from_afar: false,
            position: None,
            target_shield: None,
        });
        assert!(harmless_tribe_graze(&with_moving_stranger, 0.0, &limits).is_none());

        // Real-log scenario: two peaceful shielded stationary strangers at 24.4 km and 33.1 km
        // (speed omitted by list_ships, neither attacking nor locking) with low group_fire danger
        // (0.46% death chance) do NOT disqualify a proven minor live-tribe graze.
        let shielded_stranger = |id: &str, name: &str, dist_m: f64, pid: u64| NearbyShipSummary {
            ball_id: id.into(),
            name: name.into(),
            ship_name: "Hull".into(),
            type_name: "Assembly".into(),
            npc: false,
            empty_hull: false,
            distance_m: dist_m,
            speed_mps: 0.0,
            speed_known: false,
            attacking_me: false,
            targeting_me: false,
            pilot_id: Some(pid),
            friend: false,
            tribe_member: false,
            attacks_from_afar: false,
            position: None,
            target_shield: Some(crate::shields::TargetShieldReading {
                state: crate::shields::ShieldState::Raised,
                age_s: Some(4.9),
                read_ms: Some(1_000),
                power_until_ms: Some(1_000 + 100_000_000),
                power_left_s: Some(100_000.0),
            }),
        };
        let mut with_peaceful_strangers = snap.clone();
        with_peaceful_strangers
            .all_players
            .push(shielded_stranger("stranger-a", "QuietA", 33_153.0, 101));
        with_peaceful_strangers
            .all_players
            .push(shielded_stranger("stranger-b", "QuietB", 24_404.0, 102));
        with_peaceful_strangers.danger = Some(crate::group_fire::Exposure {
            death_chance: 0.00462,
            max_death_chance: 0.15,
            damage_at_escape: 2_110.8,
            hull_left: 5_584.0,
            seconds_to_safety: 11.3,
            held_s: 0.0,
            leap_out_mps: 2_461.5,
            attackers: vec![],
        });
        assert!(
            harmless_tribe_graze(&with_peaceful_strangers, 0.0, &limits).is_some(),
            "peaceful shielded strangers at 24.4 km and 33.1 km must not disqualify a proven tribe graze"
        );

        // If an unshielded stranger is in view and group_fire says danger >= 5% (or must_leave),
        // the graze MUST fail closed and escalate.
        let mut with_dangerous_stranger = with_peaceful_strangers.clone();
        with_dangerous_stranger.all_players[1].target_shield = None;
        with_dangerous_stranger.danger.as_mut().unwrap().death_chance = 0.20;
        assert!(
            harmless_tribe_graze(&with_dangerous_stranger, 0.0, &limits).is_none(),
            "dangerous stranger estimate must still trigger escape"
        );

        // If an unshielded stranger is in view and no danger estimate is available, fail closed.
        let mut unestimated_stranger = with_peaceful_strangers;
        unestimated_stranger.all_players[1].target_shield = None;
        unestimated_stranger.danger = None;
        assert!(
            harmless_tribe_graze(&unestimated_stranger, 0.0, &limits).is_none(),
            "unshielded stranger without a danger estimate must fail closed"
        );

        // Peaceful tribe member in snap.friends with empty aggressors and +2% hull damage
        // (e.g. unseen sniper outside list_ships or unjudged raider) MUST fail closed (None).
        let mut peaceful_friend_snap = crate::safety::snapshot_from_values(
            &json!({"in_space": true, "ball_id": "self", "position": [0.0, 0.0, 0.0]}),
            &json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
            &json!({"shell_points": 0.0, "shell_points_cap": 100.0}),
            &json!({"hull_hp": 5_677.0, "hull_damage": 113.0}),
            &json!({"ships": []}),
            &limits,
        );
        peaceful_friend_snap.friends.push(NearbyShipSummary {
            ball_id: "tribe-peaceful".into(),
            name: "PeacefulMate".into(),
            ship_name: "MateHull".into(),
            type_name: "Assembly".into(),
            npc: false,
            empty_hull: false,
            distance_m: 1_500.0,
            speed_mps: 0.0,
            speed_known: true,
            attacking_me: false,
            targeting_me: false,
            pilot_id: Some(42),
            friend: true,
            tribe_member: true,
            attacks_from_afar: false,
            position: None,
            target_shield: None,
        });
        assert!(
            harmless_tribe_graze(&peaceful_friend_snap, 0.0, &limits).is_none(),
            "peaceful friend in snap.friends with empty aggressors must never mask an unseen shooter"
        );
    }

    #[tokio::test]
    async fn unlocked_tribe_cutting_laser_hit_with_peaceful_strangers_and_unclear_shooter_fail_closed() {
        use crate::daemon::EventSignals;
        use crate::exec::gate::check_step_snapshot;

        // Mirrors the live 7:58 PM EST log: unlocked Cutting Laser hits from a tribe mate at
        // 2.6 km (93 / 5,677 HP) with two peaceful stationary shielded strangers at 24.4 km and
        // 33.1 km (list_ships omits speed, attacking_me=false, targeting_me=false).
        let mut game = LeapGame::new([0.0; 3], [1.0, 0.0, 0.0], 0.0);
        game.ship.hull_damage = 93.0;
        game.tribe = Some(vec!["Mate"]);
        game.players = vec![
            ("Mate", [2_618.0, 0.0, 0.0], [0.0; 3]),
            ("QuietA", [33_153.0, 0.0, 0.0], [0.0; 3]),
            ("QuietB", [24_404.0, 0.0, 0.0], [0.0; 3]),
        ];
        game.tell_of_hit("30 from Mate [Assembly][TAG](Assembly) - Cutting Laser - Hits");
        game.tell_of_hit("32 from Mate [Assembly][TAG](Assembly) - Cutting Laser - Hits");
        let limits = SafetyLimits::default();
        let mut snap = read_safety_snapshot(&mut game, &limits).await.unwrap();
        snap.hull_hp = 5_677.0;
        snap.hull_damage = 93.0;
        // Mark the two distant strangers shielded and stationary, as observed in live shield feed.
        for p in &mut snap.all_players {
            if !p.tribe_member {
                p.speed_known = false;
                p.target_shield = Some(crate::shields::TargetShieldReading {
                    state: crate::shields::ShieldState::Raised,
                    age_s: Some(4.9),
                    read_ms: Some(1_000),
                    power_until_ms: Some(1_000 + 100_000_000),
                    power_left_s: Some(100_000.0),
                });
            }
        }
        snap.danger = Some(crate::group_fire::Exposure {
            death_chance: 0.00462,
            max_death_chance: 0.15,
            damage_at_escape: 2_110.8,
            hull_left: 5_584.0,
            seconds_to_safety: 11.3,
            held_s: 0.0,
            leap_out_mps: 2_461.5,
            attackers: vec![],
        });
        assert_eq!(
            snap.aggressors.iter().map(|a| a.name.as_str()).collect::<Vec<_>>(),
            vec!["Mate"],
            "unlocked Cutting Laser game_message must populate Mate in snap.aggressors"
        );
        let signals = std::sync::Arc::new(EventSignals::default());
        signals.ingest(
            &json!({"event": "game_message", "payload": {"kind": "combat", "text": "30 from Mate [Assembly][TAG](Assembly) - Cutting Laser - Hits"}}),
            None,
        );
        let options = crate::runner::RunOptions {
            signals: Some(std::sync::Arc::clone(&signals)),
            limits: limits.clone(),
            ..crate::runner::RunOptions::default()
        };
        assert!(
            check_step_snapshot(&mut game, &snap, 0.0, &limits, &options).is_ok(),
            "unlocked tribe Cutting Laser graze with peaceful shielded strangers must not abort"
        );
        assert!(!signals.tells_of_hit());

        // An unclear shooter ("Some object") alongside the tribe mate MUST fail closed.
        game.tell_of_hit("31 from Some object - Hits");
        assert!(
            check_step_snapshot(&mut game, &snap, 0.0, &limits, &options).is_err(),
            "unclear shooter ('Some object') must count as a stranger and abort"
        );
    }
}

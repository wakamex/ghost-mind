//! Core trait and error types shared between live Ghost Protocol clients and offline tests.

use anyhow::{Result, anyhow};
use ghost_world::leap::LeapShipParams;
use ghost_world::shapes::Hull;
use ghost_world::wire::{parse_root_turn_radius, slowest_turn_radius};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::ops::{Deref, DerefMut};
use std::sync::{Arc, MutexGuard};
use std::time::Duration;
use tokio::time::Instant;

/// Maximum number of read commands allowed in one Ghost Protocol JSON-RPC batch frame.
pub const MAX_BATCH_CALLS: usize = 16;

/// An error returned by the game client, with its JSON-RPC code and `data.code` reason.
#[derive(Debug, Clone, PartialEq)]
pub struct GameError {
    pub code: i64,
    pub reason: String,
    pub message: String,
    pub data: Value,
}

impl GameError {
    pub fn new(code: i64, reason: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            code,
            reason: reason.into(),
            message: message.into(),
            data: Value::Null,
        }
    }

    pub fn from_rpc_error(error: &Value) -> Self {
        Self {
            code: error["code"].as_i64().unwrap_or_default(),
            reason: error["data"]["code"]
                .as_str()
                .unwrap_or("error")
                .to_owned(),
            message: error["message"].as_str().unwrap_or_default().to_owned(),
            data: error["data"].clone(),
        }
    }
}

impl std::fmt::Display for GameError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} ({}): {}", self.reason, self.code, self.message)
    }
}

impl std::error::Error for GameError {}

/// A reply kept for later looks, with the time it came, the ship, solar system, and place then.
#[derive(Debug, Clone)]
pub struct KeptReply {
    pub at: Instant,
    pub ship_item_id: Option<u64>,
    pub solar_system_id: u64,
    pub place: Option<[f64; 3]>,
    pub reply: Value,
    /// True when the latest reading changed meaningfully from the previous one (e.g. cooling/warming).
    pub changing: bool,
}

/// Per-ship hull-damage baseline absorbed from harmless raiders during a step, invalidated on
/// landing, system change, ship swap, escape, or a new step starting at a higher baseline.
#[derive(Debug, Clone)]
pub struct StoodHullBase {
    pub ship_ball_id: Option<String>,
    pub solar_system_id: u64,
    pub step_baseline: f64,
    pub base_hull: f64,
    pub last_hull: f64,
    pub at: Instant,
}

/// Previous position/distance observation for a ship whose speed is omitted by `list_ships`
/// (build 3871971+), shared across `see_surroundings` polls to distinguish truly resting hulls
/// from moving or closing ships.
#[derive(Debug, Clone, Copy)]
pub struct ObservedShipSample {
    pub pos: Option<[f64; 3]>,
    pub own_pos: Option<[f64; 3]>,
    pub pos_err_m: f64,
    pub distance_m: f64,
    pub speed_mps: f64,
    pub closing: bool,
    pub verified: bool,
    pub at: tokio::time::Instant,
}

/// How far away a raider was at an earlier look, and whether it was closing in on the ship then.
#[derive(Debug, Clone, Copy)]
pub struct RaiderRange {
    pub at: tokio::time::Instant,
    /// Where our own ship was, if the game told it.
    pub own_pos: Option<[f64; 3]>,
    pub distance_m: f64,
    pub closing: bool,
}

/// Sorted online Leap engine and Leap Booster module IDs observed from `list_modules`, used to
/// detect when a ship's Leap/Booster fit changes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LeapFitSig {
    pub online_leaps: Vec<u64>,
    pub online_boosters: Vec<u64>,
}

/// What our orders have done to the ship's Sections since the game last listed them. After such an order the game
/// takes long over the next list, and is silent on the connection that asked for it until then.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum HullSince {
    /// Nothing.
    #[default]
    Listed,
    /// Some were cut off, so the list kept is right without them.
    Cut,
    /// Others came, of which the list kept does not tell.
    Grown,
}

/// A ship that ours has just hit, where it was at the last look, and how fast it may fly in m/s.
#[derive(Debug, Clone)]
pub struct Struck {
    pub type_name: String,
    pub at: [f64; 3],
    pub mps: f64,
    pub solar_system_id: u64,
    pub seen: tokio::time::Instant,
}

/// A ship that the game listed at the last look, and by what name its messages call it.
#[derive(Debug, Clone)]
pub struct Listed {
    pub name: String,
    pub type_name: String,
    pub solar_system_id: u64,
}

/// A ship that ours destroyed, and how far at most from `at` lies what it left.
#[derive(Debug, Clone)]
pub struct KillLeft {
    pub ball_id: String,
    pub type_name: String,
    pub at: [f64; 3],
    pub within_m: f64,
    pub solar_system_id: u64,
    pub since: tokio::time::Instant,
}

/// How long after an order that adds Sections a list without new ones counts as too old. Later it is the truth: the game
/// has refused the order late, or never carried it out.
const GROWN_SHOWS_WITHIN: Duration = Duration::from_secs(120);

fn section_id(named: &Value) -> Option<u64> {
    let id = &named["section_id"];
    id.as_u64().or_else(|| id.as_str()?.parse().ok())
}

/// What a client keeps from earlier replies.
#[derive(Debug, Clone, Default)]
pub struct Kept {
    /// The ship's Sections as the game last listed them, less those cut off since.
    pub sections: Vec<Value>,
    pub hull: HullSince,
    /// How many orders of ours have changed the hull. Tells an answer about the hull as it is from one about an older.
    pub hull_changes: u64,
    /// When an order of ours last changed the hull.
    pub hull_changed: Option<Instant>,
    /// When the game was last asked for the Sections of the hull as it is.
    pub sections_asked: Option<Instant>,
    /// The last temperature reading, for callers that can do without a new one while it holds.
    pub temperature: Option<KeptReply>,
    /// The last entry of `list_ships` that told what a ship is, by ball id.
    pub ships: HashMap<String, Value>,
    /// Recent position/distance observations by ship ball id for speed and closing verification.
    pub ship_samples: HashMap<String, ObservedShipSample>,
    /// The ships of the last look that ours may fire at, those it has just hit, by ball id, and its kills that nobody has
    /// seen to yet.
    pub listed: HashMap<String, Listed>,
    pub struck: HashMap<String, Struck>,
    pub kills: Vec<KillLeft>,
    /// The ranges of the raiders in view, by ball id.
    pub raider_ranges: HashMap<String, RaiderRange>,
    /// The ball id of the ship that last leapt, and how fast its Leap was in m/s.
    pub leap: Option<(String, f64)>,
    /// The ball id of the ship whose modules were last read, and what its Leaps were counted with then, when it has one online.
    pub leap_ship: Option<(String, LeapShipParams)>,
    /// The ball id of the ship that last released a Leap, and the measured delay (s) from the
    /// release order until `max_speed` fell back below leaping speed.
    pub leap_release_s: Option<(String, f64)>,
    /// Last measured `deactivate_module` RPC reply latency (s) on the ship's Leap module, used to
    /// size the minimum escape Leap pulse distance when server replies are slower than 0.11 s.
    pub leap_reply_s: Option<(String, f64)>,
    /// The ball id of the ship whose fitted modules were last freshly read or trimmed, and the
    /// exact module ids of its online Leap engines (each extra online Leap adds ~0.16 s to release
    /// delay). Written only from fresh `list_modules` fetches and `trim_extra_online_leaps`, never
    /// from stale cached module lists.
    pub online_leaps: Option<(String, Vec<u64>)>,
    /// Last `trim_extra_online_leaps` result `(ship_ball_id, online_leap_ids, preferred_leap_id, want_keep)`
    /// so untrimmable or booster-linked multi-Leap ships are not re-queried on every leg or tick
    /// until their set of online Leap module ids changes or a mission asks for fewer Leaps.
    pub leaps_trimmed: Option<(String, Vec<u64>, Option<u64>, usize)>,
    /// Latest observed `(ship_ball_id, LeapFitSig)` from `list_modules`, used to detect when the
    /// ship's Leap/Booster fit changes.
    pub leap_fit_sig: Option<(String, LeapFitSig)>,
    /// Recorded when `activate_module` on a Leap fails with a lasting refusal (e.g.
    /// `LeapNeedsBooster`): `(ship_ball_id, fit_sig_at_refusal)`. Suppresses further Leap attempts
    /// on that ship until the ship changes or its [`LeapFitSig`] changes.
    pub leap_permanently_refused: Option<(String, Option<LeapFitSig>)>,
    /// The ball id of the ship whose Sections the game last listed, and the reach of its root Section (m), by which it
    /// turns.
    pub turn_radius_m: Option<(String, f64)>,
    /// The character ids of the members of the ship's tribe, and when the game told them.
    pub tribe: Option<(Instant, HashSet<u64>)>,
    /// When the pilot last took a Psyche Inoculation.
    pub inoculated: Option<Instant>,
    /// When the pilot last wrapped a Thermal Salve.
    pub salved: Option<Instant>,
    /// When a player who is no friend was last in view.
    pub stranger: Option<Instant>,
    /// Last observed NPC raider: `(solar_system_id, ship_position, at)`.
    pub raider: Option<(u64, Option<[f64; 3]>, Instant)>,
    /// Per-ship hull-damage baseline absorbed from harmless raiders across step polls.
    pub hull_base: Option<StoodHullBase>,
    /// When the ship last landed at an empty place far away, and by when somebody who cast after it would be there too.
    pub empty_place: Option<(Instant, Instant)>,
    /// Active equidistant empty stop flown specifically for an inbound hidden-base cast:
    /// `(stop_position, destination_base_position, landed_at, followed_by)`.
    pub hidden_stop: Option<([f64; 3], [f64; 3], Instant, Instant)>,
    /// The whole shapes of the solid things in the ship's system, in world metres. They stay where they are.
    pub solids: HashMap<SolidKey, Arc<Hull>>,
    /// The shapes that are being read, page by page.
    pub solid_parts: HashMap<SolidKey, SolidPart>,
}

impl Kept {
    /// Keeps the Sections of a `list_sections` reply, and the reach of the root among them as the turn radius of the ship
    /// whose radius is kept. The question was asked after `changes` changes of the hull. Returns false for a reply that
    /// tells of an older hull: one that was changed since, or to which Sections came within the last two minutes that the
    /// reply still lacks.
    pub fn note_sections(&mut self, listed: &Value, changes: u64) -> bool {
        let Some(sections) = listed["sections"].as_array() else { return false };
        let is_kept = |section: &Value| self.sections.iter().any(|kept| section_id(kept) == section_id(section));
        let may_still_come = self.hull_changed.is_some_and(|at| at.elapsed() < GROWN_SHOWS_WITHIN);
        let lacks_some =
            self.hull == HullSince::Grown && may_still_come && !self.sections.is_empty() && sections.iter().all(is_kept);
        if changes != self.hull_changes || lacks_some {
            return false;
        }
        (self.sections, self.hull) = (sections.clone(), HullSince::Listed);
        if let Some((_, radius_m)) = &mut self.turn_radius_m
            && let Some(reach_m) = parse_root_turn_radius(listed)
        {
            *radius_m = reach_m;
        }
        true
    }

    /// Notes that the pilot sits in another ship. Sections that came to the last one may be this one's now.
    pub fn note_other_ship(&mut self) {
        if self.hull == HullSince::Cut {
            self.hull = HullSince::Listed;
        }
        self.sections.clear();
        self.note_change();
    }

    fn note_change(&mut self) {
        self.hull_changes += 1;
        self.hull_changed = Some(Instant::now());
        self.sections_asked = None;
    }

    /// Notes that an order to cut Sections off was given. Which of them are gone is [noted](Self::note_cut) once that is
    /// seen.
    pub fn note_cut_ordered(&mut self) {
        if self.hull == HullSince::Listed {
            self.hull = HullSince::Cut;
        }
        self.note_change();
    }

    /// Notes that the Sections `leaving` were cut off.
    pub fn note_cut(&mut self, leaving: &[u64]) {
        let leaves = |named: &Value| section_id(named).is_some_and(|id| leaving.contains(&id));
        let known = self.sections.len();
        self.sections.retain(|section| !leaves(section));
        let gone = known - self.sections.len();
        if self.hull == HullSince::Grown && gone < leaving.len() {
            // Some of those that came have left again, so the next list need not have any that is new.
            self.sections.clear();
        }
        for section in &mut self.sections {
            if let Some(joints) = section.get_mut("joints").and_then(Value::as_array_mut) {
                joints.retain(|joint| !leaves(joint));
            }
        }
        if self.hull == HullSince::Listed && gone > 0 {
            self.hull = HullSince::Cut;
        }
    }

    /// Notes that Sections were added to the ship. It may be steered from another one now, so it counts as one that
    /// turns slowly until the game has listed them.
    pub fn note_grown(&mut self) {
        self.hull = HullSince::Grown;
        if let Some((_, radius_m)) = &mut self.turn_radius_m {
            *radius_m = slowest_turn_radius();
        }
        self.note_change();
    }

    /// Notes an order that a mission gave by itself, by its raw command, if it changes the hull or puts the pilot into
    /// another ship. Nobody waits to see what came of it, so none of the Sections kept counts until the game has listed
    /// them again.
    pub fn note_raw_order(&mut self, command: &str, arguments: &Value) {
        match command {
            "merge_section" | "deliver_section" | "set_root_section" => self.note_grown(),
            // Without `confirm` the game only tells what would leave.
            "detach_section" if arguments["confirm"] == true => self.note_cut_ordered(),
            "board_ship" | "board_berthed_ship" | "launch_berthed_ship" | "activate_shell" | "self_destruct" => {
                self.note_other_ship();
            }
            _ => return,
        }
        self.sections.clear();
    }

    /// Updates the ship's observed `(online_leap_ids, online_booster_ids)` fit signature and
    /// clears any remembered permanent Leap refusal if the ship or its Leap/Booster fit changed.
    pub fn note_leap_fit(
        &mut self,
        ship_ball_id: Option<&str>,
        online_leaps: &[u64],
        online_boosters: &[u64],
    ) {
        let Some(id) = ship_ball_id.filter(|s| !s.is_empty()) else {
            return;
        };
        let mut online_leaps = online_leaps.to_vec();
        online_leaps.sort_unstable();
        let mut online_boosters = online_boosters.to_vec();
        online_boosters.sort_unstable();
        let sig = LeapFitSig {
            online_leaps,
            online_boosters,
        };
        self.leap_fit_sig = Some((id.to_owned(), sig.clone()));
        if let Some((refused_ship, refused_sig)) = &mut self.leap_permanently_refused {
            if !refused_ship.is_empty() && refused_ship != id {
                self.leap_permanently_refused = None;
            } else if let Some(rsig) = refused_sig {
                if rsig != &sig {
                    self.leap_permanently_refused = None;
                }
            } else {
                *refused_sig = Some(sig);
            }
        }
    }

    /// Remembers that Leap activation was permanently refused on `ship_ball_id` under `fresh_fit`
    /// (read from a fresh `list_modules` right at the refusal when available, otherwise falling
    /// back to the last observed fit) so flights proceed on engines without retrying until the
    /// fit changes or fresh `list_abilities` reports the Leap usable again.
    pub fn note_permanent_leap_refusal(
        &mut self,
        ship_ball_id: Option<&str>,
        fresh_fit: Option<LeapFitSig>,
    ) {
        let id = ship_ball_id.unwrap_or("").to_owned();
        let sig = if let Some(sig) = fresh_fit {
            if !id.is_empty() {
                self.leap_fit_sig = Some((id.clone(), sig.clone()));
            }
            Some(sig)
        } else {
            self.leap_fit_sig
                .as_ref()
                .filter(|(s, _)| id.is_empty() || s == &id)
                .map(|(_, sig)| sig.clone())
        };
        self.leap_permanently_refused = Some((id, sig));
    }

    /// Clears a remembered permanent Leap refusal for `ship_ball_id` when a fresh `list_abilities`
    /// reports the Leap usable again (covering carrier or HUD-slot recovery under unchanged IDs).
    pub fn note_leap_usable(&mut self, ship_ball_id: Option<&str>) {
        let Some((refused_ship, _)) = &self.leap_permanently_refused else {
            return;
        };
        let matches_ship = match ship_ball_id.filter(|s| !s.is_empty()) {
            Some(id) => refused_ship.is_empty() || refused_ship == id,
            None => true,
        };
        if matches_ship {
            self.leap_permanently_refused = None;
        }
    }

    /// True when Leap activation was permanently refused for `ship_ball_id` and the fit has not
    /// changed since.
    pub fn is_leap_permanently_refused(&self, ship_ball_id: Option<&str>) -> bool {
        let Some((refused_ship, _)) = &self.leap_permanently_refused else {
            return false;
        };
        match ship_ball_id.filter(|s| !s.is_empty()) {
            Some(id) => refused_ship == id || refused_ship.is_empty(),
            None => true,
        }
    }
}

/// The pages of a shape read so far, from the place `from`. The next one begins after `skip` triangles.
#[derive(Debug, Clone)]
pub struct SolidPart {
    pub from: [f64; 3],
    pub skip: u64,
    pub hull: Hull,
}

/// What tells one solid thing from another, also after the game gave its ball id to something else.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SolidKey {
    pub system: u64,
    pub ball_id: String,
    pub radius_m: u64,
}

/// Borrowed or mutex-locked handle to a client's [`Kept`] cache, allowing sibling connections to
/// share one live cache without changing mock clients.
pub enum KeptGuard<'a> {
    Borrowed(&'a mut Kept),
    Locked(MutexGuard<'a, Kept>),
}

impl Deref for KeptGuard<'_> {
    type Target = Kept;

    fn deref(&self) -> &Self::Target {
        match self {
            Self::Borrowed(kept) => kept,
            Self::Locked(guard) => guard,
        }
    }
}

impl DerefMut for KeptGuard<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        match self {
            Self::Borrowed(kept) => kept,
            Self::Locked(guard) => guard,
        }
    }
}

/// Minimal async client interface shared between live `Client` and offline test clients.
#[allow(async_fn_in_trait)]
pub trait GhostClient {
    /// A further connection to the same game.
    type Beside: GhostClient + 'static;

    async fn call(&mut self, command: &str, arguments: Value) -> Result<Value>;
    /// Opens a further connection for the same character, under the same lease and with what this one knows. The game
    /// answers there while it still works on an order that was given here, and the other way round.
    async fn beside(&self) -> Result<Self::Beside>;
    fn holds_lease(&self) -> bool;
    /// Asks once for the character's writer lease, which keeps other programs from acting. Fails while one of them
    /// has it.
    async fn try_claim(&mut self, controller_id: &str, ttl_seconds: u32) -> Result<Value>;
    /// Gives the lease back, if this client has it. The game then ends a guided flight begun under it.
    async fn release(&mut self) -> Result<()>;

    /// Waits up to `timeout` for one of the named game events, keeping the connection and lease
    /// alive. Any combat event ends the wait too. When several came, the one named first counts and the
    /// others are over. Returning `Ok(None)` means no such event arrived before `timeout` (or this
    /// connection has no event feed).
    async fn wait_event(&mut self, names: &[&str], timeout: Duration) -> Result<Option<Value>>;

    /// Runs 1 to `MAX_BATCH_CALLS` (16) read commands. Defaults to sequential calls; live clients
    /// override this to send a single JSON-RPC array frame.
    async fn call_batch(&mut self, calls: &[(&str, Value)]) -> Result<Vec<Result<Value>>> {
        if calls.is_empty() || calls.len() > MAX_BATCH_CALLS {
            return Err(anyhow!(GameError::new(
                -32600,
                "invalid_request",
                format!("a batch holds 1 to {MAX_BATCH_CALLS} read calls"),
            )));
        }
        let mut out = Vec::with_capacity(calls.len());
        for (command, arguments) in calls {
            out.push(self.call(command, arguments.clone()).await);
        }
        Ok(out)
    }

    /// Writes a decision to the log when `key` is not the one last given under this `name`. The first key
    /// is taken to be empty. A client without a log, as here, drops it.
    fn log_change(&mut self, _name: &str, _key: &str, _payload: Value) {}

    /// What is kept from earlier replies. A client without room for it has everything read at every look. There
    /// is no default, because a wrapper that forgets to pass this on would go unnoticed.
    fn kept(&mut self) -> Option<KeptGuard<'_>>;

    /// Time since the ship last landed from a cast, after which the game keeps hold of it for some
    /// seconds. `None` when this client has heard of no landing. No default either, for the same reason.
    fn since_landing(&self) -> Option<Duration>;

    /// The events called `name` that came within the last `within`, as far as they are kept. `None` when this client
    /// hears of no events. No default either.
    fn recent_events(&self, name: &str, within: Duration) -> Option<Vec<Value>>;

    /// Takes note of the ships, by ball id, whose attacks are no reason to leave as long as they do not hit, for all who
    /// [follow the same events](crate::events::EventFeed::set_harmless). No default either.
    fn set_harmless(&self, ships: HashSet<String>);

    /// Whether the game's window is in front, as it is for a pilot who flies by hand. `None` where nothing tells. No
    /// default either.
    fn is_in_front(&self) -> Option<bool>;
}

/// Parses a transient Ghost Protocol throttle or rate-limit refusal into a retry delay.
///
/// Covers server-side `ThrottleGeneric: remainingTime <n>`, which counts in units of 100 ns (a
/// second `stop` within a second is refused this way), client-side `rate_limited` /
/// `"One read every X s: wait Y s"` refusals, and a connection's own limit (see [`room_wait`]).
pub fn rate_limit_wait(error: &anyhow::Error) -> Option<Duration> {
    if let Some(wait) = room_wait(error) {
        return Some(wait);
    }
    let text = error.to_string();
    if text.contains("ThrottleGeneric") {
        let units: u64 = text
            .split("remainingTime ")
            .nth(1)
            .and_then(|s| s.split(|c: char| !c.is_ascii_digit()).next())
            .and_then(|n| n.parse().ok())
            .unwrap_or(10_000_000);
        let wait = Duration::from_nanos(units.saturating_mul(100)).min(Duration::from_secs(5));
        return Some(wait + Duration::from_millis(50));
    }

    let (game_rate, data_wait) = error
        .downcast_ref::<GameError>()
        .map(|ge| {
            (
                ge.reason == "rate_limited",
                ge.data["wait_seconds"]
                    .as_f64()
                    .or_else(|| ge.data["retry_after"].as_f64()),
            )
        })
        .unwrap_or((false, None));

    if game_rate || text.contains("One read every") || text.contains("rate_limited") {
        let text_wait = text
            .split("wait ")
            .nth(1)
            .and_then(|s| s.split(|c: char| !c.is_ascii_digit() && c != '.').next())
            .and_then(|s| s.parse::<f64>().ok());
        let secs = data_wait.or(text_wait).unwrap_or(2.0).clamp(0.01, 5.0);
        return Some(Duration::from_secs_f64(secs + 0.15));
    }
    None
}

/// Time until a connection has room for one more request, when it refused one because it had taken too many. It
/// takes 20 a second and up to 40 at once, and the refusal tells the rate.
pub(crate) fn room_wait(error: &anyhow::Error) -> Option<Duration> {
    let rate_per_s = error.downcast_ref::<GameError>()?.data["detail"]["rate_per_s"].as_f64()?;
    Duration::try_from_secs_f64(1.0 / rate_per_s).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parses_throttle_generic_in_units_of_100_ns() {
        let err = anyhow!(GameError::new(
            -32000,
            "game_error",
            "ThrottleGeneric: remainingTime 7500000"
        ));
        let wait = rate_limit_wait(&err).expect("should parse throttle delay");
        assert_eq!(wait, Duration::from_millis(800));
    }

    #[test]
    fn parses_rate_limited_from_data_and_text() {
        let err = anyhow!(GameError {
            code: -32005,
            reason: "rate_limited".into(),
            message: "One read every 2.0 s: wait 1.4 s".into(),
            data: json!({"code": "rate_limited", "wait_seconds": 1.4}),
        });
        let wait = rate_limit_wait(&err).expect("should parse rate_limited delay");
        assert!((wait.as_secs_f64() - 1.55).abs() < 1e-6);

        let text_only = anyhow!("One read every 2.0 s: wait 0.8 s");
        let wait2 = rate_limit_wait(&text_only).expect("should parse text wait");
        assert!((wait2.as_secs_f64() - 0.95).abs() < 1e-6);

        // As the live game refuses the 41st request at once.
        let too_many = anyhow!(GameError::from_rpc_error(&json!({
            "code": -32002,
            "message": "Too many requests on this connection",
            "data": {"code": "rate_limited", "detail": {"rate_per_s": 20.0, "burst": 40}}
        })));
        assert_eq!(rate_limit_wait(&too_many), Some(Duration::from_millis(50)));
    }

    #[test]
    fn ignores_non_throttle_errors() {
        let err = anyhow!(GameError::new(-32001, "not_paired", "Not paired"));
        assert!(rate_limit_wait(&err).is_none());
    }
}

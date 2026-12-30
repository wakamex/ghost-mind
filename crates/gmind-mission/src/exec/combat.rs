//! The `kite_drill` step, which shoots at NPC ships of the allowed types with one weapon and logs what came of
//! each shot, and the shots of the daemon's fight-back with a gun that the pilot aims.
//!
//! The game says neither how other ships move nor when a weapon is ready again, so both work out the first
//! from two looks at the target and watch for the second. What a shot did stands in the game's message list,
//! among the shots of others.

use crate::daemon::{now_ms, parse_combat_game_message};
use crate::exec::{ExecContext, Lookout};
use crate::exec::dock::{loot_with_room, see_emptied};
use crate::exec::escape::break_off;
use crate::exec::gate::{check_stop_only, verify_snapshot};
use crate::exec::leap::{LONGEST_LOOK_M, LeapLeg, coast_tau_s};
use crate::exec::nav::{fly_point, order_flight};
use crate::exec::pace::{Patience, SOON, wait_for, wait_out};
use crate::exec::pickup::{come_into_reach, lootable_within, matching_loot_targets};
use crate::exec::weave::perpendicular;
use crate::friends::{Friends, cached_tribe_members, is_tribe_member, know_tribe_now, refresh_tribe_now};
use crate::resolve::{ResolvedModule, parse_vec3, place_told, resolve_ability, resolve_modules};
use crate::runner::{RunOptions, on_heap};
use crate::stack::{SavedWork, StackFileEntry, StackedState, load_stack_file};
use crate::raid::Raid;
use crate::safety::{
    NearbyShipSummary, SafetyLimits, SafetySnapshot, character_id, fire_back_refusal,
    list_ships, read_safety_snapshot_with, recall,
};
use crate::step::ModuleTarget;
use crate::telemetry::LogSink;
use anyhow::{Context, Result, bail};
use ghost_world::cast::{ESCAPE_LEAP_MIN_CAP_MJ, parse_cast_quote};
use ghost_world::flight::DRAG_ASIDE;
use ghost_world::lead::flown_s;
use ghost_world::safety_filter::{BEAM_STATIC_CLEARANCE_M, BEAM_STOP_REACTION_S, point_to_segment_distance};
use ghost_world::shapes::{Vec3, add, cross, dot, norm, normalize, scale, sub};
use ghost_world::track::Course;
use ghost_world::wire::parse_fitted_modules;
use gmind_client::GhostClient;
use serde_json::{Value, json};
use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::ops::RangeInclusive;
use std::sync::Mutex;
use std::time::Duration;
use tokio::time::Instant;

mod ballistics;
mod defend;
mod drill;
pub(crate) mod helm;
mod spar;
mod track;
#[cfg(test)]
mod tests;

pub use ballistics::{LeapPulsePlan, compute_railgun_lead, lead_point, plan_leap_pulse, predict_coasting_launch};
pub use defend::FightTrack;
pub(crate) use defend::{FightMoves, shoot_back};
pub use drill::{KiteDrillParams, SparParams, execute_kite_drill, is_allowed_drill_target};
pub(crate) use drill::helm_of;
pub use track::Track;

use ballistics::*;
use defend::*;
use drill::*;
use track::*;

use helm::{FriendTracks, Helm, shows_leap};

const BALLISTICS_EPSILON: f64 = 1e-9;
/// How long after an order to fire a Railgun's slug leaves the gun, by default: 18 high-speed live shots showed
/// 37 ms median launch position advance (35 ms minimizes both along-track launch offset and counterfactual miss).
pub(crate) const LAUNCH_S: f64 = 0.035;
/// How often a drill that follows the lead turns its aim between an order to fire and the slug's leaving: the cadence of
/// the simulated duels in which that won more of them.
const AIM_EVERY: Duration = Duration::from_millis(100);
/// How long after an order to fire a drill turns its aim at most, should the gun not show its cooldown, which it has
/// shown about 0.6 s after the order.
const AIM_FOR_AT_MOST_S: f64 = 1.5;
/// Minimum radial coast distance (m) of a minimum-duration Leap pulse.
const MIN_PULSE_COAST_M: f64 = 3_000.0;
/// Approximate radial gain (m) per second of Leap pulse.
const LEAP_PULSE_GAIN_PER_S_M: f64 = 9_500.0;
/// Default Railgun slug speed (m/s).
pub const DEFAULT_SLUG_SPEED_MPS: f64 = 8_000.0;
/// How far a slug flies.
const SLUG_REACH_M: f64 = 45_000.0;
/// The farthest target of a drill by default, short of the reach of a slug.
pub(crate) const DRILL_MAX_RANGE_M: f64 = SLUG_REACH_M - 2_000.0;
/// Default `max_shots` for held-beam drills (`Cutting Laser` / `Needle`) when omitted in the step,
/// so multi-laser ships can re-engage after temporary holds (shield, friend in line, helm Leap).
pub(crate) const DEFAULT_BEAM_MAX_SHOTS: usize = 50;
/// Effective speed (m/s) used to represent an instantaneous beam segment in `SlugWay` clearance checks.
const BEAM_SPEED_MPS: f64 = 1_000_000.0;
/// Minimum capacitor (MJ) to keep held beams firing while preserving escape Leap headroom.
const BEAM_MIN_CAP_MJ: f64 = ESCAPE_LEAP_MIN_CAP_MJ + 5.0;
/// Minimum capacitor (MJ) to open or re-open held beams (5 MJ hysteresis above [`BEAM_MIN_CAP_MJ`]).
const BEAM_START_CAP_MJ: f64 = ESCAPE_LEAP_MIN_CAP_MJ + 10.0;
/// Cadence for refreshing `aim_weapon` on actively firing beams (5 Hz).
const BEAM_AIM_EVERY: Duration = Duration::from_millis(200);
/// Short backoff before retrying a beam that returned a transient cooldown, empty, or energy error.
const BEAM_RETRY_AFTER: Duration = Duration::from_secs(2);
/// Backoff before retrying an extra beam that was refused while other beams are already firing.
const BEAM_REFUSED_BACKOFF: Duration = Duration::from_secs(10);
/// Backoff before retrying a beam that dropped due to `TooHot`.
const BEAM_HOT_BACKOFF: Duration = Duration::from_secs(10);

pub(crate) fn is_cutting_laser_name(name: &str) -> bool {
    name.to_ascii_lowercase().contains("cutting laser")
}

pub(crate) fn is_beam_weapon_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.contains("cutting laser") || lower.contains("needle")
}

pub(crate) fn target_is_beam_weapon(target: &ModuleTarget) -> bool {
    match target {
        ModuleTarget::ByName(name) => is_beam_weapon_name(name),
        ModuleTarget::ByType(by) => is_beam_weapon_name(&by.type_name),
        ModuleTarget::ById(_) => false,
    }
}

/// Effective firing range (m) for a `kite_drill` weapon, including Cutting Lasers (`LASER_KILL_RANGE_M`).
/// Kept separate from `ghost_world::wire::combat_weapon_range_m` so `gun_power` does not power down
/// mining ships' Cutting Lasers at rest.
pub(crate) fn drill_weapon_range_m(name: &str) -> Option<f64> {
    if is_cutting_laser_name(name) {
        Some(ghost_world::cast::LASER_KILL_RANGE_M)
    } else {
        ghost_world::wire::combat_weapon_range_m(name)
    }
}

/// Default firing reach (m) for a `kite_drill` step when `max_range_m` is omitted.
pub(crate) fn default_drill_reach_m(weapon: Option<&ModuleTarget>) -> f64 {
    let name = match weapon {
        Some(ModuleTarget::ByName(name)) => Some(name.as_str()),
        Some(ModuleTarget::ByType(by)) => Some(by.type_name.as_str()),
        Some(ModuleTarget::ById(_)) | None => None,
    };
    name.and_then(drill_weapon_range_m)
        .map(|reach| reach.min(DRILL_MAX_RANGE_M))
        .unwrap_or(DRILL_MAX_RANGE_M)
}
/// How a drill tells that it found nothing to shoot at, which another try at once does not change.
pub(crate) const NO_TARGET: &str = "no ROE-allowed NPC";
/// How a named-ship drill tells that no matching resting ship is in view.
pub(crate) const NO_SHIP: &str = "no resting ship named";
/// How a named-ship drill tells that the ship(s) of that name in view cannot be used.
pub(crate) const REFUSED_SHIP: &str = "named ship refused";
/// Minimum distance to keep from a named resting ship, and the lowest `keep` distance that lint accepts for one.
pub(crate) const NAMED_SHIP_MIN_M: f64 = 1_000.0;
pub(crate) const NAMED_SHIP_KEEP_MIN_M: f64 = 1_500.0;
/// How a drill tells that a line of its moves has made it leave, after which the escape gets the ship away.
pub(crate) const BROKE_OFF: &str = "broke off";
/// What a shot takes from the capacitor.
const SLUG_MJ: f64 = 30.0;
/// A shot has to leave enough for the Leap that would get the ship away.
pub(crate) const SHOT_MIN_CAP_MJ: f64 = SLUG_MJ + ESCAPE_LEAP_MIN_CAP_MJ;
/// Looks, one every `SOON`, to give a weapon until it can fire: it comes online in 3 s, loads for some 11 s and
/// is locked for 14 s when it is too hot.
const READY_LOOKS: usize = 80;
/// Time between looks at the ship and its target.
const LOOK: Duration = Duration::from_secs(1);
/// How far round its target the drill moves each time that something blocks the line to every target, and how often it
/// does so before a slug hits. Five ferals took no hit from two places 20 degrees round them apart.
const ROUND_DEG: f64 = 30.0;
const ROUNDS: usize = 3;
/// A slug that passes this close to where the drill saw its target when it got there should have met it. Two in a row
/// of which the game tells no hit count as a line that something blocks which no look shows, and one where a cast quote
/// along the line saw something in the way.
const MET_M: f64 = 10.0;
const UNMET: usize = 2;
/// What keeps such slugs from a target keeps them from the targets that stand this near it as well, which may stand
/// behind the same thing: five ferals that stood within 1 km of each other took no hit from 66 slugs.
const BESIDE_M: f64 = 15_000.0;
/// A target slower than this stands still, which a drill checks the line to with a cast quote before its first slug.
const STILL_MPS: f64 = ghost_world::ship_log::MOVING_MPS;
/// How far short of the target's hull that quote ends, so that the target itself is not what is in the way, and the
/// shortest hop that the game quotes.
const QUOTE_SHORT_M: f64 = 1_000.0;
const SHORTEST_HOP_M: f64 = 1_000.0;
/// Time between looks at a weapon from a pause before the time after a shot at which it could fire again after an
/// earlier one, since the game tells of no weapon that is ready. With a read taking some 25 ms, these looks and those
/// at the ship stay within the 20 requests a second that the game takes.
const QUICK: Duration = Duration::from_millis(50);
/// How long a drill keeps its looks at a target, to tell where it was when a slug got there: longer than a drill's turn
/// and Leap across the line to the target take, 5 to 9 s in the game, which see no look at it where the drill has no
/// [`Eyes`]. Its course counts the looks of the last [`ghost_world::track::WINDOW_S`] only.
const COURSE_KEPT: Duration = Duration::from_secs(12);
/// A course is known only while the newest look at the target is this young.
const COURSE_FRESH: Duration = Duration::from_secs(1);
/// How often the drill looks at its target while it has one, besides the look before each slug, where it has no [`Eyes`].
/// A look asks for the ship's state and the target's direction together, so that both are of one tick, and the game
/// counts that as three of the 20 requests a second that it takes on a connection. The drill's other questions take
/// some 10 a second on a link that answers at once, so that a look every 500 ms leaves room for the orders of a shot.
const LOOKS_EVERY: Duration = Duration::from_millis(500);
/// How often the drill's [`Eyes`] look at its target, on a connection of their own: 15 of the 20 requests a second that
/// the game takes on it, while the server moves the ships some 20 times a second. Every second look also asks where one of
/// the players' ships within a slug's reach is, each in turn, which leaves room for 2.5 requests a second.
const EYES_EVERY: Duration = Duration::from_millis(200);
/// The time between two of the moments at which a check of a slug's way takes where the slug and a player's ship are,
/// between which both count as flying straight: a ship that circles 2 km round at 2 km/s strays from that by some 2.5 m.
const PASS_STEP_S: f64 = 0.1;
/// How long after fight-back last shot at a ship the daemon looks at it between its ticks: longer than a tick or two.
const FIGHT_WATCHED: Duration = Duration::from_secs(3);
/// A gun that fired is ready again no sooner than this: two Railguns took 3.8 and 4.5 s from one order to the next.
const CYCLES_FROM: Duration = Duration::from_millis(3_500);
/// How far on the drill checks where the course of each look put the target, and how near to that time the looks
/// before and after have to be to tell where it was.
const AHEAD_S: f64 = 4.0;
const CHECKED_WITHIN: Duration = Duration::from_secs(1);
/// How far the speed of a coasting ship may stray from its coast between two looks that both show it as it moves. The
/// game's looks agreed within 0.4%, and one taken just after a Leap ended was 37 to 43% off.
const SETTLED: f64 = 0.01;
/// How long after a Leap the drill looks at most for the game to show the ship as it moves. It took the game up to
/// 0.5 s after the order to stop. One look at the ship is one request, and the looks of a second fit in the 40 that the
/// game takes at once.
const SETTLES_WITHIN: Duration = Duration::from_secs(1);
/// The game tells of a hit within this time after the slug should be there.
const TOLD_WITHIN_S: f64 = 1.5;
/// The game lists an NPC ship some seconds after the ship comes near it, by a cast or by a Leap. After 6 landings
/// near NPC ships it had listed them all within this time.
const SHIPS_LISTED: Duration = Duration::from_secs(9);
/// Attempts to fire that may fail in a row.
const MISFIRES: usize = 3;
/// Time constant with which a coasting ship slows down.
const COAST_TAU_S: f64 = 4.0;
/// A ship that goes faster than this is in a Leap or coasts from one, as no engine drives a ship so fast. Whether a Leap
/// still drives it, its speed over the newest looks of at least so long tells, against its speed over as long before.
const LEAPS_FROM_MPS: f64 = 500.0;
const LEAP_SEEN_OVER_S: f64 = 0.4;
/// Ships fly no faster than this without a Leap.
pub(crate) const CRUISE_MPS: f64 = 80.0;
/// How near a drill has to come to the point from which it shoots at a target that was out of reach.
const MOVE_UP_GAP_M: f64 = 2_000.0;
/// Owners with these ids are the game's own factions. An owner that is a player has a larger one.
const FACTION_IDS: RangeInclusive<u64> = 500_000..=599_999;


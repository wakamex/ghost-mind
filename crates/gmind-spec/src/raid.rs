//! What the raiders around the ship could do to it before it got away, if they all attacked now.
//!
//! A raider's shot lands at once, so the ship cannot evade it, but many miss, and more of them from farther away. How
//! often a raider of each kind shoots, how hard its gun hits, how far it reaches and how fast the raider comes nearer are
//! figures of the game. Only the game's server knows how likely a shot is to hit. One rule fits the 1,005 shots by nine
//! kinds whose shooter the logs tell, however fast the ship flew: every second one hits from a sixteenth of the gun's
//! accuracy falloff. It holds from afar too: from beyond a third of the falloff it expects 7 hits of the 1,288 shots in
//! ten days of logs, and 6 were. A hit does between half and one and a half times the usual damage of its kind.
//!
//! So [`Raid`] goes through the shots that they would fire until the ship is gone, and works out the chance of each
//! number of hull points that it may have left. For a kind that it does not know, it does so for five equally likely
//! cases, from a gun much weaker than the guess to a much stronger one.
//!
//! Their guns still reach the ship after a Leap, so it gets away from them by cast. They hit it far less often from
//! there, though, and a cast takes a while. So the ship Leaps away first when it is likelier to live through both than
//! through a cast from where it is.
//!
//! That a cast now would save the ship is no reason to wait for the first hit, though. Raiders who close in on a ship
//! that can neither fight them nor raise a shield go on until it is gone. So for such a ship [`Raid::weigh_staying`]
//! also asks what becomes of it if it goes on with its work, and it leaves when it is unlikely to live through that. The
//! hits can also destroy the Section with its cast gear long before the ship, which then has no way out any more. So it
//! leaves as well when it could lose that before its cast has charged.
//!
//! A hit of an Armilla or a Mycena also brings Corruption to the pilot's shell, as none of 219 hits of other kinds did.
//! It rises by 0.5% to 3.5% a second while they go on, and for some 15 s longer. Beside an Armilla it was full after 44 s
//! and then injured the shell by 10 points every 3 s, of which 100 kill. Once nobody hits the ship any more it falls by
//! 1% a second. So the ship leaves at the first sign of it, and by Leap, because a cast alone takes nearly as long as
//! all of that.

use crate::industry_types::FORMS_S;
use crate::industry_types::{RUN_HP, RUN_S};
use crate::group_fire::{LEAP_STARTS_S, MAX_DEATH_CHANCE, REACT_S, hold_left_s};
use crate::safety::{LONGEST_BEAM_M, NearbyShipSummary};
use ghost_world::leap::DEFAULT_ESCAPE_LEAP_DISTANCE_M;
use ghost_world::shapes::{Vec3, add, scale};
use serde::Serialize;
use std::f64::consts::E;

/// From the decision to cast away until nothing hits the ship any more: 5 to 7 s until the cast charges, 14.4 s of
/// charge for a place 300 million km away in empty space, and the time in which it forms. In 87 s of transits and
/// landings raiders fired 3 shots, where 29 were due.
const CAST_AWAY_S: f64 = 6.0 + 14.4 + FORMS_S;
/// The same for a cast that only goes [`HOP_M`](crate::guard::HOP_M), which charges for 3.7 s.
const HOP_AWAY_S: f64 = 6.0 + 3.7 + FORMS_S;
/// From a landing until the game takes the next cast: 19.9 to 21.6 s in 94 readings.
const NEXT_CAST_S: f64 = 20.5;
/// How long a ship goes on with its work where it is, as a harvest does at its rocks, before it would leave anyway. A
/// mission sets its own with `raider_outlook_s`.
pub const RAIDER_OUTLOOK_S: f64 = 180.0;
/// The shares of its hull points at which a ship may lose its cast gear, each as likely as the others. In the one case in
/// the logs it went at some 69%. How far apart they lie is a guess.
const GEAR_GOES_AT: [f64; 5] = [0.9, 0.8, 0.7, 0.5, 0.25];
/// The chance of losing the cast gear above which a ship leaves raiders who close in. A mission sets its own with
/// `max_gear_loss_chance`.
pub const MAX_GEAR_LOSS_CHANCE: f64 = 0.10;
/// How much less likely the ship has to die by a Leap first, because that takes it half a minute longer.
const WORTH_A_LEAP: f64 = 0.01;
/// From this share of a gun's accuracy falloff every second shot hits. The shots in the logs allow 1/17.6 to 1/14.3.
const EVERY_SECOND_HITS: f64 = 1.0 / 16.5;
/// Distance (m) within which listed armed non-peaceful ferals guard a wreck stop and must be cleared before looting.
pub const FERAL_GUARD_M: f64 = 50_000.0;
/// Maximum share of remaining hull a ship is allowed to expect to spend clearing ferals at one stop.
pub const CLEAR_MAX_HULL_FRAC: f64 = 0.40;
/// Maximum expected incoming DPS (HP/s) allowed during a clearing drill so weapon hits do not overheat the ship.
pub const CLEAR_MAX_DPS: f64 = 20.0;

/// Calibrated thresholds for autonomous feral fight-or-leave decisions.
pub const AUTO_FIGHT_MAX_CLEAR_HULL_FRAC: f64 = 0.30;
pub const AUTO_FIGHT_MAX_CLEAR_DPS: f64 = CLEAR_MAX_DPS;
pub const AUTO_FIGHT_LEAVE_HULL_FRAC: f64 = 0.55;
pub const AUTO_FIGHT_HULL_PACE_MARGIN: f64 = 0.60;
pub const AUTO_FIGHT_MIN_SLUG_RESERVE: usize = 8;
pub const AUTO_FIGHT_MIN_CAP_MJ: f64 = 120.0;
pub const AUTO_FIGHT_ENTRY_MIN_CAP_MJ: f64 = 200.0;
pub const AUTO_FIGHT_MAX_SHELL_POINTS: f64 = 20.0;
pub const AUTO_FIGHT_OVERHEAT_MARGIN_K: f64 = 120.0;
/// Step of the hull points that the ship may have left.
const STEP_HP: f64 = 10.0;
/// The middles of five equal shares of all cases, in standard deviations. Neighbours lie apart, because the starts of a
/// Leap go through them in turn.
const CASES: [f64; 5] = [0.0, 0.52, 1.28, -1.28, -0.52];
/// The same shares for the damage of a hit, as shares of the usual one.
const HITS: [f64; 5] = [0.6, 0.8, 1.0, 1.2, 1.4];

/// The gun of a kind of raider, by the game's figures.
struct Gun {
    /// Hull points that a usual hit takes: its damage of all four sorts, times its "Damage Modifier". The 147 hits in the
    /// logs did just that on average.
    hit_hp: f64,
    /// Seconds between two shots, the page's "Rate of fire".
    every_s: f64,
    /// Its "Accuracy falloff".
    falloff_m: f64,
    /// How fast the raider comes nearer, its "Maximum Velocity".
    mps: f64,
    /// By what factor the damage and the reach may usually be off.
    doubt: f64,
    /// The chance that hits of this kind bring Corruption.
    corrupts: f64,
}

impl Gun {
    fn of(kind: &str) -> Self {
        let (hit_hp, every_s, falloff_m, mps) = match kind {
            "Frail Mycena" => (27.5, 9.0, 33_133.0, 40.0),
            "Mycena" => (44.0, 9.0, 33_133.0, 55.0),
            "Armilla" => (38.5, 4.0, 50_000.0, 100.0),
            // Each of these three names stands for two kinds, neither of which has been met. This is the stronger one.
            "Calliphor" => (567.0, 5.0, 975_001.0, 700.0),
            "Histerid" => (384.0, 7.0, 323_333.0, 490.0),
            "Dermestid" => (850.0, 8.0, 318_333.0, 280.0),
            "Caird" => (30.0, 7.5, 171_889.0, 45.0),
            "Luthier" => (38.7, 6.5, 196_444.0, 55.0),
            "Ostler" => (48.0, 6.0, 222_100.0, 65.0),
            "Wright" => (48.0, 5.0, 978_001.0, 75.0),
            "Shambler" => (120.0, 10.0, 110_250.0, 85.0),
            "Collier" => (59.0, 7.0, 191_444.0, 180.0),
            "Shifter" => (67.1, 5.0, 191_444.0, 180.0),
            "Quarrier" => (18.0, 10.0, 171_889.0, 100.0),
            "Hellier" => (182.8, 10.0, 342_500.0, 245.0),
            "Grave Caird" => (91.0, 7.5, 196_444.0, 55.0),
            "Grave Luthier" => (112.0, 6.5, 221_000.0, 65.0),
            "Grave Ostler" => (143.0, 6.0, 245_556.0, 75.0),
            "Grave Wright" => (149.5, 5.0, 2_333_333.0, 85.0),
            "Grave Shambler" => (360.0, 10.0, 120_750.0, 95.0),
            "Watcher" => (140.0, 12.0, 50_000.0, 0.0),
            "Grave Watcher" => (210.0, 12.0, 50_000.0, 0.0),
            "Fell Watcher" => (292.5, 12.0, 50_000.0, 0.0),
            // These have no gun.
            "Dowser" => (0.0, 10.0, 10_000.0, 200.0),
            "Scrivener" => (0.0, 10.0, 10_000.0, 300.0),
            // Calibrated Silphid Guard weapon profile.
            "Silphid Guard" => (264.0, 2.0, 50_000.0, 500.0),
            // About the middle of the kinds above, and as wide a guess as they are apart. Five of them bring Corruption.
            _ => return Self { hit_hp: 120.0, every_s: 7.0, falloff_m: 250_000.0, mps: 100.0, doubt: E, corrupts: 0.2 },
        };
        let brings_corruption = matches!(kind, "Armilla" | "Mycena" | "Calliphor" | "Histerid" | "Dermestid");
        let corrupts = if brings_corruption { 1.0 } else { 0.0 };
        Self { hit_hp, every_s, falloff_m, mps, doubt: 1.0, corrupts }
    }

    /// The chance that a shot from this far away hits, and the damage of a usual hit, in one of the [`CASES`].
    fn at(&self, distance_m: f64, case: f64) -> (f64, f64) {
        let off = self.doubt.powf(case);
        let half_m = EVERY_SECOND_HITS * self.falloff_m * off;
        (1.0 / (1.0 + (distance_m / half_m).powi(2)), self.hit_hp * off)
    }
}

/// Calibrated combat profile for one feral NPC type, used to judge autonomous fight-or-leave decisions
/// and clearing-drill survival from live ship hull, shell, slugs, capacitor, and fitted weapons.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FeralProfile {
    pub hull_hp: f64,
    pub heat_k_per_hit: f64,
    pub slugs_per_kill_mean: f64,
    pub slugs_per_kill_p90: f64,
    pub s_per_kill_1gun: f64,
    pub s_per_kill_2gun: f64,
    pub engage_range_m: f64,
    pub preferred_range_m: f64,
    pub auto_fight: bool,
    pub auto_fight_max_pack: Option<usize>,
}

impl FeralProfile {
    /// Returns the calibrated profile for `kind`, or a conservative non-auto-fight fallback for unknown types.
    pub fn of(kind: &str) -> Self {
        match kind {
            "Frail Mycena" => Self {
                hull_hp: 1_188.0,
                heat_k_per_hit: 20.0,
                slugs_per_kill_mean: 3.2,
                slugs_per_kill_p90: 4.0,
                s_per_kill_1gun: 25.4,
                s_per_kill_2gun: 13.5,
                engage_range_m: 44_000.0,
                preferred_range_m: 32_000.0,
                auto_fight: true,
                auto_fight_max_pack: Some(12),
            },
            "Mycena" => Self {
                hull_hp: 1_188.0,
                heat_k_per_hit: 32.0,
                slugs_per_kill_mean: 3.2,
                slugs_per_kill_p90: 4.0,
                s_per_kill_1gun: 25.4,
                s_per_kill_2gun: 13.5,
                engage_range_m: 44_000.0,
                preferred_range_m: 38_000.0,
                auto_fight: false,
                auto_fight_max_pack: None,
            },
            "Armilla" => Self {
                hull_hp: 2_677.0,
                heat_k_per_hit: 45.5,
                slugs_per_kill_mean: 6.0,
                slugs_per_kill_p90: 10.0,
                s_per_kill_1gun: 46.4,
                s_per_kill_2gun: 24.0,
                engage_range_m: 44_000.0,
                preferred_range_m: 40_000.0,
                auto_fight: false,
                auto_fight_max_pack: None,
            },
            "Caird" => Self {
                hull_hp: 597.0,
                heat_k_per_hit: 40.0,
                slugs_per_kill_mean: 2.0,
                slugs_per_kill_p90: 3.0,
                s_per_kill_1gun: 16.5,
                s_per_kill_2gun: 9.0,
                engage_range_m: 44_000.0,
                preferred_range_m: 38_000.0,
                auto_fight: false,
                auto_fight_max_pack: None,
            },
            "Grave Caird" => Self {
                hull_hp: 2_003.0,
                heat_k_per_hit: 52.0,
                slugs_per_kill_mean: 4.6,
                slugs_per_kill_p90: 6.0,
                s_per_kill_1gun: 36.0,
                s_per_kill_2gun: 18.8,
                engage_range_m: 44_000.0,
                preferred_range_m: 40_000.0,
                auto_fight: false,
                auto_fight_max_pack: None,
            },
            "Luthier" => Self {
                hull_hp: 893.0,
                heat_k_per_hit: 0.0,
                slugs_per_kill_mean: 2.5,
                slugs_per_kill_p90: 3.0,
                s_per_kill_1gun: 20.2,
                s_per_kill_2gun: 10.8,
                engage_range_m: 44_000.0,
                preferred_range_m: 38_000.0,
                auto_fight: false,
                auto_fight_max_pack: None,
            },
            "Ostler" => Self {
                hull_hp: 1_088.0,
                heat_k_per_hit: 48.0,
                slugs_per_kill_mean: 2.8,
                slugs_per_kill_p90: 4.0,
                s_per_kill_1gun: 22.4,
                s_per_kill_2gun: 12.0,
                engage_range_m: 44_000.0,
                preferred_range_m: 40_000.0,
                auto_fight: false,
                auto_fight_max_pack: None,
            },
            "Wright" => Self {
                hull_hp: 1_512.0,
                heat_k_per_hit: 36.0,
                slugs_per_kill_mean: 3.6,
                slugs_per_kill_p90: 5.0,
                s_per_kill_1gun: 28.7,
                s_per_kill_2gun: 15.1,
                engage_range_m: 44_000.0,
                preferred_range_m: 42_000.0,
                auto_fight: false,
                auto_fight_max_pack: None,
            },
            "Shambler" => Self {
                hull_hp: 1_848.0,
                heat_k_per_hit: 96.0,
                slugs_per_kill_mean: 4.3,
                slugs_per_kill_p90: 6.0,
                s_per_kill_1gun: 33.7,
                s_per_kill_2gun: 17.6,
                engage_range_m: 44_000.0,
                preferred_range_m: 38_000.0,
                auto_fight: false,
                auto_fight_max_pack: None,
            },
            "Collier" => Self {
                hull_hp: 1_782.0,
                heat_k_per_hit: 23.6,
                slugs_per_kill_mean: 4.2,
                slugs_per_kill_p90: 5.0,
                s_per_kill_1gun: 32.7,
                s_per_kill_2gun: 17.1,
                engage_range_m: 44_000.0,
                preferred_range_m: 38_000.0,
                auto_fight: false,
                auto_fight_max_pack: None,
            },
            "Shifter" => Self {
                hull_hp: 1_946.0,
                heat_k_per_hit: 36.6,
                slugs_per_kill_mean: 4.5,
                slugs_per_kill_p90: 6.0,
                s_per_kill_1gun: 35.2,
                s_per_kill_2gun: 18.3,
                engage_range_m: 44_000.0,
                preferred_range_m: 40_000.0,
                auto_fight: false,
                auto_fight_max_pack: None,
            },
            "Quarrier" => Self {
                hull_hp: 597.0,
                heat_k_per_hit: 18.0,
                slugs_per_kill_mean: 2.0,
                slugs_per_kill_p90: 3.0,
                s_per_kill_1gun: 16.5,
                s_per_kill_2gun: 9.0,
                engage_range_m: 44_000.0,
                preferred_range_m: 35_000.0,
                auto_fight: true,
                auto_fight_max_pack: Some(8),
            },
            "Hellier" => Self {
                hull_hp: 7_055.0,
                heat_k_per_hit: 119.0,
                slugs_per_kill_mean: 14.7,
                slugs_per_kill_p90: 17.0,
                s_per_kill_1gun: 111.7,
                s_per_kill_2gun: 56.6,
                engage_range_m: 44_000.0,
                preferred_range_m: 42_000.0,
                auto_fight: false,
                auto_fight_max_pack: None,
            },
            "Watcher" => Self {
                hull_hp: 11_500.0,
                heat_k_per_hit: 0.0,
                slugs_per_kill_mean: 23.7,
                slugs_per_kill_p90: 27.0,
                s_per_kill_1gun: 178.5,
                s_per_kill_2gun: 90.0,
                engage_range_m: 44_000.0,
                preferred_range_m: 42_000.0,
                auto_fight: false,
                auto_fight_max_pack: None,
            },
            "Grave Luthier" => Self {
                hull_hp: 2_606.0,
                heat_k_per_hit: 16.0,
                slugs_per_kill_mean: 5.8,
                slugs_per_kill_p90: 7.0,
                s_per_kill_1gun: 45.1,
                s_per_kill_2gun: 23.3,
                engage_range_m: 44_000.0,
                preferred_range_m: 40_000.0,
                auto_fight: false,
                auto_fight_max_pack: None,
            },
            "Grave Ostler" => Self {
                hull_hp: 2_880.0,
                heat_k_per_hit: 110.0,
                slugs_per_kill_mean: 6.4,
                slugs_per_kill_p90: 8.0,
                s_per_kill_1gun: 49.2,
                s_per_kill_2gun: 25.4,
                engage_range_m: 44_000.0,
                preferred_range_m: 42_000.0,
                auto_fight: false,
                auto_fight_max_pack: None,
            },
            "Grave Wright" => Self {
                hull_hp: 3_447.0,
                heat_k_per_hit: 46.0,
                slugs_per_kill_mean: 7.5,
                slugs_per_kill_p90: 9.0,
                s_per_kill_1gun: 57.6,
                s_per_kill_2gun: 29.6,
                engage_range_m: 44_000.0,
                preferred_range_m: 43_000.0,
                auto_fight: false,
                auto_fight_max_pack: None,
            },
            "Grave Shambler" => Self {
                hull_hp: 3_981.0,
                heat_k_per_hit: 240.0,
                slugs_per_kill_mean: 8.6,
                slugs_per_kill_p90: 10.0,
                s_per_kill_1gun: 65.6,
                s_per_kill_2gun: 33.6,
                engage_range_m: 44_000.0,
                preferred_range_m: 42_000.0,
                auto_fight: false,
                auto_fight_max_pack: None,
            },
            "Grave Watcher" => Self {
                hull_hp: 15_500.0,
                heat_k_per_hit: 60.0,
                slugs_per_kill_mean: 31.7,
                slugs_per_kill_p90: 35.0,
                s_per_kill_1gun: 238.3,
                s_per_kill_2gun: 119.9,
                engage_range_m: 44_000.0,
                preferred_range_m: 42_000.0,
                auto_fight: false,
                auto_fight_max_pack: None,
            },
            "Fell Watcher" => Self {
                hull_hp: 32_000.0,
                heat_k_per_hit: 130.0,
                slugs_per_kill_mean: 64.7,
                slugs_per_kill_p90: 70.0,
                s_per_kill_1gun: 485.3,
                s_per_kill_2gun: 243.4,
                engage_range_m: 44_000.0,
                preferred_range_m: 42_000.0,
                auto_fight: false,
                auto_fight_max_pack: None,
            },
            "Calliphor" => Self {
                hull_hp: 7_857.0,
                heat_k_per_hit: 630.0,
                slugs_per_kill_mean: 16.4,
                slugs_per_kill_p90: 19.0,
                s_per_kill_1gun: 123.9,
                s_per_kill_2gun: 62.7,
                engage_range_m: 44_000.0,
                preferred_range_m: 43_000.0,
                auto_fight: false,
                auto_fight_max_pack: None,
            },
            "Histerid" => Self {
                hull_hp: 17_615.0,
                heat_k_per_hit: 432.0,
                slugs_per_kill_mean: 35.9,
                slugs_per_kill_p90: 39.0,
                s_per_kill_1gun: 270.0,
                s_per_kill_2gun: 135.7,
                engage_range_m: 44_000.0,
                preferred_range_m: 43_000.0,
                auto_fight: false,
                auto_fight_max_pack: None,
            },
            "Dermestid" => Self {
                hull_hp: 25_458.0,
                heat_k_per_hit: 300.0,
                slugs_per_kill_mean: 51.6,
                slugs_per_kill_p90: 56.0,
                s_per_kill_1gun: 387.2,
                s_per_kill_2gun: 194.4,
                engage_range_m: 44_000.0,
                preferred_range_m: 43_000.0,
                auto_fight: false,
                auto_fight_max_pack: None,
            },
            "Silphid Guard" => Self {
                hull_hp: 1_188.0,
                heat_k_per_hit: 312.0,
                slugs_per_kill_mean: 3.2,
                slugs_per_kill_p90: 4.0,
                s_per_kill_1gun: 25.4,
                s_per_kill_2gun: 13.5,
                engage_range_m: 44_000.0,
                preferred_range_m: 42_000.0,
                auto_fight: false,
                auto_fight_max_pack: None,
            },
            _ => Self {
                hull_hp: 2_500.0,
                heat_k_per_hit: 80.0,
                slugs_per_kill_mean: 6.0,
                slugs_per_kill_p90: 8.0,
                s_per_kill_1gun: 45.0,
                s_per_kill_2gun: 24.0,
                engage_range_m: 44_000.0,
                preferred_range_m: 40_000.0,
                auto_fight: false,
                auto_fight_max_pack: None,
            },
        }
    }

    /// Expected seconds to kill one feral of this kind with `guns` fitted weapons.
    pub fn s_per_kill(&self, guns: usize) -> f64 {
        match guns {
            0 | 1 => self.s_per_kill_1gun,
            2 => self.s_per_kill_2gun,
            n => (self.s_per_kill_2gun * (2.0 / n as f64)).max(4.0),
        }
    }
}

/// Live ship-state inputs to [`Raid::decide_ferals`].
#[derive(Debug, Clone, Copy)]
pub struct FeralFightInput {
    pub target: Target,
    pub shell_points: f64,
    pub internal_k: f64,
    pub overheat_at_k: f64,
    pub cap_mj: f64,
    pub guns: usize,
    /// True when combat weapons are fitted, but none can be powered within current generator headroom.
    pub power_blocked: bool,
    /// Loaded + spare slugs aboard, or `None` if weapons use no charges.
    pub slugs_aboard: Option<usize>,
    /// Whether the ship is already mid-fight with this pack (relaxes entry cap to stay cap and enables hull-pace check).
    pub in_fight: bool,
    /// Hull points lost since this feral fight began.
    pub hull_drop_since_start: f64,
    /// Ferals destroyed since this feral fight began.
    pub ferals_killed_since_start: usize,
}

/// Result of an autonomous feral fight-or-leave decision, including a one-line summary for logs and chat.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct FeralDecision {
    pub fight: bool,
    pub who: String,
    pub count: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_ball_id: Option<String>,
    pub preferred_range_m: f64,
    pub expected_damage_if_fought: f64,
    pub expected_clear_s: f64,
    pub reason: String,
    pub summary: String,
}

/// The ship that raiders would shoot at, and what it has to get away with.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Target {
    pub hull_left: f64,
    /// Hull points of the whole ship.
    pub hull: f64,
    /// Seconds until a run of the ship's repair unit could have given it points back.
    pub repaired_in_s: Option<f64>,
    /// How fast a Leap would carry it away on average, in m/s, when one can start now.
    pub leap_out_mps: Option<f64>,
    /// How long ago it has landed from a cast. The game holds it for a while then.
    pub since_landing_s: Option<f64>,
    /// Whether the sun shines on it and hardly heats it, so that its cast away need not go far.
    pub in_mild_sun: bool,
    /// How far Corruption has risen in the pilot's shell, from 0 to 1, if there is any and nothing keeps it off.
    pub corruption: Option<f64>,
    /// Whether an inoculation keeps Corruption off right now.
    pub is_immune: bool,
    /// How long it takes to turn right round, or 0 when nobody knows.
    pub turn_s: f64,
    /// Whether it has cast gear that works, and so can lose it.
    pub has_cast_gear: bool,
    /// The chance of being destroyed above which it leaves raiders or keeps away from them, when somebody has set one.
    pub max_death_chance: Option<f64>,
}

impl Target {
    fn death_limit(&self) -> f64 {
        self.max_death_chance.unwrap_or(MAX_DEATH_CHANCE)
    }

    /// In how many seconds a cast takes it away once the game takes one.
    fn cast_s(&self) -> f64 {
        if self.in_mild_sun { HOP_AWAY_S } else { CAST_AWAY_S }
    }

    /// In how many seconds it is gone when it has to turn right round for its cast, and the first one fails at the end
    /// of its charge.
    fn leaves_at_worst_s(&self) -> f64 {
        next_cast_s(self.since_landing_s) + 2.0 * (self.turn_s + self.cast_s()) - FORMS_S
    }
}

/// How the ship gets away.
#[derive(Clone, Copy)]
struct Way {
    /// In how many seconds a Leap carries it off before its cast, and how fast.
    leap: Option<(f64, f64)>,
    /// In how many seconds its cast has formed.
    gone_s: f64,
}

impl Way {
    fn by_cast(target: &Target) -> Self {
        Self { leap: None, gone_s: next_cast_s(target.since_landing_s) + target.cast_s() }
    }

    /// By a Leap of `mps` that starts `starts_s` after its order, and a cast from where it ends. By then the game takes
    /// a cast again, even when the ship has only just landed.
    fn by_leap(target: &Target, mps: f64, starts_s: f64) -> Self {
        let off_s = hold_left_s(target.since_landing_s) + REACT_S + starts_s;
        Self { leap: Some((off_s, mps)), gone_s: off_s + DEFAULT_ESCAPE_LEAP_DISTANCE_M / mps + target.cast_s() }
    }

    /// How far away a raider is then who is `from_m` away now and comes nearer at `mps`. Nobody knows on which side of
    /// the Leap, so it counts as abeam of it.
    fn distance_m(self, from_m: f64, mps: f64, at_s: f64) -> f64 {
        let flown_m = |(off_s, mps): (f64, f64)| (mps * (at_s - off_s)).clamp(0.0, DEFAULT_ESCAPE_LEAP_DISTANCE_M);
        (from_m - mps * at_s).max(0.0).hypot(self.leap.map_or(0.0, flown_m))
    }
}

/// In how many seconds the game takes the ship's next cast.
fn next_cast_s(since_landing_s: Option<f64>) -> f64 {
    since_landing_s.map_or(0.0, |since_s| (NEXT_CAST_S - since_s).max(0.0))
}

/// In how many seconds a cast into empty space has taken the ship away, if it is decided on now.
pub fn cast_away_s(since_landing_s: Option<f64>) -> f64 {
    next_cast_s(since_landing_s) + CAST_AWAY_S
}

/// The ways out, each as likely as the others, with a case for each.
fn with_cases(ways: &[Way]) -> impl Iterator<Item = (Way, f64)> {
    ways.iter().copied().zip(CASES.into_iter().cycle())
}

/// The mean of what `each` gives for these ways out, each with a case.
fn mean(ways: &[Way], each: impl Fn(Way, f64) -> f64) -> f64 {
    with_cases(ways).map(|(way, case)| each(way, case)).sum::<f64>() / ways.len() as f64
}

/// A shot of a raider: when, its chance to hit, and the damage of a usual hit.
struct Shot {
    at_s: f64,
    hits: f64,
    hit_hp: f64,
}

/// The shots that `raider` could fire until the ship is gone, in one of the [`CASES`].
fn shots(raider: &NearbyShipSummary, way: Way, case: f64) -> impl Iterator<Item = Shot> {
    let (gun, from_m) = (Gun::of(&raider.type_name), raider.distance_m);
    (0..(way.gone_s / gun.every_s).ceil() as u32).map(move |shot| {
        let at_s = f64::from(shot) * gun.every_s;
        let (hits, hit_hp) = gun.at(way.distance_m(from_m, gun.mps, at_s), case);
        Shot { at_s, hits, hit_hp }
    })
}

/// Hull points that `raider` takes on average from a ship that gets away in one of these ways.
fn usual_damage(raider: &NearbyShipSummary, ways: &[Way]) -> f64 {
    mean(ways, |way, case| shots(raider, way, case).map(|shot| shot.hits * shot.hit_hp).sum())
}

/// Whether `raider` is near enough to do a point of damage or more on average to a ship that casts at once.
pub fn could_harm(raider: &NearbyShipSummary, target: &Target) -> bool {
    usual_damage(raider, &[Way::by_cast(target); CASES.len()]) >= 1.0
}

/// A single discrete hull-change event in [`death_chance`].
enum HullEvent {
    Shot { hits: f64, hit_hp: f64 },
    Repair,
}

/// The chance that `raiders` leave the ship no hull points before it is gone, in one of the [`CASES`].
fn death_chance(raiders: &[NearbyShipSummary], target: &Target, way: Way, case: f64) -> f64 {
    let steps = |points: f64| (points / STEP_HP).ceil().max(0.0) as usize;
    let start_steps = steps(target.hull_left);
    if start_steps == 0 {
        return 1.0;
    }
    let max_step = steps(target.hull.max(target.hull_left));
    let mut changes: Vec<(f64, HullEvent)> = Vec::new();
    let mut max_possible_loss: usize = 0;
    let max_share = HITS.iter().copied().fold(0.0_f64, f64::max);
    for raider in raiders {
        for Shot { at_s, hits, hit_hp } in shots(raider, way, case) {
            if hits <= 0.0 || hit_hp <= 0.0 {
                continue;
            }
            let worst = ((max_share * hit_hp) / STEP_HP).round().max(0.0) as usize;
            if worst == 0 {
                continue;
            }
            max_possible_loss = max_possible_loss.saturating_add(worst);
            changes.push((at_s, HullEvent::Shot { hits, hit_hp }));
        }
    }
    if max_possible_loss < start_steps {
        return 0.0;
    }
    // A Leap takes the charge that a run needs, and while a cast forms, the reactor hardly gives any.
    let first_s = target.repaired_in_s.filter(|_| way.leap.is_none());
    let ends_s = first_s.into_iter().flat_map(|first_s| [first_s, first_s + RUN_S]);
    for ends_s in ends_s.filter(|ends_s| ends_s - RUN_S < way.gone_s - FORMS_S) {
        changes.push((ends_s, HullEvent::Repair));
    }
    changes.sort_by(|a, b| a.0.total_cmp(&b.0));

    // The chance of each number of steps of hull points left. With none left the ship is gone.
    let len = max_step + 1;
    let mut chances = vec![0.0; len];
    let mut next = vec![0.0; len];
    chances[start_steps] = 1.0;
    let (mut lo, mut hi) = (start_steps, start_steps);
    let repair_steps = (-RUN_HP / STEP_HP).round() as i64;
    let max_i64 = max_step as i64;

    for (_, event) in changes {
        next[0] = chances[0];
        let mut new_lo = len;
        let mut new_hi = 0usize;
        match event {
            HullEvent::Repair => {
                let mut left = lo;
                while left <= hi {
                    let before = chances[left];
                    if before != 0.0 {
                        let dst = (left as i64 - repair_steps).clamp(0, max_i64) as usize;
                        next[dst] += before;
                        if dst > 0 {
                            if dst < new_lo {
                                new_lo = dst;
                            }
                            if dst > new_hi {
                                new_hi = dst;
                            }
                        }
                    }
                    left += 1;
                }
            }
            HullEvent::Shot { hits, hit_hp } => {
                let hit_p = hits / HITS.len() as f64;
                let miss_p = 1.0 - hits;
                let hit_steps = HITS.map(|share| ((share * hit_hp) / STEP_HP).round() as i64);
                let mut left = lo;
                while left <= hi {
                    let before = chances[left];
                    if before != 0.0 {
                        let left_i = left as i64;
                        if miss_p != 0.0 {
                            next[left] += miss_p * before;
                            if left < new_lo {
                                new_lo = left;
                            }
                            if left > new_hi {
                                new_hi = left;
                            }
                        }
                        let mut k = 0;
                        while k < hit_steps.len() {
                            let dst = (left_i - hit_steps[k]).clamp(0, max_i64) as usize;
                            next[dst] += hit_p * before;
                            if dst > 0 {
                                if dst < new_lo {
                                    new_lo = dst;
                                }
                                if dst > new_hi {
                                    new_hi = dst;
                                }
                            }
                            k += 1;
                        }
                    }
                    left += 1;
                }
            }
        }
        chances[lo..=hi].fill(0.0);
        chances[0] = 0.0;
        std::mem::swap(&mut chances, &mut next);
        if new_lo > new_hi {
            break;
        }
        (lo, hi) = (new_lo, new_hi);
    }
    // (the sum can come out a hair above 1, and a limit of 1 is never to be exceeded)
    chances[0].min(1.0)
}

/// The chance that `raiders` destroy a ship whose cast has formed after `gone_s`.
fn dies_within(raiders: &[NearbyShipSummary], target: &Target, gone_s: f64) -> f64 {
    if raiders.is_empty() {
        return 0.0;
    }
    let all_known = raiders.iter().all(|raider| Gun::of(&raider.type_name).doubt == 1.0);
    let ways = [Way { leap: None, gone_s }; CASES.len()];
    let ways = if all_known { &ways[..1] } else { &ways[..] };
    mean(ways, |way, case| death_chance(raiders, target, way, case))
}

/// The chance that one of `raiders` brings Corruption to the pilot's shell before the ship is gone, in one of the
/// [`CASES`].
fn corruption_chance(raiders: &[NearbyShipSummary], way: Way, case: f64) -> f64 {
    let brings_none = |raider: &NearbyShipSummary| {
        let misses: f64 = shots(raider, way, case).map(|shot| 1.0 - shot.hits).product();
        1.0 - Gun::of(&raider.type_name).corrupts * (1.0 - misses)
    };
    1.0 - raiders.iter().map(brings_none).product::<f64>()
}

/// Whether a ship of the game leaves ours alone as long as no laser touches one of its kind. Silphids hovered beside
/// ships for hours, and their Guard opened fire 30 s after a laser had hit one of them.
pub fn is_peaceful(ship: &NearbyShipSummary) -> bool {
    ship.type_name.starts_with("Silphid") && !ship.attacking_me && !ship.targeting_me
}

/// Whether this kind of ship carries a gun (unlike Dowsers and Scriveners, which do no damage).
pub fn is_armed(ship: &NearbyShipSummary) -> bool {
    Gun::of(&ship.type_name).hit_hp > 0.0
}

/// How fast a raider of this kind comes nearer at most.
pub fn top_mps(kind: &str) -> f64 {
    Gun::of(kind).mps
}

/// What a pilot has to know of the ships of the game around: which of them could destroy the ship, and which could be
/// provoked by a laser.
pub fn warnings(npcs: &[NearbyShipSummary], target: Target) -> Vec<String> {
    let raid = Raid::new(npcs.iter().cloned(), target);
    let silphids = listed(npcs.iter().filter(|ship| is_peaceful(ship) && ship.distance_m < LONGEST_BEAM_M));
    let provoked = format!(
        "{silphids} leave a ship alone until a laser touches one of them, but then a Silphid Guard took 2,100 hull \
         points in 15 s. A `harvest` step keeps its beam off them, a raw `start_mining` call does not"
    );
    let raid = raid.is_to_be_avoided().then(|| raid.reason());
    raid.into_iter().chain((!silphids.is_empty()).then_some(provoked)).collect()
}

/// Ships and their distances, for a text.
fn listed<'a>(ships: impl Iterator<Item = &'a NearbyShipSummary>) -> String {
    let ships = ships.map(|ship| format!("\"{}\" {:.1} km", ship.label(), ship.distance_m / 1000.0));
    ships.collect::<Vec<_>>().join("; ")
}

/// What becomes of a ship that can neither fight the raiders who close in on it nor raise a shield.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Staying {
    /// The chance that they destroy it when it first goes on with its work and leaves after that.
    pub death_chance: f64,
    /// Above which such chance it leaves now.
    pub max_death_chance: f64,
    /// The chance that it goes on and then loses its cast gear before a cast has charged, or 0 when it has none.
    pub gear_loss_chance: f64,
    /// Above which such chance it leaves now.
    pub max_gear_loss_chance: f64,
    /// The chance that they destroy it when it leaves now, in `leaves_s`.
    pub death_chance_if_it_leaves: f64,
    /// In how many seconds it is gone, with a turn right round and a cast that fails once.
    pub leaves_s: f64,
}

/// What the raiders around the ship could do to it before it got away, if they all attacked now. Silphids that leave it
/// alone are none.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Raid {
    /// Those who would do a point of damage or more on average to a ship that casts at once, nearest first.
    pub raiders: Vec<NearbyShipSummary>,
    /// Expected hull points that they would take together on average if they all attacked now.
    #[serde(rename = "expected_damage_if_attacked")]
    pub damage: f64,
    pub hull_left: f64,
    pub death_chance: f64,
    /// Above which such chance the ship leaves them or keeps away.
    #[serde(skip)]
    pub max_death_chance: f64,
    /// How far Corruption has risen in the pilot's shell already, from 0 to 1.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub corruption: Option<f64>,
    /// The chance that a hit brings Corruption before a cast at once would have taken the ship away.
    pub corruption_chance: f64,
    /// Whether the ship is better off when it Leaps away before it casts. The other numbers count for that then.
    pub leap_first: bool,
    /// Whether active raider weapon fire has pushed the hull to or past overheat while cooler space is available.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub weapon_overheated: bool,
    /// In how many seconds the ship is usually gone.
    pub gone_s: f64,
    /// What becomes of the ship if it stays, when [that was asked](Self::weigh_staying).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub staying: Option<Staying>,
}

impl Raid {
    pub fn new(raiders: impl Iterator<Item = NearbyShipSummary>, target: Target) -> Self {
        let by_cast_one = [Way::by_cast(&target)];
        let by_cast_all = [Way::by_cast(&target); CASES.len()];
        let counts = |raider: &NearbyShipSummary| !is_peaceful(raider) && could_harm(raider, &target);
        let mut raiders: Vec<_> = raiders.filter(counts).collect();
        raiders.sort_by(|a, b| a.distance_m.total_cmp(&b.distance_m));
        let all_known = raiders.iter().all(|raider| Gun::of(&raider.type_name).doubt == 1.0);
        let by_cast: &[Way] = if all_known { &by_cast_one } else { &by_cast_all };
        let casts = Self::by(raiders, &target, by_cast);
        let mps = target.leap_out_mps.filter(|_| casts.is_worth_a_leap());
        let leaps = mps.map(|mps| {
            let by_leap = LEAP_STARTS_S.map(|starts_s| Way::by_leap(&target, mps, starts_s));
            Self { leap_first: true, ..Self::by(casts.raiders.clone(), &target, &by_leap) }
        });
        let is_better = |leaps: &Self| leaps.is_corrupting() || leaps.death_chance + WORTH_A_LEAP < casts.death_chance;
        leaps.filter(is_better).unwrap_or(casts)
    }

    /// The same for a ship that gets away in one of these ways.
    fn by(raiders: Vec<NearbyShipSummary>, target: &Target, ways: &[Way]) -> Self {
        let all_known = raiders.iter().all(|raider| Gun::of(&raider.type_name).doubt == 1.0);
        let by_cast_one = [Way::by_cast(target)];
        let by_cast_all = [Way::by_cast(target); CASES.len()];
        let by_cast: &[Way] = if all_known { &by_cast_one } else { &by_cast_all };
        let dies = |way, case| if raiders.is_empty() { 0.0 } else { death_chance(&raiders, target, way, case) };
        let corrupts = |way, case| if target.is_immune { 0.0 } else { corruption_chance(&raiders, way, case) };
        Self {
            damage: raiders.iter().map(|raider| usual_damage(raider, ways)).sum(),
            hull_left: target.hull_left,
            death_chance: mean(ways, dies),
            max_death_chance: target.death_limit(),
            corruption: target.corruption,
            corruption_chance: mean(by_cast, corrupts),
            leap_first: false,
            weapon_overheated: false,
            gone_s: ways[ways.len() / 2].gone_s,
            staying: None,
            raiders,
        }
    }

    /// Works out what becomes of a ship that can neither fight nor raise a shield if it goes on with its work for
    /// `outlook_s`, and if it leaves now. Only raiders who close in count: others pass by or stay away.
    pub fn weigh_staying(&mut self, target: &Target, outlook_s: f64, max_death_chance: f64, max_gear_loss_chance: f64) {
        let comes = |raider: &&NearbyShipSummary| raider.closing && is_armed(raider);
        let closing: Vec<_> = self.raiders.iter().filter(comes).cloned().collect();
        if closing.is_empty() {
            return;
        }
        let dies_within = |target: &Target, gone_s: f64| dies_within(&closing, target, gone_s);
        let leaves_s = target.leaves_at_worst_s();
        // The gear goes when the ship has lost the points above that share. What has outlived a share already goes at one
        // of the lower ones, or with the ship.
        let above = |share: f64| {
            let kept = share * target.hull;
            Target { hull_left: target.hull_left - kept, hull: target.hull - kept, ..*target }
        };
        let mut goes_at: Vec<_> = GEAR_GOES_AT.into_iter().map(above).filter(|above| above.hull_left > 0.0).collect();
        if goes_at.is_empty() {
            goes_at.push(*target);
        }
        // Once the cast forms, the ship needs the gear no more.
        let charged_s = outlook_s + leaves_s - FORMS_S;
        let gear_loss_chance = if target.has_cast_gear {
            goes_at.iter().map(|above| dies_within(above, charged_s)).sum::<f64>() / goes_at.len() as f64
        } else {
            0.0
        };
        self.staying = Some(Staying {
            death_chance: dies_within(target, outlook_s + leaves_s),
            max_death_chance,
            gear_loss_chance,
            max_gear_loss_chance,
            death_chance_if_it_leaves: dies_within(target, leaves_s),
            leaves_s,
        });
    }

    /// The chance that they destroy the ship if all of them attack now and it goes on with its work for `outlook_s` before
    /// it leaves. Unlike in [`weigh_staying`](Self::weigh_staying), those count too who do not close in yet.
    pub fn death_chance_if_it_stays(&self, target: &Target, outlook_s: f64) -> f64 {
        dies_within(&self.raiders, target, outlook_s + target.leaves_at_worst_s())
    }

    /// Whether the ship is too likely to be destroyed or to lose its cast gear unless it leaves now, although nobody may
    /// have hit it yet.
    pub fn must_not_stay(&self) -> bool {
        self.staying.is_some_and(|staying| {
            staying.death_chance > staying.max_death_chance || staying.gear_loss_chance > staying.max_gear_loss_chance
        })
    }

    /// Whether Corruption is in the pilot's shell where another hit is likely to bring more.
    fn is_corrupting(&self) -> bool {
        self.corruption.is_some() && self.brings_corruption()
    }

    /// Whether they are likelier to destroy the ship than it accepts.
    fn is_deadly(&self) -> bool {
        self.death_chance > self.max_death_chance
    }

    /// Whether a hit that brings Corruption is likely before a cast had taken the ship away. That is no chance of dying, so
    /// its limit is always the same.
    pub fn brings_corruption(&self) -> bool {
        self.corruption_chance > MAX_DEATH_CHANCE
    }

    /// Whether this raid record represents a hypothetical pre-attack estimate rather than an active
    /// live condition (active Corruption or active raider weapon overheating).
    pub fn is_estimate(&self) -> bool {
        !self.is_corrupting() && !self.weapon_overheated
    }

    pub fn must_leave(&self) -> bool {
        self.is_deadly()
            || self.is_corrupting()
            || self.weapon_overheated
            || self.must_not_stay()
    }

    /// Whether these raiders are dangerous enough for the ship to ask whether it can Leap.
    pub fn is_worth_a_leap(&self) -> bool {
        self.death_chance > WORTH_A_LEAP
            || self.is_deadly()
            || self.is_corrupting()
            || self.weapon_overheated
            || self.must_not_stay()
    }

    /// Whether the ship had better not come to where they could do this. A hit that brings Corruption would end what it
    /// is there for.
    pub fn is_to_be_avoided(&self) -> bool {
        self.is_deadly() || self.brings_corruption()
    }

    /// The middle of the raiders whose places are known, by how hard each still hits a ship that has Leapt away.
    /// Straight away from there the ship leaves them the farthest behind.
    pub fn middle(&self) -> Option<Vec3> {
        let by_cast = [Way::by_cast(&Target::default()); CASES.len()];
        let strength = |raider: &NearbyShipSummary| {
            let distance_m = DEFAULT_ESCAPE_LEAP_DISTANCE_M;
            usual_damage(&NearbyShipSummary { distance_m, ..raider.clone() }, &by_cast)
        };
        let known = || self.raiders.iter().filter_map(|raider| Some((raider.position?, strength(raider))));
        let all: f64 = known().map(|(_, strength)| strength).sum();
        (all > 0.0).then(|| known().fold([0.0; 3], |sum, (at, strength)| add(sum, scale(at, strength / all))))
    }

    /// The numbers in words, for a refusal.
    pub fn reason(&self) -> String {
        let who = listed(self.raiders.iter());
        let takes = if self.leap_first { "a Leap and then a cast have taken" } else { "a cast has taken" };
        let is_deadly = self.is_deadly();
        if let Some(risen) = self.corruption.filter(|_| self.is_corrupting() && !is_deadly) {
            let risen = 100.0 * risen;
            return format!("Corruption is at {risen:.0}% in the pilot's shell, with raiders in reach ({who})");
        }
        if let Some(staying) = self.staying.filter(|_| self.must_not_stay() && !is_deadly) {
            return format!(
                "raiders close in on a ship without guns or a raised shield ({who}): {:.0}% estimated chance of dying and \
                 {:.0}% of losing its cast gear if it goes on, {:.0}% of dying if it leaves now and is gone in {:.0} s at \
                 worst",
                100.0 * staying.death_chance,
                100.0 * staying.gear_loss_chance,
                100.0 * staying.death_chance_if_it_leaves,
                staying.leaves_s,
            );
        }
        if self.is_to_be_avoided() && !is_deadly {
            let chance = 100.0 * self.corruption_chance;
            return format!(
                "estimate only (no hit): if every raider attacked now ({who}), a hit would bring Corruption to the \
                 pilot's shell before a cast has taken the ship away ({chance:.0}% estimated chance)"
            );
        }
        if self.weapon_overheated && !is_deadly && !self.is_corrupting() {
            return format!(
                "raider weapon fire ({who}) overheated the hull while cooler space is available away from fire"
            );
        }
        format!(
            "estimate only (no hit): if every raider attacked now ({who}), expected damage is some {:.0} on {:.0} hull \
             points in the {:.0} s until {takes} it away ({:.0}% estimated chance of dying)",
            self.damage,
            self.hull_left,
            self.gone_s,
            100.0 * self.death_chance,
        )
    }

    /// Evaluates whether the ship can survive clearing `raiders` with `guns` fitted weapons, accounting for the full
    /// clearing duration (as raiders are killed one by one) plus an abort-cast margin, death chance, Corruption,
    /// hull budget, and incoming weapon-heat DPS ceiling.
    pub fn assess_clear_of(raiders: Vec<NearbyShipSummary>, target: Target, guns: usize) -> ClearAssessment {
        let mut armed: Vec<_> = raiders.into_iter().filter(|r| !is_peaceful(r) && is_armed(r)).collect();
        armed.sort_by(|a, b| a.distance_m.total_cmp(&b.distance_m));
        if armed.is_empty() {
            return ClearAssessment {
                survivable: true,
                raiders: 0,
                guns,
                clear_s: 0.0,
                exposed_s: 0.0,
                damage: 0.0,
                dps: 0.0,
                death_chance: 0.0,
                brings_corruption: false,
                reason: String::new(),
            };
        }
        if guns == 0 {
            return ClearAssessment {
                survivable: false,
                raiders: armed.len(),
                guns: 0,
                clear_s: 0.0,
                exposed_s: 0.0,
                damage: 0.0,
                dps: 0.0,
                death_chance: 0.0,
                brings_corruption: false,
                reason: format!("{} feral(s) listed ({}) with no clearing weapon fitted", armed.len(), listed(armed.iter().take(6))),
            };
        }
        let n = armed.len() as f64;
        let clear_s: f64 = armed.iter().map(|r| FeralProfile::of(&r.type_name).s_per_kill(guns)).sum();
        let abort_s = Way::by_cast(&target).gone_s;
        let exposed_s = clear_s * (n + 1.0) / (2.0 * n) + abort_s;
        let all_known = armed.iter().all(|r| Gun::of(&r.type_name).doubt == 1.0);
        let way = Way { leap: None, gone_s: exposed_s };
        let one = [way];
        let all = [way; CASES.len()];
        let ways: &[Way] = if all_known { &one } else { &all };
        let raid = Self::by(armed.clone(), &target, ways);
        let corr_chance = if target.is_immune {
            0.0
        } else {
            mean(ways, |w, case| corruption_chance(&armed, w, case))
        };
        let brings_corruption = corr_chance > MAX_DEATH_CHANCE;
        let dps = if exposed_s > 0.0 { raid.damage / exposed_s } else { 0.0 };
        let hull_cap = CLEAR_MAX_HULL_FRAC * target.hull_left.max(0.0);
        let survivable = target.hull_left > 0.0
            && !raid.is_deadly()
            && !brings_corruption
            && raid.damage <= hull_cap
            && dps <= CLEAR_MAX_DPS;
        let reason = if survivable {
            String::new()
        } else {
            let preview = listed(armed.iter().take(6));
            let more = if armed.len() > 6 { format!(" (+{} more)", armed.len() - 6) } else { String::new() };
            let mut limits = Vec::new();
            if brings_corruption {
                limits.push(format!("{:.0}% Corruption chance", 100.0 * corr_chance));
            }
            if raid.is_deadly() {
                limits.push(format!("{:.0}% death chance", 100.0 * raid.death_chance));
            }
            if raid.damage > hull_cap {
                limits.push(format!(
                    "{:.0} expected damage exceeds {:.0}% of {:.0} hull",
                    raid.damage,
                    100.0 * CLEAR_MAX_HULL_FRAC,
                    target.hull_left
                ));
            }
            if dps > CLEAR_MAX_DPS {
                limits.push(format!("{dps:.1} HP/s exceeds {CLEAR_MAX_DPS:.0} HP/s thermal ceiling"));
            }
            format!(
                "clearing {} feral(s) ({preview}{more}) with {guns} gun(s) over {exposed_s:.0} s is not survivable: {}",
                armed.len(),
                limits.join("; ")
            )
        };
        ClearAssessment {
            survivable,
            raiders: armed.len(),
            guns,
            clear_s,
            exposed_s,
            damage: raid.damage,
            dps,
            death_chance: raid.death_chance,
            brings_corruption,
            reason,
        }
    }

    /// Autonomous fight-or-leave decision for closing or attacking ferals, from live ship hull, shell,
    /// slugs, capacitor, thermal headroom, fitted weapons, and mid-fight hull-vs-kill pace.
    pub fn decide_ferals(raiders: &[NearbyShipSummary], input: FeralFightInput) -> Option<FeralDecision> {
        let mut armed: Vec<NearbyShipSummary> = raiders
            .iter()
            .filter(|r| !is_peaceful(r) && is_armed(r))
            .cloned()
            .collect();
        if armed.is_empty() {
            return None;
        }
        armed.sort_by(|a, b| a.distance_m.total_cmp(&b.distance_m));
        let count = armed.len();
        let nearest = &armed[0];
        let mut by_type: std::collections::BTreeMap<&str, usize> = std::collections::BTreeMap::new();
        for r in &armed {
            let key = if r.type_name.trim().is_empty() { "unknown feral" } else { r.type_name.as_str() };
            *by_type.entry(key).or_insert(0) += 1;
        }
        let who = by_type
            .iter()
            .map(|(ty, n)| format!("{n} {ty}"))
            .collect::<Vec<_>>()
            .join(", ");
        let preferred_range_m = armed
            .iter()
            .map(|r| FeralProfile::of(&r.type_name).preferred_range_m)
            .fold(0.0_f64, f64::max);
        let hull_left = input.target.hull_left.max(0.0);
        let hull_hp = input.target.hull.max(hull_left).max(1.0);
        let hull_pct = (100.0 * hull_left / hull_hp).clamp(0.0, 100.0);
        let slugs_label = match input.slugs_aboard {
            Some(n) => format!("{n}"),
            None => "n/a".into(),
        };
        let state_tail = format!(
            "hull {hull_left:.0}/{hull_hp:.0} ({hull_pct:.0}%), shell {:.0}, slugs {slugs_label}, cap {:.0} MJ, {} gun(s)",
            input.shell_points, input.cap_mj, input.guns
        );
        let leave = |reason: String, expected_damage: f64, expected_s: f64| FeralDecision {
            fight: false,
            who: who.clone(),
            count,
            target_ball_id: None,
            preferred_range_m,
            expected_damage_if_fought: expected_damage,
            expected_clear_s: expected_s,
            summary: format!("leave: {who} (nearest {:.1} km) - {reason}; {state_tail}", nearest.distance_m / 1_000.0),
            reason,
        };

        // 1. Type gate: only ferals explicitly marked auto_fight in the calibrated table fight automatically.
        let mut disallowed: Vec<String> = Vec::new();
        for (ty, n) in &by_type {
            let prof = FeralProfile::of(ty);
            if !prof.auto_fight {
                disallowed.push(format!("{n} {ty}"));
            } else if let Some(cap) = prof.auto_fight_max_pack
                && *n > cap
            {
                return Some(leave(
                    format!("{n} {ty} exceeds auto-fight pack cap ({cap})"),
                    0.0,
                    0.0,
                ));
            }
        }
        if !disallowed.is_empty() {
            return Some(leave(
                format!("{} not cleared for auto-fight (wait for plan)", disallowed.join(", ")),
                0.0,
                0.0,
            ));
        }
        if input.guns == 0 {
            let why = if input.power_blocked {
                "fitted combat weapon(s) lack generator power headroom"
            } else {
                "no combat weapon fitted"
            };
            return Some(leave(why.into(), 0.0, 0.0));
        }
        if input.target.corruption.is_some() && !input.target.is_immune {
            return Some(leave("active Corruption in pilot shell".into(), 0.0, 0.0));
        }
        if input.shell_points >= AUTO_FIGHT_MAX_SHELL_POINTS {
            return Some(leave(
                format!("shell injuries ({:.0}) at or above {:.0} cap", input.shell_points, AUTO_FIGHT_MAX_SHELL_POINTS),
                0.0,
                0.0,
            ));
        }
        if input.overheat_at_k > 0.0 && input.internal_k >= input.overheat_at_k - AUTO_FIGHT_OVERHEAT_MARGIN_K {
            return Some(leave(
                format!(
                    "hull heat ({:.0} K) within {:.0} K of overheat ({:.0} K)",
                    input.internal_k, AUTO_FIGHT_OVERHEAT_MARGIN_K, input.overheat_at_k
                ),
                0.0,
                0.0,
            ));
        }
        let min_cap = if input.in_fight { AUTO_FIGHT_MIN_CAP_MJ } else { AUTO_FIGHT_ENTRY_MIN_CAP_MJ };
        if input.cap_mj < min_cap {
            return Some(leave(
                format!("capacitor {:.0} MJ below {:.0} MJ reserve", input.cap_mj, min_cap),
                0.0,
                0.0,
            ));
        }
        if hull_left / hull_hp <= AUTO_FIGHT_LEAVE_HULL_FRAC {
            return Some(leave(
                format!("hull at {hull_pct:.0}% (at or below {:.0}% floor)", 100.0 * AUTO_FIGHT_LEAVE_HULL_FRAC),
                0.0,
                0.0,
            ));
        }
        if let Some(slugs) = input.slugs_aboard {
            let need_pack: usize = armed
                .iter()
                .map(|r| FeralProfile::of(&r.type_name).slugs_per_kill_p90.ceil().max(1.0) as usize)
                .sum();
            let required = need_pack.saturating_add(AUTO_FIGHT_MIN_SLUG_RESERVE);
            if slugs < required {
                return Some(leave(
                    format!("{slugs} slugs aboard < {required} needed ({need_pack} p90 + {AUTO_FIGHT_MIN_SLUG_RESERVE} reserve)"),
                    0.0,
                    0.0,
                ));
            }
        }

        // 2. Calibrated survival, thermal, and hull-pace projection.
        let clear = Self::assess_clear_of(armed.clone(), input.target, input.guns);
        if clear.brings_corruption && !input.target.is_immune {
            return Some(leave("pack brings Corruption without active inoculation".into(), clear.damage, clear.clear_s));
        }
        let max_death_chance = input.target.death_limit();
        if clear.death_chance > max_death_chance {
            return Some(leave(
                format!("{:.0}% estimated death chance exceeds {:.0}%", 100.0 * clear.death_chance, 100.0 * max_death_chance),
                clear.damage,
                clear.clear_s,
            ));
        }
        if clear.dps > AUTO_FIGHT_MAX_CLEAR_DPS {
            return Some(leave(
                format!("{:.1} HP/s expected incoming fire exceeds {:.0} HP/s ceiling", clear.dps, AUTO_FIGHT_MAX_CLEAR_DPS),
                clear.damage,
                clear.clear_s,
            ));
        }
        let max_hull_spend = AUTO_FIGHT_MAX_CLEAR_HULL_FRAC * hull_left;
        if !input.in_fight && clear.damage > max_hull_spend {
            return Some(leave(
                format!(
                    "expected {:.0} HP damage exceeds {:.0}% entry hull budget ({max_hull_spend:.0} HP)",
                    clear.damage,
                    100.0 * AUTO_FIGHT_MAX_CLEAR_HULL_FRAC
                ),
                clear.damage,
                clear.clear_s,
            ));
        }
        let floor_hp = AUTO_FIGHT_LEAVE_HULL_FRAC * hull_hp;
        let spendable_above_floor = (hull_left - floor_hp).max(0.0);
        if input.in_fight && clear.damage > AUTO_FIGHT_HULL_PACE_MARGIN * spendable_above_floor {
            return Some(leave(
                format!(
                    "expected {:.0} HP to finish remaining {count} exceeds {:.0}% of hull above 55% floor ({spendable_above_floor:.0} HP)",
                    clear.damage,
                    100.0 * AUTO_FIGHT_HULL_PACE_MARGIN
                ),
                clear.damage,
                clear.clear_s,
            ));
        }
        // Observed mid-fight hull pace: break off if hull is dropping faster than ferals are dying.
        if input.in_fight && input.hull_drop_since_start > 0.0 {
            let hp_per_kill = if input.ferals_killed_since_start > 0 {
                input.hull_drop_since_start / input.ferals_killed_since_start as f64
            } else {
                input.hull_drop_since_start
            };
            let projected_remaining_loss = hp_per_kill * count as f64;
            if projected_remaining_loss >= spendable_above_floor {
                return Some(leave(
                    format!(
                        "hull dropping faster than kills ({:.0} HP lost, {} killed; projected {:.0} HP left >= {:.0} HP above 55% floor)",
                        input.hull_drop_since_start,
                        input.ferals_killed_since_start,
                        projected_remaining_loss,
                        spendable_above_floor
                    ),
                    clear.damage,
                    clear.clear_s,
                ));
            }
        }

        let reason = format!(
            "est. {:.0} HP over {:.0} s ({:.1} HP/s)",
            clear.damage, clear.clear_s, clear.dps
        );
        let summary = format!(
            "fight: {who} (nearest {:.1} km) - {reason}; {state_tail}",
            nearest.distance_m / 1_000.0
        );
        Some(FeralDecision {
            fight: true,
            who,
            count,
            target_ball_id: Some(nearest.ball_id.clone()),
            preferred_range_m,
            expected_damage_if_fought: clear.damage,
            expected_clear_s: clear.clear_s,
            reason,
            summary,
        })
    }

    /// Evaluates clearing survivability for the raiders already included in this [`Raid`].
    pub fn assess_clear(&self, target: Target, guns: usize) -> ClearAssessment {
        Self::assess_clear_of(self.raiders.clone(), target, guns)
    }
}

/// Whether the ship is shown to survive clearing a pack of listed ferals at a wreck stop.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ClearAssessment {
    pub survivable: bool,
    pub raiders: usize,
    pub guns: usize,
    pub clear_s: f64,
    pub exposed_s: f64,
    pub damage: f64,
    pub dps: f64,
    pub death_chance: f64,
    pub brings_corruption: bool,
    pub reason: String,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safety::{SafetyLimits, snapshot_from_values};
    use serde_json::json;

    fn raiders(raiders: &[(&str, f64)]) -> Vec<NearbyShipSummary> {
        let raider = |(kind, km): &(&str, f64)| NearbyShipSummary {
            type_name: (*kind).to_owned(),
            npc: true,
            distance_m: km * 1_000.0,
            ..NearbyShipSummary::default()
        };
        raiders.iter().map(raider).collect()
    }

    /// A whole ship with so many hull points, no repair unit and no Leap.
    fn ship(hull: f64) -> Target {
        Target { hull_left: hull, hull, ..Target::default() }
    }

    /// What these raiders could do to such a ship.
    fn raid(kinds: &[(&str, f64)], hull: f64) -> Raid {
        Raid::new(raiders(kinds).into_iter(), ship(hull))
    }

    /// The same for a ship whose Leap can carry it off at 4 km/s.
    fn raid_before_a_leap(kinds: &[(&str, f64)], hull: f64) -> Raid {
        Raid::new(raiders(kinds).into_iter(), Target { leap_out_mps: Some(4_000.0), ..ship(hull) })
    }

    /// The fight that cost the most in eight days of logs: 1,535 hull points in 48 s.
    const WORST: [(&str, f64); 5] =
        [("Luthier", 0.4), ("Shambler", 2.0), ("Caird", 4.0), ("Caird", 5.0), ("Shambler", 7.0)];
    /// Those beside whom a drill came to rest. They took 901 hull points in 46 s, of 3,850.
    const AT_THE_DRILL: [(&str, f64); 7] = [
        ("Shambler", 22.4),
        ("Luthier", 23.1),
        ("Wright", 24.0),
        ("Shambler", 24.4),
        ("Caird", 25.4),
        ("Shambler", 29.3),
        ("Watcher", 31.0),
    ];

    #[test]
    fn raiders_are_expected_to_do_what_they_did_in_the_logs() {
        // With the few hits of one fight, chance alone puts it off by a fifth.
        for (kinds, within_s, took) in [(&WORST[..], 48.0, 1_535.0), (&AT_THE_DRILL[..], 46.0, 901.0)] {
            let by_then = [Way { leap: None, gone_s: within_s }; CASES.len()];
            let expected = Raid::by(raiders(kinds), &ship(3_850.0), &by_then).damage;
            assert!((0.7..1.3).contains(&(expected / took)), "{expected:.0} for {took}");
        }
    }

    #[test]
    fn a_ship_stays_beside_raiders_who_could_not_kill_it_and_leaves_when_its_hull_is_down() {
        let chance = |kinds: &[(&str, f64)], points| (100.0 * raid(kinds, points).death_chance).round();
        let chances = |kinds: &[(&str, f64)]| [3_850.0, 2_100.0, 1_000.0, 500.0].map(|points| chance(kinds, points));
        assert_eq!([chances(&AT_THE_DRILL), chances(&WORST)], [[0.0, 0.0, 0.0, 58.0], [0.0, 0.0, 97.0, 100.0]]);
        // Twice as many are more than twice as deadly.
        let twice: Vec<_> = AT_THE_DRILL.iter().chain(&AT_THE_DRILL).copied().collect();
        assert_eq!(chance(&twice, 1_000.0), 64.0);
        // The most beside whom a ship with 2,100 points stays, and how near five Shamblers may come.
        let leaves = |kind, km, number| raid(&vec![(kind, km); number], 2_100.0).must_leave();
        for (kind, km, most) in
            [("Frail Mycena", 0.0, 14), ("Shambler", 2.0, 4), ("Shambler", 5.0, 4), ("Shambler", 6.0, 5)]
        {
            assert_eq!([most, most + 1].map(|number| leaves(kind, km, number)), [false, true], "{kind} from {km} km");
        }
    }

    #[test]
    fn the_same_raiders_may_come_the_nearer_the_more_risk_a_mission_accepts() {
        let wrights = |km: u32| raiders(&[("Wright", f64::from(km)); 3]);
        let target = |max_death_chance| Target { max_death_chance, ..ship(900.0) };
        // From how near the ship leaves them, and keeps away from a place.
        let nearest = |limit, is_too_much: fn(Vec<NearbyShipSummary>, Target) -> bool| {
            (0..100).rev().find(|km| is_too_much(wrights(*km), target(limit)))
        };
        let judgements: [fn(Vec<NearbyShipSummary>, Target) -> bool; 2] = [
            |raiders, target| Raid::new(raiders.into_iter(), target).must_leave(),
            |raiders, target| Raid::new(raiders.into_iter(), target).is_to_be_avoided(),
        ];
        for judgement in judgements {
            let [careful, usual, bold] = [Some(0.02), None, Some(0.5)].map(|limit| nearest(limit, judgement));
            assert!(careful > usual && usual > bold && bold.is_some(), "{careful:?} {usual:?} {bold:?}");
            assert_eq!(nearest(Some(MAX_DEATH_CHANCE), judgement), usual);
            assert_eq!(nearest(Some(1.0), judgement), None);
        }
    }

    #[test]
    fn a_ship_leaps_away_before_it_casts_where_it_is_likelier_to_live_through_that() {
        let wrights = [("Wright", 5.0); 6];
        for (kinds, hull, by_cast, leap_first, chance) in [
            // Out of reach of those beside it.
            (&WORST[..], 1_000.0, 97.0, true, 0.0),
            (&[("Frail Mycena", 0.0); 16], 2_100.0, 99.0, true, 0.0),
            (&AT_THE_DRILL, 800.0, 5.0, true, 3.0),
            // Guns that reach just as far hit it for longer, which matters less the surer they are to kill it at once.
            (&wrights[..5], 2_100.0, 13.0, false, 13.0),
            (&wrights, 2_100.0, 100.0, true, 94.0),
            // Where a Leap helps little or not at all, the ship saves the time.
            (&AT_THE_DRILL, 920.0, 1.0, false, 1.0),
            (&WORST, 3_850.0, 0.0, false, 0.0),
        ] {
            let raids = [raid(kinds, hull), raid_before_a_leap(kinds, hull)];
            let found = raids.map(|raid| (raid.leap_first, (100.0 * raid.death_chance).round()));
            assert_eq!(found, [(false, by_cast), (leap_first, chance)], "{kinds:?} on {hull} points");
        }
    }

    #[test]
    fn a_ship_leaps_away_at_the_first_sign_of_corruption_from_whoever_could_bring_more() {
        for (kind, km, corruption, leaves) in [
            // As it began beside both kinds that bring it, before it had risen.
            ("Armilla", 2.4, Some(0.0), true),
            ("Mycena", 1.6, Some(0.0), true),
            ("Newcomer", 10.0, Some(0.4), true),
            ("Caird", 0.0, Some(0.4), false),
            ("Armilla", 2.4, None, false),
            // While it drains, a ship stays where they hardly reach it.
            ("Armilla", 40.0, Some(0.4), false),
            ("Mycena", 2_505.0, Some(0.34), false),
        ] {
            let target = Target { leap_out_mps: Some(4_000.0), corruption, ..ship(3_850.0) };
            let raid = Raid::new(raiders(&[(kind, km)]).into_iter(), target);
            let found = (raid.must_leave(), raid.leap_first, raid.is_worth_a_leap());
            assert_eq!(found, (leaves, leaves, leaves), "{kind} {km} km away, {corruption:?}");
            // Without a Leap it casts.
            let raid = Raid::new(raiders(&[(kind, km)]).into_iter(), Target { leap_out_mps: None, ..target });
            assert_eq!((raid.must_leave(), raid.leap_first), (leaves, false), "{kind} {km} km away, {corruption:?}");
        }
    }

    #[test]
    fn a_place_where_a_hit_would_bring_corruption_is_avoided_although_the_ship_would_survive_it() {
        let nearest = |kind, number| {
            let is_free = |km: &u32| !raid(&vec![(kind, f64::from(*km)); number], 3_850.0).is_to_be_avoided();
            (0..100).find(is_free).unwrap()
        };
        assert_eq!(["Armilla", "Mycena", "Newcomer", "Caird"].map(|kind| nearest(kind, 1)), [32, 15, 48, 0]);
        assert_eq!([2, 4].map(|number| nearest("Armilla", number)), [44, 61]);
        // A ship that is there already stays until it is hit.
        assert!(!raid(&[("Armilla", 0.0); 4], 3_850.0).must_leave());
    }

    #[test]
    fn a_ship_in_mild_sunlight_is_gone_sooner() {
        let leaves = |target: Target, kind, number| {
            Raid::new(raiders(&vec![(kind, 0.0); number]).into_iter(), target).must_leave()
        };
        let by_cast = Target { in_mild_sun: true, ..ship(2_100.0) };
        let by_leap = Target { leap_out_mps: Some(4_000.0), ..by_cast };
        for (target, kind, most) in
            [(by_cast, "Frail Mycena", 17), (by_cast, "Shambler", 5), (by_leap, "Shambler", 9)]
        {
            assert_eq!([most, most + 1].map(|number| leaves(target, kind, number)), [false, true], "{kind} {target:?}");
        }
        // A Leap first is worth it for fewer raiders then, except while the game takes no cast yet.
        for (since_landing_s, expected) in [(None, [(false, 0.0); 2]), (Some(10.0), [(false, 5.0), (true, 1.0)])] {
            let found = [by_cast, by_leap].map(|target| {
                let target = Target { hull_left: 800.0, since_landing_s, ..target };
                let raid = Raid::new(raiders(&AT_THE_DRILL).into_iter(), target);
                (raid.leap_first, (100.0 * raid.death_chance).round())
            });
            assert_eq!(found, expected, "{since_landing_s:?} s after a landing");
        }
        // The ship reads the light itself.
        for (external_k, must_leave) in [(2.7, true), (100.0, false), (480.0, true)] {
            let (none, limits) = (json!({}), SafetyLimits::default());
            let vitals = json!({"hull_hp": 2_100.0, "hull_damage": 0.0});
            let snap = snapshot_from_values(&none, &json!({"external": external_k}), &none, &vitals, &none, &limits);
            let raid = snap.raid_by(raiders(&[("Shambler", 0.0); 5]).into_iter(), &limits);
            assert_eq!(raid.must_leave(), must_leave, "{external_k} K outside");
        }
    }

    #[test]
    fn a_ship_that_has_just_landed_can_neither_cast_nor_leap_at_once() {
        for (since_s, by_cast, by_leap) in
            [(None, 5.0, 3.0), (Some(0.0), 56.0, 9.0), (Some(10.0), 23.0, 3.0), (Some(20.5), 5.0, 3.0)]
        {
            let chance = |leap_out_mps| {
                let target = Target { leap_out_mps, since_landing_s: since_s, ..ship(800.0) };
                (100.0 * Raid::new(raiders(&AT_THE_DRILL).into_iter(), target).death_chance).round()
            };
            assert_eq!([None, Some(4_000.0)].map(chance), [by_cast, by_leap], "{since_s:?} s after the landing");
        }
    }

    #[test]
    fn the_middle_of_raiders_is_nearer_to_those_whose_guns_reach_farther() {
        let place = |raid: &Raid, places: &[Option<Vec3>]| {
            let raiders = raid.raiders.iter().cloned().zip(places);
            let raiders = raiders.map(|(raider, position)| NearbyShipSummary { position: *position, ..raider });
            Raid { raiders: raiders.collect(), ..raid.clone() }.middle().map(|at| at.map(f64::round))
        };
        let (here, there) = (Some([0.0; 3]), Some([20_000.0, 0.0, 0.0]));
        let alike = raid(&[("Caird", 1.0), ("Caird", 2.0), ("Caird", 3.0)], 2_100.0);
        assert_eq!(place(&alike, &[here, there, None]), Some([10_000.0, 0.0, 0.0]));
        assert_eq!(place(&alike, &[None; 3]), None);
        let unlike = raid(&[("Caird", 1.0), ("Wright", 2.0)], 2_100.0);
        assert_eq!(place(&unlike, &[here, there]), Some([19_457.0, 0.0, 0.0]));
    }

    #[test]
    fn a_shot_misses_more_often_from_farther_away_and_from_a_smaller_gun() {
        let damage = |kind, km| raid(&[(kind, km)], 2_100.0).damage.round();
        let from = [0.0, 5.0, 10.0, 20.0, 40.0, 80.0];
        assert_eq!(from.map(|km| damage("Caird", km)), [180.0, 155.0, 102.0, 41.0, 12.0, 3.0]);
        let kinds = ["Frail Mycena", "Caird", "Wright", "Newcomer"];
        assert_eq!(kinds.map(|kind| damage(kind, 20.0)), [1.0, 41.0, 349.0, 704.0]);
        // These two have no gun.
        assert_eq!(["Dowser", "Scrivener"].map(|kind| damage(kind, 0.0)), [0.0; 2]);
        // Who would not do a point of damage is no raider to count.
        assert!(raid(&[("Frail Mycena", 60.0), ("Shambler", 600.0)], 100.0).raiders.is_empty());
    }

    #[test]
    fn a_kind_that_nobody_knows_is_a_wide_guess() {
        // Hardly more damage is expected of one of them than of two Shamblers, but it is far more likely to kill.
        let found = [&[("Shambler", 0.0); 2][..], &[("Newcomer", 0.0)]].map(|raiders| raid(raiders, 2_100.0));
        let found = found.map(|raid| (raid.damage.round(), (100.0 * raid.death_chance).round()));
        assert_eq!(found, [(960.0, 0.0), (1_030.0, 19.0)]);
    }

    #[test]
    fn a_run_of_the_repair_unit_gives_points_back_when_it_ends_in_time() {
        let chance = |repaired_in_s| {
            let target = Target { hull_left: 700.0, repaired_in_s, ..ship(3_850.0) };
            (100.0 * Raid::new(raiders(&AT_THE_DRILL).into_iter(), target).death_chance).round()
        };
        // No run begins once the cast forms, 20.4 s after the decision.
        assert_eq!([None, Some(34.5), Some(34.3), Some(14.0)].map(chance), [14.0, 14.0, 8.0, 0.0]);
        // A whole hull takes no points, so there only the second run counts.
        let chance = |hull| {
            let target = Target { hull_left: 500.0, repaired_in_s: Some(-1.0), ..ship(hull) };
            (100.0 * Raid::new(raiders(&AT_THE_DRILL).into_iter(), target).death_chance).round()
        };
        assert_eq!([3_850.0, 500.0].map(chance), [0.0, 9.0]);
        // A Leap takes the charge that a run needs.
        let chance = |repaired_in_s| {
            let target = Target { hull_left: 700.0, repaired_in_s, leap_out_mps: Some(4_000.0), ..ship(3_850.0) };
            (100.0 * Raid::new(raiders(&WORST).into_iter(), target).death_chance).round()
        };
        assert_eq!([None, Some(14.0)].map(chance), [8.0; 2]);
    }

    #[test]
    fn a_run_of_the_repair_unit_waits_for_its_charge() {
        let none = json!({});
        for (charge_mj, has_repair_unit, chance) in
            [(250.0, true, 0.0), (170.0, true, 7.0), (0.0, true, 14.0), (250.0, false, 14.0)]
        {
            let mut vitals = json!({"hull_hp": 3_850.0, "hull_damage": 3_150.0, "capacitor_capacity": 250.0});
            vitals["capacitor"] = json!(charge_mj);
            let limits = SafetyLimits { has_repair_unit, ..SafetyLimits::default() };
            let snap = snapshot_from_values(&none, &none, &none, &vitals, &none, &limits);
            let raid = snap.raid_by(raiders(&AT_THE_DRILL).into_iter(), &limits);
            assert_eq!((100.0 * raid.death_chance).round(), chance, "{charge_mj} MJ, {has_repair_unit}");
        }
    }

    #[test]
    fn a_ship_that_can_neither_fight_nor_stand_raiders_leaves_while_they_still_close_in() {
        let weighed = |kinds: &[(&str, f64)], closing: bool, hull: f64| {
            let target = Target { turn_s: 12.0, has_cast_gear: true, ..ship(hull) };
            let raiders = raiders(kinds).into_iter().map(|raider| NearbyShipSummary { closing, ..raider });
            let mut raid = Raid::new(raiders, target);
            raid.weigh_staying(&target, RAIDER_OUTLOOK_S, crate::group_fire::PROBABLE_LOSS, MAX_GEAR_LOSS_CHANCE);
            raid
        };
        // As they were listed 74 s before their first hit.
        let three = [("Grave Caird", 8.8), ("Grave Caird", 9.6), ("Grave Caird", 10.4)];
        let raid = weighed(&three, true, 2_100.0);
        assert!(raid.death_chance <= MAX_DEATH_CHANCE && raid.must_leave(), "{raid:?}");
        let staying = raid.staying.unwrap();
        assert!(staying.death_chance > 0.99 && staying.death_chance_if_it_leaves < staying.death_chance, "{staying:?}");
        // Two turns, two charges, and one cast that forms.
        assert!((staying.leaves_s - 83.4).abs() < 1e-6, "{staying:?}");
        assert!(raid.reason().starts_with("raiders close in on a ship without guns"), "{}", raid.reason());
        // The hull would live through these, but the cast gear would probably not.
        for (kinds, hull) in [(&[("Caird", 9.0)][..], 2_100.0), (&three, 20_000.0)] {
            let mut raid = weighed(kinds, true, hull);
            let staying = raid.staying.unwrap();
            assert!(staying.death_chance < 0.01 && staying.gear_loss_chance > 0.5 && raid.must_leave(), "{raid:?}");
            // A mission may accept that, and a ship without such gear has none to lose.
            raid.staying = Some(Staying { max_gear_loss_chance: 1.0, ..staying });
            assert!(!raid.must_leave(), "{raid:?}");
            let target = Target { turn_s: 12.0, ..ship(hull) };
            raid.weigh_staying(&target, RAIDER_OUTLOOK_S, crate::group_fire::PROBABLE_LOSS, MAX_GEAR_LOSS_CHANCE);
            assert!(!raid.must_leave(), "{raid:?}");
        }
        // Those who do not come nearer, who have no guns or are too far away, or whom a strong hull stands.
        for (kinds, closing, hull) in [
            (&three[..], false, 2_100.0),
            (&[("Grave Caird", 200.0); 3], true, 2_100.0),
            (&[("Dowser", 1.0); 3], true, 2_100.0),
            (&three, true, 200_000.0),
        ] {
            let raid = weighed(kinds, closing, hull);
            assert!(!raid.must_leave(), "{raid:?}");
        }
    }

    #[test]
    fn a_ship_that_stays_beside_raiders_is_likelier_to_die_than_one_that_leaves_now() {
        let chances = |kinds: &[(&str, f64)]| {
            let raid = raid(kinds, 2_100.0);
            (raid.death_chance_if_it_stays(&ship(2_100.0), RAIDER_OUTLOOK_S), raid.death_chance)
        };
        // None of them closes in.
        let (stays, leaves) = chances(&[("Wright", 9.6); 3]);
        assert!(stays > 0.9 && leaves < 0.01, "{stays} {leaves}");
        assert_eq!(chances(&[]), (0.0, 0.0));
        assert_eq!(chances(&[("Dowser", 1.0); 3]), (0.0, 0.0));
    }

    #[test]
    fn cast_gear_that_has_outlived_hits_goes_at_a_lower_share_of_the_hull() {
        let chance = |hull_left: f64| {
            let target = Target { hull_left, turn_s: 12.0, has_cast_gear: true, ..ship(2_100.0) };
            let closing = raiders(&[("Caird", 9.0)]).into_iter().map(|raider| NearbyShipSummary { closing: true, ..raider });
            let mut raid = Raid::new(closing, target);
            raid.weigh_staying(&target, RAIDER_OUTLOOK_S, 1.0, 1.0);
            raid.staying.unwrap()
        };
        // Some 840 of the 2,100 points go. That is enough for three of the five shares from a whole hull, and for two of the
        // three that are left from 75%. From 20% the ship goes too.
        let [whole, hit, wreck] = [2_100.0, 1_575.0, 420.0].map(chance);
        assert!((0.57..0.63).contains(&whole.gear_loss_chance), "{whole:?}");
        assert!((0.64..0.70).contains(&hit.gear_loss_chance), "{hit:?}");
        assert!(wreck.gear_loss_chance > 0.99 && wreck.death_chance > 0.99, "{wreck:?}");
    }

    #[test]
    fn silphids_count_only_once_one_of_them_was_provoked() {
        let guards = [("Silphid Guard", 0.1); 3];
        for nobody in [raid(&[], 0.0), raid(&guards, 0.0)] {
            assert!(!nobody.must_leave() && nobody.raiders.is_empty(), "{nobody:?}");
        }
        for (attacking_me, targeting_me) in [(true, false), (false, true)] {
            let guard = NearbyShipSummary { attacking_me, targeting_me, ..raiders(&guards)[0].clone() };
            // It took 2,100 hull points in 15 s.
            let raid = Raid::new([guard].into_iter(), ship(3_850.0));
            assert!(raid.must_leave() && raid.damage > 4_500.0, "{raid:?}");
        }
    }

    #[test]
    fn the_reason_tells_who_how_much_and_how_likely() {
        let two = [("Shambler", 7.0), ("Frail Mycena", 0.8)];
        let who = "estimate only (no hit): if every raider attacked now (\"Frail Mycena\" 0.8 km; \"Shambler\" 7.0 km), expected damage is some";
        let by_cast = "411 on 600 hull points in the 39 s until a cast has taken it away (8% estimated chance of dying)";
        assert_eq!(raid(&two, 600.0).reason(), format!("{who} {by_cast}"));
        let by_leap = "129 on 600 hull points in the 62 s until a Leap and then a cast have taken it away \
                       (0% estimated chance of dying)";
        assert_eq!(raid_before_a_leap(&two, 600.0).reason(), format!("{who} {by_leap}"));
        // Corruption goes before what the ship would survive.
        let armilla = [("Armilla", 5.0)];
        let would = "estimate only (no hit): if every raider attacked now (\"Armilla\" 5.0 km), a hit would bring Corruption to the pilot's \
                     shell before a cast has taken the ship away (100% estimated chance)";
        assert_eq!(raid(&armilla, 3_850.0).reason(), would);
        let risen = Target { corruption: Some(0.049), ..ship(3_850.0) };
        let reason = Raid::new(raiders(&armilla).into_iter(), risen).reason();
        assert_eq!(reason, "Corruption is at 5% in the pilot's shell, with raiders in reach (\"Armilla\" 5.0 km)");
        assert!(raid(&[("Armilla", 0.0); 20], 100.0).reason().ends_with("(100% estimated chance of dying)"));
    }

    #[test]
    fn a_pilot_is_warned_of_raiders_who_could_destroy_the_ship_and_of_silphids_that_a_laser_could_reach() {
        let hurt = Target { hull_left: 900.0, ..ship(2_100.0) };
        let warned = |npcs: &[(&str, f64)]| warnings(&raiders(npcs), hurt);
        assert!(warned(&[("Frail Mycena", 3.0), ("Silphid", 15.1)]).is_empty());
        let silphids = [("Silphid Guard", 0.126), ("Silphid", 14.0)];
        let raiders = [("Shambler", 1.0), ("Watcher", 1.5), ("Shambler", 2.0)];
        assert_eq!((warned(&silphids).len(), warned(&raiders).len()), (1, 1));
        let told = warned(&[&silphids[..], &raiders[..]].concat());
        assert_eq!(told.len(), 2, "{told:?}");
        let raiders = "estimate only (no hit): if every raider attacked now (\"Shambler\" 1.0 km; \"Watcher\" 1.5 km; \"Shambler\" 2.0 km), ";
        assert!(told[0].starts_with(raiders), "{told:?}");
        let silphids = "\"Silphid Guard\" 0.1 km; \"Silphid\" 14.0 km leave a ship alone until a laser touches one ";
        assert!(told[1].starts_with(silphids), "{told:?}");
    }

    #[test]
    fn assess_clear_of_rejects_overwhelming_packs_and_allows_survivable_standoff_clears() {
        let heavy_hull = ship(5_677.0);
        // 45 Cairds at 25 km exceed the 20 HP/s thermal ceiling and hull budget for both 1 and 2 guns.
        for guns in [1usize, 2] {
            let c = Raid::assess_clear_of(raiders(&[("Caird", 25.0); 45]), heavy_hull, guns);
            assert!(!c.survivable, "45 Cairds with {guns} gun(s) must not be survivable: {c:?}");
            assert!(c.dps > CLEAR_MAX_DPS || c.damage > CLEAR_MAX_HULL_FRAC * heavy_hull.hull_left, "{c:?}");
        }
        // 25 Cairds at 2 km (close-range swarm) are far beyond survivable.
        let close = Raid::assess_clear_of(raiders(&[("Caird", 2.0); 25]), heavy_hull, 2);
        assert!(!close.survivable && close.dps > CLEAR_MAX_DPS, "{close:?}");

        // Small packs from 25 km standoff are survivable.
        let small = Raid::assess_clear_of(raiders(&[("Caird", 25.0); 3]), ship(2_100.0), 1);
        assert!(small.survivable && small.raiders == 3 && small.dps < CLEAR_MAX_DPS, "{small:?}");
        let medium = Raid::assess_clear_of(raiders(&[("Caird", 25.0); 10]), heavy_hull, 2);
        assert!(medium.survivable && medium.raiders == 10, "{medium:?}");

        // Armilla brings Corruption unless inoculated.
        let armilla = Raid::assess_clear_of(raiders(&[("Armilla", 15.0)]), ship(3_850.0), 1);
        assert!(!armilla.survivable && armilla.brings_corruption, "{armilla:?}");
        let immune = Raid::assess_clear_of(
            raiders(&[("Armilla", 15.0)]),
            Target { is_immune: true, ..ship(3_850.0) },
            1,
        );
        assert!(immune.survivable && !immune.brings_corruption, "{immune:?}");

        // Unarmed ship cannot clear armed ferals; unarmed Dowsers and peaceful Silphids require no clearing.
        let no_guns = Raid::assess_clear_of(raiders(&[("Caird", 25.0)]), ship(2_100.0), 0);
        assert!(!no_guns.survivable && no_guns.reason.contains("no clearing weapon"), "{no_guns:?}");
        let harmless = Raid::assess_clear_of(raiders(&[("Dowser", 1.0), ("Silphid Guard", 1.0)]), ship(2_100.0), 0);
        assert!(harmless.survivable && harmless.raiders == 0, "{harmless:?}");
    }

    #[test]
    fn decide_ferals_fights_small_frail_mycena_packs_and_leaves_cairds_or_bad_odds() {
        let base_input = |hull_hp: f64, guns: usize| FeralFightInput {
            target: ship(hull_hp),
            shell_points: 0.0,
            internal_k: 120.0,
            overheat_at_k: 500.0,
            cap_mj: 250.0,
            guns,
            power_blocked: false,
            slugs_aboard: Some(60),
            in_fight: false,
            hull_drop_since_start: 0.0,
            ferals_killed_since_start: 0,
        };
        let mut four_mycena = raiders(&[("Frail Mycena", 20.0); 4]);
        for (i, r) in four_mycena.iter_mut().enumerate() {
            r.ball_id = format!("fm-{i}");
        }

        // 4 Frail Mycena are a fight for both 1-gun (light hull) and 2-gun (heavy hull) ships.
        for (hull, guns) in [(3_850.0, 1usize), (5_677.0, 2usize)] {
            let d = Raid::decide_ferals(&four_mycena, base_input(hull, guns)).unwrap();
            assert!(d.fight, "expected fight for hull={hull} guns={guns}: {d:?}");
            assert_eq!(d.target_ball_id.as_deref(), Some("fm-0"));
            assert!(d.summary.starts_with("fight: 4 Frail Mycena"), "{}", d.summary);
        }

        // Cairds still wait for the plan (auto_fight = false).
        let cairds = raiders(&[("Caird", 25.0); 3]);
        let d_caird = Raid::decide_ferals(&cairds, base_input(5_677.0, 2)).unwrap();
        assert!(!d_caird.fight && d_caird.reason.contains("wait for plan"), "{d_caird:?}");
        assert!(d_caird.summary.starts_with("leave: 3 Caird"), "{}", d_caird.summary);

        // Low slugs (4 Frail Mycena need 4*3 + 8 = 20 slugs), low cap, high shell, or no guns -> leave.
        let mut low_slugs = base_input(3_850.0, 1);
        low_slugs.slugs_aboard = Some(15);
        assert!(!Raid::decide_ferals(&four_mycena, low_slugs).unwrap().fight);

        let mut low_cap = base_input(3_850.0, 1);
        low_cap.cap_mj = 150.0;
        assert!(!Raid::decide_ferals(&four_mycena, low_cap).unwrap().fight);

        let mut hurt_shell = base_input(3_850.0, 1);
        hurt_shell.shell_points = 20.0;
        assert!(!Raid::decide_ferals(&four_mycena, hurt_shell).unwrap().fight);

        assert!(!Raid::decide_ferals(&four_mycena, base_input(3_850.0, 0)).unwrap().fight);

        // Mid-fight hull dropping faster than kills breaks off before reaching the 55% floor.
        let mut bad_pace = base_input(3_850.0, 1);
        bad_pace.in_fight = true;
        bad_pace.target.hull_left = 3_000.0; // 882.5 HP above 55% floor (2,117.5 HP)
        bad_pace.hull_drop_since_start = 850.0;
        bad_pace.ferals_killed_since_start = 1; // 850 HP/kill * 4 left = 3,400 >= 882.5
        let d_pace = Raid::decide_ferals(&four_mycena, bad_pace).unwrap();
        assert!(!d_pace.fight && d_pace.reason.contains("hull dropping faster than kills"), "{d_pace:?}");
    }
}

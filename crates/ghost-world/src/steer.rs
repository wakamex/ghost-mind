//! How our ship flies the order of a [`crate::strategy`] rule: towards the distance that the order names, dodging as it says.
//!
//! [`Steer::order`] takes one look at the two ships and the order, and says where to point the nose, whether to Leap and
//! whether to drive on engines until the next look. It keeps only the beat of the dodges, so that a mission and a simulator
//! can fly by the same rules. Its orders take effect some 0.2 s after the look, which should tell where the ships will be and
//! how they will move by then, as [`Flyer::flies`] has it.
//!
//! The ship drives towards the distance on engines and Leaps there when it is far off, and goes round the other ship by
//! [`Circle`] for a `circle`. Weaving, it turns from one side of its course to the other at the beat; jumping, it Leaps square
//! to the line for the time of the jump, to the side to which its nose points or away from where the other ship goes, turned
//! towards the distance that it is to keep; strafing, it pushes square to the line on its engines without turning, and to the
//! other side at the beat. [`Dodges`] steers so for a person who sees all at once, without what our ship adds: the circle, and
//! a nose that has to come round before a Leap.

use crate::circle::{Circle, CircleLook, Friend, avoid_friends, engine_blocked, leap_blocked};
use crate::flight::{Flyer, dodge_displacement_m};
use crate::shapes::{Vec3, add, cross, dot, norm, normalize, scale, sub};
use crate::strategy::{Beat, Go, How, Order};
use std::f64::consts::{FRAC_PI_2, PI};

/// A ship that jumps corrects its distance with its Leaps if it is off by less than this: by a right angle times the share of
/// this that it is off. Off by more, it Leaps straight there.
pub(crate) const JUMPS_WITHIN_M: f64 = 8_000.0;
/// The smallest circle.
const CIRCLES_FROM_M: f64 = 500.0;
/// A ship jumps away from the side to which the other one goes faster than this. Side by side, the line between them stands
/// still, and slugs hit.
const GOES_ACROSS_MPS: f64 = 100.0;
/// How hard a strafe pushes, as a share of the engines at full: the game's figure for a ship whose throttle is at 0, which the
/// duel simulator takes for all. Not measured.
const STRAFE_SHARE: f64 = 0.4;
/// How far a ship that leaves goes.
const GONE_M: f64 = 100_000.0;
/// A ship drives towards the distance of its order while it is off by more than this.
const NEAR_ENOUGH_M: f64 = 200.0;
/// The other ship goes on along its course for so long, as it takes that long to turn round, and the ship looks how near they
/// come at these times before that.
const TURNS_ROUND_S: f64 = 4.5;
const AHEAD_S: [f64; 5] = [0.75, 1.5, 2.5, 3.5, TURNS_ROUND_S];
/// A Leap starts once the nose is within 10 degrees of the course, and goes on while it is within 35.
const LEAPS_WITHIN: f64 = 0.17;
const LEAPS_ON_WITHIN: f64 = 0.61;
/// Extra lateral clearance (m) beyond a slug's reported hit tolerance when checking if an incoming
/// slug threatens our coasting path.
pub const SLUG_EVADE_MARGIN_M: f64 = 180.0;
/// Minimum cosine between our nose and the perpendicular evade heading before engaging a Leap
/// (Leaping cuts turn rate to 10%, so Leaping early would travel down the slug's line).
const SLUG_EVADE_NOSE_COS: f64 = 0.70;
/// Lateral offset (m) at closest approach above which evade jinks further to the existing offset side.
const SLUG_EVADE_OFFSET_M: f64 = 20.0;
/// Central angle (rad) around the target inside which ships gently spread apart on the sphere
/// (120 deg lets n=2 flank at ~115-120 deg, n=3 settle to a 120 deg triangle, and n=4 settle to a 3D tetrahedron).
const SPACE_SPREAD_RAD: f64 = 2.0 * PI / 3.0;
/// Half-angle (rad) of the antipodal backstop cone around 180 deg opposite a friend within slug reach.
const ANTIPODAL_CONE_RAD: f64 = 20.0 * PI / 180.0;
/// Maximum ship-to-friend distance (m) at which an antipodal friend sits inside slug reach (45 km + margin).
const ANTIPODAL_REACH_M: f64 = 46_000.0;
/// Maximum distance (m) from the target for a friend to count as participating in spacing around that target.
const SPACE_TARGET_MAX_M: f64 = 80_000.0;
/// Tangent spacing magnitude deadband below which ships hold steady without drifting.
const SPACE_DEADBAND: f64 = 0.05;

/// An incoming projectile in the same ship-relative frame as [`SteerLook::to_target`] at the moment
/// the steering order takes effect.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IncomingSlug {
    /// Vector from our ship to the slug (`slug_pos - ship_pos`), in metres.
    pub to_slug: Vec3,
    /// Slug velocity vector in m/s.
    pub velocity: Vec3,
    /// Remaining flight time until arrival or expiry, in seconds.
    pub left_s: f64,
    /// Hit tolerance / radius reported for the slug, in metres.
    pub tolerance_m: f64,
}

/// Our ship, and the beat of its dodges.
#[derive(Debug, Clone, PartialEq)]
pub struct Steer {
    pub ship: Flyer,
    /// The charge that the Leaps draw each second, and the charge that they leave for something else, such as a shot.
    pub leap_mw: f64,
    pub keeps_mj: f64,
    /// The time from one order to the next.
    pub step_s: f64,
    dodges: Dodges,
}

/// What a look at the two ships tells, for the moment when the order counts.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SteerLook<'a> {
    /// The way from the ship to the other one.
    pub to_target: Vec3,
    pub velocity: Vec3,
    pub target_velocity: Vec3,
    /// The velocity to which the other ship's drive takes it: its velocity where nothing else tells.
    pub target_course: Vec3,
    /// How fast the other ship loses speed, as [`Flyer::tau_s`] tells of ours.
    pub target_tau_s: f64,
    /// When the other ship fired the last slug that hit, and the time between its shots, for a dodge on its beat.
    pub their_fire: Option<TheirFire>,
    /// Where the ship's nose points.
    pub nose: Vec3,
    pub charge_mj: f64,
    pub leaping: bool,
    /// The side on which it weaves and goes round, square to the line to the other ship.
    pub side: Vec3,
    /// Friends' ships in view, which the ship keeps clear of.
    pub friends: &'a [Friend],
    /// Active incoming enemy projectiles in the ship-relative frame, for reactive evasion.
    pub incoming: &'a [IncomingSlug],
}

impl Default for SteerLook<'_> {
    fn default() -> Self {
        Self {
            to_target: [0.0; 3],
            velocity: [0.0; 3],
            target_velocity: [0.0; 3],
            target_course: [0.0; 3],
            target_tau_s: 4.0,
            their_fire: None,
            nose: [1.0, 0.0, 0.0],
            charge_mj: 0.0,
            leaping: false,
            side: [0.0, 0.0, 1.0],
            friends: &[],
            incoming: &[],
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TheirFire {
    pub fired_s: f64,
    pub cycle_s: f64,
}

/// What to do until the next look.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SteerOrder {
    /// Where the nose has to point, if anywhere.
    pub heading: Option<Vec3>,
    /// How the heading turns with the line between the ships: the axis, as long as it turns in radians a second.
    pub turns: Vec3,
    pub leap: bool,
    /// Whether the engines drive the ship on. [`Steer::order`] has them on wherever a Leap may come as well: a Leap raises
    /// the throttle over a second from where it stands, so that a Leap of half a second from rest does a sixth of its work.
    pub engines: bool,
    /// Where a strafe pushes the ship, as a share of the push of its engines at full, as [`crate::flight::Held`] takes it.
    pub strafe: Vec3,
    /// Whether the ship simply goes at the other one: with its heading on the line between them, or at a `close to` that
    /// is near enough, where it has no heading. A pilot flies that by the game's approach, which keeps the nose on the
    /// other ship as the line turns, without a new order.
    pub goes_at: bool,
    /// Whether this order is a reactive evasion against an incoming projectile.
    pub evading: bool,
}

impl Steer {
    /// A ship that turns to its first side at the first order. Equal seeds give equal beats and sides.
    pub fn new(ship: Flyer, leap_mw: f64, keeps_mj: f64, step_s: f64, seed: u64) -> Self {
        let mut dodges = Dodges::new(1.0, seed, true);
        dodges.way = if dodges.rolls() < 0.5 { -1.0 } else { 1.0 };
        Self { ship, leap_mw, keeps_mj, step_s, dodges }
    }

    /// Checks whether any incoming projectile in `look.incoming` threatens our drag-adjusted coasting
    /// path within `tolerance_m + SLUG_EVADE_MARGIN_M`, and if so returns a perpendicular evade order
    /// that only engages Leap once the nose has turned well off the slug line.
    fn slug_evade(&self, look: &SteerLook<'_>, may_leap: bool) -> Option<SteerOrder> {
        if !may_leap {
            return None;
        }
        evade_incoming_slugs(&self.ship, look.velocity, look.nose, look.side, look.incoming, true)
    }

    /// What the ship that `look` shows does by `order` until the next look, `time_s` being when the order counts. Its
    /// distances are in metres, as [`crate::strategy::Order::in_metres`] gives them.
    pub fn order(&mut self, time_s: f64, order: &Order, look: &SteerLook<'_>) -> SteerOrder {
        let Flyer { leap_mps, tau_s, drag_aside, .. } = self.ship;
        let may_leap = leap_mps > 0.0 && look.charge_mj - self.keeps_mj > self.leap_mw * self.step_s;
        let within = if look.leaping { LEAPS_ON_WITHIN } else { LEAPS_WITHIN };
        let leap_hold = if look.leaping { self.step_s } else { self.step_s.max(0.5) };
        if let Some(evade) = self.slug_evade(look, may_leap) {
            let base_push = if evade.leap { leap_mps } else { self.ship.engine_mps };
            let base_accel = evade.heading.map_or([0.0; 3], |h| scale(sub(scale(h, base_push), look.velocity), 1.0 / tau_s));
            let (avoid_accel, avoiding) = avoid_friends(self.ship, look.velocity, base_accel, look.friends);
            if avoiding {
                let drive = add(scale(look.velocity, drag_aside), scale(avoid_accel, tau_s));
                let heading = normalize(drive).or(evade.heading).unwrap_or(look.nose);
                let push_mps = norm(drive) - (drag_aside - 1.0) * dot(look.velocity, heading);
                let blocked_leap = leap_blocked(self.ship, look.velocity, look.nose, leap_hold, look.friends);
                let leap = may_leap && !blocked_leap && push_mps > 0.05 * leap_mps && dot(heading, look.nose) > within.cos();
                let engines = leap || !engine_blocked(self.ship, look.velocity, look.nose, self.step_s, look.friends);
                return SteerOrder { heading: Some(heading), turns: [0.0; 3], leap, engines, strafe: [0.0; 3], goes_at: false, evading: false };
            }
            let blocked_leap = leap_blocked(self.ship, look.velocity, look.nose, leap_hold, look.friends);
            let leap = evade.leap && !blocked_leap;
            let engines = leap || !engine_blocked(self.ship, look.velocity, look.nose, self.step_s, look.friends);
            return SteerOrder { leap, engines, ..evade };
        }
        let mut wants = self.dodges.steer(time_s, self.step_s, [leap_mps, tau_s], may_leap, order, look);
        if may_leap && order.dodge.is_some_and(|dodge| dodge.how == How::Circle) {
            let round_m = match order.go {
                Go::Close(to) | Go::Open(to) | Go::Keep(to) | Go::Cast(to) => to.plus,
                Go::Leave | Go::Hold => norm(look.to_target),
            };
            let circle = Circle { steers_for_m: round_m.max(CIRCLES_FROM_M), ship: self.ship, leap_mw: self.leap_mw, keeps_mj: self.keeps_mj };
            let SteerLook { to_target, velocity, target_velocity, nose, charge_mj, leaping, side, friends, .. } = *look;
            let side = scale(side, self.dodges.way);
            let order = circle.order(&CircleLook { to_target, velocity, target_velocity, nose, charge_mj, leaping, side, friends });
            let engines = order.leap || !engine_blocked(self.ship, look.velocity, look.nose, self.step_s, look.friends);
            return SteerOrder { heading: Some(order.heading), turns: order.turns, leap: order.leap, engines, ..SteerOrder::default() };
        }
        let base_push = if wants.leap { leap_mps } else if wants.engines { self.ship.engine_mps } else { 0.0 };
        let base_accel = wants.heading.map_or([0.0; 3], |h| scale(sub(scale(h, base_push), look.velocity), 1.0 / tau_s));
        let (avoid_accel, avoiding) = avoid_friends(self.ship, look.velocity, base_accel, look.friends);
        if avoiding {
            let drive = add(scale(look.velocity, drag_aside), scale(avoid_accel, tau_s));
            let heading = normalize(drive).or(wants.heading).unwrap_or(look.nose);
            let push_mps = norm(drive) - (drag_aside - 1.0) * dot(look.velocity, heading);
            let blocked_leap = leap_blocked(self.ship, look.velocity, look.nose, leap_hold, look.friends);
            let leap = may_leap && !blocked_leap && push_mps > 0.05 * leap_mps && dot(heading, look.nose) > within.cos();
            let engines = leap || !engine_blocked(self.ship, look.velocity, look.nose, self.step_s, look.friends);
            return SteerOrder { heading: Some(heading), turns: [0.0; 3], leap, engines, strafe: [0.0; 3], goes_at: false, evading: false };
        }
        let jumps = may_leap && order.dodge.is_some_and(|dodge| matches!(dodge.how, How::Jump(_)));
        if !wants.leap
            && !jumps
            && !matches!(order.go, Go::Leave | Go::Cast(_) | Go::Hold)
            && let Some((space_dir, strength)) = friend_spacing_tangent(look.to_target, look.friends, look.side, self.dodges.way)
        {
            if !wants.engines {
                wants.heading = Some(space_dir);
                wants.engines = true;
                wants.goes_at = false;
            } else if let Some(base_h) = wants.heading {
                wants.heading = normalize(add(base_h, scale(space_dir, 0.45 * strength))).or(Some(base_h));
                wants.goes_at = false;
            }
        }
        let blocked_leap = leap_blocked(self.ship, look.velocity, look.nose, leap_hold, look.friends);
        let leap = wants.leap && !blocked_leap && wants.heading.is_some_and(|heading| dot(heading, look.nose) > within.cos());
        let want_engines = wants.engines || jumps || leap;
        let engines = leap || (want_engines && !engine_blocked(self.ship, look.velocity, look.nose, self.step_s, look.friends));
        SteerOrder { leap, engines, ..wants }
    }
}

/// Evaluates all active incoming projectiles in `incoming` against our drag-adjusted coasting path.
/// Returns a reactive evade order whenever any slug threatens to pass within `tolerance_m + SLUG_EVADE_MARGIN_M`.
/// When multiple slugs threaten together, picks the perpendicular evade heading that maximizes the
/// worst-case lateral clearance across all threatening slugs.
pub fn evade_incoming_slugs(
    ship: &Flyer,
    velocity: Vec3,
    nose: Vec3,
    side: Vec3,
    incoming: &[IncomingSlug],
    may_leap: bool,
) -> Option<SteerOrder> {
    if incoming.is_empty() {
        return None;
    }
    let tau_s = ship.tau_s;
    let eval_cpa = |slug: &IncomingSlug, t: f64| {
        let (coast_s, decay) = if tau_s > 1e-6 {
            let e = (-t / tau_s).exp();
            (tau_s * (1.0 - e), e)
        } else {
            (t, 1.0)
        };
        let my_pos = scale(velocity, coast_s);
        let slug_pos = add(slug.to_slug, scale(slug.velocity, t));
        let r = sub(my_pos, slug_pos);
        let v_me = scale(velocity, decay);
        let dr = sub(v_me, slug.velocity);
        let ddr = if tau_s > 1e-6 { scale(v_me, -1.0 / tau_s) } else { [0.0; 3] };
        let f = dot(r, dr);
        let df = dot(dr, dr) + dot(r, ddr);
        (r, f, df)
    };
    struct Threat {
        t_cpa: f64,
        along: Vec3,
        miss_vec: Vec3,
        tol_m: f64,
    }
    let mut threats = Vec::new();
    for slug in incoming {
        if !slug.left_s.is_finite() || slug.left_s <= 0.0 {
            continue;
        }
        if !slug.to_slug.iter().all(|v| v.is_finite()) || !slug.velocity.iter().all(|v| v.is_finite()) {
            continue;
        }
        let speed = norm(slug.velocity);
        if !speed.is_finite() || speed <= 1.0 {
            continue;
        }
        let along = scale(slug.velocity, 1.0 / speed);
        let (_, f0, _) = eval_cpa(slug, 0.0);
        if !f0.is_finite() || f0 >= 0.0 {
            // Distance is already non-decreasing at t = 0 (slug receding / passed).
            continue;
        }
        let (r_end, f_end, _) = eval_cpa(slug, slug.left_s);
        let (t_cpa, miss_vec) = if !f_end.is_finite() {
            continue;
        } else if f_end <= 0.0 {
            // Still closing at arrival time: check endpoint separation directly.
            (slug.left_s, r_end)
        } else {
            // Root bracketed in (0, slug.left_s): solve dot(r(t), r'(t)) = 0 with safeguarded Newton.
            let (mut lo, mut hi) = (0.0_f64, slug.left_s);
            let v_rel0 = sub(velocity, slug.velocity);
            let mut t = (dot(slug.to_slug, v_rel0) / dot(v_rel0, v_rel0).max(1.0)).clamp(lo, hi);
            for _ in 0..8 {
                let (_, f, df) = eval_cpa(slug, t);
                if f < 0.0 {
                    lo = t;
                } else {
                    hi = t;
                }
                if f.abs() < 1e-6 || (hi - lo) < 1e-6 {
                    break;
                }
                let next = if df.is_finite() && df > 1e-6 { t - f / df } else { 0.5 * (lo + hi) };
                t = if next > lo && next < hi { next } else { 0.5 * (lo + hi) };
            }
            (t, eval_cpa(slug, t).0)
        };
        let miss_m = norm(miss_vec);
        let tol_m = if slug.tolerance_m.is_finite() && slug.tolerance_m > 0.0 { slug.tolerance_m } else { 0.0 };
        if miss_m <= tol_m + SLUG_EVADE_MARGIN_M {
            threats.push(Threat { t_cpa, along, miss_vec, tol_m });
        }
    }
    if threats.is_empty() {
        return None;
    }
    threats.sort_by(|a, b| a.t_cpa.total_cmp(&b.t_cpa));
    let first = &threats[0];
    let along = first.along;
    let perp_of = |v: Vec3| sub(v, scale(along, dot(v, along)));
    let miss_perp = perp_of(first.miss_vec);
    let nose_perp = perp_of(nose);
    let nose_dir = normalize(nose_perp);

    let evade_dir = if threats.len() == 1 {
        // If already Leap-aligned perpendicular to the slug and still within the hit radius, keep the
        // ready perpendicular nose instead of flipping 180 deg and stalling the Leap.
        if may_leap
            && let Some(nd) = nose_dir
            && dot(nose, nd) > SLUG_EVADE_NOSE_COS
            && norm(miss_perp) < first.tol_m
        {
            Some(nd)
        } else if !may_leap {
            // Sublight evade (no Leap): flying straight along our existing velocity changes nothing
            // against a led shot (dv = 0). Pick the perpendicular-to-slug heading that maximizes
            // velocity change off the predicted lead point (preferring miss_perp when off-center,
            // else turning 90 deg off our current velocity in the plane perpendicular to the slug).
            let vel_perp = perp_of(velocity);
            let vel_speed = norm(vel_perp);
            if norm(miss_perp) > SLUG_EVADE_OFFSET_M {
                normalize(miss_perp)
            } else if vel_speed > 5.0 {
                let turn_a = normalize(cross(along, vel_perp));
                let side_sign = if let Some(ta) = turn_a
                    && dot(ta, side) < 0.0
                {
                    -1.0
                } else {
                    1.0
                };
                turn_a
                    .map(|ta| scale(ta, side_sign))
                    .or_else(|| normalize(scale(vel_perp, -1.0)))
            } else if norm(nose_perp) > 0.05 {
                nose_dir
            } else {
                normalize(perp_of(side))
                    .or_else(|| normalize(cross(along, [0.0, 0.0, 1.0])))
                    .or_else(|| normalize(cross(along, [0.0, 1.0, 0.0])))
            }
        } else if norm(miss_perp) > SLUG_EVADE_OFFSET_M {
            normalize(miss_perp)
        } else if norm(nose_perp) > 0.05 {
            nose_dir
        } else {
            normalize(perp_of(side))
                .or_else(|| normalize(cross(along, [0.0, 0.0, 1.0])))
                .or_else(|| normalize(cross(along, [0.0, 1.0, 0.0])))
        }?
    } else {
        // Multi-slug salvo: sample 8 perpendicular directions around the earliest slug's line and
        // maximize the worst-case clearance margin across all active threatening slugs.
        let basis_a = normalize(miss_perp)
            .or(nose_dir)
            .or_else(|| normalize(perp_of(side)))
            .or_else(|| normalize(cross(along, [0.0, 0.0, 1.0])))
            .or_else(|| normalize(cross(along, [0.0, 1.0, 0.0])))?;
        let basis_b = normalize(cross(along, basis_a))?;
        let mut best_dir = basis_a;
        let mut best_score = f64::NEG_INFINITY;
        for step in 0..8 {
            let angle = f64::from(step) * (PI / 4.0);
            let (s, c) = angle.sin_cos();
            let dir = add(scale(basis_a, c), scale(basis_b, s));
            let can_leap_dir = may_leap && dot(nose, dir) > SLUG_EVADE_NOSE_COS;
            let push_mps = if can_leap_dir && ship.leap_mps > 0.0 {
                ship.leap_mps
            } else {
                ship.engine_mps.max(40.0)
            };
            let mut min_margin = f64::INFINITY;
            for th in &threats {
                let shift = dodge_displacement_m(push_mps, tau_s, th.t_cpa);
                let after = add(th.miss_vec, scale(dir, shift));
                let after_perp = sub(after, scale(th.along, dot(after, th.along)));
                let margin = norm(after_perp) - th.tol_m;
                min_margin = min_margin.min(margin);
            }
            // Small alignment tie-breaker when margins are close.
            let score = min_margin + 5.0 * dot(nose, dir);
            if score > best_score {
                best_score = score;
                best_dir = dir;
            }
        }
        best_dir
    };
    let leap = may_leap && dot(nose, evade_dir) > SLUG_EVADE_NOSE_COS;
    // Do not push engines while the nose still points opposite the evade heading (which would
    // accelerate back into the shooter's lead point while turning); coast/brake until past 90 deg.
    let engines = leap || dot(nose, evade_dir) > 0.0;
    Some(SteerOrder {
        heading: Some(evade_dir),
        turns: [0.0; 3],
        leap,
        engines,
        strafe: [0.0; 3],
        goes_at: false,
        evading: true,
    })
}

/// How a ship steers by the order of a strategy's rule, and the beat of its dodges: to which side it dodges, when it turns to
/// the other, and until when it jumps. Our ship flies by it through [`Steer`], and a hunter through [`crate::hunter::Hunter`].
#[derive(Debug, Clone, PartialEq)]
pub struct Dodges {
    pub(crate) way: f64,
    turns_at: f64,
    jumps_until: f64,
    dice: u64,
    /// Whether a jump goes away from the side to which the other ship goes, as ours does.
    jumps_away: bool,
}

impl Dodges {
    /// Dodges that go to the side `way`, 1 or -1 along [`SteerLook::side`], until the first beat. Equal seeds give equal beats.
    /// A ship that `jumps_away` jumps to the side away from the other ship where that one crosses the line to its own side.
    pub fn new(way: f64, seed: u64, jumps_away: bool) -> Self {
        let dice = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        Self { way, turns_at: f64::NEG_INFINITY, jumps_until: f64::NEG_INFINITY, dice, jumps_away }
    }

    /// How a ship that sees all at once steers by `order` for `step_s`, before its nose has come round: where the nose has to
    /// point, whether to Leap where `may_leap`, whether the engines run, and where it strafes. `ship` is the speed that its
    /// Leaps reach in the end and the time in which it loses 63% of its speed, and `time_s` is when the order counts. Its
    /// distances are in metres, as [`crate::strategy::Order::in_metres`] gives them. It does not circle.
    pub fn steer(&mut self, time_s: f64, step_s: f64, ship: [f64; 2], may_leap: bool, order: &Order, look: &SteerLook<'_>) -> SteerOrder {
        let [leap_mps, tau_s] = ship;
        let distance_m = norm(look.to_target).max(1.0);
        let line = normalize(look.to_target).unwrap_or([1.0, 0.0, 0.0]);
        let across = |way: Vec3| sub(way, scale(line, dot(way, line)));
        let side = normalize(across(look.side)).or_else(|| normalize(cross(line, [0.0, 0.0, 1.0]))).unwrap_or([0.0, 1.0, 0.0]);
        // How far apart the two would come to rest if the ship stopped its drive now, and the other one a little later, and
        // how near they come before that while the other one keeps its course.
        let (mine, theirs, course) = (dot(look.velocity, line), dot(look.target_velocity, line), dot(look.target_course, line));
        let rests_m = distance_m - mine * tau_s + theirs * look.target_tau_s + course * TURNS_ROUND_S;
        let nears_m = || {
            let (coasts, theirs_coasts) = (coasts(tau_s), coasts(look.target_tau_s));
            let near = |i: usize| distance_m - mine * coasts[i] + course * AHEAD_S[i] + (theirs - course) * theirs_coasts[i];
            (0..AHEAD_S.len()).map(near).fold(rests_m, f64::min)
        };
        let over_m = match order.go {
            Go::Close(to) => (nears_m() - to.plus).max(0.0),
            Go::Open(to) => (rests_m - to.plus).min(0.0),
            Go::Keep(to) | Go::Cast(to) => rests_m - to.plus,
            Go::Leave => -GONE_M,
            Go::Hold => 0.0,
        };
        if let Some(dodge) = order.dodge
            && time_s >= self.turns_at
        {
            let next_s = match (dodge.beat, look.their_fire) {
                (Beat::Every(seconds), _) => Some(time_s + seconds * (0.75 + 0.5 * self.rolls())),
                (Beat::Theirs, Some(TheirFire { fired_s, cycle_s })) => {
                    Some(fired_s + ((time_s - fired_s) / cycle_s + 1.0).floor() * cycle_s + step_s)
                }
                // Nothing tells their beat.
                (Beat::Theirs, None) => None,
            };
            if let Some(next_s) = next_s {
                (self.way, self.turns_at) = (-self.way, next_s);
                if let How::Jump(seconds) = dodge.how {
                    self.jumps_until = time_s + seconds;
                }
            }
        }
        let how = order.dodge.map(|dodge| dodge.how);
        let jumps = may_leap && matches!(how, Some(How::Jump(_)));
        // A Leap carries the ship its top speed times the time it is on, though most of the way comes after.
        let far = may_leap && over_m.abs() > if jumps { JUMPS_WITHIN_M } else { 0.5 * leap_mps * step_s };
        let weave = match how {
            Some(How::Weave(degrees)) => Some(degrees.to_radians()),
            _ => None,
        };
        let mut wants = SteerOrder::default();
        wants.heading = if jumps && !far {
            // To the side on which the nose is unless the other ship goes there too, and towards the distance that it is to keep.
            wants.leap = self.jumps_until > time_s + 0.5 * step_s;
            let (to, theirs) = (normalize(across(look.nose)).unwrap_or(side), across(look.target_velocity));
            let along = self.jumps_away && norm(theirs) > GOES_ACROSS_MPS && dot(to, theirs) > 0.0;
            Some(aside(line, if along { scale(theirs, -1.0 / norm(theirs)) } else { to }, over_m))
        } else if far || over_m.abs() > NEAR_ENOUGH_M {
            (wants.leap, wants.engines, wants.goes_at) = (far, true, over_m > 0.0 && weave.is_none());
            let off = self.way * weave.unwrap_or(0.0);
            Some(turned(line, side, if over_m > 0.0 { off } else { PI + off }))
        } else if let Some(by) = weave {
            // Sideways on its engines.
            wants.engines = true;
            Some(turned(line, side, FRAC_PI_2 - if self.way < 0.0 { by } else { 0.0 }))
        } else {
            // One that keeps away waits with its nose turned away, as its guns turn by themselves, and one that has closed in
            // stays there.
            wants.goes_at = matches!(order.go, Go::Close(_));
            matches!(order.go, Go::Keep(_) | Go::Open(_)).then(|| scale(line, -1.0))
        };
        if how == Some(How::Strafe) {
            wants.strafe = scale(side, self.way * STRAFE_SHARE);
        }
        // The heading turns with the line between the ships.
        wants.turns = scale(cross(across(sub(look.velocity, look.target_velocity)), line), 1.0 / distance_m);
        wants
    }

    /// Evenly from 0 to 1.
    pub(crate) fn rolls(&mut self) -> f64 {
        rolls(&mut self.dice)
    }
}

/// How far a ship coasts by each of [`AHEAD_S`], for each m/s that it has. They are whole quarters of a second, and powers
/// cost much less than exponentials.
fn coasts(tau_s: f64) -> [f64; AHEAD_S.len()] {
    let keeps = (-0.25 / tau_s).exp();
    AHEAD_S.map(|t| tau_s * (1.0 - keeps.powi((4.0 * t).round() as i32)))
}

/// `line` turned by `angle` towards `side`, which is square to it.
fn turned(line: Vec3, side: Vec3, angle: f64) -> Vec3 {
    add(scale(line, angle.cos()), scale(side, angle.sin()))
}

/// The way square to `line` towards `side`, turned towards the line by a right angle times the share of [`JUMPS_WITHIN_M`] by
/// which a ship that Leaps that way would come to rest `over_m` too far from the other one, or away from it where too near.
pub(crate) fn aside(line: Vec3, side: Vec3, over_m: f64) -> Vec3 {
    turned(line, side, FRAC_PI_2 - over_m / JUMPS_WITHIN_M)
}

/// Computes a gentle 3D tangential spacing drift on the sphere around the target from `friends`:
/// - Repels from friends within [`SPACE_SPREAD_RAD`] (120 deg) so n=2 flanks, n=3 forms a ~120 deg
///   triangle, and n=4 settles to a 3D tetrahedron.
/// - Nudges off the antipodal backstop cone (within [`ANTIPODAL_CONE_RAD`] of dead-opposite through
///   the target) whenever the friend is within [`ANTIPODAL_REACH_M`] slug reach.
fn friend_spacing_tangent(to_target: Vec3, friends: &[Friend], side: Vec3, way: f64) -> Option<(Vec3, f64)> {
    if friends.is_empty() {
        return None;
    }
    let d_me = norm(to_target);
    if !d_me.is_finite() || d_me < 100.0 {
        return None;
    }
    let u_me = scale(to_target, -1.0 / d_me);
    let mut net = [0.0; 3];
    for friend in friends {
        if !friend.to_friend.iter().all(|v| v.is_finite()) {
            continue;
        }
        let r_f = sub(friend.to_friend, to_target);
        let d_f = norm(r_f);
        if !d_f.is_finite() || !(100.0..=SPACE_TARGET_MAX_M).contains(&d_f) {
            continue;
        }
        let u_f = scale(r_f, 1.0 / d_f);
        let c = dot(u_me, u_f).clamp(-1.0, 1.0);
        let theta = c.acos();
        let t_f = sub(u_f, scale(u_me, c));
        if theta < SPACE_SPREAD_RAD {
            let weight = ((SPACE_SPREAD_RAD - theta) / SPACE_SPREAD_RAD).clamp(0.0, 1.0);
            let away = if norm(t_f) > 1e-4 {
                scale(t_f, -1.0 / norm(t_f))
            } else {
                let s = sub(side, scale(u_me, dot(side, u_me)));
                normalize(s)
                    .or_else(|| normalize(cross(u_me, [0.0, 0.0, 1.0])))
                    .or_else(|| normalize(cross(u_me, [0.0, 1.0, 0.0])))
                    .map(|v| scale(v, way.signum()))
                    .unwrap_or([0.0, 1.0, 0.0])
            };
            net = add(net, scale(away, weight));
        } else if theta > PI - ANTIPODAL_CONE_RAD && norm(friend.to_friend) <= ANTIPODAL_REACH_M {
            let weight = ((theta - (PI - ANTIPODAL_CONE_RAD)) / ANTIPODAL_CONE_RAD).clamp(0.0, 1.0);
            let off = if norm(t_f) > 1e-4 {
                // Moving along +t_f reduces theta from 180 deg toward 160 deg (off the backstop axis).
                scale(t_f, 1.0 / norm(t_f))
            } else {
                // World-consistent tangent vector (same sign for +u and -u) so two dead-opposite ships
                // fold off the 180-deg line together instead of rotating as a rigid dumbbell, with a
                // small Z tilt whose sign differs between X- and Y-axes so a flat 4-ship square folds into 3D.
                let z_tilt = if u_me[0].abs() >= u_me[1].abs() { 0.35 } else { -0.35 };
                let ref_axis = if u_me[1].abs() < 0.9 { [0.0, 1.0, z_tilt] } else { [1.0, 0.0, z_tilt] };
                let proj = sub(ref_axis, scale(u_me, dot(ref_axis, u_me)));
                normalize(proj).unwrap_or([0.0, 0.0, 1.0])
            };
            net = add(net, scale(off, weight));
        }
    }
    let mag = norm(net);
    if mag < SPACE_DEADBAND {
        return None;
    }
    Some((scale(net, 1.0 / mag), mag.min(1.0)))
}

/// Evenly from 0 to 1 (xorshift64*).
pub(crate) fn rolls(dice: &mut u64) -> f64 {
    *dice ^= *dice >> 12;
    *dice ^= *dice << 25;
    *dice ^= *dice >> 27;
    (dice.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::flight::{Held, Keys, Moving};
    use crate::strategy::Strategy;

    /// A ship that turns fully round in 4.5 s.
    pub(crate) const SHIP: Flyer =
        Flyer { leap_mps: 7_000.0, engine_mps: 78.0, tau_s: 4.6, drag_aside: 1.5, turns_rad_s: 1.6, turn_lag_s: 2.3 };
    /// From one look to the next, and from a look until its order counts.
    pub(crate) const LOOK_S: f64 = 0.25;
    const COUNTS_AFTER_S: f64 = 0.2;
    pub(crate) const LOOK: SteerLook<'static> = SteerLook {
        to_target: [10_000.0, 0.0, 0.0],
        velocity: [0.0; 3],
        target_velocity: [0.0; 3],
        target_course: [0.0; 3],
        target_tau_s: 4.0,
        their_fire: None,
        nose: [0.0, 1.0, 0.0],
        charge_mj: 10.0,
        leaping: false,
        side: [0.0, 0.0, 1.0],
        friends: &[],
        incoming: &[],
    };

    /// The order of a strategy's rule, such as `keep 2 km, circle`.
    fn order(text: &str) -> Order {
        Strategy::parse("test", &format!("otherwise: {text}")).unwrap().rules[0].order
    }

    /// Flies for two minutes from `at` by flight keys and Leaps, with four looks a second whose orders count a little later.
    /// Gives the least and the greatest distance and turn of the line in degrees a second after the first 20 s, the share of the
    /// time that the ship Leaps, and after how many seconds it first crosses the line at 1 km/s.
    pub(crate) fn flies(
        ship: Flyer,
        at: Vec3,
        target: impl Fn(f64) -> Vec3,
        mut order: impl FnMut(f64, &SteerLook) -> SteerOrder,
    ) -> ([f64; 2], [f64; 2], f64, f64) {
        let mut moving = Moving { at, velocity: [0.0; 3], nose: [1.0, 0.0, 0.0], up: crate::flight::UP, turns: [0.0; 2] };
        let (mut held, mut target_at) = (Held { engines: true, ..Held::default() }, [0.0; 3]);
        let (mut distances, mut turns, mut leapt) = ([f64::INFINITY, 0.0], [f64::INFINITY, 0.0], 0);
        let mut off_s = f64::INFINITY;
        for look in 0..480 {
            let target_velocity = target(LOOK_S * f64::from(look));
            let then = ship.flies(&moving, &held, COUNTS_AFTER_S);
            let to_target = sub(add(target_at, scale(target_velocity, COUNTS_AFTER_S)), then.at);
            let (velocity, nose, leaping) = (then.velocity, then.nose, held.leap);
            let look_s = LOOK_S * f64::from(look) + COUNTS_AFTER_S;
            let seen = SteerLook { to_target, velocity, target_velocity, target_course: target_velocity, nose, leaping, ..LOOK };
            let order = order(look_s, &seen);
            let keys = order.heading.map_or(Keys::default(), |heading| ship.keys(&then, heading, order.turns, order.leap, LOOK_S));
            held = Held { keys, leap: order.leap, engines: order.engines, strafe: order.strafe };
            moving = ship.flies(&then, &held, LOOK_S - COUNTS_AFTER_S);
            target_at = add(target_at, scale(target_velocity, LOOK_S));
            let (to_target, moves) = (sub(target_at, moving.at), sub(moving.velocity, target_velocity));
            let distance_m = norm(to_target);
            if norm(cross(to_target, moving.velocity)) > 1_000.0 * distance_m {
                off_s = off_s.min(LOOK_S * f64::from(look + 1));
            }
            if look >= 80 {
                let turns_deg_s = (norm(cross(to_target, moves)) / distance_m.powi(2)).to_degrees();
                for (range, now) in [(&mut distances, distance_m), (&mut turns, turns_deg_s)] {
                    *range = [range[0].min(now), range[1].max(now)];
                }
                leapt += usize::from(held.leap);
            }
        }
        (distances, turns, leapt as f64 / 400.0, off_s)
    }

    /// Flies by `text` from `at`, as [`flies`] does.
    fn flies_by(text: &str, at: Vec3, target_velocity: Vec3, seed: u64) -> ([f64; 2], [f64; 2], f64, f64) {
        let (mut steer, order) = (Steer::new(SHIP, 2.0, 0.0, LOOK_S, seed), order(text));
        flies(SHIP, at, |_| target_velocity, |time_s, look| steer.order(time_s, &order, look))
    }

    #[test]
    fn a_ship_that_jumps_keeps_its_distance_and_goes_round() {
        // From 3 km it flies out to where its Leaps hold it.
        for (keeps_m, least_m, most_m) in [(3_000.0, 5_500.0, 8_000.0), (10_000.0, 10_000.0, 13_500.0), (40_000.0, 40_000.0, 42_000.0)] {
            for target_velocity in [[0.0; 3], [0.0, 60.0, 0.0]] {
                let text = format!("keep {} km, jump 0.25 s every 1 s", keeps_m / 1_000.0);
                let (distances, turns, leapt, _) = flies_by(&text, [-keeps_m, 0.0, 0.0], target_velocity, 1);
                let flown = format!("{text}, {target_velocity:?}: {distances:.0?} m, {turns:.1?} degrees a second, {leapt:.2}");
                assert!(distances[0] > least_m && distances[1] < most_m, "{flown}");
                assert!(turns[0] > 1.5 && (0.15..0.35).contains(&leapt), "{flown}");
            }
        }
        // One that holds goes round and out, Leap by Leap.
        let (distances, turns, leapt, _) = flies_by("hold, jump 0.25 s every 1 s", [-3_000.0, 0.0, 0.0], [0.0; 3], 1);
        assert!(distances[0] > 8_000.0 && distances[1] > 30_000.0 && turns[0] > 1.5 && leapt > 0.15, "{distances:.0?} {turns:.1?}");
    }

    #[test]
    fn jumps_come_about_every_second_never_quite_on_the_beat_and_need_their_charge() {
        // The nose points square to the line, where the Leaps go.
        let starts = |for_s: f64, charge_mj: f64| {
            let (mut steer, order) = (Steer::new(SHIP, 2.0, 5.0, LOOK_S, 7), order(&format!("keep 10 km, jump {for_s} s every 1 s")));
            let leaps: Vec<bool> =
                (0..200).map(|look| steer.order(LOOK_S * f64::from(look), &order, &SteerLook { charge_mj, ..LOOK }).leap).collect();
            let began: Vec<usize> = (0..leaps.len()).filter(|&look| leaps[look] && (look == 0 || !leaps[look - 1])).collect();
            let lasts = leaps.iter().filter(|leap| **leap).count() as f64 / began.len().max(1) as f64;
            (began, lasts)
        };
        let (began, lasts) = starts(0.25, 10.0);
        let gaps: Vec<usize> = began.windows(2).map(|two| two[1] - two[0]).collect();
        assert!(gaps.iter().all(|gap| (3..=5).contains(gap)) && gaps.iter().any(|gap| *gap != gaps[0]), "{gaps:?}");
        assert_eq!((began[0], lasts), (0, 1.0));
        assert_eq!(starts(0.5, 10.0).1, 2.0);
        // It keeps 5 MJ, and a quarter of a second of a Leap draws 0.5.
        assert!(starts(0.25, 5.4).0.is_empty() && !starts(0.25, 5.6).0.is_empty());
        // One 9 km too far Leaps straight back, once its nose is there.
        let (mut steer, order) = (Steer::new(SHIP, 2.0, 0.0, LOOK_S, 7), order("keep 10 km, jump 0.25 s every 1 s"));
        let far = SteerLook { to_target: [19_000.0, 0.0, 0.0], nose: [1.0, 0.0, 0.0], ..LOOK };
        let back = steer.order(0.0, &order, &far);
        assert!(back.leap && back.engines && back.heading == Some([1.0, 0.0, 0.0]), "{back:?}");
        assert!(!steer.order(0.0, &order, &SteerLook { nose: [0.0, 1.0, 0.0], ..far }).leap);
    }

    #[test]
    fn a_jump_goes_away_from_the_side_to_which_the_other_ship_crosses() {
        let order = order("keep 10 km, jump 0.25 s every 1 s");
        let side = |crosses_mps: f64| {
            let across = [0.0, 0.0, crosses_mps];
            let look = SteerLook { to_target: [10_000.0, 0.0, 0.0], nose: [0.0, 0.0, 1.0], target_velocity: across, target_course: across, charge_mj: 10.0, ..LOOK };
            let wants = Steer::new(SHIP, 2.0, 0.0, LOOK_S, 7).order(0.0, &order, &look);
            wants.heading.expect("a jump")[2].signum()
        };
        // To the side of the nose, unless the other ship goes there faster than 100 m/s.
        assert_eq!([0.0, 80.0, 300.0, -300.0].map(side), [1.0, 1.0, -1.0, 1.0]);
    }

    #[test]
    fn a_strafe_pushes_square_to_the_line_to_the_side_of_the_dodge_and_turns_about_at_the_beat() {
        let mut dodges = Dodges::new(1.0, 3, false);
        let strafes = order("keep 10 km, strafe every 2 s");
        let pushes: Vec<Vec3> = (0..40).map(|look| dodges.steer(LOOK_S * f64::from(look), LOOK_S, [7_000.0, 4.6], true, &strafes, &LOOK).strafe).collect();
        // Square to the line, at 0.4 of the engines, and to the other side after 1.5 to 2.5 s.
        assert!(pushes.iter().all(|push| (norm(*push) - 0.4).abs() < 1e-12 && push[0] == 0.0), "{pushes:?}");
        let turns: Vec<usize> = (1..pushes.len()).filter(|&look| pushes[look] != pushes[look - 1]).collect();
        let gaps: Vec<usize> = turns.windows(2).map(|two| two[1] - two[0]).collect();
        assert!(turns.len() >= 3 && gaps.iter().all(|gap| (6..=10).contains(gap)), "{turns:?}");
        // Nothing else strafes.
        let weaves = order("keep 10 km, weave 20 degrees every 2 s");
        assert_eq!(dodges.steer(0.0, LOOK_S, [7_000.0, 4.6], true, &weaves, &LOOK).strafe, [0.0; 3]);
    }

    #[test]
    fn a_ship_coasts_by_the_times_ahead_as_far_as_its_speed_falls_off() {
        assert!(AHEAD_S.iter().all(|t| (4.0 * t).fract() == 0.0), "{AHEAD_S:?}");
        for tau_s in [0.5, 4.6, 30.0] {
            let exact = AHEAD_S.map(|t| tau_s * (1.0 - (-t / tau_s).exp()));
            assert!(coasts(tau_s).iter().zip(exact).all(|(by_powers, exact)| (by_powers - exact).abs() < 1e-9), "{tau_s}");
        }
    }

    #[test]
    fn the_order_tells_when_the_ship_goes_at_the_other_one_without_new_orders() {
        let goes_at = |text: &str, distance_m: f64| {
            let look = SteerLook { to_target: [distance_m, 0.0, 0.0], ..LOOK };
            let wants = Dodges::new(1.0, 3, true).steer(0.0, LOOK_S, [7_000.0, 4.6], false, &order(text), &look);
            (wants.goes_at, wants.heading.map(|heading| heading.map(f64::round)))
        };
        // Along the line, and at a `close to` that has come near enough, where it has no heading.
        assert_eq!(goes_at("close to 3 km", 20_000.0), (true, Some([1.0, 0.0, 0.0])));
        assert_eq!(goes_at("keep 10 km", 20_000.0), (true, Some([1.0, 0.0, 0.0])));
        assert_eq!(goes_at("close to 3 km", 3_000.0), (true, None));
        // Off the line, away from it or standing.
        assert!(!goes_at("close to 3 km, weave 20 degrees every 3 s", 20_000.0).0);
        assert!(!goes_at("open to 30 km", 10_000.0).0);
        assert!(!goes_at("keep 10 km", 10_000.0).0);
        assert!(!goes_at("hold", 10_000.0).0);
        assert!(!goes_at("close to 3 km, weave 20 degrees every 3 s", 3_000.0).0);
    }

    #[test]
    fn a_ship_closes_in_weaving_and_then_goes_sideways_on_its_engines() {
        let text = "close to 3 km, weave 20 degrees every 3 s";
        let (distances, _, leapt, off_s) = flies_by(text, [-40_000.0, 0.0, 0.0], [0.0; 3], 1);
        assert!(distances[0] > 1_500.0 && distances[1] < 8_000.0 && leapt < 0.01 && off_s < 5.0, "{distances:.0?} {leapt} {off_s}");
        // It turns from one side of the line to the other at the beat, 20 degrees each way.
        let (mut steer, order) = (Steer::new(SHIP, 2.0, 0.0, LOOK_S, 3), order(text));
        let far = SteerLook { to_target: [20_000.0, 0.0, 0.0], nose: [1.0, 0.0, 0.0], ..LOOK };
        let headings: Vec<Vec3> = [0.0, 4.0].map(|time_s| steer.order(time_s, &order, &far).heading.unwrap()).into();
        let offs = headings.iter().map(|heading| heading[2].atan2(heading[0]).to_degrees().round()).collect::<Vec<_>>();
        assert!(offs[0] == -offs[1] && offs[0].abs() == 20.0, "{offs:?}");
        // Near enough, it goes sideways on its engines, or sideways and 20 degrees in, without a Leap.
        let near = SteerLook { to_target: [3_000.0, 0.0, 0.0], ..LOOK };
        let order = steer.order(8.0, &order, &near);
        assert!(order.engines && !order.leap && order.heading.is_some_and(|heading| heading[0] >= 0.0 && heading[0] < 0.4), "{order:?}");
    }

    #[test]
    fn the_circle_of_an_order_is_the_circle_of_its_distance() {
        let mut steer = Steer::new(SHIP, 2.0, 1.0, LOOK_S, 5);
        let look = SteerLook { velocity: [0.0, 3_000.0, 0.0], ..LOOK };
        let order = steer.order(0.0, &order("keep 2 km, circle"), &look);
        let circle = Circle { steers_for_m: 2_000.0, ship: SHIP, leap_mw: 2.0, keeps_mj: 1.0 };
        let SteerLook { to_target, velocity, target_velocity, nose, charge_mj, leaping, side, friends, .. } = look;
        let side = scale(side, steer.dodges.way);
        let alone = circle.order(&CircleLook { to_target, velocity, target_velocity, nose, charge_mj, leaping, side, friends });
        assert_eq!(order, SteerOrder { heading: Some(alone.heading), turns: alone.turns, leap: alone.leap, engines: true, ..SteerOrder::default() });
        // Without the charge for a Leap it keeps the distance on its engines.
        let order = steer.order(0.25, &self::order("keep 2 km, circle"), &SteerLook { charge_mj: 1.4, ..look });
        assert!(!order.leap && order.engines && order.heading.is_some_and(|heading| heading[0] > 0.9), "{order:?}");
    }

    #[test]
    fn one_that_keeps_away_waits_with_its_nose_turned_away_and_one_far_off_leaps_there() {
        let mut steer = Steer::new(SHIP, 2.0, 0.0, LOOK_S, 1);
        let there = steer.order(0.0, &order("keep 10 km"), &LOOK);
        assert_eq!(there, SteerOrder { heading: Some([-1.0, 0.0, 0.0]), ..SteerOrder::default() });
        assert_eq!(steer.order(0.0, &order("hold"), &LOOK).heading, None);
        // Too near, and too far by more than the Leap goes in a quarter of a second, 875 m.
        let nose = [-1.0, 0.0, 0.0];
        let out = steer.order(0.0, &order("open to 20 km"), &SteerLook { nose, ..LOOK });
        assert!(out.leap && out.engines && out.heading.is_some_and(|heading| dot(heading, nose) > 0.9999), "{out:?}");
        let short = steer.order(0.0, &order("keep 9.5 km"), &SteerLook { nose: [1.0, 0.0, 0.0], ..LOOK });
        assert!(!short.leap && short.engines && short.heading == Some([1.0, 0.0, 0.0]), "{short:?}");
    }

    #[test]
    fn no_friend_near_gives_identical_steer_orders_across_moves() {
        // Both friends are well-spaced (~127 deg around target) and non-colliding / receding.
        let far = Friend { to_friend: [18_000.0, 10_000.0, 0.0], velocity: [0.0; 3] };
        let receding = Friend { to_friend: [16_000.0, -8_000.0, 0.0], velocity: [1_500.0, 0.0, 0.0] };
        let friends = [far, receding];
        for text in [
            "keep 2 km, circle",
            "close to 3 km, weave 20 degrees every 3 s",
            "keep 10 km, jump 0.25 s every 1 s",
            "open to 20 km",
            "keep 10 km, strafe every 2 s",
            "hold",
        ] {
            let ord = order(text);
            let (mut a, mut b) = (Steer::new(SHIP, 2.0, 0.0, LOOK_S, 7), Steer::new(SHIP, 2.0, 0.0, LOOK_S, 7));
            for step in 0..20 {
                let t = LOOK_S * f64::from(step);
                assert_eq!(a.order(t, &ord, &LOOK), b.order(t, &ord, &SteerLook { friends: &friends, ..LOOK }), "{text} @ {t}");
            }
        }
    }

    #[test]
    fn steer_keeps_clear_of_a_friend_while_closing_in_and_leaving_and_blocks_burns_into_them() {
        // Closing in toward target at +X with a stationary friend standing 2 km directly on the line: no Leap starts into them.
        let mut steer = Steer::new(SHIP, 2.0, 0.0, LOOK_S, 1);
        let ahead = Friend { to_friend: [2_000.0, 0.0, 0.0], velocity: [0.0; 3] };
        let look = SteerLook { to_target: [20_000.0, 0.0, 0.0], nose: [1.0, 0.0, 0.0], friends: &[ahead], ..LOOK };
        let ord = steer.order(0.0, &order("close to 3 km"), &look);
        assert!(!ord.leap, "must not Leap through friend ahead: {ord:?}");
        assert!(ord.heading.is_some_and(|h| dot(h, [1.0, 0.0, 0.0]) < 0.8), "must steer clear of friend: {ord:?}");
        // Leaving (-X) with a friend 1.1 km directly behind us (along -X): neither Leap nor engine burn starts into them.
        let behind = Friend { to_friend: [-1_100.0, 0.0, 0.0], velocity: [0.0; 3] };
        let leave_look = SteerLook { to_target: [5_000.0, 0.0, 0.0], nose: [-1.0, 0.0, 0.0], friends: &[behind], ..LOOK };
        let leave_ord = steer.order(0.25, &order("open to 20 km"), &leave_look);
        assert!(!leave_ord.leap && !leave_ord.engines, "must not Leap or burn into friend behind: {leave_ord:?}");

        // Simulated run: ship closing in and ship leaving past a passive friend crossing/standing on the line stay > 1 km apart.
        for (moves, start, friend_at, friend_vel) in [
            ("close to 3 km, weave 20 degrees every 3 s", [-20_000.0, 0.0, 0.0], [-10_000.0, 0.0, 0.0], [0.0; 3]),
            ("open to 20 km", [-4_000.0, 0.0, 0.0], [-10_000.0, 0.0, 0.0], [0.0; 3]),
            ("keep 2 km, circle", [4_000.0, 0.0, 0.0], [4_000.0, 12_000.0, 0.0], [0.0, -2_000.0, 0.0]),
        ] {
            let mut steer = Steer::new(SHIP, 2.0, 0.0, LOOK_S, 3);
            let ord = order(moves);
            let mut ship = Moving { at: start, velocity: [0.0; 3], nose: [1.0, 0.0, 0.0], up: crate::flight::UP, turns: [0.0; 2] };
            let mut held = Held::default();
            let mut f_at = friend_at;
            let mut nearest_m = f64::INFINITY;
            // Stale 0.5 s friend reading + finite-difference velocity.
            let mut samples: Vec<(f64, Vec3)> = Vec::new();
            for look in 0..240 {
                let now_s = LOOK_S * f64::from(look);
                if look % 2 == 0 {
                    samples.push((now_s, f_at));
                    if samples.len() > 2 {
                        samples.remove(0);
                    }
                }
                let then = SHIP.flies(&ship, &held, COUNTS_AFTER_S);
                let order_s = now_s + COUNTS_AFTER_S;
                let (t1, p1) = *samples.last().unwrap();
                let vel = if samples.len() >= 2 {
                    scale(sub(p1, samples[0].1), 1.0 / (t1 - samples[0].0).max(1e-6))
                } else {
                    [0.0; 3]
                };
                let pred_f = add(p1, scale(vel, order_s - t1));
                let friend = Friend { to_friend: sub(pred_f, then.at), velocity: vel };
                let seen = SteerLook {
                    to_target: scale(then.at, -1.0),
                    velocity: then.velocity,
                    nose: then.nose,
                    leaping: held.leap,
                    friends: std::slice::from_ref(&friend),
                    ..LOOK
                };
                let wanted = steer.order(order_s, &ord, &seen);
                let keys = wanted.heading.map_or(Keys::default(), |h| SHIP.keys(&then, h, wanted.turns, wanted.leap, LOOK_S));
                held = Held { keys, leap: wanted.leap, engines: wanted.engines, strafe: wanted.strafe };
                let prev_gap = sub(f_at, ship.at);
                ship = SHIP.flies(&then, &held, LOOK_S - COUNTS_AFTER_S);
                f_at = add(f_at, scale(friend_vel, LOOK_S));
                let next_gap = sub(f_at, ship.at);
                let step = sub(next_gap, prev_gap);
                let u = (-dot(prev_gap, step) / dot(step, step).max(1e-9)).clamp(0.0, 1.0);
                nearest_m = nearest_m.min(norm(add(prev_gap, scale(step, u))));
            }
            assert!(nearest_m > 1_000.0, "{moves}: came {nearest_m:.0} m from passive friend");
        }
    }

    #[test]
    fn reactive_slug_evade_turns_before_leaping_ignores_off_line_and_respects_cap_and_drag() {
        let mut steer = Steer::new(SHIP, 2.0, 5.0, LOOK_S, 1);
        let ord = order("keep 30 km");
        // Direct incoming slug from +X moving -X at 10 km/s, 3.0 s to impact, 86.5 m tolerance.
        let direct = IncomingSlug {
            to_slug: [30_000.0, 0.0, 0.0],
            velocity: [-10_000.0, 0.0, 0.0],
            left_s: 3.5,
            tolerance_m: 86.5,
        };
        // 1. Nose pointed along the slug line (+X): must turn perpendicular WITHOUT Leaping yet (dot <= 0.70).
        let on_line = SteerLook {
            to_target: [30_000.0, 0.0, 0.0],
            nose: [1.0, 0.0, 0.0],
            charge_mj: 20.0,
            incoming: &[direct],
            ..LOOK
        };
        let turn_first = steer.order(0.0, &ord, &on_line);
        assert!(turn_first.evading && turn_first.engines && !turn_first.leap, "{turn_first:?}");
        assert!(dot(turn_first.heading.unwrap(), [1.0, 0.0, 0.0]).abs() < 1e-6, "evade heading must be perp: {turn_first:?}");

        // 2. Nose already turned off the slug line (toward +Y, dot > 0.70): Leaps immediately perpendicular.
        let turned = SteerLook { nose: [0.2, 0.98, 0.0], ..on_line };
        let jink = steer.order(0.25, &ord, &turned);
        assert!(jink.evading && jink.leap && jink.engines, "{jink:?}");
        assert!(jink.heading.unwrap()[1] > 0.99, "{jink:?}");

        // 3. Low capacitor (<= keeps_mj + leap_mw * step_s = 5.5 MJ): does not trigger evade.
        let low_cap = SteerLook { charge_mj: 5.4, ..turned };
        assert!(!steer.order(0.5, &ord, &low_cap).evading);

        // 4. Slug aimed 1 km off our path (e.g. at an ally): ship does nothing and keeps normal heading.
        let off_line = IncomingSlug { to_slug: [30_000.0, 1_000.0, 0.0], ..direct };
        let safe = steer.order(0.75, &ord, &SteerLook { incoming: &[off_line], ..turned });
        assert!(!safe.evading && !safe.leap, "{safe:?}");

        // 5. Ship already coasting sideways fast enough (accounting for exponential tau_s drag) to clear threat_m: no evade.
        let already_clearing = SteerLook { velocity: [0.0, 500.0, 0.0], ..turned };
        assert!(!steer.order(1.0, &ord, &already_clearing).evading);

        // 6. Ship moving straight away at Leap speed (-5 km/s, tau_s = 4.6) vs dead-center slug at
        // [20 km, 0, 0] moving [-10 km/s, 0, 0] (left_s = 4.5): Newton CPA must detect the 0 m hit.
        let leap_away = SteerLook {
            velocity: [-5_000.0, 0.0, 0.0],
            incoming: &[IncomingSlug {
                to_slug: [20_000.0, 0.0, 0.0],
                velocity: [-10_000.0, 0.0, 0.0],
                left_s: 4.5,
                tolerance_m: 86.5,
            }],
            ..turned
        };
        let leap_evade = steer.order(1.25, &ord, &leap_away);
        assert!(leap_evade.evading && leap_evade.leap, "Leap-speed Newton CPA must catch hit: {leap_evade:?}");

        // 7. Nose already Leap-ready perpendicular (+Y) with small -30 m (< tol_m = 86.5 m) lateral
        // miss offset: must keep +Y and Leap immediately instead of flipping 180 deg to -Y.
        let slight_offset = SteerLook {
            nose: [0.0, 1.0, 0.0],
            incoming: &[IncomingSlug {
                to_slug: [30_000.0, 30.0, 0.0],
                ..direct
            }],
            ..on_line
        };
        let keep_nose = steer.order(1.5, &ord, &slight_offset);
        assert!(keep_nose.evading && keep_nose.leap, "must Leap immediately without 180-deg flip: {keep_nose:?}");
        assert!(keep_nose.heading.unwrap()[1] > 0.99, "{keep_nose:?}");
    }

    #[test]
    fn angular_spacing_preserves_jump_heading_between_beats_and_leaves_hold_stationary() {
        let mut steer_alone = Steer::new(SHIP, 2.0, 0.0, LOOK_S, 7);
        let mut steer_friend = Steer::new(SHIP, 2.0, 0.0, LOOK_S, 7);
        let jump_ord = order("keep 10 km, jump 0.25 s every 1 s");
        // Antipodal friend at 15 km inside 45 km slug reach.
        let opp = Friend { to_friend: [15_000.0, 0.0, 0.0], velocity: [0.0; 3] };
        let look_alone = SteerLook { to_target: [10_000.0, 0.0, 0.0], nose: [0.0, 1.0, 0.0], charge_mj: 20.0, ..LOOK };
        let look_opp = SteerLook { friends: &[opp], ..look_alone };
        // Between jump beats (e.g. step 2 = 0.5 s), How::Jump must keep its exact pre-aimed aside heading.
        for step in 0..8 {
            let t = LOOK_S * f64::from(step);
            assert_eq!(
                steer_alone.order(t, &jump_ord, &look_alone),
                steer_friend.order(t, &jump_ord, &look_opp),
                "How::Jump must not be overwritten by angular spacing at t={t}"
            );
        }
        // Go::Hold stays stationary even with an antipodal friend in view.
        let hold_ord = order("hold");
        let hold_out = steer_friend.order(2.0, &hold_ord, &look_opp);
        assert!(!hold_out.engines && !hold_out.leap && hold_out.heading.is_none(), "{hold_out:?}");
    }

    #[test]
    fn reactive_slug_evade_yields_to_avoid_friends_collision_safety() {
        let mut steer = Steer::new(SHIP, 2.0, 0.0, LOOK_S, 1);
        let ord = order("keep 30 km");
        let direct = IncomingSlug {
            to_slug: [30_000.0, 0.0, 0.0],
            velocity: [-10_000.0, 0.0, 0.0],
            left_s: 3.5,
            tolerance_m: 86.5,
        };
        // Friend sits 1.2 km directly along our evade Leap direction (+Y).
        let blocking_friend = Friend { to_friend: [0.0, 1_200.0, 0.0], velocity: [0.0; 3] };
        let look = SteerLook {
            to_target: [30_000.0, 0.0, 0.0],
            nose: [0.0, 1.0, 0.0],
            charge_mj: 20.0,
            friends: &[blocking_friend],
            incoming: &[direct],
            ..LOOK
        };
        let out = steer.order(0.0, &ord, &look);
        assert!(!out.leap, "must never Leap into a friend even while evading a slug: {out:?}");
    }

    /// Simulates `n` friendly ships in 3D holding around a stationary target at the origin, returning
    /// their final unit radial directions from the target.
    fn simulate_3d_spacing(starts: &[Vec3], moves_text: &str, steps: usize) -> Vec<Vec3> {
        let ord = order(moves_text);
        let mut steers: Vec<Steer> = (0..starts.len())
            .map(|i| Steer::new(SHIP, 2.0, 0.0, LOOK_S, (i as u64) + 1))
            .collect();
        let mut ships: Vec<(Moving, Held)> = starts
            .iter()
            .map(|&at| {
                let nose = normalize(scale(at, 1.0)).unwrap_or([1.0, 0.0, 0.0]);
                (Moving { at, velocity: [0.0; 3], nose, up: crate::flight::UP, turns: [0.0; 2] }, Held::default())
            })
            .collect();
        for step in 0..steps {
            let t = LOOK_S * step as f64;
            let snap: Vec<Moving> = ships.iter().map(|(m, h)| SHIP.flies(m, h, COUNTS_AFTER_S)).collect();
            for i in 0..ships.len() {
                let then = snap[i];
                let friends: Vec<Friend> = (0..ships.len())
                    .filter(|&j| j != i)
                    .map(|j| Friend { to_friend: sub(snap[j].at, then.at), velocity: snap[j].velocity })
                    .collect();
                let side = normalize(cross(then.at, [0.0, 0.0, 1.0])).unwrap_or([0.0, 1.0, 0.0]);
                let seen = SteerLook {
                    to_target: scale(then.at, -1.0),
                    velocity: then.velocity,
                    nose: then.nose,
                    charge_mj: 50.0,
                    leaping: ships[i].1.leap,
                    side,
                    friends: &friends,
                    ..LOOK
                };
                let wanted = steers[i].order(t + COUNTS_AFTER_S, &ord, &seen);
                let keys = wanted.heading.map_or(Keys::default(), |h| SHIP.keys(&then, h, wanted.turns, wanted.leap, LOOK_S));
                ships[i].1 = Held { keys, leap: wanted.leap, engines: wanted.engines, strafe: wanted.strafe };
                ships[i].0 = SHIP.flies(&then, &ships[i].1, LOOK_S - COUNTS_AFTER_S);
            }
        }
        ships.iter().map(|(m, _)| normalize(m.at).unwrap()).collect()
    }

    fn pair_angles_deg(units: &[Vec3]) -> Vec<f64> {
        let mut out = Vec::new();
        for i in 0..units.len() {
            for j in (i + 1)..units.len() {
                out.push(dot(units[i], units[j]).clamp(-1.0, 1.0).acos().to_degrees());
            }
        }
        out
    }

    #[test]
    fn angular_spacing_2_ships_avoids_antipodal_inside_45km_and_leaves_far_opposite_alone() {
        // Dead-opposite 180 deg at 15 km each (30 km apart <= 45 km slug reach): must break off antipodal by >= 15 deg.
        let units = simulate_3d_spacing(&[[15_000.0, 0.0, 0.0], [-15_000.0, 0.0, 0.0]], "keep 15 km", 360);
        let angle = pair_angles_deg(&units)[0];
        assert!(angle <= 165.0, "2 ships inside 45 km must leave antipodal cone (got {angle:.1} deg)");

        // Dead-opposite 180 deg at 30 km each (60 km apart > 46 km reach): zero antipodal drift.
        let mut steer = Steer::new(SHIP, 2.0, 0.0, LOOK_S, 1);
        let far_opp = Friend { to_friend: [60_000.0, 0.0, 0.0], velocity: [0.0; 3] };
        let look = SteerLook {
            to_target: [30_000.0, 0.0, 0.0],
            nose: [-1.0, 0.0, 0.0],
            friends: &[far_opp],
            ..LOOK
        };
        assert_eq!(steer.order(0.0, &order("keep 30 km"), &look), SteerOrder { heading: Some([-1.0, 0.0, 0.0]), ..SteerOrder::default() });
    }

    #[test]
    fn angular_spacing_3_ships_settles_toward_120_degrees_in_3d() {
        // Three ships clustered tightly on one side at 8 km radius -> spread out toward ~120 deg triangle.
        let starts = [
            [8_000.0, 0.0, 0.0],
            [7_600.0, 2_500.0, 400.0],
            [7_600.0, -2_500.0, -400.0],
        ];
        let units = simulate_3d_spacing(&starts, "keep 8 km", 800);
        let angles = pair_angles_deg(&units);
        let min_a = angles.iter().copied().fold(f64::INFINITY, f64::min);
        let max_a = angles.iter().copied().fold(0.0_f64, f64::max);
        assert!(min_a >= 100.0 && max_a <= 145.0, "3 ships should spread toward ~120 deg: {angles:.1?}");
    }

    #[test]
    fn angular_spacing_4_ships_settles_into_3d_tetrahedron_without_antipodal_pairs() {
        // Four ships starting as a flat XY square (two exact 180 deg antipodal pairs at 16 km <= 45 km) ->
        // must fold into 3D with zero antipodal pairs and well-spaced tetrahedral angles.
        let starts = [
            [8_000.0, 0.0, 0.0],
            [-8_000.0, 0.0, 0.0],
            [0.0, 8_000.0, 0.0],
            [0.0, -8_000.0, 0.0],
        ];
        let units = simulate_3d_spacing(&starts, "keep 8 km", 900);
        let angles = pair_angles_deg(&units);
        let min_a = angles.iter().copied().fold(f64::INFINITY, f64::min);
        let max_a = angles.iter().copied().fold(0.0_f64, f64::max);
        let z_span = units.iter().map(|u| u[2]).fold(0.0_f64, f64::max) - units.iter().map(|u| u[2]).fold(0.0_f64, f64::min);
        assert!(min_a >= 85.0 && max_a <= 150.0, "4 ships should spread without antipodal pairs: {angles:.1?}");
        assert!(z_span > 0.3, "4 ships should separate into 3D (z_span={z_span:.2}): {units:.2?}");
    }
}

//! A person who hunts a ship by guns that fire slugs.
//!
//! [`Hunter::look`] takes what one look at the two ships tells, and says how the hunter steers until the next one and whether a
//! slug leaves now. It is made for four looks a second. It goes by what a person can do: they answer what they saw a moment ago,
//! give one order at a time, and shoot once their turret has come round. The caller flies the ship and its slugs, and picks the
//! [`Tactic`] at every look, so that a hunter can back off while the guns load.

use crate::lead::Course;
use crate::shapes::{Vec3, add, cross, dot, norm, normalize, scale, sub};
use std::collections::VecDeque;
use std::f64::consts::{FRAC_PI_2, PI};

/// The time from one look to the next.
const LOOK_S: f64 = 0.25;
/// A pilot takes the other ship to keep its present course for so long, about what it takes to turn round. A course is what its
/// drive did in the last second or so, or every short Leap would count as one.
const TURNS_ROUND_S: f64 = 4.5;
const COURSE_S: f64 = 1.0;
/// When a pilot who closes in looks how near they will be, so as not to fly past one who runs.
const AHEAD_S: [f64; 5] = [0.75, 1.5, 2.5, 3.5, TURNS_ROUND_S];
/// A ship so near to where it wants to be corrects nothing.
const NEAR_ENOUGH_M: f64 = 200.0;
/// One that jumps aside corrects its distance with its jumps if it is off by less than this.
const JUMPS_WITHIN_M: f64 = 8_000.0;
/// A Leap goes on as long as the nose is so near the heading, 35 degrees, and starts there. A pilot whose target circles them
/// would else turn after a heading that turns away, and never Leap.
const LEAPS_WITHIN: f64 = 0.61;
/// A new heading is a new order if it is off by more than 5 degrees, or during a Leap by as much as ends one.
const SAME_HEADING: f64 = 0.09;

/// What the hunter's ship can do.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HunterShip {
    /// The speed that its Leaps reach in the end, and the charge that they draw each second.
    pub leap_mps: f64,
    pub leap_mw: f64,
    /// The time in which it loses 63% of its speed when nothing drives it.
    pub tau_s: f64,
    /// How far its slugs fly, how fast they leave the gun, and the charge that a shot takes.
    pub reach_m: f64,
    pub slug_mps: f64,
    pub shot_mj: f64,
}

/// What a person can do.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Person {
    /// How long they take to answer what they see, and the least time between two orders. To let go of a Leap is no order.
    pub reacts_s: f64,
    pub orders_every_s: f64,
    /// How fast their turret turns, in radians a second, and how near it has to come before they shoot.
    pub turret_rad_s: f64,
    pub shoots_within: f64,
    /// By how many radians a shot is off at most.
    pub misses_by: f64,
}

/// How far from the target the hunter wants to be, in metres.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Range {
    /// Wherever it is.
    Any,
    Within(f64),
    Beyond(f64),
    At(f64),
}

/// Changes of course against slugs. They are blind, as nothing shows that the target fires, and never quite regular.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Dodge {
    /// Turns from so many radians on one side of the course to as many on the other.
    Weave { by: f64, every_s: f64 },
    /// Leaps sideways for so long.
    Jump { for_s: f64, every_s: f64 },
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tactic {
    pub range: Range,
    pub dodge: Option<Dodge>,
}

/// What a look at the two ships tells.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HunterLook {
    pub time_s: f64,
    /// The way from the hunter to the target.
    pub to_target: Vec3,
    pub velocity: Vec3,
    pub target_velocity: Vec3,
    /// Where the hunter's nose points.
    pub nose: Vec3,
    pub charge_mj: f64,
    pub leaping: bool,
    /// How long until a gun is loaded and cool, 0 if one is.
    pub ready_in_s: f64,
}

/// What to do until the next look.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct HunterOrder {
    /// Where the nose has to point, if it has to turn.
    pub heading: Option<Vec3>,
    pub leap: bool,
    /// Whether the engines run at full.
    pub engines: bool,
    /// Which way a slug leaves now. The ship's own speed comes on top of the slug's.
    pub shot: Option<Vec3>,
}

/// A hunter in one fight: what they can do, and what they remember.
#[derive(Debug, Clone)]
pub struct Hunter {
    pub ship: HunterShip,
    pub person: Person,
    /// In what time the target loses 63% of its speed when nothing drives it. By this they judge where it will be.
    pub target_tau_s: f64,
    /// Which way across the line to the target they turn first.
    pub side: Vec3,
    way: f64,
    turns_at: f64,
    jumps_until: f64,
    /// When they last looked, how the target moved then, and its course.
    looked: Option<(f64, Vec3)>,
    course: Vec3,
    /// Where the turret points.
    gun: Option<Vec3>,
    /// What they wanted at the last looks, and the order that they gave last.
    wants: VecDeque<(f64, HunterOrder)>,
    told: HunterOrder,
    orders_at: f64,
    dice: u64,
}

impl Hunter {
    /// A hunter whose turret points at the target when they first look. Equal seeds give equal fights.
    pub fn new(ship: HunterShip, person: Person, target_tau_s: f64, side: Vec3, seed: u64) -> Self {
        Self {
            ship,
            person,
            target_tau_s,
            side,
            way: -1.0,
            turns_at: 0.0,
            jumps_until: f64::NEG_INFINITY,
            looked: None,
            course: [0.0; 3],
            gun: None,
            wants: VecDeque::new(),
            told: HunterOrder::default(),
            orders_at: 0.0,
            dice: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1,
        }
    }

    /// What the hunter does until the next look.
    pub fn look(&mut self, tactic: &Tactic, look: &HunterLook) -> HunterOrder {
        let line = normalize(look.to_target).unwrap_or([1.0, 0.0, 0.0]);
        let (before_s, before) =
            self.looked.replace((look.time_s, look.target_velocity)).unwrap_or((look.time_s, look.target_velocity));
        let since_s = look.time_s - before_s;
        let target = if since_s > 0.0 {
            Course::seen(before, look.target_velocity, since_s, self.target_tau_s)
        } else {
            Course { velocity: look.target_velocity, drive: look.target_velocity, tau_s: self.target_tau_s }
        };
        self.course = add(self.course, scale(sub(target.drive, self.course), (since_s / COURSE_S).min(1.0)));

        // The turret follows the point that the game marks, where a slug meets a target that keeps its speed. The slug goes where
        // the target's drive takes it.
        let HunterShip { reach_m, slug_mps, shot_mj, .. } = self.ship;
        let steady = Course { drive: target.velocity, ..target };
        let marker = steady.meets(look.to_target, look.velocity, slug_mps).map_or(line, |(way, _)| way);
        let gun = turned(self.gun.unwrap_or(marker), marker, self.person.turret_rad_s * since_s);
        self.gun = Some(gun);
        let is_round = dot(gun, marker) >= self.person.shoots_within.cos();
        let reaches = |flight_s: f64| norm(look.to_target).max(flight_s * slug_mps) <= reach_m;
        let aim = target.meets(look.to_target, look.velocity, slug_mps);
        let aim =
            aim.filter(|(_, flight_s)| is_round && reaches(*flight_s) && look.charge_mj >= shot_mj).map(|(way, _)| way);

        // No slug leaves during a Leap, so they let go of it for a shot.
        let shoots = aim.is_some() && look.ready_in_s <= LOOK_S;
        let mut wants = self.steers(tactic, look, line);
        wants.leap &= !shoots;
        let told = self.orders(look.time_s, wants);
        let leap = told.leap && told.heading.is_none_or(|heading| dot(heading, look.nose) > LEAPS_WITHIN.cos());
        let shot = aim.filter(|_| look.ready_in_s <= 0.0 && !look.leaping).map(|way| self.misses(way));
        HunterOrder { leap, shot, ..told }
    }

    /// How a pilot steers who sees all at once and has a hand free for every order.
    fn steers(&mut self, tactic: &Tactic, look: &HunterLook, line: Vec3) -> HunterOrder {
        let across = |way: Vec3| sub(way, scale(line, dot(way, line)));
        let coasts = |tau_s: f64, seconds: f64| tau_s * (1.0 - (-seconds / tau_s).exp());
        let distance_m = norm(look.to_target).max(1.0);
        let [closes, goes, course] = [look.velocity, look.target_velocity, self.course].map(|way| dot(way, line));
        let (tau_s, target_tau_s) = (self.ship.tau_s, self.target_tau_s);
        // How far apart the two would come to rest if the hunter stopped their drive now, and the target a little later.
        let rests_m = distance_m - closes * tau_s + goes * target_tau_s + course * TURNS_ROUND_S;
        // How near they come before that, while the target keeps its course.
        let nears_m =
            |s: f64| distance_m - closes * coasts(tau_s, s) + course * s + (goes - course) * coasts(target_tau_s, s);
        let over_m = match tactic.range {
            Range::Any => 0.0,
            Range::Within(m) => (AHEAD_S.into_iter().map(nears_m).fold(rests_m, f64::min) - m).max(0.0),
            Range::Beyond(m) => (rests_m - m).min(0.0),
            Range::At(m) => rests_m - m,
        };

        let now_s = look.time_s;
        if let Some(Dodge::Weave { every_s, .. } | Dodge::Jump { every_s, .. }) = tactic.dodge
            && now_s >= self.turns_at
        {
            self.way = -self.way;
            self.turns_at = now_s + every_s * (0.75 + 0.5 * self.rolls());
            if let Some(Dodge::Jump { for_s, .. }) = tactic.dodge {
                self.jumps_until = now_s + for_s;
            }
        }
        let weaves = if let Some(Dodge::Weave { by, .. }) = tactic.dodge { Some(by) } else { None };
        let side =
            normalize(across(self.side)).or_else(|| normalize(cross(line, [0.0, 0.0, 1.0]))).unwrap_or([0.0, 1.0, 0.0]);
        let towards = |angle: f64, side: Vec3| Some(add(scale(line, angle.cos()), scale(side, angle.sin())));

        let may_leap = self.ship.leap_mps > 0.0 && look.charge_mj > self.ship.leap_mw * LOOK_S;
        let jumps = may_leap && matches!(tactic.dodge, Some(Dodge::Jump { .. }));
        // A Leap carries the ship its top speed times the time it is on, though most of the way comes after.
        let far = may_leap && over_m.abs() > if jumps { JUMPS_WITHIN_M } else { 0.5 * self.ship.leap_mps * LOOK_S };
        let mut order = HunterOrder::default();
        if jumps && !far {
            // To the side on which the nose is, and towards the distance that it is to keep.
            let side = normalize(across(look.nose)).unwrap_or(side);
            order.heading = towards(FRAC_PI_2 - over_m / JUMPS_WITHIN_M, side);
            order.leap = self.jumps_until > now_s + 0.5 * LOOK_S;
        } else if far || over_m.abs() > NEAR_ENOUGH_M {
            let aside = self.way * weaves.unwrap_or(0.0);
            order = HunterOrder {
                heading: towards(if over_m > 0.0 { aside } else { PI + aside }, side),
                leap: far,
                engines: true,
                shot: None,
            };
        } else if let Some(by) = weaves {
            // Sideways on its engines.
            order.heading = towards(FRAC_PI_2 - if self.way < 0.0 { by } else { 0.0 }, side);
            order.engines = true;
        } else if matches!(tactic.range, Range::At(_) | Range::Beyond(_)) {
            // One that keeps away waits with its nose turned away, as its guns turn by themselves.
            order.heading = Some(scale(line, -1.0));
        }
        order
    }

    /// Holds back what the pilot `wants` until they have taken it in and have a hand free.
    fn orders(&mut self, now_s: f64, wants: HunterOrder) -> HunterOrder {
        self.wants.push_back((now_s, wants));
        let seen_s = now_s - self.person.reacts_s + 1e-6;
        while self.wants.get(1).is_some_and(|(at, _)| *at <= seen_s) {
            self.wants.pop_front();
        }
        let want = self.wants.front().filter(|(at, _)| *at <= seen_s).map_or(HunterOrder::default(), |(_, want)| *want);
        let turns = match (want.heading, self.told.heading) {
            (Some(new), Some(old)) => dot(new, old) < if self.told.leap { LEAPS_WITHIN } else { SAME_HEADING }.cos(),
            (new, old) => new.is_some() != old.is_some(),
        };
        if (turns || want.leap && !self.told.leap || want.engines != self.told.engines) && now_s >= self.orders_at {
            self.told = want;
            self.orders_at = now_s + self.person.orders_every_s;
        }
        self.told.leap &= want.leap;
        self.told
    }

    /// A shot that is off by as much as the person misses, to any side.
    fn misses(&mut self, way: Vec3) -> Vec3 {
        let (by, turn) = (self.person.misses_by * self.rolls().sqrt(), 2.0 * PI * self.rolls());
        let up = normalize(cross(way, [0.0, 0.0, 1.0])).unwrap_or([1.0, 0.0, 0.0]);
        let off = add(scale(up, turn.cos()), scale(cross(way, up), turn.sin()));
        normalize(add(way, scale(off, by.tan()))).unwrap_or(way)
    }

    /// Evenly from 0 to 1 (xorshift64*).
    fn rolls(&mut self) -> f64 {
        self.dice ^= self.dice >> 12;
        self.dice ^= self.dice << 25;
        self.dice ^= self.dice >> 27;
        (self.dice.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// `way` turned towards `to` by at most `most` radians. Both are unit vectors.
fn turned(way: Vec3, to: Vec3, most: f64) -> Vec3 {
    let axis = cross(way, to);
    let off = norm(axis).atan2(dot(way, to));
    if off <= most {
        return to;
    }
    let aside = normalize(cross(axis, way)).or_else(|| normalize(cross(way, [0.0, 0.0, 1.0]))).unwrap_or([1.0, 0.0, 0.0]);
    add(scale(way, most.cos()), scale(aside, most.sin()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::circle::{Circle, CircleLook};
    use crate::flight::{Flyer, Held, Keys, Moving};

    const SHIP: HunterShip =
        HunterShip { leap_mps: 7_100.0, leap_mw: 2.0, tau_s: 3.0, reach_m: 45_000.0, slug_mps: 8_000.0, shot_mj: 30.0 };
    const OURS: Flyer =
        Flyer { leap_mps: 7_000.0, engine_mps: 78.0, tau_s: 4.6, drag_aside: 1.5, turns_rad_s: 1.6, turn_lag_s: 2.3 };
    const THEIRS: Flyer = Flyer { leap_mps: 7_100.0, tau_s: 3.0, turn_lag_s: 1.5, ..OURS };
    const PERSON: Person =
        Person { reacts_s: 0.5, orders_every_s: 1.0, turret_rad_s: 0.25, shoots_within: 0.01, misses_by: 0.0 };
    const LOOK: HunterLook = HunterLook {
        time_s: 0.0,
        to_target: [30_000.0, 0.0, 0.0],
        velocity: [0.0; 3],
        target_velocity: [0.0; 3],
        nose: [1.0, 0.0, 0.0],
        charge_mj: 200.0,
        leaping: false,
        ready_in_s: 0.0,
    };
    /// Straight in, 10 degrees to one side and then to the other, and shoots from there.
    const WEAVES_IN: Tactic = Tactic { range: Range::Within(3_000.0), dodge: Some(Dodge::Weave { by: 0.17, every_s: 3.0 }) };

    /// Hunts for two minutes from 30 km a ship that goes round the hunter by `circle`, or stands still without one. Its orders
    /// count 0.2 s late. Gives the slugs that left and hit, and the distance at the end.
    fn hunts(tactic: &Tactic, person: Person, circle: Option<Circle>, seed: u64) -> (usize, usize, f64) {
        const DT: f64 = 0.0125;
        let mut hunter = Hunter::new(SHIP, person, OURS.tau_s, [0.0, 1.0, 1.0], seed);
        let still = |x: f64, nose: f64| Moving {
            at: [x, 0.0, 0.0],
            velocity: [0.0; 3],
            nose: [nose, 0.0, 0.0],
            turns: [0.0; 2],
        };
        let (mut us, mut they) = (still(30_000.0, -1.0), still(0.0, 1.0));
        let (mut our_keys, mut their_keys, mut ready_s) = (Held::default(), Held::default(), 0.0);
        let mut slugs: Vec<(Vec3, Vec3)> = Vec::new();
        let (mut left, mut hit) = (0, 0);
        for look in 0..480 {
            let time_s = f64::from(look) * LOOK_S;
            let seen = HunterLook {
                time_s,
                to_target: sub(us.at, they.at),
                velocity: they.velocity,
                target_velocity: us.velocity,
                nose: they.nose,
                leaping: their_keys.leap,
                ready_in_s: ready_s - time_s,
                ..LOOK
            };
            let order = hunter.look(tactic, &seen);
            let keys = |heading| THEIRS.keys(&they, heading, [0.0; 3], order.leap, LOOK_S);
            their_keys = Held { keys: order.heading.map_or(Keys::default(), keys), leap: order.leap, engines: order.engines };
            if let Some(way) = order.shot {
                slugs.push((they.at, add(they.velocity, scale(way, SHIP.slug_mps))));
                (left, ready_s) = (left + 1, time_s + 4.0);
            }
            let next = circle.map_or(our_keys, |circle| {
                let (then, their) = (OURS.flies(&us, &our_keys, 0.2), THEIRS.flies(&they, &their_keys, 0.2));
                let order = circle.order(&CircleLook {
                    to_target: sub(their.at, then.at),
                    velocity: then.velocity,
                    target_velocity: their.velocity,
                    nose: then.nose,
                    charge_mj: 50.0,
                    leaping: our_keys.leap,
                    side: [0.0, 0.0, 1.0],
                });
                let keys = OURS.keys(&then, order.heading, order.turns, order.leap, LOOK_S);
                Held { keys, leap: order.leap, engines: true }
            });
            for part in 0..20 {
                if part == 16 {
                    our_keys = next;
                }
                (us, they) = (OURS.flies(&us, &our_keys, DT), THEIRS.flies(&they, &their_keys, DT));
                slugs.retain_mut(|(at, velocity)| {
                    // The nearest that it comes to the ship in this step, seen from the ship.
                    let (from, moves) = (sub(*at, us.at), scale(sub(*velocity, us.velocity), DT));
                    let nearest = (-dot(from, moves) / dot(moves, moves)).clamp(0.0, 1.0);
                    let hits = norm(add(from, scale(moves, nearest))) < 50.0;
                    hit += usize::from(hits);
                    *at = add(*at, scale(*velocity, DT));
                    !hits
                });
            }
        }
        (left, hit, norm(sub(us.at, they.at)))
    }

    #[test]
    fn a_hunter_hits_a_ship_at_rest_and_hardly_one_that_circles() {
        let (left, hit, distance_m) = hunts(&WEAVES_IN, PERSON, None, 1);
        assert!(left > 20 && hit + 1 >= left && distance_m < 5_000.0, "at rest: {hit} of {left}, {distance_m:.0} m");
        // One whose shots are off by up to a degree misses from afar.
        let (left, hit, _) =
            hunts(&Tactic { range: Range::At(30_000.0), dodge: None }, Person { misses_by: 0.017, ..PERSON }, None, 1);
        assert!(left > 20 && 2 * hit < left, "badly aimed: {hit} of {left}");
        let circle = Circle { steers_for_m: 10_000.0, ship: OURS, leap_mw: 2.0, keeps_mj: 0.0 };
        let (left, hit) = (1..=4)
            .map(|seed| hunts(&WEAVES_IN, PERSON, Some(circle), seed))
            .fold((0, 0), |sum, (left, hit, _)| (sum.0 + left, sum.1 + hit));
        assert!(left < 40 && 4 * hit <= left, "circling: {hit} of {left}");
    }

    #[test]
    fn a_hunter_goes_to_the_distance_that_they_want_and_stays_there() {
        // One who has to react flies on for as long.
        let quick = Person { reacts_s: 0.0, orders_every_s: 0.0, ..PERSON };
        let jumps = Some(Dodge::Jump { for_s: 0.25, every_s: 1.0 });
        for (range, dodge, least, most) in [
            (Range::Within(3_000.0), None, 2_000.0, 3_500.0),
            (Range::Within(35_000.0), None, 29_000.0, 31_000.0),
            (Range::At(20_000.0), None, 19_000.0, 21_000.0),
            (Range::At(20_000.0), jumps, 14_000.0, 26_000.0),
            (Range::Beyond(38_000.0), None, 37_500.0, 60_000.0),
        ] {
            let (.., distance_m) = hunts(&Tactic { range, dodge }, quick, None, 1);
            assert!((least..most).contains(&distance_m), "{range:?} {dodge:?}: {distance_m:.0} m");
        }
    }

    #[test]
    fn a_hunter_answers_late_and_gives_one_order_a_second() {
        let mut hunter = Hunter::new(SHIP, PERSON, 2.0, [0.0, 1.0, 0.0], 1);
        // Orders that a person with free hands would give at every look.
        let tactic = Tactic { range: Range::Within(3_000.0), dodge: Some(Dodge::Weave { by: 0.5, every_s: 0.25 }) };
        let mut last = None;
        let mut orders = Vec::new();
        for look in 0..40 {
            let time_s = f64::from(look) * LOOK_S;
            let heading = hunter.look(&tactic, &HunterLook { time_s, ready_in_s: 9.0, ..LOOK }).heading;
            if heading != last {
                orders.push(time_s);
                last = heading;
            }
        }
        assert_eq!(orders[0], 0.5);
        assert!(orders.len() > 5 && orders.windows(2).all(|two| two[1] - two[0] >= 1.0), "{orders:?}");
    }

    #[test]
    fn a_turret_comes_round_before_a_shot_and_a_leap_waits_for_it() {
        let mut hunter = Hunter::new(SHIP, PERSON, 2.0, [0.0, 1.0, 0.0], 1);
        let stays = Tactic { range: Range::Any, dodge: None };
        assert!(hunter.look(&stays, &LOOK).shot.is_some());
        // A quarter turn takes 6.3 s.
        let shoots = |hunter: &mut Hunter, look: HunterLook| hunter.look(&stays, &look).shot.is_some();
        let aside = |look: u32| HunterLook { time_s: f64::from(look) * LOOK_S, to_target: [0.0, 30_000.0, 0.0], ..LOOK };
        let first = (1..60).find(|look| shoots(&mut hunter, aside(*look))).unwrap();
        assert_eq!(first, 25);
        for (look, shot) in [
            (LOOK, true),
            (HunterLook { leaping: true, ..LOOK }, false),
            (HunterLook { ready_in_s: 0.1, ..LOOK }, false),
            (HunterLook { charge_mj: 29.0, ..LOOK }, false),
            (HunterLook { to_target: [46_000.0, 0.0, 0.0], ..LOOK }, false),
        ] {
            assert_eq!(shoots(&mut Hunter::new(SHIP, PERSON, 2.0, [0.0, 1.0, 0.0], 1), look), shot, "{look:?}");
        }
        // On its way in the ship lets go of its Leap once a gun could shoot at the next look.
        let quick = Person { reacts_s: 0.0, ..PERSON };
        let leaps = |ready_in_s| {
            Hunter::new(SHIP, quick, 2.0, [0.0, 1.0, 0.0], 1)
                .look(&Tactic { range: Range::Within(3_000.0), dodge: None }, &HunterLook { ready_in_s, ..LOOK })
                .leap
        };
        assert!(leaps(1.0) && !leaps(0.25));
    }
}

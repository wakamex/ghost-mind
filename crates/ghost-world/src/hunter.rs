//! A person who hunts a ship by guns that fire slugs.
//!
//! [`Hunter::look`] takes what one look at the two ships tells, and says how the hunter steers until the next one and whether a
//! slug leaves now. It is made for four looks a second. It goes by what a person can do: they answer what they saw a moment ago,
//! give one order at a time, and shoot once their turret has come round. The caller flies the ship and its slugs, and picks the
//! order at every look, as the first rule of a [`crate::strategy`] that holds, so that a hunter can back off while the guns
//! load. They steer by that order as [`crate::steer::Dodges`] has it, and do not circle: no pilot has been seen to.

use crate::lead::Course;
use crate::shapes::{Vec3, add, cross, dot, norm, normalize, scale, sub};
use crate::steer::{Dodges, SteerLook};
use crate::strategy::Order;
use std::collections::VecDeque;
use std::f64::consts::PI;

/// The time from one look to the next.
const LOOK_S: f64 = 0.25;
/// A course is what the other ship's drive did in the last second or so, or every short Leap would count as one.
const COURSE_S: f64 = 1.0;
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
    /// Whether the engines run at full, and where a strafe pushes the ship, as [`crate::flight::Held`] takes them.
    pub engines: bool,
    pub strafe: Vec3,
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
    dodges: Dodges,
    /// When they last looked, how the target moved then, and its course.
    looked: Option<(f64, Vec3)>,
    course: Vec3,
    /// Where the turret points.
    gun: Option<Vec3>,
    /// What they wanted at the last looks, and the order that they gave last.
    wants: VecDeque<(f64, HunterOrder)>,
    told: HunterOrder,
    orders_at: f64,
}

impl Hunter {
    /// A hunter whose turret points at the target when they first look. Equal seeds give equal fights.
    pub fn new(ship: HunterShip, person: Person, target_tau_s: f64, side: Vec3, seed: u64) -> Self {
        Self {
            ship,
            person,
            target_tau_s,
            side,
            dodges: Dodges::new(-1.0, seed, false),
            looked: None,
            course: [0.0; 3],
            gun: None,
            wants: VecDeque::new(),
            told: HunterOrder::default(),
            orders_at: 0.0,
        }
    }

    /// What the hunter does by `order` until the next look. Its distances are in metres, as
    /// [`crate::strategy::Order::in_metres`] gives them.
    pub fn look(&mut self, order: &Order, look: &HunterLook) -> HunterOrder {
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
        let mut wants = self.steers(order, look);
        wants.leap &= !shoots;
        let told = self.orders(look.time_s, wants);
        let leap = told.leap && told.heading.is_none_or(|heading| dot(heading, look.nose) > LEAPS_WITHIN.cos());
        let shot = aim.filter(|_| look.ready_in_s <= 0.0 && !look.leaping).map(|way| self.misses(way));
        HunterOrder { leap, shot, ..told }
    }

    /// How a pilot steers who sees all at once and has a hand free for every order.
    fn steers(&mut self, order: &Order, look: &HunterLook) -> HunterOrder {
        let seen = SteerLook {
            to_target: look.to_target,
            velocity: look.velocity,
            target_velocity: look.target_velocity,
            target_course: self.course,
            target_tau_s: self.target_tau_s,
            their_fire: None,
            nose: look.nose,
            charge_mj: look.charge_mj,
            leaping: look.leaping,
            side: self.side,
            friends: &[],
            incoming: &[],
        };
        let HunterShip { leap_mps, leap_mw, tau_s, .. } = self.ship;
        let may_leap = leap_mps > 0.0 && look.charge_mj > leap_mw * LOOK_S;
        let wants = self.dodges.steer(look.time_s, LOOK_S, [leap_mps, tau_s], may_leap, order, &seen);
        HunterOrder { heading: wants.heading, leap: wants.leap, engines: wants.engines, strafe: wants.strafe, shot: None }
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
        let speeds = want.leap && !self.told.leap || want.engines != self.told.engines || want.strafe != self.told.strafe;
        if (turns || speeds) && now_s >= self.orders_at {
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

    /// Evenly from 0 to 1.
    fn rolls(&mut self) -> f64 {
        self.dodges.rolls()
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
    use crate::strategy::{Beat, Dodge, Go, How, Length, Strategy};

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
    /// The order of a strategy's rule, such as `close to 3 km`.
    fn order(text: &str) -> Order {
        Strategy::parse("test", &format!("otherwise: {text}")).unwrap().rules[0].order
    }

    /// Straight in, 10 degrees to one side and then to the other, and shoots from there.
    fn weaves_in() -> Order {
        order("close to 3 km, weave 10 degrees every 3 s")
    }

    /// Hunts for two minutes from 30 km a ship that goes round the hunter by `circle`, or stands still without one. Its orders
    /// count 0.2 s late. Gives the slugs that left and hit, and the distance at the end.
    fn hunts(order: &Order, person: Person, circle: Option<Circle>, seed: u64) -> (usize, usize, f64) {
        const DT: f64 = 0.0125;
        let mut hunter = Hunter::new(SHIP, person, OURS.tau_s, [0.0, 1.0, 1.0], seed);
        let still = |x: f64, nose: f64| Moving {
            at: [x, 0.0, 0.0],
            velocity: [0.0; 3],
            nose: [nose, 0.0, 0.0],
            up: crate::flight::UP,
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
            let order = hunter.look(order, &seen);
            let keys = |heading| THEIRS.keys(&they, heading, [0.0; 3], order.leap, LOOK_S);
            let keys = order.heading.map_or(Keys::default(), keys);
            their_keys = Held { keys, leap: order.leap, engines: order.engines, strafe: order.strafe };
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
                    friends: &[],
                });
                let keys = OURS.keys(&then, order.heading, order.turns, order.leap, LOOK_S);
                Held { keys, leap: order.leap, engines: true, ..Held::default() }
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
        let (left, hit, distance_m) = hunts(&weaves_in(), PERSON, None, 1);
        assert!(left > 20 && hit + 1 >= left && distance_m < 5_000.0, "at rest: {hit} of {left}, {distance_m:.0} m");
        // One whose shots are off by up to a degree misses from afar.
        let (left, hit, _) = hunts(&order("keep 30 km"), Person { misses_by: 0.017, ..PERSON }, None, 1);
        assert!(left > 20 && 2 * hit < left, "badly aimed: {hit} of {left}");
        let circle = Circle { steers_for_m: 10_000.0, ship: OURS, leap_mw: 2.0, keeps_mj: 0.0 };
        let (left, hit) = (1..=4)
            .map(|seed| hunts(&weaves_in(), PERSON, Some(circle), seed))
            .fold((0, 0), |sum, (left, hit, _)| (sum.0 + left, sum.1 + hit));
        assert!(left < 40 && 4 * hit <= left, "circling: {hit} of {left}");
    }

    #[test]
    fn a_hunter_goes_to_the_distance_that_they_want_and_stays_there() {
        // One who has to react flies on for as long.
        let quick = Person { reacts_s: 0.0, orders_every_s: 0.0, ..PERSON };
        for (text, least, most) in [
            ("close to 3 km", 2_000.0, 3_500.0),
            ("close to 35 km", 29_000.0, 31_000.0),
            ("keep 20 km", 19_000.0, 21_000.0),
            ("keep 20 km, jump 0.25 s every 1 s", 14_000.0, 26_000.0),
            ("open to 38 km", 37_500.0, 60_000.0),
        ] {
            let (.., distance_m) = hunts(&order(text), quick, None, 1);
            assert!((least..most).contains(&distance_m), "{text}: {distance_m:.0} m");
        }
    }

    #[test]
    fn a_hunter_answers_late_and_gives_one_order_a_second() {
        let mut hunter = Hunter::new(SHIP, PERSON, 2.0, [0.0, 1.0, 0.0], 1);
        // Orders that a person with free hands would give at every look.
        let weave = Dodge { how: How::Weave(0.5_f64.to_degrees()), beat: Beat::Every(0.25) };
        let tactic = Order { go: Go::Close(Length::metres(3_000.0)), dodge: Some(weave) };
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
    fn a_hunter_strafes_from_side_to_side_and_each_change_is_an_order() {
        let mut hunter = Hunter::new(SHIP, PERSON, 2.0, [0.0, 1.0, 0.0], 1);
        let strafes = order("hold, strafe every 2 s");
        let pushes: Vec<Vec3> =
            (0..40).map(|look| hunter.look(&strafes, &HunterLook { time_s: f64::from(look) * LOOK_S, ready_in_s: 9.0, ..LOOK }).strafe).collect();
        assert_eq!(pushes[..2], [[0.0; 3]; 2], "they answer half a second late");
        assert!(pushes[2..].iter().all(|push| (norm(*push) - 0.4).abs() < 1e-12), "{pushes:?}");
        assert!(pushes.windows(2).filter(|two| two[0] != two[1]).count() >= 4, "{pushes:?}");
    }

    #[test]
    fn a_turret_comes_round_before_a_shot_and_a_leap_waits_for_it() {
        let mut hunter = Hunter::new(SHIP, PERSON, 2.0, [0.0, 1.0, 0.0], 1);
        let stays = order("hold");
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
                .look(&order("close to 3 km"), &HunterLook { ready_in_s, ..LOOK })
                .leap
        };
        assert!(leaps(1.0) && !leaps(0.25));
    }
}

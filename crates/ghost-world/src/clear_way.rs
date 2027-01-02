//! The way past ships that are parked close together.
//!
//! [`ClearWay::heading`] takes one look at where the ship is, where it wants to go and the ships around, and tells in which direction
//! to fly next: straight there, or past the edge of what is in the way. [`stop_beside`] tells where to go to beside a ship that has
//! others close to it. All places are as seen from the ship. Nothing is kept between looks but the direction that the caller hands back
//! in, so that two ways of the same length do not take turns.

use crate::shapes::{Vec3, add, cross, dot, norm, normalize, scale, sub};

/// A ship to keep clear of.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Parked {
    /// The centre (m).
    pub at: Vec3,
    /// How near the centres of the two ships are when their hulls touch (m).
    pub touch_m: f64,
    /// How near they may come.
    room_m: f64,
}

/// Where to fly next.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Heading {
    pub towards: Vec3,
    /// Whether that is not the straight way.
    pub is_detour: bool,
}

/// The ships to keep clear of on the way to a place.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ClearWay {
    parked: Vec<Parked>,
}

/// The room to leave between two hulls (m).
const KEEP_M: f64 = 30.0;
/// The same where the place to go to is nearer to a ship than that.
const LEAST_KEEP_M: f64 = 5.0;

/// Directions past the edge of one ship that are compared.
const EDGES: usize = 16;
/// How far apart the places beside a target are that are compared, and in how many rings around the nearest one.
const STOP_STEP_M: f64 = 60.0;
const STOP_RINGS: usize = 12;
/// What a metre of the way through the room around a ship counts as.
const TOO_NEAR: f64 = 20.0;
/// How far from the hulls a course out of the room around ships keeps (m), the best first, and how far ahead that counts.
const OUT_KEEPS_M: [f64; 5] = [20.0, 10.0, 5.0, 2.0, 0.0];
const OUT_LOOKS_M: f64 = 150.0;
/// Nearer than this (m) the ship only goes away from a hull.
const TOUCHES_M: f64 = 2.0;
/// By how much its course leads away from that, as the cosine of the angle to the hull.
const LEADS_OFF: f64 = 0.2;
/// How much the direction of the last look counts there, against the straight way.
const KEEPS_ON: f64 = 0.3;
/// How many directions are tried there.
const DIRECTIONS: usize = 200;
/// How much longer another way may seem before the ship changes to it, as a share of the way.
const STAYS: f64 = 0.05;

/// Where to stop at `far_m` from the centre of a target: on the near side, or where others are parked there, at the nearest place
/// around the target that is clear of them. Each of them is a centre and how near the centres are when the hulls touch.
pub fn stop_beside(target: Vec3, far_m: f64, others: &[(Vec3, f64)], before: Option<Vec3>) -> Vec3 {
    let Some(line) = normalize(target) else { return target };
    let near = sub(target, scale(line, far_m));
    let too_near_m = |at: Vec3| others.iter().map(|&(ship, touch_m)| (touch_m + KEEP_M - norm(sub(ship, at))).max(0.0)).sum::<f64>();
    if too_near_m(near) <= 0.0 {
        return near;
    }
    let first = normalize(cross(line, [0.0, 0.0, 1.0])).unwrap_or([1.0, 0.0, 0.0]);
    let second = cross(line, first);
    let step = (STOP_STEP_M / far_m.max(1.0)).min(0.4);
    let around = (1..=STOP_RINGS).map(|ring| ring as f64 * step).take_while(|angle| *angle <= std::f64::consts::PI).flat_map(|angle| {
        (0..EDGES).map(move |n| {
            let (s, c) = (n as f64 * std::f64::consts::TAU / EDGES as f64).sin_cos();
            let aside = add(scale(first, c), scale(second, s));
            add(target, scale(add(scale(line, -angle.cos()), scale(aside, angle.sin())), far_m))
        })
    });
    let cost = |at: Vec3| {
        let stays = before.zip(normalize(at)).map_or(0.0, |(before, towards)| STAYS * norm(target) * dot(before, towards).max(0.0));
        norm(at) + TOO_NEAR * too_near_m(at) - stays
    };
    std::iter::once(near).chain(around).min_by(|a, b| cost(*a).total_cmp(&cost(*b))).unwrap_or(near)
}

/// Directions spread evenly over the whole sphere.
fn directions() -> impl Iterator<Item = Vec3> {
    (0..DIRECTIONS).map(|n| {
        let up = 1.0 - (2 * n + 1) as f64 / DIRECTIONS as f64;
        // (the golden angle)
        let (s, c) = (n as f64 * 2.399_963).sin_cos();
        let flat = (1.0 - up * up).sqrt();
        [flat * c, flat * s, up]
    })
}

impl ClearWay {
    /// From the centre of each ship and how near the centres are when the hulls touch.
    pub fn new(ships: impl IntoIterator<Item = (Vec3, f64)>, to: Vec3) -> Self {
        let parked = ships.into_iter().map(|(at, touch_m)| {
            let keep_m = (norm(sub(to, at)) - touch_m - 1.0).clamp(LEAST_KEEP_M, KEEP_M);
            Parked { at, touch_m, room_m: touch_m + keep_m }
        });
        Self { parked: parked.collect() }
    }

    /// And one more, to which this room is left.
    pub fn and(mut self, at: Vec3, touch_m: f64, keep_m: f64) -> Self {
        self.parked.push(Parked { at, touch_m, room_m: touch_m + keep_m });
        self
    }

    /// The direction in which to go on to `to`, and `before` is the one of the last look.
    pub fn heading(&self, to: Vec3, before: Option<Vec3>) -> Heading {
        let (from, way, parked) = ([0.0; 3], to, &self.parked);
        let length_m = norm(way);
        let Some(straight) = normalize(way) else { return Heading { towards: [1.0, 0.0, 0.0], is_detour: false } };
        if self.cost(from, to) <= length_m {
            return Heading { towards: straight, is_detour: false };
        }
        // Out of the room around a ship it goes first, in the direction nearest to the straight way that is clear of every hull.
        if parked.iter().any(|ship| norm(ship.at) < ship.room_m) {
            let rates = |towards: &Vec3| dot(*towards, straight) + before.map_or(0.0, |before| KEEPS_ON * dot(*towards, before));
            let clear = |keep_m: f64| std::iter::once(straight).chain(directions()).filter(move |towards| self.is_clear(*towards, keep_m, LEADS_OFF, f64::INFINITY)).max_by(|a, b| rates(a).total_cmp(&rates(b)));
            let towards = OUT_KEEPS_M.into_iter().find_map(clear).unwrap_or(straight);
            return Heading { towards, is_detour: true };
        }
        let mut best = (self.cost(from, to), straight);
        for ship in parked {
            for (edge, towards) in self.edges(from, straight, ship) {
                if norm(sub(edge, from)) > length_m + ship.room_m {
                    continue;
                }
                let stays = before.map_or(0.0, |before| STAYS * length_m * dot(before, towards).max(0.0));
                let cost = self.cost(from, edge) + self.cost(edge, to) - stays;
                if cost < best.0 {
                    best = (cost, towards);
                }
            }
        }
        Heading { towards: best.1, is_detour: dot(best.1, straight) < 0.9999 }
    }

    /// Whether the nose points into a hull that is so near that no thrust may go that way.
    pub fn faces_hull(&self, nose: Vec3) -> bool {
        // (less strict than for a course, as the nose comes ever nearer to that but may never quite reach it)
        !self.is_clear(nose, 1.0, -0.1, 0.0)
    }

    /// Whether a straight course keeps this far from each hull near by, or as far as the ship is from it now where that is less.
    /// Away from a hull that the ship touches it has to lead by `off`, as the cosine of the angle to it. It looks at the ships that are
    /// no farther away than `beyond_m` outside the room around them.
    fn is_clear(&self, course: Vec3, keep_m: f64, off: f64, beyond_m: f64) -> bool {
        self.parked.iter().filter(|ship| norm(ship.at) < ship.room_m + beyond_m).all(|ship| {
            let (far_m, along_m) = (norm(ship.at), dot(ship.at, course));
            let gap_m = (far_m - ship.touch_m).max(0.0);
            let passes = along_m <= 0.0 || gap_m > OUT_LOOKS_M || norm(sub(ship.at, scale(course, along_m))) >= ship.touch_m + keep_m.min(gap_m);
            if gap_m < TOUCHES_M { along_m <= -off * far_m } else { passes }
        })
    }

    /// The fastest that a ship may move now so that its drag still stops it before the next hull on its course.
    pub fn most_mps(&self, velocity: Vec3, tau_s: f64) -> f64 {
        let Some(course) = normalize(velocity) else { return f64::INFINITY };
        let ahead = self.parked.iter().filter_map(|ship| {
            let along_m = dot(ship.at, course);
            let aside_m = norm(sub(ship.at, scale(course, along_m)));
            (along_m > 0.0 && aside_m < ship.touch_m + 0.5 * (ship.room_m - ship.touch_m)).then(|| (along_m - ship.touch_m).max(0.0))
        });
        ahead.fold(f64::INFINITY, f64::min) / tau_s.max(0.5) + 3.0
    }

    /// Points just outside the room around a ship, one on each of its edges as seen from `from`, and the direction to each.
    fn edges(&self, from: Vec3, straight: Vec3, ship: &Parked) -> impl Iterator<Item = (Vec3, Vec3)> {
        let to_ship = sub(ship.at, from);
        let far_m = norm(to_ship);
        let room_m = ship.room_m * 1.02;
        let line = normalize(to_ship).unwrap_or(straight);
        // (the first edge is the one on the side of the straight way)
        let aside = normalize(sub(straight, scale(line, dot(straight, line))));
        let first = aside.or_else(|| normalize(cross(line, [0.0, 0.0, 1.0]))).unwrap_or([1.0, 0.0, 0.0]);
        let second = cross(line, first);
        let sine = (room_m / far_m.max(room_m)).min(1.0);
        let cosine = (1.0 - sine * sine).sqrt();
        let edge_m = far_m * cosine;
        (0..EDGES).filter(move |_| far_m > room_m).map(move |n| {
            let (s, c) = (n as f64 * std::f64::consts::TAU / EDGES as f64).sin_cos();
            let towards = add(scale(line, cosine), scale(add(scale(first, c), scale(second, s)), sine));
            (add(from, scale(towards, edge_m)), towards)
        })
    }

    /// How long a straight leg is, where each metre too near to a ship counts many times.
    fn cost(&self, from: Vec3, to: Vec3) -> f64 {
        let leg = sub(to, from);
        let length_m = norm(leg);
        let Some(course) = normalize(leg) else { return 0.0 };
        let near_m: f64 = self.parked.iter().map(|ship| {
            let to_ship = sub(ship.at, from);
            let along_m = dot(to_ship, course);
            let aside_m = norm(sub(to_ship, scale(course, along_m)));
            let half_m = (ship.room_m.powi(2) - aside_m * aside_m).max(0.0).sqrt();
            // (a leg that only leads out of the room around a ship is fine)
            let begins_m = if norm(to_ship) < ship.room_m && along_m <= 0.0 { length_m } else { (along_m - half_m).max(0.0) };
            ((along_m + half_m).min(length_m) - begins_m).max(0.0)
        }).sum();
        length_m + TOO_NEAR * near_m
    }
}

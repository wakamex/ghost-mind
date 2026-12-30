//! A player of the test double `LeapGame` who hunts its ship by the rules of `ghost_world::hunter`, as the duel simulator's
//! attackers do: they look four times a second, steer by the first line of their strategy that holds, and shoot slugs from a
//! turret that has to come round. Their ship flies by `ghost_world::flight`, with charge enough for every Leap and shot, and
//! the game lists them among its `players` where they are, with the velocity of the moment.
//!
//! A slug hits a ship whose centre it passes within 50 m, whoever fired it, and a slug of the ship's own guns at the hunter
//! counts as it flies, since the hunter turns meanwhile. Their hits on the ship tell of themselves and add to its damage, and
//! the ship's on them take their hull, until they are destroyed and leave the game.

use crate::exec::leap_game::LeapGame;
use ghost_world::flight::{Flyer, Held, Keys, Moving, UP};
use ghost_world::hunter::{Hunter, HunterLook, HunterShip, Person};
use ghost_world::shapes::{Vec3, add, dot, norm, scale, sub};
use ghost_world::strategy::{self, Go, Order, Strategy};

/// How often the hunter looks, and how near a slug has to pass a ship's centre to hit it.
const LOOK_S: f64 = 0.25;
const HITS_WITHIN_M: f64 = 50.0;
/// How far a slug flies, and the charge that is always there.
const SLUG_REACH_M: f64 = 45_000.0;
const CHARGE_MJ: f64 = 200.0;

/// A person who hunts the test game's ship.
pub(crate) struct GameHunter {
    /// The name by which the game lists them and tells of their hits.
    pub name: &'static str,
    pub hunter: Hunter,
    pub strategy: Strategy,
    pub flyer: Flyer,
    pub moving: Moving,
    held: Held,
    /// Their hull and what is left of it, and the damage of one of their slugs.
    pub hull_hp: f64,
    pub hull_left: f64,
    pub damage: f64,
    /// How long their gun takes from one shot to the next, and when it can fire again.
    pub cycle_s: f64,
    ready_s: f64,
    looked_s: Option<f64>,
    /// Their slugs on the way, where each is and how it moves, and those of the ship's guns at them, with how far each has
    /// still to fly and whether they were in a Leap when it left.
    slugs: Vec<(Vec3, Vec3)>,
    incoming: Vec<(Vec3, Vec3, f64, bool)>,
    /// For each of the ship's slugs at them, once it hit or went past: whether they were in a Leap when it left and when it
    /// got to them, and whether it hit.
    pub taken: Vec<(bool, bool, bool)>,
    /// How many slugs they fired and how many of those hit, when the first hit, and when they were destroyed.
    pub fired: usize,
    pub hit: usize,
    pub first_hit_s: Option<f64>,
    pub destroyed_s: Option<f64>,
}

impl GameHunter {
    /// `name` at `at`, at rest with the nose toward `nose`, who flies `flyer` and hunts by `strategy` with `ship`'s gun.
    pub fn new(name: &'static str, at: Vec3, nose: Vec3, flyer: Flyer, ship: HunterShip, strategy: &str, seed: u64) -> Self {
        let person = Person { reacts_s: 0.5, orders_every_s: 1.0, turret_rad_s: 0.25, shoots_within: 0.01, misses_by: 0.0 };
        Self {
            name,
            hunter: Hunter::new(ship, person, flyer.tau_s, [0.0, 1.0, 0.0], seed),
            strategy: Strategy::parse(name, strategy).expect("a strategy that reads"),
            flyer,
            moving: Moving { at, velocity: [0.0; 3], nose, up: UP, turns: [0.0; 2] },
            held: Held::default(),
            hull_hp: 2_100.0,
            hull_left: 2_100.0,
            damage: 26.0,
            cycle_s: 4.5,
            ready_s: 0.0,
            looked_s: None,
            slugs: Vec::new(),
            incoming: Vec::new(),
            taken: Vec::new(),
            fired: 0,
            hit: 0,
            first_hit_s: None,
            destroyed_s: None,
        }
    }

    /// The order of the first line of their strategy that holds, by what they see of the ship of `game`.
    fn order(&self, game: &LeapGame, to_ship: Vec3) -> Order {
        let ship = &self.hunter.ship;
        let look = strategy::Look {
            distance_m: norm(to_ship),
            my_reach_m: ship.reach_m,
            their_reach_m: SLUG_REACH_M,
            hull: self.hull_left / self.hull_hp,
            their_hull: (1.0 - game.ship.hull_damage / 2_100.0).clamp(0.0, 1.0),
            battery: 1.0,
            time_s: game.time_s,
            since_hit_s: f64::INFINITY,
            target_speed_mps: norm(game.velocity),
            misses: 0,
            ready: game.time_s >= self.ready_s,
            reloading: false,
            can_cast: false,
            safe_to_cast: false,
        };
        let rule = self.strategy.rule(&look);
        rule.map_or(Order { go: Go::Hold, dodge: None }, |rule| self.strategy.rules[rule].order.in_metres(&look))
    }
}

impl LeapGame {
    /// Lets the hunter look and shoot when their look is due, flies their ship and the slugs of this step of `step_s`, and
    /// lists them where they are now.
    pub(crate) fn hunt(&mut self, step_s: f64) {
        let Some(mut them) = self.hunter.take() else {
            return;
        };
        if them.destroyed_s.is_some() {
            self.hunter = Some(them);
            return;
        }
        let now_s = self.time_s;
        if them.looked_s.is_none_or(|looked_s| now_s >= looked_s + LOOK_S - 1e-9) {
            them.looked_s = Some(now_s);
            let to_ship = sub(self.position, them.moving.at);
            let order = them.order(self, to_ship);
            let seen = HunterLook {
                time_s: now_s,
                to_target: to_ship,
                velocity: them.moving.velocity,
                target_velocity: self.velocity,
                nose: them.moving.nose,
                charge_mj: CHARGE_MJ,
                leaping: them.held.leap,
                ready_in_s: (them.ready_s - now_s).max(0.0),
            };
            let told = them.hunter.look(&order, &seen);
            let keys = |heading| them.flyer.keys(&them.moving, heading, [0.0; 3], told.leap, LOOK_S);
            let keys = told.heading.map_or(Keys::default(), keys);
            them.held = Held { keys, leap: told.leap, engines: told.engines, strafe: told.strafe };
            if let Some(way) = told.shot {
                let slug = add(them.moving.velocity, scale(way, them.hunter.ship.slug_mps));
                them.slugs.push((them.moving.at, slug));
                (them.fired, them.ready_s) = (them.fired + 1, now_s + them.cycle_s);
            }
        }
        let was = them.moving.at;
        them.moving = them.flyer.flies(&them.moving, &them.held, step_s);
        // Their slugs at the ship, which has moved in this step already.
        let ship = (sub(self.position, scale(self.velocity, step_s)), self.velocity);
        let mut hits = 0;
        them.slugs.retain_mut(|(at, velocity)| {
            let hits_now = passes(*at, *velocity, ship, step_s);
            *at = add(*at, scale(*velocity, step_s));
            hits += usize::from(hits_now);
            !hits_now && norm(sub(*at, ship.0)) < 2.0 * SLUG_REACH_M
        });
        for _ in 0..hits {
            them.hit += 1;
            them.first_hit_s.get_or_insert(now_s);
            self.ship.hull_damage += them.damage;
            if !self.attackers.contains(&them.name) {
                self.attackers.push(them.name);
            }
            self.tell_of_hit(&format!("{} from {} [TAG] - Railgun - Hits", them.damage, them.name));
        }
        // The ship's slugs at them.
        let target = (was, scale(sub(them.moving.at, was), 1.0 / step_s));
        let (mut taken, mut gone, leaps) = (0, false, them.held.leap);
        them.incoming.retain_mut(|(at, velocity, left_m, leapt)| {
            let hits_now = passes(*at, *velocity, target, step_s);
            *at = add(*at, scale(*velocity, step_s));
            *left_m -= norm(*velocity) * step_s;
            let past = dot(sub(*at, them.moving.at), sub(*velocity, target.1)) > 0.0;
            if hits_now || past {
                them.taken.push((*leapt, leaps, hits_now));
            }
            taken += usize::from(hits_now);
            !hits_now && !past && *left_m > 0.0
        });
        if let Some(gun) = self.gun.as_mut() {
            for _ in 0..taken {
                gun.hits.push((now_s, them.name));
                them.hull_left -= gun.damage;
                gone |= them.hull_left <= 0.0;
            }
        }
        if gone {
            them.destroyed_s = Some(now_s);
            self.players.retain(|player| player.0 != them.name);
            self.attackers.retain(|name| *name != them.name);
        } else if let Some(place) = self.players.iter_mut().find(|player| player.0 == them.name) {
            // The game's places of players are where they start and how they move from the start of the game.
            (place.1, place.2) = (sub(them.moving.at, scale(them.moving.velocity, now_s)), them.moving.velocity);
        }
        self.hunter = Some(them);
    }

    /// Takes in a slug of the ship's guns that left from `at` with `velocity`, where it flies at the hunter, and tells
    /// whether it does.
    pub(crate) fn fires_at_hunter(&mut self, at: Vec3, velocity: Vec3) -> bool {
        let Some(them) = self.hunter.as_mut().filter(|them| them.destroyed_s.is_none()) else {
            return false;
        };
        them.incoming.push((at, velocity, SLUG_REACH_M, them.held.leap));
        true
    }
}

/// Whether a slug at `at` with `velocity` passes within [`HITS_WITHIN_M`] of the centre of a ship at `ship.0` that moves by
/// `ship.1` in the next `step_s`.
fn passes(at: Vec3, velocity: Vec3, ship: (Vec3, Vec3), step_s: f64) -> bool {
    let (from, moves) = (sub(at, ship.0), scale(sub(velocity, ship.1), step_s));
    let nearest = (-dot(from, moves) / dot(moves, moves).max(1e-9)).clamp(0.0, 1.0);
    norm(add(from, scale(moves, nearest))) < HITS_WITHIN_M
}

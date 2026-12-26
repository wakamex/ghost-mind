//! The helm of a drill that moves round its target while the guns fire at it, by the rules of `ghost_world::circle`, which
//! the duel simulator flies as well.
//!
//! It flies by the eyes' looks, four a second, each of which tells where the ship and the target are, how the ship moves and
//! where its nose points, and it gives its orders on a connection of its own, so that a slow order delays no look: the keys
//! that turn the nose, in manual flight and with the throttle at full, and the Leap. No slug leaves during a Leap, so the helm
//! lets go of the Leap while the drill fires and starts none until the slug has left.

use crate::resolve::parse_vec3;
use crate::step::Moves;
use ghost_world::circle::{Circle, CircleLook, SideLeaps};
use ghost_world::flight::{Flyer, Held, Keys, Moving};
use ghost_world::leap::LeapShipParams;
use ghost_world::shapes::{Vec3, add, cross, norm, normalize, scale, sub};
use gmind_client::GhostClient;
use serde_json::{Value, json};
use std::time::Duration;
use tokio::time::Instant;

/// The eyes look so often while the helm flies, as its rules want.
pub(super) const LOOK: Duration = Duration::from_millis(250);
/// The helm's orders count so long after the look that they answer.
const COUNTS_AFTER_S: f64 = 0.2;
/// The charge that a Leap draws each second, and how often the helm asks how much the capacitor holds.
const LEAP_MW: f64 = 2.0;
const CHARGE_EVERY: Duration = Duration::from_secs(1);
/// How fast a ship turns with a key at full, in radians a second: as one on Root 04 turned in 17 turns by yaw on 2026-12-26,
/// 9% faster than [`Flyer::new`] has it for that hull. The keys go by it on every hull, and each look corrects them where it
/// is off.
pub(crate) const TURNS_RAD_S: f64 = 1.59;
/// A Leap that the ship's state does not show so long after the helm engaged it has ended by itself.
const SHOWN_WITHIN: Duration = Duration::from_millis(600);
/// The helm lets go of a Leap that it would have to hold for longer than this without a new look.
const BLIND_FOR: Duration = Duration::from_secs(1);

/// What one look of the eyes tells the helm.
pub(super) struct Look {
    pub asked: Instant,
    pub ship: Vec3,
    pub velocity: Vec3,
    pub nose: Vec3,
    pub to_target: Vec3,
    /// Whether the ship's state shows the speed limit of a Leap, and whether Assisted Flight is on.
    pub shows_leap: bool,
    pub assisted: bool,
    pub throttle: f64,
}

impl Look {
    /// Reads a look from the game's answers to `get_ship_state`, `get_direction` and `get_flight_input`.
    pub(super) fn read(asked: Instant, state: &Value, way: &Value, input: &Value) -> Option<Self> {
        let to_target = scale(parse_vec3(&way["direction"])?, way["centre_distance"].as_f64()?);
        let shows_leap = state["max_speed"].as_f64().is_some_and(|max_mps| max_mps > 500.0);
        Some(Self {
            asked,
            ship: parse_vec3(&state["position"])?,
            velocity: parse_vec3(&state["velocity"]).unwrap_or([0.0; 3]),
            nose: parse_vec3(&input["forward"])?,
            to_target,
            shows_leap,
            assisted: input["assisted_flight"] == true,
            throttle: input["throttle"].as_f64().unwrap_or(0.0),
        })
    }
}

/// The orders that a look calls for, each only where it changes what the ship holds.
#[derive(Debug, Default)]
pub(super) struct Orders {
    manual: bool,
    throttle: bool,
    keys: Option<Keys>,
    leap: Option<bool>,
    charge: bool,
}

/// The rules for the target at which the helm flies, set up at its first look at it.
enum Rule {
    Circle(Circle),
    Side(SideLeaps),
}

/// How the ship moved round one target, for the `drill_moved` record.
struct Flown {
    target: Value,
    /// When the first look and the last were asked for, and where the ship was then.
    began: Instant,
    last: Instant,
    from: Vec3,
    at: Vec3,
    distances_m: Vec<f64>,
    speeds_mps: Vec<f64>,
    leaps: usize,
    leap_looks: usize,
}

pub(super) struct Helm {
    moves: Moves,
    leap_id: Value,
    flyer: Flyer,
    rule: Option<(Value, Rule)>,
    began: Instant,
    /// What the ship holds by the helm's orders, and how it moves then by the rules of flight, from which come the turn rates of
    /// its nose, which two looks tell badly.
    held: Held,
    model: Option<(Instant, Moving)>,
    leap_since: Option<Instant>,
    steered: Option<Instant>,
    /// Whether the helm turned Assisted Flight off, and opened the throttle.
    manual: bool,
    throttle: bool,
    /// What the capacitor held when the helm last asked, and when.
    charge: Option<(Instant, f64)>,
    /// The way round for a ship that does not yet go round, and how the target moves by the drill's track.
    side: Option<Vec3>,
    pub(super) target_velocity: Vec3,
    /// Whether the drill fires now, for which no Leap may be on.
    pub(super) fires: bool,
    flown: Option<Flown>,
    /// The `drill_moved` records that the drill has yet to log.
    pub(super) records: Vec<Value>,
}

/// How the ship flies by the rules of flight, from its answer to `get_ship_stats` and the speed of its Leap.
pub(crate) fn flyer(stats: &Value, leap_mps: f64) -> Option<Flyer> {
    let ship = LeapShipParams::from_ship_stats_json(stats, leap_mps, true, 1)?;
    // Root 04's root Section, though the turn rate is the measured one.
    Some(Flyer { turns_rad_s: TURNS_RAD_S, ..Flyer::new(&ship, 8.03) })
}

impl Helm {
    pub(super) fn new(moves: Moves, leap_id: Value, flyer: Flyer) -> Self {
        Self {
            moves,
            leap_id,
            flyer,
            rule: None,
            began: Instant::now(),
            held: Held { engines: true, ..Held::default() },
            model: None,
            leap_since: None,
            steered: None,
            manual: false,
            throttle: false,
            charge: None,
            side: None,
            target_velocity: [0.0; 3],
            fires: false,
            flown: None,
            records: Vec::new(),
        }
    }

    /// Whether the helm holds the keys, a Leap or the flight mode, which it has to let go of before anything else flies the
    /// ship.
    pub(super) fn holds(&self) -> bool {
        self.held.keys != Keys::default() || self.held.leap || self.manual
    }

    pub(super) fn leaps(&self) -> bool {
        self.held.leap
    }

    /// Whether the helm's last look is older than it may fly by.
    pub(super) fn is_blind(&self) -> bool {
        self.steered.is_some_and(|at| at.elapsed() > BLIND_FOR)
    }

    /// What to do after `look` at the target `ball_id`: where the nose has to point and whether to Leap, as the ship will be when
    /// the orders count, which the keys bring it to as fast as the rules of flight let them.
    pub(super) fn steer(&mut self, ball_id: &Value, look: &Look, keeps_mj: f64) -> Orders {
        let mut orders = Orders { manual: look.assisted, throttle: look.throttle < 1.0, ..Orders::default() };
        self.steered = Some(Instant::now());
        if self.held.leap && !look.shows_leap && self.leap_since.is_some_and(|since| since.elapsed() >= SHOWN_WITHIN) {
            (self.held.leap, self.leap_since) = (false, None);
        }
        let distance_m = norm(look.to_target);
        if self.rule.as_ref().is_none_or(|(id, _)| id != ball_id) {
            self.end_record();
            self.rule = Some((ball_id.clone(), self.rule_for(distance_m, keeps_mj)));
            self.side = normalize(cross(look.to_target, [0.0, 1.0, 0.0]));
            self.flown = Some(Flown {
                target: ball_id.clone(),
                began: look.asked,
                last: look.asked,
                from: look.ship,
                at: look.ship,
                distances_m: Vec::new(),
                speeds_mps: Vec::new(),
                leaps: 0,
                leap_looks: 0,
            });
        }
        let turns = self.model.map_or([0.0; 2], |(at, model)| {
            let since_s = look.asked.saturating_duration_since(at).as_secs_f64();
            self.flyer.flies(&model, &self.held, since_s).turns
        });
        let now = Moving { at: look.ship, velocity: look.velocity, nose: look.nose, turns };
        let then = self.flyer.flies(&now, &self.held, COUNTS_AFTER_S);
        let drawn_mj = if self.held.leap { LEAP_MW * COUNTS_AFTER_S } else { 0.0 };
        let charge_mj = self.charge.map_or(0.0, |(at, charge_mj)| {
            charge_mj - if self.held.leap { LEAP_MW * at.elapsed().as_secs_f64() } else { 0.0 }
        });
        let circle_look = CircleLook {
            to_target: sub(add(look.to_target, scale(self.target_velocity, COUNTS_AFTER_S)), sub(then.at, look.ship)),
            velocity: then.velocity,
            target_velocity: self.target_velocity,
            nose: then.nose,
            charge_mj: charge_mj - drawn_mj,
            leaping: self.held.leap,
            side: self.side.unwrap_or([0.0, 0.0, 1.0]),
        };
        let time_s = (look.asked - self.began).as_secs_f64() + COUNTS_AFTER_S;
        let order = match self.rule.as_mut() {
            Some((_, Rule::Circle(circle))) => circle.order(&circle_look),
            Some((_, Rule::Side(side))) => side.order(time_s, &circle_look),
            None => unreachable!("the rule was set up above"),
        };
        let leap = order.leap && !self.fires && self.charge.is_some();
        let keys = self.flyer.keys(&then, order.heading, order.turns, leap, LOOK.as_secs_f64());
        orders.keys = (keys != self.held.keys).then_some(keys);
        orders.leap = (leap != self.held.leap).then_some(leap);
        orders.charge = self.charge.is_none_or(|(at, _)| at.elapsed() >= CHARGE_EVERY);
        self.held = Held { keys, leap, engines: true };
        self.model = Some((look.asked + Duration::from_secs_f64(COUNTS_AFTER_S), then));
        if let Some(flown) = self.flown.as_mut() {
            (flown.last, flown.at) = (look.asked, look.ship);
            flown.distances_m.push(distance_m);
            flown.speeds_mps.push(norm(look.velocity));
            flown.leaps += usize::from(orders.leap == Some(true));
            flown.leap_looks += usize::from(leap);
        }
        orders
    }

    /// The rules for a target first seen `distance_m` away.
    fn rule_for(&self, distance_m: f64, keeps_mj: f64) -> Rule {
        let (ship, leap_mw) = (self.flyer, LEAP_MW);
        match self.moves {
            Moves::Circle { steers_for_m } => Rule::Circle(Circle { steers_for_m, ship, leap_mw, keeps_mj }),
            Moves::SideLeaps { for_s, every_s } => {
                // Each drill a beat of its own.
                let seed = self.began.elapsed().as_nanos() as u64 ^ distance_m.to_bits();
                Rule::Side(SideLeaps::new(for_s, every_s, distance_m, ship, leap_mw, keeps_mj, seed))
            }
        }
    }

    /// Gives `orders` on `link`, and takes in what came of them.
    pub(super) async fn give(&mut self, link: &mut impl GhostClient, orders: Orders) {
        if orders.manual && link.call("set_flight_mode", json!({"assisted": false})).await.is_ok() {
            self.manual = true;
        }
        if orders.throttle && link.call("set_throttle", json!({"fraction": 1.0})).await.is_ok() {
            self.throttle = true;
        }
        if let Some(keys) = orders.keys {
            let _ = link.call("set_flight_input", keys_json(keys)).await;
        }
        match orders.leap {
            Some(true) => {
                let engaged = link.call("activate_module", json!({"module_id": self.leap_id})).await;
                self.held.leap = engaged.is_ok_and(|reply| reply["active"] != false);
                self.leap_since = self.held.leap.then(Instant::now);
            }
            // A Leap that has dropped out by itself is refused here, which ends nothing.
            Some(false) => {
                let _ = link.call("deactivate_module", json!({"module_id": self.leap_id})).await;
            }
            None => {}
        }
        if orders.charge {
            let vitals = link.call("get_vitals", json!({})).await.unwrap_or_default();
            self.charge = vitals["capacitor"].as_f64().map(|charge_mj| (Instant::now(), charge_mj));
        }
    }

    /// Lets go of the Leap at once.
    pub(super) async fn drop_leap(&mut self, link: &mut impl GhostClient) {
        let _ = link.call("deactivate_module", json!({"module_id": self.leap_id})).await;
        (self.held.leap, self.leap_since) = (false, None);
    }

    /// Lets go of the keys and the Leap, turns Assisted Flight on again where the helm turned it off, and stops the ship, so
    /// that what flies it next starts from the engines' own speed. `deactivate_module` alone can leave a Leap engaged, so
    /// `stop` follows it.
    pub(super) async fn let_go(&mut self, link: &mut impl GhostClient) {
        let _ = link.call("set_flight_input", keys_json(Keys::default())).await;
        if self.held.leap {
            let _ = link.call("deactivate_module", json!({"module_id": self.leap_id})).await;
        }
        if self.manual {
            let _ = link.call("set_flight_mode", json!({"assisted": true})).await;
        }
        let _ = link.call("stop", json!({})).await;
        (self.held, self.model, self.leap_since, self.steered, self.manual, self.throttle) =
            (Held { engines: true, ..Held::default() }, None, None, None, false, false);
        self.rule = None;
        self.end_record();
    }

    /// Puts down how the ship moved round its last target.
    fn end_record(&mut self) {
        let Some(flown) = self.flown.take().filter(|flown| !flown.distances_m.is_empty()) else {
            return;
        };
        let moves = match self.moves {
            Moves::Circle { steers_for_m } => json!({"circle": {"steers_for_m": steers_for_m}}),
            Moves::SideLeaps { for_s, every_s } => json!({"side_leaps": {"for_s": for_s, "every_s": every_s}}),
        };
        let looks = flown.distances_m.len();
        let (first_m, last_m) = (flown.distances_m[0], flown.distances_m[looks - 1]);
        self.records.push(json!({
            "target_ball_id": flown.target,
            "moves": moves,
            "flown_s": (flown.last - flown.began).as_secs_f64(),
            "looks": looks,
            "distance_m": spread(flown.distances_m, json!({"first": first_m, "last": last_m})),
            "speed_mps": spread(flown.speeds_mps, json!({})),
            "leaps": flown.leaps,
            "leap_share": flown.leap_looks as f64 / looks as f64,
            "moved_m": norm(sub(flown.at, flown.from)),
        }));
    }
}

/// The least, middle and most of `values`, with `more`.
fn spread(mut values: Vec<f64>, mut more: Value) -> Value {
    values.sort_by(f64::total_cmp);
    let at = |share: f64| values[((values.len() - 1) as f64 * share).round() as usize];
    more["least"] = json!(at(0.0));
    more["median"] = json!(at(0.5));
    more["most"] = json!(at(1.0));
    more
}

fn keys_json(keys: Keys) -> Value {
    json!({"pitch": keys.pitch, "yaw": keys.yaw, "roll": 0, "horizontal_strafe": 0, "vertical_strafe": 0, "brake": 0})
}

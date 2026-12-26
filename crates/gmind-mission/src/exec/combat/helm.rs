//! The helm of a drill, or of fire-back, that moves round its target while the guns fire at it, by the lines of a
//! `ghost_world::strategy`, whose orders it flies by `ghost_world::steer`, as the duel simulator does.
//!
//! It flies by looks four a second, each of which tells where the ship and the target are, how the ship moves and where its
//! nose points, and it gives its orders on another connection than they take, so that a slow order delays no look: the keys
//! that turn the nose in manual flight, the throttle and the Leap. Once a second it checks the strategy's lines for the
//! order. No slug leaves during a Leap, so the helm lets go of the Leap while a gun may fire and starts none until the slug
//! has left.

use crate::resolve::parse_vec3;
use anyhow::{Result, bail};
use ghost_world::flight::{Flyer, Held, Keys, Moving};
use ghost_world::leap::LeapShipParams;
use ghost_world::shapes::{Vec3, add, cross, norm, normalize, scale, sub};
use ghost_world::steer::{Steer, SteerLook};
use ghost_world::strategy::{self, Aim, Ask, Base, Beat, Go, How, Length, Order, Reading, Strategy};
use gmind_client::GhostClient;
use serde_json::{Value, json};
use std::time::Duration;
use tokio::time::Instant;

/// The eyes look so often while the helm flies, as its rules want.
pub(crate) const LOOK: Duration = Duration::from_millis(250);
/// The helm's orders count so long after the look that they answer.
const COUNTS_AFTER_S: f64 = 0.2;
/// The charge that a Leap draws each second, and how often the helm asks how much the capacitor holds and the hull has left.
const LEAP_MW: f64 = 2.0;
const CHARGE_EVERY: Duration = Duration::from_secs(1);
/// How often it checks the strategy's lines.
const RULES_EVERY: Duration = Duration::from_secs(1);
/// How fast a target is taken to lose speed when nothing drives it, as the drill's aim takes it.
const TARGET_TAU_S: f64 = 4.0;
/// How fast a ship turns with a key at full, in radians a second: as one on Root 04 turned in 17 turns by yaw on 2026-12-26,
/// 9% faster than [`Flyer::new`] has it for that hull. The keys go by it on every hull, and each look corrects them where it
/// is off.
pub(crate) const TURNS_RAD_S: f64 = 1.59;
/// A Leap that the ship's state does not show so long after the helm engaged it has ended by itself.
const SHOWN_WITHIN: Duration = Duration::from_millis(600);
/// The helm lets go of a Leap that it would have to hold for longer than this without a new look.
const BLIND_FOR: Duration = Duration::from_secs(1);

/// What one look of the eyes tells the helm.
pub(crate) struct Look {
    pub asked: Instant,
    pub ship: Vec3,
    pub velocity: Vec3,
    pub nose: Vec3,
    pub to_target: Vec3,
    /// Whether the ship's state shows the speed limit of a Leap, and whether Assisted Flight is on.
    pub shows_leap: bool,
    pub assisted: bool,
}

impl Look {
    /// Reads a look from the game's answers to `get_ship_state`, `get_direction` and `get_flight_input`.
    pub(crate) fn read(asked: Instant, state: &Value, way: &Value, input: &Value) -> Option<Self> {
        let to_target = scale(parse_vec3(&way["direction"])?, way["centre_distance"].as_f64()?);
        let shows_leap = shows_leap(state);
        Some(Self {
            asked,
            ship: parse_vec3(&state["position"])?,
            velocity: parse_vec3(&state["velocity"]).unwrap_or([0.0; 3]),
            nose: parse_vec3(&input["forward"])?,
            to_target,
            shows_leap,
            assisted: input["assisted_flight"] == true,
        })
    }
}

/// Whether the ship's state `state` shows the speed limit of a Leap.
pub(crate) fn shows_leap(state: &Value) -> bool {
    state["max_speed"].as_f64().is_some_and(|max_mps| max_mps > 500.0)
}

/// The orders that a look calls for, each only where it changes what the ship holds.
#[derive(Debug, Default)]
pub(crate) struct Orders {
    manual: bool,
    throttle: Option<f64>,
    keys: Option<Keys>,
    leap: Option<bool>,
    charge: bool,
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
    /// How many looks each line of the strategy gave the order for, and none.
    rule_looks: Vec<usize>,
}

pub(crate) struct Helm {
    strategy: Strategy,
    /// How far the drill shoots, which is `my reach` to the strategy.
    reach_m: f64,
    leap_id: Value,
    flyer: Flyer,
    /// How the ship steers at the target at which the helm flies, set up at its first look at it, and the order by the line
    /// of the strategy that held when the helm last checked them, and when that was.
    steer: Option<(Value, Steer)>,
    order: Option<(Instant, Option<usize>, Order)>,
    began: Instant,
    /// What the ship holds by the helm's orders, and how it moves then by the rules of flight, from which come the turn rates of
    /// its nose, which two looks tell badly.
    held: Held,
    model: Option<(Instant, Moving)>,
    leap_since: Option<Instant>,
    steered: Option<Instant>,
    /// Whether the helm turned Assisted Flight off, and where it set the throttle.
    manual: bool,
    throttle: Option<f64>,
    /// What the capacitor held when the helm last asked, and when, and the shares of the hull and of the capacitor left.
    charge: Option<(Instant, f64)>,
    hull: f64,
    battery: f64,
    /// The way round for a ship that does not yet go round, and how the target moves by the drill's track.
    side: Option<Vec3>,
    pub(crate) target_velocity: Vec3,
    /// Whether the drill fires now, for which no Leap may be on.
    pub(crate) fires: bool,
    flown: Option<Flown>,
    /// The `drill_moved` records that the drill has yet to log.
    pub(crate) records: Vec<Value>,
}

/// How the ship flies by the rules of flight, from its answer to `get_ship_stats` and the speed of its Leap.
pub(crate) fn flyer(stats: &Value, leap_mps: f64) -> Option<Flyer> {
    let ship = LeapShipParams::from_ship_stats_json(stats, leap_mps, true, 1)?;
    // Root 04's root Section, though the turn rate is the measured one.
    Some(Flyer { turns_rad_s: TURNS_RAD_S, ..Flyer::new(&ship, 8.03) })
}

/// The strategy of a drill's `moves` or of a pilot's in the duel policy, which may ask only what the ship can tell and
/// order only what the helm flies. Casts and leaving are the escape's, and the guns aim and fire by their own rules.
pub(crate) fn strategy(lines: &[String]) -> Result<Strategy> {
    let strategy = Strategy::parse("moves", &lines.join("\n"))?;
    let theirs = |length: Length| length.from == Base::TheirReach;
    for rule in &strategy.rules {
        for test in &rule.when {
            match test.ask {
                Ask::Is(_, _, limit) if theirs(limit) => bail!("their reach is not known: {rule}"),
                Ask::Is(Reading::Distance | Reading::Hull | Reading::Battery | Reading::Time, ..) => {}
                _ => bail!("the ship cannot tell whether {test}: {rule}"),
            }
        }
        match rule.order.go {
            Go::Cast(_) | Go::Leave => bail!("casts and leaving are the escape's, not the moves': {rule}"),
            Go::Close(to) | Go::Open(to) | Go::Keep(to) if theirs(to) => bail!("their reach is not known: {rule}"),
            _ => {}
        }
        match rule.order.dodge.map(|dodge| (dodge.how, dodge.beat)) {
            Some((How::Strafe, _)) => bail!("the helm does not strafe: {rule}"),
            Some((_, Beat::Theirs)) => bail!("their beat is not known: {rule}"),
            _ => {}
        }
    }
    if strategy.aim != Aim::Drive || strategy.fires_within_s != Some(0.0) {
        bail!("the guns aim and fire by their own rules, so the moves take no aim: or fire: line");
    }
    Ok(strategy)
}

impl Helm {
    pub(super) fn new(strategy: Strategy, reach_m: f64, leap_id: Value, flyer: Flyer) -> Self {
        Self {
            strategy,
            reach_m,
            leap_id,
            flyer,
            steer: None,
            order: None,
            began: Instant::now(),
            held: Held { engines: true, ..Held::default() },
            model: None,
            leap_since: None,
            steered: None,
            manual: false,
            throttle: None,
            charge: None,
            hull: 1.0,
            battery: 1.0,
            side: None,
            target_velocity: [0.0; 3],
            fires: false,
            flown: None,
            records: Vec::new(),
        }
    }

    /// Whether the helm holds the keys, a Leap or the flight mode, which it has to let go of before anything else flies the
    /// ship.
    pub(crate) fn holds(&self) -> bool {
        self.held.keys != Keys::default() || self.held.leap || self.manual
    }

    pub(crate) fn leaps(&self) -> bool {
        self.held.leap
    }

    /// Whether the helm's last look is older than it may fly by.
    pub(crate) fn is_blind(&self) -> bool {
        self.steered.is_some_and(|at| at.elapsed() > BLIND_FOR)
    }

    /// What to do after `look` at the target `ball_id`: where the nose has to point, whether to Leap and where the throttle
    /// stands, as the ship will be when the orders count, which the keys bring it to as fast as the rules of flight let them.
    pub(crate) fn steer(&mut self, ball_id: &Value, look: &Look, keeps_mj: f64) -> Orders {
        let mut orders = Orders { manual: look.assisted, ..Orders::default() };
        self.steered = Some(Instant::now());
        if self.held.leap && !look.shows_leap && self.leap_since.is_some_and(|since| since.elapsed() >= SHOWN_WITHIN) {
            (self.held.leap, self.leap_since) = (false, None);
        }
        let distance_m = norm(look.to_target);
        if self.steer.as_ref().is_none_or(|(id, _)| id != ball_id) {
            self.end_record();
            // Each drill a beat of its own.
            let seed = self.began.elapsed().as_nanos() as u64 ^ distance_m.to_bits();
            self.steer = Some((ball_id.clone(), Steer::new(self.flyer, LEAP_MW, keeps_mj, LOOK.as_secs_f64(), seed)));
            self.order = None;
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
                rule_looks: vec![0; self.strategy.rules.len() + 1],
            });
        }
        if self.order.as_ref().is_none_or(|(at, ..)| at.elapsed() >= RULES_EVERY) {
            let began = self.flown.as_ref().map_or(look.asked, |flown| flown.began);
            let seen = strategy::Look {
                distance_m,
                my_reach_m: self.reach_m,
                hull: self.hull,
                battery: self.battery,
                time_s: (look.asked - began).as_secs_f64(),
                // A drill's moves ask for nothing else.
                their_reach_m: f64::NAN,
                their_hull: f64::NAN,
                since_hit_s: f64::INFINITY,
                ready: false,
                reloading: false,
                can_cast: false,
                safe_to_cast: false,
            };
            let rule = self.strategy.rule(&seen);
            let order = rule.map_or(Order { go: Go::Hold, dodge: None }, |rule| self.strategy.rules[rule].order.in_metres(&seen));
            self.order = Some((Instant::now(), rule, order));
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
        let seen = SteerLook {
            to_target: sub(add(look.to_target, scale(self.target_velocity, COUNTS_AFTER_S)), sub(then.at, look.ship)),
            velocity: then.velocity,
            target_velocity: self.target_velocity,
            target_course: self.target_velocity,
            target_tau_s: TARGET_TAU_S,
            their_fire: None,
            nose: then.nose,
            charge_mj: charge_mj - drawn_mj,
            leaping: self.held.leap,
            side: self.side.unwrap_or([0.0, 0.0, 1.0]),
        };
        let time_s = (look.asked - self.began).as_secs_f64() + COUNTS_AFTER_S;
        let (Some((_, steer)), Some((_, rule, order))) = (self.steer.as_mut(), self.order.as_ref()) else {
            unreachable!("both were set up above")
        };
        let (wants, rule) = (steer.order(time_s, order, &seen), *rule);
        let leap = wants.leap && !self.fires && self.charge.is_some();
        let key = |heading| self.flyer.keys(&then, heading, wants.turns, leap, LOOK.as_secs_f64());
        let keys = wants.heading.map_or(Keys::default(), key);
        let throttle = if wants.engines { 1.0 } else { 0.0 };
        orders.throttle = (self.throttle != Some(throttle)).then_some(throttle);
        orders.keys = (keys != self.held.keys).then_some(keys);
        orders.leap = (leap != self.held.leap).then_some(leap);
        orders.charge = self.charge.is_none_or(|(at, _)| at.elapsed() >= CHARGE_EVERY);
        self.held = Held { keys, leap, engines: wants.engines, ..Held::default() };
        self.model = Some((look.asked + Duration::from_secs_f64(COUNTS_AFTER_S), then));
        if let Some(flown) = self.flown.as_mut() {
            (flown.last, flown.at) = (look.asked, look.ship);
            flown.distances_m.push(distance_m);
            flown.speeds_mps.push(norm(look.velocity));
            flown.leaps += usize::from(orders.leap == Some(true));
            flown.leap_looks += usize::from(leap);
            flown.rule_looks[rule.unwrap_or(self.strategy.rules.len())] += 1;
        }
        orders
    }

    /// Gives `orders` on `link`, and takes in what came of them.
    pub(crate) async fn give(&mut self, link: &mut impl GhostClient, orders: Orders) {
        if orders.manual && link.call("set_flight_mode", json!({"assisted": false})).await.is_ok() {
            self.manual = true;
        }
        if let Some(fraction) = orders.throttle
            && link.call("set_throttle", json!({"fraction": fraction})).await.is_ok()
        {
            self.throttle = Some(fraction);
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
            let share = |part: f64, of: &str| vitals[of].as_f64().filter(|of| *of > 0.0).map(|of| (part / of).clamp(0.0, 1.0));
            if let Some(battery) = self.charge.and_then(|(_, charge_mj)| share(charge_mj, "capacitor_capacity")) {
                self.battery = battery;
            }
            let damage = vitals["hull_damage"].as_f64().unwrap_or(0.0);
            if let Some(hull) = vitals["hull_hp"].as_f64().and_then(|hull_hp| share(hull_hp - damage, "hull_hp")) {
                self.hull = hull;
            }
        }
    }

    /// Lets go of the Leap at once.
    pub(crate) async fn drop_leap(&mut self, link: &mut impl GhostClient) {
        let _ = link.call("deactivate_module", json!({"module_id": self.leap_id})).await;
        (self.held.leap, self.leap_since) = (false, None);
    }

    /// Lets go of the keys and the Leap, turns Assisted Flight on again where the helm turned it off, and stops the ship, so
    /// that what flies it next starts from the engines' own speed. `deactivate_module` alone can leave a Leap engaged, so
    /// `stop` follows it.
    pub(crate) async fn let_go(&mut self, link: &mut impl GhostClient) {
        let _ = link.call("set_flight_input", keys_json(Keys::default())).await;
        if self.held.leap {
            let _ = link.call("deactivate_module", json!({"module_id": self.leap_id})).await;
        }
        if self.manual {
            let _ = link.call("set_flight_mode", json!({"assisted": true})).await;
        }
        let _ = link.call("stop", json!({})).await;
        (self.held, self.model, self.leap_since, self.steered, self.manual, self.throttle) =
            (Held { engines: true, ..Held::default() }, None, None, None, false, None);
        (self.steer, self.order) = (None, None);
        self.end_record();
    }

    /// Lets go of the keys, and of the Leap unless what flies the ship next `keeps_leap`, and turns Assisted Flight on again
    /// where the helm turned it off, so that what flies the ship next takes it as it moves. Unlike [`Helm::let_go`] it does
    /// not stop the ship.
    pub(crate) async fn release(&mut self, link: &mut impl GhostClient, keeps_leap: bool) {
        if self.held.keys != Keys::default() {
            let _ = link.call("set_flight_input", keys_json(Keys::default())).await;
        }
        if self.held.leap && !keeps_leap {
            let _ = link.call("deactivate_module", json!({"module_id": self.leap_id})).await;
        }
        if self.manual {
            let _ = link.call("set_flight_mode", json!({"assisted": true})).await;
        }
        (self.held, self.model, self.leap_since, self.steered, self.manual, self.throttle) =
            (Held { engines: true, ..Held::default() }, None, None, None, false, None);
        (self.steer, self.order) = (None, None);
        self.end_record();
    }

    /// How far the guns reach, which is `my reach` to the strategy.
    pub(crate) fn reach_m(&self) -> f64 {
        self.reach_m
    }

    /// Puts down how the ship moved round its last target.
    fn end_record(&mut self) {
        let Some(flown) = self.flown.take().filter(|flown| !flown.distances_m.is_empty()) else {
            return;
        };
        let moves: Vec<String> = self.strategy.rules.iter().map(ToString::to_string).collect();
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
            "rule_looks": flown.rule_looks,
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

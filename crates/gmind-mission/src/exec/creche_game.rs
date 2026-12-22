//! Test double for objects to dock with, around the flying ship of `LeapGame`.
//!
//! `dock` starts at most 250 m away. The way in takes 17 s, and 4 s later the ship is docked. When its
//! ports do not close, the way in ends as blocked after 22 s, the magnet goes on pulling, and the ship
//! stays in docking mode, in which it must not be flown. The status keeps the last way in for good. The
//! game tells of a docking, except with an Assembly, and the ship is free 0.6 s after it undocks.
//!
//! A large structure, a rock field and a small object stand around the ship. The game gives one piece of
//! geometry every 2 s, and none to a docked ship.

use crate::exec::leap_game::LeapGame;
use anyhow::{Result, anyhow};
use ghost_world::shapes::{Vec3, norm, sub};
use gmind_client::{GameError, GhostClient, KeptReply};
use serde_json::{Value, json};
use std::time::Duration;

const DOCK_REACH_M: f64 = 250.0;
const CAPTURED_S: f64 = 17.0;
const DOCKED_S: f64 = 21.0;
const BLOCKED_S: f64 = 22.0;
/// Time after a docking at which the hold of the port can be read.
const HOLD_S: f64 = 3.0;
const FREE_S: f64 = 0.6;
const GEOMETRY_S: f64 = 2.0;

pub(crate) struct Dock {
    pub id: &'static str,
    pub place: Vec3,
    /// The lane of its ports, and how many are ready on the ship's side and on this one.
    pub lane: &'static str,
    pub ready: [u64; 2],
    /// Whether a pair of ports closes. `None` is the choice of the game.
    pub closes: fn(Option<[u64; 2]>) -> bool,
    /// Types of what is in its hold.
    pub hold: Vec<&'static str>,
}

pub(crate) struct CrecheGame {
    pub ship: LeapGame,
    pub docks: Vec<Dock>,
    /// Pairs of ports asked for, in order, each with the time.
    pub asked: Vec<(f64, Option<[u64; 2]>)>,
    pub taken: Vec<&'static str>,
    /// How many of the next flights end 300 m early.
    pub short_flights: usize,
    /// Whether the large structure stands around the ship.
    pub inside: bool,
    /// When the game last gave geometry.
    geometry_s: f64,
    /// The dock the ship flies in to, since when, and whether it will get there.
    way_in: Option<(usize, f64, bool)>,
    docked: Option<(usize, f64)>,
    /// How the last way in ended.
    ended: Value,
    undocked_s: f64,
}

fn refused(message: &str) -> anyhow::Error {
    anyhow!(GameError::new(-32000, "game_error", message))
}

impl CrecheGame {
    pub fn new(mut ship: LeapGame, docks: Vec<Dock>) -> Self {
        ship.others.extend(docks.iter().map(|dock| (dock.id, dock.place, 0.0)));
        for command in [
            "list_dock_ports", "dock", "cancel_docking", "undock", "list_dock_hold", "take_from_dock",
            "list_collision_objects", "get_collision_shapes", "look_around",
        ] {
            ship.mock.set_default(command, Value::Null);
        }
        Self {
            ship,
            docks,
            asked: Vec::new(),
            taken: Vec::new(),
            short_flights: 0,
            inside: true,
            geometry_s: f64::NEG_INFINITY,
            way_in: None,
            docked: None,
            ended: Value::Null,
            undocked_s: f64::NEG_INFINITY,
        }
    }

    pub fn is_docked(&self) -> bool {
        self.docked.is_some()
    }

    /// Lets a docking that is due happen.
    fn settle(&mut self) {
        if let Some((dock, _, _)) =
            self.way_in.take_if(|(_, since, closes)| *closes && self.ship.time_s >= *since + DOCKED_S)
        {
            self.docked = Some((dock, self.ship.time_s));
            self.ended = json!({"ended": true, "gap": 27.5, "state": "captured", "tilt_degrees": 0.0});
        }
    }

    /// The dock with this id, when it is near enough.
    fn within_reach(&self, args: &Value) -> Result<usize> {
        let dock = self.docks.iter().position(|dock| args["ball_id"] == dock.id).unwrap();
        let distance = norm(sub(self.docks[dock].place, self.ship.position));
        if distance > DOCK_REACH_M {
            return Err(refused("Get within 250 m of it first (fly_to)"));
        }
        Ok(dock)
    }

    fn status(&self) -> Value {
        let hangs = json!({"ended": true, "gap": 41.4, "state": "blocked", "tilt_degrees": 2.0});
        let (approach, magnet) = match self.way_in {
            None => (self.ended.clone(), Value::Null),
            Some((_, since, closes)) => match self.ship.time_s - since {
                s if closes && s >= CAPTURED_S => {
                    (json!({"ended": true, "gap": 27.5, "state": "captured"}), json!("captured"))
                }
                s if !closes && s >= BLOCKED_S => (hangs, json!("pulling")),
                _ => (json!({"ended": false, "gap": 50.0, "state": "approaching"}), Value::Null),
            },
        };
        json!({
            "approach": approach, "docked": self.is_docked(), "docking_mode": self.way_in.is_some(),
            "magnet": magnet
        })
    }

    /// Gives a piece of geometry, when the ship is free and the last one is long enough ago.
    fn geometry(&mut self, piece: Value) -> Result<Value> {
        if self.is_docked() {
            return Err(refused("The ship is docked: undock first (undock)"));
        }
        let wait_s = self.geometry_s + GEOMETRY_S - self.ship.time_s;
        if wait_s > 0.0 {
            return Err(refused(&format!("One read every 2.0 s: wait {wait_s:.1} s")));
        }
        self.geometry_s = self.ship.time_s;
        Ok(piece)
    }

    fn reply(&mut self, command: &str, args: &Value) -> Option<Result<Value>> {
        let now_s = self.ship.time_s;
        let port = |side: &str| args[side].as_array().map(|port| port[1].as_u64().unwrap());
        Some(match command {
            "get_dock_status" => Ok(self.status()),
            "list_dock_ports" => self.within_reach(args).map(|dock| {
                let dock = &self.docks[dock];
                let side = |section: Value, count: u64| -> Vec<Value> {
                    let ports = (0..count).map(|n| json!({"port": [section, n], "mark": "ready", "facing": "up"}));
                    let offline = json!({"port": [section, 9], "mark": "offline", "facing": "down"});
                    ports.chain([offline]).collect()
                };
                json!({"ball_id": dock.id, "lanes": [{
                    "kind": dock.lane,
                    "ship_ports": side(json!(7), dock.ready[0]),
                    "target_ports": side(json!(dock.id), dock.ready[1])
                }]})
            }),
            "dock" => self.within_reach(args).map(|dock| {
                let pair = port("ship_port").zip(port("target_port")).map(|(a, b)| [a, b]);
                self.asked.push((now_s, pair));
                self.way_in = Some((dock, now_s, (self.docks[dock].closes)(pair)));
                if self.docks[dock].lane != "connect" {
                    self.ship.news.push((now_s + DOCKED_S, "dock_changed"));
                }
                json!({"ball_id": args["ball_id"], "issued": true, "pending": true})
            }),
            "cancel_docking" => {
                let cancelled = self.way_in.is_some();
                self.ended = self.status()["approach"].take();
                self.way_in = None;
                Ok(json!({"cancelled": cancelled}))
            }
            "undock" => self.docked.take().ok_or_else(|| refused("Not docked")).map(|_| {
                self.undocked_s = now_s;
                self.ship.news.push((now_s + FREE_S / 2.0, "dock_changed"));
                json!({"issued": true, "pending": false})
            }),
            "take_from_dock" | "list_dock_hold" => match self.docked {
                Some((dock, since)) if now_s >= since + HOLD_S || command == "list_dock_hold" => {
                    let hold = &mut self.docks[dock].hold;
                    if command == "take_from_dock" {
                        self.taken.append(hold);
                        return Some(Ok(json!({"issued": true, "pending": false})));
                    }
                    let items = hold.iter().map(|kind| json!({"item_id": 1, "quantity": 1, "type_name": kind}));
                    Ok(json!({"items": items.collect::<Vec<_>>()}))
                }
                _ => Err(refused("no_hold")),
            },
            "list_collision_objects" => {
                let object = |id: &str, kind: &str, boxes: u64, pieces: u64| {
                    json!({"ball_id": id, "type_name": kind, "boxes": boxes, "pieces": pieces, "gap": 0.0})
                };
                let mut objects = vec![
                    object("rocks", "Dungeon Decor", 0, 2_128), object("box", "Locker", 1, 0),
                ];
                objects.extend(self.inside.then(|| object("hull", "Old Hull", 15, 7_000)));
                self.geometry(json!({"count": objects.len(), "objects": objects}))
            }
            "get_collision_shapes" => {
                assert_eq!((&args["ball_id"], &args["max_triangles"]), (&json!("hull"), &json!(100)));
                self.geometry(json!({"objects": [{"ball_id": "hull"}], "truncated": true}))
            }
            "look_around" => {
                // Only a thin look shows a wall close by, and only a wide one what the hull would graze.
                let thin = args["width"] == 0.0;
                let look = |name: &str, direction: Vec3, distance: Option<f64>| {
                    json!({"name": name, "direction": direction, "distance": distance})
                };
                Ok(json!({"looks": [
                    look("ahead", [1.0, 0.0, 0.0], thin.then_some(5.0)),
                    look("up", [0.0, 1.0, 0.0], Some(if thin { 900.0 } else { 300.0 })),
                    look("left", [0.0, 0.0, 1.0], Some(600.0))
                ]}))
            }
            _ => return None,
        })
    }
}

impl GhostClient for CrecheGame {
    async fn call(&mut self, command: &str, mut arguments: Value) -> Result<Value> {
        self.settle();
        if command == "fly_to" {
            assert!(self.way_in.is_none(), "flew off in docking mode");
            if self.is_docked() {
                return Err(refused("The ship is docked: undock first (undock)"));
            }
            if self.short_flights > 0 {
                self.short_flights -= 1;
                arguments["distance"] = json!(300);
            }
        }
        let flown = self.ship.call(command, arguments.clone()).await;
        self.settle();
        if let Some((_, since)) = self.docked
            && command == "list_dock_hold"
        {
            self.ship.pass((since + HOLD_S - self.ship.time_s).max(0.0)).await;
        }
        let Some(reply) = self.reply(command, &arguments) else {
            let mut flown = flown?;
            if command == "get_flight_input"
                && (self.is_docked() || self.ship.time_s < self.undocked_s + FREE_S)
            {
                flown["suppressed"] = json!(true);
            }
            return Ok(flown);
        };
        flown.and(reply)
    }

    async fn call_batch(&mut self, calls: &[(&str, Value)]) -> Result<Vec<Result<Value>>> {
        let mut replies = self.ship.call_batch(calls).await?;
        self.settle();
        for (reply, (command, arguments)) in replies.iter_mut().zip(calls) {
            if let Some(own) = self.reply(command, arguments) {
                *reply = own;
            }
        }
        Ok(replies)
    }

    fn kept_temperature(&mut self) -> Option<&mut Option<KeptReply>> {
        self.ship.kept_temperature()
    }

    fn since_landing(&self) -> Option<Duration> {
        self.ship.since_landing()
    }

    fn holds_lease(&self) -> bool {
        self.ship.holds_lease()
    }

    async fn renew(&mut self, ttl_seconds: u32) -> Result<Value> {
        self.ship.renew(ttl_seconds).await
    }

    async fn wait_event(&mut self, names: &[&str], timeout: Duration) -> Result<Option<Value>> {
        self.ship.wait_event(names, timeout).await
    }
}

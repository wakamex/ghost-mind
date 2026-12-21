//! Test double for flying: a ship that moves the way the live one was measured to move, and casts.
//!
//! It turns onto a `fly_to` point in about 4 s, pushes along its nose at full from the first moment,
//! and gains and loses speed with a time constant of mass times inertia (3.7 s at 1,750 t). A Leap ends the guided flight, holds the nose
//! where it was and makes the game refuse `fly_to`, and its speed limit shows a second late. A read
//! takes 0.1 s and an order 0.25 s. Wrecks show within 300 km until they are looted, from 2.5 km.

use anyhow::{Result, anyhow};
use ghost_world::shapes::{Vec3, add, cross, dot, norm, normalize, scale, sub};
use gmind_client::{GameError, GhostClient, MockClient};
use serde_json::{Value, json};
use std::time::Duration;

const CRUISE_MPS: f64 = 77.7;
const TURN_RAD_S: f64 = 0.7;
const STEP_S: f64 = 0.01;
const CAST_FUEL_KG: f64 = 165.0;
const LOOT_REACH_M: f64 = 2_500.0;
pub(crate) const LEAP_ID: u64 = 102;

pub(crate) struct LeapGame {
    pub mock: MockClient,
    pub time_s: f64,
    pub position: Vec3,
    pub velocity: Vec3,
    pub nose: Vec3,
    pub leap_mps: f64,
    pub mass_kg: f64,
    pub capacitor_mj: f64,
    /// Time the daemon waits between ticks, charged to the reading each tick starts with.
    pub tick_s: f64,
    /// The game holds the ship, as it does for a while after a cast lands: it does not turn.
    pub held: bool,
    /// Centre and radius of a rock that casts a shadow away from a sun at the origin.
    pub rock: Option<(Vec3, f64)>,
    /// Time and position of every Leap engagement and release.
    pub engaged: Vec<(f64, Vec3)>,
    pub released: Vec<(f64, Vec3)>,
    pub stops: usize,
    pub refused_flights: usize,
    /// Where the ship was when each flight was ordered.
    pub flown_from: Vec<Vec3>,
    /// Length of the longest flight ordered.
    pub longest_flight_m: f64,
    pub fuel_kg: f64,
    /// Time an order takes to reach the ship.
    pub order_s: f64,
    /// Id, group and place of the wrecks to find and loot.
    pub wrecks: Vec<(&'static str, &'static str, Vec3)>,
    /// Ids looted, in order.
    pub looted: Vec<&'static str>,
    /// Closest the ship has come to a wreck.
    pub closest_m: f64,
    /// Points cast to, in order.
    pub casts: Vec<Vec3>,
    /// Control file in which someone asks for a stop as soon as a Leap engages.
    pub stop_file: Option<std::path::PathBuf>,
    plotted: Option<Vec3>,
    landed: bool,
    guided: Option<(Vec3, f64)>,
    last_end: Value,
}

impl LeapGame {
    /// A ship at rest at `position`, its nose `off_deg` degrees away from `target`.
    pub fn new(position: Vec3, target: Vec3, off_deg: f64) -> Self {
        let line = normalize(sub(target, position)).unwrap();
        let side = normalize(cross(line, [0.0, 1.0, 0.0])).unwrap();
        let off = off_deg.to_radians();
        let mut mock = MockClient::new();
        mock.set_default(
            "get_shell_status",
            json!({"shell_points": 2.0, "shell_points_cap": 100.0}),
        );
        for (command, reply) in [
            ("list_ships", json!({"ships": []})),
            ("get_dock_status", json!({"docked": false, "docking_mode": false})),
            ("directional_scan", json!({"issued": true})),
            ("list_cargo", json!({"items": []})),
            ("list_landmarks", json!({"landmarks": [{"kind": "Sun", "position": [0.0, 0.0, 0.0]}]})),
            ("list_abilities", json!({"ship_powered": true, "modules": [{"module_id": LEAP_ID, "name": "Leap", "online": true}]})),
            ("list_modules", json!({"modules": [
                {"module_id": LEAP_ID, "type_name": "Leap", "online": true, "slot_online": true},
                {"module_id": 103, "type_name": "Leap Twin Booster", "online": true, "slot_online": true},
                {"module_id": 104, "type_name": "Leap Twin Booster", "online": true, "slot_online": true},
                {"module_id": 105, "type_name": "Directional Scanner", "online": true, "slot_online": true}
            ]})),
        ] {
            mock.set_default(command, reply);
        }
        Self {
            mock,
            time_s: 0.0,
            position,
            velocity: [0.0; 3],
            nose: add(scale(line, off.cos()), scale(side, off.sin())),
            leap_mps: 6_996.0,
            mass_kg: 1_750_000.0,
            capacitor_mj: 250.0,
            tick_s: 0.0,
            held: false,
            rock: None,
            engaged: Vec::new(),
            released: Vec::new(),
            stops: 0,
            refused_flights: 0,
            flown_from: Vec::new(),
            longest_flight_m: 0.0,
            fuel_kg: 900.0,
            order_s: 0.25,
            wrecks: Vec::new(),
            looted: Vec::new(),
            closest_m: f64::INFINITY,
            casts: Vec::new(),
            stop_file: None,
            plotted: None,
            landed: false,
            guided: None,
            last_end: Value::Null,
        }
    }

    pub fn leaping(&self) -> bool {
        self.engaged.len() > self.released.len()
    }

    fn shaded(&self) -> bool {
        self.rock.is_none_or(|(centre, radius)| {
            let away_from_sun = normalize(centre).unwrap();
            let from_rock = sub(self.position, centre);
            let behind = dot(from_rock, away_from_sun);
            behind > 0.0 && norm(sub(from_rock, scale(away_from_sun, behind))) < radius
        })
    }

    fn end_flight(&mut self, why: &str) {
        if self.guided.take().is_some() {
            self.last_end = json!(why);
        }
    }

    fn end_leap(&mut self) {
        if self.leaping() {
            self.released.push((self.time_s, self.position));
        }
    }

    pub fn advance(&mut self, seconds: f64) {
        let tau = self.mass_kg * 2.1e-6;
        for _ in 0..(seconds / STEP_S).round() as usize {
            self.time_s += STEP_S;
            let mut push = [0.0; 3];
            if self.leaping() {
                push = scale(self.nose, self.leap_mps);
                self.capacitor_mj -= 2.0 * STEP_S;
                if self.capacitor_mj <= 0.0 {
                    self.end_leap();
                }
            } else if let Some((target, gap)) = self.guided {
                let to = sub(target, self.position);
                let line = normalize(to).unwrap_or(self.nose);
                if !self.held {
                    self.nose = turned(self.nose, line, TURN_RAD_S * STEP_S);
                }
                let closing = dot(self.velocity, line);
                if norm(to) <= gap + closing.max(0.0) * tau {
                    if norm(self.velocity) < 5.0 {
                        self.end_flight("arrived");
                    }
                } else if dot(self.nose, line) > 0.99 {
                    push = scale(self.nose, CRUISE_MPS);
                }
            }
            if !self.leaping() {
                self.capacitor_mj = (self.capacitor_mj + 2.0 * STEP_S).min(250.0);
            }
            self.velocity =
                add(self.velocity, scale(sub(push, self.velocity), STEP_S / tau));
            self.position = add(self.position, scale(self.velocity, STEP_S));
            for (_, _, wreck) in &self.wrecks {
                self.closest_m = self.closest_m.min(norm(sub(*wreck, self.position)));
            }
        }
    }

    /// Where a ball is, and its radius.
    fn ball(&self, id: &str) -> Option<(Vec3, f64)> {
        match id {
            "rock-1" => self.rock,
            _ => self.wrecks.iter().find(|w| w.0 == id).map(|w| (w.2, 0.0)),
        }
    }

    fn reply(&mut self, command: &str, args: &Value) -> Option<Result<Value>> {
        let ship_speed = norm(self.velocity);
        let at = |axis: &str| args[axis].as_f64().unwrap();
        Some(Ok(match command {
            "fly_to" => {
                if self.leaping() {
                    self.refused_flights += 1;
                    return Some(Err(anyhow!(GameError::new(
                        -32000,
                        "client",
                        "The Leap is engaged: release it with stop or deactivate_module",
                    ))));
                }
                let point = [at("x"), at("y"), at("z")];
                self.flown_from.push(self.position);
                self.longest_flight_m = self.longest_flight_m.max(norm(sub(point, self.position)));
                let gap = args["distance"].as_f64().filter(|d| *d > 0.0).unwrap_or(500.0);
                self.guided = Some((point, gap));
                self.last_end = Value::Null;
                json!({"issued": true})
            }
            "activate_module" => {
                assert_eq!(args["module_id"], json!(LEAP_ID));
                self.end_flight("leap engaged: the Leap holds the throttle at full; release it with deactivate_module or stop");
                self.engaged.push((self.time_s, self.position));
                if let Some(ref file) = self.stop_file {
                    crate::daemon::write_stop_request(file, "test").unwrap();
                }
                json!({"active": true, "issued": true})
            }
            "deactivate_module" => {
                self.end_leap();
                json!({"issued": true})
            }
            "stop" => {
                self.stops += 1;
                self.end_leap();
                self.end_flight("stopped");
                json!({"issued": true})
            }
            "get_ship_state" => json!({
                "in_space": true,
                "ball_id": "self-1",
                "solar_system_id": 30_000_001,
                "position": self.position,
                "velocity": self.velocity,
                "speed": ship_speed,
                "max_speed": if self.leaping() && self.time_s > self.engaged[self.engaged.len() - 1].0 + 1.0 {
                    self.leap_mps
                } else {
                    CRUISE_MPS
                },
                "radius": 28.3
            }),
            "get_flight_input" => json!({
                "forward": self.nose,
                "velocity": self.velocity,
                "suppressed": false,
                "guided": {"flight": self.guided.map(|_| "fly_to"), "last_end": self.last_end}
            }),
            "get_ship_stats" => json!({"sections": [{"stats": [
                {"label": "Mass", "value": self.mass_kg},
                {"label": "Inertia Modifier", "value": 2.1}
            ]}]}),
            "get_cast_quote" => json!({
                "arrival": 1.0, "castable": true, "cooldown_s": 0.0, "landing_spread": 8.2,
                "fuel_kg": CAST_FUEL_KG, "fuel_held_kg": self.fuel_kg, "fuel_short": false
            }),
            "cast_plot" => {
                self.plotted = Some([at("x"), at("y"), at("z")]);
                self.landed = false;
                json!({"aligning": true})
            }
            "cast_commit" => {
                let point = self.plotted.take().expect("a cast is plotted before it is committed");
                (self.position, self.velocity, self.landed) = (point, [0.0; 3], true);
                self.fuel_kg -= CAST_FUEL_KG;
                self.casts.push(point);
                json!({"committed": true, "charge_s": 13.9})
            }
            "get_cast_status" => json!({
                "arrival": self.landed.then(|| json!({"outcome": "arrived", "off_m": 0.0})),
                "charging": false,
                "phase": null,
                "plot": self.plotted.map(|_| json!({"aligned": true, "off_rad": 0.0}))
            }),
            "get_vitals" => json!({
                "hull_hp": 2_100.0, "hull_damage": 0.0, "fuel": self.fuel_kg,
                "capacitor": self.capacitor_mj, "capacitor_capacity": 250.0
            }),
            "get_temperature" if self.shaded() => {
                json!({"external": 2.7, "internal": 150.0, "overheat_at": 500.0})
            }
            "get_temperature" => json!({"external": 560.0, "internal": 480.0, "overheat_at": 500.0}),
            "list_nearby" => {
                let near = self.rock.and_then(|(centre, radius)| {
                    let distance = norm(sub(centre, self.position)) - radius;
                    (distance <= args["distance"].as_f64()?).then(|| json!({
                        "ball_id": "rock-1", "category_name": "Asteroid", "group_name": "Asteroid",
                        "type_name": "Silicate", "distance": distance
                    }))
                });
                json!({"objects": near.into_iter().collect::<Vec<Value>>()})
            }
            "list_overview" => {
                let near = self.wrecks.iter().filter_map(|&(id, group, position)| {
                    let distance = norm(sub(position, self.position));
                    let kind = if group == "Wreck" { "Spilled Cargo" } else { "Miner Wreck" };
                    (distance <= 300_000.0 && !self.looted.contains(&id)).then(|| json!({
                        "ball_id": id, "group_name": group, "type_name": kind,
                        "distance": distance, "lootable": true
                    }))
                });
                json!({"objects": near.collect::<Vec<Value>>()})
            }
            "loot" => {
                let id = args["ball_id"].as_str().unwrap();
                let &(id, _, position) = self.wrecks.iter().find(|w| w.0 == id).unwrap();
                if norm(sub(position, self.position)) > LOOT_REACH_M {
                    return Some(Err(anyhow!(GameError::new(-32000, "too_far", "too far to loot"))));
                }
                self.looted.push(id);
                json!({"contents": ["Feral Data"]})
            }
            "get_direction" => {
                let (centre, radius) = self.ball(args["ball_id"].as_str().unwrap()).unwrap();
                let to = sub(centre, self.position);
                json!({"direction": normalize(to), "centre_distance": norm(to), "distance": norm(to) - radius})
            }
            _ => return None,
        }))
    }
}

/// `from` rotated toward `to` by at most `angle`.
fn turned(from: Vec3, to: Vec3, angle: f64) -> Vec3 {
    let off = dot(from, to).clamp(-1.0, 1.0).acos();
    let across = normalize(sub(to, scale(from, dot(from, to))));
    match across {
        Some(across) if off > angle => add(scale(from, angle.cos()), scale(across, angle.sin())),
        _ => to,
    }
}

impl GhostClient for LeapGame {
    async fn call(&mut self, command: &str, arguments: Value) -> Result<Value> {
        let read = command.starts_with("get_") || command.starts_with("list_");
        self.advance(if read { 0.1 } else { self.order_s });
        match self.reply(command, &arguments) {
            Some(reply) => reply,
            None => self.mock.call(command, arguments).await,
        }
    }

    async fn call_batch(&mut self, calls: &[(&str, Value)]) -> Result<Vec<Result<Value>>> {
        let starts_tick = calls.iter().any(|(command, _)| *command == "get_vitals");
        self.advance(if starts_tick { 0.1 + self.tick_s } else { 0.1 });
        let mut replies = Vec::new();
        for (command, arguments) in calls {
            replies.push(match self.reply(command, arguments) {
                Some(reply) => reply,
                None => self.mock.call(command, arguments.clone()).await,
            });
        }
        Ok(replies)
    }

    fn holds_lease(&self) -> bool {
        self.mock.holds_lease()
    }

    async fn renew(&mut self, ttl_seconds: u32) -> Result<Value> {
        self.mock.renew(ttl_seconds).await
    }

    async fn wait_event(&mut self, _names: &[&str], timeout: Duration) -> Result<Option<Value>> {
        self.advance(timeout.as_secs_f64());
        Ok(None)
    }
}

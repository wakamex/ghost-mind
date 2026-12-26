//! A course that weaves, and the target's side of a spar (see [`crate::spar`]).
//!
//! A slug flies at some 8 km/s, so from 40 km it is 5 s on its way, and the shooter aims where the ship would be by then
//! if it flew on as it did. A ship that turns to the other side at a moment that the shooter cannot foresee is elsewhere
//! by then. Each leg of a weave lasts, by chance, between one and two times that flight, and turns by 30° from the way that
//! the ship runs unless the mission says otherwise. In the simulated game, shorter legs or wider turns left the ship too
//! little time at speed between its turns.

use crate::daemon::parse_combat_game_message;
use crate::exec::ExecContext;
use crate::exec::escape::break_off;
use crate::exec::nav::order_flight;
use crate::exec::pace::wait_out;
use crate::guard::next_escape_seed;
use crate::resolve::parse_vec3;
use crate::safety::SafetySnapshot;
use crate::spar::{Message, Talk};
use anyhow::{Context, Result};
use ghost_world::shapes::{Vec3, add, cross, dot, norm, normalize, scale, sub};
use gmind_client::GhostClient;
use serde_json::{Value, json};
use std::time::Duration;
use tokio::time::Instant;

/// How far the ship is sent on each leg, which it does not reach before the leg is over.
const LEG_POINT_M: f64 = 20_000.0;
/// How often the step looks around and reads its messages.
const LOOK: Duration = Duration::from_secs(1);
/// How long after a slug's flight the game has told of its hit.
const TOLD_WITHIN_S: f64 = 1.5;

pub struct WeaveParams<'a> {
    /// The peer who speaks for the shooter.
    pub with: &'a str,
    /// The shooter's pilot, as the game lists their ship and names them in the messages of their hits.
    pub pilot: &'a str,
    pub min_hull: f64,
    pub max_hits: usize,
    pub max_slug_damage: f64,
    /// How long each consent holds.
    pub consent: Duration,
    /// How long the step waits for the shooter to ask.
    pub watch: Duration,
    /// How far each leg turns from the way that the ship runs, in degrees. With 0 it flies straight across.
    pub weave_deg: f64,
    pub slug_speed_mps: f64,
}

/// A course that weaves: legs to either side of the way that the ship runs, across the line from a shooter, each as long
/// as chance has it.
pub struct Weave {
    random: u64,
    /// How far each leg turns to its side, as the tangent of the angle.
    tilt: f64,
    /// The side of the leg under way, 1 or -1, and when it is over.
    leg: Option<(f64, Instant)>,
}

impl Weave {
    /// Legs that turn by `weave_deg` to either side, or none with 0.
    pub fn new(seed: u64, weave_deg: f64) -> Self {
        Self { random: seed | 1, tilt: weave_deg.clamp(0.0, 80.0).to_radians().tan(), leg: None }
    }

    /// A number from 0 to 1 that the shooter cannot foresee.
    fn chance(&mut self) -> f64 {
        let mut x = self.random;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.random = x;
        (x >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Where the ship flies on the next leg, once the leg under way is over: far along `run`, turned to the other side than
    /// before, across `sight`, the line from the shooter to the ship. The leg lasts between one and two times `flight_s`,
    /// the time that a slug takes to the ship.
    pub fn next_leg(&mut self, now: Instant, here: Vec3, run: Vec3, sight: Vec3, flight_s: f64) -> Option<Vec3> {
        if self.leg.is_some_and(|(_, ends)| now < ends) {
            return None;
        }
        let heads = self.chance() < 0.5;
        let side = match self.leg {
            Some((side, _)) => -side,
            None if heads => 1.0,
            None => -1.0,
        };
        let leg_s = flight_s.max(0.0) * (1.0 + self.chance());
        self.leg = Some((side, now + Duration::from_secs_f64(leg_s)));
        let run = normalize(run)?;
        let across = normalize(cross(run, sight)).or_else(|| perpendicular(run))?;
        let way = normalize(add(run, scale(across, side * self.tilt)))?;
        Some(add(here, scale(way, LEG_POINT_M)))
    }
}

/// A direction square to `way`.
pub(crate) fn perpendicular(way: Vec3) -> Option<Vec3> {
    normalize(cross(way, [0.0, 0.0, 1.0])).or_else(|| normalize(cross(way, [0.0, 1.0, 0.0])))
}

/// What the step knows of the spar.
struct Sparring<'a> {
    params: &'a WeaveParams<'a>,
    /// The ship's own ball id.
    ship: String,
    /// The shooter's ball id, once they asked.
    shooter: Option<Value>,
    weave: Weave,
    /// The axis about which the ship circles the shooter, so that it stays as far from them.
    axis: Option<Vec3>,
    /// The time of the game's last message that the step has read, by the game's clock.
    read_to: Option<f64>,
    /// The ship's injuries when the spar began.
    injuries: Option<f64>,
    hits: usize,
    slugs: u32,
    /// The distance to the shooter, the ship's speed, and its speed across the shooter's line of sight, at the last
    /// look.
    seen: Option<(f64, f64, f64)>,
    /// Where the ship was at the last look, and the way to the shooter.
    place: Option<(Vec3, Vec3)>,
}

/// The slug that the target agreed to last, while the spar waits for it.
struct Pending {
    slug: u32,
    /// Until when the consent holds, by this side's clock.
    until_s: f64,
    /// The hull points left when the ship agreed to it.
    hull: f64,
    /// When the shooter told that they fired it.
    fired: Option<Instant>,
    /// What the game told of it: whether it hit, and the damage.
    told: Option<(bool, f64, String)>,
    /// The ship at the shot, as `Sparring::seen`.
    seen: Option<(f64, f64, f64)>,
}

/// The target's side of a spar: see `weave` in the mission steps.
pub async fn execute_weave(
    client: &mut impl GhostClient,
    params: &WeaveParams<'_>,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    let messenger = ctx.options.messenger.clone().context("a spar needs gmind comms")?;
    let mut talk = Talk::new(messenger.as_ref(), params.with, None);
    let state = client.call("get_ship_state", json!({})).await?;
    let ship = state["ball_id"].as_str().context("the game does not tell the ship's ball id")?.to_owned();
    let mut sparring = Sparring {
        params,
        ship,
        shooter: None,
        weave: Weave::new(next_escape_seed(), params.weave_deg),
        axis: None,
        read_to: None,
        injuries: None,
        hits: 0,
        slugs: 0,
        seen: None,
        place: None,
    };
    let mut stopped = false;
    let ended = sparring.spar(client, &mut talk, &mut stopped, ctx).await;
    let _ = client.call("stop", json!({})).await;
    let why = match &ended {
        Ok(why) => why.clone(),
        Err(err) => format!("{err:#}"),
    };
    if !stopped && let Some(session) = talk.session.clone() {
        let _ = talk.send(&Message::Stop { session, why: why.clone() }).await;
    }
    let summary = json!({"slugs": sparring.slugs, "hits": sparring.hits, "weave_deg": params.weave_deg, "ended": why});
    if let Some(ref sink) = ctx.options.log {
        sink.write("decision", "weave_summary", summary.clone());
    }
    ended?;
    if sparring.slugs == 0 {
        anyhow::bail!("weave agreed to no slug: {why}");
    }
    Ok(summary)
}

impl Sparring<'_> {
    /// Waits for the shooter to ask, and agrees to one slug after another while all is well. Returns why the spar ended.
    async fn spar(
        &mut self,
        client: &mut impl GhostClient,
        talk: &mut Talk<'_>,
        stopped: &mut bool,
        ctx: &mut ExecContext<'_>,
    ) -> Result<String> {
        let began = Instant::now();
        let shooter = loop {
            let snap = self.look(client, ctx).await?;
            if let Some(why) = self.is_wrong(&snap, ctx) {
                return Ok(why);
            }
            let asks = talk.new_messages().await?;
            if let Some(Message::Ask { session, shooter }) = asks.into_iter().last() {
                talk.session = Some(session);
                break shooter;
            }
            if began.elapsed() >= self.params.watch {
                return Ok(format!("{} did not ask", self.params.with));
            }
            wait_out(client, LOOK).await;
        };
        self.shooter = Some(json!(shooter));
        // From here the shooter's lock and hits are no attack, and the loop knows after the step whose they were.
        ctx.limits.spars_with = Some(shooter.clone());
        ctx.options.progress.set(&json!({"spars_with": shooter}));
        let session = talk.session.clone().unwrap_or_default();
        let mut pending: Option<Pending> = None;
        // Why the shooter ended the spar, while the step waits for what the game tells of the last slug.
        let mut ending = None;
        loop {
            let snap = self.look(client, ctx).await?;
            if let Some(why) = self.is_wrong(&snap, ctx) {
                return Ok(why);
            }
            for (hit, damage, text) in self.new_hits(client).await {
                let is_theirs = is_from(&text, self.params.pilot);
                match pending.as_mut() {
                    Some(slug) if is_theirs && slug.told.is_none() => slug.told = Some((hit, damage, text)),
                    _ => {
                        let reasons = [format!("shot at without a consent: {text}")];
                        return Err(break_off(client, "aborted while weaving", &reasons).await);
                    }
                }
            }
            for message in talk.new_messages().await? {
                match message {
                    Message::Stop { why, .. } => {
                        *stopped = true;
                        ending = Some(format!("{} ended the spar: {why}", self.params.with));
                    }
                    Message::Shot { slug, .. } => match pending.as_mut() {
                        Some(pending) if pending.slug == slug => {
                            pending.fired.get_or_insert_with(Instant::now);
                            pending.seen = pending.seen.or(self.seen);
                        }
                        // The word of a slug that the game has told of already.
                        Some(pending) if slug < pending.slug => {}
                        _ => return Ok(format!("{} told of slug {slug}, which this ship did not agree to", self.params.with)),
                    },
                    _ => {}
                }
            }
            let flight_s = self.seen.map_or(0.0, |(range_m, ..)| range_m / self.params.slug_speed_mps);
            let now_s = talk.now_s();
            if let Some(last) = &pending {
                let is_due = last.fired.is_some_and(|fired| fired.elapsed().as_secs_f64() >= flight_s + TOLD_WITHIN_S);
                let never = ending.is_some() && last.fired.is_none();
                if last.told.is_none() && !is_due && !never {
                    if last.fired.is_none() && now_s >= last.until_s + flight_s + TOLD_WITHIN_S {
                        return Ok(format!("{} fired no slug while the consent held", self.params.with));
                    }
                    self.fly(client, flight_s).await;
                    wait_out(client, LOOK).await;
                    continue;
                }
                if last.fired.is_some() || last.told.is_some() {
                    self.log_slug(last, &snap, ctx);
                }
                if last.told.as_ref().is_some_and(|(hit, ..)| *hit) {
                    self.hits += 1;
                }
                // By the game's message of the hit, or by the hull points that it took, whichever is more.
                let told = last.told.as_ref().map_or(0.0, |(_, damage, _)| *damage);
                let took = told.max(last.hull - (snap.hull_hp - snap.hull_damage));
                if took > self.params.max_slug_damage {
                    return Ok(format!("a slug did {took:.0} damage, more than {:.0}", self.params.max_slug_damage));
                }
            }
            if let Some(why) = ending {
                return Ok(why);
            }
            if let Some(why) = self.is_unwell(&snap) {
                return Ok(why);
            }
            let slug = pending.as_ref().map_or(1, |last| last.slug + 1);
            let until_s = now_s + self.params.consent.as_secs_f64();
            let ship = self.ship.clone();
            let (hull, injuries) = (snap.hull_hp - snap.hull_damage, snap.shell_points);
            let consent = Message::Consent { session: session.clone(), slug, ship, shooter: shooter.clone(), until_s, hull, injuries };
            talk.send(&consent).await?;
            self.slugs = slug;
            pending = Some(Pending { slug, until_s, hull, fired: None, told: None, seen: None });
            self.fly(client, flight_s).await;
            wait_out(client, LOOK).await;
        }
    }

    /// Looks after the ship as any step does, but for the shooter's hits, and sees where the shooter is.
    async fn look(&mut self, client: &mut impl GhostClient, ctx: &mut ExecContext<'_>) -> Result<SafetySnapshot> {
        let snap = ctx.look(client, "weaving").await?;
        self.injuries.get_or_insert(snap.shell_points);
        if let Some(shooter) = self.shooter.clone() {
            self.see(client, &shooter).await;
        }
        Ok(snap)
    }

    /// Reads how far the shooter is and how the ship moves across their line of sight.
    async fn see(&mut self, client: &mut impl GhostClient, shooter: &Value) {
        let calls = [("get_ship_state", json!({})), ("get_direction", json!({"ball_id": shooter}))];
        let mut replies = client.call_batch(&calls).await.unwrap_or_default().into_iter().flatten();
        let Some((state, way)) = replies.next().zip(replies.next()) else { return };
        let read = parse_vec3(&state["velocity"]).zip(parse_vec3(&way["direction"])).zip(way["centre_distance"].as_f64());
        let (Some(((velocity, to_shooter), range_m)), Some(here)) = (read, parse_vec3(&state["position"])) else { return };
        self.place = Some((here, to_shooter));
        let along = dot(velocity, to_shooter);
        let crossing = norm(sub(velocity, scale(to_shooter, along)));
        self.seen = Some((range_m, norm(velocity), crossing));
        if self.axis.is_none() {
            self.axis = normalize(cross(to_shooter, velocity)).or_else(|| perpendicular(to_shooter));
        }
    }

    /// Flies the next leg when the one under way is over: around the shooter, across their line of sight.
    async fn fly(&mut self, client: &mut impl GhostClient, flight_s: f64) {
        let (Some((here, to_shooter)), Some(axis)) = (self.place, self.axis) else { return };
        let sight = scale(to_shooter, -1.0);
        let run = cross(axis, sight);
        if let Some([x, y, z]) = self.weave.next_leg(Instant::now(), here, run, sight, flight_s) {
            let _ = order_flight(client, json!({"x": x, "y": y, "z": z, "distance": 0.0, "go_around": false})).await;
        }
    }

    /// The game's messages of hits on the ship since the last call: whether each hit, its damage, and its text.
    async fn new_hits(&mut self, client: &mut impl GhostClient) -> Vec<(bool, f64, String)> {
        let told = client.call("list_game_messages", json!({"limit": 50})).await.unwrap_or_default();
        let messages = told["messages"].as_array().cloned().unwrap_or_default();
        let last = messages.iter().filter_map(|message| message["time"].as_f64()).fold(None, |last: Option<f64>, at| {
            Some(last.map_or(at, |last| last.max(at)))
        });
        // What came before the step began is not of the spar.
        let Some(read_to) = self.read_to.replace(last.unwrap_or(0.0).max(self.read_to.unwrap_or(0.0))) else {
            return Vec::new();
        };
        let new = messages.iter().filter(|message| message["time"].as_f64().is_some_and(|at| at > read_to));
        new.filter_map(parse_combat_game_message)
            .filter(|told| told["direction"] == "taken")
            .map(|told| (told["hit"] == true, told["damage"].as_f64().unwrap_or(0.0), told["text"].as_str().unwrap_or_default().to_owned()))
            .collect()
    }

    /// Why the spar ends before the next consent: sunlight, a player ship in view that is neither a friend's nor the
    /// shooter's, or a shooter whose ship is not the one that asked.
    fn is_wrong(&self, snap: &SafetySnapshot, ctx: &ExecContext<'_>) -> Option<String> {
        if !snap.is_shaded(ctx.options.limits.sunlit_k) {
            return Some("the ship is in sunlight".into());
        }
        let pilot = self.params.pilot;
        if let Some(stranger) = stranger(snap, pilot) {
            return Some(stranger);
        }
        let shooter = self.shooter.as_ref()?.as_str().unwrap_or_default();
        let mut players = snap.all_players.iter().chain(&snap.friends);
        match players.find(|ship| ship.ball_id == shooter) {
            None => Some(format!("the ship that asked for the spar is not in view, for {pilot}")),
            Some(ship) if !ship.name.eq_ignore_ascii_case(pilot) => Some(format!("{} flies the ship that asked", ship.name)),
            Some(_) => None,
        }
    }

    /// Why the ship agrees to no more slugs: as many hits as it takes, too few hull points left, or a new injury.
    fn is_unwell(&self, snap: &SafetySnapshot) -> Option<String> {
        let hull = snap.hull_hp - snap.hull_damage;
        let first = self.injuries.unwrap_or(snap.shell_points);
        if self.hits >= self.params.max_hits {
            Some(format!("{} hits", self.hits))
        } else if hull < self.params.min_hull {
            Some(format!("{hull:.0} hull points left"))
        } else if snap.shell_points > first {
            Some(format!("injuries, {:.0} from {first:.0}", snap.shell_points))
        } else {
            None
        }
    }

    /// Logs what a slug did to the ship.
    fn log_slug(&self, slug: &Pending, snap: &SafetySnapshot, ctx: &ExecContext<'_>) {
        let Some(ref sink) = ctx.options.log else { return };
        let (range_m, speed_mps, crossing_mps) = slug.seen.or(self.seen).map_or((None, None, None), |(r, s, c)| (Some(r), Some(s), Some(c)));
        let (hit, damage, text) = slug.told.clone().map_or((false, 0.0, None), |(hit, damage, text)| (hit, damage, Some(text)));
        sink.write("decision", "weave_slug", json!({
            "slug": slug.slug,
            "fired": slug.fired.is_some(),
            "range_m": range_m,
            "speed_mps": speed_mps,
            "crossing_mps": crossing_mps,
            "weave_deg": self.params.weave_deg,
            "hit": hit,
            "damage": damage,
            "text": text,
            "hull_left": snap.hull_hp - snap.hull_damage,
            "injuries": snap.shell_points,
        }));
    }
}

/// A player ship in view that is neither a friend's nor flown by `pilot`, the other side of a spar, with its distance.
pub(crate) fn stranger(snap: &SafetySnapshot, pilot: &str) -> Option<String> {
    let ship = snap.all_players.iter().find(|ship| !ship.name.eq_ignore_ascii_case(pilot))?;
    Some(format!("{} in view, {:.0} km away", ship.label(), ship.distance_m / 1000.0))
}

/// Whether the game's message of a shot at the ship names `pilot` as the one who fired, as in "41 from Pilot [TAG] -
/// Railgun - Hits" or "Pilot [TAG] misses you".
fn is_from(text: &str, pilot: &str) -> bool {
    let who = match text.split_once(" from ") {
        Some((_, by)) => by.split(" - ").next(),
        None => text.split_once(" misses").map(|(who, _)| who),
    };
    let name = who.unwrap_or_default().split(" [").next().unwrap_or_default().trim();
    !pilot.is_empty() && name.eq_ignore_ascii_case(pilot)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exec::gun_game::{Gun, NPC_RADIUS_M, Npc};
    use crate::exec::leap_game::{LeapGame, RAILGUN_ID, SECOND_RAILGUN_ID};
    use crate::runner::{RunOptions, execute_step};
    use crate::spar::mailbox::{self, Post};
    use crate::telemetry::LogSink;
    use std::cell::{Cell, RefCell};
    use std::rc::Rc;
    use std::sync::{Arc, Mutex};

    const SHOOTER: Vec3 = [500_000.0, 0.0, 0.0];
    /// The pilots, of whom the game lists the shooter's ship by name.
    const GUNNER: &str = "Gunner";
    const PARTNER: &str = "Partner";
    const PARTNER_SHIP: &str = "partner-ship";

    /// The shooter's game and the target's, `range_m` apart in the shade of one rock.
    fn games(range_m: f64) -> (LeapGame, LeapGame) {
        let rock = Some((sub(SHOOTER, [90_000.0, 0.0, 0.0]), 60_000.0));
        let target = add(SHOOTER, [0.0, range_m, 0.0]);
        let mut shooter = LeapGame::new(SHOOTER, [0.0; 3], 0.0);
        (shooter.rock, shooter.gun, shooter.ship.id) = (rock, Some(Gun::default()), GUNNER);
        let mut ship = Npc::new(PARTNER_SHIP, "Reflex", target);
        (ship.pilot, ship.hull, ship.seen_s) = (Some(PARTNER), 5_000.0, Some(-10.0));
        shooter.npcs = vec![ship];
        let mut partner = LeapGame::new(target, [0.0; 3], 0.0);
        // A gun of its own, which it leaves off, holds the game's messages.
        (partner.rock, partner.gun, partner.ship.id) = (rock, Some(Gun::default()), PARTNER_SHIP);
        partner.players = vec![(GUNNER, SHOOTER, [0.0; 3])];
        (shooter, partner)
    }

    /// Plays each ship in the other's game: where it is, and each slug of the shooter's that meets the target, which it
    /// tells from where the target is as the slug passes.
    struct Couple {
        shooter: Rc<RefCell<LeapGame>>,
        partner: Rc<RefCell<LeapGame>>,
        /// When each slug left the gun, where from, and how it flies.
        flying: Vec<(f64, Vec3, Vec3)>,
        fired: usize,
        last_s: f64,
    }

    impl Couple {
        fn step(&mut self) {
            let (mut a, mut b) = (self.shooter.borrow_mut(), self.partner.borrow_mut());
            a.catch_up();
            b.catch_up();
            let now_s = a.time_s;
            let (here, velocity) = (b.position, b.velocity);
            (a.npcs[0].from, a.npcs[0].velocity) = (sub(here, scale(velocity, now_s)), velocity);
            b.players[0] = (GUNNER, sub(a.position, scale(a.velocity, b.time_s)), a.velocity);
            let ship_velocity = a.velocity;
            let gun = a.gun.as_mut().unwrap();
            // As in the gun's own game, a slug leaves as long after the order as the gun's `launch_s` says, along the
            // last aim by then.
            let launch_s = gun.launch_s;
            let left = gun.shots[self.fired..].iter().take_while(|(at_s, ..)| at_s + launch_s <= now_s).count();
            for &(at_s, aim, from) in &gun.shots[self.fired..self.fired + left] {
                let muzzle = add(from, scale(ship_velocity, launch_s));
                self.flying.push((at_s + launch_s, muzzle, add(scale(aim, 8_000.0), ship_velocity)));
            }
            self.fired += left;
            gun.hits.retain(|(_, id)| *id != PARTNER_SHIP);
            let damage = gun.damage;
            let mut hits = Vec::new();
            self.flying.retain(|&(leaves_s, muzzle, slug)| {
                let from_s = self.last_s.max(leaves_s);
                if now_s <= from_s {
                    return true;
                }
                // Where the slug is from the target, which moves as it does now, over the time since the last step.
                let apart = sub(add(muzzle, scale(slug, from_s - leaves_s)), add(here, scale(velocity, from_s - now_s)));
                let closing = sub(slug, velocity);
                let nearest_s = (-dot(apart, closing) / dot(closing, closing)).clamp(0.0, now_s - from_s);
                if norm(add(apart, scale(closing, nearest_s))) <= NPC_RADIUS_M {
                    hits.push(from_s + nearest_s);
                    return false;
                }
                (now_s - leaves_s) * 8_000.0 < 45_000.0
            });
            for hit_s in hits {
                a.gun.as_mut().unwrap().told.push((hit_s + 0.2, format!("{damage} to Reflex - Railgun - Hits")));
                a.npcs[0].hull -= damage;
                b.ship.hull_damage += damage;
                let told = format!("{damage} from {GUNNER} [TAG] - Railgun - Hits");
                b.tell_of_hit(&told);
                b.gun.as_mut().unwrap().told.push((hit_s + 0.2, told));
            }
            self.last_s = now_s;
        }
    }

    /// What one side of a spar ended with, what it logged, what it sent with the times, and the progress that it kept.
    struct Side {
        out: Result<Value>,
        logged: Vec<Value>,
        sent: Vec<(f64, Message)>,
        progress: Value,
        /// How often the side's game was called with each command.
        calls: std::collections::HashMap<String, usize>,
    }

    impl Side {
        fn named(&self, name: &str) -> Vec<Value> {
            self.logged.iter().filter(|line| line["name"] == name).map(|line| line["payload"].clone()).collect()
        }

        fn ended(&self) -> String {
            self.out.as_ref().map_or_else(|err| format!("{err:#}"), |out| out["ended"].as_str().unwrap_or_default().into())
        }
    }

    type Lost = Option<fn(&Message) -> bool>;

    /// Runs both sides of a spar `range_m` apart, the drill with `drill` among its fields and the weave with `weave`,
    /// while the post loses what the shooter sends that `lost.0` says and what the target sends that `lost.1` says.
    async fn spar(range_m: f64, drill: Value, weave: Value, lost: (Lost, Lost)) -> (Side, Side) {
        spar_in(games(range_m), drill, weave, |ours, theirs| (ours.lost, theirs.lost) = lost).await
    }

    /// Runs both sides of a spar in these games, as [`spar`] does, with what `post` changes in the shooter's post and
    /// the target's.
    async fn spar_in(
        games: (LeapGame, LeapGame),
        drill: Value,
        weave: Value,
        post: impl FnOnce(&mut Post, &mut Post),
    ) -> (Side, Side) {
        let (mut shooter, mut partner) = games;
        let (ours, theirs) = mailbox::pair();
        post(&mut ours.out.lock().unwrap(), &mut theirs.out.lock().unwrap());
        let posts = (Arc::clone(&ours.out), Arc::clone(&theirs.out));
        let dir = tempfile::tempdir().unwrap();
        let paths = (dir.path().join("shooter.ndjson"), dir.path().join("partner.ndjson"));
        let sinks = (LogSink::spawn(&paths.0, "gmind-test").unwrap(), LogSink::spawn(&paths.1, "gmind-test").unwrap());
        let options = |sink: &LogSink, post: mailbox::Mailbox| RunOptions {
            log: Some(sink.clone()),
            messenger: Some(Arc::new(post)),
            ..RunOptions::default()
        };
        let options = (options(&sinks.0, ours), options(&sinks.1, theirs));
        let step = |kind: &str, with: &str, pilot: &str, more: Value| {
            let mut step = json!({"do": kind, "spar": {"with": with, "pilot": pilot, "min_hull": 1_000.0, "max_slug_damage": 600.0}});
            step.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
            serde_json::from_value::<crate::step::Step>(step).unwrap()
        };
        let steps = (step("kite_drill", "partner", PARTNER, drill), step("weave", "gunner", GUNNER, weave));
        let outs = shooter
            .share(async |mut a| {
                partner
                    .share(async |mut b| {
                        let ended = Cell::new(0);
                        let done = &ended;
                        let mut couple = Couple { shooter: a.game(), partner: b.game(), flying: Vec::new(), fired: 0, last_s: 0.0 };
                        let drills = async {
                            let out = Box::pin(execute_step(&mut a, &steps.0, 0.0, &options.0)).await;
                            done.set(done.get() + 1);
                            out
                        };
                        let weaves = async {
                            let out = Box::pin(execute_step(&mut b, &steps.1, 0.0, &options.1)).await;
                            done.set(done.get() + 1);
                            out
                        };
                        let coupled = async move {
                            while done.get() < 2 {
                                couple.step();
                                tokio::time::sleep(Duration::from_millis(50)).await;
                            }
                        };
                        let both = async { tokio::join!(drills, weaves, coupled) };
                        let (a_out, b_out, ()) = tokio::time::timeout(Duration::from_secs(3_600), both)
                            .await
                            .expect("a spar ends within an hour");
                        (a_out, b_out)
                    })
                    .await
            })
            .await;
        let side = |out, game: &LeapGame, sink: &LogSink, path: &std::path::Path, post: &Arc<Mutex<Post>>, options: &RunOptions| {
            sink.flush();
            let log = std::fs::read_to_string(path).unwrap();
            let logged = log.lines().map(|line| serde_json::from_str(line).unwrap()).collect();
            let sent = post.lock().unwrap().sent.iter().map(|(at_s, body)| (*at_s, Message::read(body).unwrap())).collect();
            Side { out, logged, sent, progress: options.progress.value(), calls: game.calls.clone() }
        };
        let shooter = side(outs.0, &shooter, &sinks.0, &paths.0, &posts.0, &options.0);
        (shooter, side(outs.1, &partner, &sinks.1, &paths.1, &posts.1, &options.1))
    }

    /// The slugs that a side's messages agree to or tell of, in order, with when.
    fn slugs(side: &Side, consents: bool) -> Vec<(f64, u32)> {
        let slug = |message: &Message| match message {
            Message::Consent { slug, .. } if consents => Some(*slug),
            Message::Shot { slug, .. } if !consents => Some(*slug),
            _ => None,
        };
        side.sent.iter().filter_map(|(at_s, message)| Some((*at_s, slug(message)?))).collect()
    }

    /// Each slug by its number, with whether it hit.
    type Slugs = Vec<(u64, bool)>;

    /// Each slug that the shooter logged, with whether it hit, and what the target told of the slugs that it knew of.
    fn hits(shooter: &Side, target: &Side) -> (Slugs, Slugs) {
        let hit = |record: &Value| (record["slug"].as_u64().unwrap(), record["hit"] == true);
        (shooter.named("drill_shot").iter().map(hit).collect(), target.named("weave_slug").iter().map(hit).collect())
    }

    #[tokio::test(start_paused = true)]
    async fn a_spar_fires_each_slug_only_after_the_target_agreed_to_it_and_ends_with_the_third_hit() {
        // Flying straight across, the target is hit by each slug once it flies as fast as it does.
        let (shooter, target) = spar(20_000.0, json!({"max_shots": 6}), json!({"weave_deg": 0}), (None, None)).await;
        let (agreed, fired) = (slugs(&target, true), slugs(&shooter, false));
        assert!(fired.len() >= 3, "{}", shooter.ended());
        for (at_s, slug) in &fired {
            let consent = agreed.iter().find(|consent| consent.1 == *slug).unwrap();
            assert!(consent.0 < *at_s, "slug {slug} at {at_s:.1} s, agreed at {:.1} s", consent.0);
            assert!(agreed.iter().filter(|consent| consent.0 < *at_s).all(|consent| consent.1 <= *slug));
        }
        // The target counts the hits as well, and may do so before the shooter's word to stop comes, as its legs end at
        // random.
        let ended = target.ended();
        assert_eq!(shooter.ended(), "3 hits");
        assert!(["3 hits", "gunner ended the spar: 3 hits"].contains(&ended.as_str()), "{ended}");
        // Each side keeps the other's ship in its progress, for the loop's first look after the step.
        let partners = (&shooter.progress["spars_with"], &target.progress["spars_with"]);
        assert_eq!(partners, (&json!(PARTNER_SHIP), &json!(GUNNER)));
        let (dealt, taken) = hits(&shooter, &target);
        assert_eq!(dealt, taken);
        assert_eq!(dealt.iter().filter(|(_, hit)| *hit).count(), 3);
        assert_eq!(dealt.last(), Some(&(fired.len() as u64, true)));
        // Each consent tells the hull points that the slugs before it left.
        let hulls = target.sent.iter().filter_map(|(_, message)| match message {
            Message::Consent { hull, .. } => Some(*hull),
            _ => None,
        });
        let left = taken.iter().scan(2_100.0, |hull, (_, hit)| Some(std::mem::replace(hull, *hull - if *hit { 142.0 } else { 0.0 })));
        assert!(hulls.eq(left), "{taken:?}");
        let shots = shooter.named("drill_shot");
        for shot in shots.iter().filter(|shot| shot["miss_m"].is_number()) {
            assert_eq!(shot["miss_m"].as_f64().unwrap() <= NPC_RADIUS_M, shot["hit"] == true, "{shot}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_spar_ends_for_good_when_a_message_between_two_slugs_is_lost() {
        let lost_consent: fn(&Message) -> bool = |message| matches!(message, Message::Consent { slug: 2, .. });
        let lost_shot: fn(&Message) -> bool = |message| matches!(message, Message::Shot { slug: 1, .. });
        let lost_hit: fn(&Message) -> bool = |message| matches!(message, Message::Shot { slug: 2, .. });
        let fields = (json!({"max_shots": 6}), json!({"weave_deg": 0, "consent_s": 20.0}));
        // The consent to the second slug does not come, so that the shooter fires one alone, and ends once what the
        // target told last runs out.
        let (shooter, target) = spar(20_000.0, fields.0.clone(), fields.1.clone(), (None, Some(lost_consent))).await;
        assert_eq!(hits(&shooter, &target).0.len(), 1);
        assert_eq!(shooter.ended(), "what partner told last is too old to trust");
        let first = slugs(&target, true)[0].0;
        let stop = shooter.sent.iter().find(|(_, message)| matches!(message, Message::Stop { .. })).unwrap().0;
        assert!((first + 20.0..first + 22.0).contains(&stop), "stopped {:.1} s after the consent", stop - first);
        assert_eq!(target.ended(), "gunner ended the spar: what partner told last is too old to trust");
        // The word of the first slug does not come. It misses, so that the target agrees to no other.
        let (shooter, target) = spar(20_000.0, fields.0.clone(), fields.1.clone(), (Some(lost_shot), None)).await;
        assert_eq!(hits(&shooter, &target), (vec![(1, false)], vec![]));
        assert_eq!(shooter.ended(), "what partner told last is too old to trust");
        // The word of the second does not come, but the game tells the target of its hit, and the spar goes on.
        let (shooter, target) = spar(20_000.0, fields.0, fields.1, (Some(lost_hit), None)).await;
        let (dealt, taken) = hits(&shooter, &target);
        assert_eq!((dealt.clone(), shooter.ended()), (taken, "3 hits".into()));
        assert_eq!(target.named("weave_slug")[1]["fired"], false);
    }

    #[tokio::test(start_paused = true)]
    async fn a_spar_ends_before_any_slug_where_another_player_is_in_view() {
        // Seen by both ships, and by the target alone.
        for both in [true, false] {
            let (mut shooter, mut partner) = games(20_000.0);
            let stranger = ("Stranger", add(SHOOTER, [0.0, 0.0, 30_000.0]), [0.0; 3]);
            if both {
                shooter.players.push(stranger);
            }
            partner.players.push(stranger);
            let (shooter, target) = spar_in((shooter, partner), json!({}), json!({}), |_, _| ()).await;
            assert!(target.ended().contains(": Stranger in view"), "{}", target.ended());
            // A target that ends before it hears the ask leaves the shooter waiting for a consent as long as it watches.
            let ended = if both { ": Stranger in view" } else { "partner did not agree" };
            assert!(shooter.ended().contains(ended), "{}", shooter.ended());
            assert_eq!(hits(&shooter, &target), (vec![], vec![]));
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_target_agrees_to_no_slug_from_a_ship_that_is_not_in_view() {
        let forged = |ours: &mut Post, _: &mut Post| {
            ours.forged = Some(|message| if let Message::Ask { shooter, .. } = message { *shooter = "elsewhere".into() });
        };
        let (shooter, target) = spar_in(games(20_000.0), json!({}), json!({}), forged).await;
        let why = "the ship that asked for the spar is not in view, for Gunner";
        assert!(target.ended().ends_with(why), "{}", target.ended());
        assert!(shooter.ended().ends_with(&format!("partner ended the spar: {why}")), "{}", shooter.ended());
        assert_eq!(shooter.named("drill_shot").len(), 0);
    }

    #[tokio::test(start_paused = true)]
    async fn a_target_agrees_to_no_more_slugs_after_an_injury_or_a_second_hit_on_one_consent() {
        let injured: crate::exec::leap_game::Change = |game| {
            game.mock.set_default("get_shell_status", json!({"shell_points": 3.0, "shell_points_cap": 100.0}));
        };
        let twice: crate::exec::leap_game::Change = |game| {
            for _ in 0..2 {
                let (at_s, told) = (game.time_s, format!("142 from {GUNNER} [TAG] - Railgun - Hits"));
                game.ship.hull_damage += 142.0;
                game.tell_of_hit(&told);
                game.gun.as_mut().unwrap().told.push((at_s, told));
            }
        };
        let second = "aborted while weaving: shot at without a consent: 142 from Gunner [TAG] - Railgun - Hits";
        for (change, why) in [(injured, "injuries, 3 from 2"), (twice, second)] {
            let (shooter, mut partner) = games(20_000.0);
            partner.later.push((15.0, change));
            let (shooter, target) = spar_in((shooter, partner), json!({}), json!({"weave_deg": 0}), |_, _| ()).await;
            assert!(target.ended().ends_with(why), "{}", target.ended());
            assert!(shooter.ended().ends_with(&format!("partner ended the spar: {why}")), "{}", shooter.ended());
        }
    }

    #[tokio::test(start_paused = true)]
    async fn each_side_ends_the_spar_for_good_below_the_hull_points_that_it_wants_left() {
        let low = json!({"with": "partner", "pilot": PARTNER, "min_hull": 1_900.0, "max_slug_damage": 600.0});
        let (shooter, target) = spar(20_000.0, json!({"spar": low}), json!({"weave_deg": 0}), (None, None)).await;
        assert_eq!(shooter.ended(), "partner tells of 1816 hull points left");
        assert_eq!(target.ended(), "gunner ended the spar: partner tells of 1816 hull points left");
        let low = json!({"with": "gunner", "pilot": GUNNER, "min_hull": 1_900.0, "max_slug_damage": 600.0});
        let (shooter, target) = spar(20_000.0, json!({}), json!({"spar": low, "weave_deg": 0}), (None, None)).await;
        assert_eq!(target.ended(), "1816 hull points left");
        assert_eq!(shooter.ended(), "partner ended the spar: 1816 hull points left");
        assert_eq!(hits(&shooter, &target).1.iter().filter(|(_, hit)| *hit).count(), 2);
    }

    #[tokio::test(start_paused = true)]
    async fn each_side_ends_the_spar_for_good_after_a_slug_that_did_more_damage_than_one_may() {
        let spar = |with: &str, pilot: &str, most: f64| {
            json!({"with": with, "pilot": pilot, "min_hull": 1_000.0, "max_slug_damage": most})
        };
        // Each side in turn allows less than the slugs do, the other more.
        for strict in [0, 1] {
            let (mut shooter, partner) = games(20_000.0);
            shooter.gun.as_mut().unwrap().damage = 700.0;
            let most = |side: usize| if side == strict { 600.0 } else { 1_000.0 };
            let drill = json!({"max_shots": 6, "spar": spar("partner", PARTNER, most(0))});
            let weave = json!({"weave_deg": 0, "spar": spar("gunner", GUNNER, most(1))});
            let (shooter, target) = spar_in((shooter, partner), drill, weave, |_, _| ()).await;
            let (strict, other) = if strict == 0 { (&shooter, &target) } else { (&target, &shooter) };
            assert!(strict.ended().ends_with("a slug did 700 damage, more than 600"), "{}", strict.ended());
            assert!(other.ended().ends_with(&format!("ended the spar: {}", strict.ended())), "{}", other.ended());
            assert_eq!(hits(&shooter, &target).1.iter().filter(|(_, hit)| *hit).count(), 1);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_target_agrees_to_no_more_slugs_than_the_hits_that_it_takes_whatever_the_shooter_allows() {
        let more = json!({"with": "partner", "pilot": PARTNER, "min_hull": 1_000.0, "max_slug_damage": 600.0, "max_hits": 6});
        let (shooter, target) = spar(20_000.0, json!({"max_shots": 12, "spar": more}), json!({"weave_deg": 0}), (None, None)).await;
        assert_eq!(target.ended(), "3 hits");
        assert_eq!(shooter.ended(), "partner ended the spar: 3 hits");
    }

    #[tokio::test(start_paused = true)]
    async fn a_target_ends_the_spar_when_told_of_a_slug_that_it_did_not_agree_to() {
        let forged = |ours: &mut Post, _: &mut Post| {
            ours.forged = Some(|message| if let Message::Shot { slug, .. } = message { *slug += 1 });
        };
        let (shooter, target) = spar_in(games(20_000.0), json!({}), json!({"weave_deg": 0}), forged).await;
        let why = "gunner told of slug 2, which this ship did not agree to";
        assert_eq!(target.ended(), why);
        assert!(shooter.ended().ends_with(&format!("partner ended the spar: {why}")), "{}", shooter.ended());
    }

    #[tokio::test(start_paused = true)]
    async fn a_target_ends_the_spar_when_the_shooter_fires_no_slug_while_the_consent_holds() {
        // The target is beyond the drill's reach, and the shooter's word that it ends the spar is lost.
        let drill = json!({"max_range_m": 15_000.0});
        let lost: (Lost, Lost) = (Some(|message| matches!(message, Message::Stop { .. })), None);
        let (shooter, target) = spar(20_000.0, drill, json!({"weave_deg": 0, "consent_s": 20.0}), lost).await;
        assert_eq!(target.ended(), "gunner fired no slug while the consent held");
        assert!(shooter.ended().ends_with("what partner told last is too old to trust"), "{}", shooter.ended());
        assert_eq!(shooter.named("drill_shot").len(), 0);
    }

    #[tokio::test(start_paused = true)]
    async fn a_spar_fires_no_slug_while_a_rock_stands_between_the_ships() {
        let (mut shooter, partner) = games(20_000.0);
        shooter.others = vec![("rock-2", add(SHOOTER, [0.0, 10_000.0, 0.0]), 5_000.0)];
        let weave = json!({"weave_deg": 0, "consent_s": 20.0});
        let (shooter, target) = spar_in((shooter, partner), json!({"max_shots": 6}), weave, |_, _| {}).await;
        assert!(shooter.ended().ends_with("what partner told last is too old to trust"), "{}", shooter.ended());
        assert!(target.ended().starts_with("gunner ended the spar"), "{}", target.ended());
        assert_eq!(shooter.named("drill_shot").len(), 0);
        let blocked = shooter.named("spar_line");
        assert!(blocked[0]["blocked_by"].as_str().is_some_and(|by| by.starts_with("Rock ")), "{blocked:?}");
    }

    #[tokio::test(start_paused = true)]
    async fn a_target_that_somebody_else_hits_breaks_off_and_ends_the_spar() {
        let (shooter, mut partner) = games(20_000.0);
        partner.later.push((15.0, |game| {
            let (at_s, told) = (game.time_s, "50 from Stranger [X] - Cutting Laser - Hits");
            game.ship.hull_damage += 50.0;
            game.tell_of_hit(told);
            game.gun.as_mut().unwrap().told.push((at_s, told.into()));
        }));
        let (shooter, target) = spar_in((shooter, partner), json!({}), json!({"weave_deg": 0}), |_, _| ()).await;
        let why = target.ended();
        assert!(why.starts_with("aborted while weaving: hull damage increased from 0.0 to 50.0"), "{why}");
        assert!(why.ends_with("hit by someone other than the ship it spars with"), "{why}");
        assert_eq!(shooter.ended(), format!("partner ended the spar: {why}"));
    }

    #[tokio::test(start_paused = true)]
    async fn a_shooter_ends_the_spar_for_good_when_its_own_ship_is_hit_and_breaks_off_unless_the_target_hit_it() {
        let by_target: crate::exec::leap_game::Change = |game| {
            game.ship.hull_damage += 142.0;
            game.tell_of_hit(&format!("142 from {PARTNER} [TAG] - Railgun - Hits"));
        };
        let by_another: crate::exec::leap_game::Change = |game| {
            game.ship.hull_damage += 50.0;
            game.tell_of_hit("50 from Stranger [X] - Cutting Laser - Hits");
        };
        let broken_off = "aborted during kite_drill: hull damage increased from 0.0 to 50.0";
        for (hit, ends, is_break_off) in [(by_target, "this ship took 142 damage", false), (by_another, broken_off, true)] {
            let (mut shooter, partner) = games(20_000.0);
            shooter.later.push((12.0, hit));
            let drill = json!({"max_shots": 6});
            let (shooter, target) = spar_in((shooter, partner), drill, json!({"weave_deg": 0}), |_, _| ()).await;
            let ended = shooter.ended();
            assert!(if is_break_off { ended.starts_with(ends) } else { ended == ends }, "{ended}");
            assert_eq!(target.ended(), format!("gunner ended the spar: {ended}"));
            assert!(!slugs(&target, true).is_empty(), "the hit came before the first consent");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn an_unarmed_spar_goes_through_each_slug_with_every_message_and_leaves_its_gun_off_and_empty() {
        let (mut shooter, partner) = games(20_000.0);
        // The test's gun is offline until a drill switches it on.
        shooter.gun.as_mut().unwrap().loaded = 0;
        let drill = json!({"max_shots": 4, "unarmed": true});
        let (shooter, target) = spar_in((shooter, partner), drill, json!({"weave_deg": 0}), |_, _| ()).await;
        let ends = ("all shots fired".to_owned(), "gunner ended the spar: all shots fired".to_owned());
        assert_eq!((shooter.ended(), target.ended()), ends);
        for command in ["fire_weapon", "set_module_online", "load_charge"] {
            assert_eq!(shooter.calls.get(command), None, "{command}");
        }
        // Each slug as it would go armed: agreed to, told of, waited for and reported, and none hit.
        let (agreed, told) = (slugs(&target, true), slugs(&shooter, false));
        assert_eq!(told.iter().map(|(_, slug)| *slug).collect::<Vec<_>>(), [1, 2, 3, 4]);
        assert!(told.iter().all(|(at_s, slug)| agreed.iter().any(|consent| consent.1 == *slug && consent.0 < *at_s)));
        assert_eq!(hits(&shooter, &target), (vec![(1, false), (2, false), (3, false), (4, false)], vec![(1, false), (2, false), (3, false), (4, false)]));
        assert!(shooter.named("drill_shot").iter().all(|shot| shot["unarmed"] == true));
        assert_eq!(shooter.named("drill_summary")[0]["unarmed"], true);
        assert!(target.named("weave_slug").iter().all(|slug| slug["damage"] == 0.0 && slug["hull_left"] == 2_100.0));
    }

    #[tokio::test(start_paused = true)]
    async fn a_spar_fires_one_gun_also_where_two_of_its_name_are_online() {
        let (mut shooter, partner) = games(20_000.0);
        let online = |id| Some(Gun { id, online_s: 0.0, ..Gun::default() });
        (shooter.gun, shooter.second_gun) = (online(RAILGUN_ID), online(SECOND_RAILGUN_ID));
        let (shooter, _) = spar_in((shooter, partner), json!({"max_shots": 4}), json!({"weave_deg": 0}), |_, _| ()).await;
        let shots = shooter.named("drill_shot");
        assert!(shots.len() >= 3, "{}", shooter.ended());
        assert!(shots.iter().all(|shot| shot["module_id"] == RAILGUN_ID), "{shots:?}");
        assert_eq!(shooter.named("drill_summary")[0]["guns"], 1);
    }

    #[tokio::test(start_paused = true)]
    async fn a_spar_ends_with_the_third_hit_also_where_the_shooter_is_near_enough_to_be_a_danger() {
        let (shooter, target) = spar(10_000.0, json!({"max_shots": 6}), json!({"weave_deg": 0}), (None, None)).await;
        assert_eq!(shooter.ended(), "3 hits");
        // The target counts the hits as well, and whether it does so before the shooter's word to stop comes depends on
        // when its legs end, which they do at random.
        let ended = target.ended();
        assert!(["3 hits", "gunner ended the spar: 3 hits"].contains(&ended.as_str()), "{ended}");
    }

    #[tokio::test(start_paused = true)]
    async fn a_spar_fires_on_no_consent_for_another_shooter_or_ship_and_ends_at_a_new_injury() {
        // How the post alters what the target sends, what the shooter then ends with, and how many slugs it fires.
        type Forgery = (fn(&mut Message), &'static str, usize);
        let forgeries: [Forgery; 3] = [
            (
                |message| if let Message::Consent { shooter, .. } = message { *shooter = "somebody".into() },
                "no slug on a consent for another shooter",
                0,
            ),
            (
                |message| if let Message::Consent { ship, .. } = message { *ship = "another-ship".into() },
                "partner agreed for another ship than the one that Partner flies",
                0,
            ),
            (
                |message| if let Message::Consent { slug: 2, injuries, .. } = message { *injuries += 1.0 },
                "partner tells of injuries, 3 from 2",
                1,
            ),
        ];
        for (forge, why, slugs) in forgeries {
            let forged = |_: &mut Post, theirs: &mut Post| theirs.forged = Some(forge);
            let (shooter, target) = spar_in(games(20_000.0), json!({}), json!({"weave_deg": 0}), forged).await;
            assert!(shooter.ended().ends_with(why), "{}", shooter.ended());
            assert_eq!(target.ended(), format!("gunner ended the spar: {why}"));
            assert_eq!(shooter.named("drill_shot").len(), slugs, "{why}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn neither_side_of_a_spar_fires_or_agrees_in_sunlight() {
        // A target in sunlight ends before it hears the ask, so the shooter waits for a consent as long as it watches.
        for (sunlit, other_ended) in [(0, "gunner ended the spar: the ship is in sunlight"), (1, "partner did not agree")] {
            let (mut shooter, mut partner) = games(20_000.0);
            // The rock is on the far side of the ship from the sun, which has not heated the ship up yet.
            let game = if sunlit == 0 { &mut shooter } else { &mut partner };
            (game.rock, game.sunny_k) = (Some((scale(SHOOTER, 2.0), 60_000.0)), 300.0);
            let (shooter, target) = spar_in((shooter, partner), json!({}), json!({"weave_deg": 0}), |_, _| ()).await;
            let (sunlit, other) = if sunlit == 0 { (&shooter, &target) } else { (&target, &shooter) };
            assert!(sunlit.ended().ends_with("the ship is in sunlight"), "{}", sunlit.ended());
            assert!(other.ended().ends_with(other_ended), "{}", other.ended());
            assert_eq!(shooter.named("drill_shot").len(), 0);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn neither_side_of_a_spar_goes_without_gmind_comms() {
        let (mut shooter, mut partner) = games(20_000.0);
        let spar = |with: &str, pilot: &str| json!({"with": with, "pilot": pilot, "min_hull": 1_000.0, "max_slug_damage": 600.0});
        for (game, step) in [
            (&mut shooter, json!({"do": "kite_drill", "spar": spar("partner", PARTNER)})),
            (&mut partner, json!({"do": "weave", "spar": spar("gunner", GUNNER)})),
        ] {
            let step = serde_json::from_value(step).unwrap();
            let err = execute_step(game, &step, 0.0, &RunOptions::default()).await.unwrap_err();
            assert_eq!(format!("{err:#}"), "a spar needs gmind comms");
        }
    }

    #[test]
    fn a_weave_turns_to_the_other_side_after_each_leg_as_long_as_chance_has_it() {
        let start = Instant::now();
        let (run, sight) = ([0.0, 0.0, -1.0], [0.0, 1.0, 0.0]);
        let mut weave = Weave::new(7, 30.0);
        let mut sides = Vec::new();
        let mut now = start;
        for _ in 0..40 {
            let point = weave.next_leg(now, [0.0; 3], run, sight, 4.0).unwrap();
            assert_eq!(weave.next_leg(now, [0.0; 3], run, sight, 4.0), None, "a leg goes on until it is over");
            let way = normalize(point).unwrap();
            // Each leg runs on at 30° to one side, square to the line from the shooter.
            assert!(dot(way, sight).abs() < 1e-9 && (dot(way, run) - 30f64.to_radians().cos()).abs() < 1e-9, "{way:?}");
            sides.push(way[0].signum());
            let (_, ends) = weave.leg.unwrap();
            let leg_s = (ends - now).as_secs_f64();
            assert!((4.0..=8.0).contains(&leg_s), "{leg_s}");
            now = ends;
        }
        assert!(sides.windows(2).all(|pair| pair[0] == -pair[1]), "{sides:?}");
        let straight = Weave::new(7, 0.0).next_leg(start, [0.0; 3], run, sight, 4.0).unwrap();
        assert_eq!(normalize(straight).unwrap(), run);
    }

    #[test]
    fn a_hit_is_the_shooters_only_where_the_game_names_them_as_the_one_who_fired() {
        for (text, theirs) in [
            ("142 from Gunner [TAG] - Railgun - Hits", true),
            ("142 from gunner - Railgun - Hits", true),
            ("Gunner [TAG] misses you", true),
            ("142 from Gunnery [TAG] - Railgun - Hits", false),
            ("41 from Frail Mycena - Penetrates", false),
            ("142 to Gunner [TAG] - Railgun - Hits", false),
        ] {
            assert_eq!(is_from(text, GUNNER), theirs, "{text}");
        }
    }
}

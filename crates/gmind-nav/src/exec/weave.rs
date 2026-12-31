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
    pub leg: Option<(f64, Instant)>,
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
pub fn perpendicular(way: Vec3) -> Option<Vec3> {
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
        weave: Weave::new(ctx.options.escape_memory.next_seed(), params.weave_deg),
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
pub fn stranger(snap: &SafetySnapshot, pilot: &str) -> Option<String> {
    let ship = snap.all_players.iter().find(|ship| !ship.name.eq_ignore_ascii_case(pilot))?;
    Some(format!("{} in view, {:.0} km away", ship.label(), ship.distance_m / 1000.0))
}

/// Whether the game's message of a shot at the ship names `pilot` as the one who fired, as in "41 from Pilot [TAG] -
/// Railgun - Hits" or "Pilot [TAG] misses you".
pub fn is_from(text: &str, pilot: &str) -> bool {
    let who = match text.split_once(" from ") {
        Some((_, by)) => by.split(" - ").next(),
        None => text.split_once(" misses").map(|(who, _)| who),
    };
    let name = who.unwrap_or_default().split(" [").next().unwrap_or_default().trim();
    !pilot.is_empty() && name.eq_ignore_ascii_case(pilot)
}


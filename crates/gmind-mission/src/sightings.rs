//! What other observers tell of the ships around, such as a friend's ship or a tracker of the pilot's own.
//!
//! Each of them writes a file, one JSON object a line, for `gmind daemon run --sightings FILE`. `ship` is the ball id of
//! the ship that the line is about, and `at_ms` when it did so, in Unix milliseconds:
//!
//! - `{"at_ms": 1798000000000, "ship": "2100000001", "type": 99449, "following": "2100000002"}`: it flies after another
//!   ship from now on.
//! - `{"at_ms": 1798000000000, "ship": "2100000001", "type": 99449, "shot_at_us": {"fired_ms": 1798000000000}}`:
//!   it has shot at ours.
//! - `{"at_ms": 1798000000000, "ship": "2100000001", "shot": {"fired_ms": 1798000000000, "arrives_ms": 1798000004600, "from": [0, 0, 0], "to": [40000, 0, 0], "tolerance_m": 86.5}}`:
//!   an enemy projectile trajectory (also accepts `start`/`end` or explicit `velocity`) used for reactive slug evasion until `arrives_ms`.
//!
//! `type` and `following` may be `null` or missing, which only means that the line does not tell. The same goes for a
//! file that is missing or silent. Every look at the ships around completes what the game lists by these lines, because
//! the game tells some of it later, and some of it not at all. Whatever else a line holds counts for nothing.

use crate::daemon::now_ms;
use crate::safety::{NearbyShipSummary, is_told};
use crate::when::LogLines;
use ghost_world::shapes::{Vec3, add, dot, norm, parse_id_string, scale, sub};
use ghost_world::steer::{IncomingSlug, SLUG_EVADE_MARGIN_M};
use gmind_client::GhostClient;
use serde::{Deserialize, Deserializer};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, PoisonError};

/// For how long a ship counts as an attacker for a line that makes it one. No gun of a raider takes longer than 12 s from
/// one shot to the next, so by then the game's own list tells who attacks.
const COUNTS_MS: u64 = 15_000;
/// Default projectile hit tolerance (m) when an observer reports a trajectory without `tolerance_m`.
const DEFAULT_SLUG_TOLERANCE_M: f64 = 90.0;
/// Grace period (ms) past `arrives_ms` before pruning a sighted projectile.
const SLUG_EXPIRE_GRACE_MS: f64 = 500.0;
/// Maximum number of active sighted projectiles retained in memory.
const MAX_SIGHTED_SLUGS: usize = 64;

/// The raiders by the number of their type, as the game lists them.
const RAIDERS: [(u64, &str); 32] = [
    (83_566, "Watcher"),
    (92_096, "Caird"),
    (92_097, "Luthier"),
    (92_098, "Ostler"),
    (92_099, "Wright"),
    (92_100, "Shambler"),
    (92_101, "Dowser"),
    (92_102, "Scrivener"),
    (92_271, "Grave Caird"),
    (92_272, "Grave Luthier"),
    (92_273, "Grave Ostler"),
    (92_274, "Grave Wright"),
    (92_275, "Grave Shambler"),
    (92_503, "Grave Watcher"),
    (92_504, "Fell Watcher"),
    (93_871, "Hellier"),
    (94_167, "Mycena"),
    (95_283, "Dermestid"),
    (95_504, "Mycena"),
    (97_209, "Collier"),
    (97_261, "Shifter"),
    (98_002, "Armilla"),
    (98_003, "Calliphor"),
    (98_004, "Histerid"),
    (98_022, "Caird"),
    (99_251, "Mycena"),
    (99_384, "Armilla"),
    (99_385, "Calliphor"),
    (99_386, "Histerid"),
    (99_387, "Dermestid"),
    (99_393, "Quarrier"),
    (99_449, "Frail Mycena"),
];

/// The files of the other observers, and what they have told so far.
#[derive(Debug)]
pub struct Sightings(Mutex<Told>);

#[derive(Debug)]
struct Told {
    files: Vec<LogLines>,
    /// The ships by ball id.
    ships: HashMap<String, Sighted>,
    /// Active enemy projectile trajectories reported by observers.
    slugs: Vec<SightedSlug>,
    /// Recently observed raw incoming/trajectory shots not yet drained for telemetry logging.
    pending_shots: Vec<PendingShot>,
    /// Deduplication keys `(shooter, module, fired_ms_rounded)` already queued for logging.
    logged_shots: HashSet<(String, Option<String>, u64)>,
}

#[derive(Debug, Clone)]
struct PendingShot {
    at_ms: u64,
    fired_ms: u64,
    shooter: String,
    raider: bool,
    shot_at_us: bool,
    start: Option<Vec3>,
    velocity: Option<Vec3>,
    flight_s: Option<f64>,
    tolerance_m: f64,
}

/// One newly observed non-feral shot aimed at or passing close to our ship.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct IncomingShotNotice {
    pub at_ms: u64,
    pub fired_ms: u64,
    pub shooter_ball_id: String,
    pub shooter_label: String,
    pub distance_m: Option<f64>,
    pub miss_m: Option<f64>,
    pub aimed_at_us: bool,
}

/// An active enemy projectile together with its shooter metadata for dodge outcome tracking.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ActiveSlugMeta {
    pub shooter: String,
    pub fired_ms: f64,
    pub arrives_pc_ms: f64,
    pub origin: Vec3,
    pub raider: bool,
    pub slug: IncomingSlug,
}

#[derive(Debug, Clone)]
struct SightedSlug {
    shooter: String,
    module: Option<String>,
    /// Server-clock launch timestamp (for deduplication and `slug_ended` matching).
    fired_ms: f64,
    /// PC-wall-clock launch and arrival timestamps (keeping flight duration purely in server time
    /// while removing any PC-vs-server clock skew).
    fired_pc_ms: f64,
    arrives_pc_ms: f64,
    start: Vec3,
    velocity: Vec3,
    tolerance_m: f64,
}

#[derive(Debug, Default)]
struct Sighted {
    raider: Option<&'static str>,
    /// Since when it flies after which ship.
    follows: Option<(u64, String)>,
    shot_ms: Option<u64>,
}

fn de_id_string<'de, D>(de: D) -> Result<String, D::Error>
where
    D: Deserializer<'de>,
{
    let v = Value::deserialize(de)?;
    parse_id_string(&v).ok_or_else(|| serde::de::Error::custom("expected string or integer ship id"))
}

fn de_opt_id_string<'de, D>(de: D) -> Result<Option<String>, D::Error>
where
    D: Deserializer<'de>,
{
    let v = Option::<Value>::deserialize(de)?;
    Ok(v.as_ref().and_then(parse_id_string))
}

#[derive(Deserialize)]
struct Line {
    #[serde(alias = "ts_ms")]
    at_ms: f64,
    #[serde(default)]
    sim_ms: Option<f64>,
    #[serde(default)]
    name: Option<String>,
    #[serde(deserialize_with = "de_id_string")]
    ship: String,
    #[serde(default)]
    ours: Option<bool>,
    #[serde(default, deserialize_with = "de_opt_id_string")]
    module: Option<String>,
    #[serde(rename = "type")]
    type_id: Option<u64>,
    #[serde(default, deserialize_with = "de_opt_id_string")]
    following: Option<String>,
    #[serde(default)]
    shot: Option<Shot>,
    #[serde(default)]
    shot_at_us: Option<Shot>,
    #[serde(default)]
    fired_ms: Option<f64>,
    #[serde(default)]
    arrives_ms: Option<f64>,
    #[serde(default, alias = "from")]
    start: Option<Vec3>,
    #[serde(default, alias = "to")]
    end: Option<Vec3>,
    #[serde(default)]
    velocity: Option<Vec3>,
    #[serde(default)]
    tolerance_m: Option<f64>,
}

#[derive(Deserialize)]
struct Shot {
    #[serde(default)]
    fired_ms: Option<f64>,
    #[serde(default)]
    arrives_ms: Option<f64>,
    #[serde(default, deserialize_with = "de_opt_id_string")]
    module: Option<String>,
    #[serde(default, alias = "start")]
    from: Option<Vec3>,
    #[serde(default, alias = "end")]
    to: Option<Vec3>,
    #[serde(default)]
    velocity: Option<Vec3>,
    #[serde(default)]
    tolerance_m: Option<f64>,
}

fn finite_vec3(v: Vec3) -> bool {
    v.iter().all(|c| c.is_finite())
}

/// Two are the same when they are one, which is all that comparing limits asks for.
impl PartialEq for Sightings {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self, other)
    }
}

impl Told {
    /// Takes in what the files tell since the last time.
    fn read_on(&mut self) {
        for line in self.files.iter_mut().flat_map(|file| file.by_ref()) {
            let Ok(parsed) = serde_json::from_str::<Line>(&line) else { continue };
            if !parsed.at_ms.is_finite() || parsed.at_ms < 0.0 {
                continue;
            }
            let at_ms = parsed.at_ms.round() as u64;
            let shooter = parsed.ship.clone();
            let sighted = self.ships.entry(shooter.clone()).or_default();
            let raider = RAIDERS.iter().find(|(id, _)| Some(*id) == parsed.type_id);
            sighted.raider = raider.map(|(_, name)| *name).or(sighted.raider);
            // Another file may have told of something later.
            if let Some(whom) = parsed.following.as_deref()
                && sighted.follows.as_ref().is_none_or(|(since, _)| *since <= at_ms)
            {
                sighted.follows = Some((at_ms, whom.to_owned()));
            }
            if let Some(shot_us) = &parsed.shot_at_us {
                let fired = shot_us
                    .fired_ms
                    .filter(|f| f.is_finite() && *f >= 0.0)
                    .map(|f| f.round() as u64)
                    .unwrap_or(at_ms);
                sighted.shot_ms = sighted.shot_ms.max(Some(fired));
            }
            let is_raider = sighted.raider.is_some();
            if parsed.name.as_deref() == Some("slug_ended") {
                let ended_fired = parsed
                    .fired_ms
                    .or_else(|| parsed.shot.as_ref().and_then(|x| x.fired_ms))
                    .or_else(|| parsed.shot_at_us.as_ref().and_then(|x| x.fired_ms));
                let ended_mod = parsed
                    .module
                    .as_deref()
                    .or_else(|| parsed.shot.as_ref().and_then(|x| x.module.as_deref()));
                self.slugs.retain(|s| {
                    if s.shooter != shooter {
                        return true;
                    }
                    let same_fired = ended_fired.is_none_or(|f| (s.fired_ms - f).abs() < 1.0);
                    let same_mod = ended_mod.is_none() || s.module.as_deref() == ended_mod;
                    !(same_fired && same_mod)
                });
                continue;
            }
            if parsed.ours != Some(true)
                && (parsed.name.is_none() || parsed.name.as_deref() == Some("slug_fired"))
            {
                let extracted = extract_slug(&shooter, &parsed);
                if let Some(ref slug) = extracted {
                    let fired_u64 = slug.fired_ms.round().max(0.0) as u64;
                    let key = (slug.shooter.clone(), slug.module.clone(), fired_u64);
                    if self.logged_shots.insert(key) {
                        if self.logged_shots.len() > 256 {
                            self.logged_shots.clear();
                        }
                        self.pending_shots.push(PendingShot {
                            at_ms,
                            fired_ms: fired_u64,
                            shooter: slug.shooter.clone(),
                            raider: is_raider,
                            shot_at_us: parsed.shot_at_us.is_some(),
                            start: Some(slug.start),
                            velocity: Some(slug.velocity),
                            flight_s: Some(((slug.arrives_pc_ms - slug.fired_pc_ms) / 1_000.0).max(0.0)),
                            tolerance_m: slug.tolerance_m,
                        });
                    }
                } else if let Some(shot_us) = &parsed.shot_at_us {
                    let fired_u64 = shot_us
                        .fired_ms
                        .filter(|f| f.is_finite() && *f >= 0.0)
                        .map(|f| f.round() as u64)
                        .unwrap_or(at_ms);
                    let key = (shooter.clone(), shot_us.module.clone().or_else(|| parsed.module.clone()), fired_u64);
                    if self.logged_shots.insert(key) {
                        if self.logged_shots.len() > 256 {
                            self.logged_shots.clear();
                        }
                        self.pending_shots.push(PendingShot {
                            at_ms,
                            fired_ms: fired_u64,
                            shooter: shooter.clone(),
                            raider: is_raider,
                            shot_at_us: true,
                            start: None,
                            velocity: None,
                            flight_s: None,
                            tolerance_m: DEFAULT_SLUG_TOLERANCE_M,
                        });
                    }
                }
                if let Some(slug) = extracted {
                    let dup = self.slugs.iter().any(|s| {
                        s.shooter == slug.shooter
                            && s.module == slug.module
                            && (s.fired_ms - slug.fired_ms).abs() < 1.0
                            && norm(sub(s.start, slug.start)) < 5.0
                            && norm(sub(s.velocity, slug.velocity)) < 5.0
                    });
                    if !dup {
                        self.slugs.push(slug);
                        if self.slugs.len() > MAX_SIGHTED_SLUGS {
                            let drop_n = self.slugs.len() - MAX_SIGHTED_SLUGS;
                            self.slugs.drain(0..drop_n);
                        }
                    }
                }
            }
        }
    }
}

fn extract_slug(shooter: &str, line: &Line) -> Option<SightedSlug> {
    let s_us = line.shot_at_us.as_ref();
    let s = line.shot.as_ref();
    let start = s_us
        .and_then(|x| x.from)
        .or_else(|| s.and_then(|x| x.from))
        .or(line.start)
        .filter(|&v| finite_vec3(v))?;
    let end = s_us
        .and_then(|x| x.to)
        .or_else(|| s.and_then(|x| x.to))
        .or(line.end)
        .filter(|&v| finite_vec3(v));
    let explicit_vel = s_us
        .and_then(|x| x.velocity)
        .or_else(|| s.and_then(|x| x.velocity))
        .or(line.velocity)
        .filter(|&v| finite_vec3(v) && norm(v) > 1.0);
    let fired_ms = s_us
        .and_then(|x| x.fired_ms)
        .or_else(|| s.and_then(|x| x.fired_ms))
        .or(line.fired_ms)
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(line.at_ms);
    let arrives_ms = s_us
        .and_then(|x| x.arrives_ms)
        .or_else(|| s.and_then(|x| x.arrives_ms))
        .or(line.arrives_ms)
        .filter(|v| v.is_finite() && *v > fired_ms)?;
    let velocity = explicit_vel.or_else(|| {
        let end = end?;
        let dt_s = (arrives_ms - fired_ms) / 1_000.0;
        let v = scale(sub(end, start), 1.0 / dt_s);
        (finite_vec3(v) && norm(v) > 1.0).then_some(v)
    })?;
    let tolerance_m = s_us
        .and_then(|x| x.tolerance_m)
        .or_else(|| s.and_then(|x| x.tolerance_m))
        .or(line.tolerance_m)
        .filter(|t| t.is_finite() && *t > 0.0)
        .unwrap_or(DEFAULT_SLUG_TOLERANCE_M);
    let module = s_us
        .and_then(|x| x.module.clone())
        .or_else(|| s.and_then(|x| x.module.clone()))
        .or_else(|| line.module.clone());
    // Convert server-clock fired_ms/arrives_ms onto the PC wall clock while keeping flight duration
    // purely in server time so PC-vs-server clock skew never shifts or expires active projectiles.
    let flight_ms = arrives_ms - fired_ms;
    let (fired_pc_ms, arrives_pc_ms) = if let Some(sim_ms) = line.sim_ms.filter(|v| v.is_finite()) {
        let offset_ms = line.at_ms - sim_ms;
        (fired_ms + offset_ms, arrives_ms + offset_ms)
    } else {
        (line.at_ms, line.at_ms + flight_ms)
    };
    Some(SightedSlug {
        shooter: shooter.to_owned(),
        module,
        fired_ms,
        fired_pc_ms,
        arrives_pc_ms,
        start,
        velocity,
        tolerance_m,
    })
}

impl Sightings {
    /// Those in `files`, if there are any files.
    pub fn of(files: &[PathBuf]) -> Option<Arc<Self>> {
        let files: Vec<_> = files.iter().map(LogLines::new).collect();
        (!files.is_empty()).then(|| {
            Arc::new(Self(Mutex::new(Told {
                files,
                ships: HashMap::new(),
                slugs: Vec::new(),
                pending_shots: Vec::new(),
                logged_shots: HashSet::new(),
            })))
        })
    }

    /// Last observed Unix ms when `ball_id` fired at us (or close to us), if any.
    pub(crate) fn recent_shot_ms(&self, ball_id: &str) -> Option<u64> {
        let mut told = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        told.read_on();
        told.ships.get(ball_id).and_then(|s| s.shot_ms)
    }

    /// Active enemy projectiles with shooter metadata projected into `ship_pos`'s frame at `at_ms`.
    pub(crate) fn active_slug_meta(
        &self,
        ship_pos: Vec3,
        at_ms: f64,
        self_ball_id: Option<&str>,
    ) -> Vec<ActiveSlugMeta> {
        let mut told = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        told.read_on();
        told.slugs.retain(|s| s.arrives_pc_ms + SLUG_EXPIRE_GRACE_MS >= at_ms);
        let mut out = Vec::new();
        for slug in &told.slugs {
            if self_ball_id.is_some_and(|me| me == slug.shooter) {
                continue;
            }
            let left_s = (slug.arrives_pc_ms - at_ms) / 1_000.0;
            if !left_s.is_finite() || left_s <= 0.0 {
                continue;
            }
            let elapsed_s = ((at_ms - slug.fired_pc_ms) / 1_000.0).max(0.0);
            let slug_pos = add(slug.start, scale(slug.velocity, elapsed_s));
            let raider = told.ships.get(&slug.shooter).is_some_and(|s| s.raider.is_some());
            out.push(ActiveSlugMeta {
                shooter: slug.shooter.clone(),
                fired_ms: slug.fired_ms,
                arrives_pc_ms: slug.arrives_pc_ms,
                origin: slug.start,
                raider,
                slug: IncomingSlug {
                    to_slug: sub(slug_pos, ship_pos),
                    velocity: slug.velocity,
                    left_s,
                    tolerance_m: slug.tolerance_m,
                },
            });
        }
        out
    }

    /// Drains newly observed non-feral shots aimed at us or whose trajectory passes close to `ship_pos`.
    pub(crate) fn drain_incoming_shots(
        &self,
        ship_pos: Option<Vec3>,
        self_ball_id: Option<&str>,
        players: &[NearbyShipSummary],
        npcs: &[NearbyShipSummary],
    ) -> Vec<IncomingShotNotice> {
        let mut told = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        told.read_on();
        let pending = std::mem::take(&mut told.pending_shots);
        let mut out = Vec::new();
        for shot in pending {
            if self_ball_id.is_some_and(|me| me == shot.shooter) {
                continue;
            }
            let known_npc = shot.raider || npcs.iter().any(|n| n.ball_id == shot.shooter);
            if known_npc {
                continue;
            }
            let miss_m = match (ship_pos, shot.start, shot.velocity, shot.flight_s) {
                (Some(pos), Some(start), Some(vel), Some(flight_s)) if flight_s > 0.0 => {
                    let v2 = dot(vel, vel);
                    if v2 > 1.0 {
                        let t = (dot(sub(pos, start), vel) / v2).clamp(0.0, flight_s);
                        let closest = add(start, scale(vel, t));
                        Some(norm(sub(pos, closest)))
                    } else {
                        None
                    }
                }
                _ => None,
            };
            let passes_close = miss_m.is_some_and(|m| m <= shot.tolerance_m + SLUG_EVADE_MARGIN_M);
            if !shot.shot_at_us && !passes_close {
                continue;
            }
            if passes_close {
                let entry = told.ships.entry(shot.shooter.clone()).or_default();
                entry.shot_ms = entry.shot_ms.max(Some(shot.at_ms));
            }
            let matched = players.iter().find(|p| p.ball_id == shot.shooter);
            let shooter_label = matched
                .map(|p| p.label().to_owned())
                .unwrap_or_else(|| shot.shooter.clone());
            let distance_m = matched
                .map(|p| p.distance_m)
                .or_else(|| ship_pos.zip(shot.start).map(|(p, s)| norm(sub(s, p))));
            out.push(IncomingShotNotice {
                at_ms: shot.at_ms,
                fired_ms: shot.fired_ms,
                shooter_ball_id: shot.shooter,
                shooter_label,
                distance_m,
                miss_m,
                aimed_at_us: shot.shot_at_us,
            });
        }
        out
    }

    /// Active incoming enemy projectiles projected into `ship_pos`'s frame at PC wall-clock `at_ms`.
    /// Projectiles past arrival or fired by `self_ball_id` are omitted.
    pub(crate) fn incoming_slugs(
        &self,
        ship_pos: Vec3,
        at_ms: f64,
        self_ball_id: Option<&str>,
    ) -> Vec<IncomingSlug> {
        let mut told = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        told.read_on();
        told.slugs.retain(|s| s.arrives_pc_ms + SLUG_EXPIRE_GRACE_MS >= at_ms);
        let mut out = Vec::new();
        for slug in &told.slugs {
            if self_ball_id.is_some_and(|me| me == slug.shooter) {
                continue;
            }
            let left_s = (slug.arrives_pc_ms - at_ms) / 1_000.0;
            if !left_s.is_finite() || left_s <= 0.0 {
                continue;
            }
            let elapsed_s = ((at_ms - slug.fired_pc_ms) / 1_000.0).max(0.0);
            let slug_pos = add(slug.start, scale(slug.velocity, elapsed_s));
            out.push(IncomingSlug {
                to_slug: sub(slug_pos, ship_pos),
                velocity: slug.velocity,
                left_s,
                tolerance_m: slug.tolerance_m,
            });
        }
        out
    }

    /// Completes a reply to `list_ships`: a ship of which the game does not tell what it is may be a raider by its type,
    /// and a raider who sets out after our `ship`, as `get_ship_state` tells it, counts as one who locks it. Whoever has
    /// just shot at it counts as one who attacks it. A player who only comes after it does neither.
    pub(crate) fn complete(&self, client: &mut impl GhostClient, ship: &Value, ships: &mut Value) {
        let mut told = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        told.read_on();
        let (us, now) = (parse_id_string(&ship["ball_id"]), now_ms());
        let counts = |since: u64| now.saturating_sub(since) <= COUNTS_MS;
        let mut attacks = Vec::new();
        for entry in ships.get_mut("ships").and_then(Value::as_array_mut).into_iter().flatten() {
            let Some(id) = parse_id_string(&entry["ball_id"]) else { continue };
            let Some(sighted) = told.ships.get(&id) else { continue };
            if !is_told(entry)
                && let Some(raider) = sighted.raider
            {
                (entry["type_name"], entry["npc"]) = (json!(raider), json!(true));
                if let Some(mut kept) = client.kept() {
                    kept.ships.insert(id.clone(), entry.clone());
                }
            }
            let follows = sighted.follows.as_ref().filter(|(since, whom)| us.as_ref() == Some(whom) && counts(*since));
            if let Some((since, _)) = follows
                && entry["npc"] == true
            {
                entry["targeting_me"] = json!(true);
                attacks.push((*since, id.clone(), "comes after the ship"));
            }
            if let Some(fired) = sighted.shot_ms.filter(|fired| counts(*fired)) {
                entry["attacking_me"] = json!(true);
                attacks.push((fired, id, "has shot at the ship"));
            }
        }
        if !attacks.is_empty() {
            let told = attacks.iter().map(|(at, id, what)| json!({"at_ms": at, "ship": id, "what": what}));
            let told: Vec<_> = told.collect();
            client.log_change("sighting", &format!("{attacks:?}"), json!({"ships": told}));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exec::leap_game::LeapGame;
    use crate::resolve::add;
    use crate::safety::{SafetyLimits, read_safety_snapshot};
    use gmind_client::MockClient;
    use std::io::Write;

    const SHIP: &str = "2100000001";
    const OURS: &str = "2100000002";

    /// Somebody who writes a file about the ships around.
    struct Observer(PathBuf);

    impl Observer {
        fn new(tag: &str) -> Self {
            let path = std::env::temp_dir().join(format!("gmind_sightings_{tag}_{}.ndjson", std::process::id()));
            let _ = std::fs::remove_file(&path);
            Self(path)
        }

        fn tells(&self, line: &str) {
            let file = std::fs::OpenOptions::new().create(true).append(true).open(&self.0);
            writeln!(file.unwrap(), "{line}").unwrap();
        }
    }

    impl Drop for Observer {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    /// What the ship is after a look, and whether it locks and whether it attacks ours.
    fn look(sightings: &Sightings, npc: bool, kind: &str) -> (String, bool, bool, bool) {
        let entry = json!({"ball_id": SHIP, "type_name": kind, "npc": npc, "targeting_me": false, "attacking_me": false});
        let mut ships = json!({"ships": [entry]});
        sightings.complete(&mut MockClient::new(), &json!({"ball_id": OURS}), &mut ships);
        let seen = &ships["ships"][0];
        let is = |what: &str| seen[what] == true;
        (seen["type_name"].as_str().unwrap().to_owned(), is("npc"), is("targeting_me"), is("attacking_me"))
    }

    #[tokio::test(start_paused = true)]
    async fn what_others_tell_completes_the_list_of_ships() {
        let (now, before) = (now_ms(), now_ms() - 20_000);
        let line = |at_ms: u64, rest: &str| format!(r#"{{"at_ms": {at_ms}, "ship": "{SHIP}", {rest}}}"#);
        let after = |at_ms: u64, whom: &str| line(at_ms, &format!(r#""type": null, "following": "{whom}""#));
        let shot = |at_ms: u64| line(at_ms, &format!(r#""shot_at_us": {{"fired_ms": {at_ms}, "arrives_ms": 0}}"#));
        let turns = line(now, r#""following": null, "facing": [0.0, 0.0, 0.0, 1.0], "throttle": 0.4"#);
        let hull = ("Hull", false, false, false);
        for (what, lines, listed, seen) in [
            ("a raider by its type", vec![line(now, r#""type": 92096"#)], (false, ""), ("Caird", true, false, false)),
            ("another type", vec![line(now, r#""type": 587"#)], (false, ""), ("", false, false, false)),
            ("told by the game", vec![line(now, r#""type": 99449"#)], (true, "Caird"), ("Caird", true, false, false)),
            ("comes after ours", vec![after(now, OURS)], (true, "Caird"), ("Caird", true, true, false)),
            ("comes after another", vec![after(now, SHIP)], (true, "Caird"), ("Caird", true, false, false)),
            ("a player comes after ours", vec![after(now, OURS)], (false, "Hull"), hull),
            ("did so long ago", vec![after(before, OURS)], (true, "Caird"), ("Caird", true, false, false)),
            ("then turns", vec![after(now, OURS), turns], (true, "Caird"), ("Caird", true, true, false)),
            ("then leaves", vec![after(now, OURS), after(now, SHIP)], (true, "Caird"), ("Caird", true, false, false)),
            ("shoots", vec![shot(now)], (true, "Caird"), ("Caird", true, false, true)),
            ("a player shoots", vec![shot(now)], (false, "Hull"), ("Hull", false, false, true)),
            ("shot long ago", vec![shot(before)], (true, "Caird"), ("Caird", true, false, false)),
            ("shoots again", vec![shot(now), shot(before)], (true, "Caird"), ("Caird", true, false, true)),
            ("half a line", vec![r#"{"at_ms""#.into(), after(now, OURS)], (true, "Caird"), ("Caird", true, true, false)),
        ] {
            let observer = Observer::new("lines");
            lines.iter().for_each(|line| observer.tells(line));
            let sightings = Sightings::of(std::slice::from_ref(&observer.0)).unwrap();
            let (kind, npc, locks, attacks) = seen;
            assert_eq!(look(&sightings, listed.0, listed.1), (kind.to_owned(), npc, locks, attacks), "{what}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn the_latest_line_of_all_observers_counts_and_a_missing_file_tells_nothing() {
        assert_eq!(Sightings::of(&[]), None);
        let [friend, tracker] = ["friend", "tracker"].map(Observer::new);
        let sightings = Sightings::of(&[friend.0.clone(), tracker.0.clone()]).unwrap();
        let locks = || look(&sightings, true, "Caird").2;
        let after = |ago_ms: u64, whom: &str| {
            format!(r#"{{"at_ms": {}, "ship": "{SHIP}", "following": "{whom}"}}"#, now_ms() - ago_ms)
        };
        assert!(!locks());
        friend.tells("no line of this kind");
        friend.tells(&after(1_000, OURS));
        assert!(locks(), "a file that comes later");
        tracker.tells(&after(2_000, SHIP));
        assert!(locks(), "an older line of another");
        tracker.tells(&after(500, SHIP));
        assert!(!locks(), "a newer line of another");
        // A file that is begun anew is shorter than it was.
        std::fs::remove_file(&friend.0).unwrap();
        friend.tells(&after(0, OURS));
        assert!(locks());
        tokio::time::advance(std::time::Duration::from_millis(COUNTS_MS + 1)).await;
        assert!(!locks(), "long ago by now");
    }

    #[tokio::test(start_paused = true)]
    async fn raiders_count_by_what_they_could_do_as_soon_as_they_come_after_the_ship() {
        let observer = Observer::new("raiders");
        let limits = SafetyLimits { sightings: Sightings::of(std::slice::from_ref(&observer.0)), ..SafetyLimits::default() };
        for (raiders, count) in [(1, false), (12, true)] {
            let mut game = LeapGame::new([600_000.0, 0.0, 0.0], [500_000.0, 0.0, 0.0], 0.0);
            game.raiders = vec![("Shambler", add(game.position, [0.0, 800.0, 0.0]), [0.0; 3]); raiders];
            for comes in [false, true] {
                if comes {
                    let line = json!({"at_ms": now_ms(), "ship": "Shambler", "following": "self-1"});
                    observer.tells(&line.to_string());
                }
                let snap = read_safety_snapshot(&mut game, &limits).await.unwrap();
                assert_eq!(!snap.aggressors.is_empty(), comes && count, "{raiders} raiders");
            }
            tokio::time::advance(std::time::Duration::from_millis(COUNTS_MS + 1)).await;
        }

        // One that the game does not name could be a player, until somebody tells what it is.
        let mut game = LeapGame::new([600_000.0, 0.0, 0.0], [500_000.0, 0.0, 0.0], 0.0);
        game.raiders = vec![("Shambler", add(game.position, [0.0, 60_000.0, 0.0]), [0.0; 3])];
        (game.attackers, game.untold) = (vec!["Shambler"], Some("Shambler"));
        for told in [false, true] {
            if told {
                observer.tells(r#"{"at_ms": 1, "ship": "Shambler", "type": 92100}"#);
            }
            let snap = read_safety_snapshot(&mut game, &limits).await.unwrap();
            assert_eq!(snap.aggressors.is_empty(), told);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn incoming_slugs_parse_trajectories_float_timestamps_and_expire_past_arrives_ms() {
        let observer = Observer::new("slugs");
        let sightings = Sightings::of(std::slice::from_ref(&observer.0)).unwrap();
        let t0 = now_ms() as f64;
        // 1. Standard sightings line with fractional ms timestamps and from/to endpoints (5 s flight -> 10 km/s along +X).
        observer.tells(&format!(
            r#"{{"at_ms": {t0}.4, "ship": "{SHIP}", "shot": {{"at": "{OURS}", "fired_ms": {t0}.4, "arrives_ms": {}.4, "from": [0.0, 0.0, 0.0], "to": [50000.0, 0.0, 0.0], "tolerance_m": 86.5}}, "shot_at_us": {{"fired_ms": {t0}.4, "arrives_ms": {}.4}}}}"#,
            t0 + 5_000.0,
            t0 + 5_000.0
        ));
        // 2. Explicit velocity line with start/velocity/tolerance_m.
        observer.tells(&format!(
            r#"{{"at_ms": {t0}, "ship": "2100000099", "shot": {{"fired_ms": {t0}, "arrives_ms": {}, "start": [0.0, 40000.0, 0.0], "velocity": [0.0, -8000.0, 0.0], "tolerance_m": 110.0}}}}"#,
            t0 + 4_000.0
        ));
        // 3. Own ship's shot (ours = true) and shot from self_ball_id must be ignored.
        observer.tells(&format!(
            r#"{{"at_ms": {t0}, "ship": "{OURS}", "ours": true, "shot": {{"fired_ms": {t0}, "arrives_ms": {}, "from": [0.0, 0.0, 0.0], "to": [10000.0, 0.0, 0.0]}}}}"#,
            t0 + 3_000.0
        ));

        // Query 1 s after launch with our ship at [50_000, 0, 0].
        let active = sightings.incoming_slugs([50_000.0, 0.0, 0.0], t0 + 1_000.4, Some(OURS));
        assert_eq!(active.len(), 2, "{active:?}");
        assert!((active[0].velocity[0] - 10_000.0).abs() < 1e-3, "{:?}", active[0]);
        assert!((active[0].to_slug[0] + 40_000.0).abs() < 1.0, "{:?}", active[0]);
        assert!((active[0].left_s - 4.0).abs() < 1e-3, "{:?}", active[0]);
        assert!((active[0].tolerance_m - 86.5).abs() < 1e-6, "{:?}", active[0]);
        assert!((active[1].velocity[1] + 8_000.0).abs() < 1e-3, "{:?}", active[1]);
        assert!((active[1].tolerance_m - 110.0).abs() < 1e-6, "{:?}", active[1]);

        // After 4.5 s only the 5 s slug remains; after 5.5 s both have expired.
        let mid = sightings.incoming_slugs([50_000.0, 0.0, 0.0], t0 + 4_500.0, Some(OURS));
        assert_eq!(mid.len(), 1);
        let expired = sightings.incoming_slugs([50_000.0, 0.0, 0.0], t0 + 5_600.0, Some(OURS));
        assert!(expired.is_empty());
    }

    #[tokio::test(start_paused = true)]
    async fn incoming_slugs_keep_multi_gun_salvos_handle_clock_skew_and_prune_slug_ended() {
        let observer = Observer::new("salvo_skew");
        let sightings = Sightings::of(std::slice::from_ref(&observer.0)).unwrap();
        let pc_t0 = now_ms() as f64;
        // Server clock is 2,000 ms behind PC clock.
        let srv_t0 = pc_t0 - 2_000.0;

        // Two guns fired in the exact same tick (different muzzle start / velocity) from the same shooter,
        // plus one exact duplicate from a second observer.
        observer.tells(&format!(
            r#"{{"at_ms": {pc_t0}, "ship": "{SHIP}", "shot": {{"fired_ms": {srv_t0}, "arrives_ms": {}, "from": [0.0, 0.0, 0.0], "to": [40000.0, 0.0, 0.0], "tolerance_m": 86.5}}}}"#,
            srv_t0 + 4_000.0
        ));
        observer.tells(&format!(
            r#"{{"at_ms": {pc_t0}, "ship": "{SHIP}", "shot": {{"fired_ms": {srv_t0}, "arrives_ms": {}, "from": [0.0, 20.0, 0.0], "to": [40000.0, 40.0, 0.0], "tolerance_m": 86.5}}}}"#,
            srv_t0 + 4_000.0
        ));
        observer.tells(&format!(
            r#"{{"at_ms": {pc_t0}, "ship": "{SHIP}", "shot": {{"fired_ms": {srv_t0}, "arrives_ms": {}, "from": [0.0, 0.0, 0.0], "to": [40000.0, 0.0, 0.0], "tolerance_m": 86.5}}}}"#,
            srv_t0 + 4_000.0
        ));

        // Flat effect-log line using ts_ms + sim_ms + module + name="slug_fired" (100 ms after server launch).
        observer.tells(&format!(
            r#"{{"ts_ms": {}, "sim_ms": {}, "name": "slug_fired", "ship": "{SHIP}", "ours": false, "module": "9001", "fired_ms": {srv_t0}, "arrives_ms": {}, "start": [0.0, 100.0, 0.0], "velocity": [10000.0, 0.0, 0.0], "tolerance_m": 86.5}}"#,
            pc_t0 + 100.0,
            srv_t0 + 100.0,
            srv_t0 + 4_000.0
        ));

        // 1 s later on PC clock: all 3 distinct slugs are active (duplicate dropped), with ~3 s left despite 2 s clock skew!
        let active = sightings.incoming_slugs([40_000.0, 0.0, 0.0], pc_t0 + 1_000.0, Some(OURS));
        assert_eq!(active.len(), 3, "multi-gun salvo + effect slug must all survive dedup: {active:?}");
        assert!((active[0].left_s - 3.0).abs() < 0.05, "skewed sightings line must keep 3 s left: {:?}", active[0]);
        assert!((active[2].left_s - 3.0).abs() < 0.05, "sim_ms-anchored effect line must keep 3 s left: {:?}", active[2]);

        // Emit slug_ended for module 9001 -> must prune module 9001 and keep the other two.
        observer.tells(&format!(
            r#"{{"ts_ms": {}, "sim_ms": {}, "name": "slug_ended", "ship": "{SHIP}", "ours": false, "module": "9001", "fired_ms": {srv_t0}, "arrives_ms": {}, "start": [0.0, 100.0, 0.0], "velocity": [10000.0, 0.0, 0.0]}}"#,
            pc_t0 + 1_100.0,
            srv_t0 + 1_100.0,
            srv_t0 + 4_000.0
        ));
        let after_end = sightings.incoming_slugs([40_000.0, 0.0, 0.0], pc_t0 + 1_200.0, Some(OURS));
        assert_eq!(after_end.len(), 2, "slug_ended must prune resolved slug and never re-add it: {after_end:?}");
    }

    #[tokio::test(start_paused = true)]
    async fn drain_incoming_shots_emits_non_feral_close_shots_once_and_ignores_ferals_and_far_shots() {
        let observer = Observer::new("drain_shots");
        let sightings = Sightings::of(std::slice::from_ref(&observer.0)).unwrap();
        let t0 = now_ms();

        // 1. Player shot passing right by our ship at [36_000, 0, 0] (no shot_at_us required).
        observer.tells(&format!(
            r#"{{"at_ms": {t0}, "ship": "{SHIP}", "shot": {{"fired_ms": {t0}, "arrives_ms": {}, "from": [0.0, 0.0, 0.0], "to": [36000.0, 40.0, 0.0], "tolerance_m": 86.5}}}}"#,
            t0 + 4_500
        ));
        // 2. Duplicate line for the same shot -> must be deduplicated.
        observer.tells(&format!(
            r#"{{"at_ms": {t0}, "ship": "{SHIP}", "shot": {{"fired_ms": {t0}, "arrives_ms": {}, "from": [0.0, 0.0, 0.0], "to": [36000.0, 40.0, 0.0], "tolerance_m": 86.5}}}}"#,
            t0 + 4_500
        ));
        // 3. Feral (raider type 92100 = Shambler) shot at us -> must not flood incoming_shot.
        observer.tells(&format!(
            r#"{{"at_ms": {t0}, "ship": "2100000088", "type": 92100, "shot_at_us": {{"fired_ms": {t0}, "arrives_ms": {}}}}}"#,
            t0 + 2_000
        ));
        // 4. Far unrelated player shot missing us by 10 km -> ignored.
        observer.tells(&format!(
            r#"{{"at_ms": {t0}, "ship": "2100000077", "shot": {{"fired_ms": {t0}, "arrives_ms": {}, "from": [0.0, 10000.0, 0.0], "to": [36000.0, 10000.0, 0.0], "tolerance_m": 86.5}}}}"#,
            t0 + 4_500
        ));

        let player = NearbyShipSummary {
            ball_id: SHIP.into(),
            name: "Sniper".into(),
            distance_m: 36_000.0,
            ..Default::default()
        };
        let drained = sightings.drain_incoming_shots(Some([36_000.0, 0.0, 0.0]), Some(OURS), &[player], &[]);
        assert_eq!(drained.len(), 1, "{drained:?}");
        assert_eq!(drained[0].shooter_label, "Sniper");
        assert!((drained[0].miss_m.unwrap() - 40.0).abs() < 1.0);
        assert!(sightings.recent_shot_ms(SHIP).is_some());
        // Second drain is empty.
        assert!(sightings.drain_incoming_shots(Some([36_000.0, 0.0, 0.0]), Some(OURS), &[], &[]).is_empty());
    }
}

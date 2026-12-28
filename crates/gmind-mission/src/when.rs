//! `gmind when`: follows the log of a running daemon and tells when something happens to the ship.
//!
//! It reads the log and nothing else, so it costs the game no requests, works on any machine with a copy of the
//! log that grows, and outlasts a restart of the daemon.

use crate::daemon::now_ms;
use crate::resolve::{cargo_qty, norm, parse_vec3, sub};
use crate::safety::{NearbyShipSummary, SafetyLimits, npcs_in, recall_ships, snapshot_from_values};
use anyhow::{Context, Result};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::File;
use std::io::{BufRead, BufReader, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// How often to look whether the log has grown.
const LOOK: Duration = Duration::from_millis(250);
/// Whoever wrote a log that stands still this long is gone. The daemon takes up to 2 minutes to start again, and a
/// copy of the log from another machine can lag by more than one.
const SILENT: Duration = Duration::from_secs(300);
/// Changes that do not press are told at most this often, together. A ship counts as gone when it has not been
/// listed for as long.
const TOLD_APART_MS: u64 = 60_000;
/// A ship is told of again when it has come this many times as near.
const MUCH_CLOSER: f64 = 2.0;
/// How many times as far as the range a ship that was told of has to be to count as gone.
const OUT_OF_RANGE: f64 = 1.5;
/// A mission shows in the log within 10 s of its launch, or as soon as the cast ends that the ship is in. When the
/// last one of its name was over before the watch began and no other has begun by now, that one was meant, or the
/// launch was lost.
const LAUNCHED_MS: u64 = 30_000;
/// After a jump the game names the new system up to 8 s before it gives the ship a position there. Until then it
/// gives the old one, which the ship can not have left by this much.
const SAME_PLACE_M: f64 = 1.0e6;
/// What a ship does, from bad to worse.
const THREATS: [&str; 3] = ["", ", has locked the ship", ", attacks the ship"];

/// What to wait for.
#[derive(Debug, Clone, PartialEq)]
pub enum Condition {
    RaiderWithin { km: f64 },
    PlayerWithin { km: f64 },
    Hold { item: String, amount: f64 },
    NothingCutFor { minutes: f64 },
    FirstCut,
    InSystem { system: String },
    MissionDone,
}

impl std::fmt::Display for Condition {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::RaiderWithin { km } => write!(f, "a raider within {km} km"),
            Self::PlayerWithin { km } => write!(f, "a player within {km} km"),
            Self::Hold { item, amount } => write!(f, "{amount} {item} in the hold"),
            Self::NothingCutFor { minutes } => write!(f, "{minutes} min without a cut"),
            Self::FirstCut => write!(f, "a first cut"),
            Self::InSystem { system } => write!(f, "the ship in {system}"),
            Self::MissionDone => write!(f, "a finished mission"),
        }
    }
}

/// Something to tell.
#[derive(Debug, Clone, PartialEq)]
pub struct News {
    pub text: String,
    /// `None` while the watch goes on. False when it ends before a condition came true.
    pub end: Option<bool>,
}

/// A ship as it was last told of.
#[derive(Debug, Clone)]
struct Told {
    who: String,
    /// The distance by which to tell that it comes closer.
    distance_m: f64,
    threat: usize,
    /// When it was last such a threat, and last seen, and how far away then.
    threat_ms: u64,
    seen_ms: u64,
    seen_m: f64,
}

/// One watch over a log, which it takes in line by line.
#[derive(Debug, Default)]
pub struct When {
    conditions: Vec<Condition>,
    repeat: bool,
    /// The id of the mission that the watch is about, or the part of it before a dash.
    mission: Option<String>,
    limits: SafetyLimits,
    /// Whether the lines are new. Old ones only tell what the ship was at.
    live: bool,
    /// When the first new line was written.
    began_ms: Option<u64>,
    /// When the newest line was written.
    line_ms: u64,
    our_character: Value,
    system_names: HashMap<u64, String>,
    /// The system that the ship is in, and the last time that the game was asked for it.
    system: Option<u64>,
    asked_ms: u64,
    /// The last position that the game gave the ship, with its system and when.
    place: Option<(u64, [f64; 3], u64)>,
    under_way: BTreeSet<String>,
    /// The missions with which the watch ends: those under way when it began, or else the first to start.
    missions: BTreeSet<String>,
    /// How and when the last mission of the name given ended, if it was over before the watch began.
    over_before: Option<(u64, String)>,
    /// Who flies them.
    controller: String,
    /// The last step of a mission, by the id of the mission, what it is, and when it began.
    step: Option<(String, String, u64)>,
    /// When a harvest last brought something aboard, or found its rock.
    cut_ms: Option<u64>,
    /// How many cuts the mission has made, and how many pieces they have brought.
    cuts: u64,
    pieces: u64,
    cargo: Value,
    /// The last entry that told what a ship is, by ball id.
    ships_known: HashMap<String, Value>,
    told: BTreeMap<String, Told>,
    told_ms: u64,
}

impl When {
    /// With `repeat`, tells of every change in the ships that the conditions are about until the mission ends,
    /// and otherwise once, when the first condition comes true. A `mission` may still be to start.
    pub fn new(conditions: Vec<Condition>, repeat: bool, mission: Option<String>) -> Self {
        Self { conditions, repeat, mission, ..Self::default() }
    }

    /// The lines from here on are new.
    pub fn begin(&mut self) {
        self.live = true;
        self.missions = self.under_way.iter().filter(|goal| self.is_about(goal)).cloned().collect();
    }

    fn is_about(&self, goal: &str) -> bool {
        let rest = self.mission.as_ref().map(|mission| goal.strip_prefix(mission.as_str()));
        rest.is_none_or(|rest| rest.is_some_and(|rest| rest.is_empty() || rest.starts_with('-')))
    }

    /// Takes in one line of the log.
    pub fn read(&mut self, line: &str) -> Option<News> {
        // Nearly all lines of an old log are readings, of which only the names of systems still count.
        if !self.live && line.contains(r#""kind":"poll""#) && !line.contains(r#""name":"get_map_info""#) {
            return None;
        }
        let mut entry: Value = serde_json::from_str(line).ok()?;
        if entry["name"] == "list_ships" {
            recall_ships(&mut entry["result"], &mut self.ships_known);
        }
        self.line_ms = entry["ts_ms"].as_u64()?;
        let name = entry["name"].as_str()?;
        let what = if entry["kind"] == "poll" { &entry["result"] } else { &entry["payload"] };
        let over = self.keep_track(name, what, entry["src"].as_str().unwrap_or_default());
        if !self.live {
            return None;
        }
        let (text, end) = match over {
            Some((why, true)) if self.conditions.contains(&Condition::MissionDone) => (why, Some(true)),
            Some((why, _)) => (self.without(&why, self.line_ms), Some(self.repeat)),
            None => {
                let began_ms = *self.began_ms.get_or_insert(self.line_ms);
                let new = if self.repeat { self.changes(name, what) } else { self.first_true(name, what) };
                let too_late = self.missions.is_empty()
                    && self.over_before.is_some()
                    && self.line_ms >= began_ms + LAUNCHED_MS;
                match new {
                    Some(new) => (new, (!self.repeat).then_some(true)),
                    None if too_late => (self.none_has_begun(), Some(false)),
                    None => return None,
                }
            }
        };
        Some(news(self.line_ms, &text, end))
    }

    fn none_has_begun(&self) -> String {
        let name = self.mission.as_ref().map(|name| format!(" {name}")).unwrap_or_default();
        let since = self.over_before.as_ref().map(|(at_ms, how)| format!(" since {} ({how})", clock(*at_ms)));
        format!("no mission{name} has begun{}", since.unwrap_or_default())
    }

    /// Ends the watch at this time for a reason that is not in the log.
    pub fn give_up(&mut self, mut why: String, now_ms: u64) -> News {
        if !self.live {
            self.begin();
        }
        if self.missions.is_empty() {
            why += &format!(", {}", self.none_has_begun());
        }
        news(now_ms, &self.without(&why, now_ms), Some(false))
    }

    /// Keeps up with what the ship is at. Says why when the watch can end no other way any more, and whether the
    /// mission is done.
    fn keep_track(&mut self, name: &str, what: &Value, src: &str) -> Option<(String, bool)> {
        let line_ms = self.line_ms;
        let mut name_system = |id: &str, name: &str| {
            if let (Some(id), Some(name)) = (what[id].as_u64(), what[name].as_str()) {
                self.system_names.insert(id, name.to_owned());
            }
        };
        match name {
            "get_map_info" => name_system("system_id", "title"),
            "jumped" => name_system("to_solar_system_id", "to_solar_system_name"),
            "gate_jump" => name_system("dest_system_id", "dest_system_name"),
            "get_ship_state" => {
                self.asked_ms = line_ms;
                self.system = what["solar_system_id"].as_u64().or(self.system);
                let (system, position) = (self.system?, parse_vec3(&what["position"])?);
                let left_from = self.place.filter(|(before, ..)| *before != system);
                if left_from.is_none_or(|(_, before, _)| norm(sub(position, before)) > SAME_PLACE_M) {
                    self.place = Some((system, position, line_ms));
                }
            }
            "list_cargo" if what.is_object() => self.cargo = what.clone(),
            "harvest_search" => _ = self.cut_ms.get_or_insert(line_ms),
            "mining_cycle" => {
                let pieces = what["pieces_taken"].as_u64().unwrap_or(0);
                (self.cuts, self.pieces) = (self.cuts + 1, self.pieces + pieces);
                if pieces > 0 {
                    self.cut_ms = Some(line_ms);
                }
            }
            "start" => {
                self.our_character = what["character_id"].clone();
                // A daemon that starts again tells anew of a mission that it goes on with.
                self.under_way.clear();
                if self.live && !self.missions.is_empty() && src != self.controller {
                    return Some((format!("{src} has taken over the ship"), false));
                }
            }
            "arbiter" | "goal_error" | "mission_done" | "stack_skipped" | "goal_failed" | "goal_removed" => {
                let goal = what["goal_id"].as_str()?;
                if goal.starts_with("P0:") || goal.starts_with("P1:") {
                    return None;
                }
                self.cut_ms = None;
                let why = |key: &str| what[key].as_str().unwrap_or_default();
                let end = match name {
                    "arbiter" => {
                        self.controller = src.to_owned();
                        if self.under_way.insert(goal.to_owned()) {
                            (self.cuts, self.pieces) = (0, 0);
                        }
                        if self.live && self.missions.is_empty() && self.is_about(goal) {
                            self.missions.insert(goal.to_owned());
                        }
                        let number = match (what["step"].as_u64(), what["steps"].as_u64()) {
                            (Some(step), Some(steps)) => format!(" ({step} of {steps})"),
                            _ => String::new(),
                        };
                        self.step = Some((goal.to_owned(), why("reason").to_owned() + &number, line_ms));
                        return None;
                    }
                    "goal_error" => {
                        let failed = format!("attempt {} failed: {}", what["attempt"], why("error"));
                        self.step = Some((goal.to_owned(), failed, line_ms));
                        return None;
                    }
                    "goal_failed" => {
                        // The last attempt failed with the same words.
                        self.step.take_if(|(_, what, _)| what.ends_with(why("error")));
                        format!("failed: {}", why("error"))
                    }
                    "goal_removed" => format!("ended: {}", why("reason")),
                    "stack_skipped" if why("reason") == "previously_failed" => {
                        let detail = why("error");
                        if detail.is_empty() { "failed earlier".to_owned() } else { format!("failed earlier: {detail}") }
                    }
                    _ => "is done".to_owned(),
                };
                self.under_way.remove(goal);
                let end = format!("mission {goal} {end}");
                if self.missions.remove(goal) && self.missions.is_empty() {
                    let done = !matches!(name, "goal_failed" | "goal_removed")
                        && !(name == "stack_skipped" && why("reason") == "previously_failed");
                    return Some((end, done));
                }
                if !self.live && self.mission.is_some() && self.is_about(goal) {
                    self.over_before = Some((line_ms, end));
                }
            }
            _ => {}
        }
        None
    }

    /// The end of a watch in which nothing came true, and where things stand at this time.
    fn without(&self, why: &str, now_ms: u64) -> String {
        if self.repeat {
            return format!("{why}, which ends this watch");
        }
        let missed = self.conditions.iter().map(|wanted| match wanted {
            Condition::Hold { item, .. } if !self.cargo.is_null() => {
                format!("{wanted} ({:.0} so far)", cargo_qty(&self.cargo, item))
            }
            Condition::FirstCut if self.cuts > 0 => format!("{wanted} ({} brought nothing)", self.cuts),
            _ => wanted.to_string(),
        });
        let mut text = format!("{why}, without {}", missed.collect::<Vec<_>>().join(" or "));
        let age_s = |ms: u64| now_ms.saturating_sub(ms) / 1_000;
        if let Some((goal, what, since_ms)) = &self.step {
            text += &format!("; last step of {goal}: {what}, {} s ago", age_s(*since_ms));
        }
        if let Some(system) = self.system {
            let name = self.system_names.get(&system).cloned();
            text += &format!("; the ship is in {}", name.unwrap_or_else(|| format!("system {system}")));
            match self.place {
                Some((.., seen_ms)) if seen_ms == self.asked_ms => {}
                Some((.., seen_ms)) => text += &format!(", without a position for {} s", age_s(seen_ms)),
                None => text += ", without a position",
            }
        }
        text + &format!("; newest line of the log {} s old", age_s(self.line_ms))
    }

    fn first_true(&self, name: &str, what: &Value) -> Option<String> {
        if name == "list_ships" {
            let ships = self.ships(what, 1.0);
            return ships.first().map(|ship| describe(ship, ""));
        }
        self.conditions.iter().find_map(|wanted| match wanted {
            Condition::Hold { item, amount } if name == "list_cargo" => {
                let held = cargo_qty(what, item);
                (held >= *amount).then(|| format!("the hold has {held:.0} {item}"))
            }
            Condition::FirstCut => (self.pieces > 0).then(|| format!("{} pieces cut so far", self.pieces)),
            Condition::InSystem { system } => {
                let here = self.system_names.get(&self.place?.0)?;
                here.eq_ignore_ascii_case(system).then(|| format!("the ship is in {here}"))
            }
            Condition::NothingCutFor { minutes } => {
                let idle_min = self.line_ms.saturating_sub(self.cut_ms?) as f64 / 60_000.0;
                (idle_min >= *minutes).then(|| format!("nothing cut for {idle_min:.0} min"))
            }
            _ => None,
        })
    }

    /// The ships that the conditions are about, nearest first, out to this many times their range.
    fn ships(&self, list: &Value, times: f64) -> Vec<NearbyShipSummary> {
        let (us, none) = (json!({"character_id": self.our_character}), Value::Null);
        let mut ships = snapshot_from_values(&us, &none, &none, &none, list, &self.limits).all_players;
        ships.extend(npcs_in(list));
        ships.retain(|ship| {
            self.conditions.iter().any(|wanted| match wanted {
                Condition::RaiderWithin { km } => ship.npc && ship.distance_m <= km * 1_000.0 * times,
                Condition::PlayerWithin { km } => !ship.npc && ship.distance_m <= km * 1_000.0 * times,
                _ => false,
            })
        });
        ships.sort_by(|a, b| a.distance_m.total_cmp(&b.distance_m));
        ships
    }

    /// What is new about the ships since they were last told of. Only a lock or an attack does not wait until the
    /// last news is old enough.
    fn changes(&mut self, name: &str, list: &Value) -> Option<String> {
        if name != "list_ships" {
            return None;
        }
        let (now_ms, near) = (self.line_ms, self.ships(list, 1.0));
        let (mut news, mut presses) = (Vec::new(), false);
        for ship in self.ships(list, OUT_OF_RANGE) {
            let (distance_m, threat) = (ship.distance_m, threat(&ship));
            let mut before = String::new();
            if let Some(told) = self.told.get_mut(&ship.ball_id) {
                (told.seen_ms, told.seen_m) = (now_ms, distance_m);
                // One that went away and comes back is told of again.
                told.distance_m = told.distance_m.max(distance_m / MUCH_CLOSER);
                if threat >= told.threat {
                    told.threat_ms = now_ms;
                } else if now_ms - told.threat_ms >= TOLD_APART_MS {
                    told.threat = threat;
                }
                if threat <= told.threat && distance_m > told.distance_m / MUCH_CLOSER {
                    continue;
                }
                presses |= threat > told.threat;
                before = format!(", {:.1} before", told.distance_m / 1_000.0);
            } else if !near.contains(&ship) {
                continue;
            } else {
                presses |= threat > 0;
            }
            let who = who(&ship);
            let told = Told { who, distance_m, threat, threat_ms: now_ms, seen_ms: now_ms, seen_m: distance_m };
            news.push((ship.ball_id.clone(), describe(&ship, &before), Some(told)));
        }
        for (id, told) in &self.told {
            if now_ms - told.seen_ms >= TOLD_APART_MS {
                let text = format!("{} is gone, last seen {:.1} km away", told.who, told.seen_m / 1_000.0);
                news.push((id.clone(), text, None));
            }
        }
        if news.is_empty() || !presses && now_ms - self.told_ms < TOLD_APART_MS {
            return None;
        }
        self.told_ms = now_ms;
        let mut texts = Vec::new();
        for (id, text, told) in news {
            texts.push(text);
            match told {
                Some(told) => _ = self.told.insert(id, told),
                None => _ = self.told.remove(&id),
            }
        }
        Some(texts.join("; "))
    }
}

fn news(at_ms: u64, text: &str, end: Option<bool>) -> News {
    News { text: format!("{}: {text}", clock(at_ms)), end }
}

fn clock(at_ms: u64) -> String {
    let seconds = at_ms / 1_000;
    let (hour, minute, second) = (seconds / 3_600 % 24, seconds / 60 % 60, seconds % 60);
    format!("{hour:02}:{minute:02}:{second:02} UTC")
}

fn threat(ship: &NearbyShipSummary) -> usize {
    if ship.attacking_me { 2 } else { usize::from(ship.targeting_me) }
}

/// Names come from other players, so they are quoted.
fn who(ship: &NearbyShipSummary) -> String {
    let (kind, names) = if ship.npc {
        ("raider", [&ship.type_name, &ship.name])
    } else {
        ("player", [&ship.name, &ship.type_name])
    };
    let name = names.into_iter().find(|name| !name.is_empty());
    name.map_or("unknown ship".to_owned(), |name| format!("{kind} {name:?}"))
}

fn describe(ship: &NearbyShipSummary, before: &str) -> String {
    format!("{} {:.1} km away{before}{}", who(ship), ship.distance_m / 1_000.0, THREATS[threat(ship)])
}

/// When a line was written, without reading all of it.
fn written_ms(line: &str) -> Option<u64> {
    let (_, rest) = line.rsplit_once(r#""ts_ms":"#)?;
    rest.split(|c: char| !c.is_ascii_digit()).next()?.parse().ok()
}

/// The whole lines of a log that grows, and that a new one replaces every day.
#[derive(Debug)]
pub struct LogLines {
    path: PathBuf,
    read_to: u64,
    open: Option<BufReader<File>>,
}

impl LogLines {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into(), read_to: 0, open: None }
    }

    /// Only those that are written from now on.
    pub fn from_now_on(path: &Path) -> Self {
        Self { read_to: std::fs::metadata(path).map_or(0, |log| log.len()), ..Self::new(path) }
    }

    fn reader(&mut self) -> std::io::Result<&mut BufReader<File>> {
        if self.open.is_none() {
            let mut log = File::open(&self.path)?;
            if log.metadata()?.len() < self.read_to {
                self.read_to = 0;
            }
            log.seek(SeekFrom::Start(self.read_to))?;
            self.open = Some(BufReader::new(log));
        }
        Ok(self.open.as_mut().expect("just opened"))
    }
}

impl Iterator for LogLines {
    type Item = String;

    /// The next line, or `None` when there is none for now.
    fn next(&mut self) -> Option<String> {
        let mut line = Vec::new();
        let read = self.reader().and_then(|log| log.read_until(b'\n', &mut line));
        // The rest of a line may still come, and a log that is just being replaced is missing for a moment.
        if read.is_err() || !line.ends_with(b"\n") {
            self.open = None;
            return None;
        }
        self.read_to += line.len() as u64;
        Some(String::from_utf8_lossy(&line).into_owned())
    }
}

/// Follows a log until the watch ends, at the latest after `within`, and hands over what there is to tell. False when
/// the watch ended before a condition came true.
pub fn follow_log(
    path: &Path,
    mut when: When,
    within: Option<Duration>,
    mut tell: impl FnMut(&News) -> Result<()>,
) -> Result<bool> {
    let (began, began_ms) = (Instant::now(), now_ms());
    File::open(path).with_context(|| format!("opening the log {}", path.display()))?;
    let mut log = LogLines::new(path);
    let mut grew = Instant::now();
    let last = loop {
        if let Some(within) = within.filter(|within| began.elapsed() >= *within) {
            break when.give_up(format!("{} s are over", within.as_secs()), now_ms());
        }
        let Some(line) = log.next() else {
            if grew.elapsed() >= SILENT {
                let why = format!("nobody has written to the log for {} min", SILENT.as_secs() / 60);
                break when.give_up(why, now_ms());
            }
            std::thread::sleep(LOOK);
            continue;
        };
        grew = Instant::now();
        // A line is as old as it says. A long log takes seconds to read, and a copy can lag.
        if !when.live && written_ms(&line) >= Some(began_ms) {
            when.begin();
        }
        match when.read(&line) {
            Some(news) if news.end.is_some() => break news,
            Some(news) => tell(&news)?,
            None => {}
        }
    };
    tell(&last)?;
    Ok(last.end == Some(true))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    const US: u64 = 7;

    /// One line of a log, written this many seconds after midnight.
    fn line_of(at_s: u64, kind: &str, name: &str, what: Value) -> String {
        let (field, ts_ms) = (if kind == "poll" { "result" } else { "payload" }, (at_s + 86_400) * 1_000);
        json!({"kind": kind, "name": name, "src": "gmind-daemon", "ts_ms": ts_ms, field: what}).to_string()
    }

    fn goal(at_s: u64, name: &str, id: &str) -> String {
        let what = json!({"goal_id": id, "error": "the rock is gone", "reason": "removed from stack manifest"});
        line_of(at_s, "decision", name, what)
    }

    fn raider(km: f64) -> Value {
        let id = format!("raider {km}");
        json!({"ball_id": id, "npc": true, "pilot_id": null, "type_name": "Husk", "distance": km * 1_000.0})
    }

    fn player(name: &str, km: f64) -> Value {
        json!({"ball_id": name, "npc": false, "pilot_id": 9, "pilot_name": name, "distance": km * 1_000.0})
    }

    fn ships(at_s: u64, ships: &[Value]) -> String {
        line_of(at_s, "poll", "list_ships", json!({"ships": ships}))
    }

    /// What a watch tells that begins after the first `old` of these lines.
    fn told(mut when: When, old: usize, lines: &[String]) -> Vec<(String, Option<bool>)> {
        let mut told = Vec::new();
        for (i, line) in lines.iter().enumerate() {
            if i == old {
                when.begin();
            }
            let news = when.read(line);
            told.extend(news.map(|news| (news.text, news.end)));
        }
        told
    }

    #[test]
    fn a_condition_comes_true_with_the_first_new_line_that_shows_it() {
        let start = line_of(0, "meta", "start", json!({"character_id": US}));
        let cargo = |at_s, more: f64| {
            let stack = |quantity: f64| json!({"type_name": "Pyroxenite", "quantity": quantity});
            let other = json!({"type_name": "Olivine", "quantity": 900.0});
            line_of(at_s, "poll", "list_cargo", json!({"items": [stack(30.0), other, stack(more)]}))
        };
        let state = |at_s, id: u64, position: Value| {
            line_of(at_s, "poll", "get_ship_state", json!({"solar_system_id": id, "position": position}))
        };
        let cycle = |at_s, pieces: u64| line_of(at_s, "decision", "mining_cycle", json!({"pieces_taken": pieces}));
        let jumped = json!({"to_solar_system_id": 2, "to_solar_system_name": "Beta"});
        let (here, there) = (json!([1.0e9, 0.0, 0.0]), json!([-3.0e9, 0.0, 0.0]));
        let mut empty_hull = player("Nobody", 2.0);
        (empty_hull["pilot_id"], empty_hull["type_name"]) = (Value::Null, json!("Assembly"));
        // The game has lost the details of this one.
        let mut lost = raider(3.0);
        (lost["npc"], lost["type_name"]) = (json!(false), json!(""));
        let mut our_hull = player("Us", 1.0);
        our_hull["pilot_id"] = json!(US);
        let cases = [
            (
                Condition::RaiderWithin { km: 45.0 },
                vec![
                    ships(1, &[raider(10.0)]),
                    ships(2, &[raider(45.1), player("Stranger", 5.0)]),
                    ships(3, &[raider(44.0), raider(42.0)]),
                ],
                "00:00:03 UTC: raider \"Husk\" 42.0 km away",
            ),
            (
                Condition::PlayerWithin { km: 60.0 },
                vec![
                    ships(1, &[player("Stranger", 5.0)]),
                    ships(2, &[player("Stranger", 60.1), our_hull, empty_hull, raider(3.0)]),
                    ships(3, &[player("Stranger", 60.1), lost]),
                    ships(3_661, &[player("Stranger", 59.5)]),
                ],
                "01:01:01 UTC: player \"Stranger\" 59.5 km away",
            ),
            (
                Condition::Hold { item: "pyroxenite".into(), amount: 60.0 },
                vec![cargo(1, 40.0), cargo(2, 29.0), cargo(3, 31.0)],
                "00:00:03 UTC: the hold has 61 pyroxenite",
            ),
            (
                Condition::InSystem { system: "beta".into() },
                vec![
                    line_of(1, "event", "jumped", jumped),
                    state(2, 1, here.clone()),
                    // The system is known before it has loaded.
                    state(3, 2, here.clone()),
                    state(4, 2, Value::Null),
                    state(5, 2, there),
                ],
                "00:00:05 UTC: the ship is in Beta",
            ),
            (
                Condition::FirstCut,
                vec![goal(1, "arbiter", "a"), cycle(2, 0), cycle(3, 4), cycle(4, 1)],
                "00:00:03 UTC: 4 pieces cut so far",
            ),
            // One that was cut before the watch began counts, unless another mission did.
            (
                Condition::FirstCut,
                vec![cycle(1, 2), state(2, 1, Value::Null), cycle(3, 1)],
                "00:00:02 UTC: 2 pieces cut so far",
            ),
            (
                Condition::FirstCut,
                vec![cycle(1, 2), goal(2, "arbiter", "b"), cycle(3, 1)],
                "00:00:03 UTC: 1 pieces cut so far",
            ),
            (
                Condition::MissionDone,
                vec![goal(1, "arbiter", "a"), goal(2, "arbiter", "a"), goal(3, "mission_done", "a")],
                "00:00:03 UTC: mission a is done",
            ),
            (
                Condition::NothingCutFor { minutes: 3.0 },
                vec![
                    line_of(5, "decision", "harvest_search", json!({"found": true})),
                    cycle(100, 4),
                    cycle(190, 0),
                    state(279, 1, here.clone()),
                    state(280, 1, here),
                ],
                "00:04:40 UTC: nothing cut for 3 min",
            ),
        ];
        for (condition, mut lines, text) in cases {
            lines.insert(0, start.clone());
            lines.push(lines.last().unwrap().clone());
            let all = told(When::new(vec![condition.clone()], false, None), 2, &lines);
            assert_eq!(all.first(), Some(&(text.to_owned(), Some(true))), "{condition}: {all:?}");
        }
    }

    #[test]
    fn a_watch_ends_with_the_mission_it_began_in() {
        // What the log says before and after the watch begins, one line each, and why the last one ends the watch.
        let cases = [
            ("arbiter a", "arbiter b, mission_done b, mission_done a", "mission a is done"),
            ("arbiter a", "goal_failed a", "mission a failed: the rock is gone"),
            ("arbiter a", "goal_removed a", "mission a ended: removed from stack manifest"),
            ("arbiter a", "start gmind-daemon, stack_skipped a", "mission a is done"),
            ("arbiter a", "start gmind-daemon, start standby", "standby has taken over the ship"),
            // Of two missions under way, the last to end.
            ("arbiter a, arbiter b", "mission_done a, mission_done b", "mission b is done"),
            // Without one, the next to start. What only guards the ship is none.
            ("", "arbiter P0:safety, mission_done P0:safety, arbiter a, mission_done a", "mission a is done"),
            ("arbiter a, mission_done a", "start standby, start gmind-daemon, arbiter b, mission_done b", "mission b is done"),
            ("arbiter a, start gmind-daemon", "arbiter b, mission_done b", "mission b is done"),
        ];
        for (old, new, why) in cases {
            let write = |line: &str| match line.split_once(' ').unwrap() {
                ("start", src) => line_of(0, "meta", "start", json!({})).replace("gmind-daemon", src),
                (name, id) => goal(0, name, id),
            };
            let lines = |all: &str| all.split(", ").filter(|line| !line.is_empty()).map(write).collect::<Vec<_>>();
            let (old_lines, all) = (lines(old).len(), [lines(old), lines(new)].concat());
            for (repeat, rest) in [(false, ", without a raider within 45 km; "), (true, ", which ends this watch")] {
                let when = When::new(vec![Condition::RaiderWithin { km: 45.0 }], repeat, None);
                let told = told(when, old_lines, &all);
                assert_eq!(told.len(), 1, "{old} | {new}: {told:?}");
                assert!(told[0].0.starts_with(&format!("00:00:00 UTC: {why}{rest}")), "{old} | {new}: {told:?}");
                assert_eq!(told[0].1, Some(repeat));
            }
            // Only a mission that is done is one that was waited for.
            let done = told(When::new(vec![Condition::MissionDone], false, None), old_lines, &all);
            assert_eq!(done[0].1, Some(why.ends_with("is done")), "{old} | {new}: {done:?}");
        }
    }

    #[test]
    fn a_named_mission_is_followed_even_if_another_one_still_flies() {
        let lines = |old: &str, new: &str| {
            let write = |line: &str| line.split_once(' ').map(|(name, id)| goal(0, name, id)).unwrap();
            [old, new].map(|lines| lines.split(", ").map(write).collect::<Vec<_>>())
        };
        let [old, new] = lines(
            "arbiter mine-1",
            "goal_removed mine-1, arbiter miner-2, mission_done miner-2, arbiter mine-3, goal_failed mine-3",
        );
        for (name, ended) in [
            (None, "mission mine-1 ended"),
            (Some("miner"), "mission miner-2 is done"),
            (Some("mine-3"), "mission mine-3 failed"),
            (Some("mine"), "mission mine-1 ended"),
            (Some("min"), ""),
        ] {
            let when = When::new(vec![Condition::FirstCut], false, name.map(str::to_owned));
            let told = told(when, old.len(), &[old.clone(), new.clone()].concat());
            let text = told.first().map_or("", |(text, _)| text.as_str());
            assert!(text.contains(ended) && text.is_empty() == ended.is_empty(), "{name:?}: {text}");
        }
    }

    #[test]
    fn a_named_mission_that_was_over_before_is_told_unless_another_of_its_name_begins() {
        let of = |line: &str| {
            let [at_s, name, id] = line.split(' ').collect::<Vec<_>>()[..] else { panic!("{line}") };
            goal(at_s.parse().unwrap(), name, id)
        };
        // Another mission goes on all the while.
        let quiet = "100 arbiter other-1, 129 arbiter other-1, 130 arbiter other-1";
        let next = "100 arbiter other-1, 129 arbiter mine-2, 150 arbiter mine-2, 200 mission_done mine-2";
        let done = "no mission mine has begun since 00:00:10 UTC (mission mine-1 is done)";
        let failed = "no mission mine has begun since 00:00:10 UTC (mission mine-1 failed: the rock is gone)";
        for (name, old, new, text) in [
            (Some("mine"), "10 mission_done mine-1", quiet, done),
            (Some("mine-1"), "10 mission_done mine-1", quiet, &done.replacen("mine", "mine-1", 1)),
            (Some("mine"), "10 goal_failed mine-1", quiet, failed),
            // The one of today is meant although yesterday's is over, and one that is still under way.
            (Some("mine"), "10 mission_done mine-1", next, "mission mine-2 is done"),
            (Some("mine"), "9 arbiter mine-2, 10 mission_done mine-1", next, "mission mine-2 is done"),
            // Nothing is known of it, so it is to come.
            (Some("mine"), "10 mission_done other-0", next, "mission mine-2 is done"),
            (Some("mine"), "10 mission_done other-0", quiet, ""),
            (None, "10 mission_done mine-1", "100 arbiter P0:safety, 200 arbiter P0:safety", ""),
        ] {
            let lines = |all: &str| all.split(", ").map(of).collect::<Vec<_>>();
            let (before, all) = (lines(old).len(), [lines(old), lines(new)].concat());
            for repeat in [false, true] {
                let wanted = if repeat { Condition::RaiderWithin { km: 45.0 } } else { Condition::MissionDone };
                let told = told(When::new(vec![wanted], repeat, name.map(str::to_owned)), before, &all);
                let (last, end) = told.first().cloned().unwrap_or_default();
                assert!(last.contains(text) && last.is_empty() == text.is_empty(), "{old} | {new}: {told:?}");
                assert_eq!(end, (!text.is_empty()).then(|| !text.starts_with("no mission")), "{old} | {new}");
                assert!(text != done || last.starts_with("00:02:10 UTC: "), "{last}");
            }
        }
        // Nor does it take a log that goes on.
        let mut when = When::new(vec![Condition::MissionDone], false, Some("mine".into()));
        assert_eq!(when.read(&goal(10, "mission_done", "mine-1")), None);
        let last = when.give_up("60 s are over".into(), 86_500_000).text;
        assert!(last.starts_with(&format!("00:01:40 UTC: 60 s are over, {done}, without a finished mission")), "{last}");
    }

    #[test]
    fn a_watch_that_ends_without_success_says_where_the_mission_stands() {
        let state = |at_s, position: Value| {
            line_of(at_s, "poll", "get_ship_state", json!({"solar_system_id": 2, "position": position}))
        };
        let cargo = |at_s, quantity: f64| {
            let items = json!([{"type_name": "Ore", "quantity": quantity}]);
            line_of(at_s, "poll", "list_cargo", json!({"items": items}))
        };
        let step = json!({"goal_id": "a", "reason": "jump stargate Beta", "step": 3, "steps": 7});
        let jumped = json!({"to_solar_system_id": 2, "to_solar_system_name": "Beta"});
        let hold = |item: &str, amount| Condition::Hold { item: item.into(), amount };
        let new = || When::new(vec![hold("Ore", 6.0), hold("Gem", 1.0)], false, Some("a".into()));
        let mut when = new();
        assert_eq!(
            when.give_up("60 s are over".into(), 86_400_000).text,
            "00:00:00 UTC: 60 s are over, no mission a has begun, without 6 Ore in the hold or 1 Gem in the hold; \
             newest line of the log 86400 s old",
        );
        // Nothing has come after the old lines.
        let mut dead = new();
        assert_eq!(dead.read(&goal(1, "arbiter", "a")), None);
        assert!(dead.give_up("60 s are over".into(), 86_461_000).text.contains("60 s are over, without 6 Ore"));
        when.begin();
        for line in [
            line_of(1, "decision", "arbiter", step),
            cargo(2, 4.0),
            state(3, json!([0.0, 0.0, 0.0])),
            line_of(4, "event", "jumped", jumped),
            state(5, Value::Null),
            line_of(9, "poll", "get_ship_state", Value::Null),
        ] {
            assert_eq!(when.read(&line), None);
        }
        let last = when.give_up("60 s are over".into(), 86_461_000);
        assert_eq!(
            last.text,
            "00:01:01 UTC: 60 s are over, without 6 Ore in the hold (4 so far) or 1 Gem in the hold (0 so far); \
             last step of a: jump stargate Beta (3 of 7), 60 s ago; the ship is in Beta, without a position for 58 s; \
             newest line of the log 52 s old",
        );
        assert_eq!(last.end, Some(false));
        // A failed attempt is its last step, unless the mission ends with it.
        for (at_s, error, last_step) in [
            (62, "module busy", "; last step of a: attempt 2 failed: module busy, 2 s ago"),
            (66, "the rock is gone", ""),
        ] {
            let tried = json!({"goal_id": "a", "attempt": 2, "error": error});
            assert_eq!(when.read(&line_of(at_s, "decision", "goal_error", tried)), None);
            assert_eq!(when.read(&state(at_s + 1, json!([0.0, 0.0, 0.0]))), None);
            assert_eq!(
                when.read(&goal(at_s + 2, "goal_failed", "a")).unwrap().text,
                format!(
                    "00:01:{:02} UTC: mission a failed: the rock is gone, without 6 Ore in the hold (4 so far) or 1 Gem \
                     in the hold (0 so far){last_step}; the ship is in Beta; newest line of the log 0 s old",
                    at_s - 58,
                ),
            );
            assert_eq!(when.read(&goal(at_s + 3, "arbiter", "a")), None);
        }
        assert_eq!(when.read(&cargo(70, 6.0)).unwrap().text, "00:01:10 UTC: the hold has 6 Ore");
        assert_eq!(new().read(&cargo(70, 6.0)), None, "old");
    }

    #[test]
    fn a_repeating_watch_tells_only_of_changes_to_act_on() {
        let doing = |mut ship: Value, what: &str| {
            ship[what] = json!(true);
            ship
        };
        let (parked, near) = (player("Parked", 30.0), |km| player("Near", km));
        let mut lines = vec![goal(0, "arbiter", "a")];
        let mut see = |from_s: u64, to_s: u64, listed: &[Value]| {
            lines.extend((from_s..=to_s).map(|at_s| ships(at_s, listed)));
        };
        // A neighbour that does nothing for hours, and another beyond the range.
        see(1, 7_200, &[parked.clone(), player("Far", 101.0)]);
        see(7_201, 7_210, &[parked.clone(), near(80.0)]);
        see(7_211, 7_260, &[parked.clone(), near(40.1)]);
        // Soon after the last news, half as far waits for its minute, and a lock does not.
        see(7_261, 7_270, &[parked.clone(), near(39.0)]);
        see(7_271, 7_280, &[parked.clone(), near(12.0)]);
        see(7_281, 7_290, &[parked.clone(), doing(near(12.0), "targeting_me")]);
        see(7_291, 7_300, &[parked.clone(), doing(near(11.0), "attacking_me")]);
        // Out of sight for a moment, and beyond the range by a little, it is not gone.
        see(7_301, 7_330, std::slice::from_ref(&parked));
        see(7_331, 7_400, &[parked.clone(), near(99.0)]);
        // A minute after its last threat, a new one from there is news. It then comes back.
        see(7_401, 7_401, &[parked.clone(), doing(near(99.0), "targeting_me")]);
        see(7_402, 7_470, &[parked.clone(), near(29.0)]);
        // One that attacks as it comes into view does not wait for its minute either. Then both leave.
        see(7_471, 7_471, &[parked.clone(), near(29.0), doing(player("Ambusher", 5.0), "attacking_me")]);
        see(7_472, 7_560, &[parked.clone(), near(151.0)]);
        see(7_561, 7_660, &[]);
        lines.push(goal(7_661, "mission_done", "a"));
        let all = told(When::new(vec![Condition::PlayerWithin { km: 90.0 }], true, None), 1, &lines);
        let texts: Vec<&str> = all.iter().map(|(text, _)| text.as_str()).collect();
        let expected = [
            "00:00:01 UTC: player \"Parked\" 30.0 km away",
            "02:00:01 UTC: player \"Near\" 80.0 km away",
            "02:01:01 UTC: player \"Near\" 39.0 km away, 80.0 before",
            "02:01:21 UTC: player \"Near\" 12.0 km away, 39.0 before, has locked the ship",
            "02:01:31 UTC: player \"Near\" 11.0 km away, 12.0 before, attacks the ship",
            "02:03:21 UTC: player \"Near\" 99.0 km away, 49.5 before, has locked the ship",
            "02:04:21 UTC: player \"Near\" 29.0 km away, 99.0 before",
            "02:04:31 UTC: player \"Ambusher\" 5.0 km away, attacks the ship",
            "02:05:31 UTC: player \"Ambusher\" is gone, last seen 5.0 km away; \
             player \"Near\" is gone, last seen 29.0 km away",
            "02:07:00 UTC: player \"Parked\" is gone, last seen 30.0 km away",
            "02:07:41 UTC: mission a is done, which ends this watch",
        ];
        assert_eq!(texts, expected, "{texts:#?}");
        assert!(all.iter().rev().skip(1).all(|(_, end)| end.is_none()));
    }

    #[test]
    fn a_log_is_read_by_whole_lines_and_from_the_start_when_a_new_one_replaces_it() {
        let path = std::env::temp_dir().join(format!("gmind_when_{}.ndjson", std::process::id()));
        let append = |text: &str| {
            let log = std::fs::OpenOptions::new().create(true).append(true).open(&path);
            log.unwrap().write_all(text.as_bytes()).unwrap();
        };
        let _ = std::fs::remove_file(&path);
        append("one\ntwo\nthr");
        let mut log = LogLines::new(&path);
        let mut read = || std::iter::from_fn(|| log.next()).collect::<Vec<_>>().concat();
        assert_eq!(read(), "one\ntwo\n");
        assert_eq!(read(), "");
        append("ee\nfour\n");
        assert_eq!(read(), "three\nfour\n");
        std::fs::remove_file(&path).unwrap();
        assert_eq!(read(), "");
        append("new\n");
        assert_eq!(read(), "new\n");
        std::fs::remove_file(&path).unwrap();
    }
}

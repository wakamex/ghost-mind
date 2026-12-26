//! What other observers tell of the ships around, such as a friend's ship or a tracker of the pilot's own.
//!
//! Each of them writes a file, one JSON object a line, for `gmind daemon run --sightings FILE`. `ship` is the ball id of
//! the ship that the line is about, and `at_ms` when it did so, in Unix milliseconds:
//!
//! - `{"at_ms": 1798000000000, "ship": "2100000001", "type": 99449, "following": "2100000002"}`: it flies after another
//!   ship from now on.
//! - `{"at_ms": 1798000000000, "ship": "2100000001", "type": 99449, "shot_at_us": {"fired_ms": 1798000000000}}`:
//!   it has shot at ours.
//!
//! `type` and `following` may be `null` or missing, which only means that the line does not tell. The same goes for a
//! file that is missing or silent. Every look at the ships around completes what the game lists by these lines, because
//! the game tells some of it later, and some of it not at all. Whatever else a line holds counts for nothing.

use crate::daemon::now_ms;
use crate::safety::is_told;
use crate::when::LogLines;
use ghost_world::shapes::parse_id_string;
use gmind_client::GhostClient;
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, PoisonError};

/// For how long a ship counts as an attacker for a line that makes it one. No gun of a raider takes longer than 12 s from
/// one shot to the next, so by then the game's own list tells who attacks.
const COUNTS_MS: u64 = 15_000;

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
}

#[derive(Debug, Default)]
struct Sighted {
    raider: Option<&'static str>,
    /// Since when it flies after which ship.
    follows: Option<(u64, String)>,
    shot_ms: Option<u64>,
}

#[derive(Deserialize)]
struct Line {
    at_ms: u64,
    ship: String,
    #[serde(rename = "type")]
    type_id: Option<u64>,
    following: Option<String>,
    shot_at_us: Option<Shot>,
}

#[derive(Deserialize)]
struct Shot {
    fired_ms: u64,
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
            let Ok(Line { at_ms, ship, type_id, following, shot_at_us }) = serde_json::from_str(&line) else { continue };
            let sighted = self.ships.entry(ship).or_default();
            let raider = RAIDERS.iter().find(|(id, _)| Some(*id) == type_id);
            sighted.raider = raider.map(|(_, name)| *name).or(sighted.raider);
            // Another file may have told of something later.
            if let Some(whom) = following
                && sighted.follows.as_ref().is_none_or(|(since, _)| *since <= at_ms)
            {
                sighted.follows = Some((at_ms, whom));
            }
            sighted.shot_ms = sighted.shot_ms.max(shot_at_us.map(|shot| shot.fired_ms));
        }
    }
}

impl Sightings {
    /// Those in `files`, if there are any files.
    pub fn of(files: &[PathBuf]) -> Option<Arc<Self>> {
        let files: Vec<_> = files.iter().map(LogLines::new).collect();
        (!files.is_empty()).then(|| Arc::new(Self(Mutex::new(Told { files, ships: HashMap::new() }))))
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
}

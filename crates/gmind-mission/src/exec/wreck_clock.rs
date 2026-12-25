//! When a system gets new wrecks, by what the events tell of those around the ship.
//!
//! The game takes all wrecks of a system away at the same moment and puts out new ones 2 to 16 s later. The time from
//! one such exchange to the next lies between 62 and 71 minutes. It is much the same from one to the next, though within
//! one run of the server it has once gone from 66 to 62.5. Nothing tells of an exchange from afar. But a ship beside
//! wrecks sees all of them go together, and the ids of the new ones are higher than those of any before.

use ghost_world::shapes::parse_id_string;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashSet;
use std::ops::RangeInclusive;

/// The time from one exchange to the next, with some to spare: 62.4 to 71 minutes have been seen.
const EVERY_MS: RangeInclusive<u64> = 61 * 60_000..=73 * 60_000;
/// Within this time all wrecks in view go when the game exchanges them.
const TOGETHER_MS: u64 = 1_000;
/// Within this time the first new ones come.
const NEW_ONES_MS: u64 = 20_000;
/// A round that has flown no longer than this when the wrecks are exchanged still meets most of the new ones.
const STILL_IN_TIME_MS: u64 = 10 * 60_000;
/// The digits of a wreck's id that count up. Those before them become higher when the server restarts.
const COUNTER: u64 = 1_000_000_000;

/// An exchange that the ship has seen.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Exchange {
    /// When the old wrecks went (Unix ms).
    pub(crate) at_ms: u64,
    /// What the ids of the new ones begin with.
    pub(crate) server_run: u64,
}

/// The last time that all wrecks in view went together.
#[derive(Debug)]
struct AllGone {
    at_ms: u64,
    /// The highest id of a wreck by then.
    newest: u64,
    /// Whether newer wrecks have come since.
    has_new: bool,
}

/// Recognises an exchange by the wrecks that come into view and go out of it.
///
/// Those that a scan shows go together as well, and so do all when the ship casts away. But of the ones that come after
/// that, some are older than the newest seen before.
#[derive(Debug, Default)]
pub(crate) struct WreckWatch {
    in_view: HashSet<String>,
    /// The highest id of a wreck so far.
    newest: u64,
    /// Since when wrecks go, and how many have gone since then.
    going: (u64, usize),
    all_gone: Option<AllGone>,
    seen: Option<Exchange>,
}

impl WreckWatch {
    /// Takes up an event of the game.
    pub(crate) fn note(&mut self, event: &str, payload: &Value, at_ms: u64) {
        self.settle(at_ms);
        match event {
            "object_added" if payload["group_name"] == "Spawn Container" => {
                let id = parse_id_string(&payload["item_id"]).and_then(|id| id.parse().ok()).unwrap_or(0);
                if let Some(all_gone) = &mut self.all_gone {
                    all_gone.has_new = true;
                    if id <= all_gone.newest {
                        self.all_gone = None;
                    }
                }
                self.newest = self.newest.max(id);
                self.in_view.extend(parse_id_string(&payload["ball_id"]));
            }
            "object_removed" => {
                let is_wreck = parse_id_string(&payload["ball_id"]).is_some_and(|ball| self.in_view.remove(&ball));
                if !is_wreck {
                    return;
                }
                if at_ms > self.going.0 + TOGETHER_MS {
                    self.going = (at_ms, 0);
                }
                self.going.1 += 1;
                let has_new = self.all_gone.as_ref().is_some_and(|all_gone| all_gone.has_new);
                if self.in_view.is_empty() && self.going.1 >= 2 && !has_new {
                    self.all_gone = Some(AllGone { at_ms: self.going.0, newest: self.newest, has_new: false });
                }
            }
            "cast_arrived" => {
                self.in_view.clear();
                self.all_gone = None;
            }
            // Another system has another count.
            "jumped" => *self = Self { seen: self.seen, ..Self::default() },
            _ => {}
        }
    }

    /// Decides, once the time for it is over, whether the wrecks that went together were exchanged.
    fn settle(&mut self, now_ms: u64) {
        if let Some(all_gone) = self.all_gone.take_if(|all_gone| now_ms > all_gone.at_ms + NEW_ONES_MS)
            && all_gone.has_new
        {
            self.seen = Some(Exchange { at_ms: all_gone.at_ms, server_run: self.newest / COUNTER });
        }
    }

    /// The last exchange seen since the last `take`.
    pub(crate) fn last(&mut self, now_ms: u64) -> Option<Exchange> {
        self.settle(now_ms);
        self.seen
    }

    pub(crate) fn take(&mut self, now_ms: u64) -> Option<Exchange> {
        self.settle(now_ms);
        self.seen.take()
    }
}

/// The chance that the game has exchanged the wrecks of a system between two times, by its `clock`. As long as that does
/// not know the time from one exchange to the next, each that has been seen is as likely. Without a clock the last one
/// may have been at any moment.
pub(crate) fn chance_of_exchange(clock: Option<&WreckClock>, from_ms: u64, to_ms: u64) -> f64 {
    let every_ms = clock.and_then(|clock| clock.every_ms).map_or(EVERY_MS, |every_ms| every_ms..=every_ms);
    let chance = |every_ms: u64| match clock {
        Some(clock) => {
            let passed = |at_ms: u64| (at_ms as i64 - clock.last_ms as i64).div_euclid(every_ms as i64);
            f64::from(passed(from_ms) < passed(to_ms))
        }
        None => (to_ms.saturating_sub(from_ms) as f64 / every_ms as f64).min(1.0),
    };
    let chances: Vec<f64> = every_ms.step_by(60_000).map(chance).collect();
    chances.iter().sum::<f64>() / chances.len() as f64
}

/// When the wrecks of a system are exchanged, as far as the ship has seen it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WreckClock {
    pub solar_system_id: u64,
    /// What the ids of its wrecks begin with. Each start of the server brings another one, and another rhythm.
    pub server_run: u64,
    /// The last exchange seen (Unix ms).
    pub last_ms: u64,
    /// The time from one to the next, once two have been seen.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub every_ms: Option<u64>,
}

impl WreckClock {
    /// The clock once another exchange has been seen. Others may have passed unseen since the last.
    pub(crate) fn set(last: Option<Self>, solar_system_id: u64, exchange: Exchange) -> Self {
        let Exchange { at_ms, server_run } = exchange;
        let same = last.filter(|last| (last.solar_system_id, last.server_run) == (solar_system_id, server_run));
        let every_ms = same.and_then(|last| {
            let since_ms = at_ms.saturating_sub(last.last_ms);
            let about_ms = last.every_ms.unwrap_or((EVERY_MS.start() + EVERY_MS.end()) / 2);
            let every_ms = since_ms / ((since_ms + about_ms / 2) / about_ms).max(1);
            EVERY_MS.contains(&every_ms).then_some(every_ms)
        });
        Self { solar_system_id, server_run, last_ms: at_ms, every_ms }
    }

    /// The exchange that a round comes for after one that flew from `started_ms` to `ended_ms`. It may have been during
    /// that one. `None` as long as only one has been seen.
    pub(crate) fn next_for(&self, started_ms: u64, ended_ms: u64) -> Option<u64> {
        let every_ms = self.every_ms?;
        let from_ms = ended_ms.min(started_ms + STILL_IN_TIME_MS);
        Some(self.last_ms + (from_ms + every_ms).saturating_sub(self.last_ms) / every_ms * every_ms)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// What happens to wrecks, and to the ship: the time (s), the event, and the wreck by its number.
    type Told = (f64, &'static str, u64);

    /// The exchange that a ship has seen by `until_s`, in seconds, and the server run of the new wrecks.
    fn seen(told: &[Told], until_s: f64) -> Option<(f64, u64)> {
        let (mut watch, ms) = (WreckWatch::default(), |s: f64| 1_800_000_000_000 + (s * 1_000.0) as u64);
        // Nothing else that comes or goes counts.
        let rock = json!({"ball_id": "rock", "item_id": "9000000000000", "group_name": "Asteroid"});
        watch.note("object_added", &rock, ms(0.0));
        for &(at_s, event, number) in told {
            let event = match event {
                "comes" => "object_added",
                "goes" => "object_removed",
                other => other,
            };
            let what = json!({
                "ball_id": format!("ball-{number}"),
                "item_id": number.to_string(),
                "group_name": "Spawn Container",
            });
            watch.note(event, &what, ms(at_s));
        }
        watch.note("object_removed", &rock, ms(until_s));
        let last = watch.last(ms(until_s));
        let seen = watch.take(ms(until_s))?;
        assert_eq!((last, watch.last(ms(until_s)), watch.take(ms(until_s))), (Some(seen), None, None));
        Some(((seen.at_ms - ms(0.0)) as f64 / 1_000.0, seen.server_run))
    }

    #[test]
    fn an_exchange_shows_by_the_wrecks_that_go_together_and_the_newer_ones_that_come() {
        const RUN: u64 = 5 * COUNTER;
        let three = [(0.0, "comes", RUN + 20), (1.0, "comes", RUN + 30), (2.0, "comes", RUN + 10)];
        let all_go = [(100.0, "goes", RUN + 20), (100.0, "goes", RUN + 10), (100.5, "goes", RUN + 30)];
        let two_come = [(105.0, "comes", RUN + 90), (110.0, "comes", RUN + 80)];
        let is_seen = Some((100.0, 5));
        for (what, told, until_s, expected) in [
            ("all go in two batches", vec![&all_go[..], &two_come], 121.0, is_seen),
            ("it is too soon to say", vec![&all_go, &two_come], 119.0, None),
            ("the ship looks for wrecks after it", vec![&all_go, &two_come, &[(114.0, "goes", RUN + 90),
                (114.0, "goes", RUN + 80), (125.0, "comes", RUN + 40), (140.0, "goes", RUN + 40)]], 400.0, is_seen),
            ("the server has restarted", vec![&all_go, &[(105.0, "comes", 6 * COUNTER)]], 121.0, Some((100.0, 6))),
            ("others come, one of them older", vec![&all_go, &two_come, &[(112.0, "comes", RUN + 15)]], 121.0, None),
            ("a scan shows the newest again", vec![&all_go, &[(105.0, "comes", RUN + 30)]], 121.0, None),
            ("one stays", vec![&all_go[1..], &two_come], 121.0, None),
            ("they go one after another", vec![&[(97.0, "goes", RUN + 20)], &[(98.5, "goes", RUN + 10)], &all_go[2..],
                &two_come], 121.0, None),
            ("no others come soon", vec![&all_go, &[(121.0, "comes", RUN + 90)]], 150.0, None),
            ("the ship casts away", vec![&all_go, &[(103.0, "cast_arrived", 0)], &two_come], 121.0, None),
            ("the ship has cast there", vec![&[(3.0, "cast_arrived", 0), (50.0, "comes", RUN + 40),
                (50.0, "comes", RUN + 50), (100.0, "goes", RUN + 40), (100.0, "goes", RUN + 50)], &two_come],
                121.0, is_seen),
            ("the ship jumps later", vec![&all_go, &two_come, &[(130.0, "jumped", 0)]], 131.0, is_seen),
            ("the ship jumps", vec![&all_go, &[(103.0, "jumped", 0)], &two_come], 121.0, None),
        ] {
            let told = [&three[..], &told.concat()].concat();
            assert_eq!(seen(&told, until_s), expected, "{what}");
        }
        // The wrecks of another system may have lower ids.
        let elsewhere = [(50.0, "jumped", 0), (60.0, "comes", 11), (61.0, "comes", 12), (100.0, "goes", 11),
            (100.0, "goes", 12), (105.0, "comes", 15)];
        assert_eq!(seen(&[&three[..], &elsewhere].concat(), 121.0), Some((100.0, 0)));
    }

    #[test]
    fn the_clock_tells_whether_the_wrecks_have_been_exchanged() {
        const MIN: u64 = 60_000;
        let clock = |every_min: Option<u64>| {
            let every_ms = every_min.map(|min| min * MIN);
            WreckClock { solar_system_id: 7, server_run: 5, last_ms: 1_000 * MIN, every_ms }
        };
        // How long it takes from one to the next, two times, and in how many of a hundred cases one came between them.
        for (every_min, from_min, to_min, percent) in [
            (Some(66), 999, 1_000, 100.0),
            (Some(66), 1_000, 1_065, 0.0),
            (Some(66), 1_000, 1_066, 100.0),
            (Some(66), 1_265, 1_329, 0.0),
            (Some(66), 1_265, 1_330, 100.0),
            (Some(66), 870, 933, 0.0),
            (Some(66), 870, 934, 100.0),
            // The next comes 61 to 73 minutes after the one seen, and the second one twice as long after it.
            (None, 990, 1_001, 100.0),
            (None, 1_010, 1_060, 0.0),
            (None, 1_010, 1_066, 46.0),
            (None, 1_064, 1_066, 15.0),
            (None, 1_010, 1_073, 100.0),
            (None, 1_100, 1_130, 38.0),
        ] {
            let chance = chance_of_exchange(Some(&clock(every_min)), from_min * MIN, to_min * MIN);
            assert_eq!((100.0 * chance).round(), percent, "{every_min:?} from {from_min} to {to_min}");
        }
        for (min, percent) in [(0, 0.0), (5, 7.0), (33, 49.0), (61, 91.0), (73, 100.0), (900, 100.0)] {
            let chance = chance_of_exchange(None, 1_000 * MIN, (1_000 + min) * MIN);
            assert_eq!((100.0 * chance).round(), percent, "after {min} minutes");
        }
        assert_eq!(chance_of_exchange(None, 1_000 * MIN, 900 * MIN), 0.0, "somebody is still on the way there");
    }

    #[test]
    fn two_exchanges_tell_when_the_next_ones_come() {
        const MIN: u64 = 60_000;
        for (what, seen_min, server_runs, every_min, flown_min, next_min) in [
            ("only one", vec![100], [5, 5], None, (100, 150), None),
            ("the next", vec![100, 166], [5, 5], Some(66), (167, 215), Some(232)),
            ("three went by unseen", vec![100, 364], [5, 5], Some(66), (365, 415), Some(430)),
            ("the last ones came sooner", vec![100, 172, 300], [5, 5], Some(64), (301, 350), Some(364)),
            ("nine went by unseen", vec![100, 164, 804], [5, 5], Some(64), (805, 850), Some(868)),
            ("the round began shortly before one", vec![100, 166], [5, 5], Some(66), (157, 206), Some(232)),
            ("it began long before one", vec![100, 166], [5, 5], Some(66), (155, 204), Some(166)),
            ("it was over before one", vec![100, 166], [5, 5], Some(66), (227, 230), Some(232)),
            ("no such time passes between two", vec![100, 200], [5, 5], None, (201, 250), None),
            ("the server has restarted", vec![100, 166], [5, 6], None, (167, 215), None),
        ] {
            let clock = seen_min.iter().enumerate().fold(None, |last, (number, at_min)| {
                let exchange = Exchange { at_ms: at_min * MIN, server_run: server_runs[number.min(1)] };
                Some(WreckClock::set(last, 7, exchange))
            });
            let clock = clock.unwrap();
            let expected = (seen_min.last().copied(), every_min.map(|min| min * MIN));
            assert_eq!((Some(clock.last_ms / MIN), clock.every_ms), expected, "{what}");
            let next_ms = clock.next_for(flown_min.0 * MIN, flown_min.1 * MIN);
            assert_eq!(next_ms, next_min.map(|min| min * MIN), "{what}");
            let elsewhere = WreckClock::set(Some(clock), 8, Exchange { at_ms: 1_000 * MIN, server_run: 5 });
            assert_eq!(elsewhere.every_ms, None, "{what}");
        }
    }
}

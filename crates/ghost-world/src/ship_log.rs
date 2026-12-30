//! Pure, zero-I/O reducer turning `gmind` NDJSON log records into the current state of one ship.
//!
//! Designed to be persisted across incremental runs (`Serialize` / `Deserialize`), tolerant of
//! late or out-of-order records, and safe on older logs with missing or `null` fields.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

/// Speed at or above which a ship counts as moving (m/s).
pub const MOVING_MPS: f64 = 5.0;
/// A mission not touched for this long while the ship is at rest is treated as forgotten (1,200 s).
pub const FORGOTTEN_MS: i64 = 1_200_000;

/// Returns true when `goal_id` is one of `gmind`'s own autonomous acts (`P0:` or `P1:`) rather
/// than a user or co-pilot mission.
pub fn is_daemon_act(goal_id: &str) -> bool {
    goal_id.starts_with("P0:") || goal_id.starts_with("P1:")
}

/// Kind of onboard industry machine (assemblers count as printers).
#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum MachineKind {
    #[default]
    Printer,
    Processor,
}

/// The kind of an industry module of `list_industry` whose job runs now; a finished job only waits to be collected.
pub fn running_kind(module: &Value) -> Option<MachineKind> {
    let kind = if module["kind"] == "processor" {
        MachineKind::Processor
    } else {
        MachineKind::Printer
    };
    (module["job"]["state"] == "running").then_some(kind)
}

/// How a mission ended in the log.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum EndKind {
    Done,
    Failed,
    Removed,
}

/// Parses a log record name (`mission_done`, `goal_failed`, `goal_removed`) into its `EndKind`.
pub fn parse_end_kind(record_name: &str) -> Option<EndKind> {
    match record_name {
        "mission_done" => Some(EndKind::Done),
        "goal_failed" => Some(EndKind::Failed),
        "goal_removed" => Some(EndKind::Removed),
        _ => None,
    }
}

/// High-level activity of a ship at a given timestamp, in priority order.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ShipActivity {
    Escaping,
    Moving,
    Working,
    Idle,
}

/// Active or ordered mission tracked from `arbiter` and `copilot_order` records.
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
#[serde(default)]
pub struct MissionState {
    pub name: String,
    pub step: Option<u64>,
    pub steps: Option<u64>,
    pub reason: String,
    /// Timestamp of the last log record touching this mission.
    pub at_ms: i64,
    /// Timestamp when this mission first appeared (preserved across steps).
    pub since_ms: i64,
    /// `false` when only `copilot_order` has been seen and the daemon has not begun executing it yet.
    pub begun: bool,
}

/// Most recently ended mission (`mission_done`, `goal_failed`, `goal_removed`).
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
#[serde(default)]
pub struct EndedMission {
    pub name: String,
    pub kind: Option<EndKind>,
    pub error: Option<String>,
    pub at_ms: i64,
}

/// Which kinds of onboard industry machines currently have a `state == "running"` job.
#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(default)]
pub struct RunningMachines {
    pub printer: bool,
    pub processor: bool,
}

impl RunningMachines {
    pub fn any(self) -> bool {
        self.printer || self.processor
    }
}

/// Incremental, serializable state of one ship reduced from its `gmind` NDJSON log.
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
#[serde(default)]
pub struct ShipLog {
    pub news_ms: i64,
    pub mode: String,
    pub mode_ms: i64,
    pub speed_mps: Option<f64>,
    pub speed_ms: i64,
    pub running: RunningMachines,
    pub industry_ms: i64,
    pub mission: Option<MissionState>,
    pub own_act: Option<(i64, String)>,
    pub last_ended: Option<EndedMission>,
    last_ts_by_name: BTreeMap<String, i64>,
}

impl ShipLog {
    /// Feeds one parsed NDJSON record into the ship state.
    /// Records older than the newest already seen for the same `name` are ignored.
    pub fn feed(&mut self, record: &Value) {
        let Some(ts_ms) = record["ts_ms"]
            .as_i64()
            .or_else(|| record["ts_ms"].as_f64().map(|f| f as i64))
        else {
            return;
        };
        let Some(name) = record["name"].as_str() else {
            return;
        };
        if ts_ms > self.news_ms {
            self.news_ms = ts_ms;
        }
        if let Some(&prev) = self.last_ts_by_name.get(name)
            && ts_ms < prev
        {
            return;
        }
        self.last_ts_by_name.insert(name.to_owned(), ts_ms);

        let result = &record["result"];
        let payload = &record["payload"];

        match name {
            "get_ship_state" => {
                if let Some(speed) = result["speed"].as_f64() {
                    self.speed_mps = Some(speed);
                    self.speed_ms = ts_ms;
                }
            }
            "list_industry" => {
                if let Some(modules) = result["modules"].as_array() {
                    let mut running = RunningMachines::default();
                    for kind in modules.iter().filter_map(running_kind) {
                        match kind {
                            MachineKind::Printer => running.printer = true,
                            MachineKind::Processor => running.processor = true,
                        }
                    }
                    self.running = running;
                    self.industry_ms = ts_ms;
                }
            }
            "mode" => {
                if let Some(to) = payload["to"].as_str() {
                    self.mode = to.to_owned();
                    self.mode_ms = ts_ms;
                }
                if payload["from"].as_str() == Some("Escape") {
                    self.own_act = None;
                }
            }
            "arbiter" => {
                let goal = payload["goal_id"].as_str().unwrap_or_default();
                let reason = payload["reason"].as_str().unwrap_or_default();
                if goal.is_empty() || self.ended_after(goal, ts_ms) {
                    return;
                }
                if is_daemon_act(goal) {
                    self.own_act = Some((ts_ms, format!("{goal}: {reason}")));
                } else {
                    let step = payload["step"].as_u64();
                    let steps = payload["steps"].as_u64();
                    let since_ms = self
                        .mission
                        .as_ref()
                        .filter(|m| m.name == goal)
                        .map_or(ts_ms, |m| m.since_ms);
                    self.own_act = None;
                    self.mission = Some(MissionState {
                        name: goal.to_owned(),
                        step,
                        steps,
                        reason: reason.to_owned(),
                        at_ms: ts_ms,
                        since_ms,
                        begun: true,
                    });
                }
            }
            "copilot_order" => {
                let took_off = |name: &str| {
                    let off = payload["took_off"].as_array();
                    off.is_some_and(|off| off.iter().any(|id| id == name))
                };
                if self.mission.as_ref().is_some_and(|m| m.at_ms <= ts_ms && took_off(&m.name)) {
                    self.mission = None;
                }
                if let Some(id) = payload["flies"].as_str().filter(|s| !s.is_empty())
                    && !self.ended_after(id, ts_ms)
                {
                    let since_ms = self
                        .mission
                        .as_ref()
                        .filter(|m| m.name == id)
                        .map_or(ts_ms, |m| m.since_ms);
                    self.mission = Some(MissionState {
                        name: id.to_owned(),
                        step: None,
                        steps: None,
                        reason: "ordered, not begun".to_owned(),
                        at_ms: ts_ms,
                        since_ms,
                        begun: false,
                    });
                }
            }
            "mission_done" | "goal_failed" | "goal_removed" => {
                let goal = payload["goal_id"].as_str().unwrap_or_default();
                if goal.is_empty()
                    || is_daemon_act(goal)
                    || self
                        .last_ended
                        .as_ref()
                        .is_some_and(|last| last.at_ms > ts_ms)
                {
                    return;
                }
                let error = payload["error"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned);
                self.last_ended = Some(EndedMission {
                    name: goal.to_owned(),
                    kind: parse_end_kind(name),
                    error,
                    at_ms: ts_ms,
                });
                self.stop_flying(goal, ts_ms);
            }
            // A skipped mission ended earlier, and a repeating round rests until its next arbiter line.
            "stack_skipped" | "round_done" => {
                self.stop_flying(payload["goal_id"].as_str().unwrap_or_default(), ts_ms);
            }
            "start" => {
                self.own_act = None;
            }
            _ => {}
        }
    }

    /// Whether the mission ended after this time, so that a line which comes late does not bring it back.
    fn ended_after(&self, goal: &str, ts_ms: i64) -> bool {
        self.last_ended
            .as_ref()
            .is_some_and(|last| last.name == goal && last.at_ms > ts_ms)
    }

    fn stop_flying(&mut self, goal: &str, ts_ms: i64) {
        self.mission
            .take_if(|mission| mission.name == goal && mission.at_ms <= ts_ms);
    }

    /// Whether gmind rests; no mode at all counts as rest.
    pub fn is_resting(&self) -> bool {
        matches!(self.mode.as_str(), "" | "Rest")
    }

    pub fn is_escaping(&self) -> bool {
        self.mode.eq_ignore_ascii_case("Escape")
    }

    pub fn is_moving(&self) -> bool {
        self.speed_mps.is_some_and(|s| s >= MOVING_MPS)
    }

    pub fn is_printing(&self) -> bool {
        self.running.any()
    }

    /// Returns true when the ship is actively working based on mode, movement, or running machines
    /// alone (ignoring the 1,200 s mission-freshness rule, for idle alarms).
    pub fn works_without_mission(&self) -> bool {
        !self.is_resting() || self.is_moving() || self.is_printing()
    }

    /// Returns the active mission at `now_ms`, dropping missions that have not been touched for
    /// `FORGOTTEN_MS` (1,200 s) while the ship is at rest.
    pub fn active_mission(&self, now_ms: i64) -> Option<&MissionState> {
        let forgotten = |m: &&MissionState| self.is_resting() && now_ms - m.at_ms > FORGOTTEN_MS;
        self.mission.as_ref().filter(|m| !forgotten(m))
    }

    /// High-level ship activity at `now_ms`, in strict priority order:
    /// `Escaping` -> `Moving` -> `Working` -> `Idle`.
    pub fn activity(&self, now_ms: i64) -> ShipActivity {
        if self.is_escaping() {
            ShipActivity::Escaping
        } else if self.is_moving() {
            ShipActivity::Moving
        } else if self.works_without_mission() || self.active_mission(now_ms).is_some() {
            ShipActivity::Working
        } else {
            ShipActivity::Idle
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn finished_prints_do_not_count_as_printing_and_running_tracks_machine_kind() {
        let mut log = ShipLog::default();
        log.feed(&json!({
            "ts_ms": 1_000,
            "name": "list_industry",
            "result": {
                "modules": [
                    {"type_name": "Ship Printer", "job": {"state": "completed"}},
                    {"type_name": "Ore Processor", "job": null}
                ]
            }
        }));
        assert!(!log.is_printing());
        assert_eq!(log.activity(2_000), ShipActivity::Idle);

        log.feed(&json!({
            "ts_ms": 2_000,
            "name": "list_industry",
            "result": {
                "modules": [
                    {"type_name": "Ore Processor", "kind": "processor", "job": {"state": "running"}},
                    {"type_name": "Assembler", "job": {"state": "completed"}}
                ]
            }
        }));
        assert!(log.is_printing());
        assert!(!log.running.printer);
        assert!(log.running.processor);
        assert_eq!(log.activity(3_000), ShipActivity::Working);
    }

    #[test]
    fn mission_lifecycle_forgotten_rule_out_of_order_and_serde_round_trip() {
        let mut log = ShipLog::default();
        // Order arrives before execution
        log.feed(
            &json!({"ts_ms": 10_000, "name": "copilot_order", "payload": {"flies": "haul-1"}}),
        );
        assert_eq!(log.mission.as_ref().unwrap().since_ms, 10_000);
        assert!(!log.mission.as_ref().unwrap().begun);

        // Taken off before it has begun, it is no mission any more. Another one taken off changes nothing.
        let mut off = log.clone();
        off.feed(&json!({"ts_ms": 11_000, "name": "copilot_order", "payload": {"took_off": ["haul-0"]}}));
        assert!(off.mission.is_some());
        off.feed(&json!({"ts_ms": 12_000, "name": "copilot_order", "payload": {"took_off": ["haul-1"]}}));
        assert!(off.mission.is_none());

        // Daemon begins step 1, preserves since_ms
        log.feed(&json!({"ts_ms": 20_000, "name": "arbiter", "payload": {"goal_id": "haul-1", "step": 1, "steps": 3, "reason": "casting"}}));
        assert_eq!(log.mission.as_ref().unwrap().since_ms, 10_000);
        assert!(log.mission.as_ref().unwrap().begun);

        // Late out-of-order arbiter line is ignored
        log.feed(&json!({"ts_ms": 15_000, "name": "arbiter", "payload": {"goal_id": "old-0", "step": 0, "steps": 1, "reason": "stale"}}));
        assert_eq!(log.mission.as_ref().unwrap().name, "haul-1");

        // P0:/P1: does not overwrite mission
        log.feed(&json!({"ts_ms": 25_000, "name": "arbiter", "payload": {"goal_id": "P1:shield", "reason": "rest"}}));
        assert_eq!(log.mission.as_ref().unwrap().name, "haul-1");
        assert!(log.own_act.is_some());

        // Forgotten after 1,200 s at rest
        assert!(log.active_mission(20_000 + FORGOTTEN_MS).is_some());
        assert!(log.active_mission(20_001 + FORGOTTEN_MS).is_none());
        assert_eq!(log.activity(20_001 + FORGOTTEN_MS), ShipActivity::Idle);

        // Speed >= 5.0 m/s counts as moving
        log.feed(&json!({"ts_ms": 30_000, "name": "get_ship_state", "result": {"speed": 5.0}}));
        assert!(log.is_moving());
        assert_eq!(log.activity(31_000), ShipActivity::Moving);

        // Escape takes priority over moving
        log.feed(&json!({"ts_ms": 32_000, "name": "mode", "payload": {"to": "Escape"}}));
        assert_eq!(log.activity(33_000), ShipActivity::Escaping);

        // Mission end clears active mission and records last_ended
        log.feed(&json!({"ts_ms": 40_000, "name": "goal_failed", "payload": {"goal_id": "haul-1", "error": "no fuel"}}));
        assert!(log.mission.is_none());
        let ended = log.last_ended.as_ref().unwrap();
        assert_eq!(ended.name, "haul-1");
        assert_eq!(ended.kind, Some(EndKind::Failed));
        assert_eq!(ended.error.as_deref(), Some("no fuel"));

        // Serde round-trip
        let json_str = serde_json::to_string(&log).unwrap();
        let restored: ShipLog = serde_json::from_str(&json_str).unwrap();
        assert_eq!(restored, log);
    }

    fn fed(records: &[(i64, &str, Value)]) -> ShipLog {
        let mut log = ShipLog::default();
        for (ts_ms, name, payload) in records {
            log.feed(&json!({"ts_ms": ts_ms, "name": name, "payload": payload}));
        }
        log
    }

    #[test]
    fn a_ship_in_the_mode_rest_is_idle_and_one_in_a_mission_works_for_as_long_as_it_takes() {
        let rests = fed(&[(1, "mode", json!({"from": "Mission", "to": "Rest"}))]);
        assert!(!rests.works_without_mission());
        assert_eq!(rests.activity(2), ShipActivity::Idle);
        let waits = fed(&[
            (1, "mode", json!({"to": "Mission"})),
            (2, "arbiter", json!({"goal_id": "haul-1"})),
        ]);
        assert!(waits.active_mission(10 * FORGOTTEN_MS).is_some());
        assert_eq!(waits.activity(10 * FORGOTTEN_MS), ShipActivity::Working);
    }

    #[test]
    fn a_skipped_mission_and_a_waiting_round_do_not_fly_and_replace_no_end() {
        let goal = |goal: &str| json!({"goal_id": goal});
        let mut records = vec![
            (1, "arbiter", goal("a")),
            (2, "mission_done", goal("a")),
            (3, "arbiter", goal("round")),
        ];
        for name in ["stack_skipped", "round_done"] {
            records.push((4, name, goal("round")));
            let log = fed(&records);
            assert!(log.mission.is_none());
            assert_eq!(log.last_ended.unwrap().name, "a");
            records.pop();
        }
    }

    #[test]
    fn lines_that_come_late_neither_bring_a_mission_back_nor_end_the_one_that_flies() {
        let goal = json!({"goal_id": "a"});
        let over = fed(&[
            (10, "arbiter", goal.clone()),
            (60, "mission_done", goal.clone()),
            (50, "arbiter", goal.clone()),
        ]);
        assert!(over.mission.is_none());
        let again = fed(&[(70, "arbiter", goal.clone()), (60, "goal_failed", goal)]);
        assert!(again.mission.is_some());
    }
}

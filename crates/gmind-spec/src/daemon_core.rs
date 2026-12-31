//! Shared daemon constants, control-file helpers, Pipe 1 signals, heartbeat, and virtual test clock.

use crate::detour::WaypointDetourHook;
use crate::overlay::default_atlas_path;
use crate::safety::fight_so_far;
use crate::telemetry::LogSink;
use crate::wreck_clock::{Exchange, WreckWatch};
use anyhow::{Context, Result};
use ghost_world::shapes::{Vec3, norm, sub};
use gmind_client::EventFeed;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub mod control;
pub mod signals;

pub use control::*;
pub use signals::*;

pub const DAEMON_HEALTHY_AFTER: Duration = Duration::from_secs(15);
pub const DAEMON_CONTROLLER_ID: &str = "gmind-daemon";
pub const DAEMON_LEASE_TTL_S: u32 = 30;
pub const DAEMON_LEASE_RENEW_S: u64 = 4;
pub const LEASE_HEARTBEAT_MAX_AGE: Duration = Duration::from_secs(10);
pub const DEFAULT_DEADMAN_TIMEOUT_S: u64 = 20;
pub const DEFAULT_CLIENT_EXIT_AFTER_S: u64 = 15;
pub const DEFAULT_CLIENT_EXIT_COOLDOWN_S: u64 = 120;
pub const CHARACTER_SHEET_POLL_INTERVAL: Duration = Duration::from_secs(60);
pub const LIGHT_SECOND_M: f64 = 299_792_458.0;
pub const LIGHT_YEAR_M: f64 = 9_460_730_472_580_800.0;

#[derive(Debug)]
pub struct LeaseHeartbeat {
    last_beat: Mutex<tokio::time::Instant>,
    reclaimed: AtomicBool,
    lost: AtomicBool,
}

impl Default for LeaseHeartbeat {
    fn default() -> Self {
        Self {
            last_beat: Mutex::new(tokio::time::Instant::now()),
            reclaimed: AtomicBool::new(false),
            lost: AtomicBool::new(false),
        }
    }
}

impl LeaseHeartbeat {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    pub fn beat(&self) {
        *self.last_beat.lock().expect("nothing panics while holding it") = tokio::time::Instant::now();
    }

    pub async fn beat_while<T>(&self, owner: impl std::future::Future<Output = T>) -> T {
        let mut owner = Box::pin(owner);
        std::future::poll_fn(|cx| {
            self.beat();
            owner.as_mut().poll(cx)
        })
        .await
    }

    pub fn is_alive(&self, max_age: Duration) -> bool {
        self.last_beat.lock().expect("nothing panics while holding it").elapsed() <= max_age
    }

    pub fn mark_reclaimed(&self) {
        self.reclaimed.store(true, Ordering::Release);
    }

    pub fn take_reclaimed(&self) -> bool {
        self.reclaimed.swap(false, Ordering::AcqRel)
    }

    pub fn mark_lost(&self) {
        self.lost.store(true, Ordering::Release);
    }

    pub fn is_lost(&self) -> bool {
        self.lost.load(Ordering::Acquire)
    }
}

static FORCE_WALL_CLOCK: AtomicBool = AtomicBool::new(false);

/// Forces wall-clock timestamps for real CLI binaries even when workspace test feature unification
/// enables `test-clock`.
pub fn force_wall_clock() {
    FORCE_WALL_CLOCK.store(true, Ordering::Relaxed);
}

pub fn wall_clock_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[cfg(not(any(test, feature = "test-clock")))]
pub fn now_ms() -> u64 {
    wall_clock_ms()
}

#[cfg(any(test, feature = "test-clock"))]
pub fn now_ms() -> u64 {
    if FORCE_WALL_CLOCK.load(Ordering::Relaxed) {
        return wall_clock_ms();
    }
    use tokio::time::Instant;
    const HOUR_MS: u64 = 3_600_000;
    thread_local! {
        static START: (u64, Instant) = {
            let ms = wall_clock_ms();
            (ms - ms % (24 * HOUR_MS) + ms % HOUR_MS, Instant::now())
        };
    }
    START.with(|(ms, start)| ms + start.elapsed().as_millis() as u64)
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DaemonReport {
    pub ticks: u64,
    pub guard_escapes: u64,
    pub stack_runs: u64,
    pub stopped_cleanly: bool,
    pub stop_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exit_code: Option<i32>,
}

/// Passive diff tracker over periodic `get_character_sheet` polls. Emits `decision/skills_event`
/// markers whenever an Ascension, Crown weave/change, Memory card purchase, Implant fit/remove,
/// or session boundary occurs so offline skill-rate analysis can exclude discontinuous jumps.
#[derive(Debug, Default, Clone)]
pub struct CharacterSheetTracker {
    initialized: bool,
    incarnation: Option<String>,
    crown: Option<bool>,
    crown_cooldown_seconds: Option<f64>,
    shell_memory_ids: BTreeSet<String>,
    char_memory_ids: BTreeSet<String>,
    crown_memory_ids: BTreeSet<String>,
    implants: Option<BTreeSet<String>>,
    module_implants: Option<BTreeSet<String>>,
    total_acquired_complexity: Option<f64>,
    total_inherited_complexity: Option<f64>,
}

fn memory_id_str(m: &Value) -> Option<String> {
    m["memory_id"]
        .as_u64()
        .map(|n| n.to_string())
        .or_else(|| m["memory_id"].as_str().map(str::to_owned))
        .or_else(|| m["id"].as_u64().map(|n| n.to_string()))
        .or_else(|| m["id"].as_str().map(str::to_owned))
}

fn collect_memory_ids(
    arr: Option<&Vec<Value>>,
) -> (BTreeSet<String>, BTreeSet<String>, HashMap<String, String>) {
    let mut ids = BTreeSet::new();
    let mut on_crown = BTreeSet::new();
    let mut titles = HashMap::new();
    for m in arr.into_iter().flatten() {
        if let Some(id) = memory_id_str(m) {
            if m["on_crown"] == true {
                on_crown.insert(id.clone());
            }
            if let Some(t) = m["title"].as_str() {
                titles.insert(id.clone(), t.to_owned());
            }
            ids.insert(id);
        }
    }
    (ids, on_crown, titles)
}

fn sum_skill_complexities(skills: &Value) -> (Option<f64>, Option<f64>) {
    let mut acq_sum = 0.0;
    let mut inh_sum = 0.0;
    let mut saw_acq = false;
    let mut saw_inh = false;

    let mut visit = |entry: &Value| {
        if let Some(a) = entry["acquired"]
            .as_f64()
            .or_else(|| entry["acquired_complexity"].as_f64())
        {
            acq_sum += a;
            saw_acq = true;
        }
        if let Some(i) = entry["inherited"]
            .as_f64()
            .or_else(|| entry["inherited_complexity"].as_f64())
        {
            inh_sum += i;
            saw_inh = true;
        }
    };

    if let Some(arr) = skills.as_array() {
        for entry in arr {
            visit(entry);
        }
    } else if let Some(obj) = skills.as_object() {
        for entry in obj.values() {
            visit(entry);
        }
    }

    (saw_acq.then_some(acq_sum), saw_inh.then_some(inh_sum))
}

fn collect_implant_set(val: &Value) -> Option<BTreeSet<String>> {
    let arr = val.as_array()?;
    let mut set = BTreeSet::new();
    for item in arr {
        let label = item["type_name"]
            .as_str()
            .or_else(|| item["name"].as_str())
            .or_else(|| item.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .or_else(|| item["item_id"].as_u64().map(|n| n.to_string()))
            .or_else(|| item["type_id"].as_u64().map(|n| n.to_string()));
        if let Some(l) = label {
            set.insert(l);
        }
    }
    Some(set)
}

fn diff_implant_sets(
    prev: &BTreeSet<String>,
    curr: &BTreeSet<String>,
    source: &str,
) -> Option<Value> {
    if prev == curr {
        return None;
    }
    let added: Vec<String> = curr.difference(prev).cloned().collect();
    let removed: Vec<String> = prev.difference(curr).cloned().collect();
    let event_type = match (!added.is_empty(), !removed.is_empty()) {
        (true, false) => "implant_fitted",
        (false, true) => "implant_removed",
        _ => "implant_changed",
    };
    Some(json!({
        "event_type": event_type,
        "source": source,
        "added_implants": added,
        "removed_implants": removed,
        "implants": curr.iter().cloned().collect::<Vec<_>>(),
    }))
}

impl CharacterSheetTracker {
    /// Observes a `list_modules` snapshot for any fitted implant modules (on/off or added/removed).
    pub fn observe_modules(&mut self, mods: &Value) -> Vec<Value> {
        let Some(arr) = mods["modules"].as_array() else {
            return Vec::new();
        };
        let mut curr = BTreeSet::new();
        for m in arr {
            let ty = m["type_name"].as_str().unwrap_or("");
            let grp = m["group_name"]
                .as_str()
                .or_else(|| m["group"].as_str())
                .unwrap_or("");
            let cat = m["category_name"]
                .as_str()
                .or_else(|| m["category"].as_str())
                .unwrap_or("");
            let is_implant = ty.to_ascii_lowercase().contains("implant")
                || grp.to_ascii_lowercase().contains("implant")
                || cat.to_ascii_lowercase().contains("implant");
            if is_implant && m["online"] != false {
                let id = m["module_id"]
                    .as_u64()
                    .map(|n| n.to_string())
                    .or_else(|| m["module_id"].as_str().map(str::to_owned))
                    .unwrap_or_default();
                curr.insert(format!("{ty}:{id}"));
            }
        }
        let mut out = Vec::new();
        if let Some(ref prev) = self.module_implants
            && let Some(ev) = diff_implant_sets(prev, &curr, "list_modules")
        {
            out.push(ev);
        }
        self.module_implants = Some(curr);
        out
    }

    /// Observes one `get_character_sheet` RPC result and returns zero or more structured
    /// `decision/skills_event` payloads marking discontinuous events to exclude from activity rates.
    pub fn observe(&mut self, sheet: &Value) -> Vec<Value> {
        let Some(obj) = sheet.as_object() else {
            return Vec::new();
        };
        if obj.is_empty() {
            return Vec::new();
        }

        let incarnation = sheet["incarnation"]
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let crown = sheet["crown"].as_bool();
        let crown_cd = sheet["crown_cooldown_seconds"].as_f64();
        let (shell_ids, shell_crown_ids, shell_titles) =
            collect_memory_ids(sheet["memories"].as_array());
        let (char_ids, char_crown_ids, char_titles) =
            collect_memory_ids(sheet["character_memories"].as_array());
        let mut crown_mem_ids = shell_crown_ids;
        crown_mem_ids.extend(char_crown_ids);
        let (acq_total, inh_total) = sum_skill_complexities(&sheet["skills"]);
        let sheet_implants = sheet.get("implants").and_then(collect_implant_set);

        let mut events = Vec::new();
        if !self.initialized {
            self.initialized = true;
            events.push(json!({
                "event_type": "session_start",
                "source": "character_sheet",
                "incarnation": incarnation,
                "crown": crown,
                "shell_memory_count": shell_ids.len(),
                "character_memory_count": char_ids.len(),
                "total_acquired_complexity": acq_total,
                "total_inherited_complexity": inh_total,
            }));
        } else {
            let mut saw_ascend = false;
            let inc_changed = match (&self.incarnation, &incarnation) {
                (Some(prev), Some(curr)) => prev != curr,
                _ => false,
            };
            let new_char_ids: Vec<String> =
                char_ids.difference(&self.char_memory_ids).cloned().collect();
            let shell_reset = !self.shell_memory_ids.is_empty()
                && sheet["memories"].is_array()
                && shell_ids.len() < self.shell_memory_ids.len();
            let acq_dropped = match (self.total_acquired_complexity, acq_total) {
                (Some(prev), Some(curr)) => curr + 1e-6 < prev,
                _ => false,
            };
            if inc_changed || (!new_char_ids.is_empty() && (shell_reset || acq_dropped)) {
                saw_ascend = true;
                events.push(json!({
                    "event_type": "ascend",
                    "source": "character_sheet",
                    "prev_incarnation": self.incarnation,
                    "incarnation": incarnation,
                    "banked_memory_ids": new_char_ids,
                    "prev_acquired_complexity": self.total_acquired_complexity,
                    "acquired_complexity": acq_total,
                }));
            }

            let cooldown_jumped = match (self.crown_cooldown_seconds, crown_cd) {
                (None, Some(c)) if c > 0.0 => true,
                (Some(prev), Some(curr)) if curr > prev + 5.0 => true,
                _ => false,
            };
            if cooldown_jumped {
                events.push(json!({
                    "event_type": "crown_woven",
                    "source": "character_sheet",
                    "prev_cooldown_s": self.crown_cooldown_seconds,
                    "cooldown_s": crown_cd,
                }));
            }

            let crown_flipped = match (self.crown, crown) {
                (Some(prev), Some(curr)) => prev != curr,
                _ => false,
            };
            let crown_mems_changed = !crown_mem_ids.is_empty()
                && crown_mem_ids != self.crown_memory_ids
                && !saw_ascend;
            if crown_flipped || crown_mems_changed {
                let kind = match (self.crown, crown) {
                    (Some(false), Some(true)) => "crown_fitted",
                    (Some(true), Some(false)) => "crown_removed",
                    _ => "crown_changed",
                };
                events.push(json!({
                    "event_type": kind,
                    "source": "character_sheet",
                    "prev_crown": self.crown,
                    "crown": crown,
                    "crown_memory_ids": crown_mem_ids.iter().cloned().collect::<Vec<_>>(),
                }));
            }

            if !saw_ascend {
                let new_shell_ids: Vec<String> = shell_ids
                    .difference(&self.shell_memory_ids)
                    .cloned()
                    .collect();
                let mut added_ids = new_shell_ids;
                for id in &new_char_ids {
                    if !added_ids.contains(id) {
                        added_ids.push(id.clone());
                    }
                }
                let inh_jumped = !crown_flipped
                    && match (self.total_inherited_complexity, inh_total) {
                        (Some(prev), Some(curr)) => curr > prev + 1e-6,
                        _ => false,
                    };
                if !added_ids.is_empty() || inh_jumped {
                    let added_titles: Vec<String> = added_ids
                        .iter()
                        .filter_map(|id| {
                            shell_titles
                                .get(id)
                                .or_else(|| char_titles.get(id))
                                .cloned()
                        })
                        .collect();
                    events.push(json!({
                        "event_type": "memory_card_bought",
                        "source": "character_sheet",
                        "added_memory_ids": added_ids,
                        "added_titles": added_titles,
                        "prev_inherited_complexity": self.total_inherited_complexity,
                        "inherited_complexity": inh_total,
                    }));
                }
            }
        }

        if let Some(curr_implants) = sheet_implants {
            if let Some(ref prev_implants) = self.implants
                && let Some(ev) = diff_implant_sets(prev_implants, &curr_implants, "character_sheet")
            {
                events.push(ev);
            }
            self.implants = Some(curr_implants);
        }
        if incarnation.is_some() {
            self.incarnation = incarnation;
        }
        if crown.is_some() {
            self.crown = crown;
        }
        self.crown_cooldown_seconds = crown_cd;
        if sheet["memories"].is_array() {
            self.shell_memory_ids = shell_ids;
        }
        if sheet["character_memories"].is_array() {
            self.char_memory_ids = char_ids;
        }
        if !crown_mem_ids.is_empty() || crown == Some(false) {
            self.crown_memory_ids = crown_mem_ids;
        }
        if acq_total.is_some() {
            self.total_acquired_complexity = acq_total;
        }
        if inh_total.is_some() {
            self.total_inherited_complexity = inh_total;
        }

        events
    }
}

/// Configuration for read-only `gmind daemon shadow` (Pipe 1 events + Pipe 2 staggered 1 Hz polls,
/// zero writer lease, emitting `watch.ndjson` v1 + `psf_snapshot` / `psf_calibration`).
#[derive(Debug, Clone)]
pub struct ShadowConfig {
    pub atlas_path: Option<PathBuf>,
    /// Optional local `overlay.toml` path watched for mtime hot-reloads (for example from a
    /// periodic on-chain hunter/intel exporter).
    pub overlay_path: Option<PathBuf>,
    pub tick_interval: Duration,
    /// Optional cap on total shadow ticks (`0` = run until interrupted).
    pub max_ticks: u64,
    /// Optional duration cap (when `Some`, exits cleanly once elapsed).
    pub max_duration: Option<Duration>,
    /// Optional control file watched for `gmind daemon stop`.
    pub control_file: Option<PathBuf>,
    /// Character ID recorded in `meta/start` for speedrun/viewer consumers.
    pub character_id: Option<u64>,
    /// Character name recorded in `meta/start`.
    pub character_name: Option<String>,
    /// Accepted Ghost Protocol event names from Pipe 1 `subscribe`, recorded in `meta/start`.
    pub subscribed_events: Vec<String>,
}

/// Summary returned by `run_shadow_session`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShadowReport {
    pub ticks: u64,
    pub events_received: u64,
    pub psf_snapshots_emitted: u64,
    pub contacts_seen: u64,
}

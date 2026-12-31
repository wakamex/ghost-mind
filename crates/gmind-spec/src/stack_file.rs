//! On-disk `stack.toml` manifest reader/writer and mtime-cached lookup.

use crate::step::MissionStep;
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};
use std::time::SystemTime;

/// On-disk declarative stack manifest (`stack.toml`) listing active missions and priorities.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StackFile {
    #[serde(default = "default_stack_format")]
    pub format: u32,
    #[serde(default)]
    pub missions: Vec<StackFileEntry>,
}

fn default_stack_format() -> u32 {
    1
}

impl Default for StackFile {
    fn default() -> Self {
        Self {
            format: 1,
            missions: Vec::new(),
        }
    }
}

/// One mission reference inside a `StackFile`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StackFileEntry {
    /// Opaque scheduler correlation. It never participates in priority, hashing or flight decisions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assignment_id: Option<String>,
    pub id: String,
    /// Explicit priority: 1 is highest (`P1` beats `P2`). Priority 0 is reserved for safety.
    pub priority: u32,
    pub path: String,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub params: BTreeMap<String, String>,
}

/// Loads a `StackFile` from TOML.
pub fn load_stack_file(path: &Path) -> Result<StackFile> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("reading stack file {}", path.display()))?;
    let sf: StackFile = toml::from_str(&raw)
        .with_context(|| format!("parsing stack file {}", path.display()))?;
    if sf.format != 1 {
        bail!("unsupported stack file format {}; expected 1", sf.format);
    }
    Ok(sf)
}

/// Saves a `StackFile` to TOML atomically. It takes the place of the old file at once: a daemon
/// that read an empty or half a file would drop the missions it flies.
pub fn save_stack_file(path: &Path, stack: &StackFile) -> Result<()> {
    let text = toml::to_string_pretty(stack).context("serializing stack file")?;
    ghost_world::atomic_write_file(path, text.as_bytes())
        .with_context(|| format!("writing stack file {}", path.display()))
}

/// Keeps other programs from changing the stack file at `path` until the lock is dropped. Reading it needs none.
pub fn lock_stack_file(path: &Path) -> Result<File> {
    ghost_world::lock_sibling_file(path).with_context(|| format!("locking stack file {}", path.display()))
}

/// Mtime-cached lookup of active mission IDs in `stack.toml` so `stop_asked` does not re-read and
/// re-parse TOML on every in-flight safety poll.
#[derive(Debug, Default)]
pub struct StackManifestCache {
    cached: Mutex<Option<CachedStack>>,
}

#[derive(Debug)]
struct CachedStack {
    path: PathBuf,
    mtime: Option<SystemTime>,
    ids: HashSet<String>,
}

impl StackManifestCache {
    /// Returns `true` when `stack_path` exists and does not contain `goal_id`, re-parsing the
    /// manifest only when its path or modification time changes.
    pub fn is_removed(&self, stack_path: &Path, goal_id: &str) -> bool {
        if !stack_path.exists() {
            return false;
        }
        let mtime = std::fs::metadata(stack_path).and_then(|meta| meta.modified()).ok();
        let mut guard = self.cached.lock().unwrap_or_else(PoisonError::into_inner);
        let fresh = guard
            .as_ref()
            .is_some_and(|c| c.path == stack_path && c.mtime.is_some() && c.mtime == mtime);
        if !fresh {
            let Ok(sf) = load_stack_file(stack_path) else {
                return false;
            };
            let ids = sf.missions.into_iter().map(|m| m.id).collect();
            *guard = Some(CachedStack {
                path: stack_path.to_owned(),
                mtime,
                ids,
            });
        }
        guard.as_ref().is_some_and(|c| !c.ids.contains(goal_id))
    }
}

/// Whether the mission named by `entry` in `stack_path` has any step that moves the ship.
pub fn stack_entry_flies(stack_path: &Path, entry: &StackFileEntry) -> bool {
    let raw = Path::new(&entry.path);
    let resolved = if raw.is_absolute() {
        raw.to_path_buf()
    } else {
        stack_path.parent().unwrap_or_else(|| Path::new(".")).join(raw)
    };
    let Ok(mission) = crate::mission::parse_kept_mission_file(&resolved) else {
        return false;
    };
    !mission.steps.is_empty() && !mission.steps.iter().all(|s| s.step.is_background())
}

/// A mission for the stack.
#[derive(Debug, Clone, Default)]
pub struct NewMission {
    pub path: PathBuf,
    /// Without one it gets the name that it gives itself, or that of its file.
    pub id: Option<String>,
    /// Without one [`StackFile::share`] finds its place.
    pub priority: Option<u32>,
    pub params: BTreeMap<String, String>,
    /// Whether it takes the place of the mission that was in the same file before.
    pub renews_file: bool,
    /// When `true`, queues this flying mission next in line after the currently running mission
    /// instead of replacing it.
    pub queue_next: bool,
}

/// What a mission on the stack does now.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum StackedState {
    /// It flies the ship, or waits for its turn to.
    Flies,
    /// It is waiting on the stack, but no live daemon owns it.
    Queued,
    /// It has flown a round and waits until the next one is due.
    Rests,
    /// It only works the printers and refineries, beside the one that flies.
    Machines,
    /// The daemon has finished it cleanly and does not take it up again under this id.
    Ended,
    /// The daemon gave up on it after an error or refusal and does not take it up again under this id.
    Failed,
}

/// How far the daemon is with a mission on its stack.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct StackProgress {
    pub id: String,
    pub priority: u32,
    pub state: StackedState,
    /// Error reason when `state` is [`StackedState::Failed`].
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// Whether it ends in a round that comes back for as long as it is on the stack.
    pub repeats: bool,
    /// When the round that it waits for is due (Unix ms).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub due_ms: Option<u64>,
    /// How many steps it has.
    pub steps: usize,
    pub steps_left: Vec<MissionStep>,
}

impl StackFileEntry {
    /// The mission's file. The stack file at `stack` names it by its full path or from its own folder.
    pub fn file(&self, stack: &Path) -> PathBuf {
        stack.parent().unwrap_or_else(|| Path::new(".")).join(&self.path)
    }
}

impl StackFile {
    /// Puts a mission on the stack for which nobody gave a priority. One that flies goes first and takes the place of
    /// the one that flies now. A round that repeats takes the place of the other round, and one that only works the
    /// machines comes after all others. What has ended goes off the list. `progress` tells how far the daemon is with
    /// an entry.
    /// Queues `new` next in line after any active/queued missions instead of replacing the
    /// currently flying mission.
    pub fn queue_next(
        &mut self,
        mut new: StackFileEntry,
        progress: impl Fn(&StackFileEntry) -> Result<StackProgress>,
    ) -> Result<()> {
        let mut kept = Vec::new();
        self.missions.sort_by_key(|entry| entry.priority);
        for entry in &self.missions {
            let other = progress(entry)?;
            if matches!(other.state, StackedState::Ended | StackedState::Failed) {
                continue;
            }
            if entry.id != new.id {
                kept.push(entry.clone());
            }
        }
        let last = kept.iter().map(|entry| entry.priority).max().unwrap_or(0);
        new.priority = last.saturating_add(1).max(1);
        kept.push(new);
        kept.sort_by_key(|entry| entry.priority);
        self.missions = kept;
        Ok(())
    }

    pub fn share(
        &mut self,
        mut new: StackFileEntry,
        progress: impl Fn(&StackFileEntry) -> Result<StackProgress>,
    ) -> Result<()> {
        let part = |of: &StackProgress| {
            (
                of.repeats,
                of.repeats || matches!(of.state, StackedState::Flies | StackedState::Queued),
            )
        };
        let (repeats, flies) = part(&progress(&new)?);
        let (mut place, mut kept) = (None, Vec::new());
        self.missions.sort_by_key(|entry| entry.priority);
        for entry in &self.missions {
            let other = progress(entry)?;
            if matches!(other.state, StackedState::Ended | StackedState::Failed) {
                continue;
            }
            let has_its_part = part(&other) == (repeats, flies);
            if has_its_part && (entry.id == new.id || (flies && place.is_none())) {
                place = place.or(Some(entry.priority));
            } else if entry.id != new.id {
                kept.push(entry.clone());
            }
        }
        let last = kept.iter().map(|entry| entry.priority).max().unwrap_or(1);
        new.priority = if flies && !repeats { 1 } else { place.unwrap_or(last + 1) };
        kept.push(new);
        kept.sort_by_key(|entry| entry.priority);
        self.missions = kept;
        Ok(())
    }
}

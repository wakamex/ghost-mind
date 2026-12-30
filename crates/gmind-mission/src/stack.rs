//! Several missions together, each with a priority: `P1` comes before `P2`, and `P0` is the safety of the ship.
//!
//! They fly in the loop in `session.rs`, whether the daemon does it or `gmind run`. One mission at a time has the ship. The
//! prints of the others, and missions that never need the ship, go on beside it. [`merge_mission_stack`] tells beforehand
//! in which order the missions come to their steps.

use crate::arbiter::{ActiveGoal, ArbiterState, mission_to_active_goal};
use crate::daemon::{daemon_status_lock_held, now_ms, read_daemon_status};
use crate::lint::{LintOptions, lint_mission};
use crate::mission::{
    Mission, Requirements, beyond_routine, derive_mission_permissions, describe_step,
    mission_sha256, parse_mission_doc_file,
};
use crate::runner::{RunOptions, check_steps};
use crate::step::{MissionStep, ModuleTarget, Step};
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs::File;
use std::path::{Path, PathBuf};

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

/// A mission to fly, alone or with others. One with a smaller `priority` goes before the others.
#[derive(Debug, Clone)]
pub struct StackedMission {
    pub assignment_id: Option<String>,
    pub id: String,
    pub priority: u32,
    pub source: Option<String>,
    pub mission: Mission,
}

impl StackedMission {
    /// Reads the mission in a file, which has the name that it gives itself, or that of the file.
    pub fn from_file(path: &Path, _params: &BTreeMap<String, String>, priority: u32) -> Result<Self> {
        let mission = parse_mission_doc_file(path)?;
        let stem = || path.file_stem().map(|stem| stem.to_string_lossy().into_owned());
        let id = mission.name.clone().or_else(stem).context("the mission has no name")?;
        Ok(Self { assignment_id: None, id, priority, source: Some(path.display().to_string()), mission })
    }
}

/// Whether a step has the ship, or goes on beside the mission that has it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StepLane {
    Foreground,
    Background,
}

impl fmt::Display for StepLane {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(match self {
            StepLane::Foreground => "fg",
            StepLane::Background => "bg",
        })
    }
}

/// Shared ship or game resources arbitrated across stacked missions by priority.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(tag = "kind", content = "name", rename_all = "snake_case")]
pub enum ResourceClaim {
    WriterLease,
    Hull,
    Machine(String),
    Capacitor,
    Material(String),
}

impl ResourceClaim {
    pub fn describe(&self) -> String {
        match self {
            ResourceClaim::WriterLease => "writer_lease".into(),
            ResourceClaim::Hull => "hull".into(),
            ResourceClaim::Machine(m) => format!("machine:{m}"),
            ResourceClaim::Capacitor => "capacitor".into(),
            ResourceClaim::Material(m) => format!("material:{m}"),
        }
    }
}

/// A step of one of the missions, at the place in the order where its mission comes to it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MergedStep {
    pub index: usize,
    pub mission_id: String,
    pub priority: u32,
    pub mission_step_index: usize,
    pub lane: StepLane,
    pub resources: Vec<ResourceClaim>,
    pub step: Step,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub destination: Option<[f64; 3]>,
    pub detail: Value,
}

/// Recorded arbitration when two stacked missions contend for the same resource.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourceConflict {
    pub resource: String,
    pub winner_mission: String,
    pub winner_priority: u32,
    pub deferred_mission: String,
    pub deferred_priority: u32,
    pub resolution: String,
}

/// One of the missions that fly together, without its steps.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StackedMissionSummary {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assignment_id: Option<String>,
    pub id: String,
    pub priority: u32,
    pub mission_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub allowed_scopes: Vec<String>,
    #[serde(default, skip_serializing_if = "Requirements::is_empty")]
    pub requires: Requirements,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub when_attacked: Option<crate::duel::WhenAttacked>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_death_chance: Option<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub avoid_zones: Vec<crate::overlay::AvoidZone>,
    pub step_count: usize,
}

/// A mission that has joined a stack under way or left it, or was refused.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct HotReloadEvent {
    pub kind: String,
    pub mission_id: String,
    pub priority: Option<u32>,
    pub detail: String,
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

/// Puts a mission on the stack in this file, for which the caller holds [`lock_stack_file`]. `saved` is what the daemon
/// that flies the stack has saved. Returns the id that the mission has there, and the ids that are off the stack now.
pub fn add_to_stack(file: &Path, saved: &SavedWork, new: NewMission) -> Result<(String, Vec<String>)> {
    let NewMission { path, id, priority, params, renews_file, queue_next } = new;
    let is_named = id.is_some();
    let loaded = parse_mission_doc_file(&path)?;
    let stem = || path.file_stem().and_then(|stem| stem.to_str()).map(str::to_owned);
    let id = id.or(loaded.name).or_else(stem).context("the mission has no name: give it an --id")?;
    // The daemon looks for it from the folder of the stack file.
    let is_there = file.parent().is_some_and(|folder| folder.join(&path).exists());
    let path = if is_there { path } else { std::path::absolute(&path)? }.display().to_string();
    let mut entry = StackFileEntry { assignment_id: None, id, priority: priority.unwrap_or(1), path, params };
    let progress = |entry: &StackFileEntry| saved.progress(file, entry);
    if matches!(progress(&entry)?.state, StackedState::Ended | StackedState::Failed) {
        if is_named {
            bail!("the daemon is done with this mission under the id \"{}\": give it another --id", entry.id);
        }
        entry.id = format!("{}-{}", entry.id, now_ms() / 1_000);
    }

    let mut stack = if file.exists() { load_stack_file(file)? } else { StackFile::default() };
    let before: Vec<String> = stack.missions.iter().map(|m| m.id.clone()).collect();
    let id = entry.id.clone();
    for old in stack.missions.iter_mut().filter(|m| renews_file && m.path == entry.path) {
        old.id = id.clone();
    }
    if priority.is_some() {
        stack.missions.retain(|m| m.id != id);
        stack.missions.push(entry);
        stack.missions.sort_by_key(|m| m.priority);
    } else if queue_next {
        stack.queue_next(entry, progress)?;
    } else {
        stack.share(entry, progress)?;
    }
    save_stack_file(file, &stack)?;
    let is_gone = |before: &String| !stack.missions.iter().any(|m| m.id == *before);
    Ok((id, before.into_iter().filter(is_gone).collect()))
}

/// Takes those entries off the stack in this file that `goes` picks, and returns their ids.
pub fn take_off_stack(file: &Path, goes: impl Fn(&StackFileEntry) -> bool) -> Result<Vec<String>> {
    // It is saved whole, so looking needs no lock.
    if !file.exists() || !load_stack_file(file)?.missions.iter().any(&goes) {
        return Ok(Vec::new());
    }
    let _locked = lock_stack_file(file)?;
    let mut stack = load_stack_file(file)?;
    let (gone, kept): (Vec<_>, Vec<_>) = stack.missions.into_iter().partition(goes);
    stack.missions = kept;
    save_stack_file(file, &stack)?;
    Ok(gone.into_iter().map(|entry| entry.id).collect())
}

impl StackFileEntry {
    /// The mission's file. The stack file at `stack` names it by its full path or from its own folder.
    pub fn file(&self, stack: &Path) -> PathBuf {
        stack.parent().unwrap_or_else(|| Path::new(".")).join(&self.path)
    }
}

/// The mission of an entry in the stack file at `stack`.
fn load_entry(stack: &Path, entry: &StackFileEntry) -> Result<StackedMission> {
    let loaded = StackedMission::from_file(&entry.file(stack), &entry.params, entry.priority);
    let loaded = loaded.with_context(|| format!("loading stacked mission \"{}\"", entry.id))?;
    Ok(StackedMission { assignment_id: entry.assignment_id.clone(), id: entry.id.clone(), ..loaded })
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

/// What the daemon last saved of its work.
#[derive(Default)]
pub struct SavedWork {
    state: ArbiterState,
    solar_system_id: Option<u64>,
    daemon_live: Option<bool>,
}

/// Age threshold (s) after which a daemon status file with no lock file is treated as stale.
const STALE_STATUS_NO_LOCK_S: u64 = 60;

impl SavedWork {
    /// Reads it beside the status file of the daemon. Without a daemon there is none.
    pub fn load(status_file: &Path) -> Result<Self> {
        let status = read_daemon_status(status_file)?;
        let (solar_system_id, daemon_live) = match status {
            Some(st) => {
                let age_s = now_ms().saturating_sub(st.updated_ms) / 1000;
                let live = !st.is_over()
                    && match daemon_status_lock_held(status_file) {
                        Some(held) => held,
                        None => age_s <= STALE_STATUS_NO_LOCK_S,
                    };
                (st.solar_system_id, Some(live))
            }
            None => (None, None),
        };
        Ok(Self {
            state: ArbiterState::load(&status_file.with_file_name("daemon_state.json"))?,
            solar_system_id,
            daemon_live,
        })
    }

    /// Whether the daemon owning this status file is currently alive (`None` when no status file exists).
    pub fn daemon_live(&self) -> Option<bool> {
        self.daemon_live
    }

    /// How far the daemon is with an entry of the stack file at `stack`.
    pub fn progress(&self, stack: &Path, entry: &StackFileEntry) -> Result<StackProgress> {
        let mut progress = StackProgress {
            id: entry.id.clone(),
            priority: entry.priority,
            state: StackedState::Ended,
            error: None,
            repeats: false,
            due_ms: None,
            steps: 0,
            steps_left: Vec::new(),
        };
        let ended = |sha: &str| self.state.completed_missions.contains(&format!("{}:{sha}", entry.id));
        let failed = |sha: &str| self.state.failed_missions.get(&format!("{}:{sha}", entry.id));
        let mission = match load_entry(stack, entry) {
            Ok(loaded) => loaded.mission,
            // One that has ended or failed needs its file no longer.
            Err(error) => {
                let is_it = |key: &String| key.rsplit_once(':').is_some_and(|(id, _)| id == entry.id);
                if let Some((_, why)) = self.state.failed_missions.iter().find(|(k, _)| is_it(k)) {
                    progress.state = StackedState::Failed;
                    progress.error = Some(why.clone());
                    return Ok(progress);
                }
                return if self.state.completed_missions.iter().any(is_it) { Ok(progress) } else { Err(error) };
            }
        };
        let sha = mission_sha256(&mission)?;
        progress.steps = mission.steps.len();
        progress.repeats = mission.steps.iter().any(|step| step.step.repeats());
        if let Some(why) = failed(&sha) {
            progress.state = StackedState::Failed;
            progress.error = Some(why.clone());
            return Ok(progress);
        }
        let is_it = |goal: &&ActiveGoal| goal.id == entry.id && goal.mission_sha256.as_ref() == Some(&sha);
        let known = self.state.goals.iter().find(is_it).cloned();
        let goal = known.or_else(|| mission_to_active_goal(&entry.id, 0, &sha, &mission.steps));
        if let Some(goal) = goal.filter(|_| !ended(&sha)) {
            progress.due_ms = goal.rests_until(self.solar_system_id);
            progress.state = match progress.due_ms {
                Some(_) => StackedState::Rests,
                None if goal.background => StackedState::Machines,
                None if self.daemon_live == Some(false) => StackedState::Queued,
                None => StackedState::Flies,
            };
            progress.steps_left = mission.steps.into_iter().skip(goal.steps_done()).collect();
        }
        Ok(progress)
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

/// Resolves all missions referenced in a `StackFile` relative to its folder.
pub fn load_stacked_missions_from_file(path: &Path) -> Result<Vec<StackedMission>> {
    let load = |entry: &StackFileEntry| {
        if entry.priority == 0 {
            bail!(
                "mission \"{}\" uses priority 0; priority 0 is reserved for safety (use 1 or higher)",
                entry.id
            );
        }
        load_entry(path, entry)
    };
    load_stack_file(path)?.missions.iter().map(load).collect()
}

/// What a step takes of the ship and of what is aboard.
pub(crate) fn step_resources(step: &Step) -> Vec<ResourceClaim> {
    let mut claims = vec![ResourceClaim::WriterLease];
    match step {
        Step::Craft { module, module_id, recipe_id, .. } => {
            claims.push(ResourceClaim::Machine(canonical_machine_key(module.as_ref(), *module_id)));
            claims.push(ResourceClaim::Material(format!("recipe:{recipe_id}")));
        }
        Step::FinishOrders { .. } => claims.push(ResourceClaim::Machine("all_printers".into())),
        Step::Recharge { .. } => claims.push(ResourceClaim::Capacitor),
        Step::Use { item_type } => {
            claims.push(ResourceClaim::Material(format!("item:{}", item_type.to_ascii_lowercase())));
        }
        Step::CreateCrown { .. } => {
            claims.push(ResourceClaim::Hull);
        }
        Step::CrownShell { module, .. } => {
            let label = module
                .as_ref()
                .map_or_else(|| "nest".into(), |m| m.describe().to_ascii_lowercase());
            claims.push(ResourceClaim::Machine(label));
        }
        Step::Refuel { fuel_type, .. } => {
            let label = fuel_type.as_deref().unwrap_or("fuel").to_ascii_lowercase();
            claims.push(ResourceClaim::Material(format!("fuel:{label}")));
        }
        Step::Install {
            module_type,
            from_module,
            ..
        } => {
            if let Some(module_type) = module_type {
                claims.push(ResourceClaim::Material(format!("module:{}", module_type.to_ascii_lowercase())));
            }
            if let Some(builder) = from_module {
                claims.push(ResourceClaim::Machine(builder.describe().to_ascii_lowercase()));
            }
        }
        Step::InstallExterior { module_type, .. } => {
            claims.push(ResourceClaim::Material(format!("module:{}", module_type.to_ascii_lowercase())));
        }
        Step::MoveModule { module, .. } => {
            claims.push(ResourceClaim::Machine(module.describe().to_ascii_lowercase()));
        }
        Step::DeliverSection { module, .. } => {
            claims.push(ResourceClaim::Machine(module.describe().to_ascii_lowercase()));
            claims.push(ResourceClaim::Hull);
        }
        Step::LinkModules { source, target, .. } | Step::UnlinkModules { source, target } => {
            claims.push(ResourceClaim::Machine(source.describe().to_ascii_lowercase()));
            claims.push(ResourceClaim::Machine(target.describe().to_ascii_lowercase()));
        }
        Step::DetachSection { .. } | Step::MergeSection { .. } | Step::MoveCargo { .. } => {
            claims.push(ResourceClaim::Hull);
        }
        Step::Uninstall { module_type, module_id } => {
            if let Some(module_type) = module_type {
                claims.push(ResourceClaim::Material(format!("module:{}", module_type.to_ascii_lowercase())));
            } else if let Some(id) = module_id {
                claims.push(ResourceClaim::Material(format!("module_id:{id}")));
            }
        }
        Step::SetModuleOnline { module, .. } => {
            claims.push(ResourceClaim::Machine(module.describe().to_ascii_lowercase()));
        }
        Step::LoadCharge { module, .. } => {
            claims.push(ResourceClaim::Machine(module.to_ascii_lowercase()));
        }
        Step::SetAssemblyPower { target, .. } => {
            claims.push(ResourceClaim::Machine(target.describe().to_ascii_lowercase()));
        }
        Step::SetAssemblyModuleOnline { target, module, .. } => {
            let what = format!("{}:{}", target.describe(), module.describe());
            claims.push(ResourceClaim::Machine(what.to_ascii_lowercase()));
        }
        Step::Wait { .. } | Step::RenameShip { .. } | Step::Inspect { .. } => {}
        Step::Shield { .. } | Step::WaitPeer { .. } => claims.push(ResourceClaim::Hull),
        Step::Cast { .. }
        | Step::LaidCast { .. }
        | Step::DuoCast { .. }
        | Step::StaticCast { .. }
        | Step::Acquire { .. }
        | Step::Harvest { .. }
        | Step::ScanAround { .. }
        | Step::Look { .. }
        | Step::CastQuote { .. } => {
            claims.push(ResourceClaim::Hull);
            claims.push(ResourceClaim::Capacitor);
        }
        Step::Travel { .. }
        | Step::Route { .. }
        | Step::Shade { .. }
        | Step::Dock { .. }
        | Step::Undock {}
        | Step::BoardShip { .. }
        | Step::Jump { .. }
        | Step::TakeNearby { .. }
        | Step::LootNearby { .. }
        | Step::CanPut { .. }
        | Step::CanTake { .. }
        | Step::Extract { .. }
        | Step::ScoutSystem { .. }
        | Step::Backtrack { .. }
        | Step::GoHome { .. }
        | Step::CrecheExit { .. }
        | Step::WreckRound { .. }
        | Step::KiteDrill { .. }
        | Step::Weave { .. }
        | Step::LeapBursts { .. }
        | Step::Call { .. } => claims.push(ResourceClaim::Hull),
    }
    claims
}

fn canonical_machine_key(module: Option<&ModuleTarget>, module_id: Option<u64>) -> String {
    if let Some(m) = module {
        match m {
            ModuleTarget::ByName(n) => n.trim().to_ascii_lowercase(),
            ModuleTarget::ByType(t) => t.type_name.trim().to_ascii_lowercase(),
            ModuleTarget::ById(id) => format!("module_id:{id}"),
        }
    } else if let Some(id) = module_id {
        format!("module_id:{id}")
    } else {
        "default_printer".into()
    }
}

/// Refuses missions that do not fly together outside the daemon: one that the lint finds an error in, one with steps that
/// the options do not allow, and a second one of the same name. A `strict` lint is for missions from others, which are
/// looked at before they fly.
pub fn vet(missions: &[StackedMission], strict: bool, options: &RunOptions) -> Result<()> {
    if missions.is_empty() {
        bail!("there is no mission to fly");
    }
    let mut ids = BTreeSet::new();
    for sm in missions {
        if sm.priority == 0 {
            bail!("mission \"{}\" uses priority 0; priority 0 is reserved for safety (use 1 or higher)", sm.id);
        }
        if !ids.insert(&sm.id) {
            bail!("two missions are named \"{}\"; each needs a name of its own", sm.id);
        }
        let is_sound = lint_mission(&sm.mission, LintOptions { strict }).refuse_errors();
        is_sound.and_then(|()| check_steps(&sm.mission.steps, options)).with_context(|| format!("mission \"{}\"", sm.id))?;
    }
    Ok(())
}

/// Tells in which order the loop begins the steps of these missions, and which mission has to wait for another.
///
/// The most urgent mission that needs the ship has it until the last of its steps that does is done. The machines of the
/// others and the missions that never need the ship go on beside it. How long a job takes is not known here: it counts as
/// longer than everything that goes on beside it.
pub(crate) fn merge_mission_stack(
    missions: &[StackedMission],
) -> Result<(Vec<StackedMissionSummary>, Vec<MergedStep>, Vec<ResourceConflict>)> {
    let mut ordered: Vec<&StackedMission> = missions.iter().collect();
    ordered.sort_by_key(|sm| sm.priority);

    let mut summaries = Vec::with_capacity(ordered.len());
    for sm in &ordered {
        summaries.push(StackedMissionSummary {
            assignment_id: sm.assignment_id.clone(),
            id: sm.id.clone(),
            priority: sm.priority,
            mission_sha256: mission_sha256(&sm.mission)?,
            name: sm.mission.name.clone(),
            source: sm.source.clone(),
            allowed_scopes: derive_mission_permissions(&sm.mission.steps)
                .0
                .into_iter()
                .collect(),
            requires: sm.mission.requires.clone(),
            when_attacked: sm.mission.when_attacked,
            max_death_chance: sm.mission.max_death_chance,
            avoid_zones: sm.mission.avoid_zones.clone(),
            step_count: sm.mission.steps.len(),
        });
    }

    let is_for_machines = |step: &Step| matches!(step, Step::Craft { .. } | Step::FinishOrders { .. });
    let never_flies = |sm: &StackedMission| sm.mission.steps.iter().all(|ms| ms.step.is_background());
    let machine_of = |step: &Step| match step {
        Step::Craft { module, module_id, .. } => Some(canonical_machine_key(module.as_ref(), *module_id)),
        _ => None,
    };
    let mut merged: Vec<MergedStep> = Vec::new();
    // The step that each mission is at, and whether that is under way.
    let mut at = vec![0; ordered.len()];
    let mut begun = vec![false; ordered.len()];
    loop {
        let left: Vec<&[MissionStep]> = (0..at.len()).map(|m| &ordered[m].mission.steps[at[m]..]).collect();
        let needs_ship = |m: usize| !never_flies(ordered[m]) && left[m].iter().any(|ms| !is_for_machines(&ms.step));
        let has_ship = (0..at.len()).find(|m| needs_ship(*m));
        for m in 0..at.len() {
            let Some(MissionStep { step, .. }) = left[m].first() else { continue };
            let machine = machine_of(step);
            let works = |other: usize| begun[other] && left[other].first().and_then(|ms| machine_of(&ms.step)).is_some();
            let has_it = |other: usize| works(other) && machine_of(&left[other][0].step) == machine;
            let waits = match step {
                Step::Craft { .. } => (0..at.len()).any(has_it),
                Step::FinishOrders { .. } => (0..at.len()).any(works),
                _ => needs_ship(m) && has_ship != Some(m),
            };
            if begun[m] || waits {
                continue;
            }
            begun[m] = true;
            let sm = ordered[m];
            let is_beside = is_for_machines(step) || !needs_ship(m);
            merged.push(MergedStep {
                index: merged.len(),
                mission_id: sm.id.clone(),
                priority: sm.priority,
                mission_step_index: at[m],
                lane: if is_beside { StepLane::Background } else { StepLane::Foreground },
                resources: step_resources(step),
                step: step.clone(),
                destination: None,
                detail: json!({"action": step.action()}),
            });
        }
        // Of what is under way, a job ends last.
        let under_way = (0..at.len()).filter(|m| begun[*m]);
        let Some(done) = under_way.min_by_key(|m| machine_of(&left[*m][0].step).is_some()) else { break };
        begun[done] = false;
        at[done] += 1;
    }

    let mut first: BTreeMap<&ResourceClaim, &MergedStep> = BTreeMap::new();
    let mut conflicts: Vec<ResourceConflict> = Vec::new();
    for later in &merged {
        for claim in later.resources.iter().filter(|claim| **claim != ResourceClaim::WriterLease) {
            let winner = *first.entry(claim).or_insert(later);
            let resource = claim.describe();
            let is_told = |c: &ResourceConflict| c.resource == resource && c.deferred_mission == later.mission_id;
            if winner.mission_id == later.mission_id || conflicts.iter().any(is_told) {
                continue;
            }
            let resolution = format!(
                "P{} \"{}\" claims {resource} ahead of P{} \"{}\"",
                winner.priority, winner.mission_id, later.priority, later.mission_id
            );
            conflicts.push(ResourceConflict {
                resource,
                winner_mission: winner.mission_id.clone(),
                winner_priority: winner.priority,
                deferred_mission: later.mission_id.clone(),
                deferred_priority: later.priority,
                resolution,
            });
        }
    }
    Ok((summaries, merged, conflicts))
}

/// Tells in plain English what several missions do together, in which order they come to their steps, and what they need.
pub fn explain_stack(missions: &[StackedMission], routine_scopes: &[String]) -> Result<String> {
    let (summaries, merged, conflicts) = merge_mission_stack(missions)?;
    let all_steps: Vec<MissionStep> = missions
        .iter()
        .flat_map(|sm| sm.mission.steps.iter().cloned())
        .collect();
    let (scopes_set, actions_set) = derive_mission_permissions(&all_steps);
    let scopes: Vec<String> = scopes_set.into_iter().collect();
    let actions: Vec<String> = actions_set.into_iter().collect();

    let mut out = String::new();
    out.push_str("Stacked Mission Schedule (P0 Safety always preempts all missions)\n");
    out.push_str("Missions:\n");
    for s in &summaries {
        out.push_str(&format!(
            "  P{} \"{}\" ({} step(s), sha256 {})\n",
            s.priority,
            s.id,
            s.step_count,
            &s.mission_sha256[..12]
        ));
    }
    out.push_str(&format!("Combined scopes: {}\n", scopes.join(", ")));
    out.push_str(&format!("Combined actions: {}\n", actions.join(", ")));

    let elevated = beyond_routine(&scopes, routine_scopes);
    if !elevated.is_empty() {
        out.push_str(&format!(
            "ATTENTION - elevated scopes above routine baseline: {}\n",
            elevated.join(", ")
        ));
    }
    if actions.iter().any(|action| action == "attack_player") {
        out.push_str("ATTENTION - elevated action: attack_player (targets a player ship)\n");
    }

    if conflicts.is_empty() {
        out.push_str("Resource conflicts: none (writer lease arbitrated P0 > P1 > P2...)\n");
    } else {
        out.push_str("Resource conflicts resolved by priority:\n");
        for c in &conflicts {
            out.push_str(&format!("  - {}\n", c.resolution));
        }
    }

    out.push_str("Merged execution order:\n");
    for step in &merged {
        let res: Vec<String> = step.resources.iter().map(ResourceClaim::describe).collect();
        out.push_str(&format!(
            "  {}. [P{} {} | {}] {} (claims: {})\n",
            step.index + 1,
            step.priority,
            step.mission_id,
            step.lane,
            describe_step(&step.step),
            res.join(", ")
        ));
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mission::{declared, parse_mission_doc_str};

    /// Missions that are as urgent as they stand in the list, each with its steps in JSON.
    fn stack(missions: &[(&str, &[&str])]) -> Vec<StackedMission> {
        let stacked = |(priority, (id, steps)): (u32, &(&str, &[&str]))| StackedMission {
            assignment_id: None,
            id: (*id).into(),
            priority,
            source: None,
            mission: parse_mission_doc_str(&declared(&format!("[{}]", steps.join(", ")))).unwrap(),
        };
        (1..).zip(missions).map(stacked).collect()
    }

    #[cfg(unix)]
    #[test]
    fn a_daemon_that_reads_the_stack_while_it_is_saved_sees_the_old_one() {
        use std::io::Read;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("stack.toml");
        save_stack_file(&path, &StackFile { format: 7, missions: Vec::new() }).unwrap();
        let mut reader = std::fs::File::open(&path).unwrap();
        save_stack_file(&path, &StackFile::default()).unwrap();
        let mut seen = String::new();
        reader.read_to_string(&mut seen).unwrap();
        assert!(seen.contains("format = 7"), "{seen:?}");
        assert_eq!(load_stack_file(&path).unwrap(), StackFile::default());
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
    }

    const FLY: &str = r#"{"do": "travel", "target": {"category": "Asteroid"}, "shade": true}"#;
    const WAIT: &str = r#"{"do": "wait", "seconds": 30, "reason": "hold_in_shade", "until": "timer_elapsed"}"#;
    const PRINT: &str = r#"{"do": "craft", "module": "Emergency Printer", "recipe_id": 68, "runs": 2}"#;
    const REFINE: &str = r#"{"do": "craft", "module": "Refinery", "recipe_id": 99}"#;
    const FINISH: &str = r#"{"do": "finish_orders"}"#;

    #[test]
    fn one_mission_has_the_ship_and_the_machines_work_beside_it() {
        type Case<'a> = (&'a [(&'a str, &'a [&'a str])], &'a [(&'a str, usize)]);
        let cases: [Case; 7] = [
            // The job runs while the first mission flies and waits.
            (&[("a", &[FLY, WAIT]), ("b", &[PRINT])], &[("a", 0), ("b", 0), ("a", 1)]),
            // One printer takes one job at a time, also from another mission.
            (&[("a", &[PRINT, PRINT]), ("b", &[PRINT])], &[("a", 0), ("a", 1), ("b", 0)]),
            // Another machine takes its job meanwhile.
            (&[("a", &[PRINT, PRINT]), ("b", &[REFINE])], &[("a", 0), ("b", 0), ("a", 1)]),
            // A mission that prints in the middle of its flights keeps the ship.
            (&[("a", &[FLY, PRINT, FLY]), ("b", &[FLY])], &[("a", 0), ("a", 1), ("a", 2), ("b", 0)]),
            // After the last flight the next mission has it.
            (&[("a", &[FLY, PRINT]), ("b", &[FLY])], &[("a", 0), ("a", 1), ("b", 0)]),
            // What waits for all jobs comes after the one under way, and before the next.
            (&[("a", &[FLY, FINISH]), ("b", &[PRINT, PRINT])], &[("a", 0), ("b", 0), ("a", 1), ("b", 1)]),
            (
                &[("a", &[FLY, FINISH]), ("b", &[PRINT]), ("c", &[WAIT, WAIT])],
                &[("a", 0), ("b", 0), ("c", 0), ("c", 1), ("a", 1)],
            ),
        ];
        for (missions, order) in cases {
            let (summaries, merged, _) = merge_mission_stack(&stack(missions)).unwrap();
            let flown: Vec<_> = merged.iter().map(|step| (&step.mission_id[..], step.mission_step_index)).collect();
            assert_eq!((summaries.len(), &flown[..]), (missions.len(), order), "{missions:?}");
        }
        // A mission that never needs the ship goes on beside the others.
        let (_, merged, _) = merge_mission_stack(&stack(&[("a", &[FLY, PRINT]), ("b", &[WAIT, WAIT])])).unwrap();
        let lanes: Vec<_> = merged.iter().map(|step| (&step.mission_id[..], step.lane)).collect();
        let (fg, bg) = (StepLane::Foreground, StepLane::Background);
        assert_eq!(lanes, [("a", fg), ("b", bg), ("a", bg), ("b", bg)]);
    }

    #[test]
    fn a_preview_tells_who_waits_for_whom_and_refuses_what_a_run_would() {
        let (_, _, conflicts) = merge_mission_stack(&stack(&[("a", &[PRINT]), ("b", &[REFINE, PRINT])])).unwrap();
        let told: Vec<_> =
            conflicts.iter().map(|c| (&c.resource[..], &c.winner_mission[..], &c.deferred_mission[..])).collect();
        assert_eq!(told, [("machine:emergency printer", "a", "b"), ("material:recipe:68", "a", "b")]);

        let error = |missions: &[StackedMission]| format!("{:#}", vet(missions, true, &RunOptions::default()).unwrap_err());
        let repeats = r#"{"do": "wreck_round", "lookouts": [{"point": [9e9, 0, 0]}], "repeat": true}"#;
        assert!(error(&stack(&[("a", &[repeats])])).contains("only the daemon does"));
        let raw_call = r#"{"do": "call", "command": "stop"}"#;
        assert!(error(&stack(&[("a", &[raw_call])])).contains("[step 1] raw_call"));
        assert!(error(&stack(&[("a", &[WAIT]), ("b", &[raw_call])])).starts_with("mission \"b\": "));
        assert!(error(&stack(&[("a", &[WAIT]), ("a", &[FLY])])).contains("two missions are named \"a\""));
        let mut for_safety = stack(&[("a", &[WAIT])]);
        for_safety[0].priority = 0;
        assert!(error(&for_safety).contains("reserved for safety"));
        assert!(error(&[]).contains("no mission"));
        // A pilot drill surfaces attack_player in explain_stack.
        let attack = stack(&[("hit", &[r#"{"do": "kite_drill", "pilot": 42001}"#])]);
        let explained = explain_stack(&attack, &[]).unwrap();
        assert!(explained.contains("Combined actions: attack_player") && explained.contains("elevated action: attack_player"), "{explained}");
    }

    #[test]
    fn failed_mission_reports_failed_state_and_skips_as_previously_failed() {
        let dir = tempfile::tempdir().unwrap();
        let mission_path = dir.path().join("home.json");
        let mission_json = r#"{"format": 1, "name": "go-home-try", "steps": [{"do": "wait", "seconds": 1}]}"#;
        std::fs::write(&mission_path, mission_json).unwrap();
        let stack_path = dir.path().join("stack.toml");
        let entry = StackFileEntry {
            assignment_id: None,
            id: "go-home-try".into(),
            priority: 2,
            path: "home.json".into(),
            params: BTreeMap::new(),
        };
        save_stack_file(&stack_path, &StackFile { format: 1, missions: vec![entry.clone()] }).unwrap();

        let loaded = load_stacked_missions_from_file(&stack_path).unwrap();
        let sha = mission_sha256(&loaded[0].mission).unwrap();
        let mut goal = crate::arbiter::stacked_goal(&loaded[0], &sha).unwrap();
        goal.mission_sha256 = Some(sha.clone());

        let mut state = ArbiterState::default();
        state.remember_failed(goal, "go_home cast to home_point failed: cast destination unreachable");
        assert!(state.completed_missions.is_empty());
        assert_eq!(
            state.failed_missions.get(&format!("go-home-try:{sha}")).map(String::as_str),
            Some("go_home cast to home_point failed: cast destination unreachable")
        );

        let saved = SavedWork { state: state.clone(), solar_system_id: None, daemon_live: None };
        let prog = saved.progress(&stack_path, &entry).unwrap();
        assert_eq!(prog.state, StackedState::Failed);
        assert_eq!(prog.error.as_deref(), Some("go_home cast to home_point failed: cast destination unreachable"));

        // Reloading stack emits stack_skipped with reason="previously_failed", not "already_completed".
        let log_path = dir.path().join("watch.ndjson");
        let sink = crate::LogSink::spawn(&log_path, "test").unwrap();
        let opts = RunOptions { log: Some(sink.clone()), ..RunOptions::default() };
        let mut stack = crate::arbiter::StackWatch::new(stack_path.clone());
        let mut status = crate::daemon::DaemonStatus::for_current_process("running", 0, None);
        let mut failures = std::collections::HashMap::new();
        stack.follow(&mut state, &mut failures, &mut status, None, &opts);
        sink.flush();
        let logged = std::fs::read_to_string(&log_path).unwrap();
        assert!(
            logged.contains("\"name\":\"stack_skipped\"")
                && logged.contains("\"reason\":\"previously_failed\"")
                && logged.contains("cast destination unreachable"),
            "expected previously_failed skip event in log: {logged}"
        );
        assert_eq!(status.last_event.as_deref(), Some("stack_skipped_failed: go-home-try"));

        // Removing the mission from stack.toml prunes failed_missions so re-adding runs it again.
        save_stack_file(&stack_path, &StackFile { format: 1, missions: Vec::new() }).unwrap();
        stack.follow(&mut state, &mut failures, &mut status, None, &opts);
        assert!(state.failed_missions.is_empty());
    }

    #[test]
    fn editing_failed_mission_file_in_place_reloads_and_clears_failure_under_same_id() {
        let dir = tempfile::tempdir().unwrap();
        let mission_path = dir.path().join("rearrange.json");
        let stack_path = dir.path().join("stack.toml");
        std::fs::write(
            &mission_path,
            r#"{"format":1,"name":"rearrange","steps":[{"do":"wait","seconds":5}]}"#,
        )
        .unwrap();
        let entry = StackFileEntry {
            assignment_id: None,
            id: "rearrange".into(),
            priority: 1,
            path: "rearrange.json".into(),
            params: BTreeMap::new(),
        };
        save_stack_file(&stack_path, &StackFile { format: 1, missions: vec![entry.clone()] }).unwrap();

        let loaded = load_stacked_missions_from_file(&stack_path).unwrap();
        let old_sha = mission_sha256(&loaded[0].mission).unwrap();
        let mut goal = crate::arbiter::stacked_goal(&loaded[0], &old_sha).unwrap();
        goal.mission_sha256 = Some(old_sha.clone());

        let mut state = ArbiterState::default();
        state.remember_failed(goal, "requested interior spot is not among listed fit spots");
        let opts = RunOptions::default();
        let mut stack = crate::arbiter::StackWatch::new(stack_path.clone());
        let mut status = crate::daemon::DaemonStatus::for_current_process("running", 0, None);
        let mut failures = std::collections::HashMap::new();

        // First follow skips the failed version and caches the stack+file fingerprint.
        stack.follow(&mut state, &mut failures, &mut status, None, &opts);
        assert!(state.goals.is_empty());
        assert_eq!(status.last_event.as_deref(), Some("stack_skipped_failed: rearrange"));

        // Rewrite rearrange.json in place without changing stack.toml bytes or mission id.
        let before_toml = std::fs::read_to_string(&stack_path).unwrap();
        std::fs::write(
            &mission_path,
            r#"{"format":1,"name":"rearrange","steps":[{"do":"wait","seconds":10}]}"#,
        )
        .unwrap();
        let after_toml = std::fs::read_to_string(&stack_path).unwrap();
        assert_eq!(before_toml, after_toml);

        // Both peek_goals and follow must detect the edited mission file, clear the old failure,
        // and queue the revised mission under the same id.
        let peeked = stack.peek_goals(&state, &opts).expect("peek_goals must notice edited mission file");
        assert_eq!(peeked.len(), 1);
        assert_eq!(peeked[0].id, "rearrange");

        let events = stack.follow(&mut state, &mut failures, &mut status, None, &opts);
        assert!(events.iter().any(|e| e.kind == "added" && e.mission_id == "rearrange"), "{events:?}");
        assert!(state.failed_missions.is_empty(), "old failure must be pruned: {:?}", state.failed_missions);
        assert_eq!(state.goals.len(), 1);
        assert_eq!(state.goals[0].id, "rearrange");
        assert_ne!(state.goals[0].mission_sha256.as_deref(), Some(old_sha.as_str()));
    }

    #[test]
    fn queue_next_keeps_running_flying_mission_and_assigns_next_priority() {
        let mk = |id: &str, priority: u32| StackFileEntry {
            assignment_id: None,
            id: id.into(),
            priority,
            path: format!("{id}.json"),
            params: BTreeMap::new(),
        };
        let mut stack = StackFile { format: 1, missions: vec![mk("haul-1", 1)] };
        let flying = |entry: &StackFileEntry| {
            Ok(StackProgress {
                id: entry.id.clone(),
                priority: entry.priority,
                state: StackedState::Flies,
                steps: 2,
                steps_left: Vec::new(),
                repeats: false,
                due_ms: None,
                error: None,
            })
        };
        stack.queue_next(mk("haul-2", 1), flying).unwrap();
        assert_eq!(stack.missions.len(), 2);
        assert_eq!(stack.missions[0].id, "haul-1");
        assert_eq!(stack.missions[0].priority, 1);
        assert_eq!(stack.missions[1].id, "haul-2");
        assert_eq!(stack.missions[1].priority, 2);
    }

    #[test]
    fn saved_work_reports_queued_when_daemon_lock_is_released() {
        let dir = tempfile::tempdir().unwrap();
        let status_file = dir.path().join("daemon.status.json");
        let stack_path = dir.path().join("stack.toml");
        let mission_path = dir.path().join("trip.json");
        std::fs::write(&mission_path, r#"[{"do":"undock"}]"#).unwrap();
        let st = crate::daemon::DaemonStatus::for_current_process("arbiter", 0, None);
        std::fs::write(&status_file, serde_json::to_string(&st).unwrap()).unwrap();

        let lock_path = crate::daemon::daemon_status_lock_path(&status_file);
        let guard = crate::daemon::DaemonInstanceLock::acquire(&lock_path, None, &stack_path)
            .unwrap()
            .expect("lock must acquire");
        let entry = StackFileEntry {
            assignment_id: None,
            id: "trip".into(),
            priority: 1,
            path: "trip.json".into(),
            params: BTreeMap::new(),
        };

        let live = SavedWork::load(&status_file).unwrap();
        assert_eq!(live.daemon_live(), Some(true));
        assert_eq!(live.progress(&stack_path, &entry).unwrap().state, StackedState::Flies);
        assert!(crate::daemon::check_daemon_health(&status_file, None, 60).healthy);

        // Simulate daemon death: lock is released while daemon.status.json still says "arbiter".
        drop(guard);
        let dead = SavedWork::load(&status_file).unwrap();
        assert_eq!(dead.daemon_live(), Some(false));
        assert_eq!(dead.progress(&stack_path, &entry).unwrap().state, StackedState::Queued);
        let health = crate::daemon::check_daemon_health(&status_file, None, 60);
        assert!(!health.healthy, "dead daemon must fail health check immediately: {health:?}");
        assert!(health.reason.contains("is gone"), "{health:?}");
    }
}

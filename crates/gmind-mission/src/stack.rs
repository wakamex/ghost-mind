//! Several missions together, each with a priority: `P1` comes before `P2`, and `P0` is the safety of the ship.
//!
//! A stack is flown by the loop in `session.rs`, whether the daemon does it or `gmind stack run`. One mission at a time has
//! the ship. The prints of the others, and missions that never need the ship, go on beside it. [`merge_mission_stack`]
//! tells beforehand in which order the missions come to their steps, for [`explain_stack`] and [`build_stack_plan`].

use crate::arbiter::{ActiveGoal, ArbiterState, StackWatch, mission_to_active_goal};
use crate::daemon::read_daemon_status;
use crate::lint::{LintOptions, Severity, lint_mission};
use crate::mission::{Mission, derive_mission_permissions, describe_step, mission_sha256, parse_mission_doc_file};
use crate::plan::{MAX_APPLY_DRIFT_M, check_requirements, resolve_step_for_plan};
use crate::resolve::{norm, sub};
use crate::runner::{RunOptions, StepOutcome};
use crate::safety::{SafetySnapshot, SafetyVerdict, evaluate_preflight, read_safety_snapshot};
use crate::session::fly;
use crate::step::{MissionStep, ModuleTarget, Step, refuse_repeating};
use anyhow::{Context, Result, bail};
use gmind_client::GhostClient;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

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
    pub id: String,
    /// Explicit priority: 1 is highest (`P1` beats `P2`). Priority 0 is reserved for safety.
    pub priority: u32,
    pub path: String,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub params: BTreeMap<String, String>,
}

/// Loaded mission entry ready to merge into a stacked schedule.
#[derive(Debug, Clone)]
pub struct StackedMission {
    pub id: String,
    pub priority: u32,
    pub source: Option<String>,
    pub mission: Mission,
}

/// Whether a step has the ship, or goes on beside the mission that has it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StepLane {
    Foreground,
    Background,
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

/// Summary of one mission participating in a `StackedPlan`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StackedMissionSummary {
    pub id: String,
    pub priority: u32,
    pub mission_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    pub step_count: usize,
}

/// Concrete, SHA-256-hashed multi-mission plan created by `build_stack_plan` and executed by
/// `apply_stack_plan`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StackedPlan {
    pub format: u32,
    pub plan_sha256: String,
    pub missions: Vec<StackedMissionSummary>,
    pub allowed_scopes: Vec<String>,
    pub allowed_actions: Vec<String>,
    pub conflicts: Vec<ResourceConflict>,
    pub planned_at_epoch_s: u64,
    pub solar_system_id: u64,
    pub ship_ball_id: Option<String>,
    pub ship_position: Option<[f64; 3]>,
    pub baseline_hull_damage: f64,
    pub overlay_sha256: String,
    pub steps: Vec<MergedStep>,
}

impl StackedPlan {
    pub fn compute_hash(&self) -> Result<String> {
        let mut copy = self.clone();
        copy.plan_sha256.clear();
        let bytes = serde_json::to_vec(&copy)?;
        let mut h = Sha256::new();
        h.update(bytes);
        Ok(format!("{:x}", h.finalize()))
    }

    pub fn verify_hash(&self) -> Result<()> {
        let expected = self.compute_hash()?;
        if self.plan_sha256 != expected {
            bail!(
                "stacked plan hash mismatch (expected {expected}, got {}); re-run `gmind stack plan`",
                self.plan_sha256
            );
        }
        Ok(())
    }
}

/// What has come of the missions that `gmind stack run` or `gmind stack apply` has flown.
#[derive(Debug, Clone, Serialize)]
pub struct StackRunReport {
    pub preflight: SafetySnapshot,
    pub missions: Vec<StackedMissionSummary>,
    /// The steps that are done, in the order in which they ended.
    pub steps: Vec<StepOutcome>,
    /// The missions that were given up, at which step and why.
    pub failed: Vec<String>,
    /// How often the ship had to get away from a danger.
    pub escapes: u64,
    /// How the stack file has changed the missions meanwhile.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub hot_reloads: Vec<HotReloadEvent>,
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

/// Saves a `StackFile` to TOML. It takes the place of the old file at once: a daemon that read an empty or half
/// a file would drop the missions it flies.
pub fn save_stack_file(path: &Path, stack: &StackFile) -> Result<()> {
    let text = toml::to_string_pretty(stack).context("serializing stack file")?;
    let tmp = path.with_extension("toml.tmp");
    std::fs::write(&tmp, text)
        .and_then(|()| std::fs::rename(&tmp, path))
        .with_context(|| format!("writing stack file {}", path.display()))
}

/// Keeps other programs from changing the stack file at `path` until the lock is dropped. Reading it needs none.
pub fn lock_stack_file(path: &Path) -> Result<File> {
    let lock = path.with_extension("toml.lock");
    let locked = File::create(&lock).and_then(|file| file.lock().map(|()| file));
    locked.with_context(|| format!("locking {}", lock.display()))
}

/// The mission of an entry in the stack file at `stack`, which names it by its full path or from its own folder.
fn load_entry(stack: &Path, entry: &StackFileEntry) -> Result<Mission> {
    let path = stack.parent().unwrap_or_else(|| Path::new(".")).join(&entry.path);
    parse_mission_doc_file(&path, &entry.params)
        .with_context(|| format!("loading stacked mission \"{}\" ({})", entry.id, path.display()))
}

/// What a mission on the stack does now.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum StackedState {
    /// It flies the ship, or waits for its turn to.
    Flies,
    /// It has flown a round and waits until the next one is due.
    Rests,
    /// It only works the printers and refineries, beside the one that flies.
    Machines,
    /// The daemon has done it or given it up, and does not take it up again under this id.
    Ended,
}

/// How far the daemon is with a mission on its stack.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct StackProgress {
    pub id: String,
    pub priority: u32,
    pub state: StackedState,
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
pub struct SavedWork {
    state: ArbiterState,
    solar_system_id: Option<u64>,
}

impl SavedWork {
    /// Reads it beside the status file of the daemon. Without a daemon there is none.
    pub fn load(status_file: &Path) -> Result<Self> {
        let status = read_daemon_status(status_file)?;
        Ok(Self {
            state: ArbiterState::load(&status_file.with_file_name("daemon_state.json"))?,
            solar_system_id: status.and_then(|status| status.solar_system_id),
        })
    }

    /// How far the daemon is with an entry of the stack file at `stack`.
    pub fn progress(&self, stack: &Path, entry: &StackFileEntry) -> Result<StackProgress> {
        let mut progress = StackProgress {
            id: entry.id.clone(),
            priority: entry.priority,
            state: StackedState::Ended,
            repeats: false,
            due_ms: None,
            steps: 0,
            steps_left: Vec::new(),
        };
        let ended = |sha: &str| self.state.completed_missions.contains(&format!("{}:{sha}", entry.id));
        let mission = match load_entry(stack, entry) {
            Ok(mission) => mission,
            // One that has ended needs its file no longer.
            Err(error) => {
                let is_it = |key: &String| key.rsplit_once(':').is_some_and(|(id, _)| id == entry.id);
                return if self.state.completed_missions.iter().any(is_it) { Ok(progress) } else { Err(error) };
            }
        };
        let sha = mission_sha256(&mission)?;
        progress.steps = mission.steps.len();
        progress.repeats = mission.steps.iter().any(|step| step.step.repeats());
        let is_it = |goal: &&ActiveGoal| goal.id == entry.id && goal.mission_sha256.as_ref() == Some(&sha);
        let known = self.state.goals.iter().find(is_it).cloned();
        let goal = known.or_else(|| mission_to_active_goal(&entry.id, 0, &sha, &mission.steps));
        if let Some(goal) = goal.filter(|_| !ended(&sha)) {
            progress.due_ms = goal.rests_until(self.solar_system_id);
            progress.state = match progress.due_ms {
                Some(_) => StackedState::Rests,
                None if goal.background => StackedState::Machines,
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
    pub fn share(
        &mut self,
        mut new: StackFileEntry,
        progress: impl Fn(&StackFileEntry) -> Result<StackProgress>,
    ) -> Result<()> {
        let part = |of: &StackProgress| (of.repeats, of.repeats || of.state == StackedState::Flies);
        let (repeats, flies) = part(&progress(&new)?);
        let (mut place, mut kept) = (None, Vec::new());
        self.missions.sort_by_key(|entry| entry.priority);
        for entry in &self.missions {
            let other = progress(entry)?;
            if other.state == StackedState::Ended {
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
    let sf = load_stack_file(path)?;
    let mut out = Vec::with_capacity(sf.missions.len());
    for entry in sf.missions {
        if entry.priority == 0 {
            bail!(
                "mission \"{}\" uses priority 0; priority 0 is reserved for safety (use 1 or higher)",
                entry.id
            );
        }
        let mission = load_entry(path, &entry)?;
        out.push(StackedMission {
            id: entry.id,
            priority: entry.priority,
            source: Some(entry.path),
            mission,
        });
    }
    Ok(out)
}

/// Parses a CLI `--mission PRIORITY:PATH` specification into a loaded `StackedMission`.
pub fn parse_cli_mission_spec(
    spec: &str,
    params: &BTreeMap<String, String>,
) -> Result<StackedMission> {
    let (prio_str, path_str) = spec.split_once(':').with_context(|| {
        format!("invalid --mission \"{spec}\"; expected PRIORITY:PATH (for example 1:missions/nearest-asteroid-shade.gmind)")
    })?;
    let priority: u32 = prio_str
        .trim()
        .parse()
        .with_context(|| format!("invalid priority \"{prio_str}\" in \"{spec}\""))?;
    if priority == 0 {
        bail!("priority 0 is reserved for safety; use 1 or higher (P1 beats P2)");
    }
    let path = Path::new(path_str.trim());
    let mission = parse_mission_doc_file(path, params)?;
    let id = mission
        .name
        .clone()
        .or_else(|| {
            path.file_stem()
                .and_then(|s| s.to_str())
                .map(str::to_owned)
        })
        .unwrap_or_else(|| format!("mission-p{priority}"));
    Ok(StackedMission {
        id,
        priority,
        source: Some(path_str.trim().to_owned()),
        mission,
    })
}

/// What a step takes of the ship and of what is aboard.
pub fn step_resources(step: &Step) -> Vec<ResourceClaim> {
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
        Step::Refuel { fuel_type, .. } => {
            let label = fuel_type.as_deref().unwrap_or("fuel").to_ascii_lowercase();
            claims.push(ResourceClaim::Material(format!("fuel:{label}")));
        }
        Step::Install { module_type }
        | Step::InstallExterior { module_type, .. }
        | Step::Uninstall { module_type } => {
            claims.push(ResourceClaim::Material(format!("module:{}", module_type.to_ascii_lowercase())));
        }
        Step::SetModuleOnline { module, .. } => {
            claims.push(ResourceClaim::Machine(module.describe().to_ascii_lowercase()));
        }
        Step::SetAssemblyPower { target, .. } => {
            claims.push(ResourceClaim::Machine(target.describe().to_ascii_lowercase()));
        }
        Step::SetAssemblyModuleOnline { target, module, .. } => {
            let what = format!("{}:{}", target.describe(), module.describe());
            claims.push(ResourceClaim::Machine(what.to_ascii_lowercase()));
        }
        Step::Wait { .. } => {}
        Step::Cast { .. } | Step::LaidCast { .. } | Step::StaticCast { .. } | Step::Harvest { .. } => {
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
        | Step::Extract { .. }
        | Step::ScoutSystem { .. }
        | Step::Backtrack { .. }
        | Step::GoHome { .. }
        | Step::CrecheExit {}
        | Step::WreckRound { .. }
        | Step::KiteDrill { .. }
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

/// Refuses a mission that no flight without the daemon ends, or that does not pass the strict lint.
pub(crate) fn vet(sm: &StackedMission) -> Result<()> {
    if sm.priority == 0 {
        bail!("mission \"{}\" uses priority 0; priority 0 is reserved for safety (use 1 or higher)", sm.id);
    }
    refuse_repeating(&sm.mission.steps).with_context(|| format!("stacked mission \"{}\"", sm.id))?;
    let report = lint_mission(&sm.mission, LintOptions { strict: true });
    let errors: Vec<String> = report
        .diagnostics
        .iter()
        .filter(|d| d.severity == Severity::Error)
        .map(|d| format!("{}: {}", d.code, d.message))
        .collect();
    if !errors.is_empty() {
        bail!("stacked mission \"{}\" (P{}) failed strict lint: {}", sm.id, sm.priority, errors.join("; "));
    }
    Ok(())
}

/// Checks the missions, and tells in which order the loop begins their steps, and which mission has to wait for another.
///
/// The most urgent mission that needs the ship has it until the last of its steps that does is done. The machines of the
/// others and the missions that never need the ship go on beside it. How long a job takes is not known here: it counts as
/// longer than everything that goes on beside it.
pub fn merge_mission_stack(
    missions: &[StackedMission],
) -> Result<(Vec<StackedMissionSummary>, Vec<MergedStep>, Vec<ResourceConflict>)> {
    if missions.is_empty() {
        bail!("mission stack is empty");
    }
    let mut ids = BTreeSet::new();
    for sm in missions {
        vet(sm)?;
        if !ids.insert(&sm.id) {
            bail!("two missions of the stack are named \"{}\"; each needs a name of its own", sm.id);
        }
    }
    let mut ordered: Vec<&StackedMission> = missions.iter().collect();
    ordered.sort_by_key(|sm| sm.priority);

    let mut summaries = Vec::with_capacity(ordered.len());
    for sm in &ordered {
        summaries.push(StackedMissionSummary {
            id: sm.id.clone(),
            priority: sm.priority,
            mission_sha256: mission_sha256(&sm.mission)?,
            name: sm.mission.name.clone(),
            source: sm.source.clone(),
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
                detail: json!({"action": step.kind()}),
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

/// Renders an offline plain-English preview of a stacked mission schedule, showing priority order,
/// P0 safety precedence, combined scopes, resource conflicts, and the merged step sequence.
pub fn explain_stack(missions: &[StackedMission], routine_scopes: &[String]) -> Result<String> {
    let (summaries, merged, conflicts) = merge_mission_stack(missions)?;
    let mut all_scopes = BTreeSet::new();
    let mut all_actions = BTreeSet::new();
    for sm in missions {
        let (s, a) = derive_mission_permissions(&sm.mission.steps);
        all_scopes.extend(s);
        all_actions.extend(a);
    }

    let mut out = String::new();
    out.push_str("Stacked Mission Schedule (P0 Safety always preempts all missions)\n");
    out.push_str("Active missions:\n");
    for s in &summaries {
        out.push_str(&format!(
            "  P{} \"{}\" ({} step(s), sha256 {})\n",
            s.priority,
            s.id,
            s.step_count,
            &s.mission_sha256[..12]
        ));
    }
    let scopes_list: Vec<&str> = all_scopes.iter().map(String::as_str).collect();
    let actions_list: Vec<&str> = all_actions.iter().map(String::as_str).collect();
    out.push_str(&format!("Combined scopes: {}\n", scopes_list.join(", ")));
    out.push_str(&format!("Combined actions: {}\n", actions_list.join(", ")));

    let routine: BTreeSet<&str> = routine_scopes.iter().map(String::as_str).collect();
    let elevated: Vec<&str> = all_scopes
        .iter()
        .map(String::as_str)
        .filter(|s| !routine.contains(s))
        .collect();
    if !elevated.is_empty() {
        out.push_str(&format!(
            "ATTENTION - elevated scopes above routine baseline: {}\n",
            elevated.join(", ")
        ));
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
        let lane = match step.lane {
            StepLane::Foreground => "fg",
            StepLane::Background => "bg",
        };
        let res: Vec<String> = step.resources.iter().map(ResourceClaim::describe).collect();
        out.push_str(&format!(
            "  {}. [P{} {} | {}] {} (claims: {})\n",
            step.index + 1,
            step.priority,
            step.mission_id,
            lane,
            describe_step(&step.step),
            res.join(", ")
        ));
    }

    Ok(out)
}

/// Connects read-only to resolve every stacked mission against live space and the overlay in `options`, producing
/// a SHA-256-hashed `StackedPlan` showing the exact merged order and conflict resolutions.
pub async fn build_stack_plan(
    client: &mut impl GhostClient,
    missions: &[StackedMission],
    options: &RunOptions,
) -> Result<StackedPlan> {
    let (summaries, mut merged, conflicts) = merge_mission_stack(missions)?;
    let snap = look_before("stack plan", client, options).await?;

    for sm in missions {
        check_requirements(client, &sm.mission, &snap)
            .await
            .with_context(|| format!("checking requirements for P{} \"{}\"", sm.priority, sm.id))?;
    }

    // Resolve live targets, modules, shade points, and certifier checks for every step.
    for item in &mut merged {
        let what = || format!("planning step {} of P{} \"{}\"", item.mission_step_index + 1, item.priority, item.mission_id);
        let planned = resolve_step_for_plan(client, item.index, &item.step, &snap, options).await.with_context(what)?;
        (item.step, item.destination, item.detail) = (planned.step, planned.destination, planned.detail);
    }

    let mut all_scopes = BTreeSet::new();
    let mut all_actions = BTreeSet::new();
    for sm in missions {
        let (s, a) = derive_mission_permissions(&sm.mission.steps);
        all_scopes.extend(s);
        all_actions.extend(a);
    }

    let now_s = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    let mut plan = StackedPlan {
        format: 1,
        plan_sha256: String::new(),
        missions: summaries,
        allowed_scopes: all_scopes.into_iter().collect(),
        allowed_actions: all_actions.into_iter().collect(),
        conflicts,
        planned_at_epoch_s: now_s,
        solar_system_id: snap.solar_system_id,
        ship_ball_id: snap.ship_ball_id,
        ship_position: snap.position,
        baseline_hull_damage: snap.hull_damage,
        overlay_sha256: options.overlay.sha256()?,
        steps: merged,
    };
    plan.plan_sha256 = plan.compute_hash()?;
    Ok(plan)
}

/// Looks at the ship before a stack is planned or flown, and refuses where the ship is in danger or the pilot's overlay
/// does not want it to fly.
async fn look_before(what: &str, client: &mut impl GhostClient, options: &RunOptions) -> Result<SafetySnapshot> {
    let snap = read_safety_snapshot(client, &options.limits).await?;
    if let SafetyVerdict::Refuse(reasons) = evaluate_preflight(&snap, &options.limits) {
        bail!("{what} refused by safety preflight: {}", reasons.join("; "));
    }
    let refusals = options.overlay.check_snapshot(&snap);
    if !refusals.is_empty() {
        bail!("{what} refused by local overlay: {}", refusals.join("; "));
    }
    Ok(snap)
}

/// Flies a `StackedPlan` once its hash and that of the local overlay are right, the ship is where it was, and its look
/// before the flight is safe. `connect` opens a connection for each order that goes to a machine beside a step.
///
/// The caller claims the writer lease and keeps it until the last mission is over.
pub async fn apply_stack_plan<C: GhostClient>(
    client: &mut impl GhostClient,
    connect: &impl AsyncFn() -> Result<C>,
    plan: &StackedPlan,
    options: &RunOptions,
) -> Result<StackRunReport> {
    plan.verify_hash()?;
    if options.overlay.sha256()? != plan.overlay_sha256 {
        bail!("local overlay changed since stacked plan was created; re-run `gmind stack plan` before applying");
    }

    let snap = look_before("stack apply", client, options).await?;
    if snap.solar_system_id != plan.solar_system_id {
        bail!(
            "ship changed solar system ({} -> {}) since stacked plan was created; re-run `gmind stack plan`",
            plan.solar_system_id,
            snap.solar_system_id
        );
    }
    if snap.ship_ball_id != plan.ship_ball_id {
        bail!("active ship changed since stacked plan was created; re-run `gmind stack plan`");
    }
    if let (Some(was), Some(now)) = (plan.ship_position, snap.position) {
        let drift = norm(sub(now, was));
        if drift > MAX_APPLY_DRIFT_M {
            bail!(
                "ship moved {drift:.0} m since stacked plan was created (limit {MAX_APPLY_DRIFT_M:.0} m); re-run `gmind stack plan`"
            );
        }
    }
    if snap.hull_damage > plan.baseline_hull_damage + 0.5 {
        bail!("hull damage increased since stacked plan was created; re-run `gmind stack plan`");
    }
    for item in &plan.steps {
        if let Some(dest) = item.destination
            && let Some(reason) = options.overlay.check_destination(snap.solar_system_id, dest)
        {
            bail!("stack apply refused at merged step {}: {reason}", item.index);
        }
    }

    let goals = plan.missions.iter().filter_map(|mission| {
        let own = plan.steps.iter().filter(|item| item.mission_id == mission.id);
        let steps: Vec<_> = own.map(|item| MissionStep::new(item.step.clone())).collect();
        mission_to_active_goal(&mission.id, mission.priority, &mission.mission_sha256, &steps)
    });
    fly_stack(client, connect, snap, plan.missions.clone(), goals.collect(), StackWatch::default(), options).await
}

/// Flies the missions that a `stack.toml` lists until none is left. A mission that joins the file meanwhile is flown too,
/// if it passes the strict lint, and one that leaves it ends. `connect` opens a connection for each order that goes to a
/// machine beside a step.
///
/// The caller claims the writer lease and keeps it until the last mission is over.
pub async fn run_stack_watched<C: GhostClient>(
    client: &mut impl GhostClient,
    connect: &impl AsyncFn() -> Result<C>,
    stack_path: &Path,
    options: &RunOptions,
) -> Result<StackRunReport> {
    let listed = load_stacked_missions_from_file(stack_path)?;
    let (missions, _, _) = merge_mission_stack(&listed)?;
    let snap = look_before("stack run", client, options).await?;
    let mut goals = Vec::new();
    for mission in &missions {
        let Some(sm) = listed.iter().find(|sm| sm.id == mission.id) else { continue };
        check_requirements(client, &sm.mission, &snap)
            .await
            .with_context(|| format!("checking requirements for P{} \"{}\"", sm.priority, sm.id))?;
        goals.extend(mission_to_active_goal(&sm.id, sm.priority, &mission.mission_sha256, &sm.mission.steps));
    }
    let mut stack = StackWatch::new(stack_path.to_owned());
    stack.vet = Some(vet);
    fly_stack(client, connect, snap, missions, goals, stack, options).await
}

async fn fly_stack<C: GhostClient>(
    client: &mut impl GhostClient,
    connect: &impl AsyncFn() -> Result<C>,
    preflight: SafetySnapshot,
    missions: Vec<StackedMissionSummary>,
    goals: Vec<ActiveGoal>,
    stack: StackWatch,
    options: &RunOptions,
) -> Result<StackRunReport> {
    let flown = fly(client, connect, goals, stack, options).await?;
    let named = |(mission, done): (String, StepOutcome)| StepOutcome { step: format!("[{mission}] {}", done.step), ..done };
    Ok(StackRunReport {
        preflight,
        missions,
        steps: flown.steps.into_iter().map(named).collect(),
        failed: flown.failed.into_iter().map(|(mission, why)| format!("[{mission}] {why}")).collect(),
        escapes: flown.escapes,
        hot_reloads: flown.reloads,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mission::parse_mission_doc_str;

    /// Missions that are as urgent as they stand in the list, each with its steps in JSON.
    fn stack(missions: &[(&str, &[&str])]) -> Vec<StackedMission> {
        let stacked = |(priority, (id, steps)): (u32, &(&str, &[&str]))| StackedMission {
            id: (*id).into(),
            priority,
            source: None,
            mission: parse_mission_doc_str(&format!("[{}]", steps.join(", "))).unwrap(),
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
    const WAIT: &str = r#"{"do": "wait", "seconds": 30}"#;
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

        let error = |missions: &[StackedMission]| format!("{:#}", merge_mission_stack(missions).unwrap_err());
        let repeats = r#"{"do": "wreck_round", "repeat": true}"#;
        assert!(error(&stack(&[("a", &[repeats])])).contains("only the daemon does"));
        let raw_call = r#"{"do": "call", "command": "stop"}"#;
        assert!(error(&stack(&[("a", &[raw_call])])).contains("failed strict lint"));
        assert!(error(&stack(&[("a", &[WAIT]), ("a", &[FLY])])).contains("two missions of the stack are named \"a\""));
        let mut for_safety = stack(&[("a", &[WAIT])]);
        for_safety[0].priority = 0;
        assert!(error(&for_safety).contains("reserved for safety"));
        assert!(error(&[]).contains("empty"));
    }
}

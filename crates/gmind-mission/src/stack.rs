//! Priority-ordered multi-mission stacking with resource arbitration and plan/apply.
//!
//! Allows several missions to be active simultaneously with explicit priorities (`P1` beats `P2`,
//! `P0` is reserved for safety and always preempts everything). Asynchronous onboard work (such as
//! `craft` starting a printer job and later collecting it, `finish_orders`, `recharge`, `use`, and
//! `refuel`) is interleaved beside or between foreground hull steps (`travel`, `shade`, `harvest`,
//! `cast`, `jump`) without editing or restarting the foreground mission.
//!
//! Contested resources (`WriterLease`, `Hull`, `Machine`, `Material`, `Capacitor`) are arbitrated
//! strictly by priority, and `build_stack_plan` / `explain_stack` show the exact merged execution
//! order and conflict resolutions before anything moves.

use crate::arbiter::{ActiveGoal, ArbiterState, mission_to_active_goal};
use crate::daemon::read_daemon_status;
use crate::exec::craft::start_job;
use crate::exec::fit::fit_collected;
use crate::lint::{LintOptions, Severity, lint_mission};
use crate::mission::{Mission, derive_mission_permissions, mission_sha256, parse_mission_doc_file};
use crate::overlay::LocalOverlay;
use crate::plan::{MAX_APPLY_DRIFT_M, check_requirements, resolve_step_for_plan};
use crate::resolve::{norm, resolve_module, sub};
use crate::exec::craft::{is_no_active_job_error, module_job_state};
use crate::exec::escape::{check_stop_or_combat_signal, execute_step_with_guard_resume, handle_inflight_abort};
use crate::runner::{RunOptions, StepOutcome};
use crate::safety::{
    SafetySnapshot, SafetyVerdict, evaluate_inflight, evaluate_preflight, read_safety_snapshot,
};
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

/// Whether a scheduled action drives the hull (foreground) or runs onboard/asynchronously.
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

/// Concrete action emitted into a merged multi-mission schedule.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum ScheduledAction {
    /// Execute a full mission step (foreground navigation/harvest or quick background step).
    Step { step: Step },
    /// Start an asynchronous onboard `craft` job (`start_job`) without blocking on completion.
    CraftStart {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        module: Option<ModuleTarget>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        module_id: Option<u64>,
        recipe_id: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        runs: Option<u64>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        keep: Vec<String>,
        #[serde(default)]
        fit: bool,
        machine_key: String,
    },
    /// Collect a previously started asynchronous `craft` job (`collect_output`) once ready.
    CraftCollect {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        module: Option<ModuleTarget>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        module_id: Option<u64>,
        recipe_id: u64,
        #[serde(default)]
        fit: bool,
        machine_key: String,
    },
}

impl ScheduledAction {
    pub fn label(&self) -> String {
        match self {
            ScheduledAction::Step { step } => step.kind().to_owned(),
            ScheduledAction::CraftStart { recipe_id, .. } => format!("craft_start(recipe={recipe_id})"),
            ScheduledAction::CraftCollect { recipe_id, .. } => {
                format!("craft_collect(recipe={recipe_id})")
            }
        }
    }
}

/// One step in the merged priority schedule.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MergedStep {
    pub index: usize,
    pub mission_id: String,
    pub priority: u32,
    pub mission_step_index: usize,
    pub lane: StepLane,
    pub resources: Vec<ResourceClaim>,
    pub action: ScheduledAction,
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

/// Execution report returned by `apply_stack_plan`.
#[derive(Debug, Clone, Serialize)]
pub struct StackRunReport {
    pub preflight: SafetySnapshot,
    pub missions: Vec<StackedMissionSummary>,
    pub steps: Vec<StepOutcome>,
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

/// Classifies a single `Step` into its execution lane and claimed resources.
pub fn step_lane_and_resources(step: &Step) -> (StepLane, Vec<ResourceClaim>) {
    let mut claims = vec![ResourceClaim::WriterLease];
    let lane = match step {
        Step::Craft {
            module,
            module_id,
            recipe_id,
            ..
        } => {
            claims.push(ResourceClaim::Machine(canonical_machine_key(
                module.as_ref(),
                *module_id,
            )));
            claims.push(ResourceClaim::Material(format!("recipe:{recipe_id}")));
            StepLane::Background
        }
        Step::FinishOrders { .. } => {
            claims.push(ResourceClaim::Machine("all_printers".into()));
            StepLane::Background
        }
        Step::Recharge { .. } => {
            claims.push(ResourceClaim::Capacitor);
            StepLane::Background
        }
        Step::Use { item_type } => {
            claims.push(ResourceClaim::Material(format!(
                "item:{}",
                item_type.to_ascii_lowercase()
            )));
            StepLane::Background
        }
        Step::Refuel { fuel_type, .. } => {
            let label = fuel_type
                .as_deref()
                .unwrap_or("fuel")
                .to_ascii_lowercase();
            claims.push(ResourceClaim::Material(format!("fuel:{label}")));
            StepLane::Background
        }
        Step::Install { module_type }
        | Step::InstallExterior { module_type, .. }
        | Step::Uninstall { module_type } => {
            claims.push(ResourceClaim::Material(format!(
                "module:{}",
                module_type.to_ascii_lowercase()
            )));
            StepLane::Background
        }
        Step::SetModuleOnline { module, .. } => {
            claims.push(ResourceClaim::Machine(module.describe().to_ascii_lowercase()));
            StepLane::Background
        }
        Step::SetAssemblyPower { target, .. } => {
            claims.push(ResourceClaim::Machine(target.describe().to_ascii_lowercase()));
            StepLane::Background
        }
        Step::SetAssemblyModuleOnline { target, module, .. } => {
            claims.push(ResourceClaim::Machine(format!(
                "{}:{}",
                target.describe().to_ascii_lowercase(),
                module.describe().to_ascii_lowercase()
            )));
            StepLane::Background
        }
        Step::Wait { .. } => StepLane::Foreground,
        Step::Cast { .. } | Step::LaidCast { .. } | Step::StaticCast { .. } | Step::Harvest { .. } => {
            claims.push(ResourceClaim::Hull);
            claims.push(ResourceClaim::Capacitor);
            StepLane::Foreground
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
        | Step::Call { .. } => {
            claims.push(ResourceClaim::Hull);
            StepLane::Foreground
        }
    };
    (lane, claims)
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

/// Validates and merges multiple prioritized missions into one deterministic execution schedule
/// plus a list of resolved resource conflicts.
///
/// Safety (`P0`) always sits above `P1`. Lower priority numbers win (`P1` beats `P2`).
/// Asynchronous `craft` steps split into non-blocking `CraftStart` (kicked off ahead of foreground
/// travel/harvest/wait legs when their machine and material are uncontested by higher priority)
/// and `CraftCollect` (collected opportunistically during foreground flights/waits or explicitly
/// once the foreground leg finishes).
pub fn merge_mission_stack(
    missions: &[StackedMission],
) -> Result<(Vec<StackedMissionSummary>, Vec<MergedStep>, Vec<ResourceConflict>)> {
    if missions.is_empty() {
        bail!("mission stack is empty");
    }

    let mut ordered: Vec<(usize, &StackedMission)> = missions.iter().enumerate().collect();
    for (_, sm) in &ordered {
        if sm.priority == 0 {
            bail!(
                "mission \"{}\" uses priority 0; priority 0 is reserved for safety (use 1 or higher)",
                sm.id
            );
        }
        refuse_repeating(&sm.mission.steps).with_context(|| format!("stacked mission \"{}\"", sm.id))?;
        let report = lint_mission(&sm.mission, LintOptions { strict: true });
        if report.has_errors() {
            let errs: Vec<String> = report
                .diagnostics
                .iter()
                .filter(|d| d.severity == Severity::Error)
                .map(|d| format!("{}: {}", d.code, d.message))
                .collect();
            bail!(
                "stacked mission \"{}\" (P{}) failed strict lint: {}",
                sm.id,
                sm.priority,
                errs.join("; ")
            );
        }
    }

    // Strict priority order (P1 before P2); stable tie-break by input order.
    ordered.sort_by_key(|(orig_idx, sm)| (sm.priority, *orig_idx));

    let mut summaries = Vec::with_capacity(ordered.len());
    for (_, sm) in &ordered {
        summaries.push(StackedMissionSummary {
            id: sm.id.clone(),
            priority: sm.priority,
            mission_sha256: mission_sha256(&sm.mission)?,
            name: sm.mission.name.clone(),
            source: sm.source.clone(),
            step_count: sm.mission.steps.len(),
        });
    }

    // Collect every resource claimed by each mission to record explicit priority arbitration.
    let mut first_claimant: BTreeMap<ResourceClaim, (String, u32)> = BTreeMap::new();
    let mut conflicts: Vec<ResourceConflict> = Vec::new();
    let mut seen_conflicts: BTreeSet<(String, String, String)> = BTreeSet::new();

    for (_, sm) in &ordered {
        let mut mission_claims = BTreeSet::new();
        for ms in &sm.mission.steps {
            let (_, claims) = step_lane_and_resources(&ms.step);
            for c in claims {
                if !matches!(c, ResourceClaim::WriterLease) {
                    mission_claims.insert(c);
                }
            }
        }
        for claim in mission_claims {
            if let Some((win_id, win_prio)) = first_claimant.get(&claim) {
                if win_id != &sm.id {
                    let key = (claim.describe(), win_id.clone(), sm.id.clone());
                    if seen_conflicts.insert(key) {
                        conflicts.push(ResourceConflict {
                            resource: claim.describe(),
                            winner_mission: win_id.clone(),
                            winner_priority: *win_prio,
                            deferred_mission: sm.id.clone(),
                            deferred_priority: sm.priority,
                            resolution: format!(
                                "P{} \"{}\" claims {} ahead of P{} \"{}\"",
                                win_prio,
                                win_id,
                                claim.describe(),
                                sm.priority,
                                sm.id
                            ),
                        });
                    }
                }
            } else {
                first_claimant.insert(claim, (sm.id.clone(), sm.priority));
            }
        }
    }

    // Build per-mission expanded action queues (splitting `Step::Craft` into `CraftStart` +
    // `CraftCollect` so printers start before foreground travel and collect once ready).
    #[derive(Clone)]
    struct PendingOp {
        mission_id: String,
        priority: u32,
        mission_step_index: usize,
        lane: StepLane,
        resources: Vec<ResourceClaim>,
        action: ScheduledAction,
    }

    let mut queues: Vec<Vec<PendingOp>> = Vec::with_capacity(ordered.len());
    for (_, sm) in &ordered {
        let mut q = Vec::new();
        for (s_idx, ms) in sm.mission.steps.iter().enumerate() {
            let (lane, resources) = step_lane_and_resources(&ms.step);
            if let Step::Craft {
                module,
                module_id,
                recipe_id,
                runs,
                keep,
                fit,
            } = &ms.step
            {
                let machine_key = canonical_machine_key(module.as_ref(), *module_id);
                q.push(PendingOp {
                    mission_id: sm.id.clone(),
                    priority: sm.priority,
                    mission_step_index: s_idx,
                    lane: StepLane::Background,
                    resources: resources.clone(),
                    action: ScheduledAction::CraftStart {
                        module: module.clone(),
                        module_id: *module_id,
                        recipe_id: *recipe_id,
                        runs: *runs,
                        keep: keep.clone(),
                        fit: *fit,
                        machine_key: machine_key.clone(),
                    },
                });
                q.push(PendingOp {
                    mission_id: sm.id.clone(),
                    priority: sm.priority,
                    mission_step_index: s_idx,
                    lane: StepLane::Background,
                    resources,
                    action: ScheduledAction::CraftCollect {
                        module: module.clone(),
                        module_id: *module_id,
                        recipe_id: *recipe_id,
                        fit: *fit,
                        machine_key,
                    },
                });
            } else {
                q.push(PendingOp {
                    mission_id: sm.id.clone(),
                    priority: sm.priority,
                    mission_step_index: s_idx,
                    lane,
                    resources,
                    action: ScheduledAction::Step {
                        step: ms.step.clone(),
                    },
                });
            }
        }
        queues.push(q);
    }

    // Track cursor per queue and currently busy machines (started via `CraftStart`, awaiting
    // `CraftCollect`).
    let mut cursors = vec![0usize; queues.len()];
    let mut busy_machines: BTreeSet<String> = BTreeSet::new();
    let mut merged: Vec<MergedStep> = Vec::new();

    let push_op = |merged: &mut Vec<MergedStep>, op: PendingOp| {
        let idx = merged.len();
        let detail = match &op.action {
            ScheduledAction::CraftStart {
                machine_key,
                recipe_id,
                runs,
                ..
            } => json!({
                "op": "craft_start",
                "machine": machine_key,
                "recipe_id": recipe_id,
                "runs": runs,
                "note": "starts printer asynchronously so foreground travel runs in parallel",
            }),
            ScheduledAction::CraftCollect {
                machine_key,
                recipe_id,
                fit,
                ..
            } => json!({
                "op": "craft_collect",
                "machine": machine_key,
                "recipe_id": recipe_id,
                "fit": fit,
                "note": "collects finished printer output (or skips if already collected during flight/wait)",
            }),
            ScheduledAction::Step { step } => json!({"action": step.kind()}),
        };
        merged.push(MergedStep {
            index: idx,
            mission_id: op.mission_id,
            priority: op.priority,
            mission_step_index: op.mission_step_index,
            lane: op.lane,
            resources: op.resources,
            action: op.action,
            destination: None,
            detail,
        });
    };

    // Helper: check whether any higher-priority mission (index < m_idx) still has an unexecuted
    // op claiming any conflicting non-lease resource (machine or material).
    let blocked_by_higher = |m_idx: usize, op: &PendingOp, queues: &[Vec<PendingOp>], cursors: &[usize]| -> bool {
        for higher in 0..m_idx {
            for rem in &queues[higher][cursors[higher]..] {
                for want in &op.resources {
                    if matches!(
                        want,
                        ResourceClaim::Machine(_) | ResourceClaim::Material(_) | ResourceClaim::Capacitor
                    ) && rem.resources.contains(want)
                    {
                        return true;
                    }
                }
            }
        }
        false
    };

    loop {
        // 1. Kick off any eligible non-blocking `CraftStart` whose machine is idle and not
        //    contested by an uncompleted higher-priority op. Doing this BEFORE the next foreground
        //    step ensures background printers are running while the foreground mission travels.
        let mut started_any = false;
        for m_idx in 0..queues.len() {
            if cursors[m_idx] >= queues[m_idx].len() {
                continue;
            }
            let op = &queues[m_idx][cursors[m_idx]];
            if let ScheduledAction::CraftStart { ref machine_key, .. } = op.action
                && !busy_machines.contains(machine_key)
                && !blocked_by_higher(m_idx, op, &queues, &cursors)
            {
                busy_machines.insert(machine_key.clone());
                let taken = op.clone();
                cursors[m_idx] += 1;
                push_op(&mut merged, taken);
                started_any = true;
            }
        }
        if started_any {
            continue;
        }

        // 2. Advance the highest-priority mission that has a non-CraftCollect step ready (foreground
        //    navigation/harvest/wait or quick background step), so foreground travel overlaps with
        //    busy background printers.
        let mut advanced = false;
        for m_idx in 0..queues.len() {
            if cursors[m_idx] >= queues[m_idx].len() {
                continue;
            }
            let op = &queues[m_idx][cursors[m_idx]];
            if matches!(
                op.action,
                ScheduledAction::CraftCollect { .. } | ScheduledAction::CraftStart { .. }
            ) {
                continue;
            }
            if blocked_by_higher(m_idx, op, &queues, &cursors) {
                continue;
            }
            let taken = op.clone();
            cursors[m_idx] += 1;
            push_op(&mut merged, taken);
            advanced = true;
            break;
        }
        if advanced {
            continue;
        }

        // 3. No more foreground steps are ready ahead of pending collections: collect the highest
        //    priority pending `CraftCollect` (freeing its machine so any lower-priority mission
        //    waiting on that machine can immediately start next!).
        let mut collected = false;
        for m_idx in 0..queues.len() {
            if cursors[m_idx] >= queues[m_idx].len() {
                continue;
            }
            let op = &queues[m_idx][cursors[m_idx]];
            if let ScheduledAction::CraftCollect { ref machine_key, .. } = op.action {
                busy_machines.remove(machine_key);
                let taken = op.clone();
                cursors[m_idx] += 1;
                push_op(&mut merged, taken);
                collected = true;
                break;
            }
        }
        if collected {
            continue;
        }

        // 4. Fallback: drain any remaining operation in strict priority order (e.g. a deferred
        //    CraftStart whose machine is now idle).
        let mut drained = false;
        for m_idx in 0..queues.len() {
            if cursors[m_idx] >= queues[m_idx].len() {
                continue;
            }
            let taken = queues[m_idx][cursors[m_idx]].clone();
            if let ScheduledAction::CraftStart { ref machine_key, .. } = taken.action {
                busy_machines.insert(machine_key.clone());
            } else if let ScheduledAction::CraftCollect { ref machine_key, .. } = taken.action {
                busy_machines.remove(machine_key);
            }
            cursors[m_idx] += 1;
            push_op(&mut merged, taken);
            drained = true;
            break;
        }
        if !drained {
            break;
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
            step.action.label(),
            res.join(", ")
        ));
    }

    Ok(out)
}

/// Connects read-only to resolve every stacked mission against live space and `overlay`, producing
/// a SHA-256-hashed `StackedPlan` showing the exact merged order and conflict resolutions.
pub async fn build_stack_plan(
    client: &mut impl GhostClient,
    missions: &[StackedMission],
    overlay: &LocalOverlay,
    options: &RunOptions,
) -> Result<StackedPlan> {
    let (summaries, mut merged, conflicts) = merge_mission_stack(missions)?;
    let limits = overlay.tighten_limits(options.limits.clone());
    let snap = read_safety_snapshot(client, &limits).await?;

    if let SafetyVerdict::Refuse(reasons) = evaluate_preflight(&snap, &limits) {
        bail!("stack plan refused by safety preflight: {}", reasons.join("; "));
    }
    let overlay_refusals = overlay.check_snapshot(&snap);
    if !overlay_refusals.is_empty() {
        bail!(
            "stack plan refused by local overlay: {}",
            overlay_refusals.join("; ")
        );
    }

    for sm in missions {
        check_requirements(client, &sm.mission, &snap)
            .await
            .with_context(|| format!("checking requirements for P{} \"{}\"", sm.priority, sm.id))?;
    }

    // Resolve live targets, modules, shade points, and certifier checks for every merged op.
    for item in &mut merged {
        match &item.action {
            ScheduledAction::Step { step } => {
                let planned =
                    resolve_step_for_plan(client, item.index, step, &snap, overlay, &limits)
                        .await
                        .with_context(|| {
                            format!(
                                "planning merged step {} (P{} \"{}\")",
                                item.index, item.priority, item.mission_id
                            )
                        })?;
                item.action = ScheduledAction::Step { step: planned.step };
                item.destination = planned.destination;
                item.detail = planned.detail;
            }
            ScheduledAction::CraftStart {
                module,
                module_id,
                recipe_id,
                runs,
                keep,
                fit,
                machine_key,
            } => {
                let target = module
                    .clone()
                    .or_else(|| module_id.map(ModuleTarget::ById))
                    .with_context(|| {
                        format!(
                            "P{} \"{}\" craft_start missing module",
                            item.priority, item.mission_id
                        )
                    })?;
                let resolved = resolve_module(client, &target).await?;
                item.detail = json!({
                    "op": "craft_start",
                    "machine": machine_key,
                    "module": resolved.type_name,
                    "module_id": resolved.module_id,
                    "recipe_id": recipe_id,
                    "runs": runs,
                    "keep": keep,
                    "fit": fit,
                });
            }
            ScheduledAction::CraftCollect {
                module,
                module_id,
                recipe_id,
                fit,
                machine_key,
            } => {
                let target = module
                    .clone()
                    .or_else(|| module_id.map(ModuleTarget::ById))
                    .with_context(|| {
                        format!(
                            "P{} \"{}\" craft_collect missing module",
                            item.priority, item.mission_id
                        )
                    })?;
                let resolved = resolve_module(client, &target).await?;
                item.detail = json!({
                    "op": "craft_collect",
                    "machine": machine_key,
                    "module": resolved.type_name,
                    "module_id": resolved.module_id,
                    "recipe_id": recipe_id,
                    "fit": fit,
                });
            }
        }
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
        overlay_sha256: overlay.sha256()?,
        steps: merged,
    };
    plan.plan_sha256 = plan.compute_hash()?;
    Ok(plan)
}

#[derive(Debug, Clone)]
struct ActiveCraftJob {
    machine_key: String,
    mission_id: String,
    priority: u32,
    module_id: Value,
    module_name: String,
    recipe_id: u64,
    fit: bool,
    collected: bool,
}

/// Executes a previously generated `StackedPlan` after verifying its SHA-256 hash, local overlay
/// hash, ship drift, and safety preflight.
///
/// Async `CraftStart` slots kick off onboard printers without blocking foreground navigation, and
/// ready printer jobs are opportunistically collected in priority order after foreground steps or
/// explicitly at their `CraftCollect` slot. P0 safety always preempts every mission.
pub async fn apply_stack_plan(
    client: &mut impl GhostClient,
    plan: &StackedPlan,
    overlay: &LocalOverlay,
    options: &RunOptions,
) -> Result<StackRunReport> {
    plan.verify_hash()?;

    let current_overlay_hash = overlay.sha256()?;
    if current_overlay_hash != plan.overlay_sha256 {
        bail!(
            "local overlay changed since stacked plan was created; re-run `gmind stack plan` before applying"
        );
    }

    let limits = overlay.tighten_limits(options.limits.clone());
    let snap = read_safety_snapshot(client, &limits).await?;

    if let SafetyVerdict::Refuse(reasons) = evaluate_preflight(&snap, &limits) {
        bail!("stack apply refused by safety preflight: {}", reasons.join("; "));
    }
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
                "ship moved {:.0} m since stacked plan was created (limit {:.0} m); re-run `gmind stack plan`",
                drift,
                MAX_APPLY_DRIFT_M
            );
        }
    }
    if snap.hull_damage > plan.baseline_hull_damage + 0.5 {
        bail!("hull damage increased since stacked plan was created; re-run `gmind stack plan`");
    }

    let overlay_refusals = overlay.check_snapshot(&snap);
    if !overlay_refusals.is_empty() {
        bail!(
            "stack apply refused by local overlay: {}",
            overlay_refusals.join("; ")
        );
    }
    for item in &plan.steps {
        if let Some(dest) = item.destination
            && let Some(reason) = overlay.check_destination(snap.solar_system_id, dest)
        {
            bail!("stack apply refused at merged step {}: {reason}", item.index);
        }
    }

    let mut exec_opts = options.clone();
    exec_opts.dry_run = false;
    exec_opts.limits = limits;
    exec_opts.avoid_zones = overlay.avoid_zones.clone();

    let mut baseline_hull_damage = snap.hull_damage;
    let mut active_jobs: Vec<ActiveCraftJob> = Vec::new();
    let mut outcomes = Vec::with_capacity(plan.steps.len());

    for item in &plan.steps {
        // Before every merged step, opportunistically collect any ready background jobs in strict
        // priority order so finished batches never sit idle.
        poll_and_collect_ready_jobs(client, &mut active_jobs).await;

        let outcome = match &item.action {
            ScheduledAction::Step { step } => {
                let mut res = execute_step_with_guard_resume(
                    client,
                    item.index,
                    step,
                    &mut baseline_hull_damage,
                    &exec_opts,
                )
                .await?;
                res.step = format!("[P{} {}] {}", item.priority, item.mission_id, res.step);
                res
            }
            ScheduledAction::CraftStart {
                module,
                module_id,
                recipe_id,
                runs,
                keep,
                fit,
                machine_key,
            } => {
                let cur = read_safety_snapshot(client, &exec_opts.limits).await?;
                if let SafetyVerdict::Refuse(reasons) =
                    evaluate_inflight(&cur, baseline_hull_damage, &exec_opts.limits)
                {
                    return Err(handle_inflight_abort(
                        client,
                        &cur,
                        "aborted before craft_start for safety",
                        &reasons,
                        &exec_opts,
                    )
                    .await);
                }
                let target = module
                    .clone()
                    .or_else(|| module_id.map(ModuleTarget::ById))
                    .context("craft_start missing module")?;
                let resolved = resolve_module(client, &target).await?;
                let ind = client.call("list_industry", json!({})).await?;
                if let Some(state) = module_job_state(&ind, &resolved.module_id)
                    && state == "ready"
                {
                    let _ = client
                        .call("collect_output", json!({"module_id": resolved.module_id}))
                        .await?;
                }
                start_job(client, &resolved.module_id, *recipe_id, *runs, keep).await?;
                active_jobs.push(ActiveCraftJob {
                    machine_key: machine_key.clone(),
                    mission_id: item.mission_id.clone(),
                    priority: item.priority,
                    module_id: resolved.module_id.clone(),
                    module_name: resolved.type_name.clone(),
                    recipe_id: *recipe_id,
                    fit: *fit,
                    collected: false,
                });
                StepOutcome {
                    index: item.index,
                    step: format!("[P{} {}] craft_start", item.priority, item.mission_id),
                    status: "started".into(),
                    detail: json!({
                        "machine": machine_key,
                        "module": resolved.type_name,
                        "module_id": resolved.module_id,
                        "recipe_id": recipe_id,
                        "runs": runs,
                    }),
                }
            }
            ScheduledAction::CraftCollect {
                module,
                module_id,
                recipe_id,
                fit,
                machine_key,
            } => {
                // Check if our active job was already collected opportunistically!
                if let Some(job) = active_jobs.iter().find(|j| {
                    j.machine_key == *machine_key
                        && j.mission_id == item.mission_id
                        && j.recipe_id == *recipe_id
                        && j.collected
                }) {
                    StepOutcome {
                        index: item.index,
                        step: format!("[P{} {}] craft_collect", item.priority, item.mission_id),
                        status: "already_collected".into(),
                        detail: json!({
                            "machine": machine_key,
                            "module": job.module_name,
                            "recipe_id": recipe_id,
                            "note": "collected opportunistically while foreground mission ran",
                        }),
                    }
                } else {
                    let target = module
                        .clone()
                        .or_else(|| module_id.map(ModuleTarget::ById))
                        .context("craft_collect missing module")?;
                    let resolved = resolve_module(client, &target).await?;
                    let collected = wait_and_collect_job(
                        client,
                        &resolved.module_id,
                        &resolved.type_name,
                        *recipe_id,
                        *fit,
                        baseline_hull_damage,
                        &exec_opts,
                    )
                    .await?;
                    for job in &mut active_jobs {
                        if job.machine_key == *machine_key
                            && job.mission_id == item.mission_id
                            && job.recipe_id == *recipe_id
                        {
                            job.collected = true;
                        }
                    }
                    StepOutcome {
                        index: item.index,
                        step: format!("[P{} {}] craft_collect", item.priority, item.mission_id),
                        status: "ok".into(),
                        detail: collected,
                    }
                }
            }
        };
        outcomes.push(outcome);
    }

    Ok(StackRunReport {
        preflight: snap,
        missions: plan.missions.clone(),
        steps: outcomes,
    })
}

async fn poll_and_collect_ready_jobs(
    client: &mut impl GhostClient,
    active_jobs: &mut [ActiveCraftJob],
) {
    if !active_jobs.iter().any(|j| !j.collected) {
        return;
    }
    let Ok(ind) = client.call("list_industry", json!({})).await else {
        return;
    };
    // Sort indices by strict priority so higher-priority jobs collect first.
    let mut order: Vec<usize> = (0..active_jobs.len())
        .filter(|&i| !active_jobs[i].collected)
        .collect();
    order.sort_by_key(|&i| active_jobs[i].priority);

    for idx in order {
        let job = &mut active_jobs[idx];
        if let Some(state) = module_job_state(&ind, &job.module_id)
            && matches!(state.as_str(), "ready" | "complete" | "done")
            && let Ok(collected) = client
                .call("collect_output", json!({"module_id": job.module_id}))
                .await
        {
            if job.fit {
                fit_collected(client, &collected).await;
            }
            job.collected = true;
        }
    }
}

async fn wait_and_collect_job(
    client: &mut impl GhostClient,
    module_id: &Value,
    module_name: &str,
    recipe_id: u64,
    fit: bool,
    baseline_hull_damage: f64,
    options: &RunOptions,
) -> Result<Value> {
    for _ in 0..options.max_flight_polls {
        if let Some((is_stop, reason)) = check_stop_or_combat_signal(options) {
            let _ = client.call("stop", json!({})).await;
            if is_stop {
                bail!("craft_collect stopped cleanly: {reason}");
            }
            let snap = read_safety_snapshot(client, &options.limits).await?;
            return Err(handle_inflight_abort(
                client,
                &snap,
                "aborted during craft_collect by Pipe 1 combat event",
                &[reason],
                options,
            )
            .await);
        }
        let snap = read_safety_snapshot(client, &options.limits).await?;
        if let SafetyVerdict::Refuse(reasons) =
            evaluate_inflight(&snap, baseline_hull_damage, &options.limits)
        {
            return Err(handle_inflight_abort(
                client,
                &snap,
                "aborted during craft_collect for safety",
                &reasons,
                options,
            )
            .await);
        }
        let ind = client.call("list_industry", json!({})).await?;
        match module_job_state(&ind, module_id).as_deref() {
            Some("ready") | Some("complete") | Some("done") => {
                let collected = match client
                    .call("collect_output", json!({"module_id": module_id}))
                    .await
                {
                    Ok(v) => v,
                    Err(err) if is_no_active_job_error(&err.to_string()) => {
                        json!({"skipped": true, "reason": err.to_string()})
                    }
                    Err(err) => return Err(err),
                };
                if fit {
                    fit_collected(client, &collected).await;
                }
                return Ok(json!({
                    "module": module_name,
                    "recipe_id": recipe_id,
                    "collected": collected,
                }));
            }
            Some("idle") | None => {
                return Ok(json!({
                    "module": module_name,
                    "recipe_id": recipe_id,
                    "state": "idle",
                }));
            }
            _ => {
                client
                    .wait_event(
                        &["industry_job_ready"],
                        options.poll_interval.min(std::time::Duration::from_secs(30)),
                    )
                    .await?;
            }
        }
    }
    bail!("craft job on {module_name} did not finish before timeout")
}

/// One live hot-reload event recorded while watching a `stack.toml` manifest during execution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct HotReloadEvent {
    pub kind: String,
    pub mission_id: String,
    pub priority: Option<u32>,
    pub detail: String,
}

/// Execution report returned by `run_stack_watched`.
#[derive(Debug, Clone, Serialize)]
pub struct WatchedStackReport {
    pub preflight: SafetySnapshot,
    pub hot_reloads: Vec<HotReloadEvent>,
    pub steps: Vec<StepOutcome>,
}

/// Runs a `stack.toml` manifest live while watching it between every step so newly added missions
/// (for example via `gmind stack add stack.toml --priority 2 missions/craft-salves.gmind`) join
/// the active queue without stopping the runner or releasing the writer lease.
///
/// Hot-added missions must still pass strict lint, `requires`, and `LocalOverlay` checks; invalid
/// additions are recorded in `hot_reloads` as `rejected` without disturbing running missions.
pub async fn run_stack_watched(
    client: &mut impl GhostClient,
    stack_path: &Path,
    overlay: &LocalOverlay,
    options: &RunOptions,
) -> Result<WatchedStackReport> {
    run_stack_watched_with_hook(client, stack_path, overlay, options, |_| {}).await
}

async fn run_stack_watched_with_hook<F>(
    client: &mut impl GhostClient,
    stack_path: &Path,
    overlay: &LocalOverlay,
    options: &RunOptions,
    mut after_step_hook: F,
) -> Result<WatchedStackReport>
where
    F: FnMut(usize),
{
    let initial = load_stacked_missions_from_file(stack_path)?;
    let limits = overlay.tighten_limits(options.limits.clone());
    let preflight = read_safety_snapshot(client, &limits).await?;

    if let SafetyVerdict::Refuse(reasons) = evaluate_preflight(&preflight, &limits) {
        bail!(
            "watched stack refused by safety preflight: {}",
            reasons.join("; ")
        );
    }
    let overlay_refusals = overlay.check_snapshot(&preflight);
    if !overlay_refusals.is_empty() {
        bail!(
            "watched stack refused by local overlay: {}",
            overlay_refusals.join("; ")
        );
    }

    let mut exec_opts = options.clone();
    exec_opts.dry_run = false;
    exec_opts.limits = limits;
    exec_opts.avoid_zones = overlay.avoid_zones.clone();

    let mut baseline_hull_damage = preflight.hull_damage;
    let mut known_keys: BTreeSet<(String, String)> = BTreeSet::new();
    let mut active_ids: BTreeSet<String> = BTreeSet::new();
    let mut pending: Vec<MergedStep> = Vec::new();
    let mut active_jobs: Vec<ActiveCraftJob> = Vec::new();
    let mut hot_reloads: Vec<HotReloadEvent> = Vec::new();
    let mut outcomes: Vec<StepOutcome> = Vec::new();

    // Seed initial schedule.
    let init_plan = build_stack_plan(client, &initial, overlay, &exec_opts).await?;
    for m in &init_plan.missions {
        known_keys.insert((m.id.clone(), m.mission_sha256.clone()));
        active_ids.insert(m.id.clone());
    }
    pending.extend(init_plan.steps);

    let mut last_raw = std::fs::read_to_string(stack_path).unwrap_or_default();
    let mut step_counter = 0usize;

    while !pending.is_empty() {
        // 0. Honor manual --stop or Pipe 1 combat signals immediately inside active stack runs.
        if let Some((is_stop, reason)) = check_stop_or_combat_signal(&exec_opts) {
            let _ = client.call("stop", json!({})).await;
            if is_stop {
                bail!("stack stopped cleanly: {reason}");
            }
            let snap = read_safety_snapshot(client, &exec_opts.limits).await?;
            return Err(handle_inflight_abort(
                client,
                &snap,
                "aborted during stack run by Pipe 1 combat event",
                &[reason],
                &exec_opts,
            )
            .await);
        }

        // 1. Check `stack.toml` for hot-added or removed missions before starting the next op.
        if let Ok(cur_raw) = std::fs::read_to_string(stack_path)
            && cur_raw != last_raw
        {
            last_raw = cur_raw;
            match load_stacked_missions_from_file(stack_path) {
                Ok(reloaded) => {
                    let current_ids: BTreeSet<String> =
                        reloaded.iter().map(|m| m.id.clone()).collect();
                    // Cancel unstarted steps of removed missions (keeping already-started craft
                    // collections safe so output is not orphaned).
                    let removed_ids: Vec<String> = active_ids
                        .difference(&current_ids)
                        .cloned()
                        .collect();
                    for rem_id in removed_ids {
                        let before = pending.len();
                        pending.retain(|s| {
                            s.mission_id != rem_id
                                || matches!(s.action, ScheduledAction::CraftCollect { .. })
                        });
                        active_ids.remove(&rem_id);
                        if pending.len() < before {
                            hot_reloads.push(HotReloadEvent {
                                kind: "removed".into(),
                                mission_id: rem_id,
                                priority: None,
                                detail: "cancelled unstarted steps from active queue".into(),
                            });
                        }
                    }

                    // Admit any newly added (or updated) missions after strict lint + overlay +
                    // live resolution.
                    let mut newly_added: Vec<StackedMission> = Vec::new();
                    for sm in reloaded {
                        let Ok(sha) = mission_sha256(&sm.mission) else {
                            continue;
                        };
                        let key = (sm.id.clone(), sha);
                        if known_keys.contains(&key) {
                            continue;
                        }
                        match build_stack_plan(client, std::slice::from_ref(&sm), overlay, &exec_opts)
                            .await
                        {
                            Ok(sub_plan) => {
                                known_keys.insert(key);
                                active_ids.insert(sm.id.clone());
                                hot_reloads.push(HotReloadEvent {
                                    kind: "added".into(),
                                    mission_id: sm.id.clone(),
                                    priority: Some(sm.priority),
                                    detail: format!(
                                        "admitted {} op(s) into live queue at P{}",
                                        sub_plan.steps.len(),
                                        sm.priority
                                    ),
                                });
                                pending.extend(sub_plan.steps);
                                newly_added.push(sm);
                            }
                            Err(err) => {
                                hot_reloads.push(HotReloadEvent {
                                    kind: "rejected".into(),
                                    mission_id: sm.id.clone(),
                                    priority: Some(sm.priority),
                                    detail: format!("{err:#}"),
                                });
                            }
                        }
                    }

                    // Re-order pending ops so newly admitted non-blocking CraftStart ops kick off
                    // ahead of remaining foreground work, and higher-priority missions lead.
                    if !newly_added.is_empty() {
                        reorder_pending_queue(&mut pending);
                    }
                }
                Err(err) => {
                    hot_reloads.push(HotReloadEvent {
                        kind: "rejected".into(),
                        mission_id: "<stack.toml>".into(),
                        priority: None,
                        detail: format!("failed to parse updated stack file: {err:#}"),
                    });
                }
            }
        }

        if pending.is_empty() {
            break;
        }

        // 2. Opportunistically collect any ready background craft jobs in priority order.
        poll_and_collect_ready_jobs(client, &mut active_jobs).await;

        let item = pending.remove(0);
        let outcome = execute_merged_step(
            client,
            step_counter,
            &item,
            &mut baseline_hull_damage,
            &exec_opts,
            &mut active_jobs,
        )
        .await?;
        outcomes.push(outcome);
        after_step_hook(step_counter);
        step_counter += 1;
    }

    Ok(WatchedStackReport {
        preflight,
        hot_reloads,
        steps: outcomes,
    })
}

fn reorder_pending_queue(pending: &mut [MergedStep]) {
    // Stable priority key:
    // 0: non-blocking CraftStart (by priority)
    // 1: regular foreground / quick steps (by priority)
    // 2: CraftCollect (by priority)
    pending.sort_by_key(|step| {
        let phase = match step.action {
            ScheduledAction::CraftStart { .. } => 0u8,
            ScheduledAction::Step { .. } => 1u8,
            ScheduledAction::CraftCollect { .. } => 2u8,
        };
        (phase, step.priority)
    });
}

async fn execute_merged_step(
    client: &mut impl GhostClient,
    out_index: usize,
    item: &MergedStep,
    baseline_hull_damage: &mut f64,
    exec_opts: &RunOptions,
    active_jobs: &mut Vec<ActiveCraftJob>,
) -> Result<StepOutcome> {
    match &item.action {
        ScheduledAction::Step { step } => {
            let mut res = execute_step_with_guard_resume(
                client,
                out_index,
                step,
                baseline_hull_damage,
                exec_opts,
            )
            .await?;
            res.step = format!("[P{} {}] {}", item.priority, item.mission_id, res.step);
            Ok(res)
        }
        ScheduledAction::CraftStart {
            module,
            module_id,
            recipe_id,
            runs,
            keep,
            fit,
            machine_key,
        } => {
            let cur = read_safety_snapshot(client, &exec_opts.limits).await?;
            if let SafetyVerdict::Refuse(reasons) =
                evaluate_inflight(&cur, *baseline_hull_damage, &exec_opts.limits)
            {
                return Err(handle_inflight_abort(
                    client,
                    &cur,
                    "aborted before craft_start for safety",
                    &reasons,
                    exec_opts,
                )
                .await);
            }
            let target = module
                .clone()
                .or_else(|| module_id.map(ModuleTarget::ById))
                .context("craft_start missing module")?;
            let resolved = resolve_module(client, &target).await?;
            let ind = client.call("list_industry", json!({})).await?;
            if let Some(state) = module_job_state(&ind, &resolved.module_id)
                && state == "ready"
            {
                let _ = client
                    .call("collect_output", json!({"module_id": resolved.module_id}))
                    .await?;
            }
            start_job(client, &resolved.module_id, *recipe_id, *runs, keep).await?;
            active_jobs.push(ActiveCraftJob {
                machine_key: machine_key.clone(),
                mission_id: item.mission_id.clone(),
                priority: item.priority,
                module_id: resolved.module_id.clone(),
                module_name: resolved.type_name.clone(),
                recipe_id: *recipe_id,
                fit: *fit,
                collected: false,
            });
            Ok(StepOutcome {
                index: out_index,
                step: format!("[P{} {}] craft_start", item.priority, item.mission_id),
                status: "started".into(),
                detail: json!({
                    "machine": machine_key,
                    "module": resolved.type_name,
                    "module_id": resolved.module_id,
                    "recipe_id": recipe_id,
                    "runs": runs,
                }),
            })
        }
        ScheduledAction::CraftCollect {
            module,
            module_id,
            recipe_id,
            fit,
            machine_key,
        } => {
            if let Some(job) = active_jobs.iter().find(|j| {
                j.machine_key == *machine_key
                    && j.mission_id == item.mission_id
                    && j.recipe_id == *recipe_id
                    && j.collected
            }) {
                return Ok(StepOutcome {
                    index: out_index,
                    step: format!("[P{} {}] craft_collect", item.priority, item.mission_id),
                    status: "already_collected".into(),
                    detail: json!({
                        "machine": machine_key,
                        "module": job.module_name,
                        "recipe_id": recipe_id,
                        "note": "collected opportunistically while foreground mission ran",
                    }),
                });
            }
            let target = module
                .clone()
                .or_else(|| module_id.map(ModuleTarget::ById))
                .context("craft_collect missing module")?;
            let resolved = resolve_module(client, &target).await?;
            let collected = wait_and_collect_job(
                client,
                &resolved.module_id,
                &resolved.type_name,
                *recipe_id,
                *fit,
                *baseline_hull_damage,
                exec_opts,
            )
            .await?;
            for job in active_jobs.iter_mut() {
                if job.machine_key == *machine_key
                    && job.mission_id == item.mission_id
                    && job.recipe_id == *recipe_id
                {
                    job.collected = true;
                }
            }
            Ok(StepOutcome {
                index: out_index,
                step: format!("[P{} {}] craft_collect", item.priority, item.mission_id),
                status: "ok".into(),
                detail: collected,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exec::craft::tests::stock_up;
    use crate::mission::parse_mission_doc_str;
    use gmind_client::MockClient;
    use std::time::Duration;

    fn make_mission(id: &str, priority: u32, src: &str) -> StackedMission {
        StackedMission {
            id: id.into(),
            priority,
            source: None,
            mission: parse_mission_doc_str(src).unwrap(),
        }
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

    #[test]
    fn interleaves_background_craft_ahead_of_foreground_travel_and_resolves_machine_conflicts() {
        let travel_a = make_mission(
            "Shade Travel",
            1,
            r#"
mission "Shade Travel"
format 1
allow scopes observe, nav, ship
allow actions travel, wait
---
travel category:Asteroid shade
wait 30s
"#,
        );
        let craft_b = make_mission(
            "Craft Salves",
            2,
            r#"
mission "Craft Salves"
format 1
allow scopes observe, nav, cargo, industry
allow actions craft
---
craft "Emergency Printer" recipe=68 runs=2
"#,
        );

        let (_summaries, merged, conflicts) =
            merge_mission_stack(&[craft_b.clone(), travel_a.clone()]).unwrap();
        assert!(conflicts.is_empty());
        // CraftStart kicks off BEFORE P1 travel, then P1 travel + wait, then CraftCollect!
        assert_eq!(merged.len(), 4);
        assert_eq!(merged[0].mission_id, "Craft Salves");
        assert!(matches!(merged[0].action, ScheduledAction::CraftStart { .. }));
        assert_eq!(merged[1].mission_id, "Shade Travel");
        assert!(matches!(
            merged[1].action,
            ScheduledAction::Step {
                step: Step::Travel { .. }
            }
        ));
        assert_eq!(merged[2].mission_id, "Shade Travel");
        assert!(matches!(
            merged[2].action,
            ScheduledAction::Step {
                step: Step::Wait { .. }
            }
        ));
        assert_eq!(merged[3].mission_id, "Craft Salves");
        assert!(matches!(
            merged[3].action,
            ScheduledAction::CraftCollect { .. }
        ));

        // Now add a P1 mission that ALSO claims "Emergency Printer": P1 must win the printer
        // ahead of P2, and conflict must be explicitly reported.
        let craft_p1 = make_mission(
            "Urgent Booster",
            1,
            r#"
mission "Urgent Booster"
format 1
allow scopes observe, nav, cargo, industry
allow actions craft
---
craft "Emergency Printer" recipe=99 runs=1
"#,
        );
        let repeats = "mission \"Rounds\"\nformat 1\nallow scopes observe, nav, cargo, ship\nallow actions wreck_round\n---\nwreck_round repeat\n";
        let refused = merge_mission_stack(&[craft_b.clone(), make_mission("Rounds", 1, repeats)]).unwrap_err();
        assert!(format!("{refused:#}").contains("only the daemon does"), "{refused:#}");
        let (_s2, merged2, conflicts2) = merge_mission_stack(&[craft_b, craft_p1]).unwrap();
        assert!(
            conflicts2
                .iter()
                .any(|c| c.resource == "machine:emergency printer"
                    && c.winner_mission == "Urgent Booster"
                    && c.deferred_mission == "Craft Salves"),
            "expected machine conflict resolved for P1, got: {conflicts2:?}"
        );
        let p1_collect_idx = merged2
            .iter()
            .position(|m| {
                m.mission_id == "Urgent Booster"
                    && matches!(m.action, ScheduledAction::CraftCollect { .. })
            })
            .unwrap();
        let p2_start_idx = merged2
            .iter()
            .position(|m| {
                m.mission_id == "Craft Salves"
                    && matches!(m.action, ScheduledAction::CraftStart { .. })
            })
            .unwrap();
        assert!(
            p1_collect_idx < p2_start_idx,
            "P2 craft_start must wait until P1 craft_collect releases the shared printer"
        );
    }

    #[tokio::test]
    async fn stack_plan_and_apply_starts_craft_flies_foreground_and_collects_opportunistically() {
        let mut client = MockClient::new();
        client.set_default(
            "get_ship_state",
            json!({"in_space": true, "ball_id": "ship-1", "ship_name": "Scout", "type_name": "Reflex", "solar_system_id": 100, "position": [10_000.0, 0.0, 0.0], "speed": 0.0}),
        );
        client.set_default(
            "get_temperature",
            json!({"external": 80.0, "internal": 120.0, "overheat_at": 500.0}),
        );
        client.set_default(
            "get_shell_status",
            json!({"shell_points": 2.0, "shell_points_cap": 100.0}),
        );
        client.set_default(
            "get_vitals",
            json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 200.0, "capacitor_capacity": 200.0, "fuel": 400.0}),
        );
        client.set_default("list_ships", json!({"ships": []}));
        client.set_default(
            "list_nearby",
            json!({"objects": [{"ball_id": "ast-1", "category_name": "Asteroid", "type_name": "Silicate", "distance": 1_500.0}]}),
        );
        client.set_default(
            "get_direction",
            json!({"direction": [1.0, 0.0, 0.0], "centre_distance": 1_700.0, "distance": 1_500.0}),
        );
        client.set_default(
            "list_landmarks",
            json!({"landmarks": [{"kind": "Sun", "position": [0.0, 0.0, 0.0]}]}),
        );
        client.set_default(
            "list_modules",
            json!({"modules": [{"module_id": 7, "type_name": "Emergency Printer", "group_name": "Printer", "online": true}]}),
        );
        client.set_default("fly_to", json!({"ok": true}));
        client.set_default("stop", json!({"ok": true}));
        client.set_default("get_flight_input", json!({"guided": {"flight": null}}));
        client.set_default("start_job", json!({"ok": true}));
        // Idle when CraftStart checks, running when Travel starts, ready once Travel finishes!
        client.push_reply(
            "list_industry",
            json!({"modules": [{"module_id": 7, "job": {"state": "idle"}}]}),
        );
        client.push_reply(
            "list_industry",
            json!({"modules": [{"module_id": 7, "job": {"state": "running"}}]}),
        );
        client.set_default(
            "list_industry",
            json!({"modules": [{"module_id": 7, "job": {"state": "ready"}}]}),
        );
        client.set_default(
            "collect_output",
            json!({"items": [{"type_name": "Thermal Salve", "quantity": 2.0}]}),
        );

        let travel_a = make_mission(
            "Shade Travel",
            1,
            r#"
mission "Shade Travel"
format 1
allow scopes observe, nav, ship
allow actions travel, wait
---
travel category:Asteroid shade
wait 1s
"#,
        );
        let craft_b = make_mission(
            "Craft Salves",
            2,
            r#"
mission "Craft Salves"
format 1
allow scopes observe, nav, cargo, industry
allow actions craft
require module "Emergency Printer"
---
craft "Emergency Printer" recipe=68 runs=2 keep=Platinoids
"#,
        );
        let stacks = stock_up(&mut client, 68);

        let overlay = LocalOverlay::default();
        let opts = RunOptions {
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        };

        let plan = build_stack_plan(&mut client, &[travel_a, craft_b], &overlay, &opts)
            .await
            .unwrap();
        assert_eq!(plan.steps.len(), 4);
        assert!(plan.verify_hash().is_ok());

        let report = apply_stack_plan(&mut client, &plan, &overlay, &opts)
            .await
            .unwrap();
        assert_eq!(report.steps.len(), 4);
        assert_eq!(report.steps[0].status, "started");
        assert_eq!(report.steps[3].status, "already_collected");

        // Verify exact execution order on the wire: start_job -> fly_to -> collect_output!
        let history: Vec<&str> = client.history().iter().map(|c| c.command.as_str()).collect();
        let pos_start = history.iter().position(|&c| c == "start_job").unwrap();
        assert_eq!(client.history()[pos_start].arguments["item_ids"], stacks);
        let pos_fly = history.iter().position(|&c| c == "fly_to").unwrap();
        let pos_collect = history.iter().position(|&c| c == "collect_output").unwrap();
        assert!(pos_start < pos_fly, "start_job should fire before foreground fly_to");
        assert!(pos_fly < pos_collect, "collect_output should happen after fly_to completes");
    }

    #[tokio::test]
    async fn run_stack_watched_picks_up_hot_added_mission_without_restarting() {
        let dir = tempfile::tempdir().unwrap();
        let shade_path = dir.path().join("shade.gmind");
        let craft_path = dir.path().join("craft.gmind");
        let stack_path = dir.path().join("stack.toml");

        std::fs::write(
            &shade_path,
            r#"mission "Shade Travel"
format 1
allow scopes observe, nav, ship
allow actions travel, wait
---
travel category:Asteroid shade
wait 1s
"#,
        )
        .unwrap();
        std::fs::write(
            &craft_path,
            r#"mission "Hot Craft"
format 1
allow scopes observe, nav, cargo, industry
allow actions craft
require module "Emergency Printer"
---
craft "Emergency Printer" recipe=68 runs=1 keep=Platinoids
"#,
        )
        .unwrap();

        let initial_stack = StackFile {
            format: 1,
            missions: vec![StackFileEntry {
                id: "shade".into(),
                priority: 1,
                path: shade_path.display().to_string(),
                params: BTreeMap::new(),
            }],
        };
        save_stack_file(&stack_path, &initial_stack).unwrap();

        let mut client = MockClient::new();
        client.set_default(
            "get_ship_state",
            json!({"in_space": true, "ball_id": "ship-1", "ship_name": "Scout", "type_name": "Reflex", "solar_system_id": 100, "position": [10_000.0, 0.0, 0.0], "speed": 0.0}),
        );
        client.set_default(
            "get_temperature",
            json!({"external": 80.0, "internal": 120.0, "overheat_at": 500.0}),
        );
        client.set_default(
            "get_shell_status",
            json!({"shell_points": 2.0, "shell_points_cap": 100.0}),
        );
        client.set_default(
            "get_vitals",
            json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 200.0, "capacitor_capacity": 200.0, "fuel": 400.0}),
        );
        client.set_default("list_ships", json!({"ships": []}));
        client.set_default(
            "list_nearby",
            json!({"objects": [{"ball_id": "ast-1", "category_name": "Asteroid", "type_name": "Silicate", "distance": 1_500.0}]}),
        );
        client.set_default(
            "get_direction",
            json!({"direction": [1.0, 0.0, 0.0], "centre_distance": 1_700.0, "distance": 1_500.0}),
        );
        client.set_default(
            "list_landmarks",
            json!({"landmarks": [{"kind": "Sun", "position": [0.0, 0.0, 0.0]}]}),
        );
        client.set_default(
            "list_modules",
            json!({"modules": [{"module_id": 7, "type_name": "Emergency Printer", "group_name": "Printer", "online": true}]}),
        );
        client.set_default("fly_to", json!({"ok": true}));
        client.set_default("stop", json!({"ok": true}));
        client.set_default("get_flight_input", json!({"guided": {"flight": null}}));
        client.set_default("start_job", json!({"ok": true}));
        client.push_reply(
            "list_industry",
            json!({"modules": [{"module_id": 7, "job": {"state": "idle"}}]}),
        );
        client.set_default(
            "list_industry",
            json!({"modules": [{"module_id": 7, "job": {"state": "ready"}}]}),
        );
        client.set_default(
            "collect_output",
            json!({"items": [{"type_name": "Thermal Salve", "quantity": 1.0}]}),
        );

        let stacks = stock_up(&mut client, 68);
        let stack_path_clone = stack_path.clone();
        let craft_path_clone = craft_path.clone();
        let shade_path_clone = shade_path.clone();

        let report = run_stack_watched_with_hook(
            &mut client,
            &stack_path,
            &LocalOverlay::default(),
            &RunOptions {
                poll_interval: Duration::ZERO,
                ..RunOptions::default()
            },
            move |step_idx| {
                // Mid-run after step 0 (travel), hot-add the P2 craft mission into stack.toml!
                if step_idx == 0 {
                    let updated = StackFile {
                        format: 1,
                        missions: vec![
                            StackFileEntry {
                                id: "shade".into(),
                                priority: 1,
                                path: shade_path_clone.display().to_string(),
                                params: BTreeMap::new(),
                            },
                            StackFileEntry {
                                id: "hot-craft".into(),
                                priority: 2,
                                path: craft_path_clone.display().to_string(),
                                params: BTreeMap::new(),
                            },
                        ],
                    };
                    save_stack_file(&stack_path_clone, &updated).unwrap();
                }
            },
        )
        .await
        .unwrap();

        assert!(
            report
                .hot_reloads
                .iter()
                .any(|e| e.kind == "added" && e.mission_id == "hot-craft"),
            "expected hot-craft to be admitted mid-run, got: {:?}",
            report.hot_reloads
        );
        assert!(client.history().iter().any(|c| c.command == "start_job" && c.arguments["item_ids"] == stacks));
        assert!(client.history().iter().any(|c| c.command == "collect_output"));
        assert_eq!(report.steps.len(), 4);
    }
}

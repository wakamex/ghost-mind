//! High-level `Mission` JSON document supporting bare step arrays and `format: 1` JSON objects
//! with `requires`, SHA-256 hashing, plain-English explanation, and semantic diffs.
//!
//! Plain-text `.gmind` missions, written `allow` blocks, `params`, and mission-level `repeat` were
//! removed in the script switch; dynamic missions are written as Python scripts (`gmind run`).

use crate::duel::WhenAttacked;
use crate::run_options::most_casts;
use crate::group_fire::MAX_ORDER_DEATH_CHANCE;
use crate::overlay::{AvoidZone, LocalOverlay};
use crate::policy_fn::{PolicyFn, deserialize_opt_policy_fn};
use crate::step::{
    CanAmount, FlightTo, MissionStep, ModuleTarget, Right, STEP_DOCS, Step, deserialize_steps, flight_for_old_kind,
    parse_mission_values,
};
use anyhow::{Context, Result, bail};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// Preflight ship/cargo requirements checked against the live ship before step 1 executes.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Requirements {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub modules: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_salves: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_fuel: Option<f64>,
}

impl Requirements {
    pub fn is_empty(&self) -> bool {
        self.modules.is_empty() && self.min_salves.is_none() && self.min_fuel.is_none()
    }
}

/// Complete JSON mission document (bare step list or `format: 1` JSON object).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Mission {
    #[serde(default = "default_format")]
    pub format: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// Optional solar system name or numeric `solar_system_id` that this mission's coordinates
    /// belong to (inherited by `travel`, `route`, and `cast` steps until the first step that
    /// leaves the solar system).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system: Option<String>,
    #[serde(default, skip_serializing_if = "Requirements::is_empty")]
    pub requires: Requirements,
    /// Optional fight-back policy (`"leave"`, `"defend"`, or `"fight"`) active only while this
    /// mission flies.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub when_attacked: Option<WhenAttacked>,
    /// Optional chance of dying (`0.0..=1.0`, default 0.10) above which the ship leaves players or raiders, or keeps away
    /// from them, while this mission flies. An unarmed ship also leaves raiders who close in by it, instead of by 0.50.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_death_chance: Option<f64>,
    /// Optional time in seconds (default 180) that an unarmed ship would go on with its work while raiders close in,
    /// by which it works out whether to leave before they open fire. At 0 it never leaves before that.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raider_outlook_s: Option<f64>,
    /// Whether the ship loots what its kills leave while this mission flies, and its limits for that, instead of what the
    /// overlay says: `true`, `false`, or a table with `within_m` and `within_s`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loot_kills: Option<crate::kills::LootKills>,
    /// Optional chance (`0.0..=1.0`, default 0.10) of losing its cast gear by then above which such a ship leaves them too.
    /// At 1 it does not leave for that.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_gear_loss_chance: Option<f64>,
    /// Additional avoid zones carried by this mission (merged with `overlay.toml` while it runs).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub avoid_zones: Vec<AvoidZone>,
    /// When true, lets an explicit rescue order take over from `EscapeMode` (while still yielding
    /// to manual `owner_held` control and hard anti-star safety).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub override_escape: bool,
    /// When true, raises a fitted Displacement Shield if this mission fails (or ends as stuck),
    /// once the ship is parked and below overheat. Defaults to false (the daemon never raises
    /// the shield on failure unless the mission asks).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub shield_on_failure: bool,
    /// Optional fuel reserve (kg, finite >= 0.0, including 0.0) replacing `overlay.fuel.escape_reserve_kg`
    /// everywhere gmind checks fuel for this mission.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fuel_reserve_kg: Option<f64>,
    /// Optional return-cast count (including 0) replacing `overlay.fuel.estimate_return_casts`
    /// everywhere gmind checks fuel for this mission.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub return_casts: Option<u32>,
    /// Optional maximum new Shell injuries accepted on a flight in this mission (`None` = no cap
    /// beyond Shell survival; `Some(0.0)` = strict zero-injury refusal; `Some(n)` = accept up to
    /// `n` new injuries while the Shell survives).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_shell_injuries: Option<f64>,
    /// Optional mission-supplied Python function run on the ship when strangers are present.
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "deserialize_opt_policy_fn")]
    pub on_stranger: Option<PolicyFn>,
    /// Optional mission-supplied Python function run on the ship to decide escapes. It returns `"default"`, `"stay"`,
    /// `"escape"`, `"fight"` or `"stop"` (ends the mission), or a dict with that as `action`. For an escape from raiders the
    /// dict may also have `to` (`"home"` or `[x, y, z]`: where it casts first) and `go_on` (`True`: the mission goes on
    /// afterwards), and for a harvest or an extract that goes on `wait_s` (how long it waits for them to leave the
    /// place where it was interrupted, default 600 s), `clear_m` (how far from there they have to be, default 100 km) and
    /// `max_returns` (how often it sets out for there at most, default 3).
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "deserialize_opt_policy_fn")]
    pub on_escape: Option<PolicyFn>,
    /// Optional coordinator check-in interval in seconds (default 120 s = 2 minutes).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub check_in_every_s: Option<f64>,
    /// Optional number of consecutive check-ins with no progress (outside planned waits)
    /// before gmind brings the ship to a safe place and ends the mission as stuck (default 3).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stuck_after_check_ins: Option<u32>,
    /// Optional maximum time in seconds to reach the next safe stopping point after a coordinator
    /// switch request (default 300 s = 5 minutes).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub switch_wait_s: Option<f64>,
    /// Optional number of online Leap engines to keep when trimming spare Leaps (`None` = keep 1
    /// when unboosted, or all booster-linked Leaps).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_online_leaps: Option<usize>,
    #[serde(deserialize_with = "deserialize_steps")]
    #[schemars(with = "Vec<Step>")]
    pub steps: Vec<MissionStep>,
}

impl Mission {
    /// Constructs a `format: 1` mission wrapping `steps`.
    pub fn declaring(steps: Vec<MissionStep>) -> Self {
        Self {
            format: 1,
            name: None,
            description: None,
            system: None,
            requires: Requirements::default(),
            when_attacked: None,
            max_death_chance: None,
            raider_outlook_s: None, loot_kills: None,
            max_gear_loss_chance: None,
            avoid_zones: Vec::new(),
            override_escape: false,
            shield_on_failure: false,
            fuel_reserve_kg: None,
            return_casts: None,
            max_shell_injuries: None,
            on_stranger: None,
            on_escape: None,
            check_in_every_s: None,
            stuck_after_check_ins: None,
            switch_wait_s: None,
            max_online_leaps: None,
            steps,
        }
    }

    /// Returns this mission's steps with `self.system` inherited onto `Travel`, `Route`, and
    /// `Cast` steps that do not set their own `system`, up until the first step that can leave
    /// the solar system.
    pub fn steps_with_system(&self) -> Vec<MissionStep> {
        let Some(sys) = self.system.as_deref().map(str::trim).filter(|s| !s.is_empty()) else {
            return self.steps.clone();
        };
        let mut left_system = false;
        self.steps
            .iter()
            .map(|ms| {
                let mut cloned = ms.clone();
                if !left_system {
                    cloned.step = cloned.step.with_default_system(sys);
                }
                left_system |= cloned.step.leaves_system();
                cloned
            })
            .collect()
    }

    /// Special rights required by this mission when shared via comms under the default overlay.
    pub fn needed_rights(&self) -> Vec<Right> {
        self.needed_rights_for_overlay(&LocalOverlay::default())
    }

    /// Special rights required by this mission under the owner's `overlay` settings.
    pub fn needed_rights_for_overlay(&self, overlay: &LocalOverlay) -> Vec<Right> {
        let mut rights =
            needed_rights_for(&self.steps, self.when_attacked, self.max_death_chance, overlay);
        if self.shield_on_failure && !rights.contains(&Right::Shield) {
            rights.push(Right::Shield);
            rights.sort_by_key(|r| Right::ALL.iter().position(|a| a == r).unwrap_or(usize::MAX));
        }
        rights
    }
}

/// Special rights required by an order's steps and mission-level fight settings under the owner's
/// `overlay` (`overlay.when_attacked` and `overlay.fight_risk_rights_above()`).
///
/// - A mission that only leaves (effective `when_attacked == Leave` and no attack step requiring
///   `Fire` or `AttackPlayer`) needs neither `Fire` nor `AttackPlayer` at any `max_death_chance`.
/// - Explicitly setting `when_attacked` to anything other than `Leave` always requires `Fire` and
///   `AttackPlayer`.
/// - Raising `max_death_chance` (at the mission level or on a step) above
///   `overlay.fight_risk_rights_above()` (default 0.10) on a fighting mission (one with an attack
///   step or effective non-`Leave` `when_attacked`) requires `Fire` and `AttackPlayer`.
pub fn needed_rights_for(
    steps: &[MissionStep],
    when_attacked: Option<WhenAttacked>,
    max_death_chance: Option<f64>,
    overlay: &LocalOverlay,
) -> Vec<Right> {
    let mut rights = Right::needed_by(steps);
    let explicit_fights = when_attacked.is_some_and(|w| w != WhenAttacked::Leave);
    let effective_fights = when_attacked.unwrap_or(overlay.when_attacked) != WhenAttacked::Leave;
    let has_attack_step =
        rights.contains(&Right::Fire) || rights.contains(&Right::AttackPlayer);
    let max_risk = steps
        .iter()
        .filter_map(|ms| ms.step.max_death_chance())
        .chain(max_death_chance.filter(|v| v.is_finite()))
        .fold(None::<f64>, |acc, v| Some(acc.map_or(v, |a| a.max(v))));
    let threshold = overlay.fight_risk_rights_above();
    let widens_fight = explicit_fights
        || ((has_attack_step || effective_fights) && max_risk.is_some_and(|v| v > threshold));
    if widens_fight {
        for extra in [Right::Fire, Right::AttackPlayer] {
            if !rights.contains(&extra) {
                rights.push(extra);
            }
        }
        rights.sort_by_key(|r| Right::ALL.iter().position(|a| a == r).unwrap_or(usize::MAX));
    }
    rights
}

fn default_format() -> u32 {
    1
}

/// Rejects any non-ASCII, control, or Unicode bidirectional override characters (Trojan Source
/// defense) so text rendered in chat parses identically to how it displays.
pub fn verify_safe_ascii(input: &str) -> Result<()> {
    for (idx, ch) in input.char_indices() {
        if matches!(
            ch,
            '\u{202A}'..='\u{202E}'
                | '\u{2066}'..='\u{2069}'
                | '\u{200E}'
                | '\u{200F}'
                | '\u{061C}'
        ) {
            bail!(
                "rejected Unicode bidirectional override character U+{:04X} at byte {idx}",
                ch as u32
            );
        }
        let allowed = ch == '\n' || ch == '\r' || ch == '\t' || (' '..='~').contains(&ch);
        if !allowed {
            bail!(
                "rejected non-ASCII or control character U+{:04X} at byte {idx}; shared missions must be printable ASCII",
                ch as u32
            );
        }
    }
    Ok(())
}

/// Parses a JSON mission (bare step array `[...]` or `format: 1` JSON object, optionally followed
/// by a `--- gmind-signature ---` trailer). Explicitly refuses removed `.gmind` plain-text format
/// and legacy `allow`, `params`, and `repeat` fields.
pub fn parse_mission_doc_str(input: &str) -> Result<Mission> {
    parse_mission_doc(input, false)
}

/// With `is_kept`, the steps that a `flight` has replaced are read as the flights that do the same.
fn parse_mission_doc(input: &str, is_kept: bool) -> Result<Mission> {
    let now = |mut step: Value| {
        if is_kept && let Some(flight) = flight_for_old_kind(&step) {
            step = flight;
        }
        step
    };
    verify_safe_ascii(input)?;
    let (body, _sig) = crate::signature::split_signed_mission_text(input)?;
    let trimmed = body.trim_start();
    if trimmed.starts_with('[') {
        let raw: Value = serde_json::from_str(body).context("mission is not valid JSON")?;
        let Value::Array(steps) = raw else { bail!("mission must be a JSON array of step objects") };
        let steps = parse_mission_values(&steps.into_iter().map(now).collect::<Vec<_>>())?;
        return Ok(Mission::declaring(steps));
    }
    if trimmed.starts_with('{') {
        let raw_val: Value =
            serde_json::from_str(body).context("parsing format: 1 JSON mission")?;
        if let Some(obj) = raw_val.as_object() {
            if obj.contains_key("allow") {
                bail!(
                    "legacy `allow` block was removed in the script switch; drop `allow` from the mission JSON"
                );
            }
            if obj.contains_key("params") || obj.contains_key("repeat") {
                bail!(
                    "legacy `params`/`repeat` were removed in the script switch; use a Python script with `args` and loops"
                );
            }
        }
        #[derive(Debug, Deserialize)]
        #[serde(deny_unknown_fields)]
        struct RawJsonMission {
            #[serde(default = "default_format")]
            format: u32,
            #[serde(default)]
            name: Option<String>,
            #[serde(default)]
            description: Option<String>,
            #[serde(default)]
            system: Option<String>,
            #[serde(default)]
            requires: Requirements,
            #[serde(default)]
            when_attacked: Option<WhenAttacked>,
            #[serde(default)]
            max_death_chance: Option<f64>,
            #[serde(default)]
            raider_outlook_s: Option<f64>,
            #[serde(default)]
            loot_kills: Option<crate::kills::LootKills>,
            #[serde(default)]
            max_gear_loss_chance: Option<f64>,
            #[serde(default)]
            avoid_zones: Vec<AvoidZone>,
            #[serde(default)]
            override_escape: bool,
            #[serde(default)]
            shield_on_failure: bool,
            #[serde(default)]
            fuel_reserve_kg: Option<f64>,
            #[serde(default)]
            return_casts: Option<u32>,
            #[serde(default)]
            max_shell_injuries: Option<f64>,
            #[serde(default, deserialize_with = "deserialize_opt_policy_fn")]
            on_stranger: Option<PolicyFn>,
            #[serde(default, deserialize_with = "deserialize_opt_policy_fn")]
            on_escape: Option<PolicyFn>,
            #[serde(default)]
            check_in_every_s: Option<f64>,
            #[serde(default)]
            stuck_after_check_ins: Option<u32>,
            #[serde(default)]
            switch_wait_s: Option<f64>,
            #[serde(default)]
            max_online_leaps: Option<usize>,
            steps: Vec<Value>,
        }

        let raw: RawJsonMission =
            serde_json::from_value(raw_val).context("parsing format: 1 JSON mission")?;
        if raw.format != 1 {
            bail!("unsupported mission format {}; expected 1", raw.format);
        }
        if let Some(limit) = raw.max_death_chance
            && (!limit.is_finite() || !(0.0..=MAX_ORDER_DEATH_CHANCE).contains(&limit))
        {
            bail!(
                "mission max_death_chance must be between 0.0 and {}, got {limit}",
                MAX_ORDER_DEATH_CHANCE
            );
        }
        if let Some(kg) = raw.fuel_reserve_kg
            && (!kg.is_finite() || kg < 0.0)
        {
            bail!("mission fuel_reserve_kg must be finite and >= 0.0, got {kg}");
        }
        if let Some(inj) = raw.max_shell_injuries
            && (!inj.is_finite() || inj < 0.0)
        {
            bail!("mission max_shell_injuries must be finite and >= 0.0, got {inj}");
        }
        crate::script_ipc::validate_check_in_settings(
            raw.check_in_every_s,
            raw.stuck_after_check_ins,
        )?;
        crate::script_ipc::validate_switch_wait_s(raw.switch_wait_s)?;
        if let Some(n) = raw.max_online_leaps
            && n == 0
        {
            bail!("mission max_online_leaps must be >= 1, got 0");
        }
        crate::script_ipc::validate_raider_outlook_s(raw.raider_outlook_s)?;
        crate::script_ipc::validate_max_gear_loss_chance(raw.max_gear_loss_chance)?;
        let steps = parse_mission_values(&raw.steps.into_iter().map(now).collect::<Vec<_>>())?;
        return Ok(Mission {
            format: raw.format,
            name: raw.name,
            description: raw.description,
            system: raw.system,
            requires: raw.requires,
            when_attacked: raw.when_attacked,
            max_death_chance: raw.max_death_chance,
            raider_outlook_s: raw.raider_outlook_s,
            loot_kills: raw.loot_kills,
            max_gear_loss_chance: raw.max_gear_loss_chance,
            avoid_zones: raw.avoid_zones,
            override_escape: raw.override_escape,
            shield_on_failure: raw.shield_on_failure,
            fuel_reserve_kg: raw.fuel_reserve_kg,
            return_casts: raw.return_casts,
            max_shell_injuries: raw.max_shell_injuries,
            on_stranger: raw.on_stranger,
            on_escape: raw.on_escape,
            check_in_every_s: raw.check_in_every_s,
            stuck_after_check_ins: raw.stuck_after_check_ins,
            switch_wait_s: raw.switch_wait_s,
            max_online_leaps: raw.max_online_leaps,
            steps,
        });
    }
    bail!(
        "plain-text `.gmind` missions were removed in the script switch; use a Python script (`.py`) or JSON step list (`.json`)"
    )
}

/// Reads and parses a JSON mission file from disk.
pub fn parse_mission_doc_file(path: &Path) -> Result<Mission> {
    read_mission_doc(path, false)
}

/// Reads a mission file that the ship's own settings name or that is on its stack. It stays there through updates, so
/// unlike a new order it may still hold steps that a `flight` has replaced.
pub fn parse_kept_mission_file(path: &Path) -> Result<Mission> {
    read_mission_doc(path, true)
}

fn read_mission_doc(path: &Path, is_kept: bool) -> Result<Mission> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("reading mission file {}", path.display()))?;
    parse_mission_doc(&text, is_kept)
        .with_context(|| format!("parsing mission file {}", path.display()))
}

/// Returns the Ghost Protocol scopes required to execute `step`, delegated to [`Step::required_scopes`].
pub fn step_required_scopes(step: &Step) -> Vec<&'static str> {
    step.required_scopes()
}

/// Computes the exact sorted set of scopes and action verbs used by a mission's steps.
pub fn derive_mission_permissions(steps: &[MissionStep]) -> (BTreeSet<String>, BTreeSet<String>) {
    let mut scopes = BTreeSet::new();
    let mut actions = BTreeSet::new();
    for ms in steps {
        actions.insert(ms.step.action().to_owned());
        for s in step_required_scopes(&ms.step) {
            scopes.insert((*s).to_owned());
        }
    }
    (scopes, actions)
}

/// Test helper wrapping bare JSON step lists as a `format: 1` mission JSON string.
#[cfg(any(test, feature = "test-clock"))]
pub fn declared(mission: &str) -> String {
    let mission = parse_mission_doc_str(mission).unwrap();
    serde_json::to_string(&mission).unwrap()
}

/// Computes the deterministic SHA-256 hex digest of a normalized `Mission`.
pub fn mission_sha256(mission: &Mission) -> Result<String> {
    let bytes = serde_json::to_vec(mission)?;
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    Ok(format!("{:x}", hasher.finalize()))
}

fn format_can_amounts(amounts: &BTreeMap<String, CanAmount>) -> String {
    amounts
        .iter()
        .map(|(name, amount)| format!("{name}:{amount}"))
        .collect::<Vec<_>>()
        .join(",")
}


/// The same as text.
pub fn format_amounts(amounts: &BTreeMap<String, f64>) -> String {
    amounts.iter().map(|(name, amount)| format!("{name}:{amount}")).collect::<Vec<_>>().join(",")
}


/// Produces a concise plain-English explanation of a mission: the scopes and actions it uses, with those scopes set off
/// that this overlay does not call routine, what it costs and brings about, and its steps.
pub fn explain_mission(mission: &Mission, overlay: &LocalOverlay) -> Result<String> {
    let hash = mission_sha256(mission)?;
    let (used_scopes, used_actions) = derive_mission_permissions(&mission.steps);
    let elevated = beyond_routine(&used_scopes, &overlay.routine_scopes);

    let mut out = Vec::new();
    out.push(format!(
        "Mission: {}",
        mission.name.as_deref().unwrap_or("<unnamed>")
    ));
    if let Some(ref desc) = mission.description {
        out.push(format!("Description: {desc}"));
    }
    if let Some(ref sys) = mission.system {
        out.push(format!("System: {sys}"));
    }
    out.push(format!("SHA-256: {hash}"));
    out.push(format!(
        "Scopes used: {}",
        used_scopes.iter().cloned().collect::<Vec<_>>().join(", ")
    ));
    out.push(format!(
        "Actions used: {}",
        used_actions.iter().cloned().collect::<Vec<_>>().join(", ")
    ));
    if !elevated.is_empty() {
        out.push(format!(
            "ATTENTION - elevated scopes above routine baseline: {}",
            elevated.join(", ")
        ));
    }
    if used_actions.contains("attack_player") {
        out.push("ATTENTION - elevated action: attack_player (targets a player ship)".into());
    }
    if !mission.requires.is_empty() {
        let mut reqs = Vec::new();
        for m in &mission.requires.modules {
            reqs.push(format!("module \"{m}\""));
        }
        if let Some(s) = mission.requires.min_salves {
            reqs.push(format!("salves >= {s}"));
        }
        if let Some(f) = mission.requires.min_fuel {
            reqs.push(format!("fuel >= {f:.0}"));
        }
        out.push(format!("Requires: {}", reqs.join(", ")));
    }
    if mission.when_attacked.is_some() || mission.max_death_chance.is_some() {
        let mut fight_opts = Vec::new();
        if let Some(rule) = mission.when_attacked {
            fight_opts.push(format!("when_attacked={}", rule.as_str()));
        }
        if let Some(limit) = mission.max_death_chance {
            fight_opts.push(format!("max_death_chance={limit}"));
        }
        out.push(format!("Fight settings (while flying): {}", fight_opts.join(", ")));
    }
    if let Some(secs) = mission.raider_outlook_s {
        out.push(format!("Raider outlook: {secs:.0} s"));
    }
    if let Some(set) = mission.loot_kills {
        out.push(if set.on {
            format!("Loots its kills: within {:.0} km, for {:.0} s", set.within_m / 1_000.0, set.within_s)
        } else {
            "Leaves what its kills drop".to_owned()
        });
    }
    if let Some(limit) = mission.max_gear_loss_chance {
        out.push(format!("Max chance of losing the cast gear: {limit}"));
    }
    if let Some(limit) = mission.max_shell_injuries {
        out.push(format!("Max shell injuries: {limit:.1}"));
    }
    if !mission.avoid_zones.is_empty() {
        let names: Vec<String> = mission
            .avoid_zones
            .iter()
            .map(|z| format!("\"{}\" ({:.0} km)", z.name, z.radius_m / 1000.0))
            .collect();
        out.push(format!("Avoid zones: {}", names.join(", ")));
    }
    out.push(format!("Effects: {}", effects(&mission.steps, overlay.fuel.effective_per_cast_kg())));
    out.push("Steps:".into());
    for (idx, ms) in mission.steps.iter().enumerate() {
        out.push(format!("  {}. {}", idx + 1, describe_step(&ms.step)));
    }
    Ok(out.iter().map(|line| printable(line)).collect::<Vec<_>>().join("\n"))
}

/// What the steps of a mission cost and bring about, for a pilot who has to decide whether to fly it.
fn effects(steps: &[MissionStep], per_cast_kg: f64) -> String {
    let has = |is: fn(&Step) -> bool| steps.iter().any(|step| is(&step.step));
    let casts = most_casts(steps, 0);
    let calls = has(|step| matches!(step, Step::Call { .. }));
    let hands_over = has(|step| matches!(step, Step::CanPut { .. }));
    let effects = [
        (casts > 0, format!("casts up to {casts} time(s), for about {:.0} kg of fuel", casts as f64 * per_cast_kg)),
        (has(|step| matches!(step, Step::Flight(FlightTo::Home { .. }))), "casts to each gate on the way home, and then home".into()),
        (
            has(|step| matches!(step, Step::WreckRound { .. })),
            "casts from one wreck field to the next while the fuel lasts".into(),
        ),
        (has(Step::leaves_system), "can leave the system".into()),
        (has(|step| matches!(step, Step::BoardShip { .. })), "changes to another ship and leaves this one there".into()),
        (has(|step| matches!(step, Step::CutShip { .. })), "cuts at another ship with beam weapons".into()),
        (has(|step| matches!(step, Step::Respawn { .. })), "destroys the ship and wakes on a new one at a named respawn place".into()),
        (
            has(|step| matches!(step, Step::SetAssemblyPower { .. } | Step::SetAssemblyModuleOnline { .. })),
            "switches the power or modules of another ship".into(),
        ),
        (
            has(|step| matches!(step, Step::DetachSection { .. } | Step::MergeSection { .. })),
            "detaches or merges hull sections".into(),
        ),
        (
            has(|step| step.rights().contains(&Right::Jettison) && !matches!(step, Step::CanPut { .. } | Step::MoveCargo { .. })),
            "throws cheap goods out of a full hold".into(),
        ),
        (has(|step| matches!(step, Step::MoveCargo { .. })), "moves cargo between containers on the ship".into()),
        (hands_over, "puts named goods into a jettison can in space".into()),
        (
            has(|step| matches!(
                step,
                Step::WreckRound { drop, .. } | Step::LootNearby { drop, .. } if !drop.is_empty()
            )),
            "proactively jettisons listed bulk goods".into(),
        ),
        (
            has(|step| {
                step.rights().contains(&Right::Fire)
                    && !step.rights().contains(&Right::Spar)
                    && !step.rights().contains(&Right::AttackPlayer)
            }),
            "fires at raiders".into(),
        ),
        (
            has(|step| {
                matches!(step, Step::KiteDrill { pilot: Some(_), unarmed, .. } if *unarmed != Some(true))
                    || matches!(step, Step::KiteDrill { hunt_players: Some(true), .. })
            }),
            "attacks one player's ship".into(),
        ),
        (
            has(|step| matches!(step, Step::KiteDrill { pilot: Some(_), unarmed: Some(true), .. })),
            "flies an unarmed drill on one player's ship".into(),
        ),
        (
            has(|step| matches!(step, Step::KiteDrill { spar: Some(_), .. })),
            "fires at one player's ship, slug by slug as its pilot agrees".into(),
        ),
        (has(|step| matches!(step, Step::Weave { .. })), "lets one player's ship fire at it, slug by slug as it agrees".into()),
        (has(|step| matches!(step, Step::LeapBursts { .. })), "burns fuel on short Leaps where the ship is".into()),
        (calls, "raw calls can spend money, trade and hand over goods as far as their scopes allow".into()),
        (!calls && !hands_over, "spends no money, trades nothing and hands over nothing".into()),
        (!calls && hands_over, "spends no money and trades nothing".into()),
    ];
    let effects = effects.into_iter().filter_map(|(applies, effect)| applies.then_some(effect));
    effects.collect::<Vec<_>>().join("; ")
}

/// A line of text that somebody else may have written, without anything that breaks the line, moves the cursor or turns
/// the direction of the text.
pub fn printable(line: &str) -> String {
    let mut printable = String::new();
    for c in line.chars() {
        if matches!(c, '"' | '\'' | '\\') { printable.push(c) } else { printable.extend(c.escape_debug()) }
    }
    printable
}

/// The scopes that the pilot's overlay does not call routine. When it names none, `observe` and `nav` are.
pub fn beyond_routine<'a>(
    needed: impl IntoIterator<Item = &'a String>,
    routine_scopes: &[String],
) -> Vec<&'a str> {
    let is_routine = |scope: &str| match routine_scopes {
        [] => ["observe", "nav"].contains(&scope),
        named => named.iter().any(|routine| routine == scope),
    };
    needed.into_iter().map(String::as_str).filter(|scope| !is_routine(scope)).collect()
}

pub fn describe_step(step: &Step) -> String {
    let with = |along: &[String]| if along.is_empty() { String::new() } else { format!(" with {}", along.join(" and ")) };
    match step {
        Step::Flight(FlightTo::Object {
            target: t,
            shade: Some(true),
            ..
        }) => format!("Fly into anti-sun shade behind nearest {}", t.describe()),
        Step::Flight(FlightTo::Object {
            target: t,
            gap,
            until,
            ..
        }) => format!(
            "Fly to nearest {} (gap {:.0} m)",
            t.describe(),
            until.map(|end| end.gap_m()).or(*gap).unwrap_or(200.0)
        ),
        Step::Flight(FlightTo::Point {
            point: p,
            gap,
            ..
        }) => format!(
            "Fly to coordinates [{:.0}, {:.0}, {:.0}] (gap {:.0} m)",
            p[0],
            p[1],
            p[2],
            gap.unwrap_or(50.0)
        ),
        Step::Flight(FlightTo::Outside { gap, .. }) => format!(
            "Fly outside the enclosing structure under sublight (gap {:.0} m)",
            gap.unwrap_or(50.0)
        ),
        Step::Flight(FlightTo::Shade { .. }) => "If sunlit, fly into the nearest shade that the ship knows of".into(),
        Step::Wait { seconds, reason, until, power_off } => {
            let what = match (reason.as_deref(), until.as_deref()) {
                (Some(r), Some(u)) => {
                    format!("Wait up to {seconds:.0} seconds for {r} (until {u}) while monitoring threats")
                }
                (Some(r), None) => format!("Wait up to {seconds:.0} seconds for {r} while monitoring threats"),
                _ => format!("Hold position for {seconds:.0} seconds while monitoring threats"),
            };
            if *power_off { format!("{what}, with the ship's power off until it is needed") } else { what }
        }
        Step::Recharge { to } => format!("Hold until capacitor reaches {to:.0} MJ"),
        Step::Use { item_type } => format!("Use consumable \"{item_type}\" from cargo"),
        Step::Refuel { amount, .. } => match amount {
            Some(a) => format!("Refuel {a} units from cargo"),
            None => "Refuel to full from cargo".into(),
        },
        Step::Flight(FlightTo::Dock {
            target,
            take,
            stay,
            connect,
            ship_port,
            target_port,
        }) => {
            let ports = match (ship_port, target_port) {
                (Some(s), Some(t)) => format!(", ship_port={s:?}, target_port={t:?}"),
                (Some(s), None) => format!(", ship_port={s:?}"),
                (None, Some(t)) => format!(", target_port={t:?}"),
                (None, None) => String::new(),
            };
            format!(
                "Dock at {}{} (take={}, stay={}{ports})",
                if *connect { "a connector of " } else { "" },
                target.describe(),
                take,
                stay
            )
        }
        Step::Undock {} => "Undock from current structure".into(),
        Step::BoardShip { target, allow_no_hatch } => {
            if *allow_no_hatch {
                format!("Board empty Assembly {} (allow_no_hatch)", target.describe())
            } else {
                format!("Board empty Assembly {}", target.describe())
            }
        }
        Step::CutShip { target, until, least_hull, .. } => {
            let until_word = match until {
                crate::step::CutUntil::Piece => "piece",
                crate::step::CutUntil::Destroyed => "destroyed",
            };
            match least_hull {
                Some(h) => format!("Cut {} with beams until {until_word} (least hull {h:.2})", target.describe()),
                None => format!("Cut {} with beams until {until_word}", target.describe()),
            }
        }
        Step::SetAssemblyPower { target, on } => format!(
            "Turn Assembly {} main power {}",
            target.describe(),
            if *on { "ON" } else { "OFF" }
        ),
        Step::SetAssemblyModuleOnline {
            target,
            module,
            online,
        } => format!(
            "Set {} on Assembly {} {}",
            module.describe(),
            target.describe(),
            if *online { "online" } else { "offline" }
        ),
        Step::Install {
            module_type,
            from_module,
            section_id,
            delivered,
            spot,
        } => {
            let what = match (module_type, from_module) {
                (Some(t), Some(b)) => format!("interior module \"{t}\" directly from {}", b.describe()),
                (Some(t), None) => format!("interior module \"{t}\""),
                (None, Some(b)) => format!("finished output directly from {}", b.describe()),
                (None, None) => "interior module".into(),
            };
            match (spot, section_id, delivered) {
                (Some(s), _, _) => format!(
                    "Install {what} at section {} level {} ({}, {}) rotation {:?}",
                    s.section_id, s.level, s.x, s.y, s.rotation
                ),
                (None, _, true) => format!("Install {what} onto the delivered Section"),
                (None, Some(sec), false) => format!("Install {what} onto section {sec}"),
                (None, None, false) => format!("Install {what}"),
            }
        }
        Step::InstallExterior {
            module_type,
            facing,
            section_id,
            delivered,
            spot,
        } => match (spot, section_id, delivered) {
            (Some(s), _, _) => format!(
                "Install exterior module \"{module_type}\" at section {} level {} ({}, {}) rotation {:?}",
                s.section_id, s.level, s.x, s.y, s.rotation
            ),
            (None, _, true) => format!(
                "Install exterior module \"{module_type}\" on the delivered Section (facing {:?})",
                facing
            ),
            (None, Some(sec), false) => format!(
                "Install exterior module \"{module_type}\" on section {sec} (facing {:?})",
                facing
            ),
            (None, None, false) => format!(
                "Install exterior module \"{module_type}\" (facing {:?})",
                facing
            ),
        },
        Step::MoveModule {
            module,
            section_id,
            spot,
        } => match (spot, section_id) {
            (Some(s), _) => format!(
                "Move {} to section {} level {} ({}, {}) rotation {:?}",
                module.describe(),
                s.section_id,
                s.level,
                s.x,
                s.y,
                s.rotation
            ),
            (None, Some(sec)) => format!("Move {} onto section {sec}", module.describe()),
            (None, None) => format!("Move {}", module.describe()),
        },
        Step::DeliverSection {
            module,
            section_id,
            connector_id,
            ..
        } => format!(
            "Deliver completed Section from {} (section {:?}, connector {:?})",
            module.describe(),
            section_id,
            connector_id
        ),
        Step::DetachSection {
            section_id,
            module_id,
            connector_id,
            merged,
            confirm,
            expected_sections_leaving,
            expected_section_ids,
            ..
        } => {
            if *merged {
                if *confirm {
                    "Dry-run and detach the Sections that the last merge_section brought".into()
                } else {
                    "Dry-run detach of the Sections that the last merge_section brought".into()
                }
            } else if *confirm {
                format!(
                    "Dry-run and detach section {:?} / module {:?} (connector {:?}) expecting {:?} section(s) {:?}",
                    section_id, module_id, connector_id, expected_sections_leaving, expected_section_ids
                )
            } else {
                format!(
                    "Dry-run detach section {:?} / module {:?} (connector {:?}) and log what would leave",
                    section_id, module_id, connector_id
                )
            }
        }
        Step::CreateCrown { memory_ids } => {
            if memory_ids.is_empty() {
                "Weave a Crown using default deepest memories".into()
            } else {
                format!("Weave a Crown from memory_ids {memory_ids:?}")
            }
        }
        Step::CrownShell {
            module,
            item_id,
            crown_id,
        } => format!(
            "Crown Shell {:?} in Nest {} with Crown {:?}",
            item_id,
            module.as_ref().map_or_else(|| "fitted Nest".into(), ModuleTarget::describe),
            crown_id
        ),
        Step::LinkModules {
            source,
            target,
            swap_off,
        } => match swap_off {
            Some(old) => format!(
                "Link {} to {} (swapping off {})",
                source.describe(),
                target.describe(),
                old.describe()
            ),
            None => format!("Link {} to {}", source.describe(), target.describe()),
        },
        Step::UnlinkModules { source, target } => {
            format!("Unlink {} from {}", source.describe(), target.describe())
        }
        Step::MoveCargo {
            item_type,
            item_id,
            container_id,
            container,
            quantity,
            merged,
        } => {
            if *merged {
                format!(
                    "Move cargo (type {:?}, item_id {:?}, qty {:?}) from the merged Sections' holds into the ship's own holds",
                    item_type, item_id, quantity
                )
            } else {
                format!(
                    "Move cargo (type {:?}, item_id {:?}, qty {:?}) into container (id {:?}, name {:?})",
                    item_type, item_id, quantity, container_id, container
                )
            }
        }
        Step::MergeSection {
            ball_id,
            max_exterior,
            allow_overloaded,
        } => format!(
            "Preview and merge docked Section (ball_id {:?}, max_exterior {}, allow_overloaded {})",
            ball_id,
            max_exterior.unwrap_or(15),
            allow_overloaded
        ),
        Step::Uninstall {
            module_type,
            module_id,
            merged,
        } => {
            let text = match (module_id, module_type) {
                (Some(id), Some(t)) => format!("Uninstall fitted module \"{t}\" (module_id {id})"),
                (Some(id), None) => format!("Uninstall fitted module_id {id}"),
                (None, Some(t)) => format!("Uninstall fitted module \"{t}\""),
                (None, None) => "Uninstall fitted module".into(),
            };
            if *merged { format!("{text} from the merged Sections") } else { text }
        }
        Step::SetModuleOnline { module, online } => format!(
            "Set {} {}",
            module.describe(),
            if *online { "online" } else { "offline" }
        ),
        Step::LoadCharge { module, charge, charges, .. } => {
            let what = charge
                .as_deref()
                .or_else(|| charges.first().map(String::as_str))
                .unwrap_or("compatible charge");
            format!("Load {what} into fitted \"{module}\"")
        }
        Step::RenameShip { name } => format!("Name the ship \"{name}\", which others see beside it"),
        Step::Respawn { at, system, .. } => match system.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            Some(sys) => format!("Destroy the ship if only allowed modules and goods are aboard, then respawn at \"{at}\" in {sys}"),
            None => format!("Destroy the ship if only allowed modules and goods are aboard, then respawn at \"{at}\""),
        },
        Step::Shield { up: true, .. } => "Raise the Displacement Shield, which holds the ship still".into(),
        Step::Shield { up: false, beside_parked: Some(true) } => {
            "Lower the Displacement Shield (tolerating stationary non-attacking ships beyond 5 km)".into()
        }
        Step::Shield { up: false, .. } => "Lower the Displacement Shield once nobody around could harm the ship".into(),
        Step::TakeNearby {
            object_type, count, ..
        } => format!(
            "Pick up up to {} nearby \"{object_type}\"",
            count.unwrap_or(1)
        ),
        Step::LootNearby { object_type, drop, at, .. } => {
            let whence = if at.is_some() { " around a given place" } else { "" };
            let dropping = if drop.is_empty() {
                String::new()
            } else {
                format!(" (dropping {})", drop.iter().collect::<Vec<_>>().join(", "))
            };
            match object_type {
                Some(ty) => format!("Loot nearby \"{ty}\" containers{whence}{dropping}"),
                None => format!("Loot nearby containers{whence}{dropping}"),
            }
        }
        Step::CanPut { items, require_friend, clear_m } => {
            let list = format_can_amounts(items);
            let clear_note = match clear_m {
                Some(m) if *m <= 0.0 => "; stranger check disabled".into(),
                Some(m) => format!("; clear >= {m:.0} m"),
                None => String::new(),
            };
            if *require_friend == Some(false) {
                format!("Put {list} into a jettison can at rest (friend not required{clear_note})")
            } else if clear_note.is_empty() {
                format!("Put {list} into a jettison can at rest beside a friendly ship")
            } else {
                format!("Put {list} into a jettison can at rest beside a friendly ship ({})", clear_note.trim_start_matches("; "))
            }
        }
        Step::CanTake { ball_id: Some(ball_id) } => {
            format!("Loot jettison can {ball_id} and wait for goods to arrive in cargo")
        }
        Step::CanTake { ball_id: None } => {
            "Loot the jettison can put out by this mission and wait for goods to arrive in cargo".into()
        }
        Step::WreckRound { drop, clear, avoid_zones, .. }
            if !drop.is_empty() || clear.is_some() || !avoid_zones.is_empty() =>
        {
            let base = STEP_DOCS.iter().find(|doc| doc.kind == "wreck_round").map_or("", |doc| doc.summary);
            let mut notes = Vec::new();
            if clear.is_some() {
                notes.push("clearing survivable feral packs".to_owned());
            }
            if !drop.is_empty() {
                notes.push(format!("dropping {}", drop.iter().collect::<Vec<_>>().join(", ")));
            }
            if !avoid_zones.is_empty() {
                notes.push(format!("avoiding {} zone(s)", avoid_zones.len()));
            }
            format!("{base} ({})", notes.join("; "))
        }
        Step::DuoCast { role, partner, gate_to, point, target_id, .. } => {
            let dest = if let Some(g) = gate_to {
                format!("Stargate for \"{g}\"")
            } else if let Some(p) = point {
                format!("[{:.0}, {:.0}, {:.0}]", p[0], p[1], p[2])
            } else if let Some(id) = target_id {
                format!("target_id {id}")
            } else {
                "destination".to_owned()
            };
            match role {
                crate::step::DuoCastRole::Carry => format!("Close up with \"{partner}\", verify carry weight, and cast together to {dest}"),
                crate::step::DuoCastRole::Ride => format!("Verify shield is down, close up with \"{partner}\", ride cast to {dest}, or cast after if left behind"),
            }
        }
        Step::WaitPeer { peer, mission, within_m, at_rest, system, timeout_s, .. } => {
            let mut conds = Vec::new();
            if let Some(m) = mission {
                conds.push(format!("mission \"{m}\""));
            }
            if *at_rest == Some(true) {
                conds.push("at rest".into());
            }
            if let Some(w) = within_m {
                conds.push(format!("within {w:.0} m"));
            }
            if let Some(s) = system {
                conds.push(format!("in system \"{s}\""));
            }
            let t = timeout_s.unwrap_or(crate::run_options::DEFAULT_WAIT_PEER_TIMEOUT_S);
            format!("Wait up to {t} s for peer \"{peer}\" ({})", conds.join(", "))
        }
        Step::Cast {
            gate_to: Some(g),
            refuel,
            along,
            ..
        } => format!(
            "Certify and cast to Stargate for \"{g}\"{}{}",
            with(along),
            if *refuel == Some(true) {
                " (refueling first)"
            } else {
                ""
            }
        ),
        Step::Cast {
            point: Some(p), along, ..
        } => format!(
            "Certify and cast to coordinates [{:.0}, {:.0}, {:.0}]{}",
            p[0], p[1], p[2], with(along)
        ),
        Step::Cast {
            target_id: Some(id),
            along,
            ..
        } => format!("Certify and cast to target_id {id}{}", with(along)),
        Step::LaidCast { system, point, along, .. } => {
            let to = match (system, point) {
                (Some(name), _) => format!("system \"{name}\""),
                (None, Some(p)) => format!("coordinates [{:.0}, {:.0}, {:.0}]", p[0], p[1], p[2]),
                (None, None) => "nowhere".into(),
            };
            format!("Lay 3 Cast Torches and cast to {to}{}", with(along))
        }
        Step::Jump {
            gate_to: Some(g), ..
        } => format!("Approach and jump Stargate to \"{g}\""),
        Step::Jump {
            target: Some(t), ..
        } => format!("Approach and jump {}", t.describe()),
        Step::Acquire { item, count, fit, .. } => format!(
            "Dynamically mine, refine, and print {} x{}{}",
            item,
            count.unwrap_or(1),
            if *fit == Some(true) { " (fit)" } else { "" }
        ),
        Step::Harvest {
            kind,
            stock,
            max_cuts,
            ..
        } => format!(
            "Mine \"{kind}\" asteroids with beam-corridor checks {}{}",
            stock
                .map(|s| format!("up to stock {s:.0}"))
                .unwrap_or_else(|| "until hold is full".to_owned()),
            max_cuts
                .map(|c| format!(" (max {c} cuts)"))
                .unwrap_or_default()
        ),
        Step::Craft {
            module,
            module_id,
            recipe_id,
            runs,
            keep,
            fit,
            leave,
        } => {
            let mlabel = module
                .as_ref()
                .map(ModuleTarget::describe)
                .unwrap_or_else(|| format!("module_id {}", module_id.unwrap_or(0)));
            let without = if keep.is_empty() { String::new() } else { format!(" without {}", keep.join(", ")) };
            let mode = if *leave { ", leave=true" } else { "" };
            format!(
                "Craft recipe {recipe_id} on {mlabel}{without} (runs={:?}, fit={fit}{mode})",
                runs
            )
        }
        Step::Flight(FlightTo::Home {
            system_id,
            system_name,
            point,
            refuel,
            shade,
        }) => {
            let dest = match (system_name, system_id) {
                (Some(name), Some(id)) => format!("system \"{name}\" ({id})"),
                (Some(name), None) => format!("system \"{name}\""),
                (None, Some(id)) => format!("system {id}"),
                (None, None) => "configured [fuel] home".into(),
            };
            let pt = point
                .map(|p| format!(" at [{:.0}, {:.0}, {:.0}]", p[0], p[1], p[2]))
                .unwrap_or_default();
            format!("Route home to {dest}{pt} (refuel={refuel}, shade={shade})")
        }
        Step::KiteDrill { pilot: Some(id), unarmed: Some(true), .. } => {
            format!("Unarmed kite_drill rehearsal against player pilot {id}")
        }
        Step::KiteDrill { pilot: Some(id), opportunistic: Some(true), .. } => {
            format!("Attack player pilot {id} (or qualifying unshielded target in view if gone) with kite_drill (attack_player)")
        }
        Step::KiteDrill { pilot: Some(id), .. } => {
            format!("Attack player pilot {id} with kite_drill (attack_player)")
        }
        Step::KiteDrill { hunt_players: Some(true), min_hours, lookouts, .. } => {
            let min_h = min_hours.unwrap_or(0.0);
            let hours_clause = if min_h > 0.0 {
                format!(">= {min_h:.0} h played, ")
            } else {
                String::new()
            };
            let spots = match lookouts {
                Some(spots) => format!(" across {} lookout(s)", spots.len()),
                None => String::new(),
            };
            format!(
                "Hunt qualifying player ships{spots} ({hours_clause}skip never_attack, pick fairest duel odds, attack, loot, continue) with kite_drill (attack_player)"
            )
        }
        Step::Call { command, .. } => format!("RAW CALL \"{command}\" (untyped)"),
        other => STEP_DOCS.iter().find(|doc| doc.kind == other.kind()).map_or("", |doc| doc.summary).into(),
    }
}

/// Structured offline diff between two mission documents (for reviewing tribe mission updates).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct MissionDiff {
    pub identical: bool,
    pub old_sha256: String,
    pub new_sha256: String,
    pub scopes_added: Vec<String>,
    pub scopes_removed: Vec<String>,
    pub actions_added: Vec<String>,
    pub actions_removed: Vec<String>,
    pub step_changes: Vec<String>,
}

/// Compares two normalized `Mission` documents offline, highlighting permission escalations,
/// parameter changes, and step diffs.
pub fn diff_missions(old: &Mission, new: &Mission) -> Result<MissionDiff> {
    let old_sha = mission_sha256(old)?;
    let new_sha = mission_sha256(new)?;
    let (old_scopes, old_actions) = derive_mission_permissions(&old.steps);
    let (new_scopes, new_actions) = derive_mission_permissions(&new.steps);

    let scopes_added: Vec<String> = new_scopes.difference(&old_scopes).cloned().collect();
    let scopes_removed: Vec<String> = old_scopes.difference(&new_scopes).cloned().collect();
    let actions_added: Vec<String> = new_actions.difference(&old_actions).cloned().collect();
    let actions_removed: Vec<String> = old_actions.difference(&new_actions).cloned().collect();

    let mut step_changes = Vec::new();
    let max_len = old.steps.len().max(new.steps.len());
    for i in 0..max_len {
        match (old.steps.get(i), new.steps.get(i)) {
            (Some(a), Some(b)) if a != b => {
                step_changes.push(format!(
                    "~ step {}: {} -> {}",
                    i + 1,
                    describe_step(&a.step),
                    describe_step(&b.step)
                ));
            }
            (None, Some(b)) => {
                step_changes.push(format!("+ step {}: {}", i + 1, describe_step(&b.step)));
            }
            (Some(a), None) => {
                step_changes.push(format!("- step {}: {}", i + 1, describe_step(&a.step)));
            }
            _ => {}
        }
    }

    Ok(MissionDiff {
        identical: old_sha == new_sha,
        old_sha256: old_sha,
        new_sha256: new_sha,
        scopes_added,
        scopes_removed,
        actions_added,
        actions_removed,
        step_changes,
    })
}

/// Formats a `MissionDiff` into concise plain text for review before adopting a mission update.
pub fn format_mission_diff(diff: &MissionDiff) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "Mission diff: {} -> {}\n",
        &diff.old_sha256[..12],
        &diff.new_sha256[..12]
    ));
    if diff.identical {
        out.push_str("No semantic differences.\n");
        return out;
    }
    if !diff.scopes_added.is_empty() {
        out.push_str(&format!(
            "ATTENTION - scopes added: {}\n",
            diff.scopes_added.join(", ")
        ));
    }
    if !diff.scopes_removed.is_empty() {
        out.push_str(&format!("Scopes removed: {}\n", diff.scopes_removed.join(", ")));
    }
    if !diff.actions_added.is_empty() {
        out.push_str(&format!(
            "ATTENTION - actions added: {}\n",
            diff.actions_added.join(", ")
        ));
    }
    if !diff.actions_removed.is_empty() {
        out.push_str(&format!(
            "Actions removed: {}\n",
            diff.actions_removed.join(", ")
        ));
    }
    for s in &diff.step_changes {
        out.push_str(&format!("  {s}\n"));
    }
    out
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_json_array_and_format1_object_with_requires() {
        let bare = r#"[{"do": "flight", "to": "shade"}, {"do": "wait", "seconds": 10}]"#;
        let m1 = parse_mission_doc_str(bare).unwrap();
        assert_eq!(m1.steps.len(), 2);

        let obj = r#"{
            "format": 1,
            "name": "Salves",
            "requires": {"modules": ["Emergency Printer"], "min_salves": 2},
            "steps": [{"do": "craft", "module": "Emergency Printer", "recipe_id": 121, "runs": 2}]
        }"#;
        let m2 = parse_mission_doc_str(obj).unwrap();
        assert_eq!(m2.name.as_deref(), Some("Salves"));
        assert_eq!(m2.requires.modules, vec!["Emergency Printer"]);
        assert_eq!(m2.requires.min_salves, Some(2));
        let (scopes, actions) = derive_mission_permissions(&m2.steps);
        assert!(scopes.contains("industry"));
        assert!(actions.contains("craft"));
    }

    #[test]
    fn refuses_removed_gmind_plain_text_and_legacy_allow_params_repeat() {
        let gmind = "mission \"Old\"\n---\nshade\n";
        assert!(
            parse_mission_doc_str(gmind)
                .unwrap_err()
                .to_string()
                .contains(".gmind")
        );

        let with_allow = r#"{"format": 1, "allow": {"scopes": ["observe"]}, "steps": [{"do": "wait", "seconds": 1}]}"#;
        assert!(
            parse_mission_doc_str(with_allow)
                .unwrap_err()
                .to_string()
                .contains("allow")
        );

        let with_params = r#"{"format": 1, "params": {}, "steps": [{"do": "wait", "seconds": 1}]}"#;
        assert!(
            parse_mission_doc_str(with_params)
                .unwrap_err()
                .to_string()
                .contains("params")
        );

        let with_repeat = r#"{"format": 1, "repeat": {"max_rounds": 2}, "steps": [{"do": "wait", "seconds": 1}]}"#;
        assert!(
            parse_mission_doc_str(with_repeat)
                .unwrap_err()
                .to_string()
                .contains("repeat")
        );
    }

    #[test]
    fn rejects_unicode_bidi_and_non_ascii() {
        assert!(verify_safe_ascii("hello\u{202E}world").is_err());
        assert!(verify_safe_ascii("hello\u{00E9}").is_err());
        assert!(verify_safe_ascii("plain ascii\n\t123").is_ok());
    }

    #[test]
    fn explain_and_diff_work_without_allow_blocks() {
        let m1 = parse_mission_doc_str(r#"{"name": "Shade", "steps": [{"do": "flight", "to": "shade"}, {"do": "wait", "seconds": 10}]}"#).unwrap();
        let m2 = parse_mission_doc_str(r#"{"name": "Shade", "steps": [{"do": "flight", "to": "shade"}, {"do": "wait", "seconds": 20}]}"#).unwrap();
        let explained = explain_mission(&m1, &LocalOverlay::default()).unwrap();
        assert!(explained.contains("Mission: Shade"));
        assert!(explained.contains("Scopes used:"));
        let diff = diff_missions(&m1, &m2).unwrap();
        assert!(!diff.identical);
        assert!(format_mission_diff(&diff).contains("~ step 2"));
    }

    #[test]
    fn needed_rights_includes_attack_player_when_fight_posture_widens() {
        let m = parse_mission_doc_str(r#"{"when_attacked": "fight", "steps": [{"do": "wait", "seconds": 1}]}"#).unwrap();
        let rights = m.needed_rights();
        assert!(rights.contains(&Right::Fire));
        assert!(rights.contains(&Right::AttackPlayer));
    }

    #[test]
    fn needed_rights_allows_higher_death_chance_on_leave_only_and_parameterizes_fight_threshold() {
        let leave_only = parse_mission_doc_str(
            r#"{
                "when_attacked": "leave",
                "max_death_chance": 0.15,
                "steps": [{"do": "flight", "to": "home"}]
            }"#,
        )
        .unwrap();
        let default_ov = LocalOverlay::default();
        assert_eq!(leave_only.needed_rights_for_overlay(&default_ov), vec![Right::LeaveSystem]);

        // Even with a standing defend overlay and high risk, an explicit leave-only mission needs
        // neither Fire nor AttackPlayer.
        let defend_ov = LocalOverlay {
            when_attacked: WhenAttacked::Defend,
            fight_risk_rights_above: Some(0.05),
            ..LocalOverlay::default()
        };
        assert_eq!(leave_only.needed_rights_for_overlay(&defend_ov), vec![Right::LeaveSystem]);

        // Omitting when_attacked on a leave-default overlay also needs neither Fire nor AttackPlayer.
        let omitted_leave = parse_mission_doc_str(
            r#"{"max_death_chance": 0.50, "steps": [{"do": "flight", "to": "shade"}]}"#,
        )
        .unwrap();
        assert!(omitted_leave.needed_rights_for_overlay(&default_ov).is_empty());

        // On a standing defend overlay, omitting when_attacked with risk above the threshold needs
        // Fire and AttackPlayer (unless the owner raises the threshold).
        let defend_default_thr = LocalOverlay {
            when_attacked: WhenAttacked::Defend,
            ..LocalOverlay::default()
        };
        let r = omitted_leave.needed_rights_for_overlay(&defend_default_thr);
        assert!(r.contains(&Right::Fire) && r.contains(&Right::AttackPlayer), "{r:?}");

        // Explicit when_attacked != leave always needs Fire and AttackPlayer.
        let defend_mission = parse_mission_doc_str(
            r#"{"when_attacked": "defend", "max_death_chance": 0.15, "steps": [{"do": "flight", "to": "shade"}]}"#,
        )
        .unwrap();
        let high_thr = LocalOverlay {
            fight_risk_rights_above: Some(0.50),
            ..LocalOverlay::default()
        };
        let r = defend_mission.needed_rights_for_overlay(&high_thr);
        assert!(r.contains(&Right::Fire) && r.contains(&Right::AttackPlayer), "{r:?}");

        // Attack step (NPC kite_drill) honors fight_risk_rights_above:
        // default 0.10 -> 0.15 needs Fire + AttackPlayer; 0.08 needs only Fire.
        let drill_15 = parse_mission_doc_str(
            r#"{"when_attacked": "leave", "max_death_chance": 0.15, "steps": [{"do": "kite_drill"}]}"#,
        )
        .unwrap();
        let drill_08 = parse_mission_doc_str(
            r#"{"when_attacked": "leave", "max_death_chance": 0.08, "steps": [{"do": "kite_drill"}]}"#,
        )
        .unwrap();
        assert_eq!(drill_15.needed_rights_for_overlay(&default_ov), vec![Right::Fire, Right::AttackPlayer]);
        assert_eq!(drill_08.needed_rights_for_overlay(&default_ov), vec![Right::Fire]);

        // Raising threshold to 0.25 lets 0.15 need only Fire, while 0.30 still needs AttackPlayer.
        let raised_ov = LocalOverlay {
            fight_risk_rights_above: Some(0.25),
            ..LocalOverlay::default()
        };
        assert_eq!(drill_15.needed_rights_for_overlay(&raised_ov), vec![Right::Fire]);
        let drill_30 = parse_mission_doc_str(
            r#"{"when_attacked": "leave", "max_death_chance": 0.30, "steps": [{"do": "kite_drill"}]}"#,
        )
        .unwrap();
        assert_eq!(drill_30.needed_rights_for_overlay(&raised_ov), vec![Right::Fire, Right::AttackPlayer]);

        // Lowering threshold to 0.05 pushes 0.08 over the threshold.
        let lowered_ov = LocalOverlay {
            fight_risk_rights_above: Some(0.05),
            ..LocalOverlay::default()
        };
        assert_eq!(drill_08.needed_rights_for_overlay(&lowered_ov), vec![Right::Fire, Right::AttackPlayer]);
    }

    #[test]
    fn shield_on_failure_defaults_false_and_requires_shield_right() {
        let plain = parse_mission_doc_str(r#"{"steps": [{"do": "wait", "seconds": 1}]}"#).unwrap();
        assert!(!plain.shield_on_failure);
        assert!(!plain.needed_rights().contains(&Right::Shield));

        let guarded = parse_mission_doc_str(
            r#"{"format": 1, "shield_on_failure": true, "steps": [{"do": "wait", "seconds": 1}]}"#,
        )
        .unwrap();
        assert!(guarded.shield_on_failure);
        assert!(guarded.needed_rights().contains(&Right::Shield));
    }
}

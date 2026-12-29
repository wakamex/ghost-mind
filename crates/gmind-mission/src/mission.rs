//! High-level `Mission` document supporting bare JSON arrays, `format: 1` JSON envelopes, and
//! strict ASCII plain-text `.gmind` missions with top-of-file permission blocks, bounded
//! parameters, requirements, canonical formatting, SHA-256 hashing, and plain-English explanation.

use crate::duel::WhenAttacked;
use crate::exec::dock::{DropGoods, Keep};
use crate::exec::jump::most_casts;
use crate::group_fire::{MAX_DEATH_CHANCE, MAX_ORDER_DEATH_CHANCE};
use crate::lint::{Diagnostic, Severity};
use crate::overlay::{AvoidZone, LocalOverlay};
use crate::step::{
    AssemblyTarget, CanAll, CanAmount, CategoryTarget, ClearFerals, MissionStep, ModuleTarget, Right, STEP_DOCS,
    ShipItemIdTarget, Step, Target, TypeTarget, deserialize_steps, parse_mission_values, refuse_old_field,
};
use anyhow::{Context, Result, anyhow, bail, ensure};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// Declared permission and scope ceiling at the top of a shared mission.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PermissionBlock {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub scopes: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub actions: Vec<String>,
}

impl PermissionBlock {
    pub fn is_empty(&self) -> bool {
        self.scopes.is_empty() && self.actions.is_empty()
    }

    /// What these steps need.
    pub fn of(steps: &[MissionStep]) -> Self {
        let (scopes, actions) = derive_mission_permissions(steps);
        Self { scopes: scopes.into_iter().collect(), actions: actions.into_iter().collect() }
    }

    /// Refuses steps that need more than this.
    pub(crate) fn cover(&self, steps: &[MissionStep]) -> Result<()> {
        let exceeded: BTreeSet<_> = self.exceeded_by(steps).into_iter().map(|error| error.message).collect();
        ensure!(exceeded.is_empty(), "{}", Vec::from_iter(exceeded).join("; "));
        Ok(())
    }

    /// An error for each step that needs more than this.
    fn exceeded_by(&self, steps: &[MissionStep]) -> Vec<Diagnostic> {
        let mut exceeded = Vec::new();
        for (idx, ms) in steps.iter().enumerate() {
            let kind = ms.step.kind();
            let action = ms.step.action();
            let what = match &ms.step {
                Step::Call { command, .. } => format!("{kind} {command}"),
                _ => action.to_owned(),
            };
            let mut add = |code: &str, message: String| {
                exceeded.push(Diagnostic { severity: Severity::Error, step: Some(idx), code: code.into(), message });
            };
            for scope in step_required_scopes(&ms.step) {
                if !self.scopes.iter().any(|declared| declared == scope) {
                    let lacks = "which is not granted by the top allow scopes block";
                    add("permission_exceeded", format!("step {what} requires scope \"{scope}\", {lacks}"));
                }
            }
            let must_declare = action == "attack_player";
            if (must_declare || !self.actions.is_empty()) && !self.actions.iter().any(|declared| declared == action) {
                add("action_not_allowed", format!("step action \"{action}\" is not listed in the top allow actions block"));
            }
        }
        exceeded
    }
}

/// Supported parameter types for parameterized tribe mission templates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ParamType {
    Number,
    Seconds,
    Integer,
    String,
    Bool,
}

impl ParamType {
    pub fn parse_label(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "number" | "f64" | "float" => Ok(Self::Number),
            "seconds" | "secs" | "s" => Ok(Self::Seconds),
            "integer" | "int" | "u64" => Ok(Self::Integer),
            "string" | "str" => Ok(Self::String),
            "bool" | "boolean" => Ok(Self::Bool),
            other => bail!("unknown parameter type \"{other}\""),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Number => "number",
            Self::Seconds => "seconds",
            Self::Integer => "integer",
            Self::String => "string",
            Self::Bool => "bool",
        }
    }
}

/// One typed, bounded parameter declared in a mission header.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ParamSpec {
    #[serde(rename = "type")]
    pub kind: ParamType,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max: Option<f64>,
}

impl ParamSpec {
    /// Validates a string value against this parameter's type and optional numeric bounds.
    pub fn validate_value(&self, name: &str, raw: &str) -> Result<String> {
        let trimmed = raw.trim();
        match self.kind {
            ParamType::Number | ParamType::Seconds => {
                let cleaned = trimmed.strip_suffix('s').unwrap_or(trimmed);
                let val: f64 = cleaned
                    .parse()
                    .with_context(|| format!("parameter `{name}` expects a number, got \"{raw}\""))?;
                if !val.is_finite() {
                    bail!("parameter `{name}` must be finite");
                }
                if let Some(min) = self.min
                    && val < min
                {
                    bail!("parameter `{name}` value {val} is below minimum {min}");
                }
                if let Some(max) = self.max
                    && val > max
                {
                    bail!("parameter `{name}` value {val} exceeds maximum {max}");
                }
                Ok(val.to_string())
            }
            ParamType::Integer => {
                let (val_f64, canonical) = if let Ok(val) = trimmed.parse::<i64>() {
                    (val as f64, val.to_string())
                } else if let Ok(val) = trimmed.parse::<u64>() {
                    (val as f64, val.to_string())
                } else {
                    bail!("parameter `{name}` expects an integer, got \"{raw}\"");
                };
                if let Some(min) = self.min
                    && val_f64 < min
                {
                    bail!("parameter `{name}` value {canonical} is below minimum {min}");
                }
                if let Some(max) = self.max
                    && val_f64 > max
                {
                    bail!("parameter `{name}` value {canonical} exceeds maximum {max}");
                }
                Ok(canonical)
            }
            ParamType::Bool => match trimmed {
                "true" | "false" => Ok(trimmed.to_owned()),
                other => bail!("parameter `{name}` expects true or false, got \"{other}\""),
            },
            ParamType::String => {
                if trimmed.is_empty() {
                    bail!("parameter `{name}` must not be empty");
                }
                Ok(trimmed.to_owned())
            }
        }
    }
}

/// Ship and cargo requirements checked before executing step 1.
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

/// Mission-level repeat policy: loops all steps of a mission until a target item amount is
/// reached, `max_rounds` completes, or a safety/resource stop condition trips.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MissionRepeat {
    /// Plain item/good name to check in cargo between rounds (e.g. `"Pyroxene"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub until_item: Option<String>,
    /// Target quantity/kg of `until_item` to reach before ending cleanly.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub until_amount: Option<f64>,
    /// Optional hard cap on completed rounds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_rounds: Option<usize>,
    /// Optional minimum salve count required to start another round.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_salves: Option<u32>,
}

/// Complete mission representation shared across bare JSON arrays, `format: 1` JSON envelopes,
/// and strict ASCII plain-text `.gmind` files.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Mission {
    #[serde(default = "default_format")]
    pub format: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(required)]
    pub allow: Option<PermissionBlock>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub params: BTreeMap<String, ParamSpec>,
    #[serde(default, skip_serializing_if = "Requirements::is_empty")]
    pub requires: Requirements,
    /// Optional mission-level repeat policy over all steps in this mission.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repeat: Option<MissionRepeat>,
    /// Optional fight-back policy (`"leave"`, `"defend"`, or `"fight"`) that applies only while
    /// this mission (or its steps) flies, overriding `overlay.toml`, and ends automatically with
    /// the mission (including on failure or restart).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub when_attacked: Option<WhenAttacked>,
    /// Optional `group_fire` death-chance limit (`0.0..=1.0`) that applies only while this mission
    /// (or its steps) flies, overriding `overlay.toml`, and ends automatically with the mission
    /// (including on failure or restart).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_death_chance: Option<f64>,
    /// Additional avoid zones carried by this mission (merged with `overlay.toml` while the mission runs).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub avoid_zones: Vec<AvoidZone>,
    #[serde(deserialize_with = "deserialize_steps")]
    #[schemars(with = "Vec<Step>")]
    pub steps: Vec<MissionStep>,
}

impl Mission {
    /// A mission of these steps that declares what they need, as a mission file has to.
    pub fn declaring(steps: Vec<MissionStep>) -> Self {
        Self {
            format: 1,
            name: None,
            description: None,
            allow: Some(PermissionBlock::of(&steps)),
            params: BTreeMap::new(),
            requires: Requirements::default(),
            repeat: None,
            when_attacked: None,
            max_death_chance: None,
            avoid_zones: Vec::new(),
            steps,
        }
    }

    /// Special rights required by this mission when shared via comms: the union of step rights,
    /// plus `Fire` and `AttackPlayer` whenever mission-level fight settings widen combat posture
    /// (`when_attacked != Leave` or `max_death_chance > MAX_DEATH_CHANCE`).
    pub fn needed_rights(&self) -> Vec<Right> {
        let mut rights = Right::needed_by(&self.steps);
        let widens_fight = self.when_attacked.is_some_and(|w| w != WhenAttacked::Leave)
            || self.max_death_chance.is_some_and(|v| v > MAX_DEATH_CHANCE);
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

    /// Refuses a mission whose steps need more than it declares, or that declares nothing.
    pub fn check_allow(&self) -> Result<()> {
        match &self.allow {
            Some(allow) => allow.cover(&self.steps),
            None => undeclared(&self.steps).map_or(Ok(()), |why| bail!(why)),
        }
    }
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

/// Parses a mission from JSON (bare array or `format: 1` object) or strict ASCII plain-text
/// `.gmind` format, optionally binding `param` overrides.
pub fn parse_mission_with_params(
    input: &str,
    param_overrides: &BTreeMap<String, String>,
) -> Result<Mission> {
    verify_safe_ascii(input)?;
    let trimmed = input.trim_start();
    if trimmed.starts_with('[') {
        if !param_overrides.is_empty() {
            bail!("bare JSON array missions do not declare parameters");
        }
        let raw: Value = serde_json::from_str(input).context("mission is not valid JSON")?;
        let arr = raw
            .as_array()
            .context("mission must be a JSON array of step objects")?;
        let steps = parse_mission_values(arr)?;
        return Ok(Mission {
            format: 1,
            name: None,
            description: None,
            allow: None,
            params: BTreeMap::new(),
            requires: Requirements::default(),
            repeat: None,
            when_attacked: None,
            max_death_chance: None,
            avoid_zones: Vec::new(),
            steps,
        });
    }
    if trimmed.starts_with('{') {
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
            allow: Option<PermissionBlock>,
            #[serde(default)]
            params: BTreeMap<String, ParamSpec>,
            #[serde(default)]
            requires: Requirements,
            #[serde(default)]
            repeat: Option<MissionRepeat>,
            #[serde(default)]
            when_attacked: Option<WhenAttacked>,
            #[serde(default)]
            max_death_chance: Option<f64>,
            #[serde(default)]
            avoid_zones: Vec<AvoidZone>,
            steps: Vec<Value>,
        }

        let mut raw: RawJsonMission =
            serde_json::from_str(input).context("parsing format: 1 JSON mission")?;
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
        validate_param_overrides(&raw.params, param_overrides)?;
        if !raw.params.is_empty() {
            let bound = resolve_params(&raw.params, param_overrides)?;
            for step in &mut raw.steps {
                replace_value_placeholders(step, &raw.params, &bound);
            }
        }
        let steps = parse_mission_values(&raw.steps)?;
        return Ok(Mission {
            format: raw.format,
            name: raw.name,
            description: raw.description,
            allow: raw.allow,
            params: raw.params,
            requires: raw.requires,
            repeat: raw.repeat,
            when_attacked: raw.when_attacked,
            max_death_chance: raw.max_death_chance,
            avoid_zones: raw.avoid_zones,
            steps,
        });
    }
    let (body, _sig) = crate::signature::split_signed_mission_text(input)?;
    parse_plain_text_mission(body, param_overrides)
}

/// Parses a mission from string with default parameter values.
pub fn parse_mission_doc_str(input: &str) -> Result<Mission> {
    parse_mission_with_params(input, &BTreeMap::new())
}

/// Reads and parses a mission file (`.json` or `.gmind`) from disk.
pub fn parse_mission_doc_file(
    path: &Path,
    param_overrides: &BTreeMap<String, String>,
) -> Result<Mission> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("reading mission file {}", path.display()))?;
    parse_mission_with_params(&text, param_overrides)
        .with_context(|| format!("parsing mission file {}", path.display()))
}

fn validate_param_overrides(
    declared: &BTreeMap<String, ParamSpec>,
    overrides: &BTreeMap<String, String>,
) -> Result<()> {
    for key in overrides.keys() {
        if !declared.contains_key(key) {
            bail!("unknown parameter `{key}` (not declared by mission)");
        }
    }
    Ok(())
}

fn resolve_params(
    declared: &BTreeMap<String, ParamSpec>,
    overrides: &BTreeMap<String, String>,
) -> Result<BTreeMap<String, String>> {
    validate_param_overrides(declared, overrides)?;
    let mut out = BTreeMap::new();
    for (name, spec) in declared {
        let raw = overrides
            .get(name)
            .or(spec.default.as_ref())
            .with_context(|| format!("missing required parameter `{name}` (pass --param {name}=VALUE)"))?;
        let checked = spec.validate_value(name, raw)?;
        out.insert(name.clone(), checked);
    }
    Ok(out)
}

fn replace_value_placeholders(
    val: &mut Value,
    declared: &BTreeMap<String, ParamSpec>,
    bound: &BTreeMap<String, String>,
) {
    match val {
        Value::String(s) => {
            if let Some(name) = s.strip_prefix('$')
                && let Some(spec) = declared.get(name)
                && let Some(rep) = bound.get(name)
            {
                match spec.kind {
                    ParamType::Integer => {
                        if let Ok(n) = rep.parse::<u64>() {
                            *val = Value::Number(serde_json::Number::from(n));
                        } else if let Ok(n) = rep.parse::<i64>() {
                            *val = Value::Number(serde_json::Number::from(n));
                        }
                    }
                    ParamType::Number | ParamType::Seconds => {
                        if let Ok(n) = rep.parse::<f64>()
                            && let Some(num) = serde_json::Number::from_f64(n)
                        {
                            *val = Value::Number(num);
                        }
                    }
                    ParamType::Bool => {
                        if rep == "true" {
                            *val = Value::Bool(true);
                        } else if rep == "false" {
                            *val = Value::Bool(false);
                        }
                    }
                    ParamType::String => {
                        *s = rep.clone();
                    }
                }
            }
        }
        Value::Array(items) => {
            for item in items {
                replace_value_placeholders(item, declared, bound);
            }
        }
        Value::Object(map) => {
            for v in map.values_mut() {
                replace_value_placeholders(v, declared, bound);
            }
        }
        _ => {}
    }
}

fn parse_plain_text_mission(
    input: &str,
    param_overrides: &BTreeMap<String, String>,
) -> Result<Mission> {
    let mut format = 1u32;
    let mut name: Option<String> = None;
    let mut description: Option<String> = None;
    let mut allow = PermissionBlock::default();
    let mut saw_allow = false;
    let mut params: BTreeMap<String, ParamSpec> = BTreeMap::new();
    let mut requires = Requirements::default();
    let mut when_attacked: Option<WhenAttacked> = None;
    let mut max_death_chance: Option<f64> = None;
    let mut avoid_zones: Vec<AvoidZone> = Vec::new();
    let mut body_lines: Vec<(usize, String)> = Vec::new();
    let mut in_body = false;

    for (line_idx, raw_line) in input.lines().enumerate() {
        let line_no = line_idx + 1;
        let stripped = strip_comment(raw_line).trim();
        if stripped.is_empty() {
            continue;
        }
        if !in_body && stripped == "---" {
            in_body = true;
            continue;
        }
        if !in_body && is_header_directive(stripped) {
            parse_header_line(
                stripped,
                line_no,
                &mut format,
                &mut name,
                &mut description,
                &mut allow,
                &mut saw_allow,
                &mut params,
                &mut requires,
                &mut when_attacked,
                &mut max_death_chance,
                &mut avoid_zones,
            )?;
        } else {
            in_body = true;
            body_lines.push((line_no, stripped.to_owned()));
        }
    }

    if format != 1 {
        bail!("unsupported mission format {format}; expected 1");
    }

    let bound = resolve_params(&params, param_overrides)?;
    let mut steps = Vec::with_capacity(body_lines.len());
    for (line_no, line) in body_lines {
        let step = parse_plain_step(&line, &bound)
            .with_context(|| format!("plain-text mission line {line_no}: `{line}`"))?;
        steps.push(MissionStep::new(step));
    }

    Ok(Mission {
        format,
        name,
        description,
        allow: if saw_allow { Some(allow) } else { None },
        params,
        requires,
        repeat: None,
        when_attacked,
        max_death_chance,
        avoid_zones,
        steps,
    })
}

fn is_header_directive(line: &str) -> bool {
    let first = line.split_whitespace().next().unwrap_or("");
    matches!(
        first,
        "mission"
            | "description"
            | "format"
            | "allow"
            | "require"
            | "param"
            | "when_attacked"
            | "max_death_chance"
            | "avoid"
    )
}

#[allow(clippy::too_many_arguments)]
fn parse_header_line(
    line: &str,
    line_no: usize,
    format: &mut u32,
    name: &mut Option<String>,
    description: &mut Option<String>,
    allow: &mut PermissionBlock,
    saw_allow: &mut bool,
    params: &mut BTreeMap<String, ParamSpec>,
    requires: &mut Requirements,
    when_attacked: &mut Option<WhenAttacked>,
    max_death_chance: &mut Option<f64>,
    avoid_zones: &mut Vec<AvoidZone>,
) -> Result<()> {
    let tokens = tokenize(line).with_context(|| format!("line {line_no}"))?;
    match tokens.first().map(String::as_str) {
        Some("mission") => {
            if tokens.len() != 2 {
                bail!("line {line_no}: expected `mission \"Name\"`");
            }
            *name = Some(tokens[1].clone());
        }
        Some("description") => {
            if tokens.len() != 2 {
                bail!("line {line_no}: expected `description \"Text\"`");
            }
            *description = Some(tokens[1].clone());
        }
        Some("format") => {
            if tokens.len() != 2 {
                bail!("line {line_no}: expected `format 1`");
            }
            *format = tokens[1]
                .parse()
                .with_context(|| format!("line {line_no}: invalid format version"))?;
        }
        Some("allow") => {
            *saw_allow = true;
            if tokens.len() < 3 {
                bail!("line {line_no}: expected `allow scopes ...` or `allow actions ...`");
            }
            let items = parse_comma_list(&tokens[2..]);
            match tokens[1].as_str() {
                "scopes" | "scope" => {
                    for s in items {
                        if !allow.scopes.contains(&s) {
                            allow.scopes.push(s);
                        }
                    }
                }
                "actions" | "action" => {
                    for a in items {
                        if !allow.actions.contains(&a) {
                            allow.actions.push(a);
                        }
                    }
                }
                other => bail!("line {line_no}: unknown allow target \"{other}\"; expected scopes or actions"),
            }
        }
        Some("require") => {
            if tokens.len() < 3 {
                bail!("line {line_no}: invalid require directive");
            }
            match tokens[1].as_str() {
                "module" => {
                    if tokens.len() != 3 {
                        bail!("line {line_no}: expected `require module \"Type Name\"`");
                    }
                    requires.modules.push(tokens[2].clone());
                }
                "salves" => {
                    let raw = if tokens[2] == ">=" && tokens.len() == 4 {
                        &tokens[3]
                    } else if tokens.len() == 3 {
                        &tokens[2]
                    } else {
                        bail!("line {line_no}: expected `require salves >= N`");
                    };
                    requires.min_salves = Some(raw.parse().context("invalid salve count")?);
                }
                "fuel" => {
                    let raw = if tokens[2] == ">=" && tokens.len() == 4 {
                        &tokens[3]
                    } else if tokens.len() == 3 {
                        &tokens[2]
                    } else {
                        bail!("line {line_no}: expected `require fuel >= N`");
                    };
                    requires.min_fuel = Some(raw.parse().context("invalid fuel amount")?);
                }
                other => bail!("line {line_no}: unknown require target \"{other}\"; expected module, salves, or fuel"),
            }
        }
        Some("param") => {
            parse_param_directive(line, line_no, params)?;
        }
        Some("when_attacked") => {
            if tokens.len() != 2 {
                bail!("line {line_no}: expected `when_attacked leave|defend|fight`");
            }
            *when_attacked = Some(
                WhenAttacked::parse_label(&tokens[1])
                    .with_context(|| format!("line {line_no}"))?,
            );
        }
        Some("max_death_chance") => {
            if tokens.len() != 2 {
                bail!("line {line_no}: expected `max_death_chance <0.0..=1.0>`");
            }
            let limit: f64 = tokens[1]
                .parse()
                .with_context(|| format!("line {line_no}: invalid max_death_chance"))?;
            if !limit.is_finite() || !(0.0..=MAX_ORDER_DEATH_CHANCE).contains(&limit) {
                bail!(
                    "line {line_no}: mission max_death_chance must be between 0.0 and {}, got {limit}",
                    MAX_ORDER_DEATH_CHANCE
                );
            }
            *max_death_chance = Some(limit);
        }
        Some("avoid") => {
            if tokens.len() != 6 && tokens.len() != 7 {
                bail!("line {line_no}: expected `avoid \"Name\" x y z radius_m [system=ID]`");
            }
            let zone_name = tokens[1].clone();
            let position = [
                tokens[2].parse().with_context(|| format!("line {line_no}: invalid avoid x"))?,
                tokens[3].parse().with_context(|| format!("line {line_no}: invalid avoid y"))?,
                tokens[4].parse().with_context(|| format!("line {line_no}: invalid avoid z"))?,
            ];
            let radius_m: f64 = tokens[5]
                .parse()
                .with_context(|| format!("line {line_no}: invalid avoid radius_m"))?;
            let solar_system_id = if let Some(tok) = tokens.get(6) {
                let raw = tok
                    .strip_prefix("system=")
                    .with_context(|| format!("line {line_no}: expected system=ID, got \"{tok}\""))?;
                Some(raw.parse().with_context(|| format!("line {line_no}: invalid system ID"))?)
            } else {
                None
            };
            avoid_zones.push(AvoidZone { name: zone_name, solar_system_id, position, radius_m });
        }
        other => bail!("line {line_no}: unknown header directive {other:?}"),
    }
    Ok(())
}

/// Parses `param name: type [= default] [[min..max]]`.
fn parse_param_directive(
    line: &str,
    line_no: usize,
    params: &mut BTreeMap<String, ParamSpec>,
) -> Result<()> {
    let rest = line
        .strip_prefix("param")
        .context("missing param keyword")?
        .trim();
    let (lhs, rhs) = rest
        .split_once(':')
        .with_context(|| format!("line {line_no}: expected `param name: type [= default] [min..max]`"))?;
    let pname = lhs.trim();
    if pname.is_empty()
        || !pname
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_')
    {
        bail!("line {line_no}: invalid parameter name \"{pname}\"");
    }

    let mut rhs = rhs.trim();
    let mut min = None;
    let mut max = None;
    if let Some(open) = rhs.rfind('[') {
        let close = rhs
            .rfind(']')
            .with_context(|| format!("line {line_no}: unclosed range bracket in param"))?;
        if close > open {
            let range_str = &rhs[open + 1..close];
            let (lo, hi) = range_str
                .split_once("..")
                .with_context(|| format!("line {line_no}: expected [min..max] range"))?;
            if !lo.trim().is_empty() {
                min = Some(lo.trim().parse().context("invalid param min")?);
            }
            if !hi.trim().is_empty() {
                max = Some(hi.trim().parse().context("invalid param max")?);
            }
            rhs = rhs[..open].trim();
        }
    }

    let (type_part, default) = match rhs.split_once('=') {
        Some((t, d)) => {
            let d = d.trim();
            let unquoted = d
                .strip_prefix('"')
                .and_then(|s| s.strip_suffix('"'))
                .unwrap_or(d);
            (t.trim(), Some(unquoted.to_owned()))
        }
        None => (rhs, None),
    };

    let kind = ParamType::parse_label(type_part)?;
    let spec = ParamSpec {
        kind,
        default,
        min,
        max,
    };
    if let Some(ref def) = spec.default {
        spec.validate_value(pname, def)
            .with_context(|| format!("line {line_no}: invalid default for param `{pname}`"))?;
    }
    if params.insert(pname.to_owned(), spec).is_some() {
        bail!("line {line_no}: duplicate param `{pname}`");
    }
    Ok(())
}

fn parse_plain_step(line: &str, bound: &BTreeMap<String, String>) -> Result<Step> {
    let raw_tokens = tokenize(line)?;
    if raw_tokens.is_empty() {
        bail!("empty step");
    }
    let tokens: Vec<String> = raw_tokens
        .into_iter()
        .map(|tok| expand_param_token(&tok, bound))
        .collect::<Result<Vec<_>>>()?;

    match tokens[0].as_str() {
        "travel" => {
            let mut target = None;
            let mut point = None;
            let mut gap = None;
            let mut shade = None;
            let mut i = 1;
            while i < tokens.len() {
                let tok = tokens[i].as_str();
                if tok == "shade" {
                    shade = Some(true);
                    i += 1;
                } else if let Some(v) = tok.strip_prefix("gap=") {
                    gap = Some(v.parse().context("invalid gap")?);
                    i += 1;
                } else if let Some(cat) = tok.strip_prefix("category:") {
                    target = Some(Target::ByCategory(CategoryTarget {
                        category: cat.to_owned(),
                        max_distance: None,
                    }));
                    i += 1;
                } else if let Some(ty) = tok.strip_prefix("type:") {
                    target = Some(Target::ByType(TypeTarget {
                        type_name: ty.to_owned(),
                        max_distance: None,
                    }));
                    i += 1;
                } else if let Some(asm) = tok.strip_prefix("assembly:") {
                    target = Some(Target::ByAssembly(AssemblyTarget {
                        assembly: asm.to_owned(),
                        ship_item_id: None,
                        max_distance: None,
                    }));
                    i += 1;
                } else if let Some(sid) = tok.strip_prefix("ship_item_id:") {
                    target = Some(Target::ByShipItemId(ShipItemIdTarget {
                        ship_item_id: sid.parse().context("invalid ship_item_id")?,
                        max_distance: None,
                    }));
                    i += 1;
                } else if tok == "point" {
                    if i + 3 >= tokens.len() {
                        bail!("travel point requires x y z");
                    }
                    point = Some([
                        tokens[i + 1].parse().context("invalid x")?,
                        tokens[i + 2].parse().context("invalid y")?,
                        tokens[i + 3].parse().context("invalid z")?,
                    ]);
                    i += 4;
                } else {
                    bail!("unknown travel token \"{tok}\"");
                }
            }
            Ok(Step::Travel {
                target,
                point,
                gap,
                shade,
            })
        }
        "route" => {
            if tokens.get(1).map(String::as_str) == Some("outside") {
                let mut gap = None;
                for tok in &tokens[2..] {
                    if let Some(v) = tok.strip_prefix("gap=") {
                        gap = Some(v.parse().context("invalid gap")?);
                    } else {
                        bail!("unknown route token \"{tok}\"");
                    }
                }
                Ok(Step::Route { point: None, outside: true, gap })
            } else {
                if tokens.len() < 4 {
                    bail!("route requires `outside [gap=N]` or `x y z [gap=N]`");
                }
                let point = [
                    tokens[1].parse().context("invalid x")?,
                    tokens[2].parse().context("invalid y")?,
                    tokens[3].parse().context("invalid z")?,
                ];
                let mut gap = None;
                for tok in &tokens[4..] {
                    if let Some(v) = tok.strip_prefix("gap=") {
                        gap = Some(v.parse().context("invalid gap")?);
                    } else {
                        bail!("unknown route token \"{tok}\"");
                    }
                }
                Ok(Step::Route { point: Some(point), outside: false, gap })
            }
        }
        "shade" => {
            let mut radius = None;
            let mut clearance = None;
            for tok in &tokens[1..] {
                if let Some(v) = tok.strip_prefix("radius=") {
                    radius = Some(v.parse().context("invalid radius")?);
                } else if let Some(v) = tok.strip_prefix("clearance=") {
                    clearance = Some(v.parse().context("invalid clearance")?);
                } else {
                    bail!("unknown shade token \"{tok}\"");
                }
            }
            Ok(Step::Shade { radius, clearance })
        }
        "wait" => {
            if tokens.len() != 2 {
                bail!("wait requires one duration (for example `wait 30` or `wait 30s`)");
            }
            let raw = tokens[1].strip_suffix('s').unwrap_or(&tokens[1]);
            let seconds: f64 = raw.parse().context("invalid wait duration")?;
            Ok(Step::Wait { seconds })
        }
        "recharge" => {
            if tokens.len() != 2 {
                bail!("recharge requires target MJ (for example `recharge 200`)");
            }
            let to: f64 = tokens[1].parse().context("invalid recharge target")?;
            Ok(Step::Recharge { to })
        }
        "use" => {
            if tokens.len() != 2 {
                bail!("use requires one item type (for example `use \"Thermal Salve\"`)");
            }
            Ok(Step::Use {
                item_type: tokens[1].clone(),
            })
        }
        "refuel" => {
            let mut amount = None;
            for tok in &tokens[1..] {
                if let Some(v) = tok.strip_prefix("amount=") {
                    amount = Some(v.parse().context("invalid amount")?);
                } else {
                    bail!("unknown refuel token \"{tok}\"");
                }
            }
            Ok(Step::Refuel {
                amount,
                fuel_type: None,
                floor_kg: None,
                to_kg: None,
            })
        }
        "dock" => {
            if tokens.len() < 2 {
                bail!("dock requires target (for example `dock type:\"Access Dock\"` or `dock assembly:\"Depot Hull\"`)");
            }
            let target = parse_plain_target(&tokens[1], "dock")?;
            let mut take = false;
            let mut stay = false;
            for tok in &tokens[2..] {
                match tok.as_str() {
                    "take" => take = true,
                    "stay" => stay = true,
                    other => bail!("unknown dock token \"{other}\""),
                }
            }
            Ok(Step::Dock { target, take, stay })
        }
        "undock" => {
            if tokens.len() != 1 {
                bail!("undock takes no arguments");
            }
            Ok(Step::Undock {})
        }
        "board_ship" => {
            if tokens.len() != 2 {
                bail!("board_ship requires target (for example `board_ship assembly:\"Depot Hull\"`)");
            }
            let target = parse_plain_target(&tokens[1], "board_ship")?;
            Ok(Step::BoardShip { target })
        }
        "set_assembly_power" => {
            if tokens.len() < 2 || tokens.len() > 3 {
                bail!("set_assembly_power requires target and optional on|off");
            }
            let target = parse_plain_target(&tokens[1], "set_assembly_power")?;
            let on = match tokens.get(2).map(String::as_str) {
                None | Some("on") | Some("true") | Some("on=true") => true,
                Some("off") | Some("false") | Some("on=false") => false,
                Some(other) => bail!("unknown set_assembly_power token \"{other}\""),
            };
            Ok(Step::SetAssemblyPower { target, on })
        }
        "set_assembly_module_online" => {
            if tokens.len() < 3 || tokens.len() > 4 {
                bail!("set_assembly_module_online requires target, module name, and optional online|offline");
            }
            let target = parse_plain_target(&tokens[1], "set_assembly_module_online")?;
            let module = ModuleTarget::ByName(tokens[2].clone());
            let online = match tokens.get(3).map(String::as_str) {
                None | Some("online") | Some("true") | Some("online=true") => true,
                Some("offline") | Some("false") | Some("online=false") => false,
                Some(other) => bail!("unknown set_assembly_module_online token \"{other}\""),
            };
            Ok(Step::SetAssemblyModuleOnline {
                target,
                module,
                online,
            })
        }
        "install" => {
            if tokens.len() != 2 {
                bail!("install requires one module type");
            }
            Ok(Step::Install {
                module_type: Some(tokens[1].clone()),
                from_module: None,
                section_id: None,
                spot: None,
            })
        }
        "install_exterior" => {
            if tokens.len() < 2 || tokens.len() > 3 {
                bail!("install_exterior requires module type and optional facing=SIDE");
            }
            let mut facing = None;
            if let Some(tok) = tokens.get(2) {
                if let Some(f) = tok.strip_prefix("facing=") {
                    facing = Some(f.to_owned());
                } else {
                    bail!("unknown install_exterior token \"{tok}\"");
                }
            }
            Ok(Step::InstallExterior {
                module_type: tokens[1].clone(),
                facing,
                section_id: None,
                spot: None,
            })
        }
        "uninstall" => {
            if tokens.len() != 2 {
                bail!("uninstall requires one module type or module_id=ID");
            }
            if let Some(id) = tokens[1].strip_prefix("module_id=") {
                let id: u64 = id.parse().context("uninstall module_id must be an integer")?;
                Ok(Step::Uninstall {
                    module_type: None,
                    module_id: Some(id),
                })
            } else {
                Ok(Step::Uninstall {
                    module_type: Some(tokens[1].clone()),
                    module_id: None,
                })
            }
        }
        "online" | "offline" => {
            if tokens.len() != 2 {
                bail!("{} requires one module type", tokens[0]);
            }
            Ok(Step::SetModuleOnline {
                module: ModuleTarget::ByName(tokens[1].clone()),
                online: tokens[0] == "online",
            })
        }
        "set_module_online" => {
            if tokens.len() < 2 || tokens.len() > 3 {
                bail!("set_module_online requires module name and optional on|off / online=BOOL");
            }
            let online = match tokens.get(2).map(String::as_str) {
                None | Some("on") | Some("online=true") => true,
                Some("off") | Some("online=false") => false,
                Some(other) => bail!("unknown set_module_online token \"{other}\""),
            };
            Ok(Step::SetModuleOnline {
                module: ModuleTarget::ByName(tokens[1].clone()),
                online,
            })
        }
        "rename_ship" => {
            let [_, name] = tokens.as_slice() else {
                bail!("rename_ship requires one name (for example `rename_ship \"Example\"`)");
            };
            Ok(Step::RenameShip { name: name.clone() })
        }
        "shield" => match tokens.as_slice() {
            [_, to] if to == "up" || to == "down" => {
                Ok(Step::Shield { up: to == "up", beside_parked: None })
            }
            [_, to, flag] if to == "down" && flag == "beside_parked" => {
                Ok(Step::Shield { up: false, beside_parked: Some(true) })
            }
            _ => bail!("shield goes up or down (for example `shield up` or `shield down beside_parked`)"),
        },
        "take_nearby" => {
            if tokens.len() < 2 {
                bail!("take_nearby requires an object type");
            }
            let mut count = None;
            let mut radius = None;
            for tok in &tokens[2..] {
                if let Some(v) = tok.strip_prefix("count=") {
                    count = Some(v.parse().context("invalid count")?);
                } else if let Some(v) = tok.strip_prefix("radius=") {
                    radius = Some(v.parse().context("invalid radius")?);
                } else {
                    bail!("unknown take_nearby token \"{tok}\"");
                }
            }
            Ok(Step::TakeNearby {
                object_type: tokens[1].clone(),
                count,
                radius,
            })
        }
        "loot_nearby" => {
            let mut object_type = None;
            let mut radius = None;
            let mut room = None;
            let mut keep = Keep::default();
            let mut drop = DropGoods::default();
            for tok in &tokens[1..] {
                if let Some(v) = tok.strip_prefix("type=") {
                    object_type = Some(v.to_owned());
                } else if let Some(v) = tok.strip_prefix("radius=") {
                    radius = Some(v.parse().context("invalid radius")?);
                } else if let Some(v) = tok.strip_prefix("room=") {
                    room = Some(v.parse().context("invalid room")?);
                } else if let Some(v) = tok.strip_prefix("keep=") {
                    keep = parse_amounts("keep", v)?.try_into()?;
                } else if let Some(v) = tok.strip_prefix("drop=") {
                    drop = parse_goods_list(v).try_into()?;
                } else {
                    bail!("unknown loot_nearby token \"{tok}\"");
                }
            }
            Ok(Step::LootNearby {
                object_type,
                radius,
                room,
                keep,
                drop,
            })
        }
        "can_put" => {
            let mut items = BTreeMap::new();
            let mut require_friend = None;
            for tok in &tokens[1..] {
                if let Some(v) = tok.strip_prefix("items=") {
                    items = parse_can_amounts(v)?;
                } else if let Some(v) = tok.strip_prefix("require_friend=") {
                    require_friend = Some(v.parse().context("invalid require_friend")?);
                } else {
                    bail!("unknown can_put token \"{tok}\"");
                }
            }
            let step = Step::CanPut { items, require_friend };
            step.validate_can()?;
            Ok(step)
        }
        "can_take" => {
            if tokens.len() != 2 {
                bail!("can_take requires one ball_id (e.g. can_take 9000000000000000001)");
            }
            let ball_id = tokens[1]
                .strip_prefix("ball_id=")
                .unwrap_or(tokens[1].as_str())
                .to_owned();
            let step = Step::CanTake { ball_id: Some(ball_id) };
            step.validate_can()?;
            Ok(step)
        }
        "cast" => {
            let mut gate_to = None;
            let mut point = None;
            let mut refuel = None;
            let mut along = Vec::new();
            let mut i = 1;
            while i < tokens.len() {
                let tok = tokens[i].as_str();
                if let Some(g) = tok
                    .strip_prefix("gate_to:")
                    .or_else(|| tok.strip_prefix("gate_to="))
                {
                    gate_to = Some(g.to_owned());
                    i += 1;
                } else if let Some(name) = tok.strip_prefix("along=").or_else(|| tok.strip_prefix("along:")) {
                    along.push(name.to_owned());
                    i += 1;
                } else if tok == "refuel" {
                    refuel = Some(true);
                    i += 1;
                } else if tok == "point" {
                    point = Some(parse_plain_point(&tokens[i + 1..])?);
                    i += 4;
                } else {
                    bail!("unknown cast token \"{tok}\"");
                }
            }
            Ok(Step::Cast {
                target_id: None,
                point,
                gate_to,
                refuel,
                along,
            })
        }
        "laid_cast" => {
            let (mut system, mut point, mut along) = (None, None, Vec::new());
            let mut size_ls = None;
            let mut beside_parked = None;
            let mut one_way = None;
            let mut min_chance = None;
            let mut i = 1;
            while i < tokens.len() {
                let tok = tokens[i].as_str();
                let value = |key: &str| tok.strip_prefix(key).and_then(|rest| rest.strip_prefix(['=', ':']));
                if let Some(name) = value("system") {
                    system = Some(name.to_owned());
                } else if let Some(size) = value("size_ls") {
                    size_ls = Some(size.parse().context("invalid size_ls")?);
                } else if let Some(name) = value("along") {
                    along.push(name.to_owned());
                } else if tok == "beside_parked" {
                    beside_parked = Some(true);
                } else if tok == "one_way" {
                    one_way = Some(true);
                } else if let Some(flag) = value("one_way") {
                    one_way = Some(flag.parse().context("invalid one_way")?);
                } else if let Some(floor) = value("min_chance") {
                    min_chance = Some(floor.parse().context("invalid min_chance")?);
                } else if tok == "point" {
                    point = Some(parse_plain_point(&tokens[i + 1..])?);
                    i += 3;
                } else {
                    bail!("unknown laid_cast token \"{tok}\"");
                }
                i += 1;
            }
            Ok(Step::LaidCast { system, point, size_ls, along, beside_parked, one_way, min_chance })
        }
        "duo_cast" => {
            let mut role = None;
            let mut partner = None;
            let mut gate_to = None;
            let mut point = None;
            let mut refuel = None;
            let mut gap_m = None;
            let mut wait_s = None;
            let mut i = 1;
            while i < tokens.len() {
                let tok = tokens[i].as_str();
                let value = |key: &str| tok.strip_prefix(key).and_then(|rest| rest.strip_prefix(['=', ':']));
                if tok.eq_ignore_ascii_case("carry") {
                    role = Some(crate::step::DuoCastRole::Carry);
                } else if tok.eq_ignore_ascii_case("ride") {
                    role = Some(crate::step::DuoCastRole::Ride);
                } else if let Some(v) = value("role") {
                    role = Some(match v.to_ascii_lowercase().as_str() {
                        "carry" => crate::step::DuoCastRole::Carry,
                        "ride" => crate::step::DuoCastRole::Ride,
                        _ => bail!("invalid duo_cast role \"{v}\" (expected carry or ride)"),
                    });
                } else if let Some(v) = value("partner") {
                    partner = Some(v.to_owned());
                } else if tok == "gate_to" {
                    let g = tokens.get(i + 1).context("duo_cast gate_to requires a system name")?;
                    gate_to = Some(g.clone());
                    i += 1;
                } else if let Some(v) = value("gate_to") {
                    gate_to = Some(v.to_owned());
                } else if tok == "point" {
                    point = Some(parse_plain_point(&tokens[i + 1..])?);
                    i += 3;
                } else if tok == "refuel" {
                    refuel = Some(true);
                } else if let Some(v) = value("refuel") {
                    refuel = Some(v.parse().context("invalid refuel boolean")?);
                } else if let Some(v) = value("gap_m") {
                    gap_m = Some(v.parse().context("invalid gap_m")?);
                } else if let Some(v) = value("wait_s") {
                    wait_s = Some(v.parse().context("invalid wait_s")?);
                } else {
                    bail!("unknown duo_cast token \"{tok}\"");
                }
                i += 1;
            }
            let role = role.context("duo_cast requires role=carry or role=ride")?;
            let partner = partner.context("duo_cast requires partner=\"...\"")?;
            Ok(Step::DuoCast { role, partner, gate_to, point, target_id: None, refuel, gap_m, wait_s })
        }
        "wait_peer" => {
            let mut peer = None;
            let mut mission = None;
            let mut fail_on_peer_error = None;
            let mut within_m = None;
            let mut at_rest = None;
            let mut system = None;
            let mut timeout_s = None;
            for tok in &tokens[1..] {
                let value = |key: &str| tok.strip_prefix(key).and_then(|rest| rest.strip_prefix(['=', ':']));
                if let Some(v) = value("peer") {
                    peer = Some(v.to_owned());
                } else if let Some(v) = value("mission") {
                    mission = Some(v.to_owned());
                } else if tok == "fail_on_peer_error" {
                    fail_on_peer_error = Some(true);
                } else if let Some(v) = value("fail_on_peer_error") {
                    fail_on_peer_error = Some(v.parse().context("invalid fail_on_peer_error boolean")?);
                } else if let Some(v) = value("within_m") {
                    within_m = Some(v.parse().context("invalid within_m")?);
                } else if tok == "at_rest" {
                    at_rest = Some(true);
                } else if let Some(v) = value("at_rest") {
                    at_rest = Some(v.parse().context("invalid at_rest boolean")?);
                } else if let Some(v) = value("system") {
                    system = Some(v.to_owned());
                } else if let Some(v) = value("timeout_s") {
                    timeout_s = Some(v.parse().context("invalid timeout_s")?);
                } else if peer.is_none() && !tok.contains('=') {
                    peer = Some(tok.clone());
                } else {
                    bail!("unknown wait_peer token \"{tok}\"");
                }
            }
            let peer = peer.context("wait_peer requires peer=\"...\"")?;
            Ok(Step::WaitPeer {
                peer,
                mission,
                fail_on_peer_error,
                within_m,
                at_rest,
                system,
                timeout_s,
            })
        }
        "jump" => {
            let mut gate_to = None;
            let mut target = None;
            for tok in &tokens[1..] {
                if let Some(g) = tok
                    .strip_prefix("gate_to:")
                    .or_else(|| tok.strip_prefix("gate_to="))
                {
                    gate_to = Some(g.to_owned());
                } else if let Some(ty) = tok.strip_prefix("type:") {
                    target = Some(Target::ByType(TypeTarget {
                        type_name: ty.to_owned(),
                        max_distance: None,
                    }));
                } else {
                    bail!("unknown jump token \"{tok}\"");
                }
            }
            Ok(Step::Jump { target, gate_to })
        }
        "harvest" => {
            if tokens.len() < 2 {
                bail!("harvest requires rock kind, stock=N, and yields=\"Ore:worth,...\"");
            }
            let kind = tokens[1].clone();
            let mut stock: Option<f64> = None;
            let mut yields = BTreeMap::new();
            let mut max_cuts = None;
            let mut cut_s = None;
            let mut max_rock_s = None;
            let mut search_range_m = None;
            for tok in &tokens[2..] {
                if let Some(v) = tok.strip_prefix("stock=") {
                    stock = Some(v.parse().context("invalid stock")?);
                } else if let Some(v) = tok.strip_prefix("yields=") {
                    yields.extend(parse_amounts("yields", v)?);
                } else if let Some(v) = tok.strip_prefix("max_cuts=") {
                    max_cuts = Some(v.parse().context("invalid max_cuts")?);
                } else if let Some(v) = tok.strip_prefix("cut_s=") {
                    cut_s = Some(v.parse().context("invalid cut_s")?);
                } else if let Some(v) = tok.strip_prefix("max_rock_s=") {
                    max_rock_s = Some(v.parse().context("invalid max_rock_s")?);
                } else if let Some(v) = tok.strip_prefix("search_range_m=") {
                    search_range_m = Some(v.parse().context("invalid search_range_m")?);
                } else {
                    return Err(refused_token("harvest", tok));
                }
            }
            Ok(Step::Harvest {
                kind,
                target: None,
                stock,
                yields,
                max_cuts,
                cut_s,
                max_rock_s,
                search_range_m,
                require_clear_exit: None,
                drop: None,
            })
        }
        "craft" => {
            if tokens.len() < 3 {
                bail!("craft requires module type and recipe=ID (for example `craft \"Emergency Printer\" recipe=121 runs=1`)");
            }
            let module = Some(ModuleTarget::ByName(tokens[1].clone()));
            let mut recipe_id: Option<u64> = None;
            let mut runs = None;
            let mut keep = Vec::new();
            let mut fit = false;
            for tok in &tokens[2..] {
                if let Some(v) = tok
                    .strip_prefix("recipe=")
                    .or_else(|| tok.strip_prefix("recipe_id="))
                {
                    recipe_id = Some(v.parse().context("invalid recipe id")?);
                } else if let Some(v) = tok.strip_prefix("runs=") {
                    runs = Some(v.parse().context("invalid runs")?);
                } else if let Some(v) = tok.strip_prefix("keep=") {
                    keep = v.split(',').map(|name| name.trim().to_owned()).collect();
                } else if tok == "fit" {
                    fit = true;
                } else {
                    bail!("unknown craft token \"{tok}\"");
                }
            }
            let recipe_id = recipe_id.context("craft requires recipe=ID")?;
            Ok(Step::Craft {
                module,
                module_id: None,
                recipe_id,
                runs,
                keep,
                fit,
            })
        }
        "finish_orders" => {
            let mut among_players = false;
            let mut jettison_uncollectable = false;
            for tok in &tokens[1..] {
                match tok.as_str() {
                    "among_players" => among_players = true,
                    "jettison_uncollectable" => jettison_uncollectable = true,
                    other => bail!("unknown finish_orders token \"{other}\""),
                }
            }
            Ok(Step::FinishOrders {
                among_players,
                jettison_uncollectable,
            })
        }
        "creche_exit" => {
            let mut outfit = None;
            let mut require_leap = None;
            let mut take_all = None;
            for tok in &tokens[1..] {
                if tok == "no_outfit" {
                    outfit = Some(false);
                } else if let Some(v) = tok.strip_prefix("outfit=") {
                    outfit = Some(v.parse().context("invalid outfit boolean")?);
                } else if tok == "require_leap" {
                    require_leap = Some(true);
                } else if let Some(v) = tok.strip_prefix("require_leap=") {
                    require_leap = Some(v.parse().context("invalid require_leap boolean")?);
                } else if tok == "take_all" {
                    take_all = Some(true);
                } else if let Some(v) = tok.strip_prefix("take_all=") {
                    take_all = Some(v.parse().context("invalid take_all boolean")?);
                } else {
                    bail!("unknown creche_exit token \"{tok}\"");
                }
            }
            Ok(Step::CrecheExit { outfit, require_leap, take_all })
        }
        "static_cast" => {
            if tokens.len() != 2 {
                bail!(
                    "static_cast requires target (for example `static_cast type:\"Static Caster\"`)"
                );
            }
            let target = parse_plain_target(&tokens[1], "static_cast")?;
            Ok(Step::StaticCast { target })
        }
        "scout_system" => {
            let mut expect_system = None;
            let mut refuel = None;
            for tok in &tokens[1..] {
                if let Some(v) = tok.strip_prefix("expect_system=") {
                    expect_system = Some(v.to_owned());
                } else if tok == "refuel" {
                    refuel = Some(true);
                } else if let Some(v) = tok.strip_prefix("refuel=") {
                    refuel = Some(v.parse().context("invalid refuel boolean")?);
                } else {
                    bail!("unknown scout_system token \"{tok}\"");
                }
            }
            Ok(Step::ScoutSystem {
                expect_system,
                refuel,
            })
        }
        "scan_around" => {
            let mut scanner_id = None;
            for tok in &tokens[1..] {
                if let Some(v) = tok.strip_prefix("scanner_id=") {
                    scanner_id = Some(v.parse().context("invalid scanner_id")?);
                } else {
                    bail!("unknown scan_around token \"{tok}\"");
                }
            }
            Ok(Step::ScanAround { scanner_id })
        }
        "backtrack" => {
            let mut distance = None;
            for tok in &tokens[1..] {
                if let Some(v) = tok.strip_prefix("distance=") {
                    distance = Some(v.parse().context("invalid distance")?);
                } else {
                    bail!("unknown backtrack token \"{tok}\"");
                }
            }
            Ok(Step::Backtrack {
                distance,
                log_path: None,
            })
        }
        "go_home" => {
            let mut system_id = None;
            let mut system_name = None;
            let mut point = None;
            let mut refuel = true;
            let mut shade = true;
            let mut if_below_kg = None;
            for tok in &tokens[1..] {
                if let Some(v) = tok.strip_prefix("system_id=") {
                    system_id = Some(v.parse().context("invalid system_id")?);
                } else if let Some(v) = tok.strip_prefix("system=") {
                    system_name = Some(v.to_owned());
                } else if let Some(v) = tok.strip_prefix("point=") {
                    let parts: Vec<&str> = v.split(',').collect();
                    if parts.len() != 3 {
                        bail!("go_home point expects x,y,z, got \"{v}\"");
                    }
                    let x: f64 = parts[0].trim().parse().context("invalid go_home point x")?;
                    let y: f64 = parts[1].trim().parse().context("invalid go_home point y")?;
                    let z: f64 = parts[2].trim().parse().context("invalid go_home point z")?;
                    point = Some([x, y, z]);
                } else if tok == "refuel" {
                    refuel = true;
                } else if let Some(v) = tok.strip_prefix("refuel=") {
                    refuel = v.parse().context("invalid refuel boolean")?;
                } else if tok == "shade" {
                    shade = true;
                } else if let Some(v) = tok.strip_prefix("shade=") {
                    shade = v.parse().context("invalid shade boolean")?;
                } else if let Some(v) = tok.strip_prefix("if_below_kg=") {
                    if_below_kg = Some(v.parse().context("invalid go_home if_below_kg")?);
                } else {
                    bail!("unknown go_home token \"{tok}\"");
                }
            }
            Ok(Step::GoHome {
                system_id,
                system_name,
                point,
                refuel,
                shade,
                if_below_kg,
            })
        }
        "kite_drill" => {
            let mut weapon = None;
            let mut types = Vec::new();
            let mut ship = None;
            let mut frail_only = None;
            let mut max_shots = None;
            let mut max_kills = None;
            let mut kills_wanted = BTreeMap::new();
            let mut loot_kills = None;
            let mut room = None;
            let mut slug_speed_mps = None;
            let mut leap_backoff = None;
            let mut offline_after = false;
            let mut abort_other_m = None;
            let mut break_on_lock = None;
            let mut follow_lead = None;
            let mut alternate_follow_lead = None;
            let mut launch_s = None;
            let mut alternate_launch_s = None;
            let mut unarmed = None;
            let mut max_ship_mps = None;
            let mut cross_mps = None;
            let mut hop_trigger_m = None;
            let mut min_range_m = None;
            let mut max_range_m = None;
            let mut move_up_m = None;
            let mut watch_s = None;
            let mut pilot = None;
            let mut hunt_players = None;
            let mut min_hours = None;
            let mut opportunistic = None;
            let mut max_death_chance = None;
            for tok in &tokens[1..] {
                if let Some(v) = tok.strip_prefix("weapon=") {
                    weapon = Some(Box::new(ModuleTarget::ByName(v.to_owned())));
                } else if let Some(v) = tok.strip_prefix("types=") {
                    types = v
                        .split(',')
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_owned)
                        .collect();
                } else if let Some(v) = tok.strip_prefix("ship=") {
                    ship = Some(v.to_owned());
                } else if tok == "frail_only" {
                    frail_only = Some(true);
                } else if let Some(v) = tok.strip_prefix("frail_only=") {
                    frail_only = Some(v.parse().context("invalid frail_only boolean")?);
                } else if let Some(v) = tok.strip_prefix("max_shots=") {
                    max_shots = Some(v.parse().context("invalid max_shots")?);
                } else if let Some(v) = tok.strip_prefix("max_kills=") {
                    max_kills = Some(v.parse().context("invalid max_kills")?);
                } else if let Some(v) = tok.strip_prefix("kills_wanted=") {
                    for pair in v.split(',').map(str::trim).filter(|pair| !pair.is_empty()) {
                        let (kind, left) = pair.split_once(':').with_context(|| {
                            format!("invalid kills_wanted entry \"{pair}\"; expected Kind:kills")
                        })?;
                        kills_wanted.insert(kind.trim().to_owned(), left.trim().parse().context("invalid kills_wanted count")?);
                    }
                } else if tok == "loot_kills" {
                    loot_kills = Some(true);
                } else if let Some(v) = tok.strip_prefix("loot_kills=") {
                    loot_kills = Some(v.parse().context("invalid loot_kills boolean")?);
                } else if let Some(v) = tok.strip_prefix("room=") {
                    room = Some(v.parse().context("invalid room")?);
                } else if let Some(v) = tok.strip_prefix("slug_speed_mps=") {
                    slug_speed_mps = Some(v.parse().context("invalid slug_speed_mps")?);
                } else if tok == "leap_backoff" {
                    leap_backoff = Some(true);
                } else if let Some(v) = tok.strip_prefix("leap_backoff=") {
                    leap_backoff = Some(v.parse().context("invalid leap_backoff boolean")?);
                } else if tok == "offline_after" {
                    offline_after = true;
                } else if let Some(v) = tok.strip_prefix("offline_after=") {
                    offline_after = v.parse().context("invalid offline_after boolean")?;
                } else if let Some(v) = tok.strip_prefix("abort_other_m=") {
                    abort_other_m = Some(v.parse().context("invalid abort_other_m")?);
                } else if tok == "break_on_lock" {
                    break_on_lock = Some(true);
                } else if let Some(v) = tok.strip_prefix("break_on_lock=") {
                    break_on_lock = Some(v.parse().context("invalid break_on_lock boolean")?);
                } else if tok == "follow_lead" {
                    follow_lead = Some(true);
                } else if let Some(v) = tok.strip_prefix("follow_lead=") {
                    follow_lead = Some(v.parse().context("invalid follow_lead boolean")?);
                } else if tok == "alternate_follow_lead" {
                    alternate_follow_lead = Some(true);
                } else if let Some(v) = tok.strip_prefix("alternate_follow_lead=") {
                    alternate_follow_lead = Some(v.parse().context("invalid alternate_follow_lead boolean")?);
                } else if let Some(v) = tok.strip_prefix("launch_s=") {
                    launch_s = Some(v.parse().context("invalid launch_s")?);
                } else if let Some(v) = tok.strip_prefix("alternate_launch_s=") {
                    alternate_launch_s = Some(v.parse().context("invalid alternate_launch_s")?);
                } else if tok == "unarmed" {
                    unarmed = Some(true);
                } else if let Some(v) = tok.strip_prefix("unarmed=") {
                    unarmed = Some(v.parse().context("invalid unarmed boolean")?);
                } else if let Some(v) = tok.strip_prefix("max_ship_mps=") {
                    max_ship_mps = Some(v.parse().context("invalid max_ship_mps")?);
                } else if let Some(v) = tok.strip_prefix("cross_mps=") {
                    cross_mps = Some(v.parse().context("invalid cross_mps")?);
                } else if let Some(v) = tok.strip_prefix("hop_trigger_m=") {
                    hop_trigger_m = Some(v.parse().context("invalid hop_trigger_m")?);
                } else if let Some(v) = tok.strip_prefix("min_range_m=") {
                    min_range_m = Some(v.parse().context("invalid min_range_m")?);
                } else if let Some(v) = tok.strip_prefix("max_range_m=") {
                    max_range_m = Some(v.parse().context("invalid max_range_m")?);
                } else if let Some(v) = tok.strip_prefix("move_up_m=") {
                    move_up_m = Some(v.parse().context("invalid move_up_m")?);
                } else if let Some(v) = tok.strip_prefix("watch_s=") {
                    watch_s = Some(v.parse().context("invalid watch_s")?);
                } else if let Some(v) = tok.strip_prefix("pilot=") {
                    pilot = Some(v.parse().context("invalid pilot")?);
                } else if tok == "hunt_players" {
                    hunt_players = Some(true);
                } else if let Some(v) = tok.strip_prefix("hunt_players=") {
                    hunt_players = Some(v.parse().context("invalid hunt_players boolean")?);
                } else if let Some(v) = tok.strip_prefix("min_hours=") {
                    min_hours = Some(v.parse().context("invalid min_hours")?);
                } else if tok == "opportunistic" {
                    opportunistic = Some(true);
                } else if let Some(v) = tok.strip_prefix("opportunistic=") {
                    opportunistic = Some(v.parse().context("invalid opportunistic boolean")?);
                } else if let Some(v) = tok.strip_prefix("max_death_chance=") {
                    max_death_chance = Some(v.parse().context("invalid max_death_chance")?);
                } else {
                    return Err(refused_token("kite_drill", tok));
                }
            }
            let step = Step::KiteDrill {
                weapon,
                types,
                ship,
                frail_only,
                target_ball_id: None,
                max_shots,
                max_kills,
                kills_wanted,
                loot_kills,
                room,
                slug_speed_mps,
                leap_backoff,
                offline_after,
                abort_other_m,
                break_on_lock,
                follow_lead,
                alternate_follow_lead,
                launch_s,
                alternate_launch_s,
                unarmed,
                max_ship_mps,
                cross_mps,
                moves: None,
                hop_trigger_m,
                min_range_m,
                max_range_m,
                move_up_m,
                watch_s,
                pilot,
                hunt_players,
                min_hours,
                hunt: None,
                lookouts: None,
                repeat: None,
                between_wrecks: None,
                opportunistic,
                max_death_chance,
                spar: None,
            };
            step.validate_kite_drill_ship()?;
            Ok(step)
        }
        "extract" => {
            let mut want = None;
            let mut seconds = None;
            let mut cast_away = None;
            for tok in &tokens[1..] {
                if let Some(v) = tok.strip_prefix("want=") {
                    want = Some(v.parse().context("invalid want")?);
                } else if let Some(v) = tok.strip_prefix("seconds=") {
                    seconds = Some(v.parse().context("invalid seconds")?);
                } else if tok == "cast_away" {
                    cast_away = Some(true);
                } else if let Some(v) = tok.strip_prefix("cast_away=") {
                    cast_away = Some(v.parse().context("invalid cast_away boolean")?);
                } else {
                    bail!("unknown extract token \"{tok}\"");
                }
            }
            Ok(Step::Extract {
                want,
                seconds,
                return_to: None,
                cast_to: None,
                cast_target_id: None,
                cast_away,
            })
        }
        "wreck_round" => {
            let mut room = None;
            let mut keep = Keep::default();
            let mut drop = DropGoods::default();
            let mut standoff_m = None;
            let mut refuel = None;
            let mut fuel_floor_kg = None;
            let mut min_fd_per_min = None;
            let mut cast_over_m = None;
            let mut nearby_m = None;
            let mut repeat = None;
            let mut clear: Option<Box<ClearFerals>> = None;
            for tok in &tokens[1..] {
                if let Some(v) = tok.strip_prefix("room=") {
                    room = Some(v.parse().context("invalid room")?);
                } else if let Some(v) = tok.strip_prefix("keep=") {
                    keep = parse_amounts("keep", v)?.try_into()?;
                } else if let Some(v) = tok.strip_prefix("drop=") {
                    drop = parse_goods_list(v).try_into()?;
                } else if tok == "repeat" {
                    repeat = Some(true);
                } else if let Some(v) = tok.strip_prefix("repeat=") {
                    repeat = Some(v.parse().context("invalid repeat boolean")?);
                } else if let Some(v) = tok.strip_prefix("standoff_m=") {
                    standoff_m = Some(v.parse().context("invalid standoff_m")?);
                } else if tok == "refuel" {
                    refuel = Some(true);
                } else if let Some(v) = tok.strip_prefix("refuel=") {
                    refuel = Some(v.parse().context("invalid refuel boolean")?);
                } else if let Some(v) = tok.strip_prefix("fuel_floor_kg=") {
                    fuel_floor_kg = Some(v.parse().context("invalid fuel_floor_kg")?);
                } else if let Some(v) = tok.strip_prefix("min_fd_per_min=") {
                    min_fd_per_min = Some(v.parse().context("invalid min_fd_per_min")?);
                } else if let Some(v) = tok.strip_prefix("cast_over_m=") {
                    cast_over_m = Some(v.parse().context("invalid cast_over_m")?);
                } else if let Some(v) = tok.strip_prefix("nearby_m=") {
                    nearby_m = Some(v.parse().context("invalid nearby_m")?);
                } else if tok == "clear" {
                    clear = Some(Box::new(ClearFerals::default()));
                } else if let Some(v) = tok.strip_prefix("clear=") {
                    clear = Some(Box::new(ClearFerals {
                        weapon: Some(ModuleTarget::ByName(v.to_owned())),
                        ..ClearFerals::default()
                    }));
                } else {
                    return Err(refused_token("wreck_round", tok));
                }
            }
            Ok(Step::WreckRound {
                lookouts: None,
                return_to: None,
                room,
                keep,
                drop,
                standoff_m,
                refuel,
                fuel_floor_kg,
                min_fd_per_min,
                cast_over_m,
                nearby_m,
                scanner_id: None,
                repeat,
                clear,
                avoid_zones: Vec::new(),
            })
        }
        "call" => bail!("plain-text shared missions forbid raw `call`"),
        other => bail!("unknown plain-text step verb \"{other}\""),
    }
}

/// Comma-separated good names, as in `Feldspar,Carbon,Silica`.
fn parse_goods_list(list: &str) -> Vec<String> {
    list.split(',')
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .map(ToOwned::to_owned)
        .collect()
}

/// Goods with an amount each, as in `Nickel-iron:94000,Copper:40000`.
fn parse_can_amounts(list: &str) -> Result<BTreeMap<String, CanAmount>> {
    let mut amounts = BTreeMap::new();
    for pair in list.split(',').map(str::trim).filter(|pair| !pair.is_empty()) {
        let invalid = || format!("items takes NAME:NUMBER or NAME:all, not \"{pair}\"");
        let (name, amount) = pair.split_once(':').with_context(invalid)?;
        let name = name.trim();
        ensure!(!name.is_empty(), "items entry has an empty item name");
        let parsed = if amount.trim() == "all" {
            CanAmount::All(CanAll::All)
        } else {
            let qty: f64 = amount.trim().parse().with_context(invalid)?;
            ensure!(qty.is_finite() && qty > 0.0, "items quantity for \"{name}\" must be finite and above 0");
            CanAmount::Quantity(qty)
        };
        if amounts.insert(name.to_owned(), parsed).is_some() {
            bail!("items names \"{name}\" more than once");
        }
    }
    ensure!(!amounts.is_empty(), "can_put requires at least one item");
    Ok(amounts)
}

fn format_can_amounts(amounts: &BTreeMap<String, CanAmount>) -> String {
    amounts
        .iter()
        .map(|(name, amount)| format!("{name}:{amount}"))
        .collect::<Vec<_>>()
        .join(",")
}

fn parse_amounts(field: &str, list: &str) -> Result<BTreeMap<String, f64>> {
    let mut amounts = BTreeMap::new();
    for pair in list.split(',').map(str::trim).filter(|pair| !pair.is_empty()) {
        let invalid = || format!("{field} takes NAME:NUMBER, not \"{pair}\"");
        let (name, amount) = pair.split_once(':').with_context(invalid)?;
        amounts.insert(name.trim().to_owned(), amount.trim().parse().with_context(invalid)?);
    }
    Ok(amounts)
}

/// The same as text.
pub(crate) fn format_amounts(amounts: &BTreeMap<String, f64>) -> String {
    amounts.iter().map(|(name, amount)| format!("{name}:{amount}")).collect::<Vec<_>>().join(",")
}

fn expand_param_token(tok: &str, bound: &BTreeMap<String, String>) -> Result<String> {
    if let Some(name) = tok.strip_prefix('$') {
        return bound
            .get(name)
            .cloned()
            .with_context(|| format!("undeclared parameter `${name}`"));
    }
    if let Some((prefix, rest)) = tok.split_once(":$") {
        let val = bound
            .get(rest)
            .with_context(|| format!("undeclared parameter `${rest}`"))?;
        return Ok(format!("{prefix}:{val}"));
    }
    if let Some((prefix, rest)) = tok.split_once("=$") {
        let val = bound
            .get(rest)
            .with_context(|| format!("undeclared parameter `${rest}`"))?;
        return Ok(format!("{prefix}={val}"));
    }
    Ok(tok.to_owned())
}

fn strip_comment(line: &str) -> &str {
    let mut in_quotes = false;
    for (i, ch) in line.char_indices() {
        match ch {
            '"' => in_quotes = !in_quotes,
            '#' if !in_quotes => return &line[..i],
            _ => {}
        }
    }
    line
}

fn tokenize(line: &str) -> Result<Vec<String>> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    for ch in line.chars() {
        match ch {
            '"' => in_quotes = !in_quotes,
            ' ' | '\t' if !in_quotes => {
                if !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
            }
            _ => cur.push(ch),
        }
    }
    if in_quotes {
        bail!("unterminated quoted string");
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    Ok(out)
}

/// Why a step of the `kind` does not take `token`, which is `field` or `field=value`.
fn refused_token(kind: &str, token: &str) -> anyhow::Error {
    let field = token.split_once('=').map_or(token, |(field, _)| field);
    refuse_old_field(kind, field).err().unwrap_or_else(|| anyhow!("unknown {kind} token \"{token}\""))
}

/// The three coordinates that follow the word `point`.
fn parse_plain_point(tokens: &[String]) -> Result<[f64; 3]> {
    let [x, y, z, ..] = tokens else {
        bail!("point requires x y z");
    };
    Ok([
        x.parse().context("invalid x")?,
        y.parse().context("invalid y")?,
        z.parse().context("invalid z")?,
    ])
}

fn parse_comma_list(tokens: &[String]) -> Vec<String> {
    tokens
        .iter()
        .flat_map(|t| t.split(','))
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect()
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

/// Validates a mission's top-of-file `allow` permission/scope block against its body steps.
///
/// Rejects a mission without one, and any step whose required scopes or action kind exceed what the block declares, and
/// warns on unused permissions so headers remain tight.
pub fn check_mission_permissions(mission: &Mission) -> Vec<Diagnostic> {
    let Some(allow) = &mission.allow else {
        return match undeclared(&mission.steps) {
            Some(message) => vec![Diagnostic {
                severity: Severity::Error,
                step: None,
                code: "undeclared".into(),
                message,
            }],
            None => Vec::new(),
        };
    };
    let (used_scopes, used_actions) = derive_mission_permissions(&mission.steps);
    let mut diags = allow.exceeded_by(&mission.steps);

    for s in &allow.scopes {
        if !used_scopes.contains(s) {
            diags.push(Diagnostic {
                severity: Severity::Warning,
                step: None,
                code: "unused_permission".into(),
                message: format!("allow scopes declares \"{s}\" but no step requires it"),
            });
        }
    }
    for a in &allow.actions {
        if !used_actions.contains(a) {
            diags.push(Diagnostic {
                severity: Severity::Warning,
                step: None,
                code: "unused_permission".into(),
                message: format!("allow actions declares \"{a}\" but no step uses it"),
            });
        }
    }

    diags
}

/// Says what a mission has to declare that declares nothing. `None` without steps.
fn undeclared(steps: &[MissionStep]) -> Option<String> {
    let needs = PermissionBlock::of(steps);
    let json = serde_json::to_string(&needs).ok().filter(|_| !steps.is_empty())?;
    let (scopes, actions) = (needs.scopes.join(", "), needs.actions.join(", "));
    Some(format!(
        "the mission does not declare what its steps may do. These lines above its `---` say it: `allow scopes {scopes}` \
         and `allow actions {actions}`. In JSON it is `{{\"format\": 1, \"allow\": {json}, \"steps\": [...]}}`"
    ))
}

/// The file of a mission that declares what its steps need, for a test that names only the steps.
#[cfg(test)]
pub(crate) fn declared(mission: &str) -> String {
    let mission = parse_mission_doc_str(mission).unwrap();
    let allow = mission.allow.or_else(|| Some(PermissionBlock::of(&mission.steps)));
    serde_json::to_string(&Mission { allow, ..mission }).unwrap()
}

/// Computes the deterministic SHA-256 hex digest of a normalized `Mission`.
pub fn mission_sha256(mission: &Mission) -> Result<String> {
    let bytes = serde_json::to_vec(mission)?;
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    Ok(format!("{:x}", hasher.finalize()))
}

/// Renders a `Mission` into canonical, chat-pasteable plain-text `.gmind` format.
pub fn format_mission_text(mission: &Mission) -> Result<String> {
    let mut lines = Vec::new();
    if let Some(ref name) = mission.name {
        lines.push(format!("mission \"{}\"", name.replace('"', "")));
    }
    if let Some(ref desc) = mission.description {
        lines.push(format!("description \"{}\"", desc.replace('"', "")));
    }
    lines.push(format!("format {}", mission.format));

    let (derived_scopes, derived_actions) = derive_mission_permissions(&mission.steps);
    let scopes: Vec<String> = match &mission.allow {
        Some(a) if !a.scopes.is_empty() => a.scopes.clone(),
        _ => derived_scopes.into_iter().collect(),
    };
    if !scopes.is_empty() {
        lines.push(format!("allow scopes {}", scopes.join(", ")));
    }
    let actions: Vec<String> = match &mission.allow {
        Some(a) if !a.actions.is_empty() => a.actions.clone(),
        _ => derived_actions.into_iter().collect(),
    };
    if !actions.is_empty() {
        lines.push(format!("allow actions {}", actions.join(", ")));
    }

    for m in &mission.requires.modules {
        lines.push(format!("require module \"{m}\""));
    }
    if let Some(s) = mission.requires.min_salves {
        lines.push(format!("require salves >= {s}"));
    }
    if let Some(f) = mission.requires.min_fuel {
        lines.push(format!("require fuel >= {f}"));
    }
    if let Some(rule) = mission.when_attacked {
        lines.push(format!("when_attacked {}", rule.as_str()));
    }
    if let Some(limit) = mission.max_death_chance {
        lines.push(format!("max_death_chance {limit}"));
    }
    for zone in &mission.avoid_zones {
        let [x, y, z] = zone.position;
        let clean_name = zone.name.replace(['"', '\n', '\r'], "");
        let mut line = format!("avoid \"{clean_name}\" {x} {y} {z} {}", zone.radius_m);
        if let Some(sys) = zone.solar_system_id {
            line.push_str(&format!(" system={sys}"));
        }
        lines.push(line);
    }
    for (pname, spec) in &mission.params {
        let mut p = format!("param {pname}: {}", spec.kind.as_str());
        if let Some(ref def) = spec.default {
            if spec.kind == ParamType::String {
                p.push_str(&format!(" = \"{def}\""));
            } else {
                p.push_str(&format!(" = {def}"));
            }
        }
        if spec.min.is_some() || spec.max.is_some() {
            let lo = spec.min.map(|v| v.to_string()).unwrap_or_default();
            let hi = spec.max.map(|v| v.to_string()).unwrap_or_default();
            p.push_str(&format!(" [{lo}..{hi}]"));
        }
        lines.push(p);
    }
    lines.push("---".into());

    for ms in &mission.steps {
        lines.push(format_plain_step(&ms.step)?);
    }
    Ok(format!("{}\n", lines.join("\n")))
}

fn format_plain_step(step: &Step) -> Result<String> {
    match step {
        Step::Travel {
            target: Some(t),
            gap,
            shade,
            ..
        } => {
            let mut s = format!("travel {}", format_plain_target(t)?);
            if *shade == Some(true) {
                s.push_str(" shade");
            }
            if let Some(g) = gap {
                s.push_str(&format!(" gap={g}"));
            }
            Ok(s)
        }
        Step::Travel {
            point: Some(p),
            gap,
            ..
        } => {
            let mut s = format!("travel point {} {} {}", p[0], p[1], p[2]);
            if let Some(g) = gap {
                s.push_str(&format!(" gap={g}"));
            }
            Ok(s)
        }
        Step::Route { point: Some(point), outside: false, gap } => {
            let mut s = format!("route {} {} {}", point[0], point[1], point[2]);
            if let Some(g) = gap {
                s.push_str(&format!(" gap={g}"));
            }
            Ok(s)
        }
        Step::Route { point: None, outside: true, gap } => {
            let mut s = "route outside".to_owned();
            if let Some(g) = gap {
                s.push_str(&format!(" gap={g}"));
            }
            Ok(s)
        }
        Step::Route { .. } => bail!("route requires either point or outside: true"),
        Step::Shade { radius, clearance } => {
            let mut s = "shade".to_owned();
            if let Some(r) = radius {
                s.push_str(&format!(" radius={r}"));
            }
            if let Some(c) = clearance {
                s.push_str(&format!(" clearance={c}"));
            }
            Ok(s)
        }
        Step::Wait { seconds } => Ok(format!("wait {seconds}s")),
        Step::Recharge { to } => Ok(format!("recharge {to}")),
        Step::Use { item_type } => Ok(format!("use \"{item_type}\"")),
        Step::Refuel { amount, .. } => match amount {
            Some(a) => Ok(format!("refuel amount={a}")),
            None => Ok("refuel".into()),
        },
        Step::Dock { target, take, stay } => {
            let mut s = format!("dock {}", format_plain_target(target)?);
            if *take {
                s.push_str(" take");
            }
            if *stay {
                s.push_str(" stay");
            }
            Ok(s)
        }
        Step::Undock {} => Ok("undock".into()),
        Step::BoardShip { target } => Ok(format!("board_ship {}", format_plain_target(target)?)),
        Step::SetAssemblyPower { target, on } => Ok(format!(
            "set_assembly_power {} {}",
            format_plain_target(target)?,
            if *on { "on" } else { "off" }
        )),
        Step::SetAssemblyModuleOnline {
            target,
            module,
            online,
        } => {
            let name = match module {
                ModuleTarget::ByName(n) => n.as_str(),
                ModuleTarget::ByType(t) => t.type_name.as_str(),
                ModuleTarget::ById(id) => {
                    bail!("cannot format numeric module_id {id} into portable plain text")
                }
            };
            Ok(format!(
                "set_assembly_module_online {} \"{name}\" {}",
                format_plain_target(target)?,
                if *online { "online" } else { "offline" }
            ))
        }
        Step::Install {
            module_type,
            from_module,
            section_id,
            spot,
        } => {
            if from_module.is_some() || section_id.is_some() || spot.is_some() {
                bail!("cannot format install with from_module, section_id, or spot into portable plain text");
            }
            let name = module_type.as_deref().context("install requires type")?;
            Ok(format!("install \"{name}\""))
        }
        Step::InstallExterior {
            module_type,
            facing,
            section_id,
            spot,
        } => {
            if spot.is_some() || section_id.is_some() {
                bail!("cannot format install_exterior with section_id or an exact spot into portable plain text");
            }
            match facing {
                Some(f) => Ok(format!("install_exterior \"{module_type}\" facing={f}")),
                None => Ok(format!("install_exterior \"{module_type}\"")),
            }
        }
        Step::MoveModule { .. } => bail!("cannot format move_module into portable plain text"),
        Step::DeliverSection { .. } => bail!("cannot format deliver_section into portable plain text"),
        Step::DetachSection { .. } => bail!("cannot format detach_section into portable plain text"),
        Step::CreateCrown { .. } => bail!("cannot format create_crown into portable plain text"),
        Step::CrownShell { .. } => bail!("cannot format crown_shell into portable plain text"),
        Step::LinkModules { .. } => bail!("cannot format link_modules into portable plain text"),
        Step::UnlinkModules { .. } => bail!("cannot format unlink_modules into portable plain text"),
        Step::MoveCargo { .. } => bail!("cannot format move_cargo into portable plain text"),
        Step::MergeSection { .. } => bail!("cannot format merge_section into portable plain text"),
        Step::Uninstall {
            module_type,
            module_id,
        } => match (module_id, module_type) {
            (Some(id), None) => Ok(format!("uninstall module_id={id}")),
            (None, Some(t)) => Ok(format!("uninstall \"{t}\"")),
            (Some(id), Some(_)) => bail!("cannot format uninstall with both type and module_id {id} into plain text"),
            (None, None) => bail!("uninstall requires type or module_id"),
        },
        Step::SetModuleOnline { module, online } => {
            let verb = if *online { "online" } else { "offline" };
            let name = match module {
                ModuleTarget::ByName(n) => n.as_str(),
                ModuleTarget::ByType(t) => t.type_name.as_str(),
                ModuleTarget::ById(id) => {
                    bail!("cannot format numeric module_id {id} into portable plain text")
                }
            };
            Ok(format!("{verb} \"{name}\""))
        }
        Step::LoadCharge { module, charge, charges, only_empty } => {
            let mut parts = vec![format!("load_charge \"{module}\"")];
            if let Some(c) = charge {
                parts.push(format!("charge=\"{c}\""));
            }
            if !charges.is_empty() {
                parts.push(format!("charges=\"{}\"", charges.join(",")));
            }
            if !*only_empty {
                parts.push("only_empty=false".into());
            }
            Ok(parts.join(" "))
        }
        Step::RenameShip { name } => Ok(format!("rename_ship \"{name}\"")),
        Step::Shield { up, beside_parked } => {
            if !*up && *beside_parked == Some(true) {
                Ok("shield down beside_parked".into())
            } else {
                Ok(format!("shield {}", if *up { "up" } else { "down" }))
            }
        }
        Step::TakeNearby {
            object_type,
            count,
            radius,
        } => {
            let mut s = format!("take_nearby \"{object_type}\"");
            if let Some(c) = count {
                s.push_str(&format!(" count={c}"));
            }
            if let Some(r) = radius {
                s.push_str(&format!(" radius={r}"));
            }
            Ok(s)
        }
        Step::LootNearby {
            object_type,
            radius,
            room,
            keep,
            drop,
        } => {
            let mut s = "loot_nearby".to_owned();
            if let Some(ty) = object_type {
                s.push_str(&format!(" type=\"{ty}\""));
            }
            if let Some(r) = radius {
                s.push_str(&format!(" radius={r}"));
            }
            if let Some(rm) = room {
                s.push_str(&format!(" room={rm}"));
            }
            if !keep.is_empty() {
                s.push_str(&format!(" keep=\"{keep}\""));
            }
            if !drop.is_empty() {
                s.push_str(&format!(" drop=\"{drop}\""));
            }
            Ok(s)
        }
        Step::CanPut { items, require_friend } => {
            let mut s = format!("can_put items=\"{}\"", format_can_amounts(items));
            if let Some(req) = require_friend {
                s.push_str(&format!(" require_friend={req}"));
            }
            Ok(s)
        }
        Step::CanTake { ball_id: Some(ball_id) } => Ok(format!("can_take {ball_id}")),
        Step::CanTake { ball_id: None } => Ok("can_take".into()),
        Step::Cast {
            gate_to,
            point,
            refuel,
            target_id,
            along,
        } => {
            if let Some(id) = target_id {
                bail!("cannot format hardcoded cast target_id {id} into portable plain text");
            }
            let mut s = "cast".to_owned();
            if let Some(g) = gate_to {
                s.push_str(&format!(" gate_to:\"{g}\""));
            } else if let Some(p) = point {
                s.push_str(&format!(" point {} {} {}", p[0], p[1], p[2]));
            }
            if *refuel == Some(true) {
                s.push_str(" refuel");
            }
            for name in along {
                s.push_str(&format!(" along=\"{name}\""));
            }
            Ok(s)
        }
        Step::Jump { gate_to, target } => {
            let mut s = "jump".to_owned();
            if let Some(g) = gate_to {
                s.push_str(&format!(" gate_to:\"{g}\""));
            } else if let Some(t) = target {
                s.push_str(&format!(" {}", format_plain_target(t)?));
            }
            Ok(s)
        }
        Step::Acquire { item, count, fit, loot, room, max_rounds } => {
            let mut s = format!("acquire \"{}\"", item);
            if let Some(c) = count {
                s.push_str(&format!(" count={c}"));
            }
            if *fit == Some(true) {
                s.push_str(" fit");
            }
            if *loot == Some(true) {
                s.push_str(" loot");
            }
            if let Some(r) = room {
                s.push_str(&format!(" room={r}"));
            }
            if let Some(m) = max_rounds {
                s.push_str(&format!(" max_rounds={m}"));
            }
            Ok(s)
        }
        Step::Harvest {
            kind,
            stock,
            yields,
            max_cuts,
            cut_s,
            max_rock_s,
            search_range_m,
            target,
            ..
        } => {
            if target.as_ref().is_some_and(|t| t.is_hardcoded_id()) {
                bail!("cannot format hardcoded harvest target into portable plain text");
            }
            let mut s = format!("harvest \"{kind}\"");
            if let Some(st) = stock {
                s.push_str(&format!(" stock={st}"));
            }
            if !yields.is_empty() {
                s.push_str(&format!(" yields=\"{}\"", format_amounts(yields)));
            }
            if let Some(mc) = max_cuts {
                s.push_str(&format!(" max_cuts={mc}"));
            }
            if let Some(cs) = cut_s {
                s.push_str(&format!(" cut_s={cs}"));
            }
            if let Some(mr) = max_rock_s {
                s.push_str(&format!(" max_rock_s={mr}"));
            }
            if let Some(sr) = search_range_m {
                s.push_str(&format!(" search_range_m={sr}"));
            }
            Ok(s)
        }
        Step::Craft {
            module,
            module_id,
            recipe_id,
            runs,
            keep,
            fit,
        } => {
            if module_id.is_some() {
                bail!("cannot format numeric module_id into portable plain text");
            }
            let mname = match module {
                Some(ModuleTarget::ByName(n)) => n.as_str(),
                Some(ModuleTarget::ByType(t)) => t.type_name.as_str(),
                _ => bail!("craft requires a named module type for portable plain text"),
            };
            let mut s = format!("craft \"{mname}\" recipe={recipe_id}");
            if let Some(r) = runs {
                s.push_str(&format!(" runs={r}"));
            }
            if !keep.is_empty() {
                s.push_str(&format!(" keep=\"{}\"", keep.join(",")));
            }
            if *fit {
                s.push_str(" fit");
            }
            Ok(s)
        }
        Step::FinishOrders {
            among_players,
            jettison_uncollectable,
        } => {
            let mut s = "finish_orders".to_owned();
            if *among_players {
                s.push_str(" among_players");
            }
            if *jettison_uncollectable {
                s.push_str(" jettison_uncollectable");
            }
            Ok(s)
        }
        Step::CrecheExit { outfit, require_leap, take_all } => {
            let mut s = "creche_exit".to_owned();
            if let Some(v) = outfit {
                s.push_str(&format!(" outfit={v}"));
            }
            if *require_leap == Some(true) {
                s.push_str(" require_leap");
            } else if *require_leap == Some(false) {
                s.push_str(" require_leap=false");
            }
            if *take_all == Some(true) {
                s.push_str(" take_all");
            } else if *take_all == Some(false) {
                s.push_str(" take_all=false");
            }
            Ok(s)
        }
        Step::LaidCast { system, point, size_ls, along, beside_parked, one_way, min_chance } => {
            let mut s = "laid_cast".to_owned();
            if let Some(name) = system {
                s.push_str(&format!(" system=\"{name}\""));
            }
            if let Some(p) = point {
                s.push_str(&format!(" point {} {} {}", p[0], p[1], p[2]));
            }
            if let Some(size) = size_ls {
                s.push_str(&format!(" size_ls={size}"));
            }
            for name in along {
                s.push_str(&format!(" along=\"{name}\""));
            }
            if *beside_parked == Some(true) {
                s.push_str(" beside_parked");
            }
            if *one_way == Some(true) {
                s.push_str(" one_way");
            }
            if let Some(floor) = min_chance {
                s.push_str(&format!(" min_chance={floor}"));
            }
            Ok(s)
        }
        Step::DuoCast { role, partner, gate_to, point, target_id, refuel, gap_m, wait_s } => {
            if target_id.is_some() {
                bail!("cannot format hardcoded duo_cast target_id into portable plain text");
            }
            let role_s = match role {
                crate::step::DuoCastRole::Carry => "carry",
                crate::step::DuoCastRole::Ride => "ride",
            };
            let mut s = format!("duo_cast role={role_s} partner=\"{partner}\"");
            if let Some(g) = gate_to {
                s.push_str(&format!(" gate_to=\"{g}\""));
            }
            if let Some(p) = point {
                s.push_str(&format!(" point {} {} {}", p[0], p[1], p[2]));
            }
            if *refuel == Some(true) {
                s.push_str(" refuel");
            }
            if let Some(g) = gap_m {
                s.push_str(&format!(" gap_m={g}"));
            }
            if let Some(w) = wait_s {
                s.push_str(&format!(" wait_s={w}"));
            }
            Ok(s)
        }
        Step::WaitPeer {
            peer,
            mission,
            fail_on_peer_error,
            within_m,
            at_rest,
            system,
            timeout_s,
        } => {
            let mut s = format!("wait_peer peer=\"{peer}\"");
            if let Some(m) = mission {
                s.push_str(&format!(" mission=\"{m}\""));
            }
            if *fail_on_peer_error == Some(true) {
                s.push_str(" fail_on_peer_error");
            }
            if let Some(w) = within_m {
                s.push_str(&format!(" within_m={w}"));
            }
            if *at_rest == Some(true) {
                s.push_str(" at_rest");
            }
            if let Some(sys) = system {
                s.push_str(&format!(" system=\"{sys}\""));
            }
            if let Some(t) = timeout_s {
                s.push_str(&format!(" timeout_s={t}"));
            }
            Ok(s)
        }
        Step::StaticCast { target } => Ok(format!("static_cast {}", format_plain_target(target)?)),
        Step::ScoutSystem {
            expect_system,
            refuel,
        } => {
            let mut s = "scout_system".to_owned();
            if let Some(sys) = expect_system {
                s.push_str(&format!(" expect_system=\"{sys}\""));
            }
            if let Some(r) = refuel {
                s.push_str(&format!(" refuel={r}"));
            }
            Ok(s)
        }
        Step::ScanAround { scanner_id } => {
            let mut s = "scan_around".to_owned();
            if let Some(id) = scanner_id {
                s.push_str(&format!(" scanner_id={id}"));
            }
            Ok(s)
        }
        Step::Look { range_m } => Ok(match range_m {
            Some(r) => format!("look range_m={r}"),
            None => "look".into(),
        }),
        Step::Inspect { .. } => bail!("cannot format inspect into portable plain text"),
        Step::CastQuote { system, target_id, lanterns, .. } => {
            let mut s = "cast_quote".to_owned();
            if let Some(sys) = system {
                s.push_str(&format!(" system={sys}"));
            }
            if let Some(tid) = target_id {
                s.push_str(&format!(" target_id={tid}"));
            }
            if let Some(l) = lanterns {
                s.push_str(&format!(" lanterns={l}"));
            }
            Ok(s)
        }
        Step::Backtrack { distance, log_path } => {
            if log_path.is_some() {
                bail!("cannot format local backtrack log_path into portable plain text");
            }
            let mut s = "backtrack".to_owned();
            if let Some(d) = distance {
                s.push_str(&format!(" distance={d}"));
            }
            Ok(s)
        }
        Step::GoHome {
            system_id,
            system_name,
            point,
            refuel,
            shade,
            if_below_kg,
        } => {
            let mut s = "go_home".to_owned();
            if let Some(id) = system_id {
                s.push_str(&format!(" system_id={id}"));
            }
            if let Some(name) = system_name {
                s.push_str(&format!(" system=\"{name}\""));
            }
            if let Some(p) = point {
                s.push_str(&format!(" point={},{},{}", p[0], p[1], p[2]));
            }
            if !refuel {
                s.push_str(" refuel=false");
            }
            if !shade {
                s.push_str(" shade=false");
            }
            if let Some(kg) = if_below_kg {
                s.push_str(&format!(" if_below_kg={kg}"));
            }
            Ok(s)
        }
        Step::KiteDrill {
            weapon,
            types,
            ship,
            frail_only,
            target_ball_id,
            max_shots,
            max_kills,
            kills_wanted,
            loot_kills,
            room,
            slug_speed_mps,
            leap_backoff,
            offline_after,
            abort_other_m,
            break_on_lock,
            follow_lead,
            alternate_follow_lead,
            launch_s,
            alternate_launch_s,
            unarmed,
            max_ship_mps,
            cross_mps,
            moves,
            hop_trigger_m,
            min_range_m,
            max_range_m,
            move_up_m,
            watch_s,
            pilot,
            hunt_players,
            min_hours,
            hunt,
            lookouts,
            repeat: _,
            between_wrecks: _,
            opportunistic,
            max_death_chance,
            spar,
        } => {
            if target_ball_id.is_some() {
                bail!("cannot format hardcoded kite_drill ball_id into portable plain text");
            }
            if pilot.is_some() {
                bail!("cannot format a kite_drill against a pilot into portable plain text");
            }
            if *opportunistic == Some(true) {
                bail!("cannot format an opportunistic kite_drill into portable plain text");
            }
            if hunt.is_some() {
                bail!("cannot format a kite_drill hunt roster into portable plain text");
            }
            if lookouts.is_some() {
                bail!("cannot format kite_drill lookouts into portable plain text");
            }
            if spar.is_some() {
                bail!("cannot format a kite_drill spar into portable plain text");
            }
            if moves.is_some() {
                bail!("cannot format kite_drill moves into portable plain text");
            }
            let mut s = "kite_drill".to_owned();
            match weapon.as_deref() {
                Some(ModuleTarget::ByName(name)) => s.push_str(&format!(" weapon=\"{name}\"")),
                Some(ModuleTarget::ByType(spec)) => s.push_str(&format!(" weapon=\"{}\"", spec.type_name)),
                Some(ModuleTarget::ById(id)) => bail!("cannot format numeric module_id {id} into portable plain text"),
                None => {}
            }
            if !types.is_empty() {
                s.push_str(&format!(" types=\"{}\"", types.join(",")));
            }
            if let Some(v) = ship {
                s.push_str(&format!(" ship=\"{v}\""));
            }
            if let Some(v) = frail_only {
                s.push_str(&format!(" frail_only={v}"));
            }
            if let Some(v) = max_shots {
                s.push_str(&format!(" max_shots={v}"));
            }
            if let Some(v) = max_kills {
                s.push_str(&format!(" max_kills={v}"));
            }
            if !kills_wanted.is_empty() {
                let wanted: Vec<String> = kills_wanted.iter().map(|(kind, left)| format!("{kind}:{left}")).collect();
                s.push_str(&format!(" kills_wanted=\"{}\"", wanted.join(",")));
            }
            if let Some(v) = loot_kills {
                s.push_str(&format!(" loot_kills={v}"));
            }
            if let Some(v) = room {
                s.push_str(&format!(" room={v}"));
            }
            if let Some(v) = slug_speed_mps {
                s.push_str(&format!(" slug_speed_mps={v}"));
            }
            if let Some(v) = leap_backoff {
                s.push_str(&format!(" leap_backoff={v}"));
            }
            if *offline_after {
                s.push_str(" offline_after");
            }
            if let Some(v) = abort_other_m {
                s.push_str(&format!(" abort_other_m={v}"));
            }
            if let Some(v) = break_on_lock {
                s.push_str(&format!(" break_on_lock={v}"));
            }
            if let Some(v) = follow_lead {
                s.push_str(&format!(" follow_lead={v}"));
            }
            if let Some(v) = alternate_follow_lead {
                s.push_str(&format!(" alternate_follow_lead={v}"));
            }
            if let Some(v) = launch_s {
                s.push_str(&format!(" launch_s={v}"));
            }
            if let Some(v) = alternate_launch_s {
                s.push_str(&format!(" alternate_launch_s={v}"));
            }
            if let Some(v) = unarmed {
                s.push_str(&format!(" unarmed={v}"));
            }
            if let Some(v) = max_ship_mps {
                s.push_str(&format!(" max_ship_mps={v}"));
            }
            if let Some(v) = cross_mps {
                s.push_str(&format!(" cross_mps={v}"));
            }
            if let Some(v) = hop_trigger_m {
                s.push_str(&format!(" hop_trigger_m={v}"));
            }
            if let Some(v) = min_range_m {
                s.push_str(&format!(" min_range_m={v}"));
            }
            if let Some(v) = max_range_m {
                s.push_str(&format!(" max_range_m={v}"));
            }
            if let Some(v) = move_up_m {
                s.push_str(&format!(" move_up_m={v}"));
            }
            if let Some(v) = watch_s {
                s.push_str(&format!(" watch_s={v}"));
            }
            if let Some(v) = hunt_players {
                s.push_str(&format!(" hunt_players={v}"));
            }
            if let Some(v) = min_hours {
                s.push_str(&format!(" min_hours={v}"));
            }
            if let Some(v) = max_death_chance {
                s.push_str(&format!(" max_death_chance={v}"));
            }
            Ok(s)
        }
        Step::Extract {
            want,
            seconds,
            return_to,
            cast_to,
            cast_target_id,
            cast_away,
        } => {
            if return_to.is_some() || cast_to.is_some() || cast_target_id.is_some() {
                bail!("cannot format hardcoded extract coordinates or target_id into portable plain text");
            }
            let mut s = "extract".to_owned();
            if let Some(w) = want {
                s.push_str(&format!(" want={w}"));
            }
            if let Some(sec) = seconds {
                s.push_str(&format!(" seconds={sec}"));
            }
            if let Some(ca) = cast_away {
                s.push_str(&format!(" cast_away={ca}"));
            }
            Ok(s)
        }
        Step::WreckRound {
            lookouts,
            return_to,
            room,
            keep,
            drop,
            standoff_m,
            refuel,
            fuel_floor_kg,
            min_fd_per_min,
            cast_over_m,
            nearby_m,
            scanner_id,
            repeat,
            clear,
            avoid_zones,
        } => {
            if lookouts.is_some() || return_to.is_some() || scanner_id.is_some() || !avoid_zones.is_empty() {
                bail!("cannot format hardcoded wreck_round lookouts, coordinates, avoid_zones, or scanner_id into portable plain text");
            }
            let mut s = "wreck_round".to_owned();
            if let Some(v) = room {
                s.push_str(&format!(" room={v}"));
            }
            if !keep.is_empty() {
                s.push_str(&format!(" keep=\"{keep}\""));
            }
            if !drop.is_empty() {
                s.push_str(&format!(" drop=\"{drop}\""));
            }
            if let Some(v) = standoff_m {
                s.push_str(&format!(" standoff_m={v}"));
            }
            if let Some(v) = refuel {
                s.push_str(&format!(" refuel={v}"));
            }
            if let Some(v) = fuel_floor_kg {
                s.push_str(&format!(" fuel_floor_kg={v}"));
            }
            if let Some(v) = min_fd_per_min {
                s.push_str(&format!(" min_fd_per_min={v}"));
            }
            if let Some(v) = cast_over_m {
                s.push_str(&format!(" cast_over_m={v}"));
            }
            if let Some(v) = nearby_m {
                s.push_str(&format!(" nearby_m={v}"));
            }
            if let Some(v) = repeat {
                s.push_str(&format!(" repeat={v}"));
            }
            if let Some(plan) = clear {
                if plan.moves.is_some()
                    || plan.max_range_m.is_some()
                    || plan.min_range_m.is_some()
                    || plan.max_shots.is_some()
                {
                    bail!("cannot format detailed wreck_round clear options into plain text; use JSON");
                }
                match &plan.weapon {
                    None => s.push_str(" clear"),
                    Some(ModuleTarget::ByName(w)) => s.push_str(&format!(" clear=\"{w}\"")),
                    Some(ModuleTarget::ByType(t)) => s.push_str(&format!(" clear=\"{}\"", t.type_name)),
                    Some(ModuleTarget::ById(_)) => {
                        bail!("cannot format numeric clear weapon module_id into portable plain text");
                    }
                }
            }
            Ok(s)
        }
        other => bail!(
            "step kind \"{}\" is not supported in portable plain-text format yet",
            other.kind()
        ),
    }
}

fn parse_plain_target(tok: &str, verb: &str) -> Result<Target> {
    if let Some(ty) = tok.strip_prefix("type:") {
        Ok(Target::ByType(TypeTarget {
            type_name: ty.to_owned(),
            max_distance: None,
        }))
    } else if let Some(cat) = tok.strip_prefix("category:") {
        Ok(Target::ByCategory(CategoryTarget {
            category: cat.to_owned(),
            max_distance: None,
        }))
    } else if let Some(asm) = tok.strip_prefix("assembly:") {
        Ok(Target::ByAssembly(AssemblyTarget {
            assembly: asm.to_owned(),
            ship_item_id: None,
            max_distance: None,
        }))
    } else if let Some(sid) = tok.strip_prefix("ship_item_id:") {
        Ok(Target::ByShipItemId(ShipItemIdTarget {
            ship_item_id: sid.parse().context("invalid ship_item_id")?,
            max_distance: None,
        }))
    } else {
        bail!("{verb} target must use type:..., category:..., assembly:..., or ship_item_id:...");
    }
}

fn format_plain_target(t: &Target) -> Result<String> {
    match t {
        Target::ByCategory(c) => {
            if c.category.contains(' ') {
                Ok(format!("category:\"{}\"", c.category))
            } else {
                Ok(format!("category:{}", c.category))
            }
        }
        Target::ByType(ty) => {
            if ty.type_name.contains(' ') {
                Ok(format!("type:\"{}\"", ty.type_name))
            } else {
                Ok(format!("type:{}", ty.type_name))
            }
        }
        Target::ByAssembly(a) => {
            if a.assembly.contains(' ') {
                Ok(format!("assembly:\"{}\"", a.assembly))
            } else {
                Ok(format!("assembly:{}", a.assembly))
            }
        }
        Target::ByShipItemId(s) => Ok(format!("ship_item_id:{}", s.ship_item_id)),
        Target::ByBallId(id) => bail!("cannot format hardcoded ball_id \"{id}\" into portable plain text"),
    }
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
    if let Some(ref allow) = mission.allow {
        out.push(format!(
            "Declared allow scopes: {}",
            allow.scopes.join(", ")
        ));
    } else {
        out.push("Declared allow block: none, so nothing flies it (`gmind lint` says what to add)".into());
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
        (has(|step| matches!(step, Step::GoHome { .. })), "casts to each gate on the way home, and then home".into()),
        (
            has(|step| matches!(step, Step::WreckRound { .. })),
            "casts from one wreck field to the next while the fuel lasts".into(),
        ),
        (has(Step::leaves_system), "can leave the system".into()),
        (has(|step| matches!(step, Step::BoardShip { .. })), "changes to another ship and leaves this one there".into()),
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
pub(crate) fn beyond_routine<'a>(
    needed: impl IntoIterator<Item = &'a String>,
    routine_scopes: &[String],
) -> Vec<&'a str> {
    let is_routine = |scope: &str| match routine_scopes {
        [] => ["observe", "nav"].contains(&scope),
        named => named.iter().any(|routine| routine == scope),
    };
    needed.into_iter().map(String::as_str).filter(|scope| !is_routine(scope)).collect()
}

pub(crate) fn describe_step(step: &Step) -> String {
    let with = |along: &[String]| if along.is_empty() { String::new() } else { format!(" with {}", along.join(" and ")) };
    match step {
        Step::Travel {
            target: Some(t),
            shade: Some(true),
            ..
        } => format!("Fly into anti-sun shade behind nearest {}", t.describe()),
        Step::Travel {
            target: Some(t),
            gap,
            ..
        } => format!(
            "Fly to nearest {} (gap {:.0} m)",
            t.describe(),
            gap.unwrap_or(200.0)
        ),
        Step::Travel {
            point: Some(p),
            gap,
            ..
        } => format!(
            "Fly to coordinates [{:.0}, {:.0}, {:.0}] (gap {:.0} m)",
            p[0],
            p[1],
            p[2],
            gap.unwrap_or(50.0)
        ),
        Step::Route { point: Some(point), outside: false, gap } => format!(
            "Route to coordinates [{:.0}, {:.0}, {:.0}] (gap {:.0} m)",
            point[0],
            point[1],
            point[2],
            gap.unwrap_or(50.0)
        ),
        Step::Route { outside: true, gap, .. } => format!(
            "Route outside the enclosing structure under sublight (gap {:.0} m)",
            gap.unwrap_or(50.0)
        ),
        Step::Route { .. } => "Route (invalid: missing point or outside)".into(),
        Step::Shade { .. } => "If sunlit, fly into the nearest shade that the ship knows of".into(),
        Step::Wait { seconds } => format!("Hold position for {seconds:.0} seconds while monitoring threats"),
        Step::Recharge { to } => format!("Hold until capacitor reaches {to:.0} MJ"),
        Step::Use { item_type } => format!("Use consumable \"{item_type}\" from cargo"),
        Step::Refuel { amount, .. } => match amount {
            Some(a) => format!("Refuel {a} units from cargo"),
            None => "Refuel to full from cargo".into(),
        },
        Step::Dock { target, take, stay } => format!(
            "Dock at {} (take={}, stay={})",
            target.describe(),
            take,
            stay
        ),
        Step::Undock {} => "Undock from current structure".into(),
        Step::BoardShip { target } => format!("Board empty Assembly {}", target.describe()),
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
            spot,
        } => {
            let what = match (module_type, from_module) {
                (Some(t), Some(b)) => format!("interior module \"{t}\" directly from {}", b.describe()),
                (Some(t), None) => format!("interior module \"{t}\""),
                (None, Some(b)) => format!("finished output directly from {}", b.describe()),
                (None, None) => "interior module".into(),
            };
            match (spot, section_id) {
                (Some(s), _) => format!(
                    "Install {what} at section {} level {} ({}, {}) rotation {:?}",
                    s.section_id, s.level, s.x, s.y, s.rotation
                ),
                (None, Some(sec)) => format!("Install {what} onto section {sec}"),
                (None, None) => format!("Install {what}"),
            }
        }
        Step::InstallExterior {
            module_type,
            facing,
            section_id,
            spot,
        } => match (spot, section_id) {
            (Some(s), _) => format!(
                "Install exterior module \"{module_type}\" at section {} level {} ({}, {}) rotation {:?}",
                s.section_id, s.level, s.x, s.y, s.rotation
            ),
            (None, Some(sec)) => format!(
                "Install exterior module \"{module_type}\" on section {sec} (facing {:?})",
                facing
            ),
            (None, None) => format!(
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
            confirm,
            expected_sections_leaving,
            expected_section_ids,
            ..
        } => {
            if *confirm {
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
        } => format!(
            "Move cargo (type {:?}, item_id {:?}, qty {:?}) into container (id {:?}, name {:?})",
            item_type, item_id, quantity, container_id, container
        ),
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
        } => match (module_id, module_type) {
            (Some(id), Some(t)) => format!("Uninstall fitted module \"{t}\" (module_id {id})"),
            (Some(id), None) => format!("Uninstall fitted module_id {id}"),
            (None, Some(t)) => format!("Uninstall fitted module \"{t}\""),
            (None, None) => "Uninstall fitted module".into(),
        },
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
        Step::LootNearby { object_type, drop, .. } => {
            let dropping = if drop.is_empty() {
                String::new()
            } else {
                format!(" (dropping {})", drop.iter().collect::<Vec<_>>().join(", "))
            };
            match object_type {
                Some(ty) => format!("Loot nearby \"{ty}\" containers{dropping}"),
                None => format!("Loot nearby containers{dropping}"),
            }
        }
        Step::CanPut { items, require_friend } => {
            let list = format_can_amounts(items);
            if *require_friend == Some(false) {
                format!("Put {list} into a jettison can at rest (stranger-free; friend not required)")
            } else {
                format!("Put {list} into a jettison can at rest beside a friendly ship")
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
            let t = timeout_s.unwrap_or(crate::exec::wait_peer::DEFAULT_WAIT_PEER_TIMEOUT_S);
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
        } => {
            let mlabel = module
                .as_ref()
                .map(ModuleTarget::describe)
                .unwrap_or_else(|| format!("module_id {}", module_id.unwrap_or(0)));
            let without = if keep.is_empty() { String::new() } else { format!(" without {}", keep.join(", ")) };
            format!(
                "Craft recipe {recipe_id} on {mlabel}{without} (runs={:?}, fit={fit})",
                runs
            )
        }
        Step::GoHome {
            system_id,
            system_name,
            point,
            refuel,
            shade,
            if_below_kg,
        } => {
            let dest = match (system_name, system_id) {
                (Some(name), Some(id)) => format!("system \"{name}\" ({id})"),
                (Some(name), None) => format!("system \"{name}\""),
                (None, Some(id)) => format!("system {id}"),
                (None, None) => "configured [fuel] home".into(),
            };
            let pt = point
                .map(|p| format!(" at [{:.0}, {:.0}, {:.0}]", p[0], p[1], p[2]))
                .unwrap_or_default();
            let cond = if_below_kg
                .map(|kg| format!(" if ready fuel < {kg:.0} kg (ending mission early)"))
                .unwrap_or_default();
            format!("Route home to {dest}{pt}{cond} (refuel={refuel}, shade={shade})")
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
    pub params_changed: Vec<String>,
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

    let mut params_changed = Vec::new();
    for (k, v) in &new.params {
        match old.params.get(k) {
            None => params_changed.push(format!("+ param {k}: {:?} (default={:?})", v.kind, v.default)),
            Some(ov) if ov != v => params_changed.push(format!(
                "~ param {k}: {:?} -> {:?}",
                ov.default, v.default
            )),
            _ => {}
        }
    }
    for k in old.params.keys() {
        if !new.params.contains_key(k) {
            params_changed.push(format!("- param {k}"));
        }
    }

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
        params_changed,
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
    for p in &diff.params_changed {
        out.push_str(&format!("  {p}\n"));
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
    fn parses_formats_and_hashes_plain_text_mission_with_params() {
        let src = r#"
# Shared tribe starter
mission "Asteroid Shade Refuel"
format 1
allow scopes observe, nav, ship
allow actions travel, refuel, wait
param wait_s: seconds = 30 [5..120]
---
travel category:Asteroid shade
refuel
wait $wait_s
"#;
        let m = parse_mission_doc_str(src).unwrap();
        assert_eq!(m.name.as_deref(), Some("Asteroid Shade Refuel"));
        assert_eq!(m.steps.len(), 3);
        assert!(check_mission_permissions(&m).is_empty());

        let mut overrides = BTreeMap::new();
        overrides.insert("wait_s".into(), "45".into());
        let bound = parse_mission_with_params(src, &overrides).unwrap();
        assert_eq!(bound.steps[2].step, Step::Wait { seconds: 45.0 });

        // Out-of-bounds parameter is rejected.
        overrides.insert("wait_s".into(), "999".into());
        assert!(parse_mission_with_params(src, &overrides).is_err());

        // Formatting round-trips with identical SHA-256.
        let formatted = format_mission_text(&m).unwrap();
        let reparsed = parse_mission_doc_str(&formatted).unwrap();
        assert_eq!(mission_sha256(&m).unwrap(), mission_sha256(&reparsed).unwrap());
    }

    #[test]
    fn rejects_trojan_source_bidi_and_non_ascii_chars() {
        let bidi = "mission \"Safe\"\n---\nwait 10\u{202E}\n";
        let err = parse_mission_doc_str(bidi).unwrap_err();
        assert!(format!("{err:#}").contains("bidirectional"));

        let non_ascii = "mission \"Café\"\n---\nwait 10\n";
        assert!(parse_mission_doc_str(non_ascii).is_err());
    }

    #[test]
    fn rejects_step_exceeding_top_allow_block() {
        let sneaky = r#"
mission "Read Only"
format 1
allow scopes observe
allow actions wait
---
wait 10
uninstall "Leap Booster"
"#;
        let m = parse_mission_doc_str(sneaky).unwrap();
        let diags = check_mission_permissions(&m);
        assert!(diags.iter().any(|d| d.code == "permission_exceeded"));
        assert!(diags.iter().any(|d| d.code == "action_not_allowed"));
    }

    #[test]
    fn a_mission_has_to_declare_what_its_steps_need() {
        let refused = |mission: &str| {
            let checked = parse_mission_doc_str(mission).unwrap().check_allow();
            checked.err().map(|why| why.to_string()).unwrap_or_default()
        };
        // Whoever declares nothing hears what to declare, in both ways to write a mission.
        let bare = r#"[{"do": "undock"}, {"do": "wait", "seconds": 5}]"#;
        for silent in [bare, "mission \"Trip\"\n---\nundock\nwait 5\n"] {
            let why = refused(silent);
            for line in [
                "`allow scopes nav, observe`", "`allow actions undock, wait`",
                r#"{"format": 1, "allow": {"scopes":["nav","observe"],"actions":["undock","wait"]}, "steps": [...]}"#,
            ] {
                assert!(why.contains(line), "{line} is not in: {why}");
            }
        }
        assert_eq!(refused(&declared(bare)), "");

        // A raw call needs the scope of its command as well.
        let call = |command: &str, scopes: &str| {
            refused(&format!(r#"{{"allow": {{"scopes": {scopes}}}, "steps": [{{"do": "call", "command": "{command}"}}]}}"#))
        };
        assert_eq!(call("get_vitals", r#"["observe"]"#), "");
        let why = call("set_throttle", r#"["observe"]"#);
        assert!(why.contains("set_throttle") && why.contains("\"nav\""), "{why}");
        assert!(call("set_throttle", r#"["nav"]"#).contains("\"observe\""));
        assert_eq!(call("set_throttle", r#"["observe", "nav"]"#), "");
        let why = call("sell_everything", r#"["observe", "nav", "cargo", "ship"]"#);
        assert!(why.contains("sell_everything") && why.contains("\"unknown\""), "{why}");
        assert_eq!(call("sell_everything", r#"["observe", "unknown"]"#), "");
        assert_eq!(refused(&declared(r#"[{"do": "call", "command": "sell_everything"}]"#)), "");
        // Many steps that lack the same are one reason.
        let why = refused(r#"{"allow": {"scopes": ["observe"]}, "steps": [{"do": "undock"}, {"do": "undock"}]}"#);
        assert_eq!(why.matches("undock").count(), 1, "{why}");
    }

    #[test]
    fn a_header_names_the_scope_of_what_a_step_does_on_its_way() {
        let lacks = |step: &str, scopes: &str| {
            let text = format!("mission \"Trip\"\nallow scopes {scopes}\n---\n{step}\n");
            let diags = check_mission_permissions(&parse_mission_doc_str(&text).unwrap());
            diags.iter().any(|d| d.code == "permission_exceeded")
        };
        // They can Leap, refuel, scan, refit the ship or break off a cast.
        for step in [
            "shade", "travel type:Barge gap=2000", "travel category:Asteroid shade", "travel point 1 2 3", "route 1 2 3",
            "dock category:Station", "dock category:Station take", "board_ship assembly:\"Barge 1\"", "cast gate_to:\"SYS-B\"",
            "laid_cast point 1 2 3", "static_cast assembly:\"Field Caster\"", "jump gate_to:\"SYS-B\"", "go_home",
            "take_nearby Can", "loot_nearby", "wreck_round", "harvest Grist stock=9 yields=\"Floe:1\"", "extract want=9",
            "scout_system refuel", "creche_exit", "craft \"Printer\" recipe=68 fit",
        ] {
            let but_ship = "observe, nav, cargo, industry";
            assert!(lacks(step, but_ship) && !lacks(step, &format!("{but_ship}, ship")), "{step}");
        }
        for step in ["undock", "backtrack", "wait 5", "scout_system", "craft \"Printer\" recipe=68", "finish_orders"] {
            assert!(!lacks(step, "observe, nav, cargo, industry"), "{step}");
        }
        // Boarding starts with a flight, and what a dock holds goes into the hold.
        assert!(lacks("board_ship assembly:\"Barge 1\"", "observe, ship"));
        assert!(lacks("dock category:Station take", "observe, nav, ship"));
        assert!(!lacks("dock category:Station", "observe, nav, ship"));
        // So does what a drill loots, while an unarmed drill on a named ship needs only what flying needs.
        for (step, needs_more) in [("kite_drill", false), ("kite_drill loot_kills=true", true)] {
            assert_eq!(lacks(step, "observe, nav, ship, combat"), needs_more, "{step}");
            assert!(!lacks(step, "observe, nav, cargo, ship, combat"), "{step}");
        }
        assert!(!lacks("kite_drill unarmed=true ship=\"Bench\"", "observe, nav, ship"));
        let named_declared: Value = serde_json::from_str(&declared(r#"[{"do": "kite_drill", "unarmed": true, "ship": "Bench"}]"#)).unwrap();
        assert_eq!(named_declared["allow"]["scopes"], serde_json::json!(["nav", "observe", "ship"]));
    }

    #[test]
    fn rejects_raw_call_in_plain_text_missions() {
        let raw = "mission \"Bad\"\n---\ncall jettison\n";
        assert!(parse_mission_doc_str(raw).is_err());
    }

    #[test]
    fn the_overlay_says_which_scopes_are_routine() {
        let needed = ["observe", "nav", "cargo", "ship"].map(String::from);
        assert_eq!(beyond_routine(&needed, &[]), ["cargo", "ship"]);
        assert_eq!(beyond_routine(&needed, &["observe".into(), "cargo".into()]), ["nav", "ship"]);
    }

    #[test]
    fn an_explanation_tells_what_a_mission_costs_and_brings_about() {
        const NOTHING: &str = "spends no money, trades nothing and hands over nothing";
        const THROWS: &str = "throws cheap goods out of a full hold";
        let drop_doc = parse_mission_doc_str(
            r#"{"name":"Drop","steps":[{"do":"wreck_round","drop":["Feldspar","Silica"]}]}"#,
        )
        .unwrap();
        let drop_explained = explain_mission(&drop_doc, &LocalOverlay::default()).unwrap();
        assert!(
            drop_explained.contains("proactively jettisons listed bulk goods"),
            "expected proactive drop effect in explanation: {drop_explained}"
        );
        let desc = describe_step(&drop_doc.steps[0].step);
        assert!(desc.contains("dropping Feldspar, Silica"), "expected drop goods in step description: {desc}");
        let mut overlay = LocalOverlay::default();
        overlay.fuel.per_cast_fuel_kg = Some(200.0);
        let (cast, home) = (r#"{"do": "cast", "point": [9e9, 0, 0]}"#, r#"{"do": "go_home"}"#);
        let extract = r#"{"do": "extract"}"#;
        let call = r#"{"do": "call", "command": "stop"}"#;
        for (steps, effects) in [
            (r#"{"do": "wait", "seconds": 5}"#.into(), NOTHING.to_owned()),
            ([cast, extract, cast].join(", "), format!("casts up to 3 time(s), for about 600 kg of fuel; {NOTHING}")),
            (
                [cast, home].join(", "),
                format!(
                    "casts up to 1 time(s), for about 200 kg of fuel; casts to each gate on the way home, and then home; \
                     can leave the system; {NOTHING}"
                ),
            ),
            (
                r#"{"do": "wreck_round", "lookouts": [{"point": [0, 0, 0], "beacons": [[9e5, 0, 0]]}]}"#.into(),
                format!("casts from one wreck field to the next while the fuel lasts; {THROWS}; {NOTHING}"),
            ),
            (r#"{"do": "loot_nearby"}"#.into(), format!("{THROWS}; {NOTHING}")),
            (
                r#"{"do": "board_ship", "target": {"assembly": "Barge 1"}}"#.into(),
                format!("changes to another ship and leaves this one there; {NOTHING}"),
            ),
            (
                r#"{"do": "set_assembly_power", "target": {"assembly": "Barge 1"}}"#.into(),
                format!("switches the power or modules of another ship; {NOTHING}"),
            ),
            (r#"{"do": "kite_drill", "weapon": "Railgun"}"#.into(), format!("fires at raiders; {NOTHING}")),
            (r#"{"do": "kite_drill", "unarmed": true, "ship": "Bench"}"#.into(), NOTHING.to_owned()),
            (r#"{"do": "kite_drill", "loot_kills": true}"#.into(), format!("{THROWS}; fires at raiders; {NOTHING}")),
            (call.into(), "raw calls can spend money, trade and hand over goods as far as their scopes allow".into()),
        ] {
            let mission = parse_mission_doc_str(&declared(&format!("[{steps}]"))).unwrap();
            let explanation = explain_mission(&mission, &overlay).unwrap();
            assert!(explanation.contains(&format!("\nEffects: {effects}\nSteps:\n")), "{steps}: {explanation}");
        }
    }

    #[test]
    fn round_trips_cast_jump_harvest_and_craft_plain_text() {
        let src = r#"
mission "Gate Mine and Craft"
format 1
allow scopes observe, nav, cargo, ship, industry
allow actions cast, jump, harvest, craft, shade
require module "Cutting Laser"
require salves >= 2
---
cast gate_to="System Beta" refuel
jump gate_to="System Beta"
harvest "Bone" stock=1000 yields="Inkstone:50,Lampblack:800" max_cuts=2 cut_s=15
craft "Emergency Printer" recipe=68 runs=1 keep="Platinoids, Salts"
shade
"#;
        let m = parse_mission_doc_str(src).unwrap();
        assert_eq!(m.steps.len(), 5);
        assert!(check_mission_permissions(&m).is_empty());

        let formatted = format_mission_text(&m).unwrap();
        let reparsed = parse_mission_doc_str(&formatted).unwrap();
        assert_eq!(mission_sha256(&m).unwrap(), mission_sha256(&reparsed).unwrap());

        let explanation = explain_mission(&m, &LocalOverlay::default()).unwrap();
        assert!(explanation.contains("Certify and cast to Stargate for \"System Beta\""));
        assert!(explanation.contains("Approach and jump Stargate to \"System Beta\""));
        assert!(explanation.contains("Mine \"Bone\" asteroids"));
        assert!(explanation.contains("Craft recipe 68 on module \"Emergency Printer\" without Platinoids, Salts"), "{explanation}");
    }

    #[test]
    fn round_trips_creche_exit_static_cast_kite_drill_and_finish_orders_plain_text() {
        let src = r#"
mission "Creche and Raider Drill"
format 1
allow scopes observe, nav, ship, cargo, industry, combat
allow actions creche_exit, static_cast, laid_cast, scout_system, backtrack, kite_drill, finish_orders, shade
---
creche_exit
static_cast type:"Static Caster"
laid_cast system="SYS-B" size_ls=2500.5 along="Barge 1" along="Barge 2"
laid_cast point 1000000000 0 -2500000
scout_system expect_system="System Alpha" refuel
backtrack distance=15000
kite_drill weapon="Railgun" types="Frail Mycena" frail_only max_shots=6 max_kills=2 offline_after min_range_m=6000 max_range_m=15000
finish_orders
shade
"#;
        let m = parse_mission_doc_str(src).unwrap();
        assert_eq!(m.steps.len(), 9);
        assert!(check_mission_permissions(&m).is_empty());
        let Step::LaidCast { system, point: None, size_ls: Some(2_500.5), along, .. } = &m.steps[2].step else {
            panic!("{:?}", m.steps[2].step);
        };
        assert_eq!((system.as_deref(), along.join(", ")), (Some("SYS-B"), "Barge 1, Barge 2".into()));

        let formatted = format_mission_text(&m).unwrap();
        let reparsed = parse_mission_doc_str(&formatted).unwrap();
        assert_eq!(mission_sha256(&m).unwrap(), mission_sha256(&reparsed).unwrap());
        let explanation = explain_mission(&m, &LocalOverlay::default()).unwrap();
        assert!(explanation.contains("  1. Outfit from Keeper Assemblies and containers"), "{explanation}");

        // Round-trip extended creche_exit flags and route outside.
        let ext = r#"
mission "Creche Options and Route Outside"
format 1
allow scopes observe, nav, ship, cargo
allow actions creche_exit, route
---
creche_exit take_all
creche_exit require_leap
creche_exit no_outfit
route outside gap=80
route 100 200 300 gap=50
"#;
        let em = parse_mission_doc_str(ext).unwrap();
        assert_eq!(em.steps.len(), 5);
        assert_eq!(em.steps[0].step, Step::CrecheExit { outfit: None, require_leap: None, take_all: Some(true) });
        assert_eq!(em.steps[1].step, Step::CrecheExit { outfit: None, require_leap: Some(true), take_all: None });
        assert_eq!(em.steps[2].step, Step::CrecheExit { outfit: Some(false), require_leap: None, take_all: None });
        assert_eq!(em.steps[3].step, Step::Route { point: None, outside: true, gap: Some(80.0) });
        assert_eq!(em.steps[4].step, Step::Route { point: Some([100.0, 200.0, 300.0]), outside: false, gap: Some(50.0) });
        let formatted_ext = format_mission_text(&em).unwrap();
        let reparsed_ext = parse_mission_doc_str(&formatted_ext).unwrap();
        assert_eq!(mission_sha256(&em).unwrap(), mission_sha256(&reparsed_ext).unwrap());
    }

    #[test]
    fn round_trips_set_module_online_extract_wreck_round_and_extended_plain_syntax() {
        let src = r#"
mission "Full Plain Text Coverage"
format 1
allow scopes observe, nav, ship, cargo, industry, combat
allow actions set_module_online, static_cast, extract, loot_nearby, wreck_round, kite_drill, shade, rename_ship, cast, shield
---
set_module_online "Cutting Laser" on
set_module_online "Leap" online=false
static_cast assembly:"Field Caster"
extract want=250 seconds=90 cast_away=true
loot_nearby type="Can" radius=9000 room=20 keep="Copper:40000,Nickel-iron:94000.5" drop="Feldspar,Silica"
wreck_round room=120 keep="Debris:1000000000" drop="Carbon,Feldspar,Silica" standoff_m=3000 refuel=true fuel_floor_kg=250 min_fd_per_min=2.5 cast_over_m=500000 nearby_m=30000 repeat=true
kite_drill weapon="Railgun" types="Frail Mycena" frail_only=true kills_wanted="Frail Mycena:2,Ostler:1" loot_kills=true room=40 slug_speed_mps=8000 hop_trigger_m=15000 leap_backoff=false abort_other_m=32000 break_on_lock=true follow_lead=true alternate_follow_lead=true launch_s=0.05 alternate_launch_s=0.5 unarmed=true max_ship_mps=1500 cross_mps=1250 offline_after=true move_up_m=250000 watch_s=420
rename_ship "READY TO GO"
cast point 1 2 3 along="First Pilot" refuel along:Second
shade
shield up
shield down
"#;
        let m = parse_mission_doc_str(src).unwrap();
        assert_eq!(m.steps.len(), 12);
        assert!(check_mission_permissions(&m).is_empty());

        let formatted = format_mission_text(&m).unwrap();
        for keep in [
            "keep=\"Copper:40000,Nickel-iron:94000.5\"",
            "drop=\"Feldspar,Silica\"",
            "keep=\"Debris:1000000000\"",
            "drop=\"Carbon,Feldspar,Silica\"",
        ] {
            assert!(formatted.contains(keep), "{formatted}");
        }
        let reparsed = parse_mission_doc_str(&formatted).unwrap();
        assert_eq!(mission_sha256(&m).unwrap(), mission_sha256(&reparsed).unwrap());
        assert_eq!(step_required_scopes(&m.steps[7].step), ["observe", "ship"]);
        assert!(matches!(&m.steps[8].step, Step::Cast { along, .. } if *along == ["First Pilot", "Second"]));
        assert_eq!(step_required_scopes(&m.steps[10].step), ["observe", "ship"]);
        let goes_up = |n: usize| matches!(m.steps[n].step, Step::Shield { up: true, .. });
        assert_eq!([goes_up(10), goes_up(11)], [true, false]);
        for wrong in ["shield", "shield on", "shield up now"] {
            assert!(parse_mission_doc_str(&src.replace("shield up", wrong)).is_err(), "{wrong}");
        }
        let launch = |step: &Step| match step {
            Step::KiteDrill { launch_s, alternate_launch_s, .. } => Some((*launch_s, *alternate_launch_s)),
            _ => None,
        };
        assert_eq!(launch(&m.steps[6].step), Some((Some(0.05), Some(0.5))));
        let told = explain_mission(&m, &LocalOverlay::default()).unwrap();
        for line in ["Name the ship \"READY TO GO\"", "cast to coordinates [1, 2, 3] with First Pilot and Second"] {
            assert!(told.contains(line), "{told}");
        }
    }

    #[test]
    fn round_trips_go_home_plain_text_and_explains_it() {
        let src = r#"
mission "Return Home"
format 1
allow scopes observe, nav, ship
allow actions go_home
---
go_home
go_home system_id=30000001 system="SYS-HOME" point=10000,20000,-30000 refuel=false shade=false if_below_kg=800
"#;
        let m = parse_mission_doc_str(src).unwrap();
        assert_eq!(m.steps.len(), 2);
        assert!(check_mission_permissions(&m).is_empty());

        let formatted = format_mission_text(&m).unwrap();
        let reparsed = parse_mission_doc_str(&formatted).unwrap();
        assert_eq!(mission_sha256(&m).unwrap(), mission_sha256(&reparsed).unwrap());

        let explanation = explain_mission(&m, &LocalOverlay::default()).unwrap();
        assert!(explanation.contains("Route home to configured [fuel] home"));
        assert!(explanation.contains("Route home to system \"SYS-HOME\" (30000001)"));
    }

    #[test]
    fn a_pilot_drill_requires_attack_player_in_allow_actions_and_explains_it() {
        let step = serde_json::json!({"do": "kite_drill", "pilot": 42001});
        let scopes = serde_json::json!(["observe", "nav", "ship", "combat"]);
        // Ordinary kite_drill permission and omitted actions both refuse a drill with pilot.
        for actions in [serde_json::json!(["kite_drill"]), serde_json::json!([])] {
            let raw = serde_json::json!({"format": 1, "allow": {"scopes": scopes, "actions": actions}, "steps": [step]}).to_string();
            let mission = parse_mission_doc_str(&raw).unwrap();
            let err = mission.check_allow().unwrap_err().to_string();
            assert!(err.contains("attack_player"), "{actions}: {err}");
            let diags = check_mission_permissions(&mission);
            assert!(diags.iter().any(|d| d.code == "action_not_allowed" && d.message.contains("attack_player")), "{diags:?}");
        }
        // Declaring attack_player passes permission checks and flags elevated action in explain.
        let allowed = serde_json::json!({"format": 1, "allow": {"scopes": scopes, "actions": ["attack_player"]}, "steps": [step]}).to_string();
        let mission = parse_mission_doc_str(&allowed).unwrap();
        mission.check_allow().unwrap();
        assert!(check_mission_permissions(&mission).is_empty());
        let explained = explain_mission(&mission, &LocalOverlay::default()).unwrap();
        assert!(explained.contains("Actions used: attack_player"), "{explained}");
        assert!(explained.contains("elevated action: attack_player"), "{explained}");
        assert!(explained.contains("attacks one player's ship") && !explained.contains("fires at raiders"), "{explained}");
        assert!(format_mission_text(&mission).is_err());
    }

    #[test]
    fn parameterized_pilot_works_in_both_plain_text_and_json_missions_and_stacks() {
        let mut overrides = BTreeMap::new();
        overrides.insert("pilot".into(), "42001".into());

        // 1. Plain-text `.gmind` mission with `kite_drill pilot=$pilot`.
        let text = "\
mission \"Hunt Pilot\"
format 1
param pilot: integer
allow scopes observe, nav, ship, combat
allow actions attack_player
---
kite_drill pilot=$pilot max_shots=6
";
        let err = parse_mission_doc_str(text).unwrap_err().to_string();
        assert!(err.contains("missing required parameter `pilot`"), "{err}");
        let from_text = parse_mission_with_params(text, &overrides).unwrap();
        from_text.check_allow().unwrap();
        assert!(
            matches!(&from_text.steps[0].step, Step::KiteDrill { pilot: Some(42001), max_shots: Some(6), .. }),
            "{:?}",
            from_text.steps[0].step
        );

        // 2. Format 1 JSON mission with `"pilot": "$pilot"` substituted before deserializing u64.
        let json_src = serde_json::json!({
            "format": 1,
            "name": "Hunt Pilot JSON",
            "allow": { "scopes": ["observe", "nav", "ship", "combat"], "actions": ["attack_player"] },
            "params": { "pilot": { "type": "integer" } },
            "steps": [{ "do": "kite_drill", "pilot": "$pilot", "max_shots": 6 }]
        })
        .to_string();
        let err = parse_mission_doc_str(&json_src).unwrap_err().to_string();
        assert!(err.contains("missing required parameter `pilot`"), "{err}");
        let from_json = parse_mission_with_params(&json_src, &overrides).unwrap();
        from_json.check_allow().unwrap();
        assert!(
            matches!(&from_json.steps[0].step, Step::KiteDrill { pilot: Some(42001), max_shots: Some(6), .. }),
            "{:?}",
            from_json.steps[0].step
        );

        // 3. JSON default parameter applies even when no --param override is passed.
        let json_default = serde_json::json!({
            "format": 1,
            "name": "Hunt Default",
            "allow": { "scopes": ["observe", "nav", "ship", "combat"], "actions": ["attack_player"] },
            "params": { "pilot": { "type": "integer", "default": "777" } },
            "steps": [{ "do": "kite_drill", "pilot": "$pilot" }]
        })
        .to_string();
        let with_default = parse_mission_doc_str(&json_default).unwrap();
        assert!(matches!(&with_default.steps[0].step, Step::KiteDrill { pilot: Some(777), .. }));

        // 4. Stack entry persists `params` and loads the bound pilot cleanly.
        let tmp = tempfile::tempdir().unwrap();
        let mission_path = tmp.path().join("hunt.json");
        let stack_path = tmp.path().join("stack.toml");
        std::fs::write(&mission_path, &json_src).unwrap();
        let new = crate::stack::NewMission {
            path: mission_path.clone(),
            id: Some("hunt-42001".into()),
            priority: Some(1),
            params: overrides,
            renews_file: false,
            queue_next: false,
        };
        crate::stack::add_to_stack(&stack_path, &crate::stack::SavedWork::default(), new).unwrap();
        let stacked = crate::stack::load_stacked_missions_from_file(&stack_path).unwrap();
        assert_eq!(stacked.len(), 1);
        assert!(matches!(
            &stacked[0].mission.steps[0].step,
            Step::KiteDrill { pilot: Some(42001), max_shots: Some(6), .. }
        ));
    }

    #[test]
    fn mission_fight_settings_parse_format_explain_validate_and_require_attack_rights() {
        let plain = "\
mission \"Hunt\"
format 1
allow scopes observe, nav
allow actions wait
when_attacked fight
max_death_chance 1.0
---
wait 5
";
        let m = parse_mission_doc_str(plain).unwrap();
        assert_eq!(m.when_attacked, Some(WhenAttacked::Fight));
        assert_eq!(m.max_death_chance, Some(1.0));
        let formatted = format_mission_text(&m).unwrap();
        assert!(formatted.contains("when_attacked fight\n"), "{formatted}");
        assert!(formatted.contains("max_death_chance 1\n"), "{formatted}");
        let roundtrip = parse_mission_doc_str(&formatted).unwrap();
        assert_eq!(roundtrip.when_attacked, Some(WhenAttacked::Fight));
        assert_eq!(roundtrip.max_death_chance, Some(1.0));

        let explained = explain_mission(&m, &LocalOverlay::default()).unwrap();
        assert!(explained.contains("when_attacked=fight"), "{explained}");
        assert!(explained.contains("max_death_chance=1"), "{explained}");

        // Widening combat posture requires Fire + AttackPlayer when shared.
        assert_eq!(m.needed_rights(), vec![Right::Fire, Right::AttackPlayer]);

        // JSON format: 1 parsing + tighter/leave settings do not require AttackPlayer.
        let json_leave = serde_json::json!({
            "format": 1,
            "name": "Safe Transit",
            "allow": { "scopes": ["observe"], "actions": ["wait"] },
            "when_attacked": "leave",
            "max_death_chance": 0.05,
            "steps": [{ "do": "wait", "seconds": 2 }]
        })
        .to_string();
        let safe = parse_mission_doc_str(&json_leave).unwrap();
        assert_eq!(safe.when_attacked, Some(WhenAttacked::Leave));
        assert_eq!(safe.max_death_chance, Some(0.05));
        assert!(safe.needed_rights().is_empty());

        // Out-of-range max_death_chance is rejected in both JSON and plain text.
        let bad_json = serde_json::json!({
            "format": 1,
            "allow": { "scopes": ["observe"], "actions": ["wait"] },
            "max_death_chance": 1.2,
            "steps": [{ "do": "wait", "seconds": 1 }]
        })
        .to_string();
        assert!(parse_mission_doc_str(&bad_json).unwrap_err().to_string().contains("max_death_chance"));
        assert!(
            parse_mission_doc_str("format 1\nmax_death_chance 1.5\n---\nwait 1\n")
                .unwrap_err()
                .to_string()
                .contains("max_death_chance")
        );
    }

    #[test]
    fn mission_avoid_zones_and_wreck_round_clear_parse_format_explain_and_set_rights() {
        let plain = "\
mission \"Safe Wrecks\"
format 1
allow scopes observe, nav, cargo, ship, combat
allow actions wreck_round
avoid \"Caird Nest\" 1000000 2000000 3000000 500000 system=30000001
---
wreck_round clear=\"Railgun\" repeat=true
";
        let m = parse_mission_doc_str(plain).unwrap();
        assert_eq!(m.avoid_zones.len(), 1);
        assert_eq!(m.avoid_zones[0].name, "Caird Nest");
        assert_eq!(m.avoid_zones[0].solar_system_id, Some(30000001));
        assert_eq!(m.avoid_zones[0].radius_m, 500_000.0);
        assert_eq!(m.needed_rights(), vec![Right::Jettison, Right::Fire]);
        let formatted = format_mission_text(&m).unwrap();
        assert!(
            formatted.contains("avoid \"Caird Nest\" 1000000 2000000 3000000 500000 system=30000001\n"),
            "{formatted}"
        );
        assert!(formatted.contains("wreck_round repeat=true clear=\"Railgun\"\n"), "{formatted}");
        let roundtrip = parse_mission_doc_str(&formatted).unwrap();
        assert_eq!(roundtrip.avoid_zones, m.avoid_zones);
        assert_eq!(roundtrip.steps, m.steps);

        let explained = explain_mission(&m, &LocalOverlay::default()).unwrap();
        assert!(explained.contains("Avoid zones: \"Caird Nest\" (500 km)"), "{explained}");
        assert!(explained.contains("clearing survivable feral packs"), "{explained}");

        // Without clear, wreck_round keeps non-combat scopes and Jettison-only rights.
        let no_clear = parse_mission_doc_str(r#"[{"do": "wreck_round"}]"#).unwrap();
        assert_eq!(no_clear.needed_rights(), vec![Right::Jettison]);
        assert!(!no_clear.steps[0].step.required_scopes().contains(&"combat"));
    }

    #[test]
    fn can_put_and_can_take_parse_format_explain_and_pass_strict_lint() {
        let plain = "\
mission \"Hand over Water\"
format 1
allow scopes observe, cargo
allow actions can_put, can_take
---
can_put items=\"Carbon:all,Water:200\"
can_take 9000000000000000001
";
        let m = parse_mission_doc_str(plain).unwrap();
        assert_eq!(m.needed_rights(), vec![Right::Jettison]);
        assert_eq!(m.steps[0].step.required_scopes(), vec!["observe", "cargo"]);
        assert_eq!(m.steps[1].step.required_scopes(), vec!["observe", "cargo"]);
        let formatted = format_mission_text(&m).unwrap();
        assert!(formatted.contains("can_put items=\"Carbon:all,Water:200\"\n"), "{formatted}");
        assert!(formatted.contains("can_take 9000000000000000001\n"), "{formatted}");
        assert_eq!(parse_mission_doc_str(&formatted).unwrap().steps, m.steps);

        // Strict lint accepts both steps (including can_take numeric ball_id) and rejects bad ones.
        let lint = crate::lint::lint_mission(
            &m,
            crate::lint::LintOptions { strict: true },
        );
        assert!(!lint.has_errors(), "{:?}", lint.diagnostics);

        // Numeric JSON ball_id also parses cleanly.
        let numeric = parse_mission_doc_str(
            r#"{"format":1,"allow":{"scopes":["observe","cargo"],"actions":["can_take"]},"steps":[{"do":"can_take","ball_id":777001}]}"#,
        )
        .unwrap();
        assert_eq!(numeric.steps[0].step, Step::CanTake { ball_id: Some("777001".into()) });

        // explain_mission must not claim "hands over nothing" when can_put is present.
        let explained = explain_mission(&m, &LocalOverlay::default()).unwrap();
        assert!(explained.contains("puts named goods into a jettison can in space"), "{explained}");
        assert!(!explained.contains("hands over nothing"), "{explained}");
        assert!(!explained.contains("throws cheap goods out of a full hold"), "{explained}");

        // Invalid can_put / can_take inputs fail cleanly.
        assert!(parse_mission_doc_str(r#"[{"do":"can_put","items":{}}]"#).is_err());
        assert!(parse_mission_doc_str(r#"[{"do":"can_put","items":{"Water":0}}]"#).is_err());
        assert!(parse_mission_doc_str(r#"[{"do":"can_put","items":{"Water":"some"}}]"#).is_err());
        assert!(parse_mission_doc_str(r#"[{"do":"can_take","ball_id":"not-a-number"}]"#).is_err());
        assert!(parse_mission_doc_str(r#"[{"do":"can_take","ball_id":"0"}]"#).is_err());
    }
}

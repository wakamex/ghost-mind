//! Mission-supplied Python override functions (`on_stranger` and `on_escape`) run directly on
//! the ship inside the daemon loop without waiting for an agent.

use schemars::JsonSchema;
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;

/// A mission-supplied Python decision function (`on_stranger` or `on_escape`) carried on a
/// `fly(...)` order or JSON mission so the daemon invokes `entry(ctx)` locally on the ship.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PolicyFn {
    /// Self-contained Python source defining `entry` (plus any helper definitions and constants
    /// extracted from the mission script).
    pub source: String,
    /// Name of the Python function to call (`entry(ctx)`).
    pub entry: String,
    /// Script `args` snapshot exposed as global `args` when the function runs.
    #[serde(default, skip_serializing_if = "Value::is_null")]
    pub args: Value,
}

impl PolicyFn {
    /// Builds a [`PolicyFn`] from a raw Python source snippet containing at least one top-level
    /// `def <name>(...):` definition, using the last top-level `def` as the entry point.
    pub fn from_source(source: impl Into<String>, args: Value) -> Result<Self, String> {
        let source = source.into();
        let entry = extract_last_top_level_def(&source)
            .ok_or_else(|| "policy source must define a top-level Python `def name(ctx):` function".to_owned())?;
        Ok(Self { source, entry, args })
    }
}

/// Decision returned by a mission's `on_stranger(ctx)` or `on_escape(ctx)` function.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PolicyDecision {
    /// Keep flying the mission; no built-in gmind escape overrules this decision.
    Stay,
    /// Trigger or continue an escape away from the threat or heat.
    Escape,
    /// Stand and fight back against the attacker or hostile stranger.
    Fight,
    /// Stop and cancel the active mission order cleanly.
    Stop,
    /// Delegate to gmind's built-in default decision.
    Default,
}

impl PolicyDecision {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Stay => "stay",
            Self::Escape => "escape",
            Self::Fight => "fight",
            Self::Stop => "stop",
            Self::Default => "default",
        }
    }

    /// Parses a string decision returned by Python (`stay`, `escape`, `fight`, `stop`, `default`
    /// and clear synonyms such as `continue`, `leave`, `flee`, `defend`, `abort`).
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "stay" | "continue" | "ignore" | "hold" => Some(Self::Stay),
            "escape" | "leave" | "flee" | "retreat" => Some(Self::Escape),
            "fight" | "defend" | "engage" => Some(Self::Fight),
            "stop" | "abort" | "cancel" => Some(Self::Stop),
            "default" | "" => Some(Self::Default),
            _ => None,
        }
    }
}

/// Where an escape from raiders is to cast first.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EscapeTo {
    /// The `home_point` of the overlay.
    Home,
    /// A point in the system where the ship is.
    Point([f64; 3]),
}

impl EscapeTo {
    /// Parses what Python returned: `"home"` or `[x, y, z]`.
    pub fn parse(raw: &Value) -> Option<Self> {
        if raw.as_str().is_some_and(|name| name.trim().eq_ignore_ascii_case("home")) {
            return Some(Self::Home);
        }
        serde_json::from_value(raw.clone()).ok().map(Self::Point)
    }
}

/// How a harvest or an extract comes back to where it was interrupted when the mission goes on after an escape from
/// raiders, as far as `on_escape` says.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct ComeBack {
    /// How many seconds it waits for the raiders to leave that place.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wait_s: Option<f64>,
    /// How far (m) from there the raiders with guns have to be then.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clear_m: Option<f64>,
    /// How often it sets out for there at most.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_returns: Option<u32>,
}

impl ComeBack {
    /// The same with what an `earlier` reply has said where this one says nothing.
    pub fn or(self, earlier: Self) -> Self {
        Self {
            wait_s: self.wait_s.or(earlier.wait_s),
            clear_m: self.clear_m.or(earlier.clear_m),
            max_returns: self.max_returns.or(earlier.max_returns),
        }
    }
}

/// Evaluated outcome from one invocation of a mission's [`PolicyFn`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PolicyOutcome {
    pub decision: PolicyDecision,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// Where an escape from raiders casts first, by `on_escape`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub to: Option<EscapeTo>,
    /// Whether it casts to `to` even where that gives away home or a hidden base.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub may_reveal: bool,
    /// Whether the mission goes on after an escape from raiders, by `on_escape`. `None` when it says nothing of that.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub go_on: Option<bool>,
    #[serde(flatten)]
    pub come_back: ComeBack,
}

impl PolicyOutcome {
    pub fn new(decision: PolicyDecision, reason: Option<String>) -> Self {
        Self { decision, reason, to: None, may_reveal: false, go_on: None, come_back: ComeBack::default() }
    }
}

/// Returns the identifier of the last top-level `def <name>(` in `source`, if any.
pub fn extract_last_top_level_def(source: &str) -> Option<String> {
    let mut last = None;
    for line in source.lines() {
        if let Some(rest) = line.strip_prefix("def ") {
            let name_end = rest
                .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                .unwrap_or(rest.len());
            let name = &rest[..name_end];
            if !name.is_empty() && rest[name_end..].trim_start().starts_with('(') {
                last = Some(name.to_owned());
            }
        }
    }
    last
}

/// Returns true when `source` defines a top-level `def <name>(`.
pub fn has_top_level_def(source: &str, name: &str) -> bool {
    for line in source.lines() {
        if let Some(rest) = line.strip_prefix("def ")
            && let Some(after) = rest.strip_prefix(name)
            && after.trim_start().starts_with('(')
        {
            return true;
        }
    }
    false
}

/// Deserializes `Option<PolicyFn>` in JSON missions from either `null`, a structured [`PolicyFn`]
/// object, or a plain Python source string defining `def name(ctx): ...`.
pub fn deserialize_opt_policy_fn<'de, D>(deserializer: D) -> Result<Option<PolicyFn>, D::Error>
where
    D: Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum RawPolicyFn {
        Source(String),
        Full(PolicyFn),
    }
    let opt = Option::<RawPolicyFn>::deserialize(deserializer)?;
    match opt {
        None => Ok(None),
        Some(RawPolicyFn::Full(p)) => Ok(Some(p)),
        Some(RawPolicyFn::Source(src)) => {
            PolicyFn::from_source(src, Value::Null).map(Some).map_err(serde::de::Error::custom)
        }
    }
}

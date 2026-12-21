//! Typed Ghost Protocol mission parser, linter, target resolver, safety check, and runner.

pub mod lint;
pub mod resolve;
pub mod runner;
pub mod safety;
pub mod step;

pub use lint::{Diagnostic, LintOptions, LintReport, Severity, lint_steps, lint_str};
pub use resolve::{
    ResolvedAbility, ResolvedModule, ResolvedTarget, ShadeGeometry, anti_sun_point,
    compute_anti_sun_shade_point, resolve_ability, resolve_module, resolve_target,
};
pub use runner::{RunOptions, RunReport, StepOutcome, run_mission};
pub use safety::{
    NearbyShipSummary, SafetyLimits, SafetySnapshot, SafetyVerdict, evaluate_inflight,
    evaluate_preflight, read_safety_snapshot,
};
pub use step::{
    MissionStep, ModuleTarget, RiskOverrides, STEP_DOCS, Step, StepDoc, Target, WreckLookout,
    mission_json_schema, parse_mission_file, parse_mission_str, parse_mission_values,
};

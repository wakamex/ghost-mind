//! Static mission linter.
//!
//! Parses a mission strictly (refusing unknown steps and unknown fields), then checks semantic
//! invariants, portability (warning or failing on hardcoded IDs and raw `call` steps), and safe
//! shaded endings.

use crate::exec::combat;
use crate::mission::{Mission, check_mission_permissions};
use crate::step::{MissionStep, Step, parse_mission_str};
use serde::Serialize;

/// Commands that gmind unconditionally forbids in raw `{"do": "call", ...}` steps even when
/// `--allow-raw-call` is enabled (for example Sigils 0.8.3.0's `self_destruct`).
pub fn is_forbidden_raw_command(command: &str) -> bool {
    command.trim().eq_ignore_ascii_case("self_destruct")
}

/// Diagnostic severity emitted by the mission linter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Severity {
    Error,
    Warning,
}

/// One lint finding tied to an optional step index.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Diagnostic {
    pub severity: Severity,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub step: Option<usize>,
    pub code: String,
    pub message: String,
}

/// Linter configuration.
#[derive(Debug, Clone, Copy, Default)]
pub struct LintOptions {
    /// When true, portability and safety-boundary warnings (hardcoded IDs, raw `call`, risk
    /// overrides) are promoted to errors.
    pub strict: bool,
}

/// Result of parsing and linting a mission.
#[derive(Debug, Clone)]
pub struct LintReport {
    pub steps: Vec<MissionStep>,
    pub diagnostics: Vec<Diagnostic>,
}

impl LintReport {
    pub fn has_errors(&self) -> bool {
        self.diagnostics
            .iter()
            .any(|d| d.severity == Severity::Error)
    }

    pub fn error_count(&self) -> usize {
        self.diagnostics
            .iter()
            .filter(|d| d.severity == Severity::Error)
            .count()
    }

    pub fn warning_count(&self) -> usize {
        self.diagnostics
            .iter()
            .filter(|d| d.severity == Severity::Warning)
            .count()
    }
}

/// Parses and lints a JSON mission string.
pub fn lint_str(input: &str, options: LintOptions) -> LintReport {
    match parse_mission_str(input) {
        Ok(steps) => lint_steps(steps, options),
        Err(err) => LintReport {
            steps: Vec::new(),
            diagnostics: vec![Diagnostic {
                severity: Severity::Error,
                step: None,
                code: "parse_error".into(),
                message: format!("{err:#}"),
            }],
        },
    }
}

/// Lints a full `Mission` (steps plus top-of-file `allow` permission/scope block).
pub fn lint_mission(mission: &Mission, options: LintOptions) -> LintReport {
    let mut report = lint_steps(mission.steps.clone(), options);
    report.diagnostics.extend(check_mission_permissions(mission));
    report
}

/// Lints an already-parsed sequence of mission steps.
pub fn lint_steps(steps: Vec<MissionStep>, options: LintOptions) -> LintReport {
    let mut diagnostics = Vec::new();
    let strict_sev = if options.strict {
        Severity::Error
    } else {
        Severity::Warning
    };

    if steps.is_empty() {
        diagnostics.push(Diagnostic {
            severity: Severity::Error,
            step: None,
            code: "empty_mission".into(),
            message: "mission contains no steps".into(),
        });
        return LintReport { steps, diagnostics };
    }

    for (idx, ms) in steps.iter().enumerate() {
        if ms.risk.hull_floor.is_some()
            && ms
                .risk
                .hull_floor_reason
                .as_deref()
                .is_none_or(|r| r.trim().is_empty())
            && ms
                .risk
                .reason
                .as_deref()
                .is_none_or(|r| r.trim().is_empty())
        {
            diagnostics.push(Diagnostic {
                severity: Severity::Error,
                step: Some(idx),
                code: "hull_floor_unexplained".into(),
                message: "hull_floor requires a non-empty hull_floor_reason or reason".into(),
            });
        }

        if ms.risk.has_any() {
            diagnostics.push(Diagnostic {
                severity: strict_sev,
                step: Some(idx),
                code: "risk_override".into(),
                message: "step carries risk-envelope override fields that gmind run refuses".into(),
            });
        }

        match &ms.step {
            Step::Travel {
                target,
                point,
                gap,
                expect,
                fallback,
                ..
            } => {
                if target.is_none() && point.is_none() {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "travel_missing_destination".into(),
                        message: "travel step must specify either target or point".into(),
                    });
                }
                if target.is_some() && point.is_some() {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "travel_ambiguous_destination".into(),
                        message: "travel step cannot specify both target and point".into(),
                    });
                }
                if let Some(t) = target
                    && t.is_hardcoded_id()
                {
                    diagnostics.push(Diagnostic {
                        severity: strict_sev,
                        step: Some(idx),
                        code: "non_portable_id".into(),
                        message: "travel target uses a hardcoded ball_id; use {\"type\": ...} or {\"category\": ...}".into(),
                    });
                }
                if let Some(p) = point {
                    check_vec3(p, idx, "point", &mut diagnostics);
                }
                if let Some(g) = gap {
                    check_non_negative(*g, idx, "gap", &mut diagnostics);
                }
                if expect.is_some() && fallback.is_none() {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "travel_missing_fallback".into(),
                        message: "travel step with expect also requires fallback coordinates".into(),
                    });
                }
                if let Some(fb) = fallback {
                    check_vec3(fb, idx, "fallback", &mut diagnostics);
                }
            }
            Step::Route { point, gap } => {
                check_vec3(point, idx, "point", &mut diagnostics);
                if let Some(g) = gap {
                    check_non_negative(*g, idx, "gap", &mut diagnostics);
                }
            }
            Step::Shade { radius, clearance } => {
                if let Some(r) = radius {
                    check_positive(*r, idx, "radius", &mut diagnostics);
                }
                if let Some(c) = clearance {
                    check_non_negative(*c, idx, "clearance", &mut diagnostics);
                }
            }
            Step::Wait { seconds } => {
                if !seconds.is_finite() || *seconds < 0.0 {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "invalid_number".into(),
                        message: "wait seconds must be a finite non-negative number".into(),
                    });
                } else if *seconds == 0.0 {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Warning,
                        step: Some(idx),
                        code: "zero_wait".into(),
                        message: "wait step has seconds = 0".into(),
                    });
                }
            }
            Step::Dock { target, .. }
            | Step::BoardShip { target }
            | Step::SetAssemblyPower { target, .. }
            | Step::StaticCast { target } => {
                if target.is_hardcoded_id() {
                    diagnostics.push(Diagnostic {
                        severity: strict_sev,
                        step: Some(idx),
                        code: "non_portable_id".into(),
                        message: format!(
                            "{} target uses a hardcoded ball_id (space ball_ids rotate on server restart); prefer {{\"assembly\": \"...\"}} or {{\"ship_item_id\": ...}}",
                            ms.step.kind()
                        ),
                    });
                }
            }
            Step::SetAssemblyModuleOnline { target, module, .. } => {
                if target.is_hardcoded_id() {
                    diagnostics.push(Diagnostic {
                        severity: strict_sev,
                        step: Some(idx),
                        code: "non_portable_id".into(),
                        message: "set_assembly_module_online target uses a hardcoded ball_id (space ball_ids rotate on server restart); prefer {\"assembly\": \"...\"} or {\"ship_item_id\": ...}".into(),
                    });
                }
                if module.is_hardcoded_id() {
                    diagnostics.push(Diagnostic {
                        severity: strict_sev,
                        step: Some(idx),
                        code: "non_portable_id".into(),
                        message: "set_assembly_module_online uses a numeric module_id; name the module type instead".into(),
                    });
                }
            }
            Step::SetModuleOnline { module, .. } => {
                if module.is_hardcoded_id() {
                    diagnostics.push(Diagnostic {
                        severity: strict_sev,
                        step: Some(idx),
                        code: "non_portable_id".into(),
                        message: "set_module_online uses a numeric module_id; name the module type instead".into(),
                    });
                }
            }
            Step::Craft {
                module, module_id, ..
            } => {
                if module.is_none() && module_id.is_none() {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "craft_missing_module".into(),
                        message: "craft step requires module (by type name) or module_id".into(),
                    });
                }
                if module_id.is_some() || module.as_ref().is_some_and(|m| m.is_hardcoded_id()) {
                    diagnostics.push(Diagnostic {
                        severity: strict_sev,
                        step: Some(idx),
                        code: "non_portable_id".into(),
                        message: "craft uses a numeric module_id; resolve by module type name instead".into(),
                    });
                }
            }
            Step::LaidCast { system, point, size_ls, .. } => {
                if let Some(size) = size_ls {
                    check_positive(*size, idx, "size_ls", &mut diagnostics);
                }
                if system.is_some() == point.is_some() || (size_ls.is_some() && system.is_none()) {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "laid_cast_destination".into(),
                        message: "laid_cast step requires either system, with or without its size_ls, or point".into(),
                    });
                }
                if let Some(p) = point {
                    check_vec3(p, idx, "point", &mut diagnostics);
                }
            }
            Step::Cast {
                target_id,
                point,
                gate_to,
                exit_candidates,
                ..
            } => {
                let has_dest = target_id.is_some()
                    || point.is_some()
                    || gate_to.is_some()
                    || exit_candidates.as_ref().is_some_and(|c| !c.is_empty());
                if !has_dest {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "cast_missing_destination".into(),
                        message: "cast step requires target_id, point, gate_to, or exit_candidates".into(),
                    });
                }
                if target_id.is_some() {
                    diagnostics.push(Diagnostic {
                        severity: strict_sev,
                        step: Some(idx),
                        code: "non_portable_id".into(),
                        message: "cast uses a hardcoded target_id; prefer gate_to (for stargates) or portable targets when sharing missions".into(),
                    });
                }
                if let Some(p) = point {
                    check_vec3(p, idx, "point", &mut diagnostics);
                }
            }
            Step::Jump { target, gate_to } => {
                if target.is_none() && gate_to.is_none() {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "jump_missing_target".into(),
                        message: "jump step requires target or gate_to".into(),
                    });
                }
                if target.as_ref().is_some_and(|t| t.is_hardcoded_id()) {
                    diagnostics.push(Diagnostic {
                        severity: strict_sev,
                        step: Some(idx),
                        code: "non_portable_id".into(),
                        message: "jump target uses a hardcoded ball_id; prefer gate_to".into(),
                    });
                }
            }
            Step::Recharge { to } => {
                check_positive(*to, idx, "to", &mut diagnostics);
            }
            Step::Harvest {
                target,
                stock,
                yields,
                ..
            } => {
                check_positive(*stock, idx, "stock", &mut diagnostics);
                if yields.is_empty() {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "harvest_empty_yields".into(),
                        message: "harvest step requires a non-empty yields map".into(),
                    });
                }
                if target.as_ref().is_some_and(|t| t.is_hardcoded_id()) {
                    diagnostics.push(Diagnostic {
                        severity: strict_sev,
                        step: Some(idx),
                        code: "non_portable_id".into(),
                        message: "harvest target uses a hardcoded ball_id".into(),
                    });
                }
            }
            Step::Extract { cast_target_id, .. } => {
                if cast_target_id.is_some() {
                    diagnostics.push(Diagnostic {
                        severity: strict_sev,
                        step: Some(idx),
                        code: "non_portable_id".into(),
                        message: "extract uses a hardcoded cast_target_id".into(),
                    });
                }
            }
            Step::WreckRound {
                lookouts,
                return_to,
                scanner,
                scanner_id,
                ..
            } => {
                if lookouts.is_empty() {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "wreck_round_empty_lookouts".into(),
                        message: "wreck_round requires at least one lookout point".into(),
                    });
                }
                for (li, lk) in lookouts.iter().enumerate() {
                    check_vec3(&lk.point, idx, &format!("lookouts[{li}].point"), &mut diagnostics);
                    for (bi, b) in lk.beacons.iter().enumerate() {
                        check_vec3(b, idx, &format!("lookouts[{li}].beacons[{bi}]"), &mut diagnostics);
                    }
                }
                if let Some(rt) = return_to {
                    check_vec3(rt, idx, "return_to", &mut diagnostics);
                }
                if scanner_id.is_some() || scanner.as_ref().is_some_and(|m| m.is_hardcoded_id()) {
                    diagnostics.push(Diagnostic {
                        severity: strict_sev,
                        step: Some(idx),
                        code: "non_portable_id".into(),
                        message: "wreck_round uses a numeric scanner_id; resolve by module type instead".into(),
                    });
                }
                if ms.step.repeats() && idx + 1 < steps.len() {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "wreck_round_never_ends".into(),
                        message: "a wreck_round that repeats has to be the last step, because no other gets its turn".into(),
                    });
                }
            }
            Step::KiteDrill {
                target_ball_id,
                leap_backoff,
                hop_trigger_m,
                min_range_m,
                max_range_m,
                ..
            } => {
                if target_ball_id.is_some() {
                    diagnostics.push(Diagnostic {
                        severity: strict_sev,
                        step: Some(idx),
                        code: "non_portable_id".into(),
                        message: "kite_drill uses a hardcoded target_ball_id".into(),
                    });
                }
                let back_off_m = combat::back_off_m(*leap_backoff, *hop_trigger_m, *min_range_m);
                let reach_m = combat::drill_reach_m(max_range_m.unwrap_or(combat::NPCS_LISTED_M), back_off_m);
                if reach_m > combat::NPCS_LISTED_M {
                    let listed_km = combat::NPCS_LISTED_M / 1_000.0;
                    diagnostics.push(Diagnostic {
                        severity: strict_sev,
                        step: Some(idx),
                        code: "kite_drill_out_of_sight".into(),
                        message: format!(
                            "kite_drill works up to {:.1} km from its target, but the game lists NPC ships only within \
                             about {listed_km:.0} km, so it never finds a target farther away and loses one that it \
                             leaps back from past that",
                            reach_m / 1_000.0
                        ),
                    });
                }
            }
            Step::Call {
                command, arguments, ..
            } => {
                if command.trim().is_empty() {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "call_empty_command".into(),
                        message: "call step requires a non-empty command name".into(),
                    });
                } else if is_forbidden_raw_command(command) {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "forbidden_command".into(),
                        message: format!(
                            "raw call \"{command}\" is unconditionally forbidden by gmind"
                        ),
                    });
                }
                let is_assembly_cmd = matches!(
                    command.trim().to_ascii_lowercase().as_str(),
                    "dock"
                        | "board_ship"
                        | "get_assembly_panel"
                        | "set_assembly_power"
                        | "set_assembly_module_online"
                );
                if is_assembly_cmd
                    && arguments.get("ball_id").is_some_and(|v| !v.is_null())
                {
                    diagnostics.push(Diagnostic {
                        severity: strict_sev,
                        step: Some(idx),
                        code: "non_portable_id".into(),
                        message: format!(
                            "raw call \"{command}\" hardcodes an Assembly ball_id (space ball_ids rotate on server restart); use the typed step with {{\"assembly\": \"...\"}} or {{\"ship_item_id\": ...}}"
                        ),
                    });
                }
                diagnostics.push(Diagnostic {
                    severity: strict_sev,
                    step: Some(idx),
                    code: "raw_call".into(),
                    message: format!(
                        "raw call \"{command}\" bypasses typed mission steps; avoid in shared missions"
                    ),
                });
            }
            _ => {}
        }
    }

    if !ends_in_safe_cover(&steps) {
        diagnostics.push(Diagnostic {
            severity: Severity::Warning,
            step: Some(steps.len() - 1),
            code: "unshaded_end".into(),
            message: "mission does not end in shade or docked; add a shade step or travel with \"shade\": true".into(),
        });
    }

    LintReport { steps, diagnostics }
}

fn ends_in_safe_cover(steps: &[MissionStep]) -> bool {
    let mut shaded = false;
    for ms in steps {
        match &ms.step {
            Step::Shade { .. } => shaded = true,
            Step::GoHome { shade, .. } => shaded = *shade,
            Step::Travel { shade, .. } => shaded = *shade == Some(true),
            Step::Dock { stay, .. } => shaded = *stay,
            Step::Wait { .. }
            | Step::Recharge { .. }
            | Step::Use { .. }
            | Step::Refuel { .. }
            | Step::SetModuleOnline { .. }
            | Step::SetAssemblyPower { .. }
            | Step::SetAssemblyModuleOnline { .. } => {}
            _ => shaded = false,
        }
    }
    shaded
}

fn check_vec3(v: &[f64; 3], step: usize, field: &str, out: &mut Vec<Diagnostic>) {
    if !v.iter().all(|c| c.is_finite()) {
        out.push(Diagnostic {
            severity: Severity::Error,
            step: Some(step),
            code: "invalid_number".into(),
            message: format!("{field} coordinates must be finite numbers"),
        });
    }
}

fn check_non_negative(val: f64, step: usize, field: &str, out: &mut Vec<Diagnostic>) {
    if !val.is_finite() || val < 0.0 {
        out.push(Diagnostic {
            severity: Severity::Error,
            step: Some(step),
            code: "invalid_number".into(),
            message: format!("{field} must be a finite non-negative number"),
        });
    }
}

fn check_positive(val: f64, step: usize, field: &str, out: &mut Vec<Diagnostic>) {
    if !val.is_finite() || val <= 0.0 {
        out.push(Diagnostic {
            severity: Severity::Error,
            step: Some(step),
            code: "invalid_number".into(),
            message: format!("{field} must be a finite positive number"),
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_kite_drill_that_would_lose_sight_of_its_targets_is_flagged() {
        let flagged = |fields: &str| {
            let raw = format!(r#"[{{"do": "kite_drill", "types": ["Frail Mycena"]{fields}}}]"#);
            let report = lint_str(&raw, LintOptions { strict: true });
            report.diagnostics.iter().any(|d| d.code == "kite_drill_out_of_sight")
        };
        for (fields, out_of_sight) in [
            ("", false),
            (r#", "max_range_m": 35000, "hop_trigger_m": 15000"#, false),
            (r#", "max_range_m": 43000"#, true),
            (r#", "hop_trigger_m": 37000"#, true),
            (r#", "min_range_m": 37000, "leap_backoff": false"#, false),
        ] {
            assert_eq!(flagged(fields), out_of_sight, "{fields}");
        }
    }

    #[test]
    fn clean_starter_mission_passes_strict_lint() {
        let raw = r#"[
            {"do": "travel", "target": {"category": "Asteroid"}, "shade": true},
            {"do": "wait", "seconds": 30}
        ]"#;
        let report = lint_str(raw, LintOptions { strict: true });
        assert_eq!(report.error_count(), 0);
        assert_eq!(report.warning_count(), 0);
    }

    #[test]
    fn strict_mode_rejects_hardcoded_ids_and_raw_calls() {
        let raw = r#"[
            {"do": "travel", "target": "9000000000000000001", "shade": true},
            {"do": "call", "command": "get_temperature", "arguments": {}}
        ]"#;
        let relaxed = lint_str(raw, LintOptions { strict: false });
        assert_eq!(relaxed.error_count(), 0);
        assert!(relaxed.warning_count() >= 2);

        let strict = lint_str(raw, LintOptions { strict: true });
        assert!(strict.has_errors());
    }

    #[test]
    fn a_laid_cast_goes_to_one_place() {
        for (fields, errors) in [
            (r#""system": "SYS-B""#, 0),
            (r#""system": "SYS-B", "size_ls": 2500.5"#, 0),
            (r#""system": "SYS-B", "size_ls": -2500.5"#, 1),
            (r#""point": [1e9, 0, 0], "size_ls": 2500.5"#, 1),
            (r#""point": [1e9, 0, 0]"#, 0),
            (r#""system": "SYS-B", "point": [1e9, 0, 0]"#, 1),
            (r#""along": ["Barge"]"#, 1),
        ] {
            let raw = format!(r#"[{{"do": "laid_cast", {fields}}}]"#);
            assert_eq!(lint_str(&raw, LintOptions { strict: true }).error_count(), errors, "{fields}");
        }
    }

    #[test]
    fn nothing_follows_a_round_that_repeats() {
        let round = r#"{"do": "wreck_round", "lookouts": [{"point": [1e9, 0, 0]}], "repeat": true}"#;
        for (steps, errors) in [
            (format!(r#"[{{"do": "undock"}}, {round}]"#), 0),
            (format!(r#"[{round}, {{"do": "shade"}}]"#), 1),
            (format!(r#"[{}, {{"do": "shade"}}]"#, round.replace("true", "false")), 0),
        ] {
            assert_eq!(lint_str(&steps, LintOptions { strict: true }).error_count(), errors, "{steps}");
        }
    }

    #[test]
    fn warns_on_unshaded_end() {
        let raw = r#"[{"do": "travel", "target": {"category": "Asteroid"}}]"#;
        let report = lint_str(raw, LintOptions { strict: false });
        assert_eq!(report.error_count(), 0);
        assert!(report.diagnostics.iter().any(|d| d.code == "unshaded_end"));
    }
}

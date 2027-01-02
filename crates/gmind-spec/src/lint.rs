//! Static mission linter.
//!
//! Parses a mission strictly (refusing unknown steps and unknown fields), then checks semantic
//! invariants, portability (warning or failing on hardcoded IDs and raw `call` steps), and safe
//! shaded endings.

use crate::mission::Mission;
use crate::step::{FlightTo, MissionStep, Step, Target};
use anyhow::{Result, ensure};
use gmind_client::WALLET_COMMANDS;
use serde::Serialize;
use std::fmt;

/// The longest name that the game takes for a ship.
const MAX_SHIP_NAME: usize = 20;

const KNOWN_EXTERIOR_MODULES: &[&str] = &[
    "Cast Torch",
    "Crude Matter Extractor",
    "Cutting Laser",
    "Directional Scanner",
    "Docking Clamp",
    "Hatch",
    "Headlight",
    "Leap Booster",
    "Leap Twin Booster",
    "Mining Laser",
    "Needle",
    "Railgun",
    "Stuttergun",
    "Thruster",
    "Transmitter",
];

const KNOWN_INTERIOR_MODULES: &[&str] = &[
    "Assembler",
    "CHISTA",
    "Capacitor",
    "Cargo Blister",
    "Cargo Hold",
    "Command Pod",
    "Crude Matter Hold",
    "D-Reactor",
    "Displacement Shield",
    "Emergency Assembler",
    "Emergency Generator",
    "Emergency Printer",
    "Emergency Processor",
    "Fire Control Unit",
    "Fuel Bay",
    "Gravity Sensor",
    "Handling Room",
    "Headlight Controller",
    "Leap",
    "Matter Processor",
    "Nest",
    "Network Relay",
    "Nursery",
    "Ore Hold",
    "Printer",
    "Propulsion Engine R10",
    "Section Repair Unit (SRU)",
    "Structural Brace",
    "Torch Ejector",
    "Torchlighter",
];

fn is_known_exterior_module(name: &str) -> bool {
    let trimmed = name.trim();
    KNOWN_EXTERIOR_MODULES
        .iter()
        .any(|known| known.eq_ignore_ascii_case(trimmed))
}

fn is_known_interior_module(name: &str) -> bool {
    let trimmed = name.trim();
    KNOWN_INTERIOR_MODULES
        .iter()
        .any(|known| known.eq_ignore_ascii_case(trimmed))
}

/// Known single-job `max_runs` caps for game recipes (sorted by `recipe_id`). Used by lint when
/// `craft` sets `leave: true`, because a fire-and-leave craft must start all requested runs in one job.
const KNOWN_RECIPE_MAX_RUNS: &[(u64, u64)] = &[
    (12, 25), (13, 25), (14, 25), (15, 25), (16, 25), (17, 25), (18, 25), (19, 25),
    (20, 25), (21, 25), (22, 25), (23, 25), (24, 25), (25, 25), (26, 25), (27, 25),
    (28, 25), (30, 5), (31, 5), (32, 5), (33, 5), (34, 5), (35, 3), (36, 5),
    (37, 200), (38, 5), (40, 5), (41, 15), (42, 150), (43, 20), (44, 5), (45, 5),
    (46, 20), (54, 5), (55, 333), (56, 10), (57, 10), (58, 133), (59, 133), (60, 133),
    (61, 60), (62, 133), (63, 40), (64, 40), (65, 1000), (66, 1000), (67, 1000), (68, 1000),
    (69, 1000), (70, 1000), (71, 1000), (72, 1000), (73, 1000), (80, 5), (81, 1), (82, 5),
    (83, 1), (85, 5), (86, 1), (87, 5), (89, 5), (90, 5), (91, 1), (92, 1),
    (93, 5), (94, 5), (97, 1), (100, 5), (102, 5), (103, 1), (104, 1), (106, 5),
    (107, 5), (108, 5), (109, 1), (110, 1), (112, 5), (113, 5), (114, 5), (115, 5),
    (116, 5), (117, 5), (118, 5), (119, 5), (120, 5), (121, 5), (122, 5), (127, 30),
    (128, 100), (129, 5), (130, 5), (131, 5), (133, 5), (134, 5), (135, 5), (136, 5),
    (137, 5), (138, 5), (139, 5), (140, 5), (141, 5), (142, 5), (143, 5), (147, 5),
    (148, 5), (149, 5), (150, 5), (151, 5), (152, 5), (153, 5), (154, 5), (155, 5),
    (156, 5), (157, 5), (158, 10), (173, 375), (197, 5), (198, 5), (199, 1), (200, 1),
    (201, 1), (225, 1), (226, 1), (233, 5), (237, 1), (248, 1), (249, 5), (270, 1000),
    (280, 1), (285, 40), (286, 1), (287, 5), (288, 1), (289, 1), (290, 1), (291, 1),
    (292, 1), (298, 2), (299, 5), (300, 5), (301, 1000), (302, 1), (303, 1), (304, 1),
    (305, 1), (306, 1), (307, 1), (308, 1), (309, 1), (310, 1), (311, 1), (312, 1),
    (313, 1), (315, 5), (316, 5), (318, 1), (319, 1), (321, 1), (322, 1), (323, 1),
    (324, 1), (325, 1), (326, 1), (327, 1), (328, 1), (329, 1), (330, 1), (331, 1),
    (332, 1), (333, 1), (334, 1), (335, 1), (336, 1), (337, 5), (338, 5), (339, 5),
    (340, 5), (341, 5), (342, 5), (343, 5), (344, 1), (345, 1), (346, 1), (347, 1),
    (348, 1), (349, 1), (350, 1), (351, 5), (352, 1), (353, 5), (354, 1), (355, 1),
    (356, 5),
];

pub fn known_recipe_max_runs(recipe_id: u64) -> Option<u64> {
    KNOWN_RECIPE_MAX_RUNS
        .binary_search_by_key(&recipe_id, |&(id, _)| id)
        .ok()
        .map(|i| KNOWN_RECIPE_MAX_RUNS[i].1)
}

/// The game's commands that steer the ship. A mission flies with a `flight` step, which plans the way and its heat.
pub const FLIGHT_COMMANDS: [&str; 6] = ["fly_to", "approach", "dock", "set_throttle", "set_flight_input", "set_flight_mode"];

/// Commands that gmind unconditionally forbids in raw `{"do": "call", ...}` steps even when
/// `--allow-raw-call` is enabled: Sigils 0.8.3.0's `self_destruct`, and what signs or pays with the player's wallet.
pub fn is_forbidden_raw_command(command: &str) -> bool {
    let mut forbidden = ["self_destruct"].iter().chain(&WALLET_COMMANDS).chain(&FLIGHT_COMMANDS);
    forbidden.any(|forbidden| command.trim().eq_ignore_ascii_case(forbidden))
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

impl fmt::Display for Diagnostic {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let place = self.step.map_or("mission".into(), |step| format!("step {}", step + 1));
        write!(f, "[{place}] {}: {}", self.code, self.message)
    }
}

/// The kind of a step that works with what is around the ship where it starts, as a mission writes it for one place.
fn works_where_it_is(step: &Step) -> Option<&'static str> {
    let finds = matches!(step, Step::Flight(FlightTo::Object { target: Target::ByType(_) | Target::ByCategory(_), .. }));
    let works = matches!(
        step,
        Step::KiteDrill { .. }
            | Step::CutShip { .. }
            | Step::LootNearby { .. }
            | Step::TakeNearby { .. }
            | Step::CanPut { .. }
            | Step::CanTake { .. }
            | Step::Acquire { .. }
            | Step::Harvest { .. }
            | Step::ScanAround { .. }
            | Step::Look { .. }
            | Step::CastQuote { .. }
    );
    (finds || works).then(|| step.kind())
}

/// Whether a step takes the ship somewhere, so that the next starts where it ends.
fn takes_the_ship_away(step: &Step) -> bool {
    matches!(
        step,
        Step::Flight(FlightTo::Object { .. } | FlightTo::Point { .. } | FlightTo::Outside { .. })
            | Step::Cast { .. }
            | Step::LaidCast { .. }
            | Step::DuoCast { .. }
            | Step::StaticCast { .. }
            | Step::Jump { .. }
            | Step::Flight(FlightTo::Home { .. })
            | Step::Backtrack { .. }
            | Step::WreckRound { .. }
            | Step::Extract { .. }
    )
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

    /// Fails with all that the lint calls an error.
    pub fn refuse_errors(&self) -> Result<()> {
        let errors = self.diagnostics.iter().filter(|d| d.severity == Severity::Error);
        let errors: Vec<_> = errors.map(ToString::to_string).collect();
        ensure!(errors.is_empty(), "the lint finds {} error(s): {}", errors.len(), errors.join("; "));
        Ok(())
    }
}

/// Lints a full `Mission`.
pub fn lint_mission(mission: &Mission, options: LintOptions) -> LintReport {
    let mission_system = mission.system.as_deref().map(str::trim).filter(|s| !s.is_empty());
    let mut report = lint_steps_with_system(mission.steps.clone(), mission_system, options);
    if let Some(sys) = mission.system.as_deref()
        && sys.trim().is_empty()
    {
        report.diagnostics.push(Diagnostic {
            severity: Severity::Error,
            step: None,
            code: "empty_system".into(),
            message: "mission system must not be empty".into(),
        });
    }
    if let Some(limit) = mission.max_death_chance
        && (!limit.is_finite() || !(0.0..=crate::group_fire::MAX_ORDER_DEATH_CHANCE).contains(&limit))
    {
        report.diagnostics.push(Diagnostic {
            severity: Severity::Error,
            step: None,
            code: "invalid_max_death_chance".into(),
            message: format!(
                "mission max_death_chance must be between 0.0 and {}, got {limit}",
                crate::group_fire::MAX_ORDER_DEATH_CHANCE
            ),
        });
    }
    check_avoid_zones(&mission.avoid_zones, None, "avoid_zones", &mut report.diagnostics);
    report
}

fn downgrade_non_portable_id(report: &mut LintReport) {
    for diag in &mut report.diagnostics {
        if diag.code == "non_portable_id" && diag.severity == Severity::Error {
            diag.severity = Severity::Warning;
        }
    }
}

/// Lints a single live order targeted at one shared ship right now: enforces every strict lint rule
/// (`raw_call`, `risk_override`, `non_portable_path`, declared permissions, and all semantic invariants),
/// while allowing live numeric object/module IDs (`non_portable_id`) as warnings.
pub fn lint_single_order(mission: &Mission) -> LintReport {
    let mut report = lint_mission(mission, LintOptions { strict: true });
    downgrade_non_portable_id(&mut report);
    report
}

/// Lints live step lists sent to a ship right now (such as remote `ScriptRequest::Fly` orders):
/// enforces every strict lint rule (`raw_call`, `risk_override`, `non_portable_path`, and all
/// semantic invariants), while downgrading live numeric target/object/module IDs
/// (`non_portable_id`) to warnings so dynamic mission scripts can cast to live site or object IDs.
pub fn lint_live_order_steps(steps: Vec<MissionStep>) -> LintReport {
    let mut report = lint_steps(steps, LintOptions { strict: true });
    downgrade_non_portable_id(&mut report);
    report
}

/// Parses one typed step (a JSON object such as `{"do": "can_put", ...}` or a single `.gmind` step line),
/// wraps it in a `format: 1` mission declaring its exact required scopes/actions, and validates it with
/// [`lint_single_order`]. Returns `(mission_json, passes_full_strict_lint)`.
pub fn single_step_mission_json(step_input: &str, name: Option<&str>) -> Result<(String, bool)> {
    crate::mission::verify_safe_ascii(step_input)?;
    let trimmed = step_input.trim();
    ensure!(!trimmed.is_empty(), "single step order must not be empty");
    let parsed = if trimmed.starts_with('{') {
        let wrapped = format!("[{trimmed}]");
        crate::mission::parse_mission_doc_str(&wrapped)?
    } else {
        crate::mission::parse_mission_doc_str(trimmed)?
    };
    ensure!(
        parsed.steps.len() == 1,
        "a single order must contain exactly one step (got {})",
        parsed.steps.len()
    );
    let action = parsed.steps[0].step.action().to_owned();
    let kind = parsed.steps[0].step.kind().to_owned();
    let mut mission = Mission::declaring(parsed.steps);
    mission.name = Some(match name.map(str::trim).filter(|s| !s.is_empty()) {
        Some(custom) => custom.to_owned(),
        None => format!("step-{action}"),
    });
    mission.description = Some(format!("Single order: {kind}"));
    lint_single_order(&mission).refuse_errors()?;
    let passes_strict = !lint_mission(&mission, LintOptions { strict: true }).has_errors();
    let json_text = serde_json::to_string(&mission)?;
    Ok((json_text, passes_strict))
}

fn check_avoid_zones(
    zones: &[crate::overlay::AvoidZone],
    step: Option<usize>,
    prefix: &str,
    diagnostics: &mut Vec<Diagnostic>,
) {
    for (zi, zone) in zones.iter().enumerate() {
        if zone.name.trim().is_empty() {
            diagnostics.push(Diagnostic {
                severity: Severity::Error,
                step,
                code: "avoid_zone_name".into(),
                message: format!("{prefix}[{zi}].name must not be empty"),
            });
        }
        if !zone.position.iter().all(|v| v.is_finite()) {
            diagnostics.push(Diagnostic {
                severity: Severity::Error,
                step,
                code: "non_finite_coordinate".into(),
                message: format!("{prefix}[{zi}].position contains non-finite coordinates"),
            });
        }
        if !zone.radius_m.is_finite() || zone.radius_m <= 0.0 {
            diagnostics.push(Diagnostic {
                severity: Severity::Error,
                step,
                code: "non_positive_value".into(),
                message: format!("{prefix}[{zi}].radius_m must be finite and > 0, got {}", zone.radius_m),
            });
        }
    }
}

/// Lints an already-parsed sequence of mission steps.
pub fn lint_steps(steps: Vec<MissionStep>, options: LintOptions) -> LintReport {
    lint_steps_with_system(steps, None, options)
}

fn lint_steps_with_system(
    steps: Vec<MissionStep>,
    mission_system: Option<&str>,
    options: LintOptions,
) -> LintReport {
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

    let mut left_system = false;
    let mut delivered_section = false;
    for (idx, ms) in steps.iter().enumerate() {
        if ms.risk.has_any() {
            diagnostics.push(Diagnostic {
                severity: strict_sev,
                step: Some(idx),
                code: "risk_override".into(),
                message: "step carries risk-envelope override fields that gmind run refuses".into(),
            });
        }

        // A step that works with what is around the ship, after one that ends at its return_to.
        let before = steps[..idx].iter().enumerate().rev().find(|(_, before)| takes_the_ship_away(&before.step));
        let returns = before.filter(|(_, before)| match &before.step {
            Step::WreckRound { return_to, .. } | Step::Extract { return_to, .. } => return_to.is_some(),
            _ => false,
        });
        if let (Some(kind), Some((at, before))) = (works_where_it_is(&ms.step), returns) {
            let what = before.step.kind();
            diagnostics.push(Diagnostic {
                severity: Severity::Warning,
                step: Some(idx),
                code: "starts_at_return_to".into(),
                message: format!(
                    "the {what} of step {} ends at its return_to, so this {kind} starts there and works only with what is \
                     around return_to, not where the {what} went. A cast, or a travel to a point, between them takes the \
                     ship there first",
                    at + 1
                ),
            });
        }

        match &ms.step {
            Step::Flight(FlightTo::Object { target, system, gap, shade, leap, economy, until, .. }) => {
                check_system(system.as_deref(), "flight", idx, &mut diagnostics);
                check_economy(*economy, idx, &mut diagnostics);
                if until.is_some() && (gap.is_some() || *shade == Some(true) || *leap == Some(true)) {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "until_with_gap".into(),
                        message: "flight takes `until` in place of `gap`, and neither `shade` nor `leap` beside it".into(),
                    });
                }
                if target.is_hardcoded_id() {
                    diagnostics.push(Diagnostic {
                        severity: strict_sev,
                        step: Some(idx),
                        code: "non_portable_id".into(),
                        message: "flight target uses a hardcoded ball_id; use {\"type\": ...} or {\"category\": ...}".into(),
                    });
                }
                if let Some(g) = gap {
                    check_non_negative(*g, idx, "gap", &mut diagnostics);
                }
            }
            Step::Flight(FlightTo::Point { point, system, gap, economy, .. }) => {
                check_system(system.as_deref(), "flight", idx, &mut diagnostics);
                check_economy(*economy, idx, &mut diagnostics);
                check_vec3(point, idx, "point", &mut diagnostics);
                let has_system = system.as_deref().is_some_and(|s| !s.trim().is_empty())
                    || (!left_system && mission_system.is_some());
                if !has_system {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Warning,
                        step: Some(idx),
                        code: "point_without_system".into(),
                        message: "flight uses point coordinates without a solar system; set `system` on the step or mission so gmind refuses if the ship is in another system".into(),
                    });
                }
                if let Some(g) = gap {
                    check_non_negative(*g, idx, "gap", &mut diagnostics);
                }
            }
            Step::Flight(FlightTo::Outside { system, gap }) => {
                check_system(system.as_deref(), "flight", idx, &mut diagnostics);
                if let Some(g) = gap {
                    check_non_negative(*g, idx, "gap", &mut diagnostics);
                }
            }
            Step::Flight(FlightTo::Shade { radius, clearance }) => {
                if let Some(r) = radius {
                    check_positive(*r, idx, "radius", &mut diagnostics);
                }
                if let Some(c) = clearance {
                    check_non_negative(*c, idx, "clearance", &mut diagnostics);
                }
            }
            Step::Wait { seconds, reason, until, .. } => {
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
                if let Some(r) = reason {
                    let trimmed = r.trim();
                    if trimmed.is_empty() {
                        diagnostics.push(Diagnostic {
                            severity: Severity::Error,
                            step: Some(idx),
                            code: "empty_wait_field".into(),
                            message: "wait reason must not be empty".into(),
                        });
                    } else if trimmed.eq_ignore_ascii_case("unknown") {
                        diagnostics.push(Diagnostic {
                            severity: Severity::Error,
                            step: Some(idx),
                            code: "invalid_wait_reason".into(),
                            message: "wait reason must not be \"unknown\"".into(),
                        });
                    }
                }
                if let Some(u) = until
                    && u.trim().is_empty()
                {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "empty_wait_field".into(),
                        message: "wait until must not be empty".into(),
                    });
                }
                if reason.is_none() || until.is_none() {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "bare_wait".into(),
                        message: "wait step must state reason (what it waits for) and until (how to tell it is over) alongside seconds (longest time)".into(),
                    });
                }
            }
            Step::Flight(FlightTo::Dock {
                target,
                ship_port,
                target_port,
                ..
            }) => {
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
                if ship_port.is_some() != target_port.is_some() {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "dock_incomplete_port_pair".into(),
                        message: "flight to dock must specify both ship_port and target_port ([section_id, connector_id]), or neither".into(),
                    });
                }
            }
            Step::BoardShip { target, .. }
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
            Step::CutShip { target, weapons, least_hull, .. } => {
                if target.is_hardcoded_id() {
                    diagnostics.push(Diagnostic {
                        severity: strict_sev,
                        step: Some(idx),
                        code: "non_portable_id".into(),
                        message: "cut_ship target uses a hardcoded ball_id (space ball_ids rotate on server restart); prefer {\"assembly\": \"...\"} or {\"ship_item_id\": ...}".into(),
                    });
                }
                if let Some(hull) = least_hull
                    && (!hull.is_finite() || !(0.0..=1.0).contains(hull))
                {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "invalid_least_hull".into(),
                        message: "cut_ship least_hull must be a finite fraction between 0.0 and 1.0".into(),
                    });
                }
                if let Some(list) = weapons {
                    for weapon in list {
                        if weapon.is_hardcoded_id() {
                            diagnostics.push(Diagnostic {
                                severity: strict_sev,
                                step: Some(idx),
                                code: "non_portable_id".into(),
                                message: format!(
                                    "cut_ship weapon {} uses a hardcoded module_id; prefer module type name",
                                    weapon.describe()
                                ),
                            });
                        }
                    }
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
            Step::Install {
                module_type,
                from_module,
                section_id,
                delivered,
                spot,
            } => {
                if *delivered && (section_id.is_some() || spot.is_some()) {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "install_delivered_conflict".into(),
                        message: "install with delivered: true takes no section_id or spot".into(),
                    });
                }
                if *delivered && !delivered_section {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "delivered_without_deliver_section".into(),
                        message: "install with delivered: true requires an earlier deliver_section step in the same mission".into(),
                    });
                }
                if from_module.is_none() && module_type.as_deref().is_none_or(|t| t.trim().is_empty()) {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "install_missing_source".into(),
                        message: "install step requires type or from_module".into(),
                    });
                }
                if let Some(ty) = module_type.as_deref()
                    && is_known_exterior_module(ty)
                {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "install_wrong_side".into(),
                        message: format!(
                            "\"{ty}\" is an exterior module; use install_exterior instead of install"
                        ),
                    });
                }
                if let Some(spot) = spot
                    && let Some(rot) = spot.rotation
                    && !matches!(rot, 0 | 90 | 180 | 270)
                {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "invalid_spot_rotation".into(),
                        message: format!("install spot rotation must be 0, 90, 180, or 270, got {rot}"),
                    });
                }
            }
            Step::InstallExterior {
                module_type,
                section_id,
                delivered,
                spot,
                ..
            } => {
                if *delivered && (section_id.is_some() || spot.is_some()) {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "install_exterior_delivered_conflict".into(),
                        message: "install_exterior with delivered: true takes no section_id or spot".into(),
                    });
                }
                if *delivered && !delivered_section {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "delivered_without_deliver_section".into(),
                        message: "install_exterior with delivered: true requires an earlier deliver_section step in the same mission".into(),
                    });
                }
                if is_known_interior_module(module_type) {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "install_wrong_side".into(),
                        message: format!(
                            "\"{module_type}\" is an interior module; use install instead of install_exterior"
                        ),
                    });
                }
                if let Some(spot) = spot {
                    if let Some(sid) = section_id
                        && spot.section_id != *sid
                    {
                        diagnostics.push(Diagnostic {
                            severity: Severity::Error,
                            step: Some(idx),
                            code: "install_exterior_section_mismatch".into(),
                            message: format!(
                                "install_exterior section_id ({sid}) does not match spot.section_id ({})",
                                spot.section_id
                            ),
                        });
                    }
                    if let Some(rot) = spot.rotation
                        && !(0..=3).contains(&rot)
                    {
                        diagnostics.push(Diagnostic {
                            severity: Severity::Error,
                            step: Some(idx),
                            code: "invalid_spot_rotation".into(),
                            message: format!("install_exterior spot rotation must be in 0..=3, got {rot}"),
                        });
                    }
                }
            }
            Step::MoveModule {
                section_id,
                spot,
                ..
            } => {
                if section_id.is_none() && spot.is_none() {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "move_module_missing_destination".into(),
                        message: "move_module requires section_id or spot".into(),
                    });
                }
                if let Some(spot) = spot
                    && let Some(rot) = spot.rotation
                    && !matches!(rot, 0 | 90 | 180 | 270)
                {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "invalid_spot_rotation".into(),
                        message: format!("move_module spot rotation must be 0, 90, 180, or 270, got {rot}"),
                    });
                }
            }
            Step::DeliverSection { rotation: Some(rot), .. } => {
                if !matches!(rot, 0 | 90 | 180 | 270) {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "invalid_spot_rotation".into(),
                        message: format!("deliver_section rotation must be 0, 90, 180, or 270, got {rot}"),
                    });
                }
            }
            Step::CreateCrown { memory_ids } => {
                if memory_ids.len() > 6 {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "create_crown_too_many_memories".into(),
                        message: format!(
                            "create_crown accepts at most 6 memory_ids, got {}",
                            memory_ids.len()
                        ),
                    });
                }
                let mut seen = std::collections::HashSet::new();
                for &id in memory_ids {
                    if !seen.insert(id) {
                        diagnostics.push(Diagnostic {
                            severity: Severity::Error,
                            step: Some(idx),
                            code: "create_crown_duplicate_memory".into(),
                            message: format!("create_crown has duplicate memory_id {id}"),
                        });
                    }
                }
            }
            Step::CrownShell { item_id, crown_id, .. } => {
                if *item_id == Some(0) {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "crown_shell_invalid_item_id".into(),
                        message: "crown_shell item_id must be a positive integer".into(),
                    });
                }
                if *crown_id == Some(0) {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "crown_shell_invalid_crown_id".into(),
                        message: "crown_shell crown_id must be a positive integer".into(),
                    });
                }
            }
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
                if *merged
                    && (section_id.is_some()
                        || module_id.is_some()
                        || connector_id.is_some()
                        || expected_sections_leaving.is_some()
                        || !expected_section_ids.is_empty())
                {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "detach_merged_conflict".into(),
                        message: "detach_section with merged: true takes no section_id, module_id, connector_id or expected_*".into(),
                    });
                }
                if !*merged && section_id.is_none() && module_id.is_none() {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "detach_missing_section".into(),
                        message: "detach_section requires section_id or module_id".into(),
                    });
                }
                if !*merged && *confirm && expected_sections_leaving.is_none() && expected_section_ids.is_empty() {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "detach_missing_expectation".into(),
                        message: "detach_section with confirm: true requires expected_sections_leaving or expected_section_ids so dry-run guards cannot be bypassed".into(),
                    });
                } else if *expected_sections_leaving == Some(0) {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "detach_zero_expected".into(),
                        message: "detach_section expected_sections_leaving must be at least 1".into(),
                    });
                }
            }
            Step::MoveCargo {
                item_type,
                item_id,
                container_id,
                container,
                quantity,
                merged,
            } => {
                if item_id.is_none() && item_type.as_deref().is_none_or(|t| t.trim().is_empty()) {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "move_cargo_missing_item".into(),
                        message: "move_cargo requires type or item_id".into(),
                    });
                }
                if *merged && (container_id.is_some() || container.is_some()) {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "move_cargo_merged_conflict".into(),
                        message: "move_cargo with merged: true takes no container_id or container".into(),
                    });
                } else if !*merged
                    && container_id.is_none()
                    && container.as_deref().is_none_or(|c| c.trim().is_empty())
                {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "move_cargo_missing_container".into(),
                        message: "move_cargo requires container_id or container".into(),
                    });
                }
                if let Some(q) = quantity
                    && (!q.is_finite() || *q <= 0.0)
                {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "invalid_quantity".into(),
                        message: "move_cargo quantity must be finite and above 0".into(),
                    });
                }
            }
            Step::Uninstall {
                module_type,
                module_id,
                ..
            } => {
                if module_type.as_deref().is_some_and(|t| t.trim().is_empty()) {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "uninstall_missing_target".into(),
                        message: "uninstall step type must not be empty".into(),
                    });
                } else if module_type.is_none() && module_id.is_none() {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "uninstall_missing_target".into(),
                        message: "uninstall step requires type or module_id".into(),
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
            Step::LoadCharge { module, .. } => {
                if module.trim().is_empty() {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "load_charge_module".into(),
                        message: "load_charge step requires a non-empty module type name".into(),
                    });
                }
            }
            Step::RenameShip { name } => {
                let is_too_long = name.chars().count() > MAX_SHIP_NAME;
                if name.trim().is_empty() || is_too_long || name.chars().any(char::is_control) {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "ship_name".into(),
                        message: format!("rename_ship takes 1 to {MAX_SHIP_NAME} visible characters, not {name:?}"),
                    });
                }
            }
            Step::Respawn {
                at,
                system,
                modules,
                cargo,
                timeout_s,
            } => {
                if at.trim().is_empty() {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "respawn_at".into(),
                        message: "respawn step requires a non-empty destination title in `at`".into(),
                    });
                }
                if system.as_deref().is_some_and(|s| s.trim().is_empty()) {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "respawn_system".into(),
                        message: "respawn `system` must not be empty when set".into(),
                    });
                }
                for name in modules.keys() {
                    if name.trim().is_empty() {
                        diagnostics.push(Diagnostic {
                            severity: Severity::Error,
                            step: Some(idx),
                            code: "respawn_modules".into(),
                            message: "respawn module names must not be empty".into(),
                        });
                    }
                }
                for (name, &qty) in cargo {
                    if name.trim().is_empty() || !qty.is_finite() || qty < 0.0 {
                        diagnostics.push(Diagnostic {
                            severity: Severity::Error,
                            step: Some(idx),
                            code: "respawn_cargo".into(),
                            message: format!(
                                "respawn cargo entry {name:?}: {qty} must have a non-empty name and finite non-negative quantity"
                            ),
                        });
                    }
                }
                if *timeout_s == Some(0) {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "respawn_timeout".into(),
                        message: "respawn timeout_s must be at least 1".into(),
                    });
                }
            }
            Step::Craft {
                module,
                module_id,
                recipe_id,
                runs,
                fit,
                leave,
                keep,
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
                if *fit && *leave {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "craft_fit_and_leave".into(),
                        message: "craft cannot set both fit: true and leave: true (fitting requires waiting to collect the output)".into(),
                    });
                }
                if *leave {
                    let want = runs.unwrap_or(1);
                    if let Some(max_runs) = known_recipe_max_runs(*recipe_id)
                        && want > max_runs
                    {
                        diagnostics.push(Diagnostic {
                            severity: Severity::Error,
                            step: Some(idx),
                            code: "craft_leave_exceeds_max_runs".into(),
                            message: format!(
                                "craft with leave: true requests {want} runs of recipe {recipe_id}, but the game allows at most {max_runs} run(s) per job; reduce runs to {max_runs} or remove leave"
                            ),
                        });
                    }
                }
                if !*leave
                    && idx > 0
                    && let Step::Craft {
                        module: prev_mod,
                        module_id: prev_mid,
                        recipe_id: prev_rec,
                        runs: prev_runs,
                        fit: prev_fit,
                        leave: prev_leave,
                        keep: prev_keep,
                    } = &steps[idx - 1].step
                    && !*prev_leave
                    && prev_mod == module
                    && prev_mid == module_id
                    && prev_rec == recipe_id
                    && prev_fit == fit
                    && prev_keep == keep
                {
                    let combined = prev_runs.unwrap_or(1).saturating_add(runs.unwrap_or(1));
                    diagnostics.push(Diagnostic {
                        severity: Severity::Warning,
                        step: Some(idx),
                        code: "craft_split_batches".into(),
                        message: format!(
                            "consecutive equal craft steps for recipe {recipe_id}; combine into one craft step with runs={combined} (gmind splits automatically only when recipe or materials require it)"
                        ),
                    });
                }
            }
            Step::LaidCast { system, point, size_ls, min_chance, .. } => {
                if let Some(size) = size_ls {
                    check_positive(*size, idx, "size_ls", &mut diagnostics);
                }
                if let Some(floor) = *min_chance
                    && (!floor.is_finite() || floor <= 0.0 || floor > 1.0)
                {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "laid_cast_min_chance".into(),
                        message: format!(
                            "laid_cast min_chance must be between 0.0 (exclusive) and 1.0, got {floor}"
                        ),
                    });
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
            Step::DuoCast { partner, target_id, point, gate_to, gap_m, wait_s, .. } => {
                if partner.trim().is_empty() {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "duo_cast_partner".into(),
                        message: "duo_cast step requires a non-empty partner name".into(),
                    });
                }
                if target_id.is_none() && point.is_none() && gate_to.is_none() {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "cast_missing_destination".into(),
                        message: "duo_cast step requires target_id, point, or gate_to".into(),
                    });
                }
                if target_id.is_some() {
                    diagnostics.push(Diagnostic {
                        severity: strict_sev,
                        step: Some(idx),
                        code: "non_portable_id".into(),
                        message: "duo_cast uses a hardcoded target_id; prefer gate_to or point when sharing missions".into(),
                    });
                }
                if let Some(p) = point {
                    check_vec3(p, idx, "point", &mut diagnostics);
                }
                if let Some(gap) = gap_m {
                    check_positive(*gap, idx, "gap_m", &mut diagnostics);
                    if *gap > crate::run_options::MAX_CARRY_GAP_M {
                        diagnostics.push(Diagnostic {
                            severity: Severity::Error,
                            step: Some(idx),
                            code: "duo_cast_gap".into(),
                            message: format!(
                                "duo_cast gap_m ({gap}) exceeds max carry range ({} m)",
                                crate::run_options::MAX_CARRY_GAP_M
                            ),
                        });
                    }
                }
                if let Some(w) = wait_s
                    && *w < crate::run_options::MIN_WAIT_S
                {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "duo_cast_wait".into(),
                        message: format!(
                            "duo_cast wait_s ({w}) must be at least {} s",
                            crate::run_options::MIN_WAIT_S
                        ),
                    });
                }
            }
            Step::WaitPeer { peer, mission, within_m, at_rest, system, timeout_s, .. } => {
                if peer.trim().is_empty() {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "wait_peer_missing_peer".into(),
                        message: "wait_peer step requires a non-empty peer name".into(),
                    });
                }
                if mission.is_none()
                    && within_m.is_none()
                    && *at_rest != Some(true)
                    && system.is_none()
                {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "wait_peer_missing_condition".into(),
                        message: "wait_peer step requires at least one condition: mission, within_m, at_rest, or system".into(),
                    });
                }
                if let Some(w) = within_m {
                    check_positive(*w, idx, "within_m", &mut diagnostics);
                }
                if let Some(t) = timeout_s
                    && *t == 0
                {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "wait_peer_timeout".into(),
                        message: "wait_peer timeout_s must be at least 1 s".into(),
                    });
                }
            }
            Step::Cast {
                target_id,
                point,
                system,
                gate_to,
                ..
            } => {
                check_system(system.as_deref(), "cast", idx, &mut diagnostics);
                if target_id.is_none() && point.is_none() && gate_to.is_none() {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "cast_missing_destination".into(),
                        message: "cast step requires target_id, point, or gate_to".into(),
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
                    let has_system = system.as_deref().is_some_and(|s| !s.trim().is_empty())
                        || (!left_system && mission_system.is_some());
                    if !has_system {
                        diagnostics.push(Diagnostic {
                            severity: Severity::Warning,
                            step: Some(idx),
                            code: "point_without_system".into(),
                            message: "cast uses point coordinates without a solar system; set `system` on the step or mission so gmind refuses if the ship is in another system".into(),
                        });
                    }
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
            Step::Backtrack { log_path: Some(_), .. } => {
                diagnostics.push(Diagnostic {
                    severity: strict_sev,
                    step: Some(idx),
                    code: "non_portable_path".into(),
                    message: "backtrack names a log file of this machine; without log_path it goes by its own flight"
                        .into(),
                });
            }
            Step::CrecheExit { outfit, require_leap, take_all, collect, may_drop, .. } => {
                if *outfit == Some(false) && *require_leap == Some(true) {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "conflicting_fields".into(),
                        message: "creche_exit cannot combine outfit: false with require_leap: true".into(),
                    });
                }
                if *outfit == Some(false) && *take_all == Some(true) {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "conflicting_fields".into(),
                        message: "creche_exit cannot combine outfit: false with take_all: true".into(),
                    });
                }
                if *outfit == Some(false) && collect.is_some() {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "conflicting_fields".into(),
                        message: "creche_exit cannot combine outfit: false with collect".into(),
                    });
                }
                if *outfit == Some(false) && may_drop.is_some() {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "conflicting_fields".into(),
                        message: "creche_exit cannot combine outfit: false with may_drop".into(),
                    });
                }
                if let Some(targets) = collect {
                    if targets.is_empty() {
                        diagnostics.push(Diagnostic {
                            severity: Severity::Error,
                            step: Some(idx),
                            code: "empty_collect".into(),
                            message: "creche_exit collect must name at least one module".into(),
                        });
                    }
                    for (name, target) in targets {
                        if name.trim().is_empty() {
                            diagnostics.push(Diagnostic {
                                severity: Severity::Error,
                                step: Some(idx),
                                code: "empty_collect_name".into(),
                                message: "creche_exit collect module name must not be empty".into(),
                            });
                        }
                        if matches!(target, crate::step::CollectTarget::Count(0)) {
                            diagnostics.push(Diagnostic {
                                severity: Severity::Error,
                                step: Some(idx),
                                code: "invalid_collect_count".into(),
                                message: format!(
                                    "creche_exit collect count for {name} must be positive or \"all\""
                                ),
                            });
                        }
                    }
                }
            }
            Step::Acquire { item, .. } => {
                if item.trim().is_empty() {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "acquire_item".into(),
                        message: "acquire requires a non-empty item name".into(),
                    });
                }
            }
            Step::Harvest {
                kind,
                target,
                stock,
                yields,
                min_pieces_per_min,
                min_fuel_kg,
                ..
            } => {
                if let Some(s) = stock {
                    check_positive(*s, idx, "stock", &mut diagnostics);
                }
                if let Some(rate) = min_pieces_per_min {
                    check_positive(*rate, idx, "min_pieces_per_min", &mut diagnostics);
                }
                if let Some(kg) = min_fuel_kg {
                    check_positive(*kg, idx, "min_fuel_kg", &mut diagnostics);
                }
                if !yields.is_empty() {
                    let known = ghost_world::chemistry::regoliths_for_asteroid(kind);
                    if !known.is_empty()
                        && !yields
                            .keys()
                            .any(|y| known.iter().any(|k| k.eq_ignore_ascii_case(y)))
                    {
                        diagnostics.push(Diagnostic {
                            severity: Severity::Error,
                            step: Some(idx),
                            code: "harvest_yields_mismatch".into(),
                            message: format!(
                                "harvest kind \"{kind}\" is known to yield {}, none of which is in yields ({})",
                                known.join(", "),
                                yields.keys().cloned().collect::<Vec<_>>().join(", ")
                            ),
                        });
                    }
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
            Step::ScanAround {
                scanner_id,
                point,
                direction,
                angle_deg,
            } => {
                if scanner_id.is_some() {
                    diagnostics.push(Diagnostic {
                        severity: strict_sev,
                        step: Some(idx),
                        code: "non_portable_id".into(),
                        message: "scan_around uses a numeric scanner_id; without it the step finds the scanner itself".into(),
                    });
                }
                if point.is_some() && direction.is_some() {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "invalid_value".into(),
                        message: "scan_around accepts either point or direction, not both".into(),
                    });
                }
                if let Some(p) = point
                    && p.iter().any(|v| !v.is_finite())
                {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "invalid_value".into(),
                        message: "scan_around point coordinates must be finite numbers".into(),
                    });
                }
                if let Some(d) = direction {
                    if d.iter().any(|v| !v.is_finite()) {
                        diagnostics.push(Diagnostic {
                            severity: Severity::Error,
                            step: Some(idx),
                            code: "invalid_value".into(),
                            message: "scan_around direction components must be finite numbers".into(),
                        });
                    } else if ghost_world::shapes::norm(*d) <= 1e-9 {
                        diagnostics.push(Diagnostic {
                            severity: Severity::Error,
                            step: Some(idx),
                            code: "invalid_value".into(),
                            message: "scan_around direction must be a non-zero vector".into(),
                        });
                    }
                }
                if let Some(a) = angle_deg
                    && (!a.is_finite()
                        || *a < ghost_world::MIN_DSCAN_HALF_ANGLE_DEG
                        || *a > ghost_world::MAX_DSCAN_HALF_ANGLE_DEG)
                {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "invalid_value".into(),
                        message: format!(
                            "scan_around angle_deg must be between {} and {} degrees",
                            ghost_world::MIN_DSCAN_HALF_ANGLE_DEG,
                            ghost_world::MAX_DSCAN_HALF_ANGLE_DEG
                        ),
                    });
                }
            }
            Step::Look { range_m: Some(r) } => {
                check_positive(*r, idx, "range_m", &mut diagnostics);
            }
            Step::Inspect { command, arguments } => {
                if !crate::run_options::is_read_only_observe_command(command) {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "inspect_not_read_only".into(),
                        message: format!(
                            "inspect only allows read-only observe commands, not \"{command}\""
                        ),
                    });
                }
                if !arguments.is_object() {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "inspect_invalid_arguments".into(),
                        message: "inspect arguments must be a JSON object".into(),
                    });
                }
            }
            Step::CastQuote { system, point, target_id, .. } => {
                if system.is_none() && point.is_none() && target_id.is_none() {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "cast_quote_destination".into(),
                        message: "cast_quote requires system, point, or target_id".into(),
                    });
                }
                if let Some(p) = point {
                    check_vec3(p, idx, "point", &mut diagnostics);
                }
            }
            Step::LootNearby { at, keep, drop, .. } => {
                if let Some(at) = at {
                    check_vec3(at, idx, "at", &mut diagnostics);
                }
                for good in drop.iter() {
                    if keep.contains(good) {
                        diagnostics.push(Diagnostic {
                            severity: Severity::Error,
                            step: Some(idx),
                            code: "keep_drop_conflict".into(),
                            message: format!("loot_nearby names \"{good}\" in both keep and drop"),
                        });
                    }
                }
            }
            Step::CanPut { .. } | Step::CanTake { .. } => {
                if let Err(err) = ms.step.validate_can() {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "invalid_can".into(),
                        message: err.to_string(),
                    });
                }
            }
            Step::WreckRound {
                lookouts,
                return_to,
                keep,
                drop,
                scanner_id,
                clear,
                avoid_zones,
                ..
            } => {
                for good in drop.iter() {
                    if keep.contains(good) {
                        diagnostics.push(Diagnostic {
                            severity: Severity::Error,
                            step: Some(idx),
                            code: "keep_drop_conflict".into(),
                            message: format!("wreck_round names \"{good}\" in both keep and drop"),
                        });
                    }
                }
                check_avoid_zones(avoid_zones, Some(idx), "wreck_round.avoid_zones", &mut diagnostics);
                if let Some(plan) = clear {
                    if plan.weapon.as_ref().is_some_and(|w| w.is_hardcoded_id()) {
                        diagnostics.push(Diagnostic {
                            severity: strict_sev,
                            step: Some(idx),
                            code: "non_portable_id".into(),
                            message: "wreck_round clear.weapon uses a numeric module_id; name the weapon type instead".into(),
                        });
                    }
                    if let Some(max_r) = plan.max_range_m {
                        check_positive(max_r, idx, "clear.max_range_m", &mut diagnostics);
                    }
                    if let Some(min_r) = plan.min_range_m {
                        check_positive(min_r, idx, "clear.min_range_m", &mut diagnostics);
                        let cap = plan.max_range_m.unwrap_or(crate::run_options::DRILL_MAX_RANGE_M);
                        if min_r >= cap {
                            diagnostics.push(Diagnostic {
                                severity: Severity::Error,
                                step: Some(idx),
                                code: "wreck_round_clear".into(),
                                message: format!("wreck_round clear.min_range_m ({min_r}) must be less than max_range_m ({cap})"),
                            });
                        }
                    }
                    if plan.max_shots == Some(0) {
                        diagnostics.push(Diagnostic {
                            severity: Severity::Error,
                            step: Some(idx),
                            code: "wreck_round_clear".into(),
                            message: "wreck_round clear.max_shots must be at least 1".into(),
                        });
                    }
                    if let Some(lines) = &plan.moves {
                        if plan.min_range_m.is_some() {
                            diagnostics.push(Diagnostic {
                                severity: Severity::Error,
                                step: Some(idx),
                                code: "wreck_round_clear".into(),
                                message: "wreck_round clear cannot set both moves and min_range_m".into(),
                            });
                        }
                        if let Err(why) = crate::helm::drill_strategy(lines) {
                            diagnostics.push(Diagnostic {
                                severity: Severity::Error,
                                step: Some(idx),
                                code: "wreck_round_clear".into(),
                                message: format!("wreck_round clear.moves: {why:#}"),
                            });
                        }
                    }
                }
                if lookouts.as_ref().is_some_and(Vec::is_empty) {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "wreck_round_empty_lookouts".into(),
                        message: "wreck_round has an empty list of lookouts; leave it out to let the round choose".into(),
                    });
                }
                for (li, lk) in lookouts.iter().flatten().enumerate() {
                    check_vec3(&lk.point, idx, &format!("lookouts[{li}].point"), &mut diagnostics);
                    for (bi, b) in lk.beacons.iter().enumerate() {
                        check_vec3(b, idx, &format!("lookouts[{li}].beacons[{bi}]"), &mut diagnostics);
                    }
                }
                if let Some(rt) = return_to {
                    check_vec3(rt, idx, "return_to", &mut diagnostics);
                }
                if scanner_id.is_some() {
                    diagnostics.push(Diagnostic {
                        severity: strict_sev,
                        step: Some(idx),
                        code: "non_portable_id".into(),
                        message: "wreck_round uses a numeric scanner_id; without it the round finds the scanner itself".into(),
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
                types,
                ship,
                frail_only,
                target_ball_id,
                kills_wanted,
                cross_mps,
                max_ship_mps,
                pilot,
                hunt_players,
                min_hours,
                hunt,
                lookouts,
                pack,
                repeat,
                between_wrecks,
                opportunistic,
                max_death_chance,
                spar,
                moves,
                min_range_m,
                max_range_m,
                hop_trigger_m,
                move_up_m,
                leap_backoff,
                room,
                loot_kills,
                unarmed,
                ..
            } => {
                if let Some(limit) = *max_death_chance
                    && (!limit.is_finite() || !(0.0..=crate::group_fire::MAX_ORDER_DEATH_CHANCE).contains(&limit))
                {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "kite_drill_risk".into(),
                        message: format!(
                            "kite_drill max_death_chance must be between 0.0 and {}, got {limit}",
                            crate::group_fire::MAX_ORDER_DEATH_CHANCE
                        ),
                    });
                }
                if *hunt_players == Some(true) {
                    if pilot.is_some() || spar.is_some() || *unarmed == Some(true) || ship.is_some() || target_ball_id.is_some() {
                        diagnostics.push(Diagnostic {
                            severity: Severity::Error,
                            step: Some(idx),
                            code: "kite_drill_hunt".into(),
                            message: "kite_drill with hunt_players cannot also set pilot, spar, unarmed, ship, or target_ball_id".into(),
                        });
                    }
                    if !types.is_empty() || !kills_wanted.is_empty() || frail_only.is_some() {
                        diagnostics.push(Diagnostic {
                            severity: Severity::Error,
                            step: Some(idx),
                            code: "kite_drill_hunt".into(),
                            message: "kite_drill with hunt_players cannot also set raider kinds (types, kills_wanted, or frail_only)".into(),
                        });
                    }
                    if let Some(h) = *min_hours
                        && (!h.is_finite() || h < 0.0)
                    {
                        diagnostics.push(Diagnostic {
                            severity: Severity::Error,
                            step: Some(idx),
                            code: "kite_drill_hunt".into(),
                            message: format!("kite_drill min_hours must be finite and >= 0, got {h}"),
                        });
                    }
                    if let Some(roster) = hunt {
                        for (who, &hours) in &roster.pilot_hours {
                            if !hours.is_finite() || hours < 0.0 {
                                diagnostics.push(Diagnostic {
                                    severity: Severity::Error,
                                    step: Some(idx),
                                    code: "kite_drill_hunt".into(),
                                    message: format!("kite_drill hunt.pilot_hours[{who:?}] must be finite and >= 0, got {hours}"),
                                });
                            }
                        }
                    }
                    if let Some(spots) = lookouts {
                        if spots.is_empty() {
                            diagnostics.push(Diagnostic {
                                severity: Severity::Error,
                                step: Some(idx),
                                code: "kite_drill_hunt".into(),
                                message: "kite_drill lookouts must not be empty when set".into(),
                            });
                        }
                        for (i, spot) in spots.iter().enumerate() {
                            if !spot.point.iter().all(|c| c.is_finite()) {
                                diagnostics.push(Diagnostic {
                                    severity: Severity::Error,
                                    step: Some(idx),
                                    code: "kite_drill_hunt".into(),
                                    message: format!("kite_drill lookouts[{i}].point must have finite coordinates"),
                                });
                            }
                        }
                    }
                    if let Some(p) = pack
                        && (p.members.is_empty() || p.members.iter().any(|m| m.trim().is_empty()))
                    {
                        diagnostics.push(Diagnostic {
                            severity: Severity::Error,
                            step: Some(idx),
                            code: "kite_drill_hunt".into(),
                            message: "kite_drill pack.members must contain non-empty member names".into(),
                        });
                    }
                    diagnostics.push(Diagnostic {
                        severity: Severity::Warning,
                        step: Some(idx),
                        code: "elevated_action".into(),
                        message: "kite_drill with hunt_players uses elevated action attack_player".into(),
                    });
                } else if lookouts.is_some() {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "kite_drill_hunt".into(),
                        message: "kite_drill lookouts requires hunt_players: true".into(),
                    });
                } else if pack.is_some() {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "kite_drill_hunt".into(),
                        message: "kite_drill pack requires hunt_players: true".into(),
                    });
                } else if *repeat == Some(true) || *between_wrecks == Some(true) {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "kite_drill_hunt".into(),
                        message: "kite_drill repeat and between_wrecks require hunt_players: true".into(),
                    });
                }
                if *opportunistic == Some(true)
                    && (pilot.is_none()
                        || *unarmed == Some(true)
                        || *hunt_players == Some(true)
                        || spar.is_some()
                        || ship.is_some())
                {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "kite_drill_opportunistic".into(),
                        message: "kite_drill opportunistic requires an armed kite_drill with pilot".into(),
                    });
                }
                let uses_hunt_filters = *hunt_players == Some(true) || *opportunistic == Some(true);
                if uses_hunt_filters {
                    if *hunt_players != Some(true) {
                        if let Some(h) = *min_hours
                            && (!h.is_finite() || h < 0.0)
                        {
                            diagnostics.push(Diagnostic {
                                severity: Severity::Error,
                                step: Some(idx),
                                code: "kite_drill_hunt".into(),
                                message: format!("kite_drill min_hours must be finite and >= 0, got {h}"),
                            });
                        }
                        if let Some(roster) = hunt {
                            for (who, &hours) in &roster.pilot_hours {
                                if !hours.is_finite() || hours < 0.0 {
                                    diagnostics.push(Diagnostic {
                                        severity: Severity::Error,
                                        step: Some(idx),
                                        code: "kite_drill_hunt".into(),
                                        message: format!("kite_drill hunt.pilot_hours[{who:?}] must be finite and >= 0, got {hours}"),
                                    });
                                }
                            }
                        }
                    }
                } else {
                    if min_hours.is_some() {
                        diagnostics.push(Diagnostic {
                            severity: Severity::Error,
                            step: Some(idx),
                            code: "kite_drill_hunt".into(),
                            message: "kite_drill min_hours requires hunt_players: true or opportunistic: true".into(),
                        });
                    }
                    if hunt.is_some() {
                        diagnostics.push(Diagnostic {
                            severity: Severity::Error,
                            step: Some(idx),
                            code: "kite_drill_hunt".into(),
                            message: "kite_drill hunt requires hunt_players: true or opportunistic: true".into(),
                        });
                    }
                }
                if let Some(pilot_id) = *pilot {
                    if pilot_id == 0 {
                        diagnostics.push(Diagnostic {
                            severity: Severity::Error,
                            step: Some(idx),
                            code: "kite_drill_pilot".into(),
                            message: "kite_drill pilot must be a non-zero character number".into(),
                        });
                    }
                    if spar.is_some() {
                        diagnostics.push(Diagnostic {
                            severity: Severity::Error,
                            step: Some(idx),
                            code: "kite_drill_pilot".into(),
                            message: "kite_drill cannot set both pilot and spar".into(),
                        });
                    }
                    if !types.is_empty() || !kills_wanted.is_empty() || frail_only.is_some() {
                        diagnostics.push(Diagnostic {
                            severity: Severity::Error,
                            step: Some(idx),
                            code: "kite_drill_pilot".into(),
                            message: "kite_drill with pilot cannot also set raider kinds (types, kills_wanted, or frail_only)".into(),
                        });
                    }
                    diagnostics.push(Diagnostic {
                        severity: Severity::Warning,
                        step: Some(idx),
                        code: "elevated_action".into(),
                        message: format!("kite_drill with pilot {pilot_id} uses elevated action attack_player"),
                    });
                }
                if let Err(err) = ms.step.validate_kite_drill_ship() {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(idx),
                        code: "kite_drill_ship".into(),
                        message: format!("{err:#}"),
                    });
                }
                if target_ball_id.is_some() {
                    diagnostics.push(Diagnostic {
                        severity: strict_sev,
                        step: Some(idx),
                        code: "non_portable_id".into(),
                        message: "kite_drill uses a hardcoded target_ball_id".into(),
                    });
                }
                let fires_mps = max_ship_mps.unwrap_or(crate::run_options::CRUISE_MPS);
                let why = match cross_mps {
                    Some(_) if spar.is_some() => Some("a spar leaps across no line, so cross_mps is only for NPC targets".into()),
                    Some(cross_mps) if *cross_mps > fires_mps => Some(format!(
                        "cross_mps {cross_mps} is faster than the {fires_mps} m/s of max_ship_mps, so the drill would hold \
                         its fire after each Leap across until the ship had slowed down"
                    )),
                    _ => None,
                };
                if let Some(message) = why {
                    diagnostics.push(Diagnostic { severity: Severity::Error, step: Some(idx), code: "kite_drill_cross".into(), message });
                }
                let keeps_distance = |name: &str| format!("a drill that moves keeps its own distance, so takes no {name}");
                let why = match moves {
                    Some(_) if spar.is_some() => Some("a spar does not move by these rules yet".into()),
                    Some(_) if cross_mps.is_some() => Some(keeps_distance("cross_mps")),
                    Some(_) if min_range_m.is_some() => Some(keeps_distance("min_range_m")),
                    Some(_) if hop_trigger_m.is_some() => Some(keeps_distance("hop_trigger_m")),
                    Some(_) if move_up_m.is_some() => Some(keeps_distance("move_up_m")),
                    Some(_) if *leap_backoff == Some(true) => Some(keeps_distance("leap_backoff")),
                    Some(lines) => match crate::helm::drill_strategy(lines) {
                        Err(error) => Some(format!("{error:#}")),
                        Ok(strategy) if ship.is_some() => {
                            let reach_m = max_range_m.unwrap_or(crate::run_options::DRILL_MAX_RANGE_M);
                            strategy.rules.iter().find_map(|rule| {
                                let ghost_world::strategy::Go::Keep(to) = rule.order.go else { return None };
                                let metres = match to.from {
                                    ghost_world::strategy::Base::Zero => to.plus,
                                    ghost_world::strategy::Base::MyReach => reach_m + to.plus,
                                    ghost_world::strategy::Base::TheirReach => f64::NAN,
                                };
                                (metres < crate::run_options::NAMED_SHIP_KEEP_MIN_M).then(|| {
                                    format!(
                                        "a drill on a named ship refuses keep below 1.5 km (got {:.2} km in `{rule}`)",
                                        metres / 1_000.0
                                    )
                                })
                            })
                        }
                        Ok(_) => None,
                    },
                    None => None,
                };
                if let Some(message) = why {
                    diagnostics.push(Diagnostic { severity: Severity::Error, step: Some(idx), code: "kite_drill_moves".into(), message });
                }
                // Fields that the drill would take and leave unused.
                let mut unused = Vec::new();
                if ship.is_some() && *frail_only == Some(true) {
                    unused.push("frail_only applies to NPC raiders, so a drill on a named ship does not use it".to_owned());
                }
                let _ = (types, kills_wanted, unarmed);
                if moves.is_none() {
                    let leaps_back = hop_trigger_m.or(*min_range_m).is_some() && *leap_backoff != Some(false);
                    if hop_trigger_m.is_some() && min_range_m.is_some() {
                        unused.push("hop_trigger_m takes the place of min_range_m, so the drill does not use min_range_m".to_owned());
                    }
                    if *leap_backoff == Some(false) {
                        let no_leap_back = "leap_backoff false keeps the drill from leaping back from a close target, so it does not use";
                        let set = [("hop_trigger_m", hop_trigger_m), ("min_range_m", min_range_m)];
                        unused.extend(set.iter().filter(|(_, value)| value.is_some()).map(|(name, _)| format!("{no_leap_back} {name}")));
                    } else if *leap_backoff == Some(true) && !leaps_back {
                        unused.push(
                            "the drill leaps back from a close target only with hop_trigger_m or min_range_m, so without them it \
                             does not use leap_backoff"
                                .to_owned(),
                        );
                    }
                    if move_up_m.is_some() && !leaps_back {
                        unused.push(
                            "the drill moves up to a target out of reach only where it leaps back from a close one, by \
                             hop_trigger_m or min_range_m with leap_backoff not false, so it does not use move_up_m"
                                .to_owned(),
                        );
                    }
                }
                if room.is_some() && *loot_kills != Some(true) {
                    unused.push("room is the room in the hold for each loot, so the drill does not use it without loot_kills".to_owned());
                }
                for message in unused {
                    diagnostics.push(Diagnostic { severity: Severity::Error, step: Some(idx), code: "kite_drill_unused".into(), message });
                }
            }
            Step::Flight(FlightTo::Home {
                system_id,
                system_name,
                point,
                ..
            }) => {
                if let Some(p) = point {
                    check_vec3(p, idx, "point", &mut diagnostics);
                }
                if system_id.is_none() && system_name.is_none() && point.is_none() {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Warning,
                        step: Some(idx),
                        code: "go_home_relies_on_overlay".into(),
                        message: "go_home has no system_id, system_name, or point and only works on a ship whose [fuel] overlay names a home".into(),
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
        left_system |= ms.step.leaves_system();
        delivered_section |= matches!(ms.step, Step::DeliverSection { .. });
    }

    if !ends_in_safe_cover(&steps) {
        diagnostics.push(Diagnostic {
            severity: Severity::Warning,
            step: Some(steps.len() - 1),
            code: "unshaded_end".into(),
            message: "mission does not end in shade or docked; add a flight to shade, or to an object with \"shade\": true".into(),
        });
    }

    LintReport { steps, diagnostics }
}

fn ends_in_safe_cover(steps: &[MissionStep]) -> bool {
    let mut shaded = false;
    for ms in steps {
        match &ms.step {
            Step::Flight(FlightTo::Shade { .. }) => shaded = true,
            Step::Flight(FlightTo::Home { shade, .. }) => shaded = *shade,
            Step::Flight(FlightTo::Object { shade, .. }) => shaded = *shade == Some(true),
            Step::Flight(FlightTo::Point { .. } | FlightTo::Outside { .. }) => shaded = false,
            Step::Flight(FlightTo::Dock { stay, .. }) => shaded = *stay,
            Step::Wait { .. }
            | Step::Recharge { .. }
            | Step::Use { .. }
            | Step::Refuel { .. }
            | Step::SetModuleOnline { .. }
            | Step::LoadCharge { .. }
            | Step::RenameShip { .. }
            | Step::Shield { .. }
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

fn check_system(system: Option<&str>, kind: &str, step: usize, out: &mut Vec<Diagnostic>) {
    if system.is_some_and(|name| name.trim().is_empty()) {
        out.push(Diagnostic {
            severity: Severity::Error,
            step: Some(step),
            code: "empty_system".into(),
            message: format!("{kind} system must not be empty"),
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

fn check_economy(economy: Option<f64>, step: usize, out: &mut Vec<Diagnostic>) {
    if economy.is_some_and(|e| !(0.0..=1.0).contains(&e)) {
        out.push(Diagnostic {
            severity: Severity::Error,
            step: Some(step),
            code: "invalid_number".into(),
            message: "economy must be from 0 (only time counts) to 1 (only fuel and charge count)".into(),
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
    use crate::step::parse_mission_str;

    fn lint_str(input: &str, options: LintOptions) -> LintReport {
        lint_steps(parse_mission_str(input).unwrap(), options)
    }

    #[test]
    fn a_ship_gets_only_a_name_that_the_game_takes() {
        for (name, errors) in
            [("A", 0), ("AAAA BBBB CCCC DDDDE", 0), ("AAAA BBBB CCCC DDDDEF", 1), ("", 1), ("  ", 1), ("A\tB", 1)]
        {
            let step = serde_json::json!([{"do": "rename_ship", "name": name}]).to_string();
            let report = lint_str(&step, LintOptions::default());
            let found = report.diagnostics.iter().filter(|found| found.code == "ship_name").count();
            assert_eq!((found, report.has_errors()), (errors, errors > 0), "{name:?}");
        }
    }

    #[test]
    fn a_flight_takes_a_preference_and_what_it_is_for() {
        for (fields, code) in [
            (r#""until": "loot", "economy": 1"#, None),
            (r#""until": "hand_over", "economy": 0"#, None),
            (r#""economy": 1.5"#, Some("invalid_number")),
            (r#""until": "take", "gap": 500"#, Some("until_with_gap")),
            (r#""until": "take", "shade": true"#, Some("until_with_gap")),
        ] {
            let step = format!(r#"[{{"do": "flight", "to": "object", "target": {{"type": "Miner Wreck"}}, {fields}}}]"#);
            let report = lint_str(&step, LintOptions::default());
            let found = report.diagnostics.iter().find(|found| found.severity == Severity::Error);
            assert_eq!(found.map(|found| found.code.as_str()), code, "{fields}");
        }
    }

    #[test]
    fn clean_starter_mission_passes_strict_lint() {
        let raw = r#"[
            {"do": "flight", "to": "object", "target": {"category": "Asteroid"}, "shade": true},
            {"do": "wait", "seconds": 30, "reason": "hold_in_shade", "until": "timer_elapsed"}
        ]"#;
        let report = lint_str(raw, LintOptions { strict: true });
        assert_eq!(report.error_count(), 0);
        assert_eq!(report.warning_count(), 0);
    }

    #[test]
    fn strict_mode_rejects_raw_calls_and_what_holds_only_here() {
        for (step, code) in [
            (r#"{"do": "flight", "to": "object", "target": "9000000000000000001", "shade": true}"#, "non_portable_id"),
            (r#"{"do": "backtrack", "log_path": "watch.ndjson"}"#, "non_portable_path"),
            (r#"{"do": "call", "command": "get_temperature", "arguments": {}}"#, "raw_call"),
        ] {
            for (strict, severity) in [(false, Severity::Warning), (true, Severity::Error)] {
                let report = lint_str(&format!("[{step}]"), LintOptions { strict });
                let found = report.diagnostics.iter().find(|found| found.code == code);
                assert_eq!(found.map(|found| found.severity), Some(severity), "{step}");
                assert_eq!(report.has_errors(), strict, "{step}");
            }
        }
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
    fn a_drill_crosses_the_line_only_where_it_may_fire_that_fast_and_not_in_a_spar() {
        let spar = r#", "spar": {"with": "peer", "pilot": "Pilot", "min_hull": 0.5, "max_slug_damage": 400}"#;
        for (fields, errors) in [
            (r#""cross_mps": 1250, "max_ship_mps": 1500"#.to_owned(), 0),
            (r#""cross_mps": 1250, "max_ship_mps": 1250"#.to_owned(), 0),
            (r#""cross_mps": 1250"#.to_owned(), 1),
            (r#""cross_mps": 1250, "max_ship_mps": 1000"#.to_owned(), 1),
            (format!(r#""cross_mps": 1250, "max_ship_mps": 1500{spar}"#), 1),
            (format!(r#""max_ship_mps": 1500{spar}"#), 0),
        ] {
            let report = lint_str(&format!(r#"[{{"do": "kite_drill", {fields}}}]"#), LintOptions { strict: true });
            let found = report.diagnostics.iter().filter(|found| found.code == "kite_drill_cross").count();
            assert_eq!((found, report.error_count()), (errors, errors), "{fields}");
        }
    }

    #[test]
    fn a_step_that_works_where_the_ship_is_is_named_after_one_that_ends_at_its_return_to() {
        let round = r#"{"do": "wreck_round", "return_to": [1e9, 0, 0]}"#;
        let (drill, mycena) = (r#"{"do": "kite_drill"}"#, r#"{"do": "flight", "to": "object", "target": {"type": "Frail Mycena"}, "shade": true}"#);
        for (steps, warned) in [
            (format!("{round}, {drill}"), Some(2)),
            (format!(r#"{round}, {{"do": "wait", "seconds": 5}}, {mycena}, {drill}"#), Some(3)),
            (format!(r#"{round}, {{"do": "loot_nearby"}}"#), Some(2)),
            (format!(r#"{round}, {{"do": "flight", "to": "point", "point": [2e9, 0, 0]}}, {drill}"#), None),
            (format!(r#"{round}, {{"do": "cast", "point": [2e9, 0, 0]}}, {{"do": "loot_nearby"}}"#), None),
            (format!(r#"{{"do": "wreck_round"}}, {drill}"#), None),
            (format!(r#"{drill}, {round}"#), None),
        ] {
            let report = lint_str(&format!("[{steps}]"), LintOptions { strict: true });
            let found: Vec<_> = report.diagnostics.iter().filter(|found| found.code == "starts_at_return_to").collect();
            assert!(found.iter().all(|found| found.severity == Severity::Warning), "{steps}");
            assert_eq!(found.first().and_then(|found| found.step).map(|idx| idx + 1), warned, "{steps}: {found:?}");
            if let Some(found) = found.first() {
                assert!(found.message.starts_with("the wreck_round of step 1 ends at its return_to, so this"), "{}", found.message);
            }
        }
    }

    #[test]
    fn a_drill_takes_no_field_that_it_would_not_use() {
        for (fields, errors) in [
            (r#""move_up_m": 90000"#, 1),
            (r#""move_up_m": 90000, "hop_trigger_m": 9000"#, 0),
            (r#""move_up_m": 90000, "min_range_m": 9000"#, 0),
            (r#""move_up_m": 90000, "hop_trigger_m": 9000, "leap_backoff": false"#, 2),
            (r#""hop_trigger_m": 9000, "min_range_m": 20000"#, 1),
            (r#""min_range_m": 20000, "leap_backoff": false"#, 1),
            (r#""leap_backoff": false"#, 0),
            (r#""leap_backoff": true"#, 1),
            (r#""leap_backoff": true, "hop_trigger_m": 9000"#, 0),
            (r#""room": 5"#, 1),
            (r#""room": 5, "loot_kills": true"#, 0),
            (r#""moves": ["otherwise: keep 2 km, circle"], "room": 5"#, 1),
        ] {
            let report = lint_str(&format!(r#"[{{"do": "kite_drill", {fields}}}]"#), LintOptions { strict: true });
            let found = report.diagnostics.iter().filter(|found| found.code == "kite_drill_unused").count();
            assert_eq!((found, report.error_count()), (errors, errors), "{fields}: {:?}", report.diagnostics);
        }
        // What is missing is named.
        let report = lint_str(r#"[{"do": "kite_drill", "move_up_m": 90000}]"#, LintOptions { strict: true });
        let message = &report.diagnostics.iter().find(|found| found.code == "kite_drill_unused").unwrap().message;
        assert!(message.contains("by hop_trigger_m or min_range_m") && message.ends_with("move_up_m"), "{message}");
    }

    #[test]
    fn a_drill_that_moves_keeps_its_own_distance_and_is_no_spar() {
        let spar = r#", "spar": {"with": "peer", "pilot": "Pilot", "min_hull": 0.5, "max_slug_damage": 400}"#;
        let moves = |lines: &[&str]| format!(r#""moves": {}"#, serde_json::to_string(lines).unwrap());
        let (circle, rule) = (moves(&["otherwise: keep 2 km, circle"]), moves(&[
            "when hull < 60%: keep 2 km, circle",
            "when distance > my reach - 40 km and time < 300 s: close to 3 km, weave 20 degrees every 3 s",
            "when battery > 20%: hold, jump 0.25 s every 1 s",
            "otherwise: open to 20 km",
        ]));
        let leaves = moves(&[
            "when target speed > 500 m/s: leave",
            "when misses >= 2: leave",
            "when distance < 13 km: leave",
            "when distance > 16 km: close to 16 km",
            "otherwise: hold",
        ]);
        let mut cases = vec![
            (circle.clone(), 0),
            (rule.clone(), 0),
            (leaves, 0),
            (format!("{circle}, \"max_ship_mps\": 3000"), 0),
            (format!("{circle}, \"cross_mps\": 1250, \"max_ship_mps\": 1500"), 1),
            (format!("{rule}, \"min_range_m\": 5000"), 1),
            (format!("{rule}, \"hop_trigger_m\": 5000"), 1),
            (format!("{rule}, \"move_up_m\": 90000"), 1),
            (format!("{rule}, \"leap_backoff\": true"), 1),
            (format!("{circle}{spar}"), 1),
        ];
        // What a drill cannot tell or fly, and lines that are no strategy.
        for line in [
            "when their hull < 30%: hold",
            "when ready: hold",
            "when distance < their reach: open to 30 km",
            "otherwise: keep their reach + 3 km",
            "otherwise: cast to 6 km",
            "otherwise: hold, strafe every 4 s",
            "otherwise: hold, jump 0.25 s on their beat",
            "otherwise: flee",
            "hold",
        ] {
            cases.push((moves(&[line]), 1));
        }
        cases.push((moves(&["otherwise: hold", "aim: marker"]), 1));
        cases.push((moves(&[]), 1));
        for (fields, errors) in cases {
            let report = lint_str(&format!(r#"[{{"do": "kite_drill", {fields}}}]"#), LintOptions { strict: true });
            let found = report.diagnostics.iter().filter(|found| found.code == "kite_drill_moves").count();
            assert_eq!((found, report.error_count()), (errors, errors), "{fields}: {:?}", report.diagnostics);
        }
        // The lines of a strategy are strings.
        for fields in [r#""moves": {"circle": {"steers_for_m": 2000}}"#, r#""moves": "otherwise: hold""#] {
            assert!(serde_json::from_str::<MissionStep>(&format!(r#"{{"do": "kite_drill", {fields}}}"#)).is_err(), "{fields}");
        }
    }

    #[test]
    fn a_round_needs_no_lookouts_but_an_empty_list_is_a_mistake() {
        let a_list = r#", "lookouts": [{"point": [1e9, 0, 0]}]"#;
        for (lookouts, errors) in [("", 0), (r#", "lookouts": []"#, 1), (a_list, 0)] {
            let report = lint_str(&format!(r#"[{{"do": "wreck_round"{lookouts}}}]"#), LintOptions { strict: true });
            assert_eq!(report.error_count(), errors, "{lookouts}");
        }
    }

    #[test]
    fn nothing_follows_a_round_that_repeats() {
        let round = r#"{"do": "wreck_round", "lookouts": [{"point": [1e9, 0, 0]}], "repeat": true}"#;
        for (steps, errors) in [
            (format!(r#"[{{"do": "undock"}}, {round}]"#), 0),
            (format!(r#"[{round}, {{"do": "flight", "to": "shade"}}]"#), 1),
            (format!(r#"[{}, {{"do": "flight", "to": "shade"}}]"#, round.replace("true", "false")), 0),
        ] {
            assert_eq!(lint_str(&steps, LintOptions { strict: true }).error_count(), errors, "{steps}");
        }
    }

    #[test]
    fn a_point_is_no_cover_to_fly_into() {
        let reads = |to: &str| crate::step::parse_mission_str(&format!(r#"[{{"do": "flight", {to}, "shade": true}}]"#)).is_ok();
        assert!(!reads(r#""to": "point", "point": [1, 2, 3]"#));
        assert!(reads(r#""to": "object", "target": {"category": "Asteroid"}"#));
    }

    #[test]
    fn a_raw_call_does_not_steer_the_ship() {
        for command in FLIGHT_COMMANDS {
            let report = lint_str(&format!(r#"[{{"do": "call", "command": "{command}"}}]"#), LintOptions::default());
            assert!(report.diagnostics.iter().any(|d| d.code == "forbidden_command"), "{command}");
        }
    }

    #[test]
    fn warns_on_unshaded_end() {
        let raw = r#"[{"do": "flight", "to": "object", "target": {"category": "Asteroid"}}]"#;
        let report = lint_str(raw, LintOptions { strict: false });
        assert_eq!(report.error_count(), 0);
        assert!(report.diagnostics.iter().any(|d| d.code == "unshaded_end"));
        // Another name leaves the ship where it is.
        let raw = r#"[{"do": "flight", "to": "shade"}, {"do": "rename_ship", "name": "Example"}]"#;
        assert!(lint_str(raw, LintOptions { strict: false }).diagnostics.is_empty());
    }
    #[test]
    fn a_pilot_drill_cannot_stand_beside_spar_or_raider_kinds_and_strict_lint_names_it_elevated() {
        let spar = r#", "spar": {"with": "peer", "pilot": "Pilot", "min_hull": 0.5, "max_slug_damage": 400}"#;
        for (fields, errors) in [
            (r#""pilot": 42001"#.to_owned(), 0),
            (r#""pilot": 0"#.to_owned(), 1),
            (format!(r#""pilot": 42001{spar}"#), 1),
            (r#""pilot": 42001, "types": ["Frail Mycena"]"#.to_owned(), 1),
            (r#""pilot": 42001, "kills_wanted": {"Frail Mycena": 1}"#.to_owned(), 1),
            (r#""pilot": 42001, "frail_only": true"#.to_owned(), 1),
        ] {
            let report = lint_str(&format!(r#"[{{"do": "kite_drill", {fields}}}]"#), LintOptions { strict: true });
            let found = report.diagnostics.iter().filter(|d| d.code == "kite_drill_pilot").count();
            assert_eq!((found, report.error_count()), (errors, errors), "{fields}: {:?}", report.diagnostics);
            if errors == 0 {
                assert!(
                    report.diagnostics.iter().any(|d| d.code == "elevated_action" && d.message.contains("attack_player")),
                    "{:?}",
                    report.diagnostics
                );
            }
        }
    }

    #[test]
    fn a_named_ship_drill_requires_unarmed_and_refuses_keep_below_1_5_km() {
        // Even if constructed directly without the parser, lint refuses a named ship without unarmed: true.
        let mut armed: MissionStep = serde_json::from_str(r#"{"do": "kite_drill", "unarmed": true, "ship": "Bench"}"#).unwrap();
        if let Step::KiteDrill { unarmed, .. } = &mut armed.step {
            *unarmed = None;
        }
        let report = lint_steps(vec![armed], LintOptions { strict: true });
        assert!(report.diagnostics.iter().any(|d| d.code == "kite_drill_ship"), "{:?}", report.diagnostics);

        for (moves, errors) in [
            (r#"["otherwise: keep 1 km, circle"]"#, 1),
            (r#"["otherwise: keep 1.49 km, circle"]"#, 1),
            (r#"["otherwise: keep my reach - 42 km, circle"]"#, 1),
            (r#"["otherwise: keep 1.5 km, circle"]"#, 0),
            (r#"["otherwise: keep 4 km, circle"]"#, 0),
        ] {
            let raw = format!(r#"[{{"do": "kite_drill", "unarmed": true, "ship": "Bench", "moves": {moves}}}]"#);
            let report = lint_str(&raw, LintOptions { strict: true });
            let found = report.diagnostics.iter().filter(|d| d.code == "kite_drill_moves").count();
            assert_eq!((found, report.error_count()), (errors, errors), "{moves}: {:?}", report.diagnostics);
        }
        let frail = lint_str(r#"[{"do": "kite_drill", "unarmed": true, "ship": "Bench", "frail_only": true}]"#, LintOptions { strict: true });
        assert!(frail.diagnostics.iter().any(|d| d.code == "kite_drill_unused"), "{:?}", frail.diagnostics);
    }

    #[test]
    fn wreck_round_and_loot_nearby_refuse_keep_drop_overlap() {
        for raw in [
            r#"[{"do": "wreck_round", "keep": {"Feldspar": 1000}, "drop": ["Feldspar", "Silica"]}]"#,
            r#"[{"do": "loot_nearby", "keep": {"Carbon": 5000}, "drop": ["Carbon"]}]"#,
        ] {
            let report = lint_str(raw, LintOptions { strict: true });
            assert!(
                report.diagnostics.iter().any(|d| d.code == "keep_drop_conflict"),
                "{raw}: {:?}",
                report.diagnostics
            );
            assert!(report.error_count() >= 1);
        }
        let ok = lint_str(
            r#"[{"do": "wreck_round", "keep": {"Nickel-iron": 100000}, "drop": ["Feldspar", "Carbon", "Silica"]}]"#,
            LintOptions { strict: true },
        );
        assert_eq!(ok.error_count(), 0, "{:?}", ok.diagnostics);
    }

    #[test]
    fn lint_validates_wreck_round_clear_and_avoid_zones() {
        let bad_clear = lint_str(
            r#"[{"do": "wreck_round", "clear": {"min_range_m": 20000, "moves": ["otherwise: keep 25 km, circle"]}}]"#,
            LintOptions { strict: true },
        );
        assert!(bad_clear.diagnostics.iter().any(|d| d.code == "wreck_round_clear"), "{:?}", bad_clear.diagnostics);

        let bad_range = lint_str(
            r#"[{"do": "wreck_round", "clear": {"min_range_m": 45000, "max_range_m": 40000, "max_shots": 0}}]"#,
            LintOptions { strict: true },
        );
        assert!(bad_range.error_count() >= 2, "{:?}", bad_range.diagnostics);

        let bad_zone = lint_str(
            r#"[{"do": "wreck_round", "avoid_zones": [{"name": " ", "position": [0, 0, 0], "radius_m": 0}]}]"#,
            LintOptions { strict: true },
        );
        assert!(bad_zone.diagnostics.iter().any(|d| d.code == "avoid_zone_name"), "{:?}", bad_zone.diagnostics);
        assert!(bad_zone.diagnostics.iter().any(|d| d.code == "non_positive_value"), "{:?}", bad_zone.diagnostics);

        let ok = lint_str(
            r#"[{"do": "wreck_round", "clear": {"weapon": "Railgun", "min_range_m": 25000, "max_range_m": 43000, "max_shots": 40}, "avoid_zones": [{"name": "Nest", "solar_system_id": 30000001, "position": [1e9, 0, 0], "radius_m": 500000}]}]"#,
            LintOptions { strict: true },
        );
        assert_eq!(ok.error_count(), 0, "{:?}", ok.diagnostics);
    }

    #[test]
    fn lint_validates_kite_drill_opportunistic() {
        let ok = lint_str(
            r#"[{"do": "kite_drill", "pilot": 42001, "opportunistic": true, "min_hours": 20.0}]"#,
            LintOptions { strict: true },
        );
        assert_eq!(ok.error_count(), 0, "{:?}", ok.diagnostics);

        for bad in [
            r#"[{"do": "kite_drill", "opportunistic": true}]"#,
            r#"[{"do": "kite_drill", "pilot": 42001, "unarmed": true, "opportunistic": true}]"#,
            r#"[{"do": "kite_drill", "hunt_players": true, "opportunistic": true}]"#,
        ] {
            let report = lint_str(bad, LintOptions { strict: true });
            assert!(
                report.diagnostics.iter().any(|d| d.code == "kite_drill_opportunistic"),
                "{bad}: {:?}",
                report.diagnostics
            );
        }
    }

    #[test]
    fn lint_harvest_yields_allows_empty_and_catches_wrong_ore_for_rock_kind() {
        // Empty yields is valid (inferred from rock kind / chemistry.json at runtime).
        let empty = lint_str(
            r#"[{"do": "harvest", "kind": "Ingot", "stock": 1}]"#,
            LintOptions { strict: true },
        );
        assert_eq!(empty.error_count(), 0, "{:?}", empty.diagnostics);

        // Correct yields for Ingot (Bloom) passes.
        let right = lint_str(
            r#"[{"do": "harvest", "kind": "Ingot", "stock": 1, "yields": {"Bloom": 1}}]"#,
            LintOptions { strict: true },
        );
        assert_eq!(right.error_count(), 0, "{:?}", right.diagnostics);

        // Wrong yields for Ingot (Inkstone is not yielded by Ingot) fails before launch and names Bloom.
        let wrong = lint_str(
            r#"[{"do": "harvest", "kind": "Ingot", "stock": 1, "yields": {"Inkstone": 1}}]"#,
            LintOptions { strict: true },
        );
        let diag = wrong
            .diagnostics
            .iter()
            .find(|d| d.code == "harvest_yields_mismatch")
            .expect("expected harvest_yields_mismatch diagnostic");
        assert!(diag.message.contains("Bloom"), "{}", diag.message);

        // Salvageable Debris cuts pieces that arrive as "Debris": both "Debris" and "Salvageable Debris" pass lint.
        for yields in [r#"{"Debris": 1}"#, r#"{"Salvageable Debris": 1}"#, r#"{}"#] {
            let rep = lint_str(
                &format!(r#"[{{"do": "harvest", "kind": "Salvageable Debris", "stock": 10, "yields": {yields}}}]"#),
                LintOptions { strict: true },
            );
            assert_eq!(rep.error_count(), 0, "yields={yields}: {:?}", rep.diagnostics);
        }
    }

    #[test]
    fn lint_warns_on_consecutive_equal_craft_steps() {
        let report = lint_str(
            r#"[
                {"do": "craft", "module": "Emergency Printer", "recipe_id": 121, "runs": 20},
                {"do": "craft", "module": "Emergency Printer", "recipe_id": 121, "runs": 20}
            ]"#,
            LintOptions { strict: true },
        );
        let diag = report
            .diagnostics
            .iter()
            .find(|d| d.code == "craft_split_batches")
            .expect("expected craft_split_batches warning");
        assert!(diag.message.contains("runs=40"), "{}", diag.message);
    }

    #[test]
    fn lint_warns_on_bare_go_home_and_flags_install_side_mismatches() {
        let bare = lint_str(r#"[{"do": "flight", "to": "home"}]"#, LintOptions::default());
        assert_eq!(bare.error_count(), 0, "{:?}", bare.diagnostics);
        assert!(
            bare.diagnostics.iter().any(|d| d.code == "go_home_relies_on_overlay" && d.severity == Severity::Warning),
            "bare go_home must warn: {:?}",
            bare.diagnostics
        );

        let explicit = lint_str(
            r#"[{"do": "flight", "to": "home", "system_name": "Example-1", "point": [1000.0, 0.0, 0.0]}]"#,
            LintOptions { strict: true },
        );
        assert_eq!(explicit.error_count(), 0, "{:?}", explicit.diagnostics);
        assert!(
            !explicit.diagnostics.iter().any(|d| d.code == "go_home_relies_on_overlay"),
            "explicit go_home must not warn: {:?}",
            explicit.diagnostics
        );

        let ext_in_int = lint_str(
            r#"[{"do": "install", "type": "Cast Torch"}]"#,
            LintOptions::default(),
        );
        let d1 = ext_in_int
            .diagnostics
            .iter()
            .find(|d| d.code == "install_wrong_side")
            .expect("expected install_wrong_side for Cast Torch in install");
        assert!(d1.message.contains("install_exterior"), "{}", d1.message);

        let int_in_ext = lint_str(
            r#"[{"do": "install_exterior", "type": "Cargo Hold"}]"#,
            LintOptions::default(),
        );
        let d2 = int_in_ext
            .diagnostics
            .iter()
            .find(|d| d.code == "install_wrong_side")
            .expect("expected install_wrong_side for Cargo Hold in install_exterior");
        assert!(d2.message.contains("use install instead of install_exterior"), "{}", d2.message);
    }

    #[test]
    fn lint_validates_craft_leave_against_fit_and_single_job_max_runs() {
        // leave: true with runs <= max_runs passes cleanly.
        let ok = lint_str(
            r#"[{"do": "craft", "module": "Small Assembler", "recipe_id": 37, "runs": 30, "leave": true}]"#,
            LintOptions { strict: true },
        );
        assert_eq!(ok.error_count(), 0, "{:?}", ok.diagnostics);

        let one_ok = lint_str(
            r#"[{"do": "craft", "module": "Small Assembler", "recipe_id": 97, "runs": 1, "leave": true}]"#,
            LintOptions { strict: true },
        );
        assert_eq!(one_ok.error_count(), 0, "{:?}", one_ok.diagnostics);

        // leave: true exceeding single-job max_runs fails lint.
        let over_cap = lint_str(
            r#"[{"do": "craft", "module": "Small Assembler", "recipe_id": 97, "runs": 2, "leave": true}]"#,
            LintOptions::default(),
        );
        assert!(
            over_cap
                .diagnostics
                .iter()
                .any(|d| d.code == "craft_leave_exceeds_max_runs" && d.severity == Severity::Error),
            "{:?}",
            over_cap.diagnostics
        );

        // Multi-batch craft without leave still allows runs > max_runs.
        let multi_ok = lint_str(
            r#"[{"do": "craft", "module": "Emergency Printer", "recipe_id": 300, "runs": 20}]"#,
            LintOptions { strict: true },
        );
        assert_eq!(multi_ok.error_count(), 0, "{:?}", multi_ok.diagnostics);

        // fit: true + leave: true is rejected.
        let fit_leave = lint_str(
            r#"[{"do": "craft", "module": "Small Assembler", "recipe_id": 97, "runs": 1, "fit": true, "leave": true}]"#,
            LintOptions::default(),
        );
        assert!(
            fit_leave
                .diagnostics
                .iter()
                .any(|d| d.code == "craft_fit_and_leave" && d.severity == Severity::Error),
            "{:?}",
            fit_leave.diagnostics
        );
    }

    #[test]
    fn lint_rejects_bare_wait_and_accepts_structured_wait() {
        let bare = lint_str(r#"[{"do": "wait", "seconds": 15}]"#, LintOptions::default());
        assert_eq!(bare.error_count(), 1, "{:?}", bare.diagnostics);
        assert!(
            bare.diagnostics
                .iter()
                .any(|d| d.code == "bare_wait" && d.severity == Severity::Error),
            "{:?}",
            bare.diagnostics
        );

        let empty = lint_str(
            r#"[{"do": "wait", "seconds": 15, "reason": "  ", "until": "elapsed"}]"#,
            LintOptions::default(),
        );
        assert!(
            empty
                .diagnostics
                .iter()
                .any(|d| d.code == "empty_wait_field" && d.severity == Severity::Error),
            "{:?}",
            empty.diagnostics
        );

        let unknown = lint_str(
            r#"[{"do": "wait", "seconds": 15, "reason": "unknown", "until": "elapsed"}]"#,
            LintOptions::default(),
        );
        assert!(
            unknown
                .diagnostics
                .iter()
                .any(|d| d.code == "invalid_wait_reason" && d.severity == Severity::Error),
            "{:?}",
            unknown.diagnostics
        );

        let structured = lint_str(
            r#"[{"do": "flight", "to": "shade"}, {"do": "wait", "seconds": 15, "reason": "thermal_recovery", "until": "elapsed"}]"#,
            LintOptions { strict: true },
        );
        assert_eq!(structured.error_count(), 0, "{:?}", structured.diagnostics);
        assert_eq!(structured.warning_count(), 0, "{:?}", structured.diagnostics);
    }

    #[test]
    fn lint_warns_on_point_without_system_and_clears_when_tagged() {
        let untagged = lint_str(
            r#"[
                {"do": "flight", "to": "point", "point": [1000.0, 2000.0, 3000.0]},
                {"do": "flight", "to": "point", "point": [1100.0, 2000.0, 3000.0]},
                {"do": "cast", "point": [50000.0, 0.0, 0.0]}
            ]"#,
            LintOptions { strict: true },
        );
        assert_eq!(untagged.error_count(), 0, "must stay non-fatal even in strict mode: {:?}", untagged.diagnostics);
        let warns: Vec<usize> = untagged
            .diagnostics
            .iter()
            .filter(|d| d.code == "point_without_system" && d.severity == Severity::Warning)
            .filter_map(|d| d.step)
            .collect();
        assert_eq!(warns, vec![0, 1, 2], "{:?}", untagged.diagnostics);

        let step_tagged = lint_str(
            r#"[
                {"do": "flight", "to": "point", "system": "SYS-ALPHA", "point": [1000.0, 2000.0, 3000.0]},
                {"do": "flight", "to": "point", "system": "30000001", "point": [1100.0, 2000.0, 3000.0]},
                {"do": "cast", "system": "SYS-ALPHA", "point": [50000.0, 0.0, 0.0]},
                {"do": "flight", "to": "shade"}
            ]"#,
            LintOptions { strict: true },
        );
        assert_eq!(step_tagged.error_count(), 0, "{:?}", step_tagged.diagnostics);
        assert!(
            !step_tagged.diagnostics.iter().any(|d| d.code == "point_without_system"),
            "{:?}",
            step_tagged.diagnostics
        );

        // Mission-level system covers steps before the first jump, but point steps after a jump
        // still warn unless they declare their own destination system.
        let mission_doc = crate::mission::parse_mission_doc_str(
            r#"{
                "format": 1,
                "system": "SYS-ALPHA",
                "steps": [
                    {"do": "flight", "to": "point", "point": [1000.0, 0.0, 0.0]},
                    {"do": "cast", "point": [50000.0, 0.0, 0.0]},
                    {"do": "jump", "gate_to": "SYS-BETA"},
                    {"do": "cast", "point": [60000.0, 0.0, 0.0]},
                    {"do": "flight", "to": "point", "system": "SYS-BETA", "point": [61000.0, 0.0, 0.0]},
                    {"do": "flight", "to": "shade"}
                ]
            }"#,
        )
        .unwrap();
        let report = lint_mission(&mission_doc, LintOptions { strict: true });
        assert_eq!(report.error_count(), 0, "{:?}", report.diagnostics);
        let post_jump_warns: Vec<usize> = report
            .diagnostics
            .iter()
            .filter(|d| d.code == "point_without_system" && d.severity == Severity::Warning)
            .filter_map(|d| d.step)
            .collect();
        assert_eq!(post_jump_warns, vec![3], "{:?}", report.diagnostics);

        let empty_sys = crate::mission::parse_mission_doc_str(
            r#"{
                "format": 1,
                "system": "   ",
                "steps": [{"do": "cast", "system": "", "point": [50000.0, 0.0, 0.0]}]
            }"#,
        )
        .unwrap();
        let empty_rep = lint_mission(&empty_sys, LintOptions::default());
        assert_eq!(
            empty_rep
                .diagnostics
                .iter()
                .filter(|d| d.code == "empty_system" && d.severity == Severity::Error)
                .count(),
            2,
            "{:?}",
            empty_rep.diagnostics
        );
    }

    #[test]
    fn lint_validates_dock_named_port_pair() {
        let valid = lint_str(
            r#"[{"do": "flight", "to": "dock", "target": {"assembly": "Depot Hull"}, "connect": true, "stay": true, "ship_port": [1001, 2], "target_port": [2001, 0]}]"#,
            LintOptions { strict: true },
        );
        assert_eq!(valid.error_count(), 0, "{:?}", valid.diagnostics);

        let half = vec![crate::step::MissionStep {
            step: Step::Flight(FlightTo::Dock {
                target: crate::step::Target::ByAssembly(crate::step::AssemblyTarget {
                    assembly: "Depot Hull".into(),
                    ship_item_id: None,
                    max_distance: None,
                }),
                take: false,
                stay: true,
                connect: true,
                ship_port: Some([1001, 2]),
                target_port: None,
            }),
            note: None,
            risk: Default::default(),
        }];
        let rep = lint_steps(half, LintOptions::default());
        assert!(
            rep.diagnostics
                .iter()
                .any(|d| d.code == "dock_incomplete_port_pair" && d.severity == Severity::Error),
            "{:?}",
            rep.diagnostics
        );
    }

    #[test]
    fn lint_validates_install_delivered_section() {
        let valid = lint_str(
            r#"[
                {"do": "deliver_section", "module": {"type": "Assembler"}},
                {"do": "install", "type": "Ore Hold", "delivered": true},
                {"do": "install_exterior", "type": "Thruster", "delivered": true}
            ]"#,
            LintOptions { strict: true },
        );
        assert_eq!(valid.error_count(), 0, "{:?}", valid.diagnostics);

        let no_deliver = lint_str(
            r#"[
                {"do": "install", "type": "Ore Hold", "delivered": true},
                {"do": "install_exterior", "type": "Thruster", "delivered": true},
                {"do": "deliver_section", "module": {"type": "Assembler"}}
            ]"#,
            LintOptions::default(),
        );
        assert_eq!(
            no_deliver
                .diagnostics
                .iter()
                .filter(|d| d.code == "delivered_without_deliver_section" && d.severity == Severity::Error)
                .count(),
            2,
            "{:?}",
            no_deliver.diagnostics
        );

        let conflict = lint_str(
            r#"[
                {"do": "deliver_section", "module": {"type": "Assembler"}},
                {"do": "install", "type": "Ore Hold", "delivered": true, "section_id": 100},
                {"do": "install_exterior", "type": "Thruster", "delivered": true, "section_id": 100},
                {"do": "install", "type": "Ore Hold", "delivered": true, "spot": {"section_id": 100, "level": 0, "x": 0, "y": 0}},
                {"do": "install_exterior", "type": "Thruster", "delivered": true, "spot": {"section_id": 100, "level": 0, "x": 0, "y": 0}}
            ]"#,
            LintOptions::default(),
        );
        assert_eq!(
            conflict
                .diagnostics
                .iter()
                .filter(|d| d.code == "install_delivered_conflict" && d.severity == Severity::Error)
                .count(),
            2,
            "{:?}",
            conflict.diagnostics
        );
        assert_eq!(
            conflict
                .diagnostics
                .iter()
                .filter(|d| d.code == "install_exterior_delivered_conflict" && d.severity == Severity::Error)
                .count(),
            2,
            "{:?}",
            conflict.diagnostics
        );
    }
}

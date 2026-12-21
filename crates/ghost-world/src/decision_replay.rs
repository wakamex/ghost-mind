//! Pure-Rust decision snapshot replay and thermal-model audit (offline snapshot replay and thermal-model audit).
//!
//! Intentionally depends only on `safety_filter` and `thermal` (no atlas, players, or bases) so
//! the types stay cleanly extractable to `gmind`.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::safety_filter::{
    BackupPrimitive, ChainState, ProposedAction, RiskEnvelope, SafetyCalibration, SafetyContact,
    SafetyDecision, WorldState, chain, evaluate_safety_filter,
};
use std::fs::File;
use std::io::{BufRead, BufReader};

fn stream_log_file(path: &Path, mut on_line: impl FnMut(&str)) -> Result<()> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    for line in reader.lines() {
        let line = line?;
        on_line(&line);
    }
    Ok(())
}

/// Payload of a `psf_snapshot` decision record emitted by `ghostd` on every decision change,
/// gate check, and step boundary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecisionSnapshot {
    #[serde(default)]
    pub ts_ms: Option<u64>,
    #[serde(default)]
    pub trigger: String,
    #[serde(default)]
    pub step_index: Option<usize>,
    #[serde(flatten)]
    pub kind: SnapshotKind,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "eval", rename_all = "snake_case")]
pub enum SnapshotKind {
    Chain {
        state: WorldState,
        envelope: RiskEnvelope,
        recorded: ChainState,
    },
    Gate {
        command: String,
        state: WorldState,
        action: ProposedAction,
        recorded: SafetyDecision,
    },
}

/// Direction of a decision change between recorded and replayed evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FlipClass {
    /// Same verdict and same primary backup primitive (zero diff).
    Exact,
    /// Safety-critical loosening: `Open -> Closed` on the chain or `Reject/Preempt -> Allow` on Gate.
    Loosening,
    /// Tightening: `Closed -> Open` on the chain or `Allow -> Preempt/Reject` on Gate.
    Tightening,
    /// Same pass/reject verdict, but different contact or backup primitive.
    DetailChanged,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReplayFlip {
    pub ts_ms: Option<u64>,
    pub trigger: String,
    pub step_index: Option<usize>,
    pub eval: String,
    pub flip_class: FlipClass,
    pub recorded_label: String,
    pub replayed_label: String,
    pub recorded_reason: String,
    pub replayed_reason: String,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ReplaySummary {
    pub files_scanned: usize,
    pub calibrations_loaded: usize,
    pub total_snapshots: usize,
    pub chain_snapshots: usize,
    pub gate_snapshots: usize,
    pub exact: usize,
    pub loosening: usize,
    pub tightening: usize,
    pub detail_changed: usize,
    pub parse_errors: usize,
    pub flips: Vec<ReplayFlip>,
}

fn prim_tag(prim: &BackupPrimitive) -> &'static str {
    match prim {
        BackupPrimitive::Hold => "Hold",
        BackupPrimitive::Shade { .. } => "Shade",
        BackupPrimitive::AwayThenShade { .. } => "AwayThenShade",
    }
}

fn contact_tag(c: SafetyContact) -> &'static str {
    match c {
        SafetyContact::Heat => "Heat",
        SafetyContact::Hit => "Hit",
        SafetyContact::Company => "Company",
        SafetyContact::StrainAndCorruption => "StrainAndCorruption",
        SafetyContact::Cover => "Cover",
    }
}

fn chain_label_and_reason(cs: &ChainState) -> (String, String) {
    match cs {
        ChainState::Closed { best_backup, reason } => (
            format!("Closed({})", prim_tag(&best_backup.primitive)),
            reason.clone(),
        ),
        ChainState::Open { contact, plan, reason } => {
            let p = plan
                .as_ref()
                .map(|b| prim_tag(&b.primitive))
                .unwrap_or("None");
            (format!("Open({}:{p})", contact_tag(*contact)), reason.clone())
        }
    }
}

fn gate_label_and_reason(dec: &SafetyDecision) -> (String, String) {
    match dec {
        SafetyDecision::Allow { best_backup, reason } => (
            format!("Allow({})", prim_tag(&best_backup.primitive)),
            reason.clone(),
        ),
        SafetyDecision::PreemptForBackup { backup, reason, .. } => (
            format!("Preempt({})", prim_tag(&backup.primitive)),
            reason.clone(),
        ),
        SafetyDecision::RejectInfeasible { best_backup, reason } => {
            let p = best_backup
                .as_ref()
                .map(|b| prim_tag(&b.primitive))
                .unwrap_or("None");
            (format!("Reject({p})"), reason.clone())
        }
    }
}

/// Re-evaluates one recorded `DecisionSnapshot` under `cal` and classifies any diff.
pub fn replay_snapshot(snap: &DecisionSnapshot, cal: &SafetyCalibration) -> (FlipClass, Option<ReplayFlip>) {
    match &snap.kind {
        SnapshotKind::Chain { state, envelope, recorded } => {
            let replayed = chain(state, envelope, cal);
            let class = match (recorded, &replayed) {
                (
                    ChainState::Closed { best_backup: a, .. },
                    ChainState::Closed { best_backup: b, .. },
                ) => {
                    if prim_tag(&a.primitive) == prim_tag(&b.primitive) {
                        FlipClass::Exact
                    } else {
                        FlipClass::DetailChanged
                    }
                }
                (
                    ChainState::Open { contact: ca, plan: pa, .. },
                    ChainState::Open { contact: cb, plan: pb, .. },
                ) => {
                    let ta = pa.as_ref().map(|b| prim_tag(&b.primitive));
                    let tb = pb.as_ref().map(|b| prim_tag(&b.primitive));
                    if ca == cb && ta == tb {
                        FlipClass::Exact
                    } else {
                        FlipClass::DetailChanged
                    }
                }
                (ChainState::Open { .. }, ChainState::Closed { .. }) => FlipClass::Loosening,
                (ChainState::Closed { .. }, ChainState::Open { .. }) => FlipClass::Tightening,
            };
            if class == FlipClass::Exact {
                return (class, None);
            }
            let (recorded_label, recorded_reason) = chain_label_and_reason(recorded);
            let (replayed_label, replayed_reason) = chain_label_and_reason(&replayed);
            (
                class,
                Some(ReplayFlip {
                    ts_ms: snap.ts_ms,
                    trigger: snap.trigger.clone(),
                    step_index: snap.step_index,
                    eval: "chain".to_owned(),
                    flip_class: class,
                    recorded_label,
                    replayed_label,
                    recorded_reason,
                    replayed_reason,
                }),
            )
        }
        SnapshotKind::Gate { command, state, action, recorded } => {
            let replayed = evaluate_safety_filter(state, action, cal);
            let class = match (recorded, &replayed) {
                (
                    SafetyDecision::Allow { best_backup: a, .. },
                    SafetyDecision::Allow { best_backup: b, .. },
                ) => {
                    if prim_tag(&a.primitive) == prim_tag(&b.primitive) {
                        FlipClass::Exact
                    } else {
                        FlipClass::DetailChanged
                    }
                }
                (
                    SafetyDecision::PreemptForBackup { backup: a, .. },
                    SafetyDecision::PreemptForBackup { backup: b, .. },
                ) => {
                    if prim_tag(&a.primitive) == prim_tag(&b.primitive) {
                        FlipClass::Exact
                    } else {
                        FlipClass::DetailChanged
                    }
                }
                (
                    SafetyDecision::RejectInfeasible { best_backup: a, .. },
                    SafetyDecision::RejectInfeasible { best_backup: b, .. },
                ) => {
                    let ta = a.as_ref().map(|x| prim_tag(&x.primitive));
                    let tb = b.as_ref().map(|x| prim_tag(&x.primitive));
                    if ta == tb {
                        FlipClass::Exact
                    } else {
                        FlipClass::DetailChanged
                    }
                }
                (
                    SafetyDecision::RejectInfeasible { .. } | SafetyDecision::PreemptForBackup { .. },
                    SafetyDecision::Allow { .. },
                ) => FlipClass::Loosening,
                (
                    SafetyDecision::Allow { .. },
                    SafetyDecision::RejectInfeasible { .. } | SafetyDecision::PreemptForBackup { .. },
                ) => FlipClass::Tightening,
                (
                    SafetyDecision::RejectInfeasible { .. },
                    SafetyDecision::PreemptForBackup { .. },
                )
                | (
                    SafetyDecision::PreemptForBackup { .. },
                    SafetyDecision::RejectInfeasible { .. },
                ) => FlipClass::DetailChanged,
            };
            if class == FlipClass::Exact {
                return (class, None);
            }
            let (recorded_label, recorded_reason) = gate_label_and_reason(recorded);
            let (replayed_label, replayed_reason) = gate_label_and_reason(&replayed);
            (
                class,
                Some(ReplayFlip {
                    ts_ms: snap.ts_ms,
                    trigger: format!("{}:{}", snap.trigger, command),
                    step_index: snap.step_index,
                    eval: "gate".to_owned(),
                    flip_class: class,
                    recorded_label,
                    replayed_label,
                    recorded_reason,
                    replayed_reason,
                }),
            )
        }
    }
}

/// Streams `.ndjson` / `.ndjson.zst` watch logs and replays every `psf_snapshot` record.
pub fn replay_log_files(
    paths: &[PathBuf],
    calibration_override: Option<SafetyCalibration>,
) -> Result<ReplaySummary> {
    let mut summary = ReplaySummary::default();
    let mut active_cal = calibration_override.clone().unwrap_or_default();

    for path in paths {
        if !path.exists() {
            continue;
        }
        summary.files_scanned += 1;
        stream_log_file(path, |line| {
            let is_snap = line.contains("\"psf_snapshot\"");
            let is_cal = line.contains("\"psf_calibration\"");
            if !is_snap && !is_cal {
                return;
            }
            let Ok(rec) = serde_json::from_str::<Value>(line) else {
                summary.parse_errors += 1;
                return;
            };
            if rec.get("kind").and_then(Value::as_str) != Some("decision") {
                return;
            }
            let name = rec.get("name").and_then(Value::as_str).unwrap_or("");
            if name == "psf_calibration" {
                if calibration_override.is_none()
                    && let Ok(cal) = serde_json::from_value::<SafetyCalibration>(rec["payload"].clone())
                {
                    active_cal = cal;
                    summary.calibrations_loaded += 1;
                }
                return;
            }
            if name == "psf_snapshot" {
                match serde_json::from_value::<DecisionSnapshot>(rec["payload"].clone()) {
                    Ok(mut snap) => {
                        if snap.ts_ms.is_none() {
                            snap.ts_ms = rec.get("ts_ms").and_then(Value::as_u64);
                        }
                        summary.total_snapshots += 1;
                        match &snap.kind {
                            SnapshotKind::Chain { .. } => summary.chain_snapshots += 1,
                            SnapshotKind::Gate { .. } => summary.gate_snapshots += 1,
                        }
                        let (class, flip) = replay_snapshot(&snap, &active_cal);
                        match class {
                            FlipClass::Exact => summary.exact += 1,
                            FlipClass::Loosening => summary.loosening += 1,
                            FlipClass::Tightening => summary.tightening += 1,
                            FlipClass::DetailChanged => summary.detail_changed += 1,
                        }
                        if let Some(f) = flip {
                            summary.flips.push(f);
                        }
                    }
                    Err(_) => summary.parse_errors += 1,
                }
            }
        })
        .with_context(|| format!("replay {}", path.display()))?;
    }

    Ok(summary)
}

// ---------------------------------------------------------------------------
// Thermal simulator audit over recorded NDJSON telemetry logs
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct InjuryBandStats {
    pub band: String,
    pub triggered_s: f64,
    pub actual_pts: f64,
    pub predicted_pts: f64,
    pub empirical_s_per_pt: Option<f64>,
    pub model_s_per_pt: Option<f64>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ThermalAuditReport {
    pub files_scanned: usize,
    pub ghostd_only: bool,
    pub temp_records: usize,
    pub shell_records: usize,
    // Temperature rollout accuracy (one-step dt in 0.5..5.0 s, steady external)
    pub heating_samples: usize,
    pub heating_mae_k: f64,
    pub heating_rmse_k: f64,
    pub heating_bias_k: f64,
    pub empirical_tau_heat_median_s: Option<f64>,
    pub model_tau_heat_s: f64,
    pub cooling_samples: usize,
    pub cooling_mae_k: f64,
    pub cooling_rmse_k: f64,
    pub cooling_bias_k: f64,
    pub empirical_tau_cool_median_s: Option<f64>,
    pub model_tau_cool_s: f64,
    // Grace fill / drain
    pub grace_fill_samples: usize,
    pub empirical_grace_fill_median_s: Option<f64>,
    pub model_grace_fill_s: f64,
    pub grace_drain_samples: usize,
    pub empirical_grace_drain_median_s: Option<f64>,
    pub model_grace_drain_s: f64,
    // Salve immunity durations
    pub salve_spans: usize,
    pub salve_immune_median_s: Option<f64>,
    pub salve_immune_p10_s: Option<f64>,
    pub salve_immune_min_s: Option<f64>,
    pub salve_immune_max_s: Option<f64>,
    pub model_salve_immune_s: f64,
    // Injury rate validation while heat triggered == true
    pub total_triggered_s: f64,
    pub total_actual_injuries: f64,
    pub total_predicted_injuries: f64,
    pub injury_bands: Vec<InjuryBandStats>,
    // Shade tail injuries (entered ext < 50 K while triggered == true)
    pub shade_tail_episodes: usize,
    pub shade_tail_median_pts: Option<f64>,
    pub shade_tail_max_pts: Option<f64>,
    // Cold (<100 K) entry into strong sunlight (>=500 K) without salve
    pub cold_sun_entries: usize,
    pub median_s_to_500k: Option<f64>,
    pub median_s_to_grace_080: Option<f64>,
    pub median_s_to_grace_100: Option<f64>,
}

fn percentile(sorted: &[f64], p: f64) -> Option<f64> {
    if sorted.is_empty() {
        return None;
    }
    let idx = ((sorted.len() - 1) as f64 * p.clamp(0.0, 1.0)).round() as usize;
    Some(sorted[idx])
}

fn median(mut vals: Vec<f64>) -> Option<f64> {
    vals.retain(|v| v.is_finite());
    if vals.is_empty() {
        return None;
    }
    vals.sort_by(f64::total_cmp);
    let mid = vals.len() / 2;
    if vals.len() % 2 == 1 {
        Some(vals[mid])
    } else {
        Some(0.5 * (vals[mid - 1] + vals[mid]))
    }
}

/// Audits `SafetyCalibration` thermal and shell-injury predictions directly against recorded
/// `get_temperature` and `get_shell_status` polls across one or more `watch*.ndjson` logs.
/// When `ghostd_only` is true (when enabled), restricts the audit strictly to
/// records emitted by `ghostd` (`"src": "ghostd"`), excluding pre-`ghostd` and hand-flown segments.
pub fn audit_thermal_logs(
    paths: &[PathBuf],
    cal: &SafetyCalibration,
    ghostd_only: bool,
) -> Result<ThermalAuditReport> {
    let mut report = ThermalAuditReport {
        ghostd_only,
        model_tau_heat_s: cal.tau_heat_default_s,
        model_tau_cool_s: cal.tau_cool_default_s,
        model_grace_fill_s: cal.grace_fill_s,
        model_grace_drain_s: cal.grace_drain_s,
        model_salve_immune_s: cal.salve_immune_s,
        ..Default::default()
    };

    // Temperature rollout accumulators
    let mut heat_abs_err = 0.0;
    let mut heat_sq_err = 0.0;
    let mut heat_bias = 0.0;
    let mut heat_taus: Vec<f64> = Vec::new();
    let mut cool_abs_err = 0.0;
    let mut cool_sq_err = 0.0;
    let mut cool_bias = 0.0;
    let mut cool_taus: Vec<f64> = Vec::new();

    // Grace fill / drain samples (implied seconds for 0 -> 1 or 1 -> 0)
    let mut fill_s_samples: Vec<f64> = Vec::new();
    let mut drain_s_samples: Vec<f64> = Vec::new();

    // Salve immunity spans
    let mut salve_durations: Vec<f64> = Vec::new();
    let mut immune_start_s: Option<f64> = None;
    let mut immune_last_s: Option<f64> = None;

    // 4 injury temperature bands: <500 K, 500-600 K, 600-700 K, 700+ K
    let band_labels = ["<500 K (tail)", "500-600 K", "600-700 K", "700+ K"];
    let mut band_trig_s = [0.0_f64; 4];
    let mut band_actual_pts = [0.0_f64; 4];
    let mut band_pred_pts = [0.0_f64; 4];

    // Shade tail tracking
    let mut shade_tail_active: Option<f64> = None; // starting shell_points upon entering shade while triggered
    let mut shade_tail_pts: Vec<f64> = Vec::new();

    // Cold-to-sun tracking
    struct ColdSunRun {
        start_s: f64,
        crossed_500k: bool,
        crossed_080: bool,
        crossed_100: bool,
        used_salve: bool,
    }
    let mut cold_sun: Option<ColdSunRun> = None;
    let mut s_to_500k: Vec<f64> = Vec::new();
    let mut s_to_080: Vec<f64> = Vec::new();
    let mut s_to_100: Vec<f64> = Vec::new();

    // Last observed telemetry
    let mut last_temp: Option<(f64, f64, f64, f64)> = None; // (t_s, ext, int, overheat_at)
    let mut last_shell: Option<(f64, f64, f64, bool, bool)> = None; // (t_s, points, grace, triggered, immune)
    let mut stale_heat_triggered = false;
    let mut last_speed_mps: f64 = 0.0;
    let mut last_ship_id: Option<u64> = None;

    for path in paths {
        if !path.exists() {
            continue;
        }
        report.files_scanned += 1;
        stream_log_file(path, |line| {
            if ghostd_only && !line.contains("\"src\":\"ghostd\"") && !line.contains("\"src\": \"ghostd\"") {
                return;
            }
            let is_temp = line.contains("\"get_temperature\"");
            let is_shell = line.contains("\"get_shell_status\"");
            let is_ship = line.contains("\"get_ship_state\"");
            if !is_temp && !is_shell && !is_ship {
                return;
            }
            let Ok(rec) = serde_json::from_str::<Value>(line) else {
                return;
            };
            if ghostd_only && rec.get("src").and_then(Value::as_str) != Some("ghostd") {
                return;
            }
            let Some(ts_ms) = rec.get("ts_ms").and_then(Value::as_f64) else {
                return;
            };
            let t_s = ts_ms / 1000.0;
            let name = rec.get("name").and_then(Value::as_str).unwrap_or("");
            let res = rec.get("result").unwrap_or(&Value::Null);
            if !res.is_object() {
                return;
            }

            if name == "get_ship_state" {
                let sid = res
                    .get("ship_item_id")
                    .and_then(|v| v.as_u64().or_else(|| v.as_str()?.parse().ok()));
                if sid.is_some() && last_ship_id.is_some() && sid != last_ship_id {
                    // Ship swap or respawn resets continuity.
                    last_temp = None;
                    last_shell = None;
                    immune_start_s = None;
                    immune_last_s = None;
                    shade_tail_active = None;
                    cold_sun = None;
                }
                if sid.is_some() {
                    last_ship_id = sid;
                }
                if let Some(spd) = res.get("speed").and_then(Value::as_f64) {
                    last_speed_mps = spd;
                }
                return;
            }

            if name == "get_temperature" {
                let (Some(ext), Some(int_k)) = (
                    res.get("external").and_then(Value::as_f64),
                    res.get("internal").and_then(Value::as_f64),
                ) else {
                    return;
                };
                let overheat = res.get("overheat_at").and_then(Value::as_f64).unwrap_or(500.0);
                report.temp_records += 1;

                if let Some((t0, ext0, int0, _)) = last_temp {
                    let dt = t_s - t0;
                    if (0.5..=5.0).contains(&dt) {
                        // Steady external check (ignore sun<->shade crossings mid-interval).
                        if (ext - ext0).abs() <= 15.0 {
                            let offset = if last_speed_mps > 500.0 {
                                cal.leap_heat_offset_k
                            } else if last_speed_mps > 5.0 {
                                cal.sublight_heat_offset_k
                            } else {
                                cal.idle_heat_offset_k
                            };
                            let base = ext + offset;
                            if ext >= 300.0 && base - int0 >= 30.0 {
                                let pred = base + (int0 - base) * (-dt / cal.tau_heat_default_s).exp();
                                let err = pred - int_k;
                                report.heating_samples += 1;
                                heat_abs_err += err.abs();
                                heat_sq_err += err * err;
                                heat_bias += err;
                                let num = base - int_k;
                                let den = base - int0;
                                if num > 5.0 && den > num + 0.5 {
                                    let tau = -dt / (num / den).ln();
                                    if (10.0..=180.0).contains(&tau) {
                                        heat_taus.push(tau);
                                    }
                                }
                            } else if ext < 50.0 && int0 - base >= 30.0 {
                                let pred = base + (int0 - base) * (-dt / cal.tau_cool_default_s).exp();
                                let err = pred - int_k;
                                report.cooling_samples += 1;
                                cool_abs_err += err.abs();
                                cool_sq_err += err * err;
                                cool_bias += err;
                                let num = int_k - base;
                                let den = int0 - base;
                                if num > 5.0 && den > num + 0.5 {
                                    let tau = -dt / (num / den).ln();
                                    if (10.0..=180.0).contains(&tau) {
                                        cool_taus.push(tau);
                                    }
                                }
                            }
                        }

                        // Detect truly cold (<100 K) ship entering strong sun (>=500 K) with clean grace.
                        let clean_shell = last_shell.is_none_or(|(_, _, g, trig, imm)| !trig && !imm && g < 0.05);
                        if ext0 < 100.0 && ext >= 500.0 && int0 < 100.0 && clean_shell {
                            cold_sun = Some(ColdSunRun {
                                start_s: t_s,
                                crossed_500k: false,
                                crossed_080: false,
                                crossed_100: false,
                                used_salve: false,
                            });
                            report.cold_sun_entries += 1;
                        }
                        if let Some(ref mut run) = cold_sun {
                            if ext < 300.0 || t_s - run.start_s > 600.0 {
                                cold_sun = None;
                            } else if !run.crossed_500k && int_k >= overheat {
                                run.crossed_500k = true;
                                if !run.used_salve {
                                    s_to_500k.push(t_s - run.start_s);
                                }
                            }
                        }
                    } else {
                        cold_sun = None;
                    }
                }
                last_temp = Some((t_s, ext, int_k, overheat));
                return;
            }

            if name == "get_shell_status" {
                let Some(points) = res
                    .get("shell_points")
                    .or_else(|| res.get("points"))
                    .and_then(Value::as_f64)
                else {
                    return;
                };
                report.shell_records += 1;
                let mut grace = 0.0;
                let mut armed = true;
                let mut raw_triggered = false;
                let mut immune = false;
                if let Some(effects) = res.get("effects").and_then(Value::as_array) {
                    for eff in effects {
                        let k = eff
                            .get("key")
                            .or_else(|| eff.get("kind"))
                            .and_then(Value::as_str)
                            .unwrap_or("");
                        let n = eff.get("name").and_then(Value::as_str).unwrap_or("");
                        if k == "heat"
                            || n.eq_ignore_ascii_case("Heat")
                            || n.eq_ignore_ascii_case("Thermal Overload")
                        {
                            grace = eff.get("grace").and_then(Value::as_f64).unwrap_or(0.0);
                            armed = eff.get("armed").and_then(Value::as_bool).unwrap_or(true);
                            raw_triggered = eff.get("triggered").and_then(Value::as_bool).unwrap_or(false);
                            immune = eff.get("immune").and_then(Value::as_bool).unwrap_or(false);
                        }
                    }
                }
                // Work around EVE Frontier client bug: after a heat Shell Expired death, respawn
                // leaves heat.triggered=true while armed=false and grace=0.0 until a new grace=1.0
                // trigger + drain cycle clears it.
                if !raw_triggered {
                    stale_heat_triggered = false;
                } else if !armed && grace <= 0.001 {
                    stale_heat_triggered = true;
                } else if grace >= 0.99 {
                    stale_heat_triggered = false;
                }
                let triggered = raw_triggered && armed && grace > 0.001 && !stale_heat_triggered;

                // Track salve immunity spans.
                if immune {
                    if immune_start_s.is_none() {
                        immune_start_s = Some(t_s);
                    }
                    immune_last_s = Some(t_s);
                    if let Some(ref mut run) = cold_sun {
                        run.used_salve = true;
                    }
                } else if let (Some(start), Some(end)) = (immune_start_s.take(), immune_last_s.take()) {
                    let dur = end - start;
                    if (5.0..=120.0).contains(&dur) {
                        salve_durations.push(dur);
                    }
                }

                // Track cold-to-sun grace milestones.
                if let Some(ref mut run) = cold_sun
                    && !run.used_salve
                {
                    if !run.crossed_080 && grace >= 0.80 {
                        run.crossed_080 = true;
                        s_to_080.push(t_s - run.start_s);
                    }
                    if !run.crossed_100 && (grace >= 0.999 || triggered) {
                        run.crossed_100 = true;
                        s_to_100.push(t_s - run.start_s);
                    }
                }

                // Track shade tail episodes (in shade while triggered).
                let cur_temp = last_temp.filter(|(ts, _, _, _)| (t_s - ts).abs() <= 5.0);
                if let Some((_, ext, int_k, overheat)) = cur_temp {
                    if ext < 50.0 && triggered {
                        if shade_tail_active.is_none() {
                            shade_tail_active = Some(points);
                        }
                    } else if let Some(start_pts) = shade_tail_active.take() {
                        let gained = (points - start_pts).max(0.0);
                        if !triggered && gained <= 30.0 {
                            shade_tail_pts.push(gained);
                        }
                    }

                    if let Some((t0, pts0, g0, trig0, imm0)) = last_shell {
                        let dt = t_s - t0;
                        if (0.5..=5.0).contains(&dt) && points >= pts0 {
                            let d_pts = points - pts0;
                            // Grace fill/drain rate measurement when strictly interior (0.05..0.95) and not immune.
                            if !immune && !imm0 {
                                let dg = grace - g0;
                                if int_k > overheat + 5.0 && g0 >= 0.05 && grace <= 0.95 && dg > 0.001 {
                                    let implied = dt / dg;
                                    if (20.0..=200.0).contains(&implied) {
                                        fill_s_samples.push(implied);
                                    }
                                } else if int_k < overheat - 5.0 && g0 <= 0.95 && grace >= 0.05 && dg < -0.001 {
                                    let implied = dt / (-dg);
                                    if (15.0..=150.0).contains(&implied) {
                                        drain_s_samples.push(implied);
                                    }
                                }
                            }
                            // Triggered shell injury rate by internal temperature band.
                            if triggered && trig0 && !immune && !imm0 && d_pts <= 5.0 {
                                let idx = if int_k < 500.0 {
                                    0
                                } else if int_k < 600.0 {
                                    1
                                } else if int_k < 700.0 {
                                    2
                                } else {
                                    3
                                };
                                let pred = cal.injury_rate_pts_per_s(int_k, overheat) * dt;
                                band_trig_s[idx] += dt;
                                band_actual_pts[idx] += d_pts;
                                band_pred_pts[idx] += pred;
                                report.total_triggered_s += dt;
                                report.total_actual_injuries += d_pts;
                                report.total_predicted_injuries += pred;
                            }
                        }
                    }
                }
                last_shell = Some((t_s, points, grace, triggered, immune));
            }
        })
        .with_context(|| format!("thermal audit {}", path.display()))?;
    }

    if report.heating_samples > 0 {
        let n = report.heating_samples as f64;
        report.heating_mae_k = heat_abs_err / n;
        report.heating_rmse_k = (heat_sq_err / n).sqrt();
        report.heating_bias_k = heat_bias / n;
    }
    report.empirical_tau_heat_median_s = median(heat_taus);

    if report.cooling_samples > 0 {
        let n = report.cooling_samples as f64;
        report.cooling_mae_k = cool_abs_err / n;
        report.cooling_rmse_k = (cool_sq_err / n).sqrt();
        report.cooling_bias_k = cool_bias / n;
    }
    report.empirical_tau_cool_median_s = median(cool_taus);

    report.grace_fill_samples = fill_s_samples.len();
    report.empirical_grace_fill_median_s = median(fill_s_samples);
    report.grace_drain_samples = drain_s_samples.len();
    report.empirical_grace_drain_median_s = median(drain_s_samples);

    salve_durations.sort_by(f64::total_cmp);
    report.salve_spans = salve_durations.len();
    report.salve_immune_median_s = percentile(&salve_durations, 0.50);
    report.salve_immune_p10_s = percentile(&salve_durations, 0.10);
    report.salve_immune_min_s = salve_durations.first().copied();
    report.salve_immune_max_s = salve_durations.last().copied();

    for i in 0..4 {
        let emp_spt = if band_actual_pts[i] > 0.0 {
            Some(band_trig_s[i] / band_actual_pts[i])
        } else {
            None
        };
        let mod_spt = if band_pred_pts[i] > 0.0 {
            Some(band_trig_s[i] / band_pred_pts[i])
        } else {
            None
        };
        report.injury_bands.push(InjuryBandStats {
            band: band_labels[i].to_owned(),
            triggered_s: band_trig_s[i],
            actual_pts: band_actual_pts[i],
            predicted_pts: band_pred_pts[i],
            empirical_s_per_pt: emp_spt,
            model_s_per_pt: mod_spt,
        });
    }

    report.shade_tail_episodes = shade_tail_pts.len();
    report.shade_tail_max_pts = shade_tail_pts.iter().copied().reduce(f64::max);
    report.shade_tail_median_pts = median(shade_tail_pts);

    report.median_s_to_500k = median(s_to_500k);
    report.median_s_to_grace_080 = median(s_to_080);
    report.median_s_to_grace_100 = median(s_to_100);

    Ok(report)
}

/// Discovers rotated `watch*.ndjson*` files in a directory, sorted oldest-first.
pub fn discover_watch_logs(dir: &Path) -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            name.starts_with("watch") && (name.ends_with(".ndjson") || name.ends_with(".ndjson.zst"))
        })
        .collect();
    files.sort_by(|a, b| {
        let an = a.file_name().and_then(|s| s.to_str()).unwrap_or("");
        let bn = b.file_name().and_then(|s| s.to_str()).unwrap_or("");
        // Put live log last (newest) and rotated archives in lexicographical (chronological) order.
        let a_live = an == "watch.ndjson";
        let b_live = bn == "watch.ndjson";
        a_live.cmp(&b_live).then_with(|| an.cmp(bn))
    });
    files
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn same_build_replay_produces_zero_diffs_and_detects_loosening_vs_tightening() {
        let cal = SafetyCalibration::default();
        let shade_state = WorldState {
            external_k: 2.7,
            internal_k: 10.0,
            cap_mj: 257.0,
            cap_max_mj: 257.0,
            ..Default::default()
        };
        let env = RiskEnvelope::default();
        let recorded_chain = chain(&shade_state, &env, &cal);

        // A sunlit state with high grace that opens the safety chain.
        let hot_state = WorldState {
            external_k: 680.0,
            internal_k: 650.0,
            heat_grace: 0.90,
            cap_mj: 257.0,
            cap_max_mj: 257.0,
            thermal_salves: 0,
            ..Default::default()
        };
        let recorded_hot = chain(&hot_state, &env, &cal);
        assert!(matches!(recorded_hot, ChainState::Open { .. }));

        let action = ProposedAction::PreemptibleStep { target_pos: None };
        let recorded_gate = evaluate_safety_filter(&shade_state, &action, &cal);

        let path = std::env::temp_dir().join(format!("ghost_replay_test_{}.ndjson", std::process::id()));
        let lines = [
            json!({"ts_ms": 1000, "kind": "decision", "name": "psf_calibration", "payload": cal}),
            json!({
                "ts_ms": 1100,
                "kind": "decision",
                "name": "psf_snapshot",
                "payload": DecisionSnapshot {
                    ts_ms: Some(1100),
                    trigger: "chain_change".into(),
                    step_index: Some(0),
                    kind: SnapshotKind::Chain {
                        state: shade_state.clone(),
                        envelope: env,
                        recorded: recorded_chain,
                    },
                },
            }),
            json!({
                "ts_ms": 1200,
                "kind": "decision",
                "name": "psf_snapshot",
                "payload": DecisionSnapshot {
                    ts_ms: Some(1200),
                    trigger: "chain_change".into(),
                    step_index: Some(0),
                    kind: SnapshotKind::Chain {
                        state: hot_state.clone(),
                        envelope: env,
                        recorded: recorded_hot,
                    },
                },
            }),
            json!({
                "ts_ms": 1300,
                "kind": "decision",
                "name": "psf_snapshot",
                "payload": DecisionSnapshot {
                    ts_ms: Some(1300),
                    trigger: "gate_check".into(),
                    step_index: Some(0),
                    kind: SnapshotKind::Gate {
                        command: "fly_to".into(),
                        state: shade_state,
                        action,
                        recorded: recorded_gate,
                    },
                },
            }),
        ];
        let body: String = lines.iter().map(|v| format!("{v}\n")).collect();
        std::fs::write(&path, body).unwrap();

        // Same calibration -> zero diffs!
        let same = replay_log_files(std::slice::from_ref(&path), None).unwrap();
        assert_eq!(same.total_snapshots, 3);
        assert_eq!(same.exact, 3);
        assert_eq!(same.loosening, 0);
        assert_eq!(same.tightening, 0);
        assert!(same.flips.is_empty());

        // Synthetic flip check: fake a recorded Open on cold shade -> replaying gives Closed (Loosening).
        let fake_open_snap = DecisionSnapshot {
            ts_ms: Some(2000),
            trigger: "test".into(),
            step_index: Some(1),
            kind: SnapshotKind::Chain {
                state: WorldState {
                    external_k: 2.7,
                    internal_k: 10.0,
                    cap_mj: 257.0,
                    cap_max_mj: 257.0,
                    ..Default::default()
                },
                envelope: env,
                recorded: ChainState::Open {
                    contact: SafetyContact::Heat,
                    plan: None,
                    reason: "old conservative rule".into(),
                },
            },
        };
        let (class, flip) = replay_snapshot(&fake_open_snap, &cal);
        assert_eq!(class, FlipClass::Loosening);
        assert_eq!(flip.unwrap().flip_class, FlipClass::Loosening);

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn thermal_audit_measures_tau_grace_salves_and_injuries() {
        let cal = SafetyCalibration::default();
        let path = std::env::temp_dir().join(format!("ghost_thermal_audit_{}.ndjson", std::process::id()));
        let mut lines = Vec::new();
        // Simulate 20 s of heating from 20 K in 680 K sun with tau=45 s, idle_offset=7 K.
        let mut t_int = 20.0;
        let base = 687.0;
        for sec in 0..20 {
            let ts_ms = (1_000 + sec) * 1_000;
            lines.push(json!({
                "ts_ms": ts_ms,
                "src": "ghostd",
                "kind": "poll",
                "name": "get_temperature",
                "result": {"external": 680.0, "internal": t_int, "overheat_at": 500.0}
            }));
            t_int = base + (t_int - base) * (-1.0_f64 / 45.0).exp();
        }
        // Simulate 10 s of steady-state triggered heat at 607 K (ext 600 + idle 7) adding 1.5 shell pts.
        for sec in 0..10 {
            let ts_ms = (2_000 + sec) * 1_000;
            lines.push(json!({
                "ts_ms": ts_ms,
                "src": "ghostd",
                "kind": "poll",
                "name": "get_temperature",
                "result": {"external": 600.0, "internal": 607.0, "overheat_at": 500.0}
            }));
            lines.push(json!({
                "ts_ms": ts_ms,
                "src": "ghostd",
                "kind": "poll",
                "name": "get_shell_status",
                "result": {
                    "shell_points": 10.0 + (sec as f64) * 0.15,
                    "effects": [{"key": "heat", "name": "Heat", "grace": 1.0, "triggered": true, "immune": false}]
                }
            }));
        }
        for sec in 0..30 {
            let ts_ms = (3_000 + sec) * 1_000;
            let immune = sec < 28;
            lines.push(json!({
                "ts_ms": ts_ms,
                "src": "ghostd",
                "kind": "poll",
                "name": "get_shell_status",
                "result": {
                    "shell_points": 12.0,
                    "effects": [{"key": "heat", "name": "Heat", "grace": 0.2, "triggered": false, "immune": immune}]
                }
            }));
        }
        let body: String = lines.iter().map(|v| format!("{v}\n")).collect();
        std::fs::write(&path, body).unwrap();

        let rep = audit_thermal_logs(std::slice::from_ref(&path), &cal, true).unwrap();
        std::fs::remove_file(&path).ok();
        assert!(rep.heating_samples >= 15, "samples={}", rep.heating_samples);
        assert!(rep.heating_mae_k < 0.05, "mae={}", rep.heating_mae_k);
        assert!((rep.empirical_tau_heat_median_s.unwrap() - 45.0).abs() < 0.5);
        assert_eq!(rep.salve_spans, 1);
        assert!((rep.salve_immune_median_s.unwrap() - 27.0).abs() <= 1.1);
        assert!(rep.total_triggered_s >= 8.0);
        assert!(rep.total_actual_injuries > 1.0);
    }
}

//! Generic uncertainty-band duel policy (`ghost.duel_policy.v1`) and in-fight Bayesian Cutting
//! Laser lens posterior updater.
//!
//! Public and pilot-agnostic: all pilot-specific policies live in a local JSON file passed via
//! `--duel-policy PATH` (or `duel_policy_path` in local `overlay.toml`). Fight-back is strictly
//! opt-in (`fight_back = false` by default) and fails closed to escape whenever the policy gate,
//! live lens posterior, weapon availability, or hull safety threshold does not pass.

use crate::daemon::parse_combat_game_message;
use crate::guard::LASER_KILL_RANGE_M;
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use std::path::Path;

/// Required schema identifier for local duel policy JSON files.
pub const DUEL_POLICY_SCHEMA: &str = "ghost.duel_policy.v1";

/// Default minimum hull fraction below which fight-back retreats to escape.
pub const DEFAULT_RETREAT_HP_FRAC: f64 = 0.35;

/// Default log-normal build/resistance ratio spread matching `lenses.json`.
pub const DEFAULT_LENS_RATIO_SPREAD: f64 = 0.30;

/// Stale combat-hit horizon (seconds) after which an attacker's in-fight hit history expires.
pub const IN_FIGHT_HIT_WINDOW_S: f64 = 90.0;

/// Cutting Laser mining lens tiers (ordered weakest to strongest thermal damage).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum CuttingLens {
    #[default]
    MLens,
    Radiantium,
    Luminalis,
    Gravionite,
    Eclipsite,
}

impl CuttingLens {
    pub const ALL: [Self; 5] = [
        Self::MLens,
        Self::Radiantium,
        Self::Luminalis,
        Self::Gravionite,
        Self::Eclipsite,
    ];

    pub fn index(self) -> usize {
        match self {
            Self::MLens => 0,
            Self::Radiantium => 1,
            Self::Luminalis => 2,
            Self::Gravionite => 3,
            Self::Eclipsite => 4,
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "m" | "m-lens" | "mlens" => Some(Self::MLens),
            "radiantium" | "rad" => Some(Self::Radiantium),
            "luminalis" | "lum" => Some(Self::Luminalis),
            "gravionite" | "grav" => Some(Self::Gravionite),
            "eclipsite" | "ecl" => Some(Self::Eclipsite),
            _ => None,
        }
    }

    /// Lowercase schema key used in `ghost.duel_policy.v1`.
    pub fn key(self) -> &'static str {
        match self {
            Self::MLens => "m-lens",
            Self::Radiantium => "radiantium",
            Self::Luminalis => "luminalis",
            Self::Gravionite => "gravionite",
            Self::Eclipsite => "eclipsite",
        }
    }

    /// Display label matching game item names.
    pub fn label(self) -> &'static str {
        match self {
            Self::MLens => "M-Lens",
            Self::Radiantium => "Radiantium",
            Self::Luminalis => "Luminalis",
            Self::Gravionite => "Gravionite",
            Self::Eclipsite => "Eclipsite",
        }
    }

    /// Default thermal damage ratio relative to M-Lens (95.0 -> 168 / 198 / 228 / 263).
    pub fn default_damage_ratio(self) -> f64 {
        match self {
            Self::MLens => 1.0,
            Self::Radiantium => 168.0 / 95.0,
            Self::Luminalis => 198.0 / 95.0,
            Self::Gravionite => 228.0 / 95.0,
            Self::Eclipsite => 263.0 / 95.0,
        }
    }
}

/// Normalized 5-element probability distribution over `CuttingLens::ALL`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LensDistribution {
    pub probs: [f64; 5],
}

/// A pilot nobody knows. That one in twenty carries more than the standard lens is an assumption.
impl Default for LensDistribution {
    fn default() -> Self {
        Self::normalized([0.95, 0.01, 0.01, 0.01, 0.02])
    }
}

impl LensDistribution {
    pub fn normalized(mut probs: [f64; 5]) -> Self {
        let mut sum = 0.0;
        for v in &mut probs {
            if !v.is_finite() || *v < 0.0 {
                *v = 0.0;
            }
            sum += *v;
        }
        if sum <= 0.0 {
            return Self {
                probs: [1.0, 0.0, 0.0, 0.0, 0.0],
            };
        }
        for v in &mut probs {
            *v /= sum;
        }
        Self { probs }
    }

    pub fn from_map(map: &BTreeMap<String, f64>) -> Option<Self> {
        let mut probs = [0.0; 5];
        let mut any = false;
        for (k, &v) in map {
            if let Some(lens) = CuttingLens::parse(k)
                && v.is_finite()
                && v >= 0.0
            {
                probs[lens.index()] = v;
                any = true;
            }
        }
        any.then(|| Self::normalized(probs))
    }

    pub fn to_map(self) -> BTreeMap<String, f64> {
        let mut out = BTreeMap::new();
        for (i, lens) in CuttingLens::ALL.iter().enumerate() {
            out.insert(lens.key().to_owned(), self.probs[i]);
        }
        out
    }

    pub fn prob(self, lens: CuttingLens) -> f64 {
        self.probs[lens.index()]
    }

    pub fn p_upgraded(self) -> f64 {
        (1.0 - self.probs[0]).clamp(0.0, 1.0)
    }

    pub fn most_likely(self) -> (CuttingLens, f64) {
        let mut best_i = 0usize;
        for i in 1..5 {
            if self.probs[i] > self.probs[best_i] {
                best_i = i;
            }
        }
        (CuttingLens::ALL[best_i], self.probs[best_i])
    }
}

/// Uncertainty-band fight-back gate thresholds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DuelGate {
    #[serde(default = "default_min_p10_win")]
    pub min_p10_win: f64,
    #[serde(default = "default_max_p90_lose")]
    pub max_p90_lose: f64,
}

fn default_min_p10_win() -> f64 {
    0.90
}

fn default_max_p90_lose() -> f64 {
    0.05
}

impl Default for DuelGate {
    fn default() -> Self {
        Self {
            min_p10_win: default_min_p10_win(),
            max_p90_lose: default_max_p90_lose(),
        }
    }
}

/// Likelihood parameters and population prior for Bayesian in-fight Cutting Laser lens updates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LensModelConfig {
    #[serde(default = "default_ref_hit")]
    pub m_lens_reference_hit: f64,
    #[serde(default = "default_ratio_spread")]
    pub ratio_spread: f64,
    #[serde(default)]
    pub lens_dps_ratio: BTreeMap<String, f64>,
    #[serde(default)]
    pub prior: BTreeMap<String, f64>,
}

fn default_ref_hit() -> f64 {
    24.5
}

fn default_ratio_spread() -> f64 {
    DEFAULT_LENS_RATIO_SPREAD
}

impl Default for LensModelConfig {
    fn default() -> Self {
        let mut ratios = BTreeMap::new();
        for lens in CuttingLens::ALL {
            ratios.insert(lens.key().to_owned(), lens.default_damage_ratio());
        }
        Self {
            m_lens_reference_hit: default_ref_hit(),
            ratio_spread: default_ratio_spread(),
            lens_dps_ratio: ratios,
            prior: LensDistribution::default().to_map(),
        }
    }
}

impl LensModelConfig {
    pub fn ratio_array(&self) -> [f64; 5] {
        let mut out = [
            CuttingLens::MLens.default_damage_ratio(),
            CuttingLens::Radiantium.default_damage_ratio(),
            CuttingLens::Luminalis.default_damage_ratio(),
            CuttingLens::Gravionite.default_damage_ratio(),
            CuttingLens::Eclipsite.default_damage_ratio(),
        ];
        for (k, &v) in &self.lens_dps_ratio {
            if let Some(lens) = CuttingLens::parse(k)
                && v.is_finite()
                && v > 0.0
            {
                out[lens.index()] = v;
            }
        }
        out
    }

    pub fn population_prior(&self) -> LensDistribution {
        LensDistribution::from_map(&self.prior).unwrap_or_default()
    }
}

/// Conditional fight outcome bands given one Cutting Laser lens tier.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LensGateOutcome {
    pub win_p10: f64,
    pub lose_p90: f64,
    pub gate_pass: bool,
}

/// Range-band tactical recommendation in a pilot's duel policy.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RangePolicyEntry {
    pub max_range_m: f64,
    pub action: String,
    #[serde(default)]
    pub win_p10: f64,
    #[serde(default)]
    pub lose_p90: f64,
}

/// Precomputed uncertainty-band duel policy for one opponent (or `default_unknown`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PilotDuelPolicy {
    pub verdict: String,
    pub gate_pass: bool,
    #[serde(default)]
    pub win_p10: f64,
    #[serde(default)]
    pub win_p50: f64,
    #[serde(default)]
    pub win_p90: f64,
    #[serde(default)]
    pub drive_p10: f64,
    #[serde(default)]
    pub drive_p50: f64,
    #[serde(default)]
    pub drive_p90: f64,
    #[serde(default)]
    pub lose_p90: f64,
    #[serde(default)]
    pub lens_prior: BTreeMap<String, f64>,
    #[serde(default)]
    pub by_lens: BTreeMap<String, LensGateOutcome>,
    #[serde(default)]
    pub recommended_fight_min_m: Option<f64>,
    #[serde(default)]
    pub recommended_fight_max_m: Option<f64>,
    #[serde(default = "default_retreat_hp_frac")]
    pub retreat_hp_frac: f64,
    #[serde(default)]
    pub range_policy: Vec<RangePolicyEntry>,
}

fn default_retreat_hp_frac() -> f64 {
    DEFAULT_RETREAT_HP_FRAC
}

impl Default for PilotDuelPolicy {
    fn default() -> Self {
        Self {
            verdict: "escape".to_owned(),
            gate_pass: false,
            win_p10: 0.0,
            win_p50: 0.0,
            win_p90: 0.0,
            drive_p10: 0.0,
            drive_p50: 0.0,
            drive_p90: 0.0,
            lose_p90: 1.0,
            lens_prior: BTreeMap::new(),
            by_lens: BTreeMap::new(),
            recommended_fight_min_m: None,
            recommended_fight_max_m: None,
            retreat_hp_frac: default_retreat_hp_frac(),
            range_policy: Vec::new(),
        }
    }
}

impl PilotDuelPolicy {
    /// Looks up conditional outcome for a lens tier, matching either lowercase (`"m-lens"`) or
    /// display-case (`"M-Lens"`) keys.
    pub fn outcome_for_lens(&self, lens: CuttingLens) -> Option<&LensGateOutcome> {
        self.by_lens
            .get(lens.key())
            .or_else(|| self.by_lens.get(lens.label()))
            .or_else(|| {
                self.by_lens
                    .iter()
                    .find(|(k, _)| CuttingLens::parse(k) == Some(lens))
                    .map(|(_, v)| v)
            })
    }
}

/// Top-level `ghost.duel_policy.v1` JSON policy loaded by `gmind daemon run` and `gmind replay --wire`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DuelPolicy {
    pub schema: String,
    #[serde(default)]
    pub generated_utc: Option<String>,
    /// Until when its verdicts hold, as `unix:SECONDS`. They stop holding once a pilot boards another ship.
    #[serde(default)]
    pub valid_until_utc: Option<String>,
    #[serde(default)]
    pub us_pilot: Option<String>,
    #[serde(default)]
    pub us_hull_hp: f64,
    #[serde(default)]
    pub us_weapon_range_m: f64,
    #[serde(default)]
    pub us_leap_speed_mps: f64,
    #[serde(default)]
    pub gate: DuelGate,
    #[serde(default)]
    pub lens_model: LensModelConfig,
    #[serde(default)]
    pub default_unknown: PilotDuelPolicy,
    #[serde(default)]
    pub pilots: BTreeMap<String, PilotDuelPolicy>,
}

impl DuelPolicy {
    /// Loads and validates a `ghost.duel_policy.v1` JSON file from disk.
    pub fn load(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("reading duel policy {}", path.display()))?;
        Self::from_json_str(&raw)
            .with_context(|| format!("parsing duel policy {}", path.display()))
    }

    /// Parses and validates a `ghost.duel_policy.v1` JSON string.
    pub fn from_json_str(raw: &str) -> Result<Self> {
        let policy: Self = serde_json::from_str(raw)?;
        if policy.schema != DUEL_POLICY_SCHEMA {
            bail!(
                "unsupported duel policy schema {:?} (expected {DUEL_POLICY_SCHEMA:?})",
                policy.schema
            );
        }
        Ok(policy)
    }

    /// Why nobody may be fought by this policy at `now_ms`, if it is past its end or names none.
    fn expired(&self, now_ms: u64) -> Option<String> {
        let until = self.valid_until_utc.as_deref().unwrap_or_default();
        match until.strip_prefix("unix:").and_then(|s| s.parse::<u64>().ok()) {
            Some(until_s) if now_ms / 1_000 < until_s => None,
            Some(until_s) => {
                Some(format!("the duel policy expired {} min ago", (now_ms / 1_000 - until_s) / 60))
            }
            None => Some("the duel policy does not say until when it holds (valid_until_utc)".into()),
        }
    }

    /// Resolves `(pilot_policy, matched_name)`, falling back to `default_unknown`. Two pilots may have names that
    /// differ only by case, so the name as it is goes before one that matches case-insensitively.
    pub fn policy_for(&self, pilot_name: Option<&str>) -> (&PilotDuelPolicy, Option<&str>) {
        if let Some(raw) = pilot_name {
            let norm = normalize_attacker_name(raw);
            let matches = |k: &str| normalize_attacker_name(k).eq_ignore_ascii_case(&norm);
            let named = self.pilots.get_key_value(&norm);
            if !norm.is_empty()
                && !is_unknown_attacker_label(&norm)
                && let Some((k, v)) = named.or_else(|| self.pilots.iter().find(|(k, _)| matches(k)))
            {
                return (v, Some(k.as_str()));
            }
        }
        (&self.default_unknown, None)
    }

    /// Returns the lens prior for a pilot policy, falling back to `lens_model.prior`.
    pub fn lens_prior_for(&self, pilot: &PilotDuelPolicy) -> LensDistribution {
        LensDistribution::from_map(&pilot.lens_prior)
            .unwrap_or_else(|| self.lens_model.population_prior())
    }
}

/// Result of updating a lens prior from incoming Cutting Laser hits.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LensHitUpdate {
    pub updated: bool,
    /// `"prior"` (0 qualifying hits), `"marginal-early"` (1..5 hits), or `"ramp-fit"` (>=6 hits).
    pub mode: String,
    pub hits_used: usize,
    pub fitted_base_hit: Option<f64>,
    pub prior: LensDistribution,
    pub likelihood: LensDistribution,
    pub posterior: LensDistribution,
    pub best_lens: CuttingLens,
    pub best_prob: f64,
}

/// Fits a Cutting Laser's damage per hit at the start of its ramp from incoming `(timestamp_s, damage)`
/// hits: keeps hits with `damage >= 20`, requires at least 6, and fits
/// `hit = base * (1 + 1.3 * min((t + lead) / 16, 1))` over `lead in 0.0, 0.5, ..., 20.0`.
///
/// Damage per second would mislead: crafting also sets how often a laser hits, and messages may arrive
/// late and in bunches.
pub fn fit_laser_base_hit(hits: &[(f64, f64)]) -> Option<f64> {
    let t0 = hits.first()?.0;
    let pts: Vec<(f64, f64)> = hits
        .iter()
        .filter(|(_, d)| *d >= 20.0)
        .map(|(t, d)| ((*t - t0).max(0.0), *d))
        .collect();
    if pts.len() < 6 {
        return None;
    }

    let mut best_sse = f64::INFINITY;
    let mut best_base = 0.0;
    for step in 0..=40 {
        let lead = (step as f64) * 0.5;
        let mut num = 0.0;
        let mut den = 0.0;
        for &(t, d) in &pts {
            let f = 1.0 + 1.3 * ((t + lead) / 16.0).min(1.0);
            num += d * f;
            den += f * f;
        }
        if den <= 0.0 {
            continue;
        }
        let base = num / den;
        let mut sse = 0.0;
        for &(t, d) in &pts {
            let f = 1.0 + 1.3 * ((t + lead) / 16.0).min(1.0);
            let err = d - base * f;
            sse += err * err;
        }
        if sse < best_sse {
            best_sse = sse;
            best_base = base;
        }
    }
    (best_base > 0.0).then_some(best_base)
}

/// Exact Bayesian in-fight Cutting Laser lens posterior update from hit 1 onward:
/// - 0 qualifying hits (`< 20` dmg): keeps `prior` unchanged (`mode = "prior"`).
/// - 1..=5 qualifying hits (`mode = "marginal-early"`): hierarchical log-normal marginal
///   likelihood over unknown ramp lead time `lead in [0, 16] s` (70% fresh 0..=2 s, 30% uniform
///   0..=16 s) and per-fight build/resistance offset `b ~ N(0, spread^2)`.
/// - 6+ qualifying hits (`mode = "ramp-fit"`): log-normal likelihood of [`fit_laser_base_hit`].
pub fn update_lens_from_hits(
    model: &LensModelConfig,
    prior: LensDistribution,
    hits: &[(f64, f64)],
) -> LensHitUpdate {
    let Some(t0) = hits.first().map(|(t, _)| *t) else {
        let (best_lens, best_prob) = prior.most_likely();
        return LensHitUpdate {
            updated: false,
            mode: "prior".to_owned(),
            hits_used: 0,
            fitted_base_hit: None,
            prior,
            likelihood: LensDistribution::normalized([1.0; 5]),
            posterior: prior,
            best_lens,
            best_prob,
        };
    };
    let pts: Vec<(f64, f64)> = hits
        .iter()
        .filter(|(_, d)| *d >= 20.0)
        .map(|(t, d)| ((*t - t0).max(0.0), *d))
        .collect();
    let hits_used = pts.len();
    if hits_used == 0 {
        let (best_lens, best_prob) = prior.most_likely();
        return LensHitUpdate {
            updated: false,
            mode: "prior".to_owned(),
            hits_used: 0,
            fitted_base_hit: None,
            prior,
            likelihood: LensDistribution::normalized([1.0; 5]),
            posterior: prior,
            best_lens,
            best_prob,
        };
    }

    let spread = model.ratio_spread.max(0.05);
    let ratios = model.ratio_array();

    if let Some(base_hit) = fit_laser_base_hit(hits) {
        let mut liks = [0.0; 5];
        let mut post = [0.0; 5];
        for (i, (lik_slot, post_slot)) in liks.iter_mut().zip(post.iter_mut()).enumerate() {
            let expected = (model.m_lens_reference_hit * ratios[i]).max(1e-6);
            let z = (base_hit / expected).ln() / spread;
            let lik = (-0.5 * z * z).exp();
            *lik_slot = lik;
            *post_slot = prior.probs[i] * lik;
        }
        let likelihood = LensDistribution::normalized(liks);
        let posterior = LensDistribution::normalized(post);
        let (best_lens, best_prob) = posterior.most_likely();
        return LensHitUpdate {
            updated: true,
            mode: "ramp-fit".to_owned(),
            hits_used,
            fitted_base_hit: Some(base_hit),
            prior,
            likelihood,
            posterior,
            best_lens,
            best_prob,
        };
    }

    const SIGMA_NOISE: f64 = 0.08;
    let v_noise = SIGMA_NOISE * SIGMA_NOISE;
    let v_bar = spread * spread + v_noise / (hits_used as f64);
    let ref_hit = model.m_lens_reference_hit.max(1.0);
    let mut liks = [0.0; 5];
    let mut post = [0.0; 5];
    for (i, (lik_slot, post_slot)) in liks.iter_mut().zip(post.iter_mut()).enumerate() {
        let base_l = (ref_hit * ratios[i]).max(1.0);
        let mut marg_lik = 0.0;
        for step in 0..=32 {
            let lead = (step as f64) * 0.5;
            let w_lead = (if step <= 4 { 0.70 / 5.0 } else { 0.0 }) + (0.30 / 33.0);
            let mut r_sum = 0.0;
            for &(t, d) in &pts {
                let f = 1.0 + 1.3 * ((t + lead) / 16.0).min(1.0);
                let expected_hit = (base_l * f).max(1.0);
                r_sum += (d / expected_hit).ln();
            }
            let r_bar = r_sum / (hits_used as f64);
            let mut ss_within = 0.0;
            for &(t, d) in &pts {
                let f = 1.0 + 1.3 * ((t + lead) / 16.0).min(1.0);
                let expected_hit = (base_l * f).max(1.0);
                let dr = (d / expected_hit).ln() - r_bar;
                ss_within += dr * dr;
            }
            let log_lik = -0.5 * (r_bar * r_bar / v_bar + ss_within / v_noise);
            marg_lik += w_lead * log_lik.exp();
        }
        *lik_slot = marg_lik;
        *post_slot = prior.probs[i] * marg_lik;
    }
    let likelihood = LensDistribution::normalized(liks);
    let posterior = LensDistribution::normalized(post);
    let (best_lens, best_prob) = posterior.most_likely();
    LensHitUpdate {
        updated: true,
        mode: "marginal-early".to_owned(),
        hits_used,
        fitted_base_hit: None,
        prior,
        likelihood,
        posterior,
        best_lens,
        best_prob,
    }
}

/// Tactical duel decision returned by `evaluate_duel_gate`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DuelAction {
    OpenRange,
    HoldFire,
    CloseFire,
    Escape,
    CastEscape,
}

impl DuelAction {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::OpenRange => "open_range",
            Self::HoldFire => "hold_fire",
            Self::CloseFire => "close_fire",
            Self::Escape => "escape",
            Self::CastEscape => "cast_escape",
        }
    }

    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "open_range" => Self::OpenRange,
            "hold_fire" => Self::HoldFire,
            "close_fire" => Self::CloseFire,
            "cast_escape" => Self::CastEscape,
            _ => Self::Escape,
        }
    }

    pub fn is_fight(self) -> bool {
        matches!(self, Self::OpenRange | Self::HoldFire | Self::CloseFire)
    }
}

/// Live per-tick fight-back gate assessment fed into `ArbiterWorld` and `EscapeMode::tick`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DuelAssessment {
    pub attacker_name: String,
    pub attacker_ball_id: Option<String>,
    pub matched_policy_pilot: Option<String>,
    pub range_m: f64,
    pub hull_frac: f64,
    pub gate_pass: bool,
    pub verdict: String,
    pub action: DuelAction,
    pub posterior_win_p10: f64,
    pub posterior_lose_p90: f64,
    pub recommended_fight_min_m: f64,
    pub recommended_fight_max_m: Option<f64>,
    pub retreat_hp_frac: f64,
    pub lens_update: LensHitUpdate,
    pub reason: String,
}

/// Evaluates the posterior-weighted uncertainty-band duel gate for one live attacker.
///
/// Fails closed (`gate_pass = false`, `action = Escape`/`CastEscape`) if:
/// - the policy is past its `valid_until_utc` at `now_ms`, or names none,
/// - the pilot policy's `verdict != "fight"` (including `default_unknown`),
/// - `hull_frac <= retreat_hp_frac`,
/// - posterior-weighted `win_p10 < gate.min_p10_win` or `lose_p90 > gate.max_p90_lose`, or
/// - the range policy explicitly advises `escape` / `cast_escape` at `range_m`.
pub fn evaluate_duel_gate(
    policy: &DuelPolicy,
    now_ms: u64,
    attacker_name: Option<&str>,
    attacker_ball_id: Option<String>,
    hits: &[(f64, f64)],
    range_m: f64,
    hull_frac: f64,
) -> DuelAssessment {
    let (pilot, matched) = policy.policy_for(attacker_name);
    let prior = policy.lens_prior_for(pilot);
    let lens_update = update_lens_from_hits(&policy.lens_model, prior, hits);

    let (posterior_win_p10, posterior_lose_p90) = if !pilot.by_lens.is_empty() {
        let mut w_p10 = 0.0;
        let mut l_p90 = 0.0;
        let mut weight_sum = 0.0;
        for (i, &lens) in CuttingLens::ALL.iter().enumerate() {
            let p = lens_update.posterior.probs[i];
            if p <= 0.0 {
                continue;
            }
            if let Some(outcome) = pilot.outcome_for_lens(lens) {
                w_p10 += p * outcome.win_p10;
                l_p90 += p * outcome.lose_p90;
                weight_sum += p;
            } else {
                // Unknown conditional lens outcome fails closed conservatively.
                l_p90 += p;
                weight_sum += p;
            }
        }
        if weight_sum > 0.0 {
            (w_p10 / weight_sum, l_p90 / weight_sum)
        } else {
            (pilot.win_p10, pilot.lose_p90)
        }
    } else {
        (pilot.win_p10, pilot.lose_p90)
    };

    let retreat_hp_frac = if pilot.retreat_hp_frac.is_finite() && pilot.retreat_hp_frac > 0.0 {
        pilot.retreat_hp_frac
    } else {
        DEFAULT_RETREAT_HP_FRAC
    };
    let fight_min_m = pilot
        .recommended_fight_min_m
        .unwrap_or(LASER_KILL_RANGE_M)
        .max(LASER_KILL_RANGE_M);
    let fight_max_m = pilot
        .recommended_fight_max_m
        .or_else(|| (policy.us_weapon_range_m > 0.0).then_some(policy.us_weapon_range_m));

    // Match range_policy entry (smallest max_range_m >= range_m, else last entry).
    let range_entry = {
        let mut sorted: Vec<&RangePolicyEntry> = pilot.range_policy.iter().collect();
        sorted.sort_by(|a, b| a.max_range_m.total_cmp(&b.max_range_m));
        sorted
            .iter()
            .copied()
            .find(|e| range_m <= e.max_range_m)
            .or_else(|| sorted.last().copied())
    };
    let range_action = range_entry.map(|e| DuelAction::parse(&e.action));

    let refusal = policy.expired(now_ms).or_else(|| {
        (!pilot.verdict.eq_ignore_ascii_case("fight")).then(|| {
            format!(
                "policy verdict={} (win_p10={:.2}, lose_p90={:.2})",
                pilot.verdict, posterior_win_p10, posterior_lose_p90
            )
        })
    });
    let posterior_passes = posterior_win_p10 >= policy.gate.min_p10_win
        && posterior_lose_p90 <= policy.gate.max_p90_lose;
    let hull_ok = hull_frac > retreat_hp_frac;
    let range_allows = range_action.is_none_or(|a| a.is_fight());

    let (gate_pass, action, reason) = if let Some(refusal) = refusal {
        (
            false,
            range_action
                .filter(|a| !a.is_fight())
                .unwrap_or(DuelAction::Escape),
            refusal,
        )
    } else if !hull_ok {
        (
            false,
            DuelAction::Escape,
            format!("hull {:.0}% <= retreat threshold {:.0}%", hull_frac * 100.0, retreat_hp_frac * 100.0),
        )
    } else if !posterior_passes {
        (
            false,
            DuelAction::Escape,
            format!(
                "posterior gate failed: win_p10={:.2} (<{:.2}) or lose_p90={:.2} (>{:.2}), best_lens={} ({:.0}%)",
                posterior_win_p10,
                policy.gate.min_p10_win,
                posterior_lose_p90,
                policy.gate.max_p90_lose,
                lens_update.best_lens.label(),
                lens_update.best_prob * 100.0
            ),
        )
    } else if !range_allows {
        let act = range_action.unwrap_or(DuelAction::Escape);
        (
            false,
            act,
            format!("range policy at {:.0} m requires {}", range_m, act.as_str()),
        )
    } else if range_m < fight_min_m {
        (
            true,
            DuelAction::OpenRange,
            format!(
                "gate pass (win_p10={:.2}, lose_p90={:.2}); open range past {:.0} m first",
                posterior_win_p10, posterior_lose_p90, fight_min_m
            ),
        )
    } else if let Some(act) = range_action {
        (
            true,
            act,
            format!(
                "gate pass (win_p10={:.2}, lose_p90={:.2}, best_lens={})",
                posterior_win_p10,
                posterior_lose_p90,
                lens_update.best_lens.label()
            ),
        )
    } else if fight_max_m.is_some_and(|mx| range_m > mx) {
        (
            true,
            DuelAction::CloseFire,
            format!(
                "gate pass (win_p10={:.2}, lose_p90={:.2}); close into weapon range",
                posterior_win_p10, posterior_lose_p90
            ),
        )
    } else {
        (
            true,
            DuelAction::HoldFire,
            format!(
                "gate pass (win_p10={:.2}, lose_p90={:.2}, best_lens={})",
                posterior_win_p10,
                posterior_lose_p90,
                lens_update.best_lens.label()
            ),
        )
    };

    let display_name = matched
        .map(str::to_owned)
        .or_else(|| attacker_name.map(normalize_attacker_name).filter(|s| !s.is_empty()))
        .unwrap_or_else(|| "unknown".to_owned());

    DuelAssessment {
        attacker_name: display_name,
        attacker_ball_id,
        matched_policy_pilot: matched.map(str::to_owned),
        range_m,
        hull_frac,
        gate_pass,
        verdict: if gate_pass {
            "fight".to_owned()
        } else {
            "escape".to_owned()
        },
        action,
        posterior_win_p10,
        posterior_lose_p90,
        recommended_fight_min_m: fight_min_m,
        recommended_fight_max_m: fight_max_m,
        retreat_hp_frac,
        lens_update,
        reason,
    }
}

/// Normalizes a combat-log pilot label by stripping trailing ship tags such as ` [Assembly]`.
pub fn normalize_attacker_name(raw: &str) -> String {
    let trimmed = raw.trim();
    let without_bracket = trimmed
        .split(" [")
        .next()
        .unwrap_or(trimmed)
        .split(" (")
        .next()
        .unwrap_or(trimmed)
        .trim();
    without_bracket.to_owned()
}

/// True when a combat-log attacker label is anonymous/unbracketed (e.g. `"Some object"`).
pub fn is_unknown_attacker_label(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    lower.is_empty()
        || lower == "some object"
        || lower == "unknown"
        || lower == "unknown object"
}

/// Parsed incoming combat hit recorded by `InFightLensTracker`.
#[derive(Debug, Clone, PartialEq)]
pub struct RecordedCombatHit {
    pub attacker_key: String,
    pub attacker_display: String,
    pub ts_ms: u64,
    pub damage: f64,
    pub is_cutting_laser: bool,
}

/// Tracks per-attacker incoming Cutting Laser hits in real time (or during wire replay) so
/// `evaluate_duel_gate` can update the Bayesian lens posterior on every hit.
#[derive(Debug, Default, Clone)]
pub struct InFightLensTracker {
    hits_by_attacker: HashMap<String, Vec<(f64, f64)>>,
    display_by_key: HashMap<String, String>,
    last_attacker_key: Option<String>,
}

impl InFightLensTracker {
    /// Clears all tracked combat hits (for example on session reset).
    pub fn reset(&mut self) {
        self.hits_by_attacker.clear();
        self.display_by_key.clear();
        self.last_attacker_key = None;
    }

    /// Drops hit histories older than `IN_FIGHT_HIT_WINDOW_S` relative to `now_ms`.
    pub fn prune_stale(&mut self, now_ms: u64) {
        let now_s = (now_ms as f64) / 1_000.0;
        self.hits_by_attacker.retain(|_, hits| {
            hits.retain(|(t, _)| now_s - *t <= IN_FIGHT_HIT_WINDOW_S);
            !hits.is_empty()
        });
        if let Some(ref k) = self.last_attacker_key
            && !self.hits_by_attacker.contains_key(k)
        {
            self.last_attacker_key = None;
        }
    }

    /// Ingests one `game_message` payload. Returns `Some(RecordedCombatHit)` for every incoming
    /// hit (`direction == "taken"`, not a miss). Only Cutting Laser hits are appended to the
    /// Bayesian lens-updating hit buffer.
    pub fn record_combat_message(
        &mut self,
        ts_ms: u64,
        payload: &Value,
        fallback_attacker: Option<&str>,
    ) -> Option<RecordedCombatHit> {
        let parsed = parse_combat_game_message(payload)?;
        if parsed["direction"].as_str() != Some("taken") || parsed["hit"] != true {
            return None;
        }
        let damage = parsed["damage"].as_f64().unwrap_or(0.0);
        let text = parsed["text"].as_str().unwrap_or("");
        let is_cutting_laser = text.to_ascii_lowercase().contains("cutting laser");

        let raw_target = parsed["target_type"].as_str().unwrap_or("");
        let normalized = normalize_attacker_name(raw_target);
        let ts_s = (ts_ms as f64) / 1_000.0;
        self.prune_stale(ts_ms);

        let attacker_display = if is_unknown_attacker_label(&normalized) {
            fallback_attacker
                .map(normalize_attacker_name)
                .filter(|s| !s.is_empty() && !is_unknown_attacker_label(s))
                .or_else(|| {
                    self.last_attacker_display()
                        .filter(|s| !is_unknown_attacker_label(s))
                        .map(str::to_owned)
                })
                .unwrap_or_else(|| "unknown".to_owned())
        } else {
            normalized
        };
        let attacker_key = attacker_display.to_ascii_lowercase();

        // If earlier hits in this same fight were logged as anonymous ("Some object" -> "unknown")
        // before the attacker resolved on list_ships, merge them into the named attacker's buffer.
        if attacker_key != "unknown"
            && let Some(prev_unknown) = self.hits_by_attacker.remove("unknown")
        {
            let entry = self
                .hits_by_attacker
                .entry(attacker_key.clone())
                .or_default();
            entry.extend(prev_unknown);
            entry.sort_by(|a, b| a.0.total_cmp(&b.0));
        }

        self.display_by_key
            .insert(attacker_key.clone(), attacker_display.clone());
        self.last_attacker_key = Some(attacker_key.clone());

        if is_cutting_laser {
            let hits = self.hits_by_attacker.entry(attacker_key.clone()).or_default();
            // Two equal hits at one moment tell no more about the lens than one of them.
            let same = |&(t, d): &(f64, f64)| (ts_s - t).abs() < 0.05 && (d - damage).abs() < 0.5;
            if !hits.last().is_some_and(same) {
                hits.push((ts_s, damage));
            }
        }

        Some(RecordedCombatHit {
            attacker_key,
            attacker_display,
            ts_ms,
            damage,
            is_cutting_laser,
        })
    }

    /// Returns recorded Cutting Laser hits for `attacker_name` (case-insensitive), falling back to
    /// the most recently hitting attacker if `attacker_name` is `None`.
    pub fn hits_for(&self, attacker_name: Option<&str>) -> &[(f64, f64)] {
        if let Some(name) = attacker_name {
            let key = normalize_attacker_name(name).to_ascii_lowercase();
            if let Some(hits) = self.hits_by_attacker.get(&key) {
                return hits.as_slice();
            }
        }
        if let Some(ref last) = self.last_attacker_key
            && let Some(hits) = self.hits_by_attacker.get(last)
        {
            return hits.as_slice();
        }
        &[]
    }

    /// Returns the most recently hitting attacker's display name, if within the active window.
    pub fn last_attacker_display(&self) -> Option<&str> {
        self.last_attacker_key
            .as_deref()
            .and_then(|k| self.display_by_key.get(k))
            .map(String::as_str)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// While [`sample_policy`] holds.
    const NOW_MS: u64 = 1_500_000;

    fn sample_policy() -> DuelPolicy {
        let raw = json!({
            "schema": "ghost.duel_policy.v1",
            "generated_utc": "unix:1000",
            "valid_until_utc": "unix:2800",
            "us_pilot": "TestPilot",
            "us_hull_hp": 2100.0,
            "us_weapon_range_m": 45000.0,
            "us_leap_speed_mps": 2078.0,
            "gate": { "min_p10_win": 0.90, "max_p90_lose": 0.05 },
            "lens_model": {
                "m_lens_reference_dps": 46.6,
                "m_lens_reference_hit": 24.5,
                "lens_dps_ratio": {
                    "m-lens": 1.0,
                    "radiantium": 1.768421,
                    "luminalis": 2.084211,
                    "gravionite": 2.4,
                    "eclipsite": 2.768421
                },
                "prior": {
                    "m-lens": 0.85,
                    "radiantium": 0.05,
                    "luminalis": 0.05,
                    "gravionite": 0.03,
                    "eclipsite": 0.02
                }
            },
            "default_unknown": {
                "verdict": "escape",
                "gate_pass": false,
                "win_p10": 0.10,
                "win_p50": 0.25,
                "win_p90": 0.45,
                "drive_p10": 0.10,
                "drive_p50": 0.25,
                "drive_p90": 0.45,
                "lose_p90": 0.80,
                "lens_prior": {},
                "by_lens": {},
                "recommended_fight_min_m": null,
                "recommended_fight_max_m": null,
                "retreat_hp_frac": 0.40,
                "range_policy": []
            },
            "pilots": {
                "Raider Alpha": {
                    "verdict": "fight",
                    "gate_pass": true,
                    "win_p10": 0.94,
                    "win_p50": 0.98,
                    "win_p90": 1.00,
                    "drive_p10": 0.95,
                    "drive_p50": 0.99,
                    "drive_p90": 1.00,
                    "lose_p90": 0.02,
                    "lens_prior": {
                        "m-lens": 0.90,
                        "radiantium": 0.04,
                        "luminalis": 0.03,
                        "gravionite": 0.02,
                        "eclipsite": 0.01
                    },
                    "by_lens": {
                        "m-lens": { "win_p10": 0.96, "lose_p90": 0.01, "gate_pass": true },
                        "radiantium": { "win_p10": 0.72, "lose_p90": 0.18, "gate_pass": false },
                        "luminalis": { "win_p10": 0.60, "lose_p90": 0.28, "gate_pass": false },
                        "gravionite": { "win_p10": 0.40, "lose_p90": 0.45, "gate_pass": false },
                        "eclipsite": { "win_p10": 0.18, "lose_p90": 0.72, "gate_pass": false }
                    },
                    "recommended_fight_min_m": 15000.0,
                    "recommended_fight_max_m": 42000.0,
                    "retreat_hp_frac": 0.40,
                    "range_policy": [
                        { "max_range_m": 15000.0, "action": "open_range", "win_p10": 0.94, "lose_p90": 0.02 },
                        { "max_range_m": 42000.0, "action": "hold_fire", "win_p10": 0.96, "lose_p90": 0.01 }
                    ]
                }
            }
        });
        DuelPolicy::from_json_str(&raw.to_string()).unwrap()
    }

    #[test]
    fn a_pilot_gets_the_entry_of_the_exact_name_before_one_that_differs_by_case() {
        let mut policy = sample_policy();
        policy.pilots.insert("RAIDER ALPHA".into(), policy.default_unknown.clone());
        let found = |name| policy.policy_for(Some(name)).1;
        assert_eq!(found("Raider Alpha [Assembly]"), Some("Raider Alpha"));
        assert_eq!(found("RAIDER ALPHA"), Some("RAIDER ALPHA"));
        assert!(found("raider alpha").is_some() && found("Raider Beta").is_none());
    }

    #[test]
    fn rejects_wrong_duel_policy_schema() {
        let err = DuelPolicy::from_json_str(r#"{"schema":"wrong.v0"}"#).unwrap_err();
        assert!(err.to_string().contains("unsupported duel policy schema"));
    }

    #[test]
    fn eclipsite_first_hit_immediately_flips_fight_back_gate_to_escape() {
        let policy = sample_policy();
        // Prior (0 hits): Raider Alpha passes gate; inside 15 km recommends open_range, at 22 km recommends hold_fire.
        let close = evaluate_duel_gate(&policy, NOW_MS, Some("Raider Alpha"), Some("b-1".into()), &[], 5_000.0, 1.0);
        assert!(close.gate_pass, "{close:?}");
        assert_eq!(close.action, DuelAction::OpenRange);

        let mid = evaluate_duel_gate(&policy, NOW_MS, Some("Raider Alpha"), Some("b-1".into()), &[], 22_000.0, 1.0);
        assert!(mid.gate_pass, "{mid:?}");
        assert_eq!(mid.action, DuelAction::HoldFire);

        // Two M-Lens hits (26 HP, 28 HP) keep gate passing.
        let m_lens = evaluate_duel_gate(
            &policy,
            NOW_MS,
            Some("Raider Alpha"),
            Some("b-1".into()),
            &[(0.0, 26.0), (0.6, 28.0)],
            22_000.0,
            0.97,
        );
        assert!(m_lens.gate_pass, "{m_lens:?}");
        assert_eq!(m_lens.lens_update.best_lens, CuttingLens::MLens);
        assert_eq!(m_lens.lens_update.mode, "marginal-early");

        // Surprise Eclipsite hit (80 HP on hit 1, impossible for un-ramped M-Lens) immediately flips to Escape!
        let ecl = evaluate_duel_gate(
            &policy,
            NOW_MS,
            Some("Raider Alpha"),
            Some("b-1".into()),
            &[(0.0, 80.0), (0.55, 86.0)],
            22_000.0,
            0.92,
        );
        assert!(!ecl.gate_pass, "upgraded Eclipsite hits must flip fight-back gate to Escape: {ecl:?}");
        assert_eq!(ecl.action, DuelAction::Escape);
        assert!(ecl.lens_update.posterior.p_upgraded() > 0.55, "{:?}", ecl.lens_update);
        assert!(ecl.posterior_lose_p90 > policy.gate.max_p90_lose);
    }

    #[test]
    fn six_plus_hits_use_ramp_fit_and_unknown_or_low_hull_always_escapes() {
        let policy = sample_policy();
        let hits = vec![
            (0.0, 26.0),
            (0.9, 28.0),
            (1.8, 30.0),
            (2.7, 32.0),
            (3.6, 34.0),
            (4.5, 36.0),
        ];
        let upd = update_lens_from_hits(&policy.lens_model, policy.lens_model.population_prior(), &hits);
        assert_eq!(upd.mode, "ramp-fit");
        assert!(upd.fitted_base_hit.is_some());
        assert_eq!(upd.best_lens, CuttingLens::MLens);

        // Unknown pilot always escapes.
        let unk = evaluate_duel_gate(&policy, NOW_MS, Some("Stranger"), Some("b-2".into()), &[], 25_000.0, 1.0);
        assert!(!unk.gate_pass);
        assert_eq!(unk.action, DuelAction::Escape);

        // Low hull (<= retreat_hp_frac) retreats even against a favorable pilot.
        let low = evaluate_duel_gate(&policy, NOW_MS, Some("Raider Alpha"), Some("b-1".into()), &[], 25_000.0, 0.35);
        assert!(!low.gate_pass);
        assert_eq!(low.action, DuelAction::Escape);
    }

    #[test]
    fn nobody_is_fought_by_a_policy_that_is_past_its_end_or_names_none() {
        let judge = |until: Option<&str>, now_ms| {
            let policy = DuelPolicy { valid_until_utc: until.map(str::to_owned), ..sample_policy() };
            evaluate_duel_gate(&policy, now_ms, Some("Raider Alpha"), None, &[], 22_000.0, 1.0)
        };
        let last_moment = judge(Some("unix:2800"), 2_799_999);
        assert!(last_moment.gate_pass, "{last_moment:?}");
        for (until, now_ms, reason) in [
            (Some("unix:2800"), 2_800_000, "expired 0 min ago"),
            (Some("unix:2800"), 6_400_000, "expired 60 min ago"),
            (None, 0, "does not say until when it holds"),
            (Some("2026-12-21T17:30:00Z"), 0, "does not say until when it holds"),
        ] {
            let refused = judge(until, now_ms);
            assert!(!refused.gate_pass && refused.reason.contains(reason), "{refused:?}");
            assert_eq!((refused.verdict.as_str(), refused.action), ("escape", DuelAction::Escape));
        }
    }

    #[test]
    fn hits_that_arrive_late_and_in_bunches_tell_the_same_lens() {
        // The end of a fight we logged against a laser with the standard lens: seconds by the game's clock
        // and by arrival, and damage. By arrival it seems to hit half as often as it did.
        const HITS: [(f64, f64, f64); 16] = [
            (0.00, 0.0, 51.0), (0.54, 0.9, 52.0), (0.54, 0.9, 52.0), (1.06, 1.9, 53.0),
            (1.55, 3.1, 54.0), (2.11, 3.1, 55.0), (2.62, 3.6, 56.0), (3.71, 7.5, 56.0),
            (3.71, 8.2, 57.0), (4.25, 8.5, 58.0), (4.75, 8.5, 59.0), (4.75, 8.5, 60.0),
            (5.25, 8.5, 60.0), (5.75, 8.5, 60.0), (6.25, 8.5, 60.0), (7.36, 8.5, 60.0),
        ];
        let model = sample_policy().lens_model;
        for (ratio, upgraded) in [(1.0, false), (CuttingLens::Eclipsite.default_damage_ratio(), true)] {
            let by_game = HITS.map(|(at, _, damage)| (at, ratio * damage));
            let by_arrival = HITS.map(|(_, at, damage)| (at, ratio * damage));
            for hits in [by_game, by_arrival] {
                let update = update_lens_from_hits(&model, model.population_prior(), &hits);
                let base_hit = update.fitted_base_hit.unwrap();
                assert!((base_hit / ratio - 26.0).abs() < 0.6, "{update:?}");
                assert_eq!(update.posterior.p_upgraded() > 0.95, upgraded, "{update:?}");
                assert_eq!(update.posterior.p_upgraded() < 0.05, !upgraded, "{update:?}");
            }
        }
    }

    #[test]
    fn two_equal_hits_at_one_moment_both_do_damage_but_count_once_for_the_lens() {
        let mut tracker = InFightLensTracker::default();
        let text = "41 from Raider Alpha [Assembly] - Cutting Laser - Hits";
        let hit = json!({"kind": "combat", "text": text});
        let mut damage = |at_ms| tracker.record_combat_message(at_ms, &hit, None).unwrap().damage;
        assert_eq!(damage(10_000) + damage(10_001) + damage(10_410), 123.0);
        assert_eq!(tracker.hits_for(Some("Raider Alpha")), [(10.0, 41.0), (10.41, 41.0)]);
    }

    #[test]
    fn tracker_parses_bracketed_and_anonymous_combat_hits() {
        let mut tracker = InFightLensTracker::default();
        let hit1 = tracker
            .record_combat_message(
                10_000,
                &json!({"kind": "combat", "text": "33 from Some object - Cutting Laser - Hits"}),
                Some("Raider Alpha"),
            )
            .unwrap();
        assert_eq!(hit1.attacker_display, "Raider Alpha");
        assert!(hit1.is_cutting_laser);
        assert_eq!(tracker.hits_for(Some("Raider Alpha [Assembly]")).len(), 1);

        // Outgoing hits ("to ...") are ignored.
        assert!(
            tracker
                .record_combat_message(
                    11_000,
                    &json!({"kind": "combat", "text": "12 to Raider Alpha [Assembly] - Cutting Laser - Hits"}),
                    None,
                )
                .is_none()
        );
    }
}

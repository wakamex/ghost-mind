//! Local self-testing relay health probe and automatic relay maintenance for `gmind comms`.
//!
//! Each node verifies relays from its own network using throwaway keys (never linked to the user's
//! Nostr identity) by publishing a kind 10050 relay list, a kind 1059 gift wrap, and a kind 30078
//! addressable report, then fetching all three back on a fresh connection. Relays that say OK but
//! silently drop events fail the check.

use crate::config::{
    CANDIDATE_RELAYS, CommsConfig, DEFAULT_STARTER_RELAYS, KNOWN_LOSSY_RELAYS, LEGACY_STARTER_RELAYS,
    is_default_starter_relays, is_known_lossy_relay, is_legacy_starter_relays, normalize_relay_key, now_unix_secs,
};
use crate::envelope::change_json;
use crate::{
    Delivery, Relays, client_for, load_nostr_keys, load_roster, parse_nostr_pubkey, parse_relays,
    publish_dm_relay_list, pubkey_to_npub,
};
use anyhow::{Context, Result, bail};
use futures_util::future::join_all;
use nostr::nips::nip59::GiftWrapBuilder;
use nostr::prelude::{
    Event, EventBuilder, Filter, FinalizeEvent, FinalizeUnsignedEvent, Keys, Kind, PublicKey, RelayUrl, Tag, Timestamp,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// Sibling dynamic relay policy file name (`relays.json`), searched beside `comms.toml` or `overlay.toml`.
pub const RELAYS_POLICY_FILE: &str = "relays.json";
/// Expected schema version for `relays.json`.
pub const RELAYS_POLICY_SCHEMA: &str = "ghost.relays.v1";

/// Target number of healthy relays kept in a managed `comms.toml`.
pub const TARGET_AUTO_RELAYS: usize = 3;
/// Minimum healthy relays before triggering immediate replacement instead of waiting for hysteresis.
const MIN_HEALTHY_RELAYS: usize = 2;
/// Consecutive probe failures before a non-legacy relay is replaced when >= 2 relays remain healthy.
const FAILURES_BEFORE_REPLACE: u32 = 2;
/// Cadence between background checks when the configured relay set is healthy.
pub const HEALTHY_CHECK_EVERY_S: u64 = 6 * 3_600;
/// Cadence between background checks when fewer than 2 relays are healthy.
pub const DEGRADED_CHECK_EVERY_S: u64 = 15 * 60;
/// Base cooldown (seconds) for transient rate-limit refusals (doubles per strike up to 2 hours).
const RATE_LIMIT_BACKOFF_BASE_S: u64 = 5 * 60;
const RATE_LIMIT_BACKOFF_CAP_S: u64 = 2 * 3_600;
/// Base cooldown (seconds) for ban/restriction/payment-required refusals (doubles per strike up to 24 hours).
const HARD_REFUSAL_BACKOFF_BASE_S: u64 = 30 * 60;
const HARD_REFUSAL_BACKOFF_CAP_S: u64 = 24 * 3_600;
/// Timeout per connection/send/fetch operation during a probe.
const PROBE_TIMEOUT: Duration = Duration::from_secs(8);
/// Default settle delay before reconnecting to verify that a public relay kept what it accepted.
const PUBLIC_PROBE_SETTLE: Duration = Duration::from_millis(1_500);
/// Identifier used on the throwaway kind 30078 probe event.
const PROBE_REPORT_D: &str = "gmind-probe";
/// NIP-40 expiration lifetime (seconds) for throwaway probe events so relays drop them quickly.
const PROBE_EXPIRATION_S: u64 = 120;

fn is_zero_u32(v: &u32) -> bool {
    *v == 0
}

fn is_false(v: &bool) -> bool {
    !*v
}

/// Dynamic relay policy loaded from sibling `relays.json` (`schema: "ghost.relays.v1"`), or built-in
/// defaults when absent.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RelayPolicy {
    pub schema: String,
    #[serde(default)]
    pub recommended: Vec<String>,
    #[serde(default)]
    pub overlap: Vec<String>,
    #[serde(default)]
    pub candidates: Vec<String>,
    #[serde(default)]
    pub lossy: Vec<String>,
}

impl RelayPolicy {
    /// Compiled-in fallback policy when no sibling `relays.json` is present.
    pub fn builtin() -> Self {
        Self {
            schema: RELAYS_POLICY_SCHEMA.to_owned(),
            recommended: DEFAULT_STARTER_RELAYS.iter().map(|s| (*s).to_owned()).collect(),
            overlap: Vec::new(),
            candidates: CANDIDATE_RELAYS.iter().map(|s| (*s).to_owned()).collect(),
            lossy: KNOWN_LOSSY_RELAYS.iter().map(|s| (*s).to_owned()).collect(),
        }
    }

    /// Parses and validates a `ghost.relays.v1` JSON document.
    pub fn parse_str(raw: &str) -> Result<Self> {
        let mut policy: Self = serde_json::from_str(raw).context("parsing relays.json")?;
        if policy.schema != RELAYS_POLICY_SCHEMA {
            bail!(
                "unsupported relays.json schema {:?} (expected {:?})",
                policy.schema,
                RELAYS_POLICY_SCHEMA
            );
        }
        policy.recommended = validate_relay_urls(&policy.recommended, "recommended")?;
        policy.overlap = validate_relay_urls(&policy.overlap, "overlap")?;
        policy.candidates = validate_relay_urls(&policy.candidates, "candidates")?;
        policy.lossy = validate_relay_urls(&policy.lossy, "lossy")?;
        Ok(policy)
    }

    /// Whether `url` is known lossy via either compiled-in [`KNOWN_LOSSY_RELAYS`] or `relays.json` `lossy`.
    pub fn is_lossy(&self, url: &str) -> bool {
        if is_known_lossy_relay(url) {
            return true;
        }
        let key = normalize_relay_key(url);
        self.lossy.iter().any(|r| normalize_relay_key(r) == key)
    }

    /// Effective deduplicated union of `lossy` and compiled-in [`KNOWN_LOSSY_RELAYS`].
    pub fn effective_lossy(&self) -> Vec<String> {
        let mut seen = BTreeSet::new();
        let mut out = Vec::new();
        for url in KNOWN_LOSSY_RELAYS.iter().copied().chain(self.lossy.iter().map(String::as_str)) {
            let key = normalize_relay_key(url);
            if seen.insert(key) {
                out.push(url.trim().to_owned());
            }
        }
        out
    }

    /// Deduplicated non-lossy union of `recommended` and `overlap` relays.
    pub fn healthy_policy_set(&self) -> Vec<String> {
        let mut seen = BTreeSet::new();
        let mut out = Vec::new();
        for url in self.recommended.iter().chain(&self.overlap) {
            if self.is_lossy(url) {
                continue;
            }
            let key = normalize_relay_key(url);
            if seen.insert(key) {
                out.push(url.clone());
            }
        }
        out
    }
}

fn validate_relay_urls(list: &[String], field: &str) -> Result<Vec<String>> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::with_capacity(list.len());
    for raw in list {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            bail!("relays.json {field} contains an empty relay URL");
        }
        RelayUrl::parse(trimmed).with_context(|| format!("relays.json {field} invalid relay URL {trimmed:?}"))?;
        let key = normalize_relay_key(trimmed);
        if seen.insert(key) {
            out.push(trimmed.to_owned());
        }
    }
    Ok(out)
}

/// Loaded relay policy together with its source metadata.
#[derive(Debug, Clone)]
pub struct LoadedRelayPolicy {
    pub policy: RelayPolicy,
    pub source: String,
    pub from_file: bool,
    pub parse_error: Option<String>,
}

fn candidate_policy_paths(config_path: &Path, cfg: &CommsConfig) -> Vec<PathBuf> {
    let mut paths = Vec::new();
    let mut push_unique = |p: PathBuf| {
        if !paths.contains(&p) {
            paths.push(p);
        }
    };
    push_unique(config_path.with_file_name(RELAYS_POLICY_FILE));
    if let Some(parent) = config_path.parent().and_then(Path::parent)
        && parent.join("overlay.toml").exists()
    {
        push_unique(parent.join(RELAYS_POLICY_FILE));
    }
    push_unique(cfg.inbox_path.with_file_name(RELAYS_POLICY_FILE));
    paths
}

/// Loads sibling `relays.json` beside `comms.toml` or `overlay.toml` when present.
///
/// Keeps the last-known-good policy persisted in `relay_health.json` if an existing `relays.json`
/// fails to parse, and falls back to compiled-in defaults when no `relays.json` file exists.
pub fn load_relay_policy(config_path: &Path, cfg: &CommsConfig) -> LoadedRelayPolicy {
    for path in candidate_policy_paths(config_path, cfg) {
        if !path.exists() {
            continue;
        }
        match std::fs::read_to_string(&path)
            .with_context(|| format!("reading {}", path.display()))
            .and_then(|raw| RelayPolicy::parse_str(&raw))
        {
            Ok(policy) => {
                let state = load_health_state(cfg);
                if state.last_good_policy.as_ref() != Some(&policy) {
                    let _ = change_json(&health_state_path(cfg), |st: &mut RelayHealthState| {
                        st.last_good_policy = Some(policy.clone());
                    });
                }
                return LoadedRelayPolicy {
                    policy,
                    source: path.display().to_string(),
                    from_file: true,
                    parse_error: None,
                };
            }
            Err(err) => {
                let err_text = format!("{err:#}");
                let state = load_health_state(cfg);
                if let Some(prev) = state.last_good_policy {
                    return LoadedRelayPolicy {
                        policy: prev,
                        source: format!("{} (last-known-good)", path.display()),
                        from_file: true,
                        parse_error: Some(err_text),
                    };
                }
                return LoadedRelayPolicy {
                    policy: RelayPolicy::builtin(),
                    source: "builtin".to_owned(),
                    from_file: false,
                    parse_error: Some(err_text),
                };
            }
        }
    }
    LoadedRelayPolicy {
        policy: RelayPolicy::builtin(),
        source: "builtin".to_owned(),
        from_file: false,
        parse_error: None,
    }
}

/// Classification of relay refusal errors used for per-relay cooldown backoff and diagnostics.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RelayRefusal {
    pub rate_limited: bool,
    pub banned: bool,
    pub payment_required: bool,
}

impl RelayRefusal {
    pub fn any(self) -> bool {
        self.rate_limited || self.banned || self.payment_required
    }

    pub fn merge(&mut self, other: Self) {
        self.rate_limited |= other.rate_limited;
        self.banned |= other.banned;
        self.payment_required |= other.payment_required;
    }

    pub fn reason_label(self) -> &'static str {
        if self.payment_required {
            "payment-required"
        } else if self.banned {
            "banned/restricted"
        } else if self.rate_limited {
            "rate-limited"
        } else {
            "refused"
        }
    }

    pub fn backoff_duration_s(self, strikes: u32) -> u64 {
        let shift = strikes.saturating_sub(1).min(5);
        if self.banned || self.payment_required {
            HARD_REFUSAL_BACKOFF_BASE_S
                .saturating_mul(1u64 << shift)
                .min(HARD_REFUSAL_BACKOFF_CAP_S)
        } else if self.rate_limited {
            RATE_LIMIT_BACKOFF_BASE_S
                .saturating_mul(1u64 << shift)
                .min(RATE_LIMIT_BACKOFF_CAP_S)
        } else {
            0
        }
    }
}

/// Classifies a relay error/refusal message for rate-limit, ban/restriction, or payment-required responses.
pub fn classify_relay_error(msg: &str) -> RelayRefusal {
    let lower = msg.to_ascii_lowercase();
    let rate_limited = [
        "rate-limit",
        "rate limit",
        "rate_limit",
        "ratelimit",
        "too many",
        "too-many",
        "slow down",
        "slow-down",
        "slowdown",
        "throttl",
        "429",
    ]
    .iter()
    .any(|pat| lower.contains(pat));
    let payment_required = [
        "payment-required",
        "payment required",
        "payment_required",
        "pay to",
        "paid relay",
        "admission fee",
        "402",
    ]
    .iter()
    .any(|pat| lower.contains(pat));
    let banned = [
        "banned",
        "restricted",
        "blacklisted",
        "forbidden",
        "not allowed",
        "403",
    ]
    .iter()
    .any(|pat| lower.contains(pat));
    RelayRefusal { rate_limited, banned, payment_required }
}

/// Result of probing one relay with a full write-and-read-back round trip.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RelayProbe {
    pub url: String,
    pub ok: bool,
    pub connect_ok: bool,
    pub write_ok: bool,
    pub read_10050_ok: bool,
    pub read_1059_ok: bool,
    pub read_30078_ok: bool,
    pub rate_limited: bool,
    pub banned: bool,
    pub payment_required: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub latency_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub skipped_backoff: bool,
}

/// Outcome of running relay health maintenance on a `comms.toml`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RelayMaintenanceReport {
    pub auto_relays: bool,
    pub checked: bool,
    pub changed: bool,
    pub published_relay_list: bool,
    pub previous_relays: Vec<String>,
    pub relays: Vec<String>,
    pub added: Vec<String>,
    pub removed: Vec<String>,
    pub probes: Vec<RelayProbe>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// Per-peer result of a read-only `gmind comms relays --audit` inspection.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PeerRelayAudit {
    pub alias: String,
    pub npub: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub list_created_at_s: Option<u64>,
    pub relays: Vec<String>,
    pub healthy_relays: Vec<String>,
    pub lossy_relays: Vec<String>,
    pub shared_with_policy: Vec<String>,
    pub issues: Vec<String>,
    pub ok: bool,
}

/// Aggregate counts for a read-only `gmind comms relays --audit` run.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct RelayAuditSummary {
    pub total_peers: usize,
    pub ok_peers: usize,
    pub missing_list_peers: usize,
    pub too_few_peers: usize,
    pub lossy_only_peers: usize,
    pub no_shared_policy_peers: usize,
}

/// Read-only audit report of roster peers' published kind 10050 relay lists against the active relay policy.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RelayAuditReport {
    pub policy_source: String,
    pub recommended: Vec<String>,
    pub overlap: Vec<String>,
    pub lossy: Vec<String>,
    pub queried_relays: Vec<String>,
    pub unreachable_relays: BTreeMap<String, String>,
    pub peers: Vec<PeerRelayAudit>,
    pub summary: RelayAuditSummary,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct RelayHealthState {
    checked_at_s: u64,
    /// Persisted outside `comms.toml` (which uses `deny_unknown_fields` on older builds) so
    /// configs remain readable across version upgrades and rollbacks.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    auto_relays: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    last_good_policy: Option<RelayPolicy>,
    #[serde(default)]
    relays: BTreeMap<String, RelayHealthRecord>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct RelayHealthRecord {
    consecutive_failures: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    last_ok_s: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    last_error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    last_latency_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    backoff_strikes: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    backoff_until_s: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    backoff_reason: Option<String>,
}

impl RelayHealthRecord {
    fn active_backoff(&self, now_s: u64) -> Option<String> {
        let until = self.backoff_until_s?;
        if until <= now_s {
            return None;
        }
        let rem = until.saturating_sub(now_s);
        let reason = self.backoff_reason.as_deref().unwrap_or("rate-limited");
        Some(format!("cooldown backoff ({reason}, {rem}s remaining)"))
    }

    fn apply_refusal(&mut self, refusal: RelayRefusal, raw_error: &str, now_s: u64) {
        if !refusal.any() {
            return;
        }
        self.backoff_strikes = self.backoff_strikes.saturating_add(1);
        let dur_s = refusal.backoff_duration_s(self.backoff_strikes);
        self.backoff_until_s = Some(now_s.saturating_add(dur_s));
        self.backoff_reason = Some(refusal.reason_label().to_owned());
        self.last_error = Some(raw_error.to_owned());
    }

    fn clear_backoff(&mut self) -> bool {
        let had = self.backoff_strikes > 0 || self.backoff_until_s.is_some() || self.backoff_reason.is_some();
        self.backoff_strikes = 0;
        self.backoff_until_s = None;
        self.backoff_reason = None;
        had
    }
}

/// Returns a map from normalized relay key to cooldown reason for every relay currently in active
/// exponential backoff in `relay_health.json`.
pub(crate) fn active_backoff_map(cfg: &CommsConfig, now_s: u64) -> BTreeMap<String, String> {
    let state = load_health_state(cfg);
    state
        .relays
        .iter()
        .filter_map(|(key, rec)| rec.active_backoff(now_s).map(|why| (key.clone(), why)))
        .collect()
}

/// Persists refusal-driven exponential backoff (and clears backoff on relays that accepted sends).
/// Avoids rewriting `relay_health.json` when no backoff state changed.
pub(crate) fn record_delivery_outcomes(cfg: &CommsConfig, deliveries: &[Delivery]) {
    let now_s = now_unix_secs();
    let mut refusals: BTreeMap<String, (RelayRefusal, String)> = BTreeMap::new();
    let mut succeeded: BTreeSet<String> = BTreeSet::new();
    for delivery in deliveries {
        for relay in &delivery.taken_by {
            succeeded.insert(normalize_relay_key(relay.as_str()));
        }
        for (relay, why) in &delivery.failed {
            if why.starts_with("cooldown backoff (") {
                continue;
            }
            let refusal = classify_relay_error(why);
            if refusal.any() {
                let key = normalize_relay_key(relay.as_str());
                refusals
                    .entry(key)
                    .and_modify(|(existing, _)| existing.merge(refusal))
                    .or_insert_with(|| (refusal, why.clone()));
            }
        }
    }
    let state = load_health_state(cfg);
    let any_clear = succeeded.iter().any(|key| {
        state
            .relays
            .get(key)
            .is_some_and(|r| r.backoff_strikes > 0 || r.backoff_until_s.is_some())
    });
    if refusals.is_empty() && !any_clear {
        return;
    }
    let _ = change_json(&health_state_path(cfg), |st: &mut RelayHealthState| {
        for key in &succeeded {
            if !refusals.contains_key(key)
                && let Some(rec) = st.relays.get_mut(key)
            {
                rec.clear_backoff();
                rec.last_ok_s = Some(now_s);
            }
        }
        for (key, (refusal, why)) in &refusals {
            let rec = st.relays.entry(key.clone()).or_default();
            rec.apply_refusal(*refusal, why, now_s);
        }
    });
}

/// Persists refusal-driven exponential backoff for connect/fetch errors returned by relays.
///
/// When `include_rate_limit` is `false` (used by `sync_inbox` pagination), transient `RateLimited`
/// responses do not persist cooldown backoff so partial inbox pagination can resume cleanly, while
/// hard access refusals (`banned`, `payment_required`) still back off.
pub(crate) fn record_relay_errors(
    cfg: &CommsConfig,
    errors: &BTreeMap<RelayUrl, String>,
    include_rate_limit: bool,
) {
    let mut refusals: BTreeMap<String, (RelayRefusal, String)> = BTreeMap::new();
    for (relay, why) in errors {
        if why.starts_with("cooldown backoff (") {
            continue;
        }
        let mut refusal = classify_relay_error(why);
        if !include_rate_limit {
            refusal.rate_limited = false;
        }
        if refusal.any() {
            refusals.insert(normalize_relay_key(relay.as_str()), (refusal, why.clone()));
        }
    }
    if refusals.is_empty() {
        return;
    }
    let now_s = now_unix_secs();
    let _ = change_json(&health_state_path(cfg), |st: &mut RelayHealthState| {
        for (key, (refusal, why)) in &refusals {
            let rec = st.relays.entry(key.clone()).or_default();
            rec.apply_refusal(*refusal, why, now_s);
        }
    });
}

fn health_state_path(cfg: &CommsConfig) -> PathBuf {
    cfg.inbox_path.with_file_name("relay_health.json")
}

fn load_health_state(cfg: &CommsConfig) -> RelayHealthState {
    let path = health_state_path(cfg);
    std::fs::read_to_string(&path)
        .ok()
        .and_then(|raw| serde_json::from_str(&raw).ok())
        .unwrap_or_default()
}

/// Whether automatic relay health maintenance is active for `cfg`.
///
/// Reads `auto_relays` from `relay_health.json` beside `inbox.ndjson` so `comms.toml` stays
/// compatible with older `gmind` builds. When no preference has been recorded yet, defaults to
/// `true` only for unmodified legacy or current starter relay lists and `false` for custom lists.
pub fn auto_relays_enabled(cfg: &CommsConfig) -> bool {
    let state = load_health_state(cfg);
    match state.auto_relays {
        Some(flag) => flag,
        None => is_legacy_starter_relays(&cfg.relays) || is_default_starter_relays(&cfg.relays),
    }
}

/// Persists the explicit `auto_relays` preference in `relay_health.json` beside `inbox.ndjson`.
pub fn set_auto_relays(cfg: &CommsConfig, enabled: bool) -> Result<()> {
    change_json(&health_state_path(cfg), |state: &mut RelayHealthState| {
        state.auto_relays = Some(enabled);
    })
}

fn state_is_due(cfg: &CommsConfig, state: &RelayHealthState, degraded_hint: bool, now_s: u64) -> bool {
    let elapsed = now_s.saturating_sub(state.checked_at_s);
    if is_legacy_starter_relays(&cfg.relays) && state.checked_at_s == 0 {
        return true;
    }
    let known_healthy = cfg
        .relays
        .iter()
        .filter(|url| {
            let key = normalize_relay_key(url);
            state
                .relays
                .get(&key)
                .is_some_and(|rec| rec.consecutive_failures == 0 && rec.last_ok_s.is_some())
        })
        .count();
    let degraded = degraded_hint || known_healthy < MIN_HEALTHY_RELAYS || cfg.relays.len() < MIN_HEALTHY_RELAYS;
    let interval = if degraded { DEGRADED_CHECK_EVERY_S } else { HEALTHY_CHECK_EVERY_S };
    state.checked_at_s == 0 || elapsed >= interval
}

/// Whether `maintain_relays_if_due` should run now based on persisted check timestamps and degraded state.
///
/// Returns `false` immediately for non-auto configs, and for healthy auto configs checked within
/// [`HEALTHY_CHECK_EVERY_S`], so normal sends and syncs incur zero network probe overhead.
pub fn is_maintenance_due(cfg: &CommsConfig, degraded_hint: bool) -> bool {
    if !auto_relays_enabled(cfg) || cfg.relays.is_empty() {
        return false;
    }
    let state = load_health_state(cfg);
    state_is_due(cfg, &state, degraded_hint, now_unix_secs())
}

/// Probes one relay with throwaway keys by writing a kind 10050 inbox list, a kind 1059 gift wrap,
/// and a kind 30078 report, then reading all three back on a fresh connection.
pub async fn probe_relay(raw_url: &str, settle: Duration) -> RelayProbe {
    let clean_url = raw_url.trim().to_owned();
    let url = match RelayUrl::parse(&clean_url) {
        Ok(u) => u,
        Err(err) => {
            return RelayProbe {
                url: clean_url,
                ok: false,
                connect_ok: false,
                write_ok: false,
                read_10050_ok: false,
                read_1059_ok: false,
                read_30078_ok: false,
                rate_limited: false,
                banned: false,
                payment_required: false,
                latency_ms: None,
                error: Some(format!("invalid relay url: {err}")),
                skipped_backoff: false,
            };
        }
    };
    probe_relay_inner(&clean_url, &url, settle).await
}

async fn connect_one(url: &RelayUrl, keys: &Keys) -> Result<nostr_sdk::prelude::Client, String> {
    let client = client_for(keys);
    client.add_relay(url).await.map_err(|e| e.to_string())?;
    let tried = client.try_connect().timeout(PROBE_TIMEOUT).await;
    if let Some((_, why)) = tried.failed.into_iter().next() {
        client.shutdown().await;
        return Err(why);
    }
    Ok(client)
}

async fn send_one(client: &nostr_sdk::prelude::Client, event: &Event, label: &str) -> Result<(), String> {
    let sent = client
        .send_event(event)
        .ok_timeout(PROBE_TIMEOUT)
        .await
        .map_err(|e| format!("{label} send failed: {e}"))?;
    if let Some((_, why)) = sent.failed.into_iter().next() {
        return Err(format!("{label} refused: {why}"));
    }
    if sent.success.is_empty() {
        return Err(format!("{label} not accepted"));
    }
    Ok(())
}

fn build_probe_events(
    url: &RelayUrl,
    alice: &Keys,
    bob: &Keys,
    expires_at: Timestamp,
) -> Result<(Event, Event, Event), &'static str> {
    let tag_relay = Tag::parse(["relay", url.as_str()]).map_err(|_| "failed to build relay tag")?;
    let expiration = Tag::expiration(expires_at);
    let list = EventBuilder::new(Kind::InboxRelays, "")
        .tags([tag_relay, expiration.clone()])
        .finalize(alice)
        .map_err(|_| "failed to sign kind 10050 probe")?;
    let rumor = EventBuilder::new(Kind::PrivateDirectMessage, "relay check")
        .tags([Tag::public_key(bob.public_key()), expiration.clone()])
        .finalize_unsigned(alice.public_key());
    let wrap = GiftWrapBuilder::new(bob.public_key(), rumor)
        .extra_tags([expiration.clone()])
        .finalize(alice)
        .map_err(|_| "failed to sign kind 1059 probe")?;
    let report = EventBuilder::new(Kind::ApplicationSpecificData, "{}")
        .tags([Tag::identifier(PROBE_REPORT_D), Tag::public_key(bob.public_key()), expiration])
        .finalize(alice)
        .map_err(|_| "failed to sign kind 30078 probe")?;
    Ok((list, wrap, report))
}

async fn probe_relay_inner(clean_url: &str, url: &RelayUrl, settle: Duration) -> RelayProbe {
    let began = Instant::now();
    let elapsed_ms = || Some(began.elapsed().as_millis().min(u128::from(u64::MAX)) as u64);
    let mut probe = RelayProbe {
        url: clean_url.to_owned(),
        ok: false,
        connect_ok: false,
        write_ok: false,
        read_10050_ok: false,
        read_1059_ok: false,
        read_30078_ok: false,
        rate_limited: false,
        banned: false,
        payment_required: false,
        latency_ms: None,
        error: None,
        skipped_backoff: false,
    };
    let apply_refusal = |p: &mut RelayProbe, msg: &str| {
        let r = classify_relay_error(msg);
        p.rate_limited |= r.rate_limited;
        p.banned |= r.banned;
        p.payment_required |= r.payment_required;
    };

    let alice = Keys::generate();
    let bob = Keys::generate();
    let expires_at = Timestamp::from(now_unix_secs().saturating_add(PROBE_EXPIRATION_S));

    let (list, wrap, report) = match build_probe_events(url, &alice, &bob, expires_at) {
        Ok(events) => events,
        Err(why) => {
            probe.error = Some(why.into());
            return probe;
        }
    };

    let writer = match connect_one(url, &alice).await {
        Ok(c) => c,
        Err(why) => {
            apply_refusal(&mut probe, &why);
            probe.error = Some(why);
            return probe;
        }
    };
    probe.connect_ok = true;
    let write_res = async {
        send_one(&writer, &list, "kind 10050").await?;
        send_one(&writer, &wrap, "kind 1059").await?;
        send_one(&writer, &report, "kind 30078").await?;
        Ok::<(), String>(())
    }
    .await;
    writer.shutdown().await;
    if let Err(why) = write_res {
        apply_refusal(&mut probe, &why);
        probe.latency_ms = elapsed_ms();
        probe.error = Some(why);
        return probe;
    }
    probe.write_ok = true;

    if !settle.is_zero() {
        tokio::time::sleep(settle).await;
    }

    let reader = match connect_one(url, &bob).await {
        Ok(c) => c,
        Err(why) => {
            apply_refusal(&mut probe, &why);
            probe.latency_ms = elapsed_ms();
            probe.error = Some(format!("reconnect for read-back failed: {why}"));
            return probe;
        }
    };
    let list_filter = Filter::new().kind(Kind::InboxRelays).author(alice.public_key());
    let wrap_filter = Filter::new().kind(Kind::GiftWrap).pubkey(bob.public_key());
    let report_filter = Filter::new()
        .kind(Kind::ApplicationSpecificData)
        .pubkey(bob.public_key())
        .identifier(PROBE_REPORT_D);

    let (got_list, got_wrap, got_report) = tokio::join!(
        reader.fetch_events(list_filter).timeout(PROBE_TIMEOUT),
        reader.fetch_events(wrap_filter).timeout(PROBE_TIMEOUT),
        reader.fetch_events(report_filter).timeout(PROBE_TIMEOUT),
    );
    reader.shutdown().await;
    probe.latency_ms = elapsed_ms();

    let mut missing = Vec::new();
    let mut fetch_errs = Vec::new();
    match got_list {
        Ok(events) if events.iter().any(|e| e.id == list.id) => probe.read_10050_ok = true,
        Ok(_) => missing.push("kind 10050"),
        Err(e) => {
            let msg = format!("fetching kind 10050: {e}");
            apply_refusal(&mut probe, &msg);
            fetch_errs.push(msg);
        }
    }
    match got_wrap {
        Ok(events) if events.iter().any(|e| e.id == wrap.id) => probe.read_1059_ok = true,
        Ok(_) => missing.push("kind 1059"),
        Err(e) => {
            let msg = format!("fetching kind 1059: {e}");
            apply_refusal(&mut probe, &msg);
            fetch_errs.push(msg);
        }
    }
    match got_report {
        Ok(events) if events.iter().any(|e| e.id == report.id) => probe.read_30078_ok = true,
        Ok(_) => missing.push("kind 30078"),
        Err(e) => {
            let msg = format!("fetching kind 30078: {e}");
            apply_refusal(&mut probe, &msg);
            fetch_errs.push(msg);
        }
    }

    if !fetch_errs.is_empty() {
        probe.error = Some(fetch_errs.join("; "));
        return probe;
    }
    if !missing.is_empty() {
        probe.error = Some(format!("accepted but did not retain {}", missing.join(", ")));
        return probe;
    }
    probe.ok = true;
    probe
}

fn backoff_skipped_probe(url: &str, rec: &RelayHealthRecord, reason: String) -> RelayProbe {
    let refusal = classify_relay_error(rec.backoff_reason.as_deref().unwrap_or(&reason));
    RelayProbe {
        url: url.trim().to_owned(),
        ok: false,
        connect_ok: false,
        write_ok: false,
        read_10050_ok: false,
        read_1059_ok: false,
        read_30078_ok: false,
        rate_limited: refusal.rate_limited,
        banned: refusal.banned,
        payment_required: refusal.payment_required,
        latency_ms: None,
        error: Some(format!("skipped during {reason}")),
        skipped_backoff: true,
    }
}

async fn probe_urls_with_backoff(
    urls: &[String],
    state: &RelayHealthState,
    settle: Duration,
    force: bool,
    now_s: u64,
) -> Vec<RelayProbe> {
    join_all(urls.iter().map(|url| async move {
        let key = normalize_relay_key(url);
        if !force
            && let Some(rec) = state.relays.get(&key)
            && let Some(reason) = rec.active_backoff(now_s)
        {
            return backoff_skipped_probe(url, rec, reason);
        }
        probe_relay(url, settle).await
    }))
    .await
}

fn record_probe_results(state: &mut RelayHealthState, probes: &[RelayProbe], at_s: u64) {
    for probe in probes {
        if probe.skipped_backoff {
            continue;
        }
        let key = normalize_relay_key(&probe.url);
        let rec = state.relays.entry(key).or_default();
        if probe.ok {
            rec.consecutive_failures = 0;
            rec.last_ok_s = Some(at_s);
            rec.last_error = None;
            rec.last_latency_ms = probe.latency_ms;
            rec.clear_backoff();
        } else {
            rec.consecutive_failures = rec.consecutive_failures.saturating_add(1);
            rec.last_error = probe.error.clone();
            let refusal = RelayRefusal {
                rate_limited: probe.rate_limited,
                banned: probe.banned,
                payment_required: probe.payment_required,
            };
            if refusal.any() {
                rec.apply_refusal(refusal, probe.error.as_deref().unwrap_or("refused"), at_s);
            }
        }
    }
}

/// Checks configured relays and, when `auto_relays` is active, heals failing relays from sibling
/// `relays.json` (or the built-in candidate pool when absent) and republishes kind 10050.
/// Skips if recently checked unless `force` is true.
pub async fn maintain_relays(
    config_path: &Path,
    force: bool,
    degraded_hint: bool,
) -> Result<RelayMaintenanceReport> {
    maintain_relays_with_candidates(config_path, CANDIDATE_RELAYS, PUBLIC_PROBE_SETTLE, force, degraded_hint).await
}

/// Same as [`maintain_relays`], with injectable fallback candidate pool and settle delay for local tests.
pub async fn maintain_relays_with_candidates(
    config_path: &Path,
    candidates: &[&str],
    settle: Duration,
    force: bool,
    degraded_hint: bool,
) -> Result<RelayMaintenanceReport> {
    let mut cfg = CommsConfig::load(config_path)?;
    let auto_relays = auto_relays_enabled(&cfg);
    let previous = cfg.relays.clone();
    let loaded_policy = load_relay_policy(config_path, &cfg);
    let policy = loaded_policy.policy;
    let effective_candidates: Vec<String> = if loaded_policy.from_file {
        let mut seen = BTreeSet::new();
        let mut list = Vec::new();
        for url in policy
            .recommended
            .iter()
            .chain(&policy.overlap)
            .chain(&policy.candidates)
        {
            if policy.is_lossy(url) {
                continue;
            }
            if seen.insert(normalize_relay_key(url)) {
                list.push(url.clone());
            }
        }
        list
    } else {
        candidates
            .iter()
            .copied()
            .filter(|url| !policy.is_lossy(url))
            .map(str::to_owned)
            .collect()
    };

    if cfg.relays.is_empty() && (!auto_relays || effective_candidates.is_empty()) {
        return Ok(RelayMaintenanceReport {
            auto_relays,
            checked: false,
            changed: false,
            published_relay_list: false,
            previous_relays: previous.clone(),
            relays: previous,
            added: Vec::new(),
            removed: Vec::new(),
            probes: Vec::new(),
            note: Some("no relays configured".into()),
        });
    }

    if !force && (!auto_relays || !is_maintenance_due(&cfg, degraded_hint)) {
        return Ok(RelayMaintenanceReport {
            auto_relays,
            checked: false,
            changed: false,
            published_relay_list: false,
            previous_relays: previous.clone(),
            relays: previous,
            added: Vec::new(),
            removed: Vec::new(),
            probes: Vec::new(),
            note: None,
        });
    }

    // Claim the check window up front so concurrent `daemon run` and `comms watch` processes do not
    // duplicate probes against the same `comms.toml`.
    let now_s = now_unix_secs();
    if !force {
        let claimed = change_json(&health_state_path(&cfg), |state: &mut RelayHealthState| {
            let due = state_is_due(&cfg, state, degraded_hint, now_s);
            if due {
                state.checked_at_s = now_s;
            }
            due
        })?;
        if !claimed {
            return Ok(RelayMaintenanceReport {
                auto_relays,
                checked: false,
                changed: false,
                published_relay_list: false,
                previous_relays: previous.clone(),
                relays: previous,
                added: Vec::new(),
                removed: Vec::new(),
                probes: Vec::new(),
                note: None,
            });
        }
    }

    let pre_state = load_health_state(&cfg);
    // Step 1: probe currently configured relays in parallel (respecting backoff when !force).
    let current_probes = probe_urls_with_backoff(&cfg.relays, &pre_state, settle, force, now_s).await;
    let finished_s = now_unix_secs();
    let updated_state = change_json(&health_state_path(&cfg), |state: &mut RelayHealthState| {
        state.checked_at_s = finished_s;
        record_probe_results(state, &current_probes, finished_s);
        state.clone()
    })?;

    if !auto_relays {
        return Ok(RelayMaintenanceReport {
            auto_relays: false,
            checked: true,
            changed: false,
            published_relay_list: false,
            previous_relays: previous.clone(),
            relays: previous,
            added: Vec::new(),
            removed: Vec::new(),
            probes: current_probes,
            note: Some("manual relay list (auto_relays is off); no changes made".into()),
        });
    }

    let mut all_probes = current_probes.clone();
    let mut probed_by_key: BTreeMap<String, RelayProbe> = all_probes
        .iter()
        .map(|p| (normalize_relay_key(&p.url), p.clone()))
        .collect();

    let mut kept: Vec<String> = Vec::new();
    let mut kept_keys: BTreeSet<String> = BTreeSet::new();

    if loaded_policy.from_file && !policy.recommended.is_empty() {
        // Policy-driven migration: probe all non-lossy recommended relays not already probed,
        // adopt every locally passing recommended relay, and preserve locally passing overlap
        // relays that are already configured during migration.
        let rec_to_probe: Vec<String> = policy
            .recommended
            .iter()
            .filter(|url| !policy.is_lossy(url) && !probed_by_key.contains_key(&normalize_relay_key(url)))
            .cloned()
            .collect();
        if !rec_to_probe.is_empty() {
            let rec_probes = probe_urls_with_backoff(&rec_to_probe, &updated_state, settle, force, now_unix_secs()).await;
            let rec_s = now_unix_secs();
            let _ = change_json(&health_state_path(&cfg), |state: &mut RelayHealthState| {
                record_probe_results(state, &rec_probes, rec_s);
            });
            for p in &rec_probes {
                probed_by_key.insert(normalize_relay_key(&p.url), p.clone());
            }
            all_probes.extend(rec_probes);
        }

        let current_keys: BTreeSet<String> = cfg.relays.iter().map(|r| normalize_relay_key(r)).collect();
        let overlap_keys: BTreeSet<String> = policy
            .overlap
            .iter()
            .filter(|url| !policy.is_lossy(url))
            .map(|url| normalize_relay_key(url))
            .collect();

        // Count locally passing non-lossy recommended + configured overlap relays first so we only
        // grant single-probe hysteresis when at least MIN_HEALTHY_RELAYS relays are healthy right now.
        let mut passing_policy_keys: BTreeSet<String> = BTreeSet::new();
        for url in &policy.recommended {
            if !policy.is_lossy(url) {
                let key = normalize_relay_key(url);
                if probed_by_key.get(&key).is_some_and(|p| p.ok) {
                    passing_policy_keys.insert(key);
                }
            }
        }
        for url in &cfg.relays {
            let key = normalize_relay_key(url);
            if overlap_keys.contains(&key) && probed_by_key.get(&key).is_some_and(|p| p.ok) {
                passing_policy_keys.insert(key);
            }
        }
        let allow_hysteresis = passing_policy_keys.len() >= MIN_HEALTHY_RELAYS;
        let hysteresis_keep = |key: &str| -> bool {
            if !allow_hysteresis || !current_keys.contains(key) {
                return false;
            }
            let Some(probe) = probed_by_key.get(key) else {
                return false;
            };
            if probe.ok || probe.rate_limited || probe.banned || probe.payment_required || probe.skipped_backoff {
                return false;
            }
            let failures = updated_state.relays.get(key).map_or(0, |r| r.consecutive_failures);
            failures < FAILURES_BEFORE_REPLACE
        };

        // 1. Keep locally passing recommended relays in policy order (plus currently configured
        //    recommended relays protected by single-probe hysteresis when >= MIN_HEALTHY_RELAYS pass).
        for url in &policy.recommended {
            if policy.is_lossy(url) {
                continue;
            }
            let key = normalize_relay_key(url);
            if (probed_by_key.get(&key).is_some_and(|p| p.ok) || hysteresis_keep(&key)) && kept_keys.insert(key) {
                kept.push(url.clone());
            }
        }
        // 2. Keep locally passing (or hysteresis-protected) overlap relays already configured during migration.
        for url in &cfg.relays {
            let key = normalize_relay_key(url);
            if overlap_keys.contains(&key)
                && (probed_by_key.get(&key).is_some_and(|p| p.ok) || hysteresis_keep(&key))
                && kept_keys.insert(key)
            {
                kept.push(url.clone());
            }
        }
        // 3. If recommended + kept overlap did not reach TARGET_AUTO_RELAYS, preserve other
        //    locally passing current relays (non-lossy) first so we never drop working relays
        //    when recommended relays are unreachable from this network.
        if kept.len() < TARGET_AUTO_RELAYS {
            for probe in &current_probes {
                if kept.len() >= TARGET_AUTO_RELAYS {
                    break;
                }
                let key = normalize_relay_key(&probe.url);
                if probe.ok && !policy.is_lossy(&probe.url) && kept_keys.insert(key) {
                    kept.push(probe.url.clone());
                }
            }
        }
        // 4. If still below TARGET_AUTO_RELAYS, probe remaining non-lossy overlap/candidates.
        if kept.len() < TARGET_AUTO_RELAYS {
            let latest_state = load_health_state(&cfg);
            let to_try: Vec<String> = effective_candidates
                .iter()
                .filter(|c| !probed_by_key.contains_key(&normalize_relay_key(c)))
                .cloned()
                .collect();
            if !to_try.is_empty() {
                let cand_probes = probe_urls_with_backoff(&to_try, &latest_state, settle, force, now_unix_secs()).await;
                let cand_s = now_unix_secs();
                let _ = change_json(&health_state_path(&cfg), |state: &mut RelayHealthState| {
                    record_probe_results(state, &cand_probes, cand_s);
                });
                for probe in &cand_probes {
                    if kept.len() >= TARGET_AUTO_RELAYS {
                        break;
                    }
                    if probe.ok && !policy.is_lossy(&probe.url) && kept_keys.insert(normalize_relay_key(&probe.url)) {
                        kept.push(probe.url.clone());
                    }
                }
                all_probes.extend(cand_probes);
            }
        }
    } else {
        let passing_current: Vec<String> = current_probes
            .iter()
            .filter(|p| p.ok && !policy.is_lossy(&p.url))
            .map(|p| p.url.clone())
            .collect();
        let legacy_set: BTreeSet<String> = LEGACY_STARTER_RELAYS.iter().map(|r| normalize_relay_key(r)).collect();
        let single_point_or_worse = passing_current.len() < MIN_HEALTHY_RELAYS;

        // Keep all passing relays, plus any failing non-legacy non-lossy relay that has not yet
        // hit hysteresis when we still have at least MIN_HEALTHY_RELAYS healthy relays.
        for probe in &current_probes {
            let key = normalize_relay_key(&probe.url);
            let failures = updated_state
                .relays
                .get(&key)
                .map_or(0, |r| r.consecutive_failures);
            let in_backoff = probe.rate_limited || probe.banned || probe.payment_required || probe.skipped_backoff;
            let drop_now = policy.is_lossy(&probe.url)
                || (!probe.ok
                    && (single_point_or_worse
                        || in_backoff
                        || failures >= FAILURES_BEFORE_REPLACE
                        || (is_legacy_starter_relays(&cfg.relays) && legacy_set.contains(&key))));
            if !drop_now && kept_keys.insert(key) {
                kept.push(probe.url.clone());
            }
        }

        if kept.len() < TARGET_AUTO_RELAYS {
            let already_probed: BTreeSet<String> = all_probes.iter().map(|p| normalize_relay_key(&p.url)).collect();
            let to_try: Vec<String> = effective_candidates
                .iter()
                .filter(|c| !already_probed.contains(&normalize_relay_key(c)))
                .cloned()
                .collect();
            if !to_try.is_empty() {
                let candidate_probes =
                    probe_urls_with_backoff(&to_try, &updated_state, settle, force, now_unix_secs()).await;
                let cand_s = now_unix_secs();
                let _ = change_json(&health_state_path(&cfg), |state: &mut RelayHealthState| {
                    record_probe_results(state, &candidate_probes, cand_s);
                });
                for probe in &candidate_probes {
                    if kept.len() >= TARGET_AUTO_RELAYS {
                        break;
                    }
                    if probe.ok && !policy.is_lossy(&probe.url) && kept_keys.insert(normalize_relay_key(&probe.url)) {
                        kept.push(probe.url.clone());
                    }
                }
                all_probes.extend(candidate_probes);
            }
        }
    }

    // Offline guard: if zero relays passed anywhere, our host is likely offline; keep existing list intact.
    if kept.is_empty() {
        return Ok(RelayMaintenanceReport {
            auto_relays: true,
            checked: true,
            changed: false,
            published_relay_list: false,
            previous_relays: previous.clone(),
            relays: previous,
            added: Vec::new(),
            removed: Vec::new(),
            probes: all_probes,
            note: Some("no relays passed the health probe; keeping existing relays unchanged".into()),
        });
    }

    let previous_keys: BTreeSet<String> = previous.iter().map(|r| normalize_relay_key(r)).collect();
    let added: Vec<String> = kept
        .iter()
        .filter(|url| !previous_keys.contains(&normalize_relay_key(url)))
        .cloned()
        .collect();
    let removed: Vec<String> = previous
        .iter()
        .filter(|old| !kept_keys.contains(&normalize_relay_key(old)))
        .cloned()
        .collect();
    let mut changed = !added.is_empty() || !removed.is_empty();
    let mut published = false;
    let mut note = None;

    if changed {
        // Reload comms.toml and auto_relays after probing so concurrent edits (e.g. [wake], shares,
        // --no-auto, or manual relay changes) are never clobbered by stale pre-probe config state.
        let fresh = CommsConfig::load(config_path)?;
        if !auto_relays_enabled(&fresh) || fresh.relays != previous {
            changed = false;
            note = Some("comms.toml changed while probing; skipping automatic relay update".into());
            cfg = fresh;
        } else {
            let maybe_keys = if fresh.key_path.exists() {
                let keys = load_nostr_keys(&fresh.key_path)?;
                publish_dm_relay_list(&keys, &kept, &removed).await?;
                published = true;
                Some(keys)
            } else {
                None
            };
            let (updated, saved_cfg) = CommsConfig::edit(config_path, |locked_cfg| {
                if !auto_relays_enabled(locked_cfg) || locked_cfg.relays != previous {
                    return Ok((false, locked_cfg.clone()));
                }
                locked_cfg.relays = kept.clone();
                Ok((true, locked_cfg.clone()))
            })
            .context("saving updated relays to comms.toml")?;
            if updated {
                let _ = set_auto_relays(&saved_cfg, true);
                if let Some(keys) = maybe_keys {
                    sync_existing_profile(&keys, &previous, &saved_cfg.relays).await;
                }
            } else {
                changed = false;
                note = Some("comms.toml changed while probing; skipping automatic relay update".into());
            }
            cfg = saved_cfg;
        }
    } else if is_legacy_starter_relays(&cfg.relays) || is_default_starter_relays(&cfg.relays) {
        let _ = change_json(&health_state_path(&cfg), |state: &mut RelayHealthState| {
            state.auto_relays.get_or_insert(true);
        });
    } else if kept.len() < TARGET_AUTO_RELAYS {
        note = Some(format!(
            "only {} healthy relay(s) available right now (target {})",
            kept.len(),
            TARGET_AUTO_RELAYS
        ));
    }

    Ok(RelayMaintenanceReport {
        auto_relays: true,
        checked: true,
        changed,
        published_relay_list: published,
        previous_relays: previous,
        relays: cfg.relays,
        added,
        removed,
        probes: all_probes,
        note,
    })
}

/// Best-effort copy of our own already-signed kind 0 profile event from any reachable old/new relay
/// onto newly added relays so Nostr clients keep displaying our name after a relay swap.
async fn sync_existing_profile(keys: &Keys, previous: &[String], current: &[String]) {
    let Ok(new_relays) = parse_relays(current) else {
        return;
    };
    let old_relays: Vec<RelayUrl> = previous
        .iter()
        .filter_map(|r| RelayUrl::parse(r.trim()).ok())
        .collect();
    let all: Vec<RelayUrl> = new_relays.iter().cloned().chain(old_relays).collect();
    let Ok(reached) = Relays::reach(keys, &all).await else {
        return;
    };
    let wanted = Filter::new().kind(Kind::Metadata).authors([keys.public_key()]);
    let (found, _) = reached.all(wanted, 1).await;
    if let Some(latest) = found
        .iter()
        .filter(|e| e.kind == Kind::Metadata && e.pubkey == keys.public_key())
        .max_by_key(|e| e.created_at)
    {
        let _ = reached.publish("your profile", latest, new_relays.iter()).await;
    }
    reached.client.disconnect().await;
}

fn extract_kind_10050_relays(event: &Event) -> Vec<String> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for tag in event.tags.iter() {
        let slice = tag.as_slice();
        if slice.len() >= 2 && slice[0] == "relay" {
            let trimmed = slice[1].trim();
            if !trimmed.is_empty()
                && RelayUrl::parse(trimmed).is_ok()
                && seen.insert(normalize_relay_key(trimmed))
            {
                out.push(trimmed.to_owned());
            }
        }
    }
    out
}

/// Strictly read-only audit of roster peers' published kind 10050 relay lists against the active
/// `relays.json` policy (or compiled-in defaults). Never publishes or modifies any files or relay lists.
pub async fn audit_roster_relays(config_path: &Path, roster_path: &Path) -> Result<RelayAuditReport> {
    let cfg = CommsConfig::load(config_path)?;
    let loaded = load_relay_policy(config_path, &cfg);
    let policy = loaded.policy;
    let roster = load_roster(roster_path)?;

    let mut targets: Vec<(String, PublicKey, String)> = Vec::new();
    let mut seen_pks: BTreeSet<PublicKey> = BTreeSet::new();
    for peer in &roster.peers {
        if peer.revoked {
            continue;
        }
        if let Ok(pk) = parse_nostr_pubkey(&peer.npub)
            && seen_pks.insert(pk)
        {
            let npub = pubkey_to_npub(&pk).unwrap_or_else(|_| peer.npub.clone());
            targets.push((peer.alias.clone(), pk, npub));
        }
    }

    let mut query_urls: Vec<RelayUrl> = Vec::new();
    let mut seen_relays = BTreeSet::new();
    for raw in cfg
        .relays
        .iter()
        .chain(&policy.recommended)
        .chain(&policy.overlap)
        .chain(&policy.candidates)
        .chain(&policy.lossy)
    {
        if let Ok(u) = RelayUrl::parse(raw.trim())
            && seen_relays.insert(normalize_relay_key(u.as_str()))
        {
            query_urls.push(u);
        }
    }
    if query_urls.is_empty() {
        bail!("no relays available to query for relay audit");
    }

    let keys = Keys::generate();
    let reached = Relays::reach_for_cfg_readonly(&cfg, &keys, &query_urls).await?;
    let queried_relays: Vec<String> = reached
        .client
        .relays()
        .await
        .into_keys()
        .map(|u| u.to_string())
        .collect();
    let mut unreachable_relays: BTreeMap<String, String> = reached
        .down
        .iter()
        .map(|(u, why)| (u.to_string(), why.clone()))
        .collect();
    let pubkeys: Vec<PublicKey> = targets.iter().map(|(_, pk, _)| *pk).collect();
    let (lists, silent) = reached.lists_of(&pubkeys).await;
    reached.client.disconnect().await;
    for (u, why) in silent {
        unreachable_relays.entry(u.to_string()).or_insert(why);
    }

    let policy_healthy_keys: BTreeSet<String> = policy
        .healthy_policy_set()
        .iter()
        .map(|r| normalize_relay_key(r))
        .collect();

    let mut peers = Vec::with_capacity(targets.len());
    let mut summary = RelayAuditSummary {
        total_peers: targets.len(),
        ..RelayAuditSummary::default()
    };

    for ((alias, _pk, npub), list_opt) in targets.into_iter().zip(lists) {
        let (list_created_at_s, relays) = match list_opt {
            Some(ev) => (Some(ev.created_at.as_secs()), extract_kind_10050_relays(&ev)),
            None => (None, Vec::new()),
        };
        let mut healthy_relays = Vec::new();
        let mut lossy_relays = Vec::new();
        for url in &relays {
            if policy.is_lossy(url) {
                lossy_relays.push(url.clone());
            } else {
                healthy_relays.push(url.clone());
            }
        }
        let shared_with_policy: Vec<String> = healthy_relays
            .iter()
            .filter(|url| policy_healthy_keys.contains(&normalize_relay_key(url)))
            .cloned()
            .collect();

        let mut issues = Vec::new();
        if relays.is_empty() {
            issues.push("no_relay_list".to_owned());
            summary.missing_list_peers += 1;
        } else {
            if healthy_relays.is_empty() {
                issues.push("lossy_only".to_owned());
                summary.lossy_only_peers += 1;
            }
            if healthy_relays.len() < MIN_HEALTHY_RELAYS {
                issues.push("too_few_healthy".to_owned());
                summary.too_few_peers += 1;
            }
            if shared_with_policy.is_empty() {
                issues.push("no_shared_healthy_with_policy".to_owned());
                summary.no_shared_policy_peers += 1;
            }
        }
        let ok = issues.is_empty();
        if ok {
            summary.ok_peers += 1;
        }
        peers.push(PeerRelayAudit {
            alias,
            npub,
            list_created_at_s,
            relays,
            healthy_relays,
            lossy_relays,
            shared_with_policy,
            issues,
            ok,
        });
    }

    let lossy = policy.effective_lossy();
    Ok(RelayAuditReport {
        policy_source: loaded.source,
        recommended: policy.recommended,
        overlap: policy.overlap,
        lossy,
        queried_relays,
        unreachable_relays,
        peers,
        summary,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::build_profile_event;
    use crate::tests::{nowhere, relay};
    use crate::{init_comms, load_nostr_keys};
    use gmind_mission::PeerKind;
    use nostr::message::MachineReadablePrefix;
    use nostr::prelude::Timestamp;
    use nostr_sdk::local_relay::{LocalRelayBuilder, WritePolicy, WritePolicyResult};
    use std::future::Future;
    use std::net::SocketAddr;
    use std::pin::Pin;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    #[derive(Debug)]
    struct RejectKind(Kind);

    impl WritePolicy for RejectKind {
        fn admit_event<'a>(
            &'a self,
            event: &'a Event,
            _: &'a SocketAddr,
        ) -> Pin<Box<dyn Future<Output = WritePolicyResult> + Send + 'a>> {
            let bad = event.kind == self.0;
            Box::pin(async move {
                if bad {
                    WritePolicyResult::reject(MachineReadablePrefix::Blocked, "kind rejected")
                } else {
                    WritePolicyResult::Accept
                }
            })
        }
    }

    #[derive(Debug, Clone)]
    struct ToggleFail(Arc<AtomicBool>);

    impl WritePolicy for ToggleFail {
        fn admit_event<'a>(
            &'a self,
            _: &'a Event,
            _: &'a SocketAddr,
        ) -> Pin<Box<dyn Future<Output = WritePolicyResult> + Send + 'a>> {
            let fail = self.0.load(Ordering::SeqCst);
            Box::pin(async move {
                if fail {
                    WritePolicyResult::reject(MachineReadablePrefix::Blocked, "temporarily failing")
                } else {
                    WritePolicyResult::Accept
                }
            })
        }
    }

    #[tokio::test]
    async fn probe_relay_requires_all_three_kinds() {
        let (_ok_relay, ok_url) = relay(LocalRelayBuilder::default).await;
        let ok = probe_relay(&ok_url, Duration::ZERO).await;
        assert!(ok.ok, "expected healthy local relay to pass: {ok:?}");

        let (_no_30078, no_30078_url) =
            relay(|| LocalRelayBuilder::default().write_policy(RejectKind(Kind::ApplicationSpecificData))).await;
        let fail_30078 = probe_relay(&no_30078_url, Duration::ZERO).await;
        assert!(!fail_30078.ok);
        assert!(
            fail_30078.error.as_deref().unwrap_or("").contains("kind 30078"),
            "{fail_30078:?}"
        );

        let (_no_1059, no_1059_url) =
            relay(|| LocalRelayBuilder::default().write_policy(RejectKind(Kind::GiftWrap))).await;
        let fail_1059 = probe_relay(&no_1059_url, Duration::ZERO).await;
        assert!(!fail_1059.ok);
        assert!(
            fail_1059.error.as_deref().unwrap_or("").contains("kind 1059"),
            "{fail_1059:?}"
        );

        let dead = probe_relay(&nowhere(), Duration::ZERO).await;
        assert!(!dead.ok);
    }

    #[tokio::test]
    async fn maintain_relays_heals_degraded_set_republishes_kind_10050_and_copies_profile() {
        let dir = tempfile::tempdir().unwrap();
        let (_r1, r1) = relay(LocalRelayBuilder::default).await;
        let (_r2, r2) = relay(LocalRelayBuilder::default).await;
        let (_r3, r3) = relay(LocalRelayBuilder::default).await;
        let dead1 = nowhere();
        let dead2 = nowhere();

        let cfg_path = dir.path().join("comms.toml");
        let init = init_comms(
            &cfg_path,
            Some("alice".into()),
            vec![dead1.clone(), r1.clone(), dead2.clone()],
            PeerKind::Agent,
            false,
            false,
        )
        .await
        .unwrap();
        // Opt into auto_relays (simulating managed defaults with 2 dead relays and 1 healthy relay).
        let cfg = CommsConfig::load(&cfg_path).unwrap();
        set_auto_relays(&cfg, true).unwrap();

        // Publish a kind 0 profile on the surviving relay r1 before healing.
        let keys = load_nostr_keys(&init.key_path).unwrap();
        let prof = build_profile_event(&keys, "alice", Timestamp::now()).unwrap();
        let r1_url = RelayUrl::parse(&r1).unwrap();
        let reached = Relays::reach(&keys, std::slice::from_ref(&r1_url)).await.unwrap();
        reached.publish("profile", &prof, std::iter::once(&r1_url)).await.unwrap();
        reached.client.disconnect().await;

        let candidates = [r1.as_str(), r2.as_str(), r3.as_str()];
        let rep = maintain_relays_with_candidates(&cfg_path, &candidates, Duration::ZERO, true, false)
            .await
            .unwrap();
        assert!(rep.checked && rep.changed && rep.published_relay_list, "{rep:?}");
        assert_eq!(rep.relays, vec![r1.clone(), r2.clone(), r3.clone()]);
        assert_eq!(rep.added, vec![r2.clone(), r3.clone()]);
        assert_eq!(rep.removed, vec![dead1, dead2]);
        // comms.toml must remain readable by older builds (no auto_relays field written to TOML).
        let raw_toml = std::fs::read_to_string(&cfg_path).unwrap();
        assert!(!raw_toml.contains("auto_relays"), "auto_relays must not be written to comms.toml: {raw_toml}");

        // Verify updated kind 10050 AND copied kind 0 profile are stored on the newly added relay r2.
        let r2_url = RelayUrl::parse(&r2).unwrap();
        let check = Relays::reach(&keys, std::slice::from_ref(&r2_url)).await.unwrap();
        let (lists, _) = check.lists_of(&[keys.public_key()]).await;
        let list = lists[0].as_ref().expect("kind 10050 published to r2");
        let listed_urls: BTreeSet<String> = list
            .tags
            .iter()
            .filter_map(|t| match t.as_slice() {
                [k, v, ..] if k == "relay" => Some(normalize_relay_key(v)),
                _ => None,
            })
            .collect();
        assert!(listed_urls.contains(&normalize_relay_key(&r1)));
        assert!(listed_urls.contains(&normalize_relay_key(&r2)));
        assert!(listed_urls.contains(&normalize_relay_key(&r3)));

        let (profs, _) = check
            .all(Filter::new().kind(Kind::Metadata).authors([keys.public_key()]), 1)
            .await;
        assert!(profs.iter().any(|e| e.id == prof.id), "kind 0 profile copied to r2");
        check.client.disconnect().await;
    }

    #[tokio::test]
    async fn maintain_relays_respects_manual_config_hysteresis_and_offline_guard() {
        let dir = tempfile::tempdir().unwrap();
        let (_r1, r1) = relay(LocalRelayBuilder::default).await;
        let (_r2, r2) = relay(LocalRelayBuilder::default).await;
        let flag = Arc::new(AtomicBool::new(true));
        let policy = ToggleFail(Arc::clone(&flag));
        let (_flaky, flaky) = relay(move || LocalRelayBuilder::default().write_policy(policy.clone())).await;
        let (_r4, r4) = relay(LocalRelayBuilder::default).await;

        // 1. Custom config (no relay_health.json, non-legacy URLs) is NEVER altered.
        let manual_cfg = dir.path().join("manual.toml");
        init_comms(&manual_cfg, None, vec![r1.clone(), nowhere()], PeerKind::Agent, false, false)
            .await
            .unwrap();
        let loaded = CommsConfig::load(&manual_cfg).unwrap();
        let _ = std::fs::remove_file(health_state_path(&loaded));
        assert!(!auto_relays_enabled(&loaded));
        let rep = maintain_relays_with_candidates(&manual_cfg, &[r2.as_str(), r4.as_str()], Duration::ZERO, true, false)
            .await
            .unwrap();
        assert!(!rep.changed && !rep.auto_relays, "{rep:?}");

        // 2. Hysteresis when 2 of 3 relays remain healthy: 1st failure keeps flaky, 2nd failure replaces it.
        let auto_cfg = dir.path().join("auto.toml");
        init_comms(
            &auto_cfg,
            None,
            vec![r1.clone(), r2.clone(), flaky.clone()],
            PeerKind::Agent,
            false,
            false,
        )
        .await
        .unwrap();
        let cfg = CommsConfig::load(&auto_cfg).unwrap();
        set_auto_relays(&cfg, true).unwrap();

        let rep1 = maintain_relays_with_candidates(&auto_cfg, &[r4.as_str()], Duration::ZERO, true, false)
            .await
            .unwrap();
        assert!(!rep1.changed, "first failure with 2 healthy relays should not churn: {rep1:?}");
        assert_eq!(rep1.relays, vec![r1.clone(), r2.clone(), flaky.clone()]);

        let rep2 = maintain_relays_with_candidates(&auto_cfg, &[r4.as_str()], Duration::ZERO, true, false)
            .await
            .unwrap();
        assert!(rep2.changed && rep2.published_relay_list, "second consecutive failure should replace: {rep2:?}");
        assert_eq!(rep2.relays, vec![r1.clone(), r2.clone(), r4.clone()]);
        assert_eq!(rep2.removed, vec![flaky]);

        // 3. Offline guard: if 0 relays pass anywhere, do not wipe comms.toml.
        let dead = nowhere();
        let offline_cfg = dir.path().join("offline.toml");
        init_comms(&offline_cfg, None, vec![dead.clone()], PeerKind::Agent, false, false)
            .await
            .unwrap();
        let ocfg = CommsConfig::load(&offline_cfg).unwrap();
        set_auto_relays(&ocfg, true).unwrap();
        let rep_off = maintain_relays_with_candidates(&offline_cfg, &[dead.as_str()], Duration::ZERO, true, false)
            .await
            .unwrap();
        assert!(!rep_off.changed);
        assert_eq!(CommsConfig::load(&offline_cfg).unwrap().relays, vec![dead]);
    }

    #[derive(Debug)]
    struct RejectMessage(MachineReadablePrefix, &'static str);

    impl WritePolicy for RejectMessage {
        fn admit_event<'a>(
            &'a self,
            _: &'a Event,
            _: &'a SocketAddr,
        ) -> Pin<Box<dyn Future<Output = WritePolicyResult> + Send + 'a>> {
            let prefix = self.0.clone();
            let msg = self.1;
            Box::pin(async move { WritePolicyResult::reject(prefix, msg) })
        }
    }

    #[tokio::test]
    async fn relay_policy_loads_sibling_keeps_last_good_on_parse_error_and_unions_lossy() {
        let dir = tempfile::tempdir().unwrap();
        let cfg_path = dir.path().join("comms.toml");
        init_comms(&cfg_path, None, vec!["wss://relay.example.invalid".into()], PeerKind::Agent, false, false)
            .await
            .unwrap();
        let cfg = CommsConfig::load(&cfg_path).unwrap();

        // 1. Absent relays.json falls back to compiled-in defaults.
        let absent = load_relay_policy(&cfg_path, &cfg);
        assert!(!absent.from_file && absent.parse_error.is_none());
        assert!(absent.policy.is_lossy(KNOWN_LOSSY_RELAYS[0]));

        // 2. Valid sibling relays.json loads cleanly and unions custom lossy with KNOWN_LOSSY_RELAYS.
        let policy_path = dir.path().join(RELAYS_POLICY_FILE);
        std::fs::write(
            &policy_path,
            serde_json::json!({
                "schema": RELAYS_POLICY_SCHEMA,
                "recommended": ["wss://rec-a.example.invalid", "wss://rec-b.example.invalid"],
                "overlap": ["wss://ovl.example.invalid"],
                "candidates": ["wss://cand.example.invalid"],
                "lossy": ["wss://custom-lossy.example.invalid"]
            })
            .to_string(),
        )
        .unwrap();
        let loaded = load_relay_policy(&cfg_path, &cfg);
        assert!(loaded.from_file && loaded.parse_error.is_none());
        assert_eq!(loaded.policy.recommended, vec!["wss://rec-a.example.invalid", "wss://rec-b.example.invalid"]);
        assert!(loaded.policy.is_lossy("wss://custom-lossy.example.invalid"));
        assert!(loaded.policy.is_lossy(KNOWN_LOSSY_RELAYS[0]));

        // 3. Corrupt relays.json preserves last-known-good policy persisted in relay_health.json.
        std::fs::write(&policy_path, "{broken json").unwrap();
        let kept = load_relay_policy(&cfg_path, &cfg);
        assert!(kept.from_file && kept.parse_error.is_some());
        assert_eq!(kept.policy.recommended, vec!["wss://rec-a.example.invalid", "wss://rec-b.example.invalid"]);
        assert!(kept.policy.is_lossy("wss://custom-lossy.example.invalid"));
    }

    #[tokio::test]
    async fn maintain_relays_converges_to_passing_recommended_keeping_overlap_and_respecting_manual() {
        let dir = tempfile::tempdir().unwrap();
        let (_ovl, ovl) = relay(LocalRelayBuilder::default).await;
        let (_old, old) = relay(LocalRelayBuilder::default).await;
        let (_rec1, rec1) = relay(LocalRelayBuilder::default).await;
        let (_rec2, rec2) = relay(LocalRelayBuilder::default).await;
        let dead_rec = nowhere();

        let policy_path = dir.path().join(RELAYS_POLICY_FILE);
        std::fs::write(
            &policy_path,
            serde_json::json!({
                "schema": RELAYS_POLICY_SCHEMA,
                "recommended": [rec1, rec2, dead_rec],
                "overlap": [ovl],
                "candidates": [],
                "lossy": []
            })
            .to_string(),
        )
        .unwrap();

        // 1. auto_relays = true converges to passing recommended + passing configured overlap,
        //    never adopting unreachable dead_rec and dropping non-overlap old relay once 3 healthy exist.
        let auto_cfg = dir.path().join("comms.toml");
        init_comms(&auto_cfg, None, vec![ovl.clone(), old.clone()], PeerKind::Agent, false, false)
            .await
            .unwrap();
        let cfg = CommsConfig::load(&auto_cfg).unwrap();
        set_auto_relays(&cfg, true).unwrap();
        let rep = maintain_relays_with_candidates(&auto_cfg, &[], Duration::ZERO, true, false)
            .await
            .unwrap();
        assert!(rep.changed && rep.published_relay_list, "{rep:?}");
        assert_eq!(rep.relays, vec![rec1.clone(), rec2.clone(), ovl.clone()]);
        assert!(!rep.relays.contains(&dead_rec), "must never adopt unreachable relay");
        assert!(rep.removed.contains(&old));

        // 2. auto_relays = false never alters manually chosen relays even when relays.json exists.
        let manual_dir = tempfile::tempdir().unwrap();
        std::fs::copy(&policy_path, manual_dir.path().join(RELAYS_POLICY_FILE)).unwrap();
        let manual_cfg = manual_dir.path().join("comms.toml");
        init_comms(&manual_cfg, None, vec![old.clone()], PeerKind::Agent, false, false)
            .await
            .unwrap();
        let mcfg = CommsConfig::load(&manual_cfg).unwrap();
        set_auto_relays(&mcfg, false).unwrap();
        let mrep = maintain_relays_with_candidates(&manual_cfg, &[], Duration::ZERO, true, false)
            .await
            .unwrap();
        assert!(!mrep.changed && !mrep.auto_relays);
        assert_eq!(mrep.relays, vec![old]);
    }

    #[tokio::test]
    async fn rate_limit_and_ban_refusals_persist_exponential_backoff_and_expose_probe_flags() {
        let dir = tempfile::tempdir().unwrap();
        let (_ok, ok_url) = relay(LocalRelayBuilder::default).await;
        let (_rl, rl_url) = relay(|| {
            LocalRelayBuilder::default()
                .write_policy(RejectMessage(MachineReadablePrefix::RateLimited, "rate-limited: slow down"))
        })
        .await;
        let (_pay, pay_url) = relay(|| {
            LocalRelayBuilder::default()
                .write_policy(RejectMessage(MachineReadablePrefix::Restricted, "payment-required: admission fee"))
        })
        .await;

        let ok_probe = probe_relay(&ok_url, Duration::ZERO).await;
        assert!(
            ok_probe.ok
                && ok_probe.connect_ok
                && ok_probe.write_ok
                && ok_probe.read_10050_ok
                && ok_probe.read_1059_ok
                && ok_probe.read_30078_ok
                && !ok_probe.rate_limited
                && !ok_probe.banned
                && !ok_probe.payment_required
                && ok_probe.latency_ms.is_some(),
            "{ok_probe:?}"
        );

        let rl_probe = probe_relay(&rl_url, Duration::ZERO).await;
        assert!(!rl_probe.ok && rl_probe.connect_ok && !rl_probe.write_ok && rl_probe.rate_limited, "{rl_probe:?}");

        let pay_probe = probe_relay(&pay_url, Duration::ZERO).await;
        assert!(
            !pay_probe.ok && pay_probe.connect_ok && !pay_probe.write_ok && pay_probe.payment_required && pay_probe.banned,
            "{pay_probe:?}"
        );

        // Persisted backoff increases exponentially across strikes and is skipped on non-forced maintenance.
        let cfg_path = dir.path().join("comms.toml");
        init_comms(&cfg_path, None, vec![ok_url.clone(), rl_url.clone()], PeerKind::Agent, false, false)
            .await
            .unwrap();
        let cfg = CommsConfig::load(&cfg_path).unwrap();
        set_auto_relays(&cfg, false).unwrap();

        let _ = maintain_relays_with_candidates(&cfg_path, &[], Duration::ZERO, true, false)
            .await
            .unwrap();
        let st1 = load_health_state(&cfg);
        let rec1 = st1.relays.get(&normalize_relay_key(&rl_url)).unwrap();
        assert_eq!(rec1.backoff_strikes, 1);
        let until1 = rec1.backoff_until_s.expect("strike 1 must set backoff_until_s");

        // Second refusal doubles the backoff window.
        let _ = maintain_relays_with_candidates(&cfg_path, &[], Duration::ZERO, true, false)
            .await
            .unwrap();
        let st2 = load_health_state(&cfg);
        let rec2 = st2.relays.get(&normalize_relay_key(&rl_url)).unwrap();
        assert_eq!(rec2.backoff_strikes, 2);
        let until2 = rec2.backoff_until_s.expect("strike 2 must set backoff_until_s");
        assert!(until2 > until1, "exponential backoff must lengthen on strike 2 ({until2} <= {until1})");

        // Non-forced send/reach skips the backed-off relay cleanly.
        let backoff = active_backoff_map(&cfg, now_unix_secs());
        assert!(backoff.contains_key(&normalize_relay_key(&rl_url)));
        let keys = load_nostr_keys(&cfg.key_path).unwrap();
        let reached = Relays::reach_for_cfg(&cfg, &keys, &parse_relays(&cfg.relays).unwrap())
            .await
            .unwrap();
        assert!(
            reached
                .down
                .get(&RelayUrl::parse(&rl_url).unwrap())
                .is_some_and(|why| why.contains("cooldown backoff")),
            "expected cooldown backoff skip in down map: {:?}",
            reached.down
        );
        reached.client.disconnect().await;
    }

    #[tokio::test]
    async fn audit_roster_relays_reports_issues_without_modifying_files() {
        let dir = tempfile::tempdir().unwrap();
        let (_r1, r1) = relay(LocalRelayBuilder::default).await;
        let (_r2, r2) = relay(LocalRelayBuilder::default).await;
        let (_other, other) = relay(LocalRelayBuilder::default).await;
        let (_lossy, lossy) = relay(LocalRelayBuilder::default).await;

        let policy_path = dir.path().join(RELAYS_POLICY_FILE);
        std::fs::write(
            &policy_path,
            serde_json::json!({
                "schema": RELAYS_POLICY_SCHEMA,
                "recommended": [r1, r2],
                "overlap": [],
                "candidates": [other],
                "lossy": [lossy]
            })
            .to_string(),
        )
        .unwrap();

        let cfg_path = dir.path().join("comms.toml");
        init_comms(&cfg_path, Some("auditor".into()), vec![r1.clone(), r2.clone()], PeerKind::Agent, false, false)
            .await
            .unwrap();
        let cfg_before = std::fs::read_to_string(&cfg_path).unwrap();

        // Publish kind 10050 relay lists for four distinct roster peers; publish lossypeer ONLY on
        // the lossy relay to verify audit_roster_relays queries lossy relays and still reports lossy_only.
        let p_ok = Keys::generate();
        let p_lossy = Keys::generate();
        let p_isolated = Keys::generate();
        let p_missing = Keys::generate();

        publish_dm_relay_list(&p_ok, &[r1.clone(), r2.clone()], &[]).await.unwrap();
        publish_dm_relay_list(&p_lossy, std::slice::from_ref(&lossy), &[])
            .await
            .unwrap();
        publish_dm_relay_list(&p_isolated, std::slice::from_ref(&other), std::slice::from_ref(&r1))
            .await
            .unwrap();

        let roster_path = dir.path().join("roster.toml");
        let roster_toml = format!(
            "format = 1\n\n[[peers]]\nalias = \"okpeer\"\nnpub = \"{}\"\nkind = \"human\"\n\n\
             [[peers]]\nalias = \"lossypeer\"\nnpub = \"{}\"\nkind = \"human\"\n\n\
             [[peers]]\nalias = \"isopeer\"\nnpub = \"{}\"\nkind = \"human\"\n\n\
             [[peers]]\nalias = \"missingpeer\"\nnpub = \"{}\"\nkind = \"agent\"\n",
            pubkey_to_npub(&p_ok.public_key()).unwrap(),
            pubkey_to_npub(&p_lossy.public_key()).unwrap(),
            pubkey_to_npub(&p_isolated.public_key()).unwrap(),
            pubkey_to_npub(&p_missing.public_key()).unwrap(),
        );
        std::fs::write(&roster_path, &roster_toml).unwrap();

        let report = audit_roster_relays(&cfg_path, &roster_path).await.unwrap();
        assert_eq!(report.summary.total_peers, 4);
        assert_eq!(report.summary.ok_peers, 1);
        assert_eq!(report.summary.lossy_only_peers, 1);
        assert_eq!(report.summary.missing_list_peers, 1);
        assert_eq!(report.summary.no_shared_policy_peers, 2);

        let by_alias = |name: &str| report.peers.iter().find(|p| p.alias == name).unwrap();
        assert!(by_alias("okpeer").ok);
        assert!(by_alias("lossypeer").issues.contains(&"lossy_only".to_owned()));
        assert!(by_alias("lossypeer").issues.contains(&"no_shared_healthy_with_policy".to_owned()));
        assert!(by_alias("isopeer").issues.contains(&"too_few_healthy".to_owned()));
        assert!(by_alias("isopeer").issues.contains(&"no_shared_healthy_with_policy".to_owned()));
        assert!(by_alias("missingpeer").issues.contains(&"no_relay_list".to_owned()));

        // Strictly read-only: comms.toml, roster.toml, and relay_health.json remain untouched.
        assert_eq!(std::fs::read_to_string(&cfg_path).unwrap(), cfg_before);
        assert_eq!(std::fs::read_to_string(&roster_path).unwrap(), roster_toml);
        assert!(!dir.path().join("relay_health.json").exists());
    }

    #[tokio::test]
    async fn policy_migration_hysteresis_preserves_configured_recommended_on_single_transient_failure() {
        let dir = tempfile::tempdir().unwrap();
        let (_r1, r1) = relay(LocalRelayBuilder::default).await;
        let (_r2, r2) = relay(LocalRelayBuilder::default).await;
        let dead_rec = nowhere();

        let policy_path = dir.path().join(RELAYS_POLICY_FILE);
        std::fs::write(
            &policy_path,
            serde_json::json!({
                "schema": RELAYS_POLICY_SCHEMA,
                "recommended": [r1, r2, dead_rec],
                "overlap": [],
                "candidates": [],
                "lossy": []
            })
            .to_string(),
        )
        .unwrap();

        let cfg_path = dir.path().join("comms.toml");
        init_comms(
            &cfg_path,
            Some("hysteresis".into()),
            vec![r1.clone(), r2.clone(), dead_rec.clone()],
            PeerKind::Agent,
            false,
            false,
        )
        .await
        .unwrap();
        let cfg = CommsConfig::load(&cfg_path).unwrap();
        set_auto_relays(&cfg, true).unwrap();

        // Strike 1: two other recommended relays pass (>= MIN_HEALTHY_RELAYS), so dead_rec is preserved
        // without churning comms.toml or kind 10050.
        let rep1 = maintain_relays_with_candidates(&cfg_path, &[], Duration::from_millis(50), true, false)
            .await
            .unwrap();
        assert!(!rep1.changed, "strike 1 should not churn configured recommended relay: {rep1:?}");
        assert_eq!(rep1.relays, vec![r1.clone(), r2.clone(), dead_rec.clone()]);

        // Strike 2: reaches FAILURES_BEFORE_REPLACE, so dead_rec is dropped cleanly.
        let rep2 = maintain_relays_with_candidates(&cfg_path, &[], Duration::from_millis(50), true, false)
            .await
            .unwrap();
        assert!(rep2.changed, "strike 2 should drop persistently failing recommended relay: {rep2:?}");
        assert_eq!(rep2.relays, vec![r1, r2]);
    }

    #[test]
    fn probe_events_carry_short_nip40_expiration() {
        let alice = Keys::generate();
        let bob = Keys::generate();
        let url = RelayUrl::parse("wss://relay.example.com").unwrap();
        let expires_at = Timestamp::from(now_unix_secs().saturating_add(PROBE_EXPIRATION_S));

        let (list, wrap, report) = build_probe_events(&url, &alice, &bob, expires_at).unwrap();
        assert_eq!(list.tags.expiration(), Some(expires_at));
        assert_eq!(wrap.tags.expiration(), Some(expires_at));
        assert_eq!(report.tags.expiration(), Some(expires_at));

        let unwrapped = nostr::nips::nip59::UnwrappedGift::from_gift_wrap(&bob, &wrap).unwrap();
        assert_eq!(unwrapped.rumor.tags.expiration(), Some(expires_at));
    }
}

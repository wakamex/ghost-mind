//! Local self-testing relay health probe and automatic relay maintenance for `gmind comms`.
//!
//! Each node verifies relays from its own network using throwaway keys (never linked to the user's
//! Nostr identity) by publishing a kind 10050 relay list, a kind 1059 gift wrap, and a kind 30078
//! addressable report, then fetching all three back on a fresh connection. Relays that say OK but
//! silently drop events fail the check.

use crate::config::{
    CANDIDATE_RELAYS, CommsConfig, LEGACY_STARTER_RELAYS, is_default_starter_relays, is_legacy_starter_relays,
    normalize_relay_key, now_unix_secs,
};
use crate::envelope::change_json;
use crate::{Relays, client_for, load_nostr_keys, parse_relays, publish_dm_relay_list};
use anyhow::{Context, Result};
use futures_util::future::join_all;
use nostr::nips::nip59::GiftWrapBuilder;
use nostr::prelude::{Event, EventBuilder, Filter, FinalizeEvent, FinalizeUnsignedEvent, Keys, Kind, RelayUrl, Tag};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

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
/// Timeout per connection/send/fetch operation during a probe.
const PROBE_TIMEOUT: Duration = Duration::from_secs(8);
/// Default settle delay before reconnecting to verify that a public relay kept what it accepted.
const PUBLIC_PROBE_SETTLE: Duration = Duration::from_millis(1_500);
/// Identifier used on the throwaway kind 30078 probe event.
const PROBE_REPORT_D: &str = "gmind-probe";

/// Result of probing one relay with a full write-and-read-back round trip.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RelayProbe {
    pub url: String,
    pub ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub latency_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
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

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct RelayHealthState {
    checked_at_s: u64,
    /// Persisted outside `comms.toml` (which uses `deny_unknown_fields` on older builds) so
    /// configs remain readable across version upgrades and rollbacks.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    auto_relays: Option<bool>,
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
    let url = match RelayUrl::parse(raw_url.trim()) {
        Ok(u) => u,
        Err(err) => {
            return RelayProbe {
                url: raw_url.trim().to_owned(),
                ok: false,
                latency_ms: None,
                error: Some(format!("invalid relay url: {err}")),
            };
        }
    };
    let clean_url = raw_url.trim().to_owned();
    let began = Instant::now();
    match probe_relay_inner(&url, settle).await {
        Ok(()) => RelayProbe {
            url: clean_url,
            ok: true,
            latency_ms: Some(began.elapsed().as_millis().min(u128::from(u64::MAX)) as u64),
            error: None,
        },
        Err(err) => RelayProbe {
            url: clean_url,
            ok: false,
            latency_ms: None,
            error: Some(err),
        },
    }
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

async fn probe_relay_inner(url: &RelayUrl, settle: Duration) -> Result<(), String> {
    let alice = Keys::generate();
    let bob = Keys::generate();

    let list = EventBuilder::new(Kind::InboxRelays, "")
        .tag(Tag::parse(["relay", url.as_str()]).map_err(|e| e.to_string())?)
        .finalize(&alice)
        .map_err(|e| e.to_string())?;
    let rumor = EventBuilder::new(Kind::PrivateDirectMessage, "relay check")
        .tag(Tag::public_key(bob.public_key()))
        .finalize_unsigned(alice.public_key());
    let wrap = GiftWrapBuilder::new(bob.public_key(), rumor)
        .finalize(&alice)
        .map_err(|e| e.to_string())?;
    let report = EventBuilder::new(Kind::ApplicationSpecificData, "{}")
        .tags([Tag::identifier(PROBE_REPORT_D), Tag::public_key(bob.public_key())])
        .finalize(&alice)
        .map_err(|e| e.to_string())?;

    let writer = connect_one(url, &alice).await?;
    let write_res = async {
        send_one(&writer, &list, "kind 10050").await?;
        send_one(&writer, &wrap, "kind 1059").await?;
        send_one(&writer, &report, "kind 30078").await?;
        Ok::<(), String>(())
    }
    .await;
    writer.shutdown().await;
    write_res?;

    if !settle.is_zero() {
        tokio::time::sleep(settle).await;
    }

    let reader = connect_one(url, &bob).await?;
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

    let mut missing = Vec::new();
    match got_list {
        Ok(events) if events.iter().any(|e| e.id == list.id) => {}
        Ok(_) => missing.push("kind 10050"),
        Err(e) => return Err(format!("fetching kind 10050: {e}")),
    }
    match got_wrap {
        Ok(events) if events.iter().any(|e| e.id == wrap.id) => {}
        Ok(_) => missing.push("kind 1059"),
        Err(e) => return Err(format!("fetching kind 1059: {e}")),
    }
    match got_report {
        Ok(events) if events.iter().any(|e| e.id == report.id) => {}
        Ok(_) => missing.push("kind 30078"),
        Err(e) => return Err(format!("fetching kind 30078: {e}")),
    }
    if !missing.is_empty() {
        return Err(format!("accepted but did not retain {}", missing.join(", ")));
    }
    Ok(())
}

/// Checks configured relays and, when `auto_relays` is active, heals failing relays from the
/// built-in candidate pool and republishes kind 10050. Skips if recently checked unless `force` is true.
pub async fn maintain_relays(
    config_path: &Path,
    force: bool,
    degraded_hint: bool,
) -> Result<RelayMaintenanceReport> {
    maintain_relays_with_candidates(config_path, CANDIDATE_RELAYS, PUBLIC_PROBE_SETTLE, force, degraded_hint).await
}

/// Same as [`maintain_relays`], with injectable candidate pool and settle delay for local tests.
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
    if cfg.relays.is_empty() && (!auto_relays || candidates.is_empty()) {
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

    // Step 1: probe currently configured relays in parallel.
    let current_probes: Vec<RelayProbe> = join_all(cfg.relays.iter().map(|url| probe_relay(url, settle))).await;
    let finished_s = now_unix_secs();
    let updated_state = change_json(&health_state_path(&cfg), |state: &mut RelayHealthState| {
        state.checked_at_s = finished_s;
        for probe in &current_probes {
            let key = normalize_relay_key(&probe.url);
            let rec = state.relays.entry(key).or_default();
            if probe.ok {
                rec.consecutive_failures = 0;
                rec.last_ok_s = Some(finished_s);
                rec.last_error = None;
                rec.last_latency_ms = probe.latency_ms;
            } else {
                rec.consecutive_failures = rec.consecutive_failures.saturating_add(1);
                rec.last_error = probe.error.clone();
            }
        }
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

    let passing_current: Vec<String> = current_probes
        .iter()
        .filter(|p| p.ok)
        .map(|p| p.url.clone())
        .collect();
    let legacy_set: BTreeSet<String> = LEGACY_STARTER_RELAYS.iter().map(|r| normalize_relay_key(r)).collect();
    let single_point_or_worse = passing_current.len() < MIN_HEALTHY_RELAYS;

    // Keep all passing relays, plus any failing non-legacy relay that has not yet hit hysteresis
    // when we still have at least MIN_HEALTHY_RELAYS healthy relays.
    let mut kept: Vec<String> = Vec::new();
    let mut kept_keys: BTreeSet<String> = BTreeSet::new();
    for probe in &current_probes {
        let key = normalize_relay_key(&probe.url);
        let failures = updated_state
            .relays
            .get(&key)
            .map_or(0, |r| r.consecutive_failures);
        let drop_now = !probe.ok
            && (single_point_or_worse
                || failures >= FAILURES_BEFORE_REPLACE
                || (is_legacy_starter_relays(&cfg.relays) && legacy_set.contains(&key)));
        if !drop_now && kept_keys.insert(key) {
            kept.push(probe.url.clone());
        }
    }

    let mut all_probes = current_probes;
    let mut added: Vec<String> = Vec::new();

    if kept.len() < TARGET_AUTO_RELAYS {
        let already_probed: BTreeSet<String> = all_probes.iter().map(|p| normalize_relay_key(&p.url)).collect();
        let to_try: Vec<&str> = candidates
            .iter()
            .copied()
            .filter(|c| !already_probed.contains(&normalize_relay_key(c)))
            .collect();
        if !to_try.is_empty() {
            let candidate_probes: Vec<RelayProbe> = join_all(to_try.iter().map(|url| probe_relay(url, settle))).await;
            let cand_s = now_unix_secs();
            let _ = change_json(&health_state_path(&cfg), |state: &mut RelayHealthState| {
                for probe in &candidate_probes {
                    let key = normalize_relay_key(&probe.url);
                    let rec = state.relays.entry(key).or_default();
                    if probe.ok {
                        rec.consecutive_failures = 0;
                        rec.last_ok_s = Some(cand_s);
                        rec.last_error = None;
                        rec.last_latency_ms = probe.latency_ms;
                    } else {
                        rec.consecutive_failures = rec.consecutive_failures.saturating_add(1);
                        rec.last_error = probe.error.clone();
                    }
                }
            });
            for probe in &candidate_probes {
                if kept.len() >= TARGET_AUTO_RELAYS {
                    break;
                }
                if probe.ok && kept_keys.insert(normalize_relay_key(&probe.url)) {
                    kept.push(probe.url.clone());
                    added.push(probe.url.clone());
                }
            }
            all_probes.extend(candidate_probes);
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
}

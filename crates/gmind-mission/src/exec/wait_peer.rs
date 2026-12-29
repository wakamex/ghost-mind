//! Wait for a peer ship event over `gmind comms` (and/or local `list_ships`):
//! peer mission done or failed, peer at rest, peer within a distance, or peer in a solar system.

use crate::exec::ExecContext;
use crate::exec::laid_cast::{distance_m, is_called};
use crate::exec::pace::up_to;
use crate::resolve::{norm, sub};
use crate::safety::list_ships;
use crate::spar::PeerState;
use anyhow::{Result, bail};
use gmind_client::GhostClient;
use serde_json::{Value, json};
use std::time::Duration;
use tokio::time::Instant;

/// Default timeout (s) for `Step::WaitPeer` when omitted.
pub(crate) const DEFAULT_WAIT_PEER_TIMEOUT_S: u64 = 600;
/// Maximum speed (m/s) considered at rest for a peer ship.
const PEER_AT_REST_MPS: f64 = 1.0;
/// Local watch/safety tick cadence during `wait_peer`.
const LOCAL_POLL: Duration = Duration::from_secs(1);
/// Comms peer-report poll cadence (matches comms active-report pacing without hammering relays).
const COMMS_POLL: Duration = Duration::from_secs(3);
/// Maximum age (ms) for comms `NOW` telemetry (`solar_system_id`, `position`, `speed_mps`) to be
/// treated as live, so a 24 h-retained relay report from an offline peer cannot falsely satisfy
/// `system`, `within_m`, or `at_rest`.
const PEER_TELEMETRY_MAX_AGE_MS: u64 = 120_000;
/// Clock-skew grace (ms) subtracted from wait start time when matching peer mission outcomes.
const OUTCOME_SKEW_MS: u64 = 5_000;

/// Parameters for [`execute_wait_peer`].
pub(crate) struct WaitPeerParams<'a> {
    pub peer: &'a str,
    pub mission: Option<&'a str>,
    pub fail_on_peer_error: bool,
    pub within_m: Option<f64>,
    pub at_rest: bool,
    pub system: Option<&'a str>,
    pub timeout_s: u64,
}

/// Resolves an optional system spec (numeric solar_system_id or system name) via Atlas or `get_map_info`.
async fn resolve_system_id(
    client: &mut impl GhostClient,
    system: &str,
    ctx: &ExecContext<'_>,
) -> Result<u64> {
    let trimmed = system.trim();
    if let Ok(id) = trimmed.parse::<u64>() {
        return Ok(id);
    }
    if let Some(atlas) = ctx.options.atlas.as_ref()
        && let Some(id) = atlas.system_id_by_name(trimmed)
    {
        return Ok(id);
    }
    if let Ok(map) = client.call("get_map_info", json!({"system": trimmed})).await
        && let Some(id) = map["system_id"].as_u64()
    {
        return Ok(id);
    }
    bail!("wait_peer could not resolve system \"{trimmed}\" to a solar_system_id");
}

/// Executes `Step::WaitPeer`: waits until all requested peer conditions hold (combining local
/// `list_ships` with the peer's shared comms ship report) or fails cleanly after `timeout_s`.
pub(crate) async fn execute_wait_peer(
    client: &mut impl GhostClient,
    params: &WaitPeerParams<'_>,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    let peer = params.peer.trim();
    if peer.is_empty() {
        bail!("wait_peer requires a non-empty peer name");
    }
    if params.mission.is_none() && params.within_m.is_none() && !params.at_rest && params.system.is_none() {
        bail!("wait_peer requires at least one condition: mission, within_m, at_rest, or system");
    }
    if let Some(w) = params.within_m
        && (!w.is_finite() || w <= 0.0)
    {
        bail!("wait_peer within_m must be finite and positive");
    }
    let timeout_s = params.timeout_s.max(1);
    let target_system = match params.system {
        Some(sys) => Some(resolve_system_id(client, sys, ctx).await?),
        None => None,
    };

    let messenger = ctx.options.messenger.clone();
    if params.mission.is_some() && messenger.is_none() {
        bail!("wait_peer with mission requires gmind comms");
    }

    let started = Instant::now();
    let deadline = started + Duration::from_secs(timeout_s);
    let started_ms = messenger
        .as_ref()
        .map_or(0, |m| (m.now_s().max(0.0) * 1_000.0) as u64);
    let since_ms = started_ms.saturating_sub(OUTCOME_SKEW_MS);

    let mut last_comms_poll: Option<Instant> = None;
    let mut cached_peer: Option<PeerState> = None;
    let mut last_comms_err: Option<String> = None;

    loop {
        let snap = ctx.look(client, "waiting for peer").await?;

        // 1. Check local grid (`list_ships`) for direct distance / speed / same-system presence.
        let listed = list_ships(client).await.ok();
        let local_ship = listed
            .as_ref()
            .and_then(|v| v["ships"].as_array())
            .and_then(|arr| {
                arr.iter()
                    .filter(|s| s["npc"] != true && is_called(s, peer))
                    .min_by(|a, b| distance_m(a).total_cmp(&distance_m(b)))
            });

        // 2. Refresh peer comms state on cadence whenever comms is configured and needed.
        let need_comms = params.mission.is_some()
            || params.system.is_some()
            || (params.at_rest && local_ship.and_then(|s| s["speed"].as_f64()).is_none())
            || (params.within_m.is_some() && local_ship.is_none());
        let comms_due = last_comms_poll
            .is_none_or(|at| at.elapsed() >= up_to(COMMS_POLL, ctx.options.poll_interval));
        if need_comms && comms_due {
            last_comms_poll = Some(Instant::now());
            if let Some(m) = messenger.as_ref() {
                match m.peer_state(peer).await {
                    Ok(st) => {
                        if st.is_some() {
                            cached_peer = st;
                        }
                        last_comms_err = None;
                    }
                    Err(err) => {
                        last_comms_err = Some(format!("{err:#}"));
                    }
                }
            }
        }

        let now_ms = messenger
            .as_ref()
            .map(|m| (m.now_s() * 1000.0) as u64)
            .unwrap_or(0);
        let fresh_peer = cached_peer.as_ref().filter(|p| {
            now_ms == 0
                || p.observed_ms == 0
                || now_ms.saturating_sub(p.observed_ms) <= PEER_TELEMETRY_MAX_AGE_MS
        });

        let peer_sys = local_ship
            .map(|_| snap.solar_system_id)
            .or_else(|| fresh_peer.and_then(|p| p.solar_system_id));
        let peer_speed = local_ship
            .and_then(|s| s["speed"].as_f64())
            .or_else(|| fresh_peer.and_then(|p| p.speed_mps));
        let peer_dist = local_ship.map(distance_m).or_else(|| {
            let p_state = fresh_peer?;
            if p_state.solar_system_id != Some(snap.solar_system_id) {
                return None;
            }
            Some(norm(sub(p_state.position?, snap.position?)))
        });

        let matched_outcome = params.mission.and_then(|want| {
            let want = want.trim();
            let any = want == "*" || want.eq_ignore_ascii_case("any");
            cached_peer.as_ref()?.outcomes.iter().rev().find(|(ts, gid, _, _)| {
                *ts >= since_ms && (any || gid.eq_ignore_ascii_case(want))
            })
        });

        if let Some((_, gid, false, err)) = matched_outcome
            && params.fail_on_peer_error
        {
            bail!(
                "wait_peer: peer \"{peer}\" mission \"{gid}\" failed: {}",
                err.as_deref().unwrap_or("goal failed")
            );
        }

        let mission_ok = params.mission.is_none() || matched_outcome.is_some();
        let system_ok = target_system.is_none_or(|want| peer_sys == Some(want));
        let within_ok = params.within_m.is_none_or(|max_m| peer_dist.is_some_and(|d| d <= max_m));
        let rest_ok = !params.at_rest || peer_speed.is_some_and(|spd| spd <= PEER_AT_REST_MPS);

        if mission_ok && system_ok && within_ok && rest_ok {
            let summary = json!({
                "peer": peer,
                "elapsed_s": (started.elapsed().as_secs_f64() * 10.0).round() / 10.0,
                "distance_m": peer_dist.map(f64::round),
                "speed_mps": peer_speed.map(|s| (s * 100.0).round() / 100.0),
                "solar_system_id": peer_sys,
                "mission_outcome": matched_outcome.map(|(ts, gid, ok, err)| json!({
                    "ts_ms": ts,
                    "goal_id": gid,
                    "completed": ok,
                    "error": err,
                })),
            });
            ctx.options.log_decision("wait_peer_done", summary.clone());
            return Ok(summary);
        }

        if Instant::now() >= deadline {
            let mut missing = Vec::new();
            if !mission_ok {
                missing.push(format!("mission \"{}\"", params.mission.unwrap_or("")));
            }
            if !system_ok {
                missing.push(format!(
                    "system {} (seen: {:?})",
                    params.system.unwrap_or(""),
                    peer_sys
                ));
            }
            if !within_ok {
                missing.push(format!(
                    "within {:.0} m (seen: {:?})",
                    params.within_m.unwrap_or(0.0),
                    peer_dist.map(f64::round)
                ));
            }
            if !rest_ok {
                missing.push(format!("at_rest (seen speed: {:?})", peer_speed));
            }
            let err_note = last_comms_err
                .as_deref()
                .map(|e| format!("; last comms error: {e}"))
                .unwrap_or_default();
            bail!(
                "wait_peer timed out after {timeout_s}s waiting for \"{peer}\" ({}){err_note}",
                missing.join(", ")
            );
        }

        let wait = up_to(LOCAL_POLL, ctx.options.poll_interval);
        if !wait.is_zero() {
            ctx.watch(client, &["object_added"], wait, "waiting for peer").await?;
        } else {
            // Zero poll_interval (used in paused-clock tests) still advances the timeout clock.
            #[allow(clippy::disallowed_methods)]
            tokio::time::sleep(LOCAL_POLL).await;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lint::{LintOptions, Severity, lint_mission};
    use crate::mission::parse_mission_doc_str;
    use crate::runner::{RunOptions, run_steps};
    use crate::spar::{Answer, Messenger, Received, parse_peer_state_records};
    use crate::step::parse_mission_str;
    use gmind_client::MockClient;
    use std::collections::VecDeque;
    use std::sync::{Arc, Mutex};

    struct MockPeerMessenger {
        now_s: f64,
        states: Mutex<VecDeque<Option<PeerState>>>,
    }

    impl MockPeerMessenger {
        fn new(now_s: f64, states: Vec<Option<PeerState>>) -> Arc<Self> {
            Arc::new(Self { now_s, states: Mutex::new(states.into()) })
        }
    }

    impl Messenger for MockPeerMessenger {
        fn send<'a>(&'a self, _to: &'a str, _body: &'a str) -> Answer<'a, ()> {
            Box::pin(async { Ok(()) })
        }
        fn received<'a>(&'a self, _from: &'a str, _since_s: u64) -> Answer<'a, Vec<Received>> {
            Box::pin(async { Ok(Vec::new()) })
        }
        fn now_s(&self) -> f64 {
            self.now_s
        }
        fn peer_state<'a>(&'a self, _peer: &'a str) -> Answer<'a, Option<PeerState>> {
            let next = {
                let mut q = self.states.lock().unwrap();
                if q.len() > 1 { q.pop_front().flatten() } else { q.front().cloned().flatten() }
            };
            Box::pin(async move { Ok(next) })
        }
    }

    #[test]
    fn parse_peer_state_records_extracts_newest_ship_state_and_outcomes() {
        let ndjson = "\
{\"ts_ms\":1000,\"name\":\"get_ship_state\",\"result\":{\"solar_system_id\":30001,\"position\":[10.0,20.0,30.0],\"speed\":42.5,\"ship_name\":\"Wingman\"}}\n\
{\"ts_ms\":2000,\"name\":\"get_ship_state\",\"result\":{\"solar_system_id\":30002,\"position\":[100.0,0.0,0.0],\"speed\":0.0,\"ship_name\":\"Wingman\"}}\n\
{\"ts_ms\":2500,\"name\":\"mission_done\",\"payload\":{\"goal_id\":\"hop-1\"}}\n\
{\"ts_ms\":3000,\"name\":\"goal_failed\",\"payload\":{\"goal_id\":\"hop-2\",\"error\":\"blocked\"}}\n";
        let st = parse_peer_state_records(ndjson);
        assert_eq!(st.observed_ms, 3000);
        assert_eq!(st.solar_system_id, Some(30002));
        assert_eq!(st.position, Some([100.0, 0.0, 0.0]));
        assert_eq!(st.speed_mps, Some(0.0));
        assert_eq!(st.ship_name.as_deref(), Some("Wingman"));
        assert_eq!(st.outcomes.len(), 2);
        assert_eq!(st.outcomes[0], (2500, "hop-1".into(), true, None));
        assert_eq!(st.outcomes[1], (3000, "hop-2".into(), false, Some("blocked".into())));
    }

    #[tokio::test(start_paused = true)]
    async fn wait_peer_waits_for_at_rest_within_m_system_and_mission_outcomes() {
        // 1. Peer approaches and stops within 200 m (speed comes from comms when list_ships has speed: null).
        let mut client = MockClient::new();
        crate::runner::tests::seed_safe_space(&mut client);
        client.set_default(
            "get_ship_state",
            json!({"in_space": true, "ball_id": "10", "solar_system_id": 30001, "position": [0.0, 0.0, 0.0], "speed": 0.0}),
        );
        client.set_default(
            "list_ships",
            json!({"ships": [{"ball_id": "20", "name": "Wingman", "pilot_name": "Wingman", "npc": false, "distance": 120.0, "speed": null}]}),
        );
        let moving = PeerState {
            observed_ms: 100_000,
            solar_system_id: Some(30001),
            position: Some([120.0, 0.0, 0.0]),
            speed_mps: Some(45.0),
            ..PeerState::default()
        };
        let stopped = PeerState { speed_mps: Some(0.0), ..moving.clone() };
        let messenger = MockPeerMessenger::new(100.0, vec![Some(moving), Some(stopped)]);
        let mut opts = RunOptions {
            poll_interval: Duration::ZERO,
            messenger: Some(messenger),
            ..RunOptions::default()
        };
        opts.limits.player_clearance_m = 0.0;

        let step = parse_mission_str(
            r#"[{"do": "wait_peer", "peer": "Wingman", "at_rest": true, "within_m": 200.0, "timeout_s": 30}]"#,
        )
        .unwrap();
        let report = run_steps(&mut client, &step, &opts).await.unwrap();
        assert_eq!(report.steps[0].detail["peer"], "Wingman");
        assert_eq!(report.steps[0].detail["speed_mps"], 0.0);
        assert_eq!(report.steps[0].detail["distance_m"], 120.0);

        // 2. Peer mission failure with fail_on_peer_error=true fails immediately even when an
        //    additional condition (system=30099) is not yet met.
        let failed = PeerState {
            observed_ms: 105_000,
            solar_system_id: Some(30001),
            speed_mps: Some(0.0),
            outcomes: vec![(104_000, "leg-1".into(), false, Some("star blocked".into()))],
            ..PeerState::default()
        };
        opts.messenger = Some(MockPeerMessenger::new(100.0, vec![Some(failed)]));
        let fail_step = parse_mission_str(
            r#"[{"do": "wait_peer", "peer": "Wingman", "mission": "leg-1", "fail_on_peer_error": true, "system": "30099", "timeout_s": 600}]"#,
        )
        .unwrap();
        let t0 = Instant::now();
        let err = run_steps(&mut client, &fail_step, &opts).await.unwrap_err().to_string();
        assert!(err.contains("star blocked"), "{err}");
        assert!(t0.elapsed() < Duration::from_secs(5), "must fail immediately without waiting for timeout");

        // 3. Stale (> 120 s old) relay NOW telemetry from an offline peer must not satisfy system/at_rest;
        //    fresh telemetry succeeds, and local list_ships overrides stale comms solar_system_id.
        let stale = PeerState {
            observed_ms: 10_000,
            solar_system_id: Some(30002),
            speed_mps: Some(0.0),
            ..PeerState::default()
        };
        client.set_default("list_ships", json!({"ships": []}));
        opts.messenger = Some(MockPeerMessenger::new(500.0, vec![Some(stale)]));
        let stale_step = parse_mission_str(
            r#"[{"do": "wait_peer", "peer": "Wingman", "system": "30002", "at_rest": true, "timeout_s": 3}]"#,
        )
        .unwrap();
        let err_stale = run_steps(&mut client, &stale_step, &opts).await.unwrap_err().to_string();
        assert!(err_stale.contains("timed out"), "stale telemetry must not satisfy wait_peer: {err_stale}");

        let arrived = PeerState {
            observed_ms: 110_000,
            solar_system_id: Some(30002),
            speed_mps: Some(0.0),
            ..PeerState::default()
        };
        opts.messenger = Some(MockPeerMessenger::new(120.0, vec![Some(arrived)]));
        let sys_step = parse_mission_str(
            r#"[{"do": "wait_peer", "peer": "Wingman", "system": "30002", "at_rest": true, "timeout_s": 10}]"#,
        )
        .unwrap();
        let rep2 = run_steps(&mut client, &sys_step, &opts).await.unwrap();
        assert_eq!(rep2.steps[0].detail["solar_system_id"], 30002);

        // Local grid presence takes precedence over stale comms solar_system_id.
        client.set_default(
            "list_ships",
            json!({"ships": [{"ball_id": "20", "name": "Wingman", "pilot_name": "Wingman", "npc": false, "distance": 50.0, "speed": 0.0}]}),
        );
        let wrong_sys_comms = PeerState {
            observed_ms: 120_000,
            solar_system_id: Some(30099),
            speed_mps: Some(0.0),
            ..PeerState::default()
        };
        opts.messenger = Some(MockPeerMessenger::new(120.0, vec![Some(wrong_sys_comms)]));
        let local_sys_step = parse_mission_str(
            r#"[{"do": "wait_peer", "peer": "Wingman", "system": "30001", "at_rest": true, "timeout_s": 5}]"#,
        )
        .unwrap();
        let rep3 = run_steps(&mut client, &local_sys_step, &opts).await.unwrap();
        assert_eq!(rep3.steps[0].detail["solar_system_id"], 30001);

        client.set_default("list_ships", json!({"ships": []}));
        opts.messenger = Some(MockPeerMessenger::new(100.0, vec![None]));
        let timeout_step = parse_mission_str(
            r#"[{"do": "wait_peer", "peer": "Wingman", "system": "30099", "timeout_s": 3}]"#,
        )
        .unwrap();
        let err_to = run_steps(&mut client, &timeout_step, &opts).await.unwrap_err().to_string();
        assert!(err_to.contains("timed out"), "{err_to}");
    }

    #[test]
    fn wait_peer_json_round_trips_and_passes_strict_lint() {
        let src = r#"{
            "name": "Follow Wingman",
            "steps": [
                {"do": "wait_peer", "peer": "Wingman", "at_rest": true, "within_m": 500.0, "timeout_s": 300},
                {"do": "wait_peer", "peer": "Wingman", "mission": "leg-1", "fail_on_peer_error": true, "system": "SYS-B", "timeout_s": 600}
            ]
        }"#;
        let doc = parse_mission_doc_str(src).unwrap();
        let report = lint_mission(&doc, LintOptions { strict: true });
        assert!(
            report.diagnostics.iter().all(|d| d.severity != Severity::Error),
            "{:?}",
            report.diagnostics
        );
        let reparsed = parse_mission_doc_str(&serde_json::to_string(&doc).unwrap()).unwrap();
        assert_eq!(doc.steps, reparsed.steps);
    }
}

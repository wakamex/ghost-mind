//! What a step does about danger. In the daemon it only stops the ship, and the loop (`session.rs`) flies the escape and
//! starts the step again. Under `gmind run` it flies its own escape, and starts again once the ship has cooled down.

use crate::daemon::{NeedsAnswers, park_requested, stop_requested, swap_requested};
use crate::group_fire::Exposure;
use crate::guard::{
    RecoverablePreemption, cool_and_wait_for_closed_chain, escape_into_shade, evaluate_guard_chain, step_aside,
};
use crate::runner::{RunOptions, StepOutcome, execute_step};
use crate::safety::{
    SafetySnapshot, SafetyVerdict, company_refusals, evaluate_backup_decision, evaluate_inflight,
    read_safety_snapshot, stays_in_shade,
};
use crate::step::Step;
use anyhow::{Result, bail};
use ghost_world::safety_filter::{ChainState, SafetyContact};
use gmind_client::GhostClient;
use serde_json::json;
use std::sync::Arc;

/// The reasons to end a step that come from events instead of a look.
const UNDER_FIRE: &str = "Pipe 1 combat event (under active fire)";

const LOCKED: &str = "Pipe 1 event (locked by another ship)";

/// Why a step broke off in danger, when it has done no more about it than to stop the ship.
#[derive(Debug)]
pub(crate) struct Interrupted(String);

impl std::fmt::Display for Interrupted {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Interrupted {}

/// Checks whether a manual `--stop`/`--park` control file or Pipe 1 combat event requires
/// immediate preemption during an active mission or stack run.
pub(crate) fn check_stop_or_combat_signal(options: &RunOptions) -> Option<(bool, String)> {
    if let Some(ref ctrl) = options.control_file {
        if let Some(reason) = stop_requested(ctrl) {
            return Some((true, format!("daemon stop requested: {reason}")));
        }
        if let Some(reason) = swap_requested(ctrl) {
            return Some((true, format!("daemon swap requested: {reason}")));
        }
        if let Some(reason) = park_requested(ctrl) {
            return Some((true, format!("daemon park requested: {reason}")));
        }
    }
    if let (Some(stack_path), Some(goal_id)) = (&options.stack_file, &options.active_goal_id)
        && stack_path.exists()
        && let Ok(sf) = crate::stack::load_stack_file(stack_path)
        && !sf.missions.iter().any(|m| m.id == *goal_id)
    {
        return Some((
            true,
            format!("mission \"{goal_id}\" removed from stack manifest"),
        ));
    }
    // The next look tells whether such an attack is a reason to leave.
    let signals = options.signals.as_ref().filter(|_| !options.limits.stands_raiders)?;
    // Whoever gets the ship away takes them up. After a step that only stops it, that is the loop.
    let (hit, locked) = if options.auto_escape {
        (signals.take_under_fire(), signals.take_locked())
    } else {
        (signals.tells_of_hit(), signals.tells_of_lock())
    };
    let why = if hit { UNDER_FIRE } else { LOCKED };
    (hit || locked).then(|| (false, why.into()))
}

/// Runs one step under the continuous guard wrapper: if a recoverable safety-chain contact
/// (`Heat` or `StrainAndCorruption`, where `contact.drops_mission() == false`) preempts the step
/// and `options.auto_resume` is true, cools in shade until `ghost_world::safety_filter::chain`
/// closes and automatically resumes the step (up to `options.max_guard_resumes`).
/// `baseline_hull_damage` is that of the ship the pilot sits in: a step that boards another sets it anew.
pub(crate) async fn execute_step_with_guard_resume(
    client: &mut impl GhostClient,
    idx: usize,
    step: &Step,
    baseline_hull_damage: &mut f64,
    options: &RunOptions,
) -> Result<StepOutcome> {
    let max_resumes = if options.auto_escape && options.auto_resume {
        options.max_guard_resumes
    } else {
        0
    };
    let mut options = RunOptions { progress: Arc::default(), ..options.clone() };
    options.limits.indoors = step.is_indoors();
    let options = &options;
    let mut resumes = 0usize;
    loop {
        match Box::pin(execute_step(client, idx, step, *baseline_hull_damage, options)).await {
            Ok(mut out) => {
                if step.boards_a_ship() {
                    let boarded = read_safety_snapshot(client, &options.limits).await?;
                    *baseline_hull_damage = boarded.hull_damage;
                }
                if resumes > 0
                    && let Some(obj) = out.detail.as_object_mut()
                {
                    obj.insert("guard_resumes".into(), json!(resumes));
                }
                return Ok(out);
            }
            Err(err) => {
                let Some(preempt) = err.downcast_ref::<RecoverablePreemption>() else {
                    return Err(err);
                };
                if resumes >= max_resumes {
                    bail!(
                        "step {idx} ({}) exceeded max guard resumes ({max_resumes}) after {}: {preempt}",
                        step.kind(),
                        preempt.reason
                    );
                }
                cool_and_wait_for_closed_chain(client, *baseline_hull_damage, options).await?;
                resumes += 1;
            }
        }
    }
}

pub(crate) async fn handle_inflight_abort(
    client: &mut impl GhostClient,
    snap: &SafetySnapshot,
    label: &str,
    reasons: &[String],
    options: &RunOptions,
) -> anyhow::Error {
    let _escape = NeedsAnswers::new(options.signals.as_ref());
    Box::pin(handle_inflight_abort_inner(
        client, snap, label, reasons, options,
    ))
    .await
}

async fn handle_inflight_abort_inner(
    client: &mut impl GhostClient,
    snap: &SafetySnapshot,
    label: &str,
    reasons: &[String],
    options: &RunOptions,
) -> anyhow::Error {
    if !options.auto_escape {
        let _ = client.call("stop", json!({})).await;
        return Interrupted(format!("{label}: {}", reasons.join("; "))).into();
    }

    let (mut ws, mut chain_state) =
        evaluate_guard_chain(client, snap, snap.hull_damage, None, options).await;
    let attacked = !snap.aggressors.is_empty()
        || reasons.iter().any(|r| r.contains("hull damage") || r == UNDER_FIRE || r == LOCKED)
        || options.signals.as_ref().is_some_and(|signals| signals.tells_of_attack());

    // Players who do nothing are left behind by Leap, and the step goes on from where they are no danger.
    let beside_them = snap.danger.as_ref().is_some_and(Exposure::must_leave);
    if beside_them && !attacked && stays_in_shade(&chain_state, snap, &options.limits) {
        let _ = client.call("stop", json!({})).await;
        let reasons = reasons.join("; ");
        return anyhow::anyhow!("{label}: {reasons}; stays in shade, because the sunlight outside would kill the ship");
    }
    let mut after = None;
    if beside_them && !attacked
        && let ChainState::Open { plan, .. } = &chain_state
        && let Some((escape, look)) = step_aside(client, snap, &ws, plan.as_ref(), options).await
    {
        (ws, chain_state) = evaluate_guard_chain(client, &look, snap.hull_damage, None, options).await;
        let is_safe = chain_state.is_closed()
            && matches!(evaluate_inflight(&look, snap.hull_damage, &options.limits), SafetyVerdict::Safe);
        if let Some(ref sink) = options.log {
            let chance = look.danger.as_ref().map(|danger| danger.death_chance);
            sink.write("decision", "step_aside", json!({"escape": escape, "is_safe": is_safe, "death_chance": chance}));
        }
        if is_safe {
            let reason = format!("{label}: {}", reasons.join("; "));
            return RecoverablePreemption { contact: SafetyContact::Company, reason, escape }.into();
        }
        after = Some(look);
    }
    let snap = after.as_ref().unwrap_or(snap);
    let hard_threat = attacked || !company_refusals(snap, &options.limits).is_empty();

    let (contact_opt, plan_opt) = match &chain_state {
        ChainState::Open { contact, plan, .. } => (Some(*contact), plan.clone()),
        ChainState::Closed { best_backup, .. } => (None, Some(best_backup.clone())),
    };

    let plan_to_fly = match plan_opt {
        Some(p) => Some(p),
        None => evaluate_backup_decision(&ws).1,
    };

    match escape_into_shade(client, snap, &ws, plan_to_fly.as_ref(), options).await {
        Ok(exec) => {
            if options.auto_resume
                && !hard_threat
                && let Some(contact) = contact_opt
                && !contact.drops_mission()
            {
                return RecoverablePreemption {
                    contact,
                    reason: reasons.join("; "),
                    escape: exec,
                }
                .into();
            }
            anyhow::anyhow!(
                "{label}: {}; executed ghost-world backup: {} (salve={}, psyche={}, leap={}, cast={}, shaded={})",
                reasons.join("; "),
                exec.action,
                exec.thermal_salve_used,
                exec.psyche_inoc_used,
                exec.leap_used,
                exec.cast_escaped,
                exec.reached_shade
            )
        }
        Err(err) => {
            let _ = client.call("stop", json!({})).await;
            anyhow::anyhow!(
                "{label}: {}; backup execution failed ({err:#}); ship stopped",
                reasons.join("; ")
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exec::leap_game::LeapGame;
    use crate::runner::{run_mission, run_steps};
    use crate::runner::tests::seed_safe_space;
    use crate::step::parse_mission_str;
    use gmind_client::MockClient;
    use serde_json::Value;
    use std::sync::Arc;
    use std::time::Duration;
    use tokio::time::Instant;

    #[test]
    fn what_is_told_of_an_attack_is_for_whoever_gets_the_ship_away() {
        let hit = json!({"kind": "combat", "text": "26 from Frail Mycena - Penetrates"});
        for (auto_escape, is_left) in [(true, false), (false, true)] {
            for (event, payload, why) in [("locked_by", json!({}), LOCKED), ("game_message", hit.clone(), UNDER_FIRE)] {
                let signals = Arc::new(crate::daemon::EventSignals::default());
                let options = RunOptions { auto_escape, signals: Some(Arc::clone(&signals)), ..RunOptions::default() };
                assert_eq!(check_stop_or_combat_signal(&options), None);
                signals.ingest(&json!({"event": event, "payload": payload}), None);
                assert_eq!(check_stop_or_combat_signal(&options), Some((false, why.to_owned())));
                assert_eq!(signals.tells_of_attack(), is_left, "{event}, flies its own escape: {auto_escape}");
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_heat_escape_beside_a_ship_that_is_no_danger_comes_back_to_its_step() {
        let start = [500_000.0, 0.0, 0.0];
        let rock = [500_000.0, 0.0, 60_000.0];
        let mut game = LeapGame::new(start, rock, 102.0);
        game.rock = Some((rock, 6_000.0));
        game.players = vec![("Neighbour", [500_000.0, 22_900.0, 0.0], [0.0; 3])];
        for heat in [0.0, 0.92] {
            let shell = json!({"shell_points": 2.0, "shell_points_cap": 100.0, "effects": [{"key": "heat", "grace": heat}]});
            game.mock.push_reply("get_shell_status", shell);
        }
        let steps = parse_mission_str(r#"[{"do": "wait", "seconds": 5}]"#).unwrap();
        let report = run_steps(&mut game, &steps, &RunOptions::default()).await.unwrap();
        assert_eq!(report.steps[0].detail["guard_resumes"], 1, "{:?}", report.steps[0].detail);
    }

    #[tokio::test(start_paused = true)]
    async fn each_step_of_a_run_starts_with_nothing_done() {
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        (game.sunny_k, game.sun_k) = (200.0, 250.0);
        let steps = parse_mission_str(r#"[{"do": "wait", "seconds": 5}, {"do": "wait", "seconds": 5}]"#).unwrap();
        run_mission(&mut game, &steps, &RunOptions::default()).await.unwrap();
        assert!((10.0..12.0).contains(&game.time_s), "took {} s", game.time_s);
    }

    /// Runs a wait of 5 s with a ship that is too hot for the sun, and returns the report of the step.
    async fn wait_in_the_sun(game: &mut LeapGame) -> Result<StepOutcome> {
        for heat in [0.0, 0.92] {
            let shell = json!({"shell_points": 2.0, "shell_points_cap": 100.0, "effects": [{"key": "heat", "grace": heat}]});
            game.mock.push_reply("get_shell_status", shell);
        }
        let steps = parse_mission_str(r#"[{"do": "wait", "seconds": 5}]"#).unwrap();
        let options = RunOptions { signals: Some(Arc::clone(&game.signals)), ..RunOptions::default() };
        let mut report = Box::pin(run_steps(game, &steps, &options)).await?;
        Ok(report.steps.remove(0))
    }

    #[tokio::test(start_paused = true)]
    async fn an_escape_inside_a_step_needs_the_answers_of_the_game_until_the_step_goes_on() {
        let mut game = LeapGame::with_small_rock();
        let (signals, began) = (Arc::clone(&game.signals), Instant::now());
        let mut needed = Vec::new();
        let watch = async {
            loop {
                if signals.needs_answers() {
                    needed.push(began.elapsed().as_secs_f64());
                }
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
        };
        tokio::select! {
            _ = watch => {}
            waited = wait_in_the_sun(&mut game) => assert_eq!(waited.unwrap().detail["guard_resumes"], 1),
        }
        let (first_s, last_s, flown_s) = (needed[0], needed[needed.len() - 1], game.flown_from[0].0);
        assert!(first_s < flown_s && needed.len() as f64 / 10.0 > last_s - first_s - 0.5, "{needed:?}");
        // The step waits for 5 s, all over again.
        assert!((5.0..6.0).contains(&(game.time_s - last_s)), "needed until {last_s} s of {} s", game.time_s);
    }

    #[tokio::test(start_paused = true)]
    async fn an_escape_inside_a_step_goes_on_until_the_ship_is_in_shade() {
        // At 78 m/s the far one is 3 min away.
        let far = ("rock-2", [500_000.0, 0.0, -14_000.0], 60.0);
        let next = ("rock-2", [500_000.0, 0.0, -6_000.0], 60.0);
        for (tag, mut game, others, flights) in [
            ("small", LeapGame::with_small_rock(), vec![], 1),
            ("next", LeapGame::with_deceptive_rock(), vec![next], 2),
            ("far", LeapGame::with_deceptive_rock(), vec![far], 2),
        ] {
            (game.others, game.arrives_mps) = (others, 27.0);
            if tag == "far" {
                game.strip();
            }
            let waited = wait_in_the_sun(&mut game).await.unwrap();
            assert_eq!(waited.detail["guard_resumes"], 1, "{tag}: {:?}", game.flown_from);
            assert!(game.shaded(), "{tag}: {:?} {:?}", game.position, game.flown_from);
            assert_eq!(game.flown_from.len(), flights, "{tag}: {:?}", game.flown_from);
            // (one while the ship comes to rest would be more than the game answers)
            assert!(game.calls["list_ships"] < 10, "{tag}: {} looks at its company", game.calls["list_ships"]);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn an_escape_inside_a_step_casts_away_when_the_next_shade_is_far() {
        for (tag, next_m, casts) in [("near", 3_000.0, 0), ("far", -5_000.0, 1)] {
            let mut game = LeapGame::with_deceptive_rock();
            game.fit_cast_gear();
            game.others = vec![("rock-2", [500_000.0, 0.0, next_m], 60.0)];
            wait_in_the_sun(&mut game).await.unwrap();
            assert_eq!(game.casts.len(), casts, "{tag}: {:?}", game.flown_from);
            assert!(game.shaded(), "{tag}: {:?}", game.position);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_step_does_not_wait_in_the_sun_for_the_ship_to_cool_down() {
        let mut game = LeapGame::with_deceptive_rock();
        let err = wait_in_the_sun(&mut game).await.unwrap_err().to_string();
        assert!(err.starts_with("no shade to cool down in") && !game.shaded(), "{err}");
        let stood_s = game.time_s - game.flown_from.last().unwrap().0;
        assert!(stood_s < 20.0, "{stood_s:.0} s after its last order: {:?}", game.flown_from);
    }

    #[tokio::test(start_paused = true)]
    async fn the_damage_of_a_ship_that_a_mission_boards_is_no_hit() {
        let by_step = r#"{"do": "board_ship", "target": "1"}"#;
        let by_call = r#"{"do": "call", "command": "board_ship", "arguments": {"ball_id": 1}}"#;
        for board in [by_step, by_call] {
            let mut game = LeapGame::with_two_ships().await;
            game.boards_s = vec![0.0];
            game.others = vec![("1", [502_100.0, 0.0, 0.0], 10.0)];
            game.pass(1.0).await;
            let mission = format!(r#"[{board}, {{"do": "wait", "seconds": 5}}]"#);
            let steps = parse_mission_str(&mission).unwrap();
            let options = RunOptions { allow_raw_call: true, ..RunOptions::default() };
            let report = run_mission(&mut game, &steps, &options).await.unwrap();
            assert_eq!((report.preflight.hull_damage, game.ship.hull_damage), (0.0, 65.3));
            assert_eq!(report.steps[1].detail["guard_resumes"], Value::Null, "{board}");
        }
    }

    #[tokio::test]
    async fn inflight_threat_executes_ghost_world_shade_backup_and_salve() {
        let mut client = MockClient::new();
        seed_safe_space(&mut client);
        // Sunlit ship with rising heat and a Thermal Salve in cargo; after backup fly_to, enters shade.
        client.push_reply(
            "get_temperature",
            json!({"external": 620.0, "internal": 200.0, "overheat_at": 500.0}),
        );
        client.push_reply(
            "get_temperature",
            json!({"external": 620.0, "internal": 470.0, "overheat_at": 500.0}),
        );
        client.set_default(
            "get_temperature",
            json!({"external": 80.0, "internal": 180.0, "overheat_at": 500.0}),
        );
        client.set_default(
            "get_shell_status",
            json!({"shell_points": 5.0, "shell_points_cap": 100.0, "heat_grace": 0.85}),
        );
        client.set_default(
            "list_cargo",
            json!({"items": [{"item_id": 9001, "type_name": "Thermal Salve", "quantity": 4.0}]}),
        );
        client.set_default("use_item", json!({"ok": true}));

        let steps = parse_mission_str(r#"[{"do": "wait", "seconds": 5}]"#).unwrap();
        let err = run_steps(
            &mut client,
            &steps,
            &RunOptions {
                poll_interval: Duration::ZERO,
                auto_escape: true,
                auto_resume: false,
                ..RunOptions::default()
            },
        )
        .await
        .unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("executed ghost-world backup"), "got: {msg}");
        assert!(msg.contains("shaded=true"), "got: {msg}");
        assert!(
            client.history().iter().any(|c| c.command == "fly_to"),
            "backup should fly to shade occluder"
        );
        assert!(
            client.history().iter().any(|c| c.command == "stop"),
            "backup should stop after reaching shade"
        );
    }

    #[tokio::test]
    async fn stop_only_option_skips_backup_escape_and_stops_immediately() {
        let mut client = MockClient::new();
        seed_safe_space(&mut client);
        client.push_reply("list_ships", json!({"ships": []}));
        client.set_default(
            "list_ships",
            json!({"ships": [{"ball_id": "att-1", "npc": true, "type_name": "Raider", "distance": 15_000.0, "targeting_me": true}]}),
        );

        let steps = parse_mission_str(r#"[{"do": "wait", "seconds": 5}]"#).unwrap();
        let err = run_steps(
            &mut client,
            &steps,
            &RunOptions {
                poll_interval: Duration::ZERO,
                auto_escape: false,
                ..RunOptions::default()
            },
        )
        .await
        .unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("aborted during wait"), "got: {msg}");
        assert!(!msg.contains("executed ghost-world backup"), "got: {msg}");
        assert!(!client.history().iter().any(|c| c.command == "fly_to"));
        assert!(client.history().iter().any(|c| c.command == "stop"));
    }

    #[tokio::test]
    async fn guard_auto_resumes_interrupted_step_after_heat_escape_and_cooldown() {
        let mut client = MockClient::new();
        seed_safe_space(&mut client);
        // Preflight is cool; first wait poll spikes sunlit heat (opening Contact 1 Heat),
        // backup flies into shade (80 K, 160 K), chain closes, and step auto-resumes to finish!
        client.push_reply(
            "get_temperature",
            json!({"external": 620.0, "internal": 200.0, "overheat_at": 500.0}),
        );
        client.push_reply(
            "get_temperature",
            json!({"external": 620.0, "internal": 475.0, "overheat_at": 500.0}),
        );
        client.set_default(
            "get_temperature",
            json!({"external": 80.0, "internal": 160.0, "overheat_at": 500.0}),
        );
        client.push_reply(
            "get_shell_status",
            json!({"shell_points": 4.0, "shell_points_cap": 100.0, "effects": [{"key": "heat", "grace": 0.0}]}),
        );
        client.push_reply(
            "get_shell_status",
            json!({"shell_points": 4.0, "shell_points_cap": 100.0, "effects": [{"key": "heat", "grace": 0.92}]}),
        );
        client.set_default(
            "get_shell_status",
            json!({"shell_points": 4.0, "shell_points_cap": 100.0, "effects": [{"key": "heat", "grace": 0.0}]}),
        );

        let steps = parse_mission_str(r#"[{"do": "wait", "seconds": 1}]"#).unwrap();
        let report = run_steps(
            &mut client,
            &steps,
            &RunOptions {
                poll_interval: Duration::from_millis(500),
                auto_escape: true,
                auto_resume: true,
                ..RunOptions::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(report.steps.len(), 1);
        assert_eq!(report.steps[0].detail["guard_resumes"], json!(1));
        assert!(client.history().iter().any(|c| c.command == "fly_to"));
    }

    #[tokio::test]
    async fn guard_casts_away_and_drops_mission_without_resuming_on_raider_attack() {
        let mut client = MockClient::new();
        seed_safe_space(&mut client);
        // No nearby rocks for shade cover, no Leap fitted, casting gear fitted, raider attacks mid-wait.
        client.set_default("list_nearby", json!({"objects": []}));
        client.set_default(
            "list_abilities",
            json!({"ship_powered": true, "modules": []}),
        );
        client.set_default(
            "list_modules",
            json!({
                "modules": [
                    {"module_id": 1001, "type_name": "Torchlighter", "online": true},
                    {"module_id": 1002, "type_name": "Cast Torch", "online": true}
                ]
            }),
        );
        client.set_default(
            "get_cast_quote",
            json!({"castable": true, "arrival": 1.0, "landing_spread": 50_000.0, "fuel_short": false}),
        );
        client.set_default("cast_plot", json!({"ok": true}));
        client.set_default("cast_commit", json!({"ok": true}));
        client.push_reply(
            "get_cast_status",
            json!({"arrival": null, "charging": false, "phase": null, "plot": null}),
        );
        client.push_reply(
            "get_cast_status",
            json!({"arrival": null, "charging": false, "phase": null, "plot": {"aligned": true, "off_rad": 0.0001}}),
        );
        client.set_default(
            "get_cast_status",
            json!({"arrival": {"outcome": "arrived"}, "charging": false, "phase": null, "plot": null}),
        );
        // Preflight clean; first wait poll has an attacking raider -> Hit/Company drops mission.
        client.push_reply("list_ships", json!({"ships": []}));
        client.set_default(
            "list_ships",
            json!({
                "ships": [
                    {"ball_id": "raider-1", "name": "Raider", "npc": true, "distance": 9_000.0, "targeting_me": true, "attacking_me": true}
                ]
            }),
        );

        let steps = parse_mission_str(r#"[{"do": "wait", "seconds": 2}]"#).unwrap();
        let err = run_steps(
            &mut client,
            &steps,
            &RunOptions {
                poll_interval: Duration::from_millis(500),
                auto_escape: true,
                auto_resume: true,
                ..RunOptions::default()
            },
        )
        .await
        .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("CastToColdSpace"), "expected cast escape in error: {msg}");
        assert!(client.history().iter().any(|c| c.command == "cast_commit"));
    }
}

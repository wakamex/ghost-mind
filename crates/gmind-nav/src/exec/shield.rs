//! The Displacement Shield. It holds the ship still from when it goes up until it has dropped.

use crate::exec::ExecContext;
use crate::exec::escape::stop_asked;
use crate::exec::flight::{break_cloak, ensure_uncloaked, is_cloak_refusal};
use crate::exec::pace::{up_to, wait_out};
use crate::group_fire::Stronger;
use crate::runner::RunOptions;
use crate::safety::{
    SafetyLimits, SafetySnapshot, is_parked_harmless_by_duel, player_refusal_reason,
    players_for_limits, stronger_in_view,
};
use crate::safety::{HoldBlocker, danger_meanwhile_detail};
use anyhow::{Context, Result, bail, ensure};
use gmind_client::GhostClient;
use serde_json::{Value, json};
use std::time::Duration;
use tokio::time::Instant;

/// How long the shield takes to drop at most. Nothing gets the ship away until then.
pub const DROPS_S: f64 = 11.1;
/// How long a step waits at most until the ship shows that the shield is up, which takes 8 to 21 s, or has dropped.
const MOVES_WITHIN: Duration = Duration::from_secs(45);
/// If raising the shield keeps `active == true` past the normal 8 to 21 s spinup window while
/// `get_ship_state.max_speed` still lags non-zero, issue one `stop` nudge to refresh ship state.
const RAISE_STOP_NUDGE_AFTER: Duration = Duration::from_secs(22);
/// How long it waits at most until a shield that was lowered can go up again, which takes some 66 s.
const COOLS_WITHIN: Duration = Duration::from_secs(90);
/// How long it repeats an order of which nothing comes, as in the first seconds after a landing.
const TAKES_WITHIN: Duration = Duration::from_secs(10);
/// How long after a landing the game may still hold the ship, which takes 6.1 s. It takes an order for the shield then,
/// but nothing comes of it.
const LANDING_HOLDS: Duration = Duration::from_secs(7);
/// The game sends no event for any of this, except a message when it stops the shield by itself.
const LOOKS_EVERY: Duration = Duration::from_millis(500);

/// What the game says in a `game_message` event that tells that it has stopped the shield by itself.
pub fn stop_text(event: &Value) -> Option<&str> {
    let text = event["payload"]["text"].as_str()?;
    (text.contains("Activation stopped") && text.contains("Displacement Shield")).then_some(text)
}

/// The shields of the ship, by the answer to `list_abilities` or `list_modules`.
fn shields(modules: &Value) -> impl Iterator<Item = &Value> {
    modules["modules"].as_array().into_iter().flatten().filter(|module| {
        let name = module["type_name"].as_str().or(module["name"].as_str());
        name.is_some_and(|name| name.ends_with("Displacement Shield"))
    })
}

/// Whether the ship has a Displacement Shield fitted, by such an answer.
pub fn has_shield(modules: &Value) -> bool {
    shields(modules).next().is_some()
}

/// Whether a shield of the ship is up or goes up, by such an answer.
pub fn is_up(modules: &Value) -> bool {
    shields(modules).any(|shield| shield["active"] == true)
}

/// Whether a fitted Displacement Shield is currently on cooldown and cannot be raised yet.
pub fn is_cooling(modules: &Value) -> bool {
    shields(modules).any(|shield| shield["cooldown"] == true)
}

/// Whether a fitted shield is down, off cooldown, online, and ready to be raised.
pub fn can_raise(modules: &Value) -> bool {
    shields(modules).any(|shield| {
        if shield["active"] == true || shield["cooldown"] == true || shield["online"] == false {
            return false;
        }
        match shield["abilities"].as_array() {
            Some(abilities) if !abilities.is_empty() => abilities
                .iter()
                .any(|ability| ability["ability"] == "activate_effect" && ability["usable"] != false),
            _ => true,
        }
    })
}

/// Why the shield has to stay up: somebody attacks the ship, or could harm it before it got away, for which the shield
/// has to drop first.
pub fn why_it_stays_up(snap: &SafetySnapshot, limits: &SafetyLimits) -> Option<String> {
    shield_hold_detail(snap, limits).map(|(why, _)| why)
}

/// Returns both the hold reason and any non-attacking ships holding the shield up (so persistent
/// stationary blockers can be surfaced with actionable remediation).
pub fn shield_hold_detail(
    snap: &SafetySnapshot,
    limits: &SafetyLimits,
) -> Option<(String, Vec<HoldBlocker>)> {
    if let Some(ship) = snap.aggressors.first() {
        return Some((
            format!("the shield stays up: {} attacks or locks the ship", ship.label()),
            Vec::new(),
        ));
    }
    if snap.raiders_are_dangerous {
        return Some((
            "the shield stays up: the raiders in view could do the ship great harm".to_owned(),
            Vec::new(),
        ));
    }
    let stronger_list = stronger_in_view(snap, limits);
    if let Some(first) = stronger_list.first() {
        let ceiling = if limits.in_fight {
            crate::group_fire::PROBABLE_LOSS.max(limits.leave_on_sight_above)
        } else {
            limits.leave_on_sight_above
        }
        .max(limits.max_death_chance);
        let blockers = stronger_list
            .iter()
            .map(|s| {
                let ship = snap.all_players.iter().find(|p| p.ball_id == s.ball_id);
                HoldBlocker {
                    ball_id: s.ball_id.clone(),
                    name: s.name.clone(),
                    distance_m: s.distance_m,
                    position: ship.and_then(|p| p.position),
                    speed_mps: ship.map_or(0.0, |p| p.speed_mps),
                    death_chance: s.loss,
                    max_death_chance: ceiling,
                }
            })
            .collect();
        return Some((format!("the shield stays up: {}", Stronger::reason(first)), blockers));
    }
    let active = players_for_limits(&snap.all_players, limits);
    let (why, blockers) = match snap.danger {
        // Live-verified: a ship behind its own raised Displacement Shield cannot fire until it drops
        // its shield (at least MIN_SHIELD_DROP_S = 8.0 s, counted in Exposure::with_dodge).
        Some(_) => danger_meanwhile_detail(
            &active,
            snap,
            &limits.arms,
            DROPS_S,
            limits.max_death_chance,
        )?,
        // Without a Leap to get away by, distance decides unless the duel odds show a parked
        // non-hostile pilot is harmless against this hull.
        None => {
            let reason = active.iter().find_map(|player| {
                if is_parked_harmless_by_duel(player, snap.hull_hp, limits) {
                    return None;
                }
                player_refusal_reason(player, limits)
            })?;
            (reason, Vec::new())
        }
    };
    Some((format!("the shield stays up: {why}"), blockers))
}

/// A shield, and whether the ship can move.
struct Seen {
    module_id: Value,
    is_up: bool,
    /// Whether it was lowered so lately that it cannot go up again yet.
    cools: bool,
    can_move: bool,
}

async fn see(client: &mut impl GhostClient) -> Result<Seen> {
    let asks = [("list_abilities", json!({})), ("get_ship_state", json!({}))];
    let mut replies = client.call_batch(&asks).await?.into_iter();
    let mut reply = || replies.next().context("missing reading of the shield")?;
    let (abilities, ship) = (reply()?, reply()?);
    let shield = shields(&abilities).next().context("the ship has no Displacement Shield")?;
    Ok(Seen {
        module_id: shield["module_id"].clone(),
        is_up: shield["active"] == true,
        cools: shield["cooldown"] == true,
        can_move: ship["max_speed"].as_f64().is_some_and(|v| v > 0.0),
    })
}

async fn see_again(client: &mut impl GhostClient, options: &RunOptions) -> Result<Seen> {
    if let Some(reason) = stop_asked(options) {
        bail!("the wait for the shield stopped cleanly: {reason}");
    }
    wait_out(client, up_to(LOOKS_EVERY, options.poll_interval)).await;
    see(client).await
}

/// Whether the ship stands in overheating sunlight (by live temperature or immediate position
/// forecast right after a cast landing) where raising the Displacement Shield would pin it in
/// lethal heat.
pub fn in_overheating_sunlight(
    snap: &SafetySnapshot,
    limits: &SafetyLimits,
    atlas: Option<&ghost_world::Atlas>,
) -> bool {
    let just_landed_star_heat = snap.since_landing_s.is_some_and(|s| s < 5.0)
        && !ghost_world::thermal::is_sunlight(snap.external_k)
        && atlas
            .and_then(|at| snap.position.and_then(|p| at.predicted_sunlit_k(snap.solar_system_id, p)))
            .is_some_and(|k| k >= ghost_world::safety_filter::STAR_HEAT_EXTERNAL_K);
    if just_landed_star_heat {
        return true;
    }
    if snap.is_shaded(limits.sunlit_k) {
        return false;
    }
    (snap.overheat_at_k > 0.0 && snap.external_k >= snap.overheat_at_k)
        || snap.heat_grace > 0.0
        || snap.heat_triggered
}

/// Whether the ship was moved by a cast since `step_started` (solar system change, >= 50 km jump,
/// or a `cast_arrived` event recorded after the step began).
fn moved_by_cast(
    start_sys: u64,
    start_pos: Option<[f64; 3]>,
    cur: &SafetySnapshot,
    client: &impl GhostClient,
    step_started: Instant,
) -> bool {
    if start_sys != 0 && cur.solar_system_id != 0 && cur.solar_system_id != start_sys {
        return true;
    }
    if let (Some(a), Some(b)) = (start_pos, cur.position) {
        let dist = ghost_world::shapes::norm(ghost_world::shapes::sub(b, a));
        if dist >= 50_000.0 {
            return true;
        }
    }
    client
        .recent_events("cast_arrived", step_started.elapsed().saturating_add(Duration::from_secs(1)))
        .is_some_and(|evs| !evs.is_empty())
}

async fn check_raise_allowed(
    client: &mut impl GhostClient,
    start_sys: u64,
    start_pos: Option<[f64; 3]>,
    step_started: Instant,
    ctx: &mut ExecContext<'_>,
) -> Result<()> {
    let cur = ctx.read(client).await?;
    if moved_by_cast(start_sys, start_pos, &cur, client, step_started) {
        bail!("refusing to raise Displacement Shield: ship was moved by a cast");
    }
    if in_overheating_sunlight(&cur, &ctx.limits, ctx.options.atlas.as_ref()) {
        bail!(
            "refusing to raise Displacement Shield in overheating sunlight ({:.0} K external, {:.0} K internal, overheat {:.0} K)",
            cur.external_k,
            cur.internal_k,
            cur.overheat_at_k
        );
    }
    if crate::safety::cast_activity(client).await.1 {
        bail!("refusing to raise Displacement Shield while a cast is charging or in transit");
    }
    Ok(())
}

/// Executes `Step::Shield`. Returns once the ship shows that the shield is up, by standing still, or that it has dropped,
/// by being able to move.
pub async fn execute_shield(
    client: &mut impl GhostClient,
    up: bool,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    let options = ctx.options;
    let (goes, command) = if up { ("up", "activate_module") } else { ("down", "deactivate_module") };
    let mut seen = see(client).await?;
    let is_ordered = seen.is_up != up;
    // The game client can leave `get_ship_state.max_speed` stale nonzero while a Displacement
    // Shield is raised. When lowering from that state, do not exit after 1 s on the stale value:
    // wait until `max_speed` drops to 0 and returns > 0, or until the ~11-12 s drop cycle settles
    // and a fresh post-drop read reports `max_speed > 0`.
    let stale_max_speed_while_up = is_ordered && !up && seen.can_move;
    let step_started = Instant::now();
    let (start_sys, start_pos) = if is_ordered && up {
        let initial = ctx.read(client).await?;
        let (sys, pos) = (initial.solar_system_id, initial.position);
        if in_overheating_sunlight(&initial, &ctx.limits, ctx.options.atlas.as_ref()) {
            bail!(
                "refusing to raise Displacement Shield in overheating sunlight ({:.0} K external, {:.0} K internal, overheat {:.0} K)",
                initial.external_k,
                initial.internal_k,
                initial.overheat_at_k
            );
        }
        if crate::safety::cast_activity(client).await.1 {
            bail!("refusing to raise Displacement Shield while a cast is charging or in transit");
        }
        (sys, pos)
    } else {
        (0, None)
    };
    if is_ordered && up {
        let ends = Instant::now() + COOLS_WITHIN;
        while seen.cools {
            ensure!(Instant::now() < ends, "the shield still cannot go up again");
            ctx.watch(client, &[], options.poll_interval, "waiting until the shield can go up again").await?;
            check_raise_allowed(client, start_sys, start_pos, step_started, ctx).await?;
            seen = see(client).await?;
        }
    } else if is_ordered && let Some(why) = why_it_stays_up(&ctx.read(client).await?, &ctx.limits) {
        bail!(why);
    }

    if is_ordered && up {
        check_raise_allowed(client, start_sys, start_pos, step_started, ctx).await?;
        ensure_uncloaked(client, ctx, "shield").await?;
    }
    let _shield_wait = ctx.options.log.as_ref().map(|log| {
        log.planned_wait_with(
            "shield_cooldown",
            "shield_state_changed",
            Some(TAKES_WITHIN.as_millis() as u64),
        )
    });
    // Nothing gets the ship away once the order is out, so in danger as well the step sees it through.
    let ends = Instant::now() + TAKES_WITHIN;
    let mut broke_cloak = false;
    // Whether the game has taken an order, and whether one that it does not pass over.
    let (mut is_taken, mut takes_effect) = (false, false);
    while seen.is_up != up {
        ensure!(Instant::now() < ends, "nothing comes of the order for the shield to go {goes}");
        if up {
            check_raise_allowed(client, start_sys, start_pos, step_started, ctx).await?;
        }
        // The shield can take seconds to show what it does, and a second order meanwhile is refused.
        if takes_effect {
            seen = see_again(client, options).await?;
            continue;
        }
        let is_held = client.since_landing().is_some_and(|since| since < LANDING_HOLDS);
        let started = Instant::now();
        if let Err(err) = client.call(command, json!({"module_id": seen.module_id})).await {
            // The one before may have had its effect after all.
            if is_taken {
                seen = see_again(client, options).await?;
                continue;
            }
            if up
                && !broke_cloak
                && is_cloak_refusal(
                    client,
                    Some(&format!("{err:#}")),
                    started.elapsed().min(Duration::from_secs(12)),
                )
                .is_some()
                && break_cloak(client, ctx, "shield refused while cloaked").await?
            {
                broke_cloak = true;
                seen = see(client).await?;
                continue;
            }
            return Err(err);
        }
        (is_taken, takes_effect) = (true, !is_held);
        seen = see_again(client, options).await?;
    }
    let wait_started = Instant::now();
    let ends = wait_started + MOVES_WITHIN;
    let mut nudged_stop = false;
    let mut confirmed_by_active = false;
    let mut saw_zero_after_deactivate = !stale_max_speed_while_up;
    const SHIELD_DROP_SETTLE: Duration = Duration::from_secs(12);
    loop {
        if !up && !seen.can_move {
            saw_zero_after_deactivate = true;
        }
        let drop_still_settling =
            !up && !saw_zero_after_deactivate && wait_started.elapsed() < SHIELD_DROP_SETTLE;
        if seen.can_move != up && !drop_still_settling {
            break;
        }
        if up {
            let cur = ctx.read(client).await?;
            if moved_by_cast(start_sys, start_pos, &cur, client, step_started)
                || in_overheating_sunlight(&cur, &ctx.limits, ctx.options.atlas.as_ref())
            {
                let _ = client.call("deactivate_module", json!({"module_id": seen.module_id})).await;
                bail!(
                    "refusing to raise Displacement Shield: ship moved by a cast or entered overheating sunlight ({:.0} K external, {:.0} K internal)",
                    cur.external_k,
                    cur.internal_k
                );
            }
        }
        if up && !seen.is_up {
            let told = client.recent_events("game_message", step_started.elapsed()).unwrap_or_default();
            if let Some(text) = told.iter().rev().find_map(stop_text) {
                bail!("the game stopped the shield while it went up: {text}");
            }
        }
        ensure!(seen.is_up == up, "somebody has ordered the shield back while it went {goes}");
        if up && !nudged_stop && wait_started.elapsed() >= RAISE_STOP_NUDGE_AFTER {
            nudged_stop = true;
            let _ = client.call("stop", json!({})).await;
        }
        if Instant::now() >= ends {
            if up && seen.is_up {
                confirmed_by_active = true;
                break;
            }
            bail!("the shield goes {goes}, but the ship does not show it");
        }
        seen = see_again(client, options).await?;
    }
    let mut out = json!({"shield": goes, "ordered": is_ordered});
    if confirmed_by_active {
        out["confirmed_by_active"] = json!(true);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exec::leap_game::{LeapGame, Shield};

    fn ship(shield: Shield) -> LeapGame {
        let mut game = LeapGame::new([0.0; 3], [100_000.0, 0.0, 0.0], 0.0);
        (game.sunny_k, game.shield) = (200.0, Some(shield));
        game
    }

    /// Flies the step. Returns what it told, and how long it took.
    async fn goes(game: &mut LeapGame, up: bool, options: &RunOptions) -> (Result<Value>, f64) {
        let began_s = game.time_s;
        let done = execute_shield(game, up, &mut ExecContext::new(0.0, options)).await;
        (done, game.time_s - began_s)
    }

    #[tokio::test(start_paused = true)]
    async fn the_step_ends_once_the_ship_shows_what_the_shield_has_done() {
        let (mut game, options) = (ship(Shield::down()), RunOptions::default());
        // The shield rises for 12 s and drops for 11 s. It can go up again 66 s after it was lowered, so 55 s after it is
        // down.
        for (up, is_ordered, takes_s) in
            [(true, true, 12.0), (true, false, 0.0), (false, true, 11.0), (false, false, 0.0), (true, true, 55.0 + 12.0)]
        {
            let (done, took_s) = goes(&mut game, up, &options).await;
            assert_eq!(done.unwrap(), json!({"shield": if up { "up" } else { "down" }, "ordered": is_ordered}));
            assert!((takes_s..takes_s + 2.5).contains(&took_s), "{took_s} s instead of {takes_s} s");
            assert_eq!(game.is_shielded(), up);
        }
        assert_eq!([game.calls["activate_module"], game.calls["deactivate_module"]], [2, 1]);

        // Without a shield there is nothing to wait for.
        game.shield = None;
        let (refused, _) = goes(&mut game, true, &options).await;
        assert!(refused.unwrap_err().to_string().contains("no Displacement Shield"));
    }

    #[tokio::test(start_paused = true)]
    async fn right_after_a_landing_the_order_goes_out_until_something_comes_of_it() {
        let (mut game, options) = (ship(Shield::down()), RunOptions::default());
        // The game holds the ship for 6.1 s.
        game.landed_s = 0.0;
        let (done, took_s) = goes(&mut game, true, &options).await;
        assert!(done.is_ok() && (18.1..20.0).contains(&took_s) && game.is_shielded(), "{done:?} after {took_s} s");

        // It is over when nothing ever does.
        let mut game = ship(Shield::down());
        (game.landed_s, game.hold_s) = (0.0, 600.0);
        let (failed, took_s) = goes(&mut game, true, &options).await;
        assert!(failed.unwrap_err().to_string().contains("nothing comes of the order"), "{took_s} s");
        assert!((10.0..12.0).contains(&took_s), "{took_s} s");
    }

    #[tokio::test(start_paused = true)]
    async fn a_step_that_was_stopped_finds_the_shield_on_its_way() {
        let control = std::env::temp_dir().join(format!("gmind_shield_stop_{}.json", std::process::id()));
        let options = RunOptions { control_file: Some(control.clone()), ..RunOptions::default() };
        let mut game = ship(Shield::down());
        game.stop_file = Some(control.clone());
        game.later = vec![(5.0, |game| {
            crate::daemon::write_stop_request(game.stop_file.as_ref().unwrap(), "test").unwrap();
        })];
        let (stopped, took_s) = goes(&mut game, true, &options).await;
        let _ = std::fs::remove_file(&control);
        assert!(stopped.unwrap_err().to_string().contains("stopped cleanly"));
        assert!((5.0..6.5).contains(&took_s), "{took_s} s");

        let (done, _) = goes(&mut game, true, &options).await;
        assert!(done.unwrap()["ordered"] == false && game.is_shielded() && game.calls["activate_module"] == 1);
        assert!((12.0..14.0).contains(&game.time_s), "{} s", game.time_s);
    }

    #[tokio::test(start_paused = true)]
    async fn raised_target_shield_delays_close_attacker_by_drop_time_in_why_it_stays_up() {
        use crate::safety::read_safety_snapshot;
        use crate::shields::{ShieldState, TargetShieldReading};

        // Close-range (3 km) quad-laser ship with a raised shield still keeps our shield up during an
        // 11.1 s drop because they can finish their 8 s shield drop and fire before we Leap clear.
        let mut game = ship(Shield::up());
        game.players = vec![("Quad", [3_000.0, 0.0, 0.0], [0.0; 3])];
        let arms: crate::group_fire::Arms = serde_json::from_str(
            r#"{"pilots": {"Quad": {"Cutting Laser": 4}}}"#,
        )
        .unwrap();
        let limits = SafetyLimits { arms: std::sync::Arc::new(arms), ..SafetyLimits::default() };
        let mut snap = read_safety_snapshot(&mut game, &limits).await.unwrap();
        assert_eq!(snap.all_players.len(), 1);
        snap.all_players[0].target_shield = Some(TargetShieldReading {
            state: ShieldState::Raised,
            age_s: Some(1.0),
            power_left_s: Some(3_600.0),
            read_ms: Some(1_000),
            power_until_ms: Some(3_601_000),
        });
        assert!(snap.all_players[0].is_shielded_non_aggressor());

        let why = why_it_stays_up(&snap, &limits)
            .expect("close quad-laser ship must still keep shield up even with +8 s drop delay");
        assert!(why.contains("the shield stays up"), "{why}");

        // Raising limits.max_death_chance above the estimate lets shield down proceed;
        // a known raised shield (+8 s drop delay) on the same ship drops the estimate below 10%.
        let mut game2 = ship(Shield::up());
        game2.ship.hull_damage = 760.0; // 2,100 - 760 = 1,340 HP left
        game2.players = vec![("GateWatcher", [23_000.0, 0.0, 0.0], [0.0; 3])];
        let arms2: crate::group_fire::Arms = serde_json::from_str(
            r#"{"pilots": {"GateWatcher": {"Cutting Laser": 2}}}"#,
        )
        .unwrap();
        let default_limits = SafetyLimits { arms: std::sync::Arc::new(arms2), ..SafetyLimits::default() };
        let mut snap2 = read_safety_snapshot(&mut game2, &default_limits).await.unwrap();
        let (held_reason, blockers) = shield_hold_detail(&snap2, &default_limits)
            .expect("default 10% limit must hold for unshielded 2-laser ship at 23.0 km on 1340 HP");
        assert!(held_reason.contains("the shield stays up"), "{held_reason}");
        assert_eq!(blockers.len(), 1);
        assert_eq!(blockers[0].name, "GateWatcher");

        let raised_limits = SafetyLimits {
            max_death_chance: 0.50,
            ..default_limits.clone()
        };
        assert!(
            why_it_stays_up(&snap2, &raised_limits).is_none(),
            "raised max_death_chance must allow shield down to proceed"
        );

        // When target_shield is known Raised (+8 s drop delay), even default 10% limit proceeds.
        snap2.all_players[0].target_shield = Some(TargetShieldReading {
            state: ShieldState::Raised,
            age_s: Some(1.0),
            power_left_s: Some(3_600.0),
            read_ms: Some(1_000),
            power_until_ms: Some(3_601_000),
        });
        assert!(
            why_it_stays_up(&snap2, &default_limits).is_none(),
            "known raised target shield (+8 s) at 23.0 km must let shield down proceed at default 10%"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn parked_harmless_player_by_duel_odds_allows_shield_down_without_leap_estimate() {
        use crate::duel::DuelPolicy;
        use crate::safety::read_safety_snapshot;

        let arms: crate::group_fire::Arms = serde_json::from_str(
            r#"{"pilots": {"HarmlessPilot": {"Cutting Laser": 1}}}"#,
        )
        .unwrap();
        let policy = DuelPolicy::from_json_str(
            &json!({
                "schema": "ghost.duel_policy.v1",
                "us_hull_hp": 2_000.0,
                "ships": {
                    "StarterHull": {"pilot": "HarmlessPilot", "loss_as_flown": 0.0},
                    "RiskyHull": {"pilot": "RiskyPilot", "loss_as_flown": 0.25},
                    "MinorRiskHull": {"pilot": "MinorRiskPilot", "loss_as_flown": 0.05}
                }
            })
            .to_string(),
        )
        .unwrap();
        let limits = SafetyLimits {
            arms: std::sync::Arc::new(arms),
            duel_policy: Some(std::sync::Arc::new(policy)),
            player_clearance_m: 25_000.0,
            ..SafetyLimits::default()
        };

        // Live list_ships omits speed (speed: null) and Leap is unusable while the shield is up.
        let mut mock = gmind_client::MockClient::new();
        gmind_testgame::seed_safe_space(&mut mock);
        mock.set_default(
            "get_ship_state",
            json!({"in_space": true, "solar_system_id": 1, "position": [0.0, 0.0, 0.0], "speed": 0.0, "max_speed": 0.0}),
        );
        mock.set_default(
            "list_abilities",
            json!({"ship_powered": true, "modules": [
                {"module_id": 42, "type_name": "Displacement Shield", "active": true, "cooldown": false}
            ]}),
        );
        mock.set_default(
            "list_ships",
            json!({"ships": [{
                "ball_id": "p-1",
                "pilot_name": "HarmlessPilot",
                "name": "StarterHull",
                "type_name": "Starter",
                "npc": false,
                "distance": 700.0,
                "speed": null,
                "targeting_me": false,
                "attacking_me": false
            }]}),
        );
        mock.set_default(
            "get_direction",
            json!({"direction": [1.0, 0.0, 0.0], "distance": 700.0}),
        );

        let snap = read_safety_snapshot(&mut mock, &limits).await.unwrap();
        assert!(snap.danger.is_none(), "shield up without usable Leap must have danger = None");
        assert!(
            snap.all_players[0].speed_known,
            "unknown-speed duel-harmless pilot must be speed-verified without manual patching"
        );
        assert!(
            why_it_stays_up(&snap, &limits).is_none(),
            "parked pilot 0.7 km away with 0% duel loss must let the shield lower"
        );

        let mut targeting = snap.clone();
        targeting.all_players[0].targeting_me = true;
        assert!(
            why_it_stays_up(&targeting, &limits).is_some(),
            "a targeting pilot must still keep the shield up"
        );

        let mut attacking = snap.clone();
        attacking.aggressors = vec![attacking.all_players[0].clone()];
        attacking.aggressors[0].attacking_me = true;
        assert!(
            why_it_stays_up(&attacking, &limits).is_some(),
            "an attacking pilot must still keep the shield up"
        );

        let mut minor_risk = snap.clone();
        minor_risk.all_players[0].name = "MinorRiskPilot".into();
        minor_risk.all_players[0].ship_name = "MinorRiskHull".into();
        assert!(
            why_it_stays_up(&minor_risk, &limits).is_some(),
            "a parked pilot with a nonzero death chance must still keep the shield up"
        );

        let mut risky = snap.clone();
        risky.all_players[0].name = "RiskyPilot".into();
        risky.all_players[0].ship_name = "RiskyHull".into();
        assert!(
            why_it_stays_up(&risky, &limits).is_some(),
            "a parked pilot with a high death chance must still keep the shield up"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn shield_up_refuses_in_overheating_sunlight_when_cast_charging_or_moved_by_cast() {
        let opts = RunOptions { poll_interval: Duration::from_secs(1), ..RunOptions::default() };

        // 1. Standing in 1,247 K overheating sunlight -> refuses without calling activate_module.
        let mut hot = gmind_client::MockClient::new();
        gmind_testgame::seed_safe_space(&mut hot);
        hot.set_default(
            "list_abilities",
            json!({"ship_powered": true, "modules": [
                {"module_id": 42, "type_name": "Displacement Shield", "active": false, "cooldown": false}
            ]}),
        );
        hot.set_default(
            "get_temperature",
            json!({"external": 1_247.0, "internal": 420.0, "overheat_at": 500.0}),
        );
        let err = execute_shield(&mut hot, true, &mut ExecContext::new(0.0, &opts))
            .await
            .expect_err("shield up in 1,247 K sunlight must refuse")
            .to_string();
        assert!(err.contains("overheating sunlight"), "{err}");
        assert!(
            hot.history().iter().all(|c| c.command != "activate_module"),
            "must not activate shield in overheating sunlight"
        );

        // 2. While a cast is charging (even in shade) -> refuses without calling activate_module.
        let mut charging = gmind_client::MockClient::new();
        gmind_testgame::seed_safe_space(&mut charging);
        charging.set_default(
            "get_temperature",
            json!({"external": 2.7, "internal": 120.0, "overheat_at": 500.0}),
        );
        charging.set_default(
            "list_abilities",
            json!({"ship_powered": true, "modules": [
                {"module_id": 42, "type_name": "Displacement Shield", "active": false, "cooldown": false}
            ]}),
        );
        charging.set_default(
            "get_cast_status",
            json!({"plotted": false, "charging": true, "phase": {"name": "charge", "left_s": 5.0}}),
        );
        let err2 = execute_shield(&mut charging, true, &mut ExecContext::new(0.0, &opts))
            .await
            .expect_err("shield up while cast charging must refuse")
            .to_string();
        assert!(err2.contains("cast is charging"), "{err2}");
        assert!(
            charging.history().iter().all(|c| c.command != "activate_module"),
            "must not activate shield while cast is charging"
        );

        // 3. Ship starts shaded at home while shield cools down, then moves 200 km via cast
        //    before cooldown ends -> refuses without calling activate_module.
        let mut moved = gmind_client::MockClient::new();
        gmind_testgame::seed_safe_space(&mut moved);
        moved.set_default(
            "get_temperature",
            json!({"external": 2.7, "internal": 120.0, "overheat_at": 500.0}),
        );
        moved.push_reply(
            "list_abilities",
            json!({"ship_powered": true, "modules": [
                {"module_id": 42, "type_name": "Displacement Shield", "active": false, "cooldown": true}
            ]}),
        );
        moved.set_default(
            "list_abilities",
            json!({"ship_powered": true, "modules": [
                {"module_id": 42, "type_name": "Displacement Shield", "active": false, "cooldown": false}
            ]}),
        );
        moved.push_reply(
            "get_ship_state",
            json!({"in_space": true, "solar_system_id": 1, "position": [0.0, 0.0, 0.0], "speed": 0.0, "max_speed": 100.0}),
        );
        moved.push_reply(
            "get_ship_state",
            json!({"in_space": true, "solar_system_id": 1, "position": [0.0, 0.0, 0.0], "speed": 0.0, "max_speed": 100.0}),
        );
        moved.set_default(
            "get_ship_state",
            json!({"in_space": true, "solar_system_id": 1, "position": [200_000.0, 0.0, 0.0], "speed": 0.0, "max_speed": 100.0}),
        );
        let err3 = execute_shield(&mut moved, true, &mut ExecContext::new(0.0, &opts))
            .await
            .expect_err("shield up after cast moved ship must refuse")
            .to_string();
        assert!(err3.contains("moved by a cast"), "{err3}");
        assert!(
            moved.history().iter().all(|c| c.command != "activate_module"),
            "must not activate shield after ship was moved by a cast"
        );
    }

    /// `MockClient` wrapper whose `wait_event` advances tokio's paused clock by `timeout` so
    /// time-bounded polling loops complete deterministically under `start_paused = true`.
    struct AdvancingMock(gmind_client::MockClient);

    impl GhostClient for AdvancingMock {
        type Beside = <gmind_client::MockClient as GhostClient>::Beside;
        async fn beside(&self) -> Result<Self::Beside> {
            self.0.beside().await
        }
        async fn call(&mut self, command: &str, arguments: Value) -> Result<Value> {
            self.0.call(command, arguments).await
        }
        async fn call_batch(&mut self, calls: &[(&str, Value)]) -> Result<Vec<Result<Value>>> {
            self.0.call_batch(calls).await
        }
        async fn wait_event(&mut self, names: &[&str], timeout: Duration) -> Result<Option<Value>> {
            tokio::time::sleep(timeout).await;
            self.0.wait_event(names, timeout).await
        }
        fn recent_events(&self, name: &str, within: Duration) -> Option<Vec<Value>> {
            self.0.recent_events(name, within)
        }
        fn holds_lease(&self) -> bool {
            self.0.holds_lease()
        }
        async fn try_claim(&mut self, name: &str, lease_s: u32) -> Result<Value> {
            self.0.try_claim(name, lease_s).await
        }
        async fn release(&mut self) -> Result<()> {
            self.0.release().await
        }
        fn kept(&mut self) -> Option<gmind_client::KeptGuard<'_>> {
            self.0.kept()
        }
        fn since_landing(&self) -> Option<Duration> {
            self.0.since_landing()
        }
        fn set_harmless(&self, ids: std::collections::HashSet<String>) {
            self.0.set_harmless(ids);
        }
        fn is_in_front(&self) -> Option<bool> {
            self.0.is_in_front()
        }
    }

    #[tokio::test(start_paused = true)]
    async fn shield_up_confirms_by_active_state_when_max_speed_lags_while_down_still_requires_motion() {
        let opts = RunOptions { poll_interval: Duration::from_secs(1), ..RunOptions::default() };

        // 1. Shield up: module reports active: true while get_ship_state keeps max_speed = 77.7
        //    past MOVES_WITHIN. Step sends a stop nudge and confirms raised via active state.
        let mut lagging_up = AdvancingMock(gmind_client::MockClient::new());
        gmind_testgame::seed_safe_space(&mut lagging_up.0);
        lagging_up.0.set_default(
            "get_temperature",
            json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
        );
        lagging_up.0.set_default(
            "get_ship_state",
            json!({"in_space": true, "solar_system_id": 1, "position": [0.0, 0.0, 0.0], "speed": 0.0, "max_speed": 77.7}),
        );
        lagging_up.0.push_reply(
            "list_abilities",
            json!({"ship_powered": true, "modules": [
                {"module_id": 42, "type_name": "Displacement Shield", "active": false, "cooldown": false}
            ]}),
        );
        lagging_up.0.set_default(
            "list_abilities",
            json!({"ship_powered": true, "modules": [
                {"module_id": 42, "type_name": "Displacement Shield", "active": true, "cooldown": false}
            ]}),
        );
        lagging_up.0.set_default("activate_module", json!({"ok": true}));
        lagging_up.0.set_default("stop", json!({"ok": true}));

        let out = execute_shield(&mut lagging_up, true, &mut ExecContext::new(0.0, &opts))
            .await
            .expect("active shield with lagging max_speed must confirm raised instead of failing");
        assert_eq!(out["shield"], "up");
        assert_eq!(out["confirmed_by_active"], true);
        assert!(
            lagging_up.0.history().iter().any(|c| c.command == "stop"),
            "expected stop nudge while max_speed lagged non-zero"
        );

        // 2. Shield down: module reports active: false while max_speed remains 0.0 -> still fails
        //    so callers never attempt movement or cast while pinned.
        let mut pinned_down = AdvancingMock(gmind_client::MockClient::new());
        gmind_testgame::seed_safe_space(&mut pinned_down.0);
        pinned_down.0.set_default(
            "get_ship_state",
            json!({"in_space": true, "solar_system_id": 1, "position": [0.0, 0.0, 0.0], "speed": 0.0, "max_speed": 0.0}),
        );
        pinned_down.0.push_reply(
            "list_abilities",
            json!({"ship_powered": true, "modules": [
                {"module_id": 42, "type_name": "Displacement Shield", "active": true, "cooldown": false}
            ]}),
        );
        pinned_down.0.set_default(
            "list_abilities",
            json!({"ship_powered": true, "modules": [
                {"module_id": 42, "type_name": "Displacement Shield", "active": false, "cooldown": true}
            ]}),
        );
        pinned_down.0.set_default("deactivate_module", json!({"ok": true}));
        let err = execute_shield(&mut pinned_down, false, &mut ExecContext::new(0.0, &opts))
            .await
            .expect_err("shield down with max_speed stuck at 0 must still fail")
            .to_string();
        assert!(err.contains("does not show it"), "{err}");
    }

    #[tokio::test(start_paused = true)]
    async fn no_second_order_goes_out_while_the_first_takes_effect() {
        let opts = RunOptions::default();
        let mut slow = AdvancingMock(gmind_client::MockClient::new());
        gmind_testgame::seed_safe_space(&mut slow.0);
        slow.0.set_default(
            "get_temperature",
            json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
        );
        slow.0.set_default(
            "get_ship_state",
            json!({"in_space": true, "solar_system_id": 1, "position": [0.0, 0.0, 0.0], "speed": 0.0, "max_speed": 0.0}),
        );
        let shows = |active: bool| {
            json!({"ship_powered": true, "modules": [
                {"module_id": 42, "type_name": "Displacement Shield", "active": active, "cooldown": false}
            ]})
        };
        // The module shows only some looks after the order that the shield goes up.
        for _ in 0..12 {
            slow.0.push_reply("list_abilities", shows(false));
        }
        slow.0.set_default("list_abilities", shows(true));
        slow.0.set_default("activate_module", json!({"active": false, "issued": true, "pending": true}));

        let out = execute_shield(&mut slow, true, &mut ExecContext::new(0.0, &opts)).await.unwrap();
        assert_eq!((&out["shield"], &out["ordered"]), (&json!("up"), &json!(true)));
        let orders = slow.0.history().iter().filter(|c| c.command == "activate_module").count();
        assert_eq!(orders, 1, "a second order went out while the first took effect");
    }

    #[tokio::test(start_paused = true)]
    async fn stale_max_speed_while_up_waits_for_drop_and_order_flight_retries_max_speed_zero() {
        let opts = RunOptions::default();
        // 1. Stale nonzero max_speed while shield is active must not let `shield down` finish in 1 s.
        let mut stale_down = AdvancingMock(gmind_client::MockClient::new());
        gmind_testgame::seed_safe_space(&mut stale_down.0);
        stale_down.0.set_default(
            "get_ship_state",
            json!({"in_space": true, "solar_system_id": 1, "position": [0.0, 0.0, 0.0], "speed": 0.0, "max_speed": 77.9}),
        );
        stale_down.0.push_reply(
            "list_abilities",
            json!({"ship_powered": true, "modules": [
                {"module_id": 42, "type_name": "Displacement Shield", "active": true, "cooldown": false}
            ]}),
        );
        stale_down.0.set_default(
            "list_abilities",
            json!({"ship_powered": true, "modules": [
                {"module_id": 42, "type_name": "Displacement Shield", "active": false, "cooldown": true}
            ]}),
        );
        stale_down.0.set_default("deactivate_module", json!({"ok": true}));

        let began = Instant::now();
        let out = execute_shield(&mut stale_down, false, &mut ExecContext::new(0.0, &opts))
            .await
            .expect("shield down after stale max_speed must settle cleanly");
        assert_eq!(out["shield"], "down");
        assert!(
            began.elapsed() >= Duration::from_secs(12),
            "must wait out the shield drop settle window instead of finishing after {:?}",
            began.elapsed()
        );

        // 2. If `fly_to` hits `Max speed is 0` while a fitted shield is inactive (spinning down),
        //    `order_flight` waits and retries until movement unlocks.
        let mut retry_mock = AdvancingMock(gmind_client::MockClient::new());
        retry_mock.0.set_default(
            "list_abilities",
            json!({"ship_powered": true, "modules": [
                {"module_id": 42, "type_name": "Displacement Shield", "active": false, "cooldown": true}
            ]}),
        );
        retry_mock.0.push_error(
            "fly_to",
            gmind_client::GameError::new(-32000, "max_speed_zero", "Max speed is 0: shield dropping"),
        );
        retry_mock.0.push_error(
            "fly_to",
            gmind_client::GameError::new(-32000, "max_speed_zero", "Max speed is 0: shield dropping"),
        );
        retry_mock.0.push_reply("fly_to", json!({"ok": true}));
        let res = crate::exec::nav::order_flight(
            &mut retry_mock,
            json!({"ball_id": 0, "x": 100.0, "y": 0.0, "z": 0.0, "distance": 10.0}),
        )
        .await
        .expect("order_flight must retry Max speed is 0 while shield spins down");
        assert_eq!(res["ok"], true);
        let fly_calls = retry_mock.0.history().iter().filter(|c| c.command == "fly_to").count();
        assert_eq!(fly_calls, 3);
    }
}

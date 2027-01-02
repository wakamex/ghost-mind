//! Flights that the game guides, watched until they end or something comes up.


pub use gmind_spec::run_options::is_self_cloak_error;

use crate::exec::ExecContext;
use crate::exec::combat::helm::{self, LOOK as HELM_LOOK, STILL_AFTER, StillNose, TURNS_FOR_SURE, shows_leap};
use crate::exec::dock::{docked, undock};
use crate::exec::gate::{check_signals, verify_snapshot};
use crate::exec::leap::coast_tau_s;
use crate::exec::nav::{
    NoWay, choose_flight, clear_held_throttle, ensure_arrived, flight_end, is_held_throttle_end, log_choice,
    order_flight, travel_near, travel_near_for_drill,
};
use crate::exec::pace::{Patience, SOON, arrival_due, up_to};
use crate::exec::route::{Flight, Way, fly_round_walls};
use crate::exec::shell::look_after;
use crate::resolve::{
    add, norm, object_ball_id, parse_vec3, record_permanent_leap_refusal, resolve_usable_leap_id,
    scale, sub,
};
use crate::runner::{RunOptions, on_heap};
use crate::safety::{SafetySnapshot, judge_players, look, read_safety_snapshot, read_safety_snapshot_with};
use anyhow::{Context, Result, ensure};
use ghost_world::flight::{Held, Keys, Moving, UP};
use ghost_world::leap::Stretch;
use ghost_world::rendezvous::{Rendezvous, RendezvousLook};
use ghost_world::shapes::{Vec3, cross, dot, normalize, parse_id_string};
use ghost_world::wire::parse_fitted_modules;
use gmind_client::GhostClient;
use serde_json::{Value, json};
use std::time::Duration;
use tokio::time::Instant;

/// Fraction of max speed commanded briefly to end a post-gate-jump cloak.
pub const CLOAK_BREAK_THROTTLE: f64 = 0.1;
/// Maximum time to wait for a small throttle pulse to register motion and break gate cloak.
const CLOAK_BREAK_WAIT: Duration = Duration::from_secs(2);
/// Fallback guided nudge distance (m) if `set_throttle` alone leaves the ship in `stop` mode.
const CLOAK_BREAK_FALLBACK_M: f64 = 200.0;


/// Returns the most recent notify `game_message` within `within` that reports our own cloak
/// interfering with ship systems, if any.
pub fn recent_cloak_message(client: &impl GhostClient, within: Duration) -> Option<String> {
    let messages = client.recent_events("game_message", within)?;
    messages.iter().rev().find_map(|msg| {
        let payload = &msg["payload"];
        let text = payload["text"].as_str()?;
        (payload["kind"] == "notify" && is_self_cloak_error(text)).then(|| text.to_owned())
    })
}

/// Checks both an optional error text and recent `game_message` notify events for a refusal
/// caused by our own ship being cloaked.
pub fn is_cloak_refusal(
    client: &impl GhostClient,
    err_text: Option<&str>,
    within: Duration,
) -> Option<String> {
    if let Some(text) = err_text.filter(|t| is_self_cloak_error(t)) {
        return Some(text.to_owned());
    }
    recent_cloak_message(client, within)
}

/// If the ship is known to be under a post-gate-jump cloak, ends the cloak with a short low-throttle
/// pulse before a scan, loot, take, or module action. No-op (zero extra RPCs) when not cloaked.
pub async fn ensure_uncloaked(
    client: &mut impl GhostClient,
    ctx: &mut ExecContext<'_>,
    why: &str,
) -> Result<bool> {
    if !ctx.options.signals.as_ref().is_some_and(|s| s.is_cloaked()) {
        return Ok(false);
    }
    break_cloak(client, ctx, why).await
}

/// Ends an active gate cloak by briefly applying non-zero throttle (`set_throttle(0.1)`) and
/// stopping again. Returns `Ok(true)` if the ship moved (or was already moving/uncloaked), and
/// `Ok(false)` if movement was unavailable (docked, berthed, held still, or `set_throttle` /
/// `fly_to` failed to move the ship).
pub async fn break_cloak(
    client: &mut impl GhostClient,
    ctx: &mut ExecContext<'_>,
    why: &str,
) -> Result<bool> {
    let clear = |ctx: &ExecContext<'_>| {
        if let Some(signals) = &ctx.options.signals {
            signals.clear_cloak();
            signals.feed.forget("game_message", |ev| {
                ev["payload"]["kind"] == "notify"
                    && ev["payload"]["text"].as_str().is_some_and(is_self_cloak_error)
            });
        }
    };
    if let Ok(state) = client.call("get_ship_state", json!({})).await {
        if state["in_space"] == false || state["berthed"] == true {
            clear(ctx);
            return Ok(false);
        }
        if state["max_speed"].as_f64() == Some(0.0) {
            ctx.options.log_decision(
                "cloak_break_failed",
                json!({"reason": why, "error": "ship cannot move (max_speed is 0)"}),
            );
            return Ok(false);
        }
        let speed = state["speed"].as_f64().unwrap_or(0.0);
        let frac = state["speed_fraction"].as_f64().unwrap_or(0.0);
        if speed >= 0.5 || frac.abs() >= 0.01 {
            clear(ctx);
            return Ok(true);
        }
    }

    wait_for_flight_unsuppressed(client, ctx.options).await;
    if let Err(err) = client
        .call("set_throttle", json!({"fraction": CLOAK_BREAK_THROTTLE}))
        .await
    {
        if let Some(signals) = &ctx.options.signals {
            signals.note_cloaked();
        }
        ctx.options.log_decision(
            "cloak_break_failed",
            json!({"reason": why, "error": format!("{err:#}")}),
        );
        return Ok(false);
    }

    let poll = up_to(Duration::from_millis(250), ctx.options.poll_interval);
    let min_wait = up_to(Duration::from_millis(500), ctx.options.poll_interval);
    let max_wait = up_to(CLOAK_BREAK_WAIT, ctx.options.poll_interval);
    let started = tokio::time::Instant::now();
    let mut moved = false;
    loop {
        if !poll.is_zero()
            && let Err(err) = ctx.watch(client, &[], poll, "ending gate cloak").await
        {
            let _ = client.call("set_throttle", json!({"fraction": 0.0})).await;
            let _ = client.call("stop", json!({})).await;
            return Err(err);
        }
        if let Ok(state) = client.call("get_ship_state", json!({})).await {
            let speed = state["speed"].as_f64().unwrap_or(0.0);
            let mode = state["mode_name"].as_str().unwrap_or("");
            if speed >= 0.25 || (!mode.is_empty() && mode != "stop") {
                moved = true;
            }
        }
        let elapsed = started.elapsed();
        if (moved && elapsed >= min_wait) || elapsed >= max_wait {
            break;
        }
    }

    let mut method = "set_throttle";
    let mut fly_to_succeeded = false;
    if !moved
        && let Ok(state) = client.call("get_ship_state", json!({})).await
        && let Some(pos) = parse_vec3(&state["position"])
    {
        let fwd = client
            .call("get_flight_input", json!({}))
            .await
            .ok()
            .and_then(|fi| parse_vec3(&fi["forward"]))
            .filter(|&v| norm(v) > 0.5)
            .unwrap_or([1.0, 0.0, 0.0]);
        let target = add(pos, scale(fwd, CLOAK_BREAK_FALLBACK_M));
        let flight = json!({
            "ball_id": 0,
            "x": target[0],
            "y": target[1],
            "z": target[2],
            "distance": 50.0,
            "go_around": false,
        });
        if client.call("fly_to", flight).await.is_ok() {
            method = "fly_to";
            fly_to_succeeded = true;
            let nudge = up_to(Duration::from_secs(1), ctx.options.poll_interval);
            if !nudge.is_zero()
                && let Err(err) = ctx.watch(client, &[], nudge, "ending gate cloak").await
            {
                let _ = client.call("set_throttle", json!({"fraction": 0.0})).await;
                let _ = client.call("stop", json!({})).await;
                return Err(err);
            }
        }
    }

    let _ = client.call("set_throttle", json!({"fraction": 0.0})).await;
    let _ = client.call("stop", json!({})).await;
    if !(moved || fly_to_succeeded) {
        ctx.options.log_decision(
            "cloak_break_failed",
            json!({"reason": why, "error": "ship did not move after throttle pulse"}),
        );
        return Ok(false);
    }
    let settle = up_to(Duration::from_millis(500), ctx.options.poll_interval);
    if !settle.is_zero() {
        ctx.watch(client, &[], settle, "settling after ending gate cloak").await?;
    }
    clear(ctx);
    ctx.options.log_decision("cloak_broken", json!({"reason": why, "method": method}));
    Ok(true)
}

pub async fn fly_point_guarded(
    client: &mut impl GhostClient,
    point: [f64; 3],
    gap_m: f64,
    baseline_hull_damage: f64,
    options: &RunOptions,
) -> Result<SafetySnapshot> {
    fly_point_guarded_inner(client, point, gap_m, baseline_hull_damage, options, None).await
}

pub(crate) async fn fly_point_guarded_with_ctx(
    client: &mut impl GhostClient,
    point: [f64; 3],
    gap_m: f64,
    ctx: &mut ExecContext<'_>,
) -> Result<SafetySnapshot> {
    let (hull_damage, options) = (ctx.baseline_hull_damage, ctx.options);
    fly_point_guarded_inner(client, point, gap_m, hull_damage, options, Some(ctx)).await
}

async fn fly_point_guarded_inner(
    client: &mut impl GhostClient,
    point: [f64; 3],
    gap_m: f64,
    baseline_hull_damage: f64,
    options: &RunOptions,
    mut ctx: Option<&mut ExecContext<'_>>,
) -> Result<SafetySnapshot> {
    wait_for_flight_unsuppressed(client, options).await;
    let flight = json!({
        "ball_id": 0,
        "x": point[0],
        "y": point[1],
        "z": point[2],
        "distance": gap_m,
        "go_around": true,
    });
    let to = Destination::Point(point);
    let mut cleared_overlap = false;
    let mut throttle_retries = 0u8;
    loop {
        if let Some(ctx) = ctx.as_deref_mut() {
            ctx.darken_early_beams(client).await;
        }
        order_flight(client, flight.clone()).await.context("fly_to point failed")?;
        if let Some(ctx) = ctx.as_deref_mut() {
            ctx.allow_early_beams();
        }
        match monitor_guided_flight_outcome(
            client,
            to,
            gap_m,
            baseline_hull_damage,
            options,
            ctx.as_deref_mut(),
        )
        .await?
        {
            GuidedOutcome::Finished(snap) => {
                let end = flight_end(client).await.unwrap_or_default();
                if is_held_throttle_end(&end) && throttle_retries < 2 {
                    throttle_retries += 1;
                    clear_held_throttle(client, options).await;
                    continue;
                }
                ensure!(
                    end.is_empty() || end.starts_with("arrived"),
                    NoWay(format!("the flight ended short: {end}"))
                );
                return Ok(snap);
            }
            GuidedOutcome::StoppedCloseEnough(snap) => return Ok(snap),
            GuidedOutcome::DetourStalled(err) => {
                if !cleared_overlap {
                    cleared_overlap = true;
                    if let Some(ctx) = ctx.as_deref_mut() {
                        ctx.darken_early_beams(client).await;
                    }
                    match try_clear_overlapping_obstacle(client, to, baseline_hull_damage, options).await? {
                        OverlapClear::Cleared => continue,
                        OverlapClear::NoOverlap => return Err(err.into()),
                        OverlapClear::Blocked {
                            blocker_name,
                            blocker_id,
                            reason,
                        } => {
                            return Err(NoWay(format!(
                                "{err}; blocked by {blocker_name} ({blocker_id}): {reason}"
                            ))
                            .into());
                        }
                    }
                }
                return Err(err.into());
            }
        }
    }
}

/// Waits until the game gives the ship back (`suppressed`), which it does 6 s after a landing. Until
/// then it takes `fly_to` but ends the flight at once, and it refuses scans. Undocks a docked ship.
pub async fn wait_for_flight_unsuppressed(
    client: &mut impl GhostClient,
    options: &RunOptions,
) {
    let mut patience = Patience::new(15, options.poll_interval);
    let look = SOON.min(options.poll_interval);
    let mut first = true;
    while let Ok(flight) = client.call("get_flight_input", json!({})).await
        && flight["suppressed"].as_bool() == Some(true)
    {
        if std::mem::take(&mut first) && docked(client).await {
            let _ = undock(client, options).await;
        } else if !patience.wait(client, &[], look).await {
            break;
        }
    }
}

/// Outcome of [`rendezvous_with_ship`].
#[derive(Debug, Clone)]
pub enum RendezvousOutcome {
    /// Arrived within `ready_m` of the target ship with relative velocity settled (or completed
    /// via guided-flight fallback when manual-flight telemetry was unavailable).
    Arrived(SafetySnapshot),
    /// Yielded early because the target ship is actively closing toward us (only returned when
    /// `yield_if_partner_closing` is true).
    PartnerClosing(SafetySnapshot),
}

/// Look projection lead time (s) for manual rendezvous orders, matching `combat::helm`.
const RENDEZVOUS_LAG_S: f64 = 0.2;
/// Safety snapshot cadence during 4 Hz rendezvous control (keeps total wire traffic well below
/// 20 req/s while `check_signals` runs locally on every 250 ms tick).
const RENDEZVOUS_SAFETY_EVERY: Duration = Duration::from_secs(2);
/// Capacitor reserve (MJ) kept untouched by rendezvous Leaps.
const RENDEZVOUS_CAP_RESERVE_MJ: f64 = 20.0;
/// Leap capacitor drain estimate (MW) between `get_vitals` snapshots.
const RENDEZVOUS_LEAP_MW: f64 = ghost_world::leap::DEFAULT_LEAP_CAP_DRAIN_MW;
/// Minimum radial closing speed (m/s) of the partner toward us that counts as the partner closing.
const PARTNER_CLOSING_MPS: f64 = 15.0;
/// Maximum plausible target ship speed (m/s) before treating a jump as a cast/teleport.
const MAX_TRACKED_SPEED_MPS: f64 = 25_000.0;

#[derive(Default)]
struct TargetTrack {
    samples: Vec<(Instant, Vec3)>,
}

impl TargetTrack {
    fn record(&mut self, at: Instant, pos: Vec3) -> Vec3 {
        if let Some(&(prev_t, prev_p)) = self.samples.last() {
            let dt = at.saturating_duration_since(prev_t).as_secs_f64();
            if dt <= 0.0 {
                return self.velocity();
            }
            if dt > 3.0 || norm(sub(pos, prev_p)) / dt > MAX_TRACKED_SPEED_MPS {
                self.samples.clear();
            }
        }
        self.samples.push((at, pos));
        if self.samples.len() > 4 {
            self.samples.remove(0);
        }
        self.velocity()
    }

    fn velocity(&self) -> Vec3 {
        let Some(&(t1, p1)) = self.samples.last() else { return [0.0; 3] };
        let prev = self
            .samples
            .iter()
            .rev()
            .skip(1)
            .find(|(t, _)| t1.saturating_duration_since(*t).as_secs_f64() >= 0.20)
            .or_else(|| {
                self.samples
                    .iter()
                    .rev()
                    .skip(1)
                    .find(|(t, _)| t1.saturating_duration_since(*t).as_secs_f64() >= 0.05)
            });
        match prev {
            Some(&(t0, p0)) => {
                let dt = t1.saturating_duration_since(t0).as_secs_f64();
                if dt > 1e-6 { scale(sub(p1, p0), 1.0 / dt) } else { [0.0; 3] }
            }
            None => [0.0; 3],
        }
    }
}

#[derive(Default)]
struct ManualFlightState {
    manual: bool,
    held: Held,
    throttle: f64,
    leap_since: Option<Instant>,
    still_nose: StillNose,
    /// First time and `(nose, pos)` observed with zero rotation under commanded pitch/yaw across
    /// manual-flight release-and-retake retries, plus retry count.
    rotation_stall: Option<(Instant, Vec3, Vec3)>,
    rotation_resets: u32,
    /// The ball and the item of our own ship, and the ball and the name of the one that it flies to.
    own_ids: Vec<String>,
    target: (String, String),
    around: Vec<Neighbour>,
    /// The way past them that the last order took.
    past: Option<Vec3>,
    touches: u32,
}

/// Another ship near the way.
struct Neighbour {
    ball_id: String,
    name: String,
    /// Its centre, and how near the centres of the two ships are when the hulls touch. `None` until the next look.
    place: Option<(Vec3, f64)>,
}

/// How near (m) another ship is for the way to lead round it.
const AROUND_M: f64 = 2_000.0;
/// So many ships are looked at, the nearest ones: together with the other six calls of a look a batch may hold 16.
const MOST_AROUND: usize = 10;
/// A ship that sets off among others that stand hull to hull can brush against one. After more than this it gives up.
const MOST_TOUCHES: u32 = 4;

/// Takes the ships around from a `list_ships` reply, without the target, our own and those berthed to ours, which move along with it.
/// The places that are known stay.
fn note_ships_around(state: &mut ManualFlightState, listed: &Value) {
    let ManualFlightState { own_ids, target, around, .. } = state;
    let ships = listed["ships"].as_array().into_iter().flatten();
    if let Some(name) = ships.clone().find(|ship| object_ball_id(ship).as_ref() == Some(&target.0)).and_then(|ship| ship["name"].as_str()) {
        name.clone_into(&mut target.1);
    }
    let mut near: Vec<(f64, String, String)> = ships
        .filter_map(|ship| {
            let (ball_id, gap_m) = (object_ball_id(ship)?, ship["distance"].as_f64()?);
            let is_berthed = parse_id_string(&ship["berth_host_id"]).is_some_and(|host| own_ids.contains(&host));
            let is_other = ball_id != target.0 && !own_ids.contains(&ball_id) && !is_berthed && gap_m <= AROUND_M;
            is_other.then(|| (gap_m, ball_id, ship["name"].as_str().unwrap_or("a ship").to_owned()))
        })
        .collect();
    near.sort_by(|a, b| a.0.total_cmp(&b.0));
    near.truncate(MOST_AROUND);
    let mut known = std::mem::take(around);
    *around = near
        .into_iter()
        .map(|(_, ball_id, name)| {
            let place = known.iter_mut().find(|ship| ship.ball_id == ball_id).and_then(|ship| ship.place.take());
            Neighbour { ball_id, name, place }
        })
        .collect();
}

/// The centre of a ship, and how near it is to ours when the hulls touch, from a `get_direction` reply at `here`.
fn place_in(way: &Value, here: Vec3) -> Option<(Vec3, f64)> {
    let centre_m = way["centre_distance"].as_f64().filter(|m| m.is_finite() && *m > 0.0)?;
    let gap_m = way["distance"].as_f64()?.max(0.0);
    Some((add(here, scale(parse_vec3(&way["direction"])?, centre_m)), (centre_m - gap_m).max(0.0)))
}

/// How long manual rendezvous or guided align may command pitch/yaw with zero measurable attitude
/// or position change before failing with `rendezvous_no_rotation_authority`.
const NO_ROTATION_AUTHORITY_AFTER: Duration = Duration::from_secs(15);
const NO_ROTATION_MIN_RESETS: u32 = 3;
const ROTATION_STALL_RAD: f64 = 0.01;
const ROTATION_STALL_POS_M: f64 = 2.0;

/// Summarizes fitted online/offline Thruster or propulsion modules from `list_modules` for
/// rotation-authority stall diagnostics.
async fn thruster_authority_summary(client: &mut impl GhostClient) -> (usize, usize, String) {
    let Ok(mods) = client.call("list_modules", json!({})).await else {
        return (0, 0, "list_modules unavailable".to_owned());
    };
    let mut online = 0usize;
    let mut offline = 0usize;
    for m in mods["modules"].as_array().into_iter().flatten() {
        let ty = m["type_name"]
            .as_str()
            .or_else(|| m["name"].as_str())
            .unwrap_or("");
        let grp = m["group_name"].as_str().unwrap_or("");
        let is_thruster = ty.eq_ignore_ascii_case("Thruster")
            || ty.to_ascii_lowercase().contains("thruster")
            || ty.to_ascii_lowercase().contains("rcs")
            || grp.eq_ignore_ascii_case("Propulsion");
        if is_thruster {
            if m["online"].as_bool().unwrap_or(true) {
                online += 1;
            } else {
                offline += 1;
            }
        }
    }
    let note = if online == 0 && offline == 0 {
        "no online Thruster or RCS module fitted".to_owned()
    } else if online == 0 {
        format!("no online Thruster fitted ({offline} offline)")
    } else {
        format!("{online} online Thruster(s), {offline} offline")
    };
    (online, offline, note)
}

fn manual_keys_json(keys: Keys) -> Value {
    json!({
        "pitch": keys.pitch,
        "yaw": keys.yaw,
        "roll": 0,
        "horizontal_strafe": 0,
        "vertical_strafe": 0,
        "brake": 0,
    })
}

async fn release_manual_flight(
    client: &mut impl GhostClient,
    leap_id: Option<&Value>,
    state: &mut ManualFlightState,
    stop_ship: bool,
) {
    if state.held.keys != Keys::default() {
        let _ = client.call("set_flight_input", manual_keys_json(Keys::default())).await;
        state.held.keys = Keys::default();
    }
    if state.held.leap {
        if let Some(id) = leap_id {
            gmind_spec::helm::release_leap(client, id, crate::exec::leap::LEAPING_MPS, stop_ship).await;
        }
        state.held.leap = false;
        state.leap_since = None;
    }
    if state.throttle > 0.0 {
        let _ = client.call("set_throttle", json!({"fraction": 0.0})).await;
        state.throttle = 0.0;
    }
    if state.manual {
        let _ = client.call("set_flight_mode", json!({"assisted": true})).await;
        state.manual = false;
    }
    if stop_ship {
        let _ = client.call("stop", json!({})).await;
    }
}

async fn fly_object_guided_fallback(
    client: &mut impl GhostClient,
    ball_id: &str,
    gap_m: f64,
    baseline_hull_damage: f64,
    options: &RunOptions,
    check_arrived: bool,
) -> Result<SafetySnapshot> {
    let mut ctx = ExecContext::new(baseline_hull_damage, options);
    Box::pin(travel_near(client, ball_id, gap_m, &mut ctx)).await?;
    crate::exec::route::check_sunlit_object_approach(
        client,
        ball_id,
        gap_m,
        gap_m,
        "guided object approach",
        &mut ctx,
    )
    .await?;
    if check_arrived {
        steer_to_object_checked(client, ball_id, gap_m, baseline_hull_damage, options).await
    } else {
        steer_to_object(client, ball_id, gap_m, baseline_hull_damage, options).await
    }
}

/// Closes to `gap_m` from a stationary or moving ship (`ball_id`) using the 4 Hz closed-loop
/// `ghost_world::rendezvous::Rendezvous` manual-flight controller (`set_flight_input`,
/// `set_throttle`, and braking-enveloped short Leap bursts).
///
/// Falls back cleanly to `travel_near` + `steer_to_object` when ship mass stats or 3D direction /
/// nose telemetry are unavailable (for example in minimal mock fixtures). Always releases manual
/// flight inputs, deactivates Leap, and restores Assisted Flight on any exit path.
pub async fn rendezvous_with_ship(
    client: &mut impl GhostClient,
    ball_id: &str,
    gap_m: f64,
    ready_m: f64,
    yield_if_partner_closing: bool,
    baseline_hull_damage: f64,
    options: &RunOptions,
) -> Result<RendezvousOutcome> {
    rendezvous_with_ship_inner(
        client,
        ball_id,
        gap_m,
        ready_m,
        yield_if_partner_closing,
        baseline_hull_damage,
        options,
        false,
    )
    .await
}

/// For a `flight` step (`is_flight_step`) the ship chooses between its Leap and its engines by what each costs it, and a
/// guided flight that takes the place of the rendezvous has to have arrived.
#[allow(clippy::too_many_arguments)]
async fn rendezvous_with_ship_inner(
    client: &mut impl GhostClient,
    ball_id: &str,
    gap_m: f64,
    ready_m: f64,
    yield_if_partner_closing: bool,
    baseline_hull_damage: f64,
    options: &RunOptions,
    is_flight_step: bool,
) -> Result<RendezvousOutcome> {
    wait_for_flight_unsuppressed(client, options).await;

    let setup = [
        ("get_ship_state", json!({})),
        ("get_ship_stats", json!({})),
        ("get_flight_input", json!({})),
        ("get_direction", json!({"ball_id": ball_id})),
    ];
    let mut replies = client.call_batch(&setup).await.context("reading rendezvous setup")?.into_iter();
    let ship_state = replies.next().and_then(Result::ok).unwrap_or_default();
    let stats = replies.next().and_then(Result::ok).unwrap_or_default();
    let input = replies.next().and_then(Result::ok).unwrap_or_default();
    let way = match replies.next() {
        Some(Ok(v)) => v,
        Some(Err(err)) => return Err(err).with_context(|| format!("target ship {ball_id} unavailable for rendezvous")),
        None => Value::Null,
    };

    if way["distance"].as_f64().is_some_and(|d| d <= ready_m)
        && ship_state["speed"].as_f64().is_some_and(|s| s < 1.0)
    {
        let snap = look(client, &options.limits, options).await?;
        verify_snapshot(client, &snap, baseline_hull_damage, &options.limits, options, "aborted rendezvous for safety").await?;
        return Ok(RendezvousOutcome::Arrived(snap));
    }

    let ship_ball_id = object_ball_id(&ship_state);
    let leap_id = resolve_usable_leap_id(client, ship_ball_id.as_deref()).await;
    let (leap_mps, online_leaps) = if leap_id.is_some() {
        let measured = client
            .kept()
            .and_then(|kept| kept.leap.clone())
            .filter(|(id, _)| Some(id.as_str()) == ship_ball_id.as_deref())
            .map(|(_, mps)| mps);
        let cached_online = client
            .kept()
            .and_then(|kept| kept.online_leaps.clone())
            .filter(|(id, ids)| Some(id.as_str()) == ship_ball_id.as_deref() && !ids.is_empty())
            .map(|(_, ids)| ids.len());
        match (measured, cached_online) {
            (Some(mps), Some(n)) => (mps, n),
            (mps_opt, n_opt) => {
                let parsed = parse_fitted_modules(&client.call("list_modules", json!({})).await.unwrap_or_default());
                (
                    mps_opt.unwrap_or(parsed.estimated_leap_speed_mps),
                    n_opt.unwrap_or(parsed.online_leap_engines.max(1)),
                )
            }
        }
    } else {
        (0.0, 0)
    };

    let has_telemetry = parse_vec3(&ship_state["position"]).is_some()
        && parse_vec3(&input["forward"]).is_some()
        && way["centre_distance"].as_f64().is_some()
        && (parse_vec3(&way["direction"]).is_some()
            || way["distance"].as_f64().is_some_and(|d| d <= ready_m));
    let Some(mut flyer) = helm::flyer(&stats, leap_mps).filter(|_| has_telemetry) else {
        let snap = fly_object_guided_fallback(
            client,
            ball_id,
            gap_m,
            baseline_hull_damage,
            options,
            is_flight_step,
        )
        .await?;
        return Ok(RendezvousOutcome::Arrived(snap));
    };
    if leap_id.is_none() {
        flyer.leap_mps = flyer.engine_mps;
    }
    if let Some(live_max) = ship_state["max_speed"].as_f64() {
        if live_max == 0.0 {
            return Err(NoWay("ship cannot move (max_speed is 0)".into()).into());
        }
        if live_max <= 500.0 && live_max > 1.0 {
            flyer.engine_mps = live_max;
            if leap_id.is_none() {
                flyer.leap_mps = live_max;
            }
        }
    }

    // From how far the engines take the ship there, when it does not leap.
    let mut engines_from_m = None;
    if is_flight_step
        && leap_id.is_some()
        && let Some(here) = parse_vec3(&ship_state["position"])
        && let Some(distance_m) = way["distance"].as_f64().filter(|distance_m| *distance_m > gap_m)
    {
        let to = parse_vec3(&way["direction"]).map_or(here, |line| add(here, scale(line, distance_m)));
        let mut ctx = ExecContext::new(baseline_hull_damage, options);
        let stretch = Stretch::to_point(distance_m, gap_m);
        let choice = Box::pin(choose_flight(client, stretch, to, &mut ctx)).await?;
        if let Some(ref choice) = choice {
            log_choice(options, distance_m, choice);
        }
        if !choice.is_some_and(|choice| choice.leaps) {
            engines_from_m = Some(distance_m);
        }
    }

    let ready = ready_m.max(gap_m + 5.0);
    let leap_mw = if online_leaps > 0 {
        ghost_world::leap::leaps_drain_mw(online_leaps)
    } else {
        RENDEZVOUS_LEAP_MW
    };
    let mut ctrl = Rendezvous {
        ship: flyer,
        gap_m,
        ready_m: ready,
        settle_mps: (gap_m * 0.15).clamp(5.0, 15.0),
        leap_mw,
        keeps_mj: RENDEZVOUS_CAP_RESERVE_MJ,
        step_s: HELM_LOOK.as_secs_f64(),
    };

    let mut flight_state = ManualFlightState {
        own_ids: ship_ball_id.iter().cloned().chain(parse_id_string(&ship_state["ship_item_id"])).collect(),
        target: (ball_id.to_owned(), String::new()),
        ..ManualFlightState::default()
    };
    let result = rendezvous_loop(
        client,
        ball_id,
        ship_ball_id.as_deref(),
        &mut ctrl,
        leap_id.clone(),
        engines_from_m,
        yield_if_partner_closing,
        baseline_hull_damage,
        options,
        &mut flight_state,
    )
    .await;

    let stop_ship = match &result {
        Ok(RendezvousOutcome::Arrived(_)) => flight_state.held.leap,
        Ok(RendezvousOutcome::PartnerClosing(_)) | Err(_) => true,
    };
    release_manual_flight(client, leap_id.as_ref(), &mut flight_state, stop_ship).await;
    result
}

/// A ship whose engines are to take it there `engines_from_m` leaps only once the other one gets farther away than that.
#[allow(clippy::too_many_arguments)]
async fn rendezvous_loop(
    client: &mut impl GhostClient,
    ball_id: &str,
    ship_ball_id: Option<&str>,
    ctrl: &mut Rendezvous,
    mut leap_id: Option<Value>,
    engines_from_m: Option<f64>,
    yield_if_partner_closing: bool,
    baseline_hull_damage: f64,
    options: &RunOptions,
    state: &mut ManualFlightState,
) -> Result<RendezvousOutcome> {
    // (a slow ship on its engines may need longer: twice the time that the way takes, as for a travel)
    let engines_s = engines_from_m.map_or(0.0, |far_m| 2.0 * far_m / ctrl.ship.engine_mps.max(1.0));
    let max_s = (options.max_flight_polls as f64 * options.poll_interval.as_secs_f64().max(1.0))
        .clamp(120.0, 600.0)
        .max(engines_s);
    let deadline = Instant::now() + Duration::from_secs_f64(max_s);
    let mut track = TargetTrack::default();
    let mut model: Option<(Instant, Moving)> = None;
    let mut last_safety: Option<(Instant, SafetySnapshot)> = None;
    let mut charge_mj = 250.0;
    let mut charge_at = Instant::now();
    let mut partner_closing_ticks: u32 = 0;
    const LEAP_REFUSAL_BACKOFF: Duration = Duration::from_secs(5);
    let mut leap_retry_after: Option<Instant> = None;
    if let Ok(listed) = client.call("list_ships", json!({})).await {
        note_ships_around(state, &listed);
    }

    loop {
        check_signals(client, options, &options.limits, "rendezvous", true).await?;

        let now = Instant::now();
        if now >= deadline {
            return Err(NoWay(format!("rendezvous with {ball_id} did not finish within {max_s:.0}s")).into());
        }

        let need_safety = last_safety
            .as_ref()
            .is_none_or(|(at, _)| now.saturating_duration_since(*at) >= RENDEZVOUS_SAFETY_EVERY);

        let (ship_state, way, input) = if need_safety {
            let mut extra = vec![
                ("get_direction", json!({"ball_id": ball_id})),
                ("get_flight_input", json!({})),
            ];
            extra.extend(state.around.iter().map(|ship| ("get_direction", json!({"ball_id": ship.ball_id}))));
            let (mut snap, [ship, ships], mut replies) =
                read_safety_snapshot_with(client, &options.limits, &extra).await?;
            on_heap(|| judge_players(client, &mut snap, &options.limits, options, false, false)).await;
            verify_snapshot(
                client,
                &snap,
                baseline_hull_damage,
                &options.limits,
                options,
                "aborted rendezvous for safety",
            )
            .await?;
            look_after(client, &snap, options).await;
            charge_mj = snap.capacitor;
            charge_at = Instant::now();
            last_safety = Some((charge_at, snap));
            let way = match replies.remove(0) {
                Ok(v) => v,
                Err(err) => {
                    return Err(NoWay(format!("target ship {ball_id} left view during rendezvous: {err}")).into());
                }
            };
            let input = replies.remove(0).unwrap_or_default();
            if let Some(here) = parse_vec3(&ship["position"]) {
                for (around, way) in state.around.iter_mut().zip(replies) {
                    around.place = way.ok().and_then(|way| place_in(&way, here));
                }
            }
            note_ships_around(state, &ships);
            (ship, way, input)
        } else {
            let calls = [
                ("get_ship_state", json!({})),
                ("get_direction", json!({"ball_id": ball_id})),
                ("get_flight_input", json!({})),
            ];
            let mut replies = client.call_batch(&calls).await.context("rendezvous look")?.into_iter();
            let ship = replies.next().context("missing get_ship_state")??;
            let way = match replies.next().context("missing get_direction")? {
                Ok(v) => v,
                Err(err) => {
                    return Err(NoWay(format!("target ship {ball_id} left view during rendezvous: {err}")).into());
                }
            };
            let input = replies.next().and_then(Result::ok).unwrap_or_default();
            (ship, way, input)
        };

        let asked = Instant::now();
        let ship_pos = parse_vec3(&ship_state["position"])
            .ok_or_else(|| NoWay("ship position missing during rendezvous".into()))?;
        let ship_vel = parse_vec3(&ship_state["velocity"]).unwrap_or([0.0; 3]);
        let ship_nose = parse_vec3(&input["forward"]).unwrap_or([1.0, 0.0, 0.0]);
        let ship_up = parse_vec3(&input["up"]).unwrap_or(UP);
        let assisted = input["assisted_flight"] == true;
        let centre_m = way["centre_distance"].as_f64().unwrap_or(0.0);
        let surface_gap_m = way["distance"].as_f64().unwrap_or(centre_m).max(0.0);
        let radius_sum_m = (centre_m - surface_gap_m).max(0.0);
        let to_target = parse_vec3(&way["direction"])
            .map(|dir| scale(dir, centre_m))
            .unwrap_or([0.0; 3]);
        let target_pos = add(ship_pos, to_target);
        let target_vel = track.record(asked, target_pos);

        if state.held.leap
            && state.leap_since.is_some_and(|t| asked.saturating_duration_since(t) > Duration::from_millis(600))
            && !shows_leap(&ship_state)
        {
            state.held.leap = false;
            state.leap_since = None;
        }

        let rel_speed = norm(sub(ship_vel, target_vel));
        if !state.held.leap && surface_gap_m <= ctrl.ready_m && rel_speed <= ctrl.settle_mps {
            let snap = match last_safety {
                Some((_, snap)) => snap,
                None => read_safety_snapshot(client, &options.limits).await?,
            };
            return Ok(RendezvousOutcome::Arrived(snap));
        }

        if yield_if_partner_closing && surface_gap_m > ctrl.ready_m && track.samples.len() >= 2 {
            let line = normalize(to_target).unwrap_or(ship_nose);
            let partner_closing_mps = -dot(target_vel, line);
            if partner_closing_mps >= PARTNER_CLOSING_MPS {
                partner_closing_ticks += 1;
                if partner_closing_ticks >= 2 {
                    let snap = match last_safety {
                        Some((_, snap)) => snap,
                        None => read_safety_snapshot(client, &options.limits).await?,
                    };
                    return Ok(RendezvousOutcome::PartnerClosing(snap));
                }
            } else {
                partner_closing_ticks = 0;
            }
        }

        let turns = match model {
            Some((prev_t, prev_m)) => {
                let dt = asked.saturating_duration_since(prev_t).as_secs_f64().clamp(0.0, 1.0);
                ctrl.ship.flies_at(&prev_m, &state.held, state.throttle, dt).turns
            }
            None => [0.0; 2],
        };
        let now_moving = Moving { at: ship_pos, velocity: ship_vel, nose: ship_nose, up: ship_up, turns };
        model = Some((asked, now_moving));

        let charge_dt = asked.saturating_duration_since(charge_at).as_secs_f64();
        let est_charge = if state.held.leap {
            (charge_mj - ctrl.leap_mw * charge_dt).max(0.0)
        } else {
            charge_mj
        };

        let then = ctrl.ship.flies_at(&now_moving, &state.held, state.throttle, RENDEZVOUS_LAG_S);
        let target_then = add(target_pos, scale(target_vel, RENDEZVOUS_LAG_S));
        let to_target_then = sub(target_then, then.at);
        let surface_gap_then = (norm(to_target_then) - radius_sum_m).max(0.0);

        let others: Vec<(Vec3, f64)> =
            state.around.iter().filter_map(|ship| ship.place).map(|(at, touch_m)| (sub(at, then.at), touch_m)).collect();

        let leap_cooling_back = leap_retry_after.is_some_and(|until| now < until);
        let on_engines = engines_from_m.is_some_and(|far_m| surface_gap_m <= 1.1 * far_m);
        let mut order = if (leap_cooling_back || on_engines) && !state.held.leap {
            let mut sublight = *ctrl;
            sublight.ship.leap_mps = sublight.ship.engine_mps;
            sublight.order_past(&RendezvousLook {
                to_target: to_target_then,
                surface_gap_m: surface_gap_then,
                velocity: then.velocity,
                target_velocity: target_vel,
                nose: then.nose,
                charge_mj: est_charge,
                leaping: false,
            }, &others, state.past)
        } else {
            ctrl.order_past(&RendezvousLook {
                to_target: to_target_then,
                surface_gap_m: surface_gap_then,
                velocity: then.velocity,
                target_velocity: target_vel,
                nose: then.nose,
                charge_mj: est_charge,
                leaping: state.held.leap,
            }, &others, state.past)
        };

        state.past = order.past;
        if order.arrived && surface_gap_m <= ctrl.ready_m + 5.0 {
            let snap = match last_safety {
                Some((_, snap)) => snap,
                None => read_safety_snapshot(client, &options.limits).await?,
            };
            return Ok(RendezvousOutcome::Arrived(snap));
        }

        if !state.manual && assisted {
            let _ = client.call("set_flight_mode", json!({"assisted": false})).await;
            state.manual = true;
        }

        if let Some((_, start_nose, start_pos)) = state.rotation_stall
            && (norm(sub(ship_nose, start_nose)) >= ROTATION_STALL_RAD
                || norm(sub(ship_pos, start_pos)) >= ROTATION_STALL_POS_M)
        {
            state.rotation_stall = None;
            state.rotation_resets = 0;
        }

        // The order stays the same for a ship that does not turn, and would not be sent again.
        if state
            .still_nose
            .is_stuck(state.held.keys, state.held.leap || shows_leap(&ship_state), asked, ship_nose)
        {
            let held_keys = state.held.keys;
            let (since, start_nose, start_pos) = *state
                .rotation_stall
                .get_or_insert((asked.checked_sub(STILL_AFTER).unwrap_or(asked), ship_nose, ship_pos));
            state.rotation_resets = state.rotation_resets.saturating_add(1);
            let stalled_for = asked.saturating_duration_since(since);
            if state.rotation_resets >= NO_ROTATION_MIN_RESETS
                && stalled_for >= NO_ROTATION_AUTHORITY_AFTER
                && norm(sub(ship_nose, start_nose)) < ROTATION_STALL_RAD
                && norm(sub(ship_pos, start_pos)) < ROTATION_STALL_POS_M
            {
                let (online_thrusters, offline_thrusters, thruster_note) =
                    thruster_authority_summary(client).await;
                options.log_decision(
                    "rendezvous_no_rotation_authority",
                    json!({
                        "source": "manual_rendezvous",
                        "ball_id": ball_id,
                        "held_still_s": (stalled_for.as_secs_f64() * 10.0).round() / 10.0,
                        "pitch": held_keys.pitch,
                        "yaw": held_keys.yaw,
                        "resets": state.rotation_resets,
                        "online_thrusters": online_thrusters,
                        "offline_thrusters": offline_thrusters,
                    }),
                );
                return Err(NoWay(format!(
                    "rendezvous_no_rotation_authority: nose held still for {:.0}s under commanded pitch={:.2} yaw={:.2} ({thruster_note})",
                    stalled_for.as_secs_f64(),
                    held_keys.pitch,
                    held_keys.yaw
                ))
                .into());
            }
            release_manual_flight(client, leap_id.as_ref(), state, false).await;
            (state.still_nose, model) = (StillNose::default(), None);
            // The game needs a moment in Assisted Flight before manual flight counts as begun anew.
            wait_for_collision(client, HELM_LOOK, state, options).await?;
            continue;
        }

        let want_leap = order.leap && leap_id.is_some();
        if want_leap != state.held.leap {
            if want_leap {
                if let Some(ref id) = leap_id {
                    match client.call("activate_module", json!({"module_id": id})).await {
                        Ok(r) => {
                            state.held.leap = r["active"] != false;
                            state.leap_since = state.held.leap.then(Instant::now);
                            if state.held.leap {
                                leap_retry_after = None;
                            }
                        }
                        Err(err) => {
                            state.held.leap = false;
                            state.leap_since = None;
                            let err_text = format!("{err:#}");
                            if ghost_world::wire::is_permanent_leap_refusal(&err_text) {
                                record_permanent_leap_refusal(client, ship_ball_id).await;
                                leap_id = None;
                                ctrl.ship.leap_mps = ctrl.ship.engine_mps;
                                options.log_decision(
                                    "sublight_leg",
                                    json!({
                                        "ball_id": ball_id,
                                        "distance_m": surface_gap_m.round(),
                                        "reason": format!("Leap refused permanently: {err_text}"),
                                    }),
                                );
                                order = ctrl.order_past(&RendezvousLook {
                                    to_target: to_target_then,
                                    surface_gap_m: surface_gap_then,
                                    velocity: then.velocity,
                                    target_velocity: target_vel,
                                    nose: then.nose,
                                    charge_mj: est_charge,
                                    leaping: false,
                                }, &others, state.past);
                            } else {
                                leap_retry_after = Some(now + LEAP_REFUSAL_BACKOFF);
                                let mut sublight = *ctrl;
                                sublight.ship.leap_mps = sublight.ship.engine_mps;
                                order = sublight.order_past(&RendezvousLook {
                                    to_target: to_target_then,
                                    surface_gap_m: surface_gap_then,
                                    velocity: then.velocity,
                                    target_velocity: target_vel,
                                    nose: then.nose,
                                    charge_mj: est_charge,
                                    leaping: false,
                                }, &others, state.past);
                            }
                        }
                    }
                }
            } else {
                if let Some(ref id) = leap_id {
                    let _ = client.call("deactivate_module", json!({"module_id": id})).await;
                }
                state.held.leap = false;
                state.leap_since = None;
            }
        }

        if (order.throttle - state.throttle).abs() >= 0.049 {
            let _ = client.call("set_throttle", json!({"fraction": order.throttle})).await;
            state.throttle = order.throttle;
        }

        let want_keys = order
            .heading
            .map(|h| ctrl.ship.keys(&then, h, order.turns, state.held.leap, HELM_LOOK.as_secs_f64()))
            .unwrap_or_default();
        let keys_changed = (want_keys.pitch - state.held.keys.pitch).abs() >= 0.04
            || (want_keys.yaw - state.held.keys.yaw).abs() >= 0.04
            || (want_keys == Keys::default() && state.held.keys != Keys::default());
        if keys_changed {
            let _ = client.call("set_flight_input", manual_keys_json(want_keys)).await;
            state.held.keys = want_keys;
        }

        let elapsed = asked.elapsed();
        wait_for_collision(client, HELM_LOOK.saturating_sub(elapsed), state, options).await?;
    }
}

/// What the list of the objects that a ship can collide with calls this one.
async fn named_near(client: &mut impl GhostClient, ball_id: &str) -> Option<String> {
    let listed = client.call("list_collision_objects", json!({"reach": 500.0})).await.ok()?;
    let hit = listed["objects"].as_array()?.iter().find(|object| object_ball_id(object).as_deref() == Some(ball_id))?;
    name_or_type(hit)
}

fn name_or_type(object: &Value) -> Option<String> {
    ["name", "type_name"].into_iter().filter_map(|key| object[key].as_str()).find(|name| !name.is_empty()).map(str::to_owned)
}

/// Waits for so long. Where the ship only brushes against one of the ships around, whose places it knows, it flies on, away from that
/// hull first; it fails when that goes on, or when it hits something else.
async fn wait_for_collision(
    client: &mut impl GhostClient,
    wait: Duration,
    state: &mut ManualFlightState,
    options: &RunOptions,
) -> Result<()> {
    if wait.is_zero() {
        return Ok(());
    }
    let Ok(Some(ev)) = client.wait_event(&["collision"], wait).await else { return Ok(()) };
    if ev["event"] != "collision" {
        return Ok(());
    }
    let hit_id = object_ball_id(&ev["payload"]).unwrap_or_default();
    let hit = state.around.iter().find(|ship| ship.ball_id == hit_id);
    let payload = &ev["payload"];
    let name = match hit {
        Some(ship) => ship.name.clone(),
        None if hit_id == state.target.0 => format!("the target {}", state.target.1).trim_end().to_owned(),
        None => match name_or_type(payload) {
            Some(name) => name,
            None => named_near(client, &hit_id).await.unwrap_or_else(|| "an unknown object".to_owned()),
        },
    };
    state.touches += 1;
    options.log_decision(
        "rendezvous_touched",
        json!({"ball_id": hit_id, "name": name, "intensity": ev["payload"]["intensity"], "touches": state.touches}),
    );
    if hit.is_some() && state.touches <= MOST_TOUCHES {
        return Ok(());
    }
    Err(NoWay(format!("collision with {name} ({hit_id}) during rendezvous")).into())
}

/// Flies to `gap_m` from an object, most of a long way by Leap, and returns once the ship is there.
/// When the target is a ship in `list_ships`, closes with the real-time closed-loop rendezvous
/// controller so stationary and moving ships are intercepted without stale-position overshoot. Where walls of a
/// structure stand in between, it flies round them first.
pub async fn fly_object_guarded(
    client: &mut impl GhostClient,
    ball_id: &str,
    gap_m: f64,
    baseline_hull_damage: f64,
    options: &RunOptions,
) -> Result<SafetySnapshot> {
    fly_object_guarded_inner(client, ball_id, gap_m, baseline_hull_damage, options, false).await
}

/// Same as [`fly_object_guarded`] for a `flight` step: to a ship that the game lists it goes by Leap or on the engines as
/// [`choose_flight`] finds, and it checks [`ensure_arrived`] when a guided `fly_to` ran (never reading stale
/// `guided.last_end` after manual closed-loop ship rendezvous).
pub async fn fly_object_guarded_checked(
    client: &mut impl GhostClient,
    ball_id: &str,
    gap_m: f64,
    baseline_hull_damage: f64,
    options: &RunOptions,
) -> Result<SafetySnapshot> {
    fly_object_guarded_inner(client, ball_id, gap_m, baseline_hull_damage, options, true).await
}

async fn fly_object_guarded_inner(
    client: &mut impl GhostClient,
    ball_id: &str,
    gap_m: f64,
    baseline_hull_damage: f64,
    options: &RunOptions,
    check_arrived: bool,
) -> Result<SafetySnapshot> {
    if let Some(distance_m) = listed_distance_m(client, ball_id).await {
        // The rendezvous steers straight at the ship.
        if distance_m > gap_m {
            let mut ctx = ExecContext::new(baseline_hull_damage, options);
            if let Flight::NoWay(why) = Box::pin(fly_round_walls(client, ball_id, distance_m, &mut ctx)).await? {
                return Err(NoWay(why).into());
            }
        }
        let ready_m = (gap_m + 15.0).max(gap_m * 1.15);
        return match rendezvous_with_ship_inner(
            client,
            ball_id,
            gap_m,
            ready_m,
            false,
            baseline_hull_damage,
            options,
            check_arrived,
        )
        .await?
        {
            RendezvousOutcome::Arrived(snap) | RendezvousOutcome::PartnerClosing(snap) => Ok(snap),
        };
    }
    fly_object_guided_fallback(client, ball_id, gap_m, baseline_hull_damage, options, check_arrived).await
}

/// How far inside the reach of a drill a travel before it ends on the engines, so that a feral that moves off at 40 m/s, as
/// a Frail Mycena did, stays in reach for 12 s while the drill takes its first looks.
const INSIDE_REACH_M: f64 = 500.0;

/// Flies to `gap_m` from an object as [`fly_object_guarded`] does, before a `kite_drill` whose targets may be `reach_m`
/// away and whose preferred hold distance is `standoff_m`. Where the object is a ship that the game lists, the Leap
/// ends at `standoff_m` (or well inside `reach_m` when `gap` was omitted rather than landing on top of the ship), and
/// the flight ends once no Leap drives our ship and the target is within `reach_m`.
#[allow(clippy::too_many_arguments)]
pub async fn fly_into_drill_reach(
    client: &mut impl GhostClient,
    ball_id: &str,
    gap_m: f64,
    explicit_gap: bool,
    reach_m: f64,
    standoff_m: Option<f64>,
    baseline_hull_damage: f64,
    options: &RunOptions,
) -> Result<SafetySnapshot> {
    let mut ctx = ExecContext::new(baseline_hull_damage, options);
    let in_m = (reach_m - INSIDE_REACH_M).max(gap_m);
    let listed_before = listed_distance_m(client, ball_id).await;
    if let Some(distance_m) = listed_before.filter(|distance_m| *distance_m <= in_m) {
        let record = json!({"target_ball_id": ball_id, "distance_m": distance_m.round(), "reach_m": reach_m});
        options.log_decision("travel_in_drill_reach", record);
        return read_safety_snapshot(client, &options.limits).await;
    }
    if listed_before.is_some() {
        let leap_gap_m = match standoff_m {
            Some(hold_m) => hold_m.clamp(gap_m, in_m),
            None if !explicit_gap => (reach_m - 4_000.0).max(reach_m * 0.75).clamp(gap_m, in_m),
            None => gap_m,
        };
        Box::pin(travel_near_for_drill(client, ball_id, leap_gap_m, in_m, &mut ctx)).await?;
    } else {
        Box::pin(travel_near(client, ball_id, gap_m, &mut ctx)).await?;
    }
    let listed_m = listed_distance_m(client, ball_id).await;
    if listed_before.is_some() && listed_m.is_none() {
        let _ = client.call("stop", json!({})).await;
        anyhow::bail!("target ship {ball_id} is no longer in list_ships");
    }
    if let Some(distance_m) = listed_m.filter(|distance_m| *distance_m <= in_m) {
        let record = json!({"target_ball_id": ball_id, "distance_m": distance_m.round(), "reach_m": reach_m});
        options.log_decision("travel_in_drill_reach", record);
        return read_safety_snapshot(client, &options.limits).await;
    }
    let to_m = if listed_m.is_some() { in_m } else { gap_m };
    steer_to_object_checked(client, ball_id, to_m, baseline_hull_damage, options).await
}

/// How far away the game lists the ship `ball_id`, where it lists such a ship.
async fn listed_distance_m(client: &mut impl GhostClient, ball_id: &str) -> Option<f64> {
    let ships = client.call("list_ships", json!({})).await.ok()?;
    let ship = ships["ships"].as_array()?.iter().find(|ship| object_ball_id(ship).as_deref() == Some(ball_id))?;
    ship["distance"].as_f64()
}

/// Lets the game steer the ship to `gap_m` from an object, and returns once its flight is over.
pub async fn steer_to_object(
    client: &mut impl GhostClient,
    ball_id: &str,
    gap_m: f64,
    baseline_hull_damage: f64,
    options: &RunOptions,
) -> Result<SafetySnapshot> {
    let (snap, _) = steer_to_object_inner(client, ball_id, gap_m, baseline_hull_damage, options).await?;
    Ok(snap)
}

async fn steer_to_object_checked(
    client: &mut impl GhostClient,
    ball_id: &str,
    gap_m: f64,
    baseline_hull_damage: f64,
    options: &RunOptions,
) -> Result<SafetySnapshot> {
    let (snap, stopped_close_enough) =
        steer_to_object_inner(client, ball_id, gap_m, baseline_hull_damage, options).await?;
    if !stopped_close_enough {
        ensure_arrived(client).await?;
    }
    Ok(snap)
}

async fn steer_to_object_inner(
    client: &mut impl GhostClient,
    ball_id: &str,
    gap_m: f64,
    baseline_hull_damage: f64,
    options: &RunOptions,
) -> Result<(SafetySnapshot, bool)> {
    wait_for_flight_unsuppressed(client, options).await;
    let mut cleared_overlap = false;
    let mut throttle_retries = 0u8;
    let mut suppressed_retries = 0u8;
    loop {
        let flight = json!({"ball_id": ball_id, "distance": gap_m, "go_around": true});
        order_flight(client, flight).await.context("fly_to target failed")?;
        let to = Destination::Object(ball_id);
        let (snap, stopped_close_enough) =
            match monitor_guided_flight_outcome(client, to, gap_m, baseline_hull_damage, options, None).await? {
                GuidedOutcome::Finished(snap) => (snap, false),
                GuidedOutcome::StoppedCloseEnough(snap) => (snap, true),
                GuidedOutcome::DetourStalled(err) => {
                    if !cleared_overlap {
                        match try_clear_overlapping_obstacle(client, to, baseline_hull_damage, options).await? {
                            OverlapClear::Cleared => {
                                cleared_overlap = true;
                                continue;
                            }
                            OverlapClear::NoOverlap => return Err(err.into()),
                            OverlapClear::Blocked {
                                blocker_name,
                                blocker_id,
                                reason,
                            } => {
                                return Err(NoWay(format!(
                                    "{err}; blocked by {blocker_name} ({blocker_id}): {reason}"
                                ))
                                .into());
                            }
                        }
                    }
                    return Err(err.into());
                }
            };
        if stopped_close_enough {
            return Ok((snap, true));
        }
        let fi = client.call("get_flight_input", json!({})).await.ok();
        let last_end = fi
            .as_ref()
            .and_then(|f| f["guided"]["last_end"].as_str())
            .unwrap_or_default();
        if is_held_throttle_end(last_end) && throttle_retries < 2 {
            throttle_retries += 1;
            clear_held_throttle(client, options).await;
            continue;
        }
        let suppressed_abort = fi.as_ref().is_some_and(|f| {
            f["suppressed"].as_bool() == Some(true)
                || last_end.contains("the game took the ship")
        });
        if suppressed_abort && suppressed_retries < 2 {
            suppressed_retries += 1;
            wait_for_flight_unsuppressed(client, options).await;
            continue;
        }
        return Ok((snap, false));
    }
}

#[derive(Clone, Copy)]
pub enum Destination<'a> {
    Point([f64; 3]),
    Object(&'a str),
}

/// A guided flight this close to its end is over. The last metres take the game several seconds more.
const ARRIVED_M: f64 = 5.0;
/// Minimum `guided.detours` count before zero-throttle zero-speed polls count as a detour stall.
const DETOUR_STALL_MIN_DETOURS: u64 = 3;
/// Consecutive stalled polls at `throttle == 0` and `speed < 1 m/s` before breaking out of a stuck detour.
pub const DETOUR_STALL_POLLS: u32 = 3;
/// Slack beyond `gap_m` (m) within which a detour-stalled flight is accepted as close enough.
const DETOUR_STALL_CLOSE_SLACK_M: f64 = 25.0;
/// Consecutive guided-flight polls with open throttle (>= 0.1), speed < 0.25 m/s, and < 1 m
/// displacement before probing `get_dock_status` and reporting `ship_immobile`.
const GUIDED_IMMOBILE_POLLS: u32 = 5;

/// Classifies the cause of an immobile ship from `get_dock_status`.
pub fn classify_immobile_dock_status(dock: &Value) -> &'static str {
    if dock["docked"] == true {
        "docked"
    } else if dock["approach"]["state"]
        .as_str()
        .is_some_and(|s| s.eq_ignore_ascii_case("captured"))
    {
        "dock_status_captured"
    } else if dock["docking_mode"] == true {
        "docking_mode"
    } else {
        "throttle_no_motion"
    }
}

/// Maximum surface distance (m) at which a neighboring ship or object is treated as overlapping
/// our hull when `go_around: true` stalls at zero throttle in detours (e.g. after `detach_section`).
const OVERLAP_BLOCKER_MAX_M: f64 = 15.0;
/// Distance moved (m) during a straight-line (`go_around: false`) unstick leg that proves the ship
/// is clear of an overlapping hull.
const OVERLAP_CLEARED_MOVE_M: f64 = 60.0;
/// Minimum surface separation (m) from the overlapping blocker that proves the ship is clear.
const OVERLAP_CLEARED_GAP_M: f64 = 40.0;

enum GuidedOutcome {
    Finished(SafetySnapshot),
    StoppedCloseEnough(SafetySnapshot),
    DetourStalled(NoWay),
}

enum OverlapClear {
    NoOverlap,
    Cleared,
    Blocked {
        blocker_name: String,
        blocker_id: String,
        reason: &'static str,
    },
}

/// When `go_around: true` stalls in detours at zero throttle/speed because another hull or object
/// sits right against our ship (surface distance <= 15 m, such as a freshly detached section),
/// flies a short straight-line (`go_around: false`) leg away from that blocker so the normal
/// guided flight can resume cleanly.
async fn try_clear_overlapping_obstacle(
    client: &mut impl GhostClient,
    to: Destination<'_>,
    baseline_hull_damage: f64,
    options: &RunOptions,
) -> Result<OverlapClear> {
    let state = client.call("get_ship_state", json!({})).await.unwrap_or_default();
    let Some(start_pos) = parse_vec3(&state["position"]) else {
        return Ok(OverlapClear::NoOverlap);
    };
    if state["max_speed"].as_f64() == Some(0.0) {
        return Ok(OverlapClear::NoOverlap);
    }
    let self_ball_id = object_ball_id(&state);
    let target_ball_id = match to {
        Destination::Object(id) => Some(id),
        Destination::Point(_) => None,
    };
    let own_radius = state["radius"].as_f64().filter(|r| r.is_finite() && *r > 0.0).unwrap_or(40.0);

    // Prefer an overlapping ship/Assembly from `list_ships` (such as a detached section at 0 m),
    // then fall back to `list_nearby` for other objects touching our hull.
    let mut blocker: Option<(String, String, f64)> = None;
    if let Ok(ships) = client.call("list_ships", json!({})).await {
        for ship in ships["ships"].as_array().into_iter().flatten() {
            let Some(bid) = object_ball_id(ship) else { continue };
            if self_ball_id.as_deref() == Some(bid.as_str()) || target_ball_id == Some(bid.as_str()) {
                continue;
            }
            let Some(dist) = ship["distance"].as_f64().filter(|d| d.is_finite() && *d <= OVERLAP_BLOCKER_MAX_M) else {
                continue;
            };
            let name = ship["name"].as_str().unwrap_or("ship").to_owned();
            if blocker.as_ref().is_none_or(|(_, _, best_d)| dist < *best_d) {
                blocker = Some((bid, name, dist));
            }
        }
    }
    if blocker.is_none()
        && let Ok(nearby) = client.call("list_nearby", json!({})).await
    {
        for obj in nearby["objects"].as_array().into_iter().flatten() {
            let Some(bid) = object_ball_id(obj) else { continue };
            if self_ball_id.as_deref() == Some(bid.as_str()) || target_ball_id == Some(bid.as_str()) {
                continue;
            }
            let Some(dist) = obj["distance"].as_f64().filter(|d| d.is_finite() && *d <= OVERLAP_BLOCKER_MAX_M) else {
                continue;
            };
            let ty = obj["type_name"].as_str().unwrap_or_default();
            let type_id = obj["type_id"].as_u64();
            if type_id == Some(54_266)
                || ty.starts_with("Invisible ")
                || ty.eq_ignore_ascii_case("Creche Guide Path")
                || ty.eq_ignore_ascii_case("Landscape Entry Beacon")
            {
                continue;
            }
            let name = obj["name"]
                .as_str()
                .or_else(|| obj["type_name"].as_str())
                .unwrap_or("object")
                .to_owned();
            if blocker.as_ref().is_none_or(|(_, _, best_d)| dist < *best_d) {
                blocker = Some((bid, name, dist));
            }
        }
    }
    let Some((blocker_id, blocker_name, blocker_dist0)) = blocker else {
        return Ok(OverlapClear::NoOverlap);
    };

    let away = client
        .call("get_direction", json!({"ball_id": blocker_id}))
        .await
        .ok()
        .and_then(|dir| parse_vec3(&dir["direction"]))
        .filter(|&v| norm(v) > 0.1)
        .and_then(|v| normalize(scale(v, -1.0)))
        .or_else(|| match to {
            Destination::Point(pt) => normalize(sub(pt, start_pos)),
            Destination::Object(_) => None,
        })
        .unwrap_or([0.0, 1.0, 0.0]);
    let ref_axis = if away[2].abs() < 0.9 {
        [0.0, 0.0, 1.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let mut dirs = vec![away];
    if let Some(perp) = normalize(cross(away, ref_axis)) {
        dirs.push(perp);
    }
    if let Destination::Point(pt) = to
        && let Some(to_dir) = normalize(sub(pt, start_pos))
        && dot(to_dir, away) > -0.2
        && dot(to_dir, away) < 0.92
    {
        dirs.push(to_dir);
    }

    let clear_m = (own_radius * 3.0).clamp(150.0, 300.0);
    let poll = up_to(Duration::from_millis(500), options.poll_interval);
    let mut any_collision = false;

    for (idx, dir) in dirs.into_iter().enumerate() {
        let cur_pos = client
            .call("get_ship_state", json!({}))
            .await
            .ok()
            .and_then(|s| parse_vec3(&s["position"]))
            .unwrap_or(start_pos);
        let escape_pt = add(cur_pos, scale(dir, clear_m));
        options.log_decision(
            "guided_flight_clear_overlap",
            json!({
                "attempt": idx + 1,
                "blocker_ball_id": blocker_id,
                "blocker_name": blocker_name,
                "blocker_distance_m": (blocker_dist0 * 10.0).round() / 10.0,
                "clear_m": clear_m.round(),
                "escape_point": escape_pt,
            }),
        );
        let leg = json!({
            "ball_id": 0,
            "x": escape_pt[0],
            "y": escape_pt[1],
            "z": escape_pt[2],
            "distance": 25.0,
            "go_around": false,
        });
        if order_flight(client, leg).await.is_err() {
            continue;
        }
        let mut collided = false;
        let mut leg_moved = 0.0f64;
        let mut leg_gap = blocker_dist0;
        for step in 0..24 {
            check_signals(client, options, &options.limits, "clearing overlapping obstacle", true).await?;
            if let Ok(Some(ev)) = client.wait_event(&["came_to_rest", "collision"], poll).await
                && ev["event"] == "collision"
            {
                collided = true;
                any_collision = true;
                let _ = client.call("stop", json!({})).await;
                break;
            }
            let snap = look(client, &options.limits, options).await?;
            verify_snapshot(
                client,
                &snap,
                baseline_hull_damage,
                &options.limits,
                options,
                "aborted overlap clear for safety",
            )
            .await?;
            let moved = snap.position.map_or(0.0, |p| norm(sub(p, start_pos)));
            leg_moved = moved;
            let gap = client
                .call("get_direction", json!({"ball_id": blocker_id}))
                .await
                .ok()
                .and_then(|d| d["distance"].as_f64())
                .filter(|d| d.is_finite());
            if let Some(g) = gap {
                leg_gap = g;
            }
            if moved >= OVERLAP_CLEARED_MOVE_M || gap.is_some_and(|g| g >= OVERLAP_CLEARED_GAP_M) {
                let _ = client.call("stop", json!({})).await;
                options.log_decision(
                    "guided_flight_cleared_overlap",
                    json!({
                        "blocker_ball_id": blocker_id,
                        "blocker_name": blocker_name,
                        "moved_m": moved.round(),
                        "blocker_distance_m": gap.map(|g| (g * 10.0).round() / 10.0),
                    }),
                );
                return Ok(OverlapClear::Cleared);
            }
            let flight = client.call("get_flight_input", json!({})).await.unwrap_or_default();
            if flight["guided"]["flight"].is_null() {
                break;
            }
            if step >= 7 && moved < 5.0 && snap.speed < 0.5 {
                let _ = client.call("stop", json!({})).await;
                break;
            }
        }
        if !collided && (leg_moved >= 25.0 || leg_gap >= 20.0) {
            let _ = client.call("stop", json!({})).await;
            options.log_decision(
                "guided_flight_cleared_overlap",
                json!({
                    "blocker_ball_id": blocker_id,
                    "blocker_name": blocker_name,
                    "moved_m": leg_moved.round(),
                    "blocker_distance_m": (leg_gap * 10.0).round() / 10.0,
                }),
            );
            return Ok(OverlapClear::Cleared);
        }
    }
    let _ = client.call("stop", json!({})).await;
    Ok(OverlapClear::Blocked {
        blocker_name,
        blocker_id,
        reason: if any_collision {
            "collision"
        } else {
            "no separation progress"
        },
    })
}

pub async fn monitor_guided_flight(
    client: &mut impl GhostClient,
    to: Destination<'_>,
    gap_m: f64,
    baseline_hull_damage: f64,
    options: &RunOptions,
) -> Result<SafetySnapshot> {
    match monitor_guided_flight_outcome(client, to, gap_m, baseline_hull_damage, options, None).await? {
        GuidedOutcome::Finished(snap) | GuidedOutcome::StoppedCloseEnough(snap) => Ok(snap),
        GuidedOutcome::DetourStalled(err) => Err(err.into()),
    }
}

async fn monitor_guided_flight_outcome(
    client: &mut impl GhostClient,
    to: Destination<'_>,
    gap_m: f64,
    baseline_hull_damage: f64,
    options: &RunOptions,
    mut ctx: Option<&mut ExecContext<'_>>,
) -> Result<GuidedOutcome> {
    let poll = options.poll_interval;
    let mut patience = Patience::new(options.max_flight_polls, poll);
    let tau_s = coast_tau_s(client).await;
    let mut wait = SOON.min(poll);
    let mut detour_stalls: u32 = 0;
    let mut immobile_polls: u32 = 0;
    let mut immobile_origin: Option<Vec3> = None;
    let mut align_stall: Option<(Instant, Vec3, Vec3)> = None;
    let mut last_shaded_pos: Option<Vec3> = None;
    let mut deeper_shaded_pos: Option<Vec3> = None;
    let mut sun_entered_at: Option<Instant> = None;
    let mut sun_exposure_checked = false;
    loop {
        check_signals(client, options, &options.limits, "guided flight", true).await?;
        if !patience.wait(client, &["came_to_rest", "collision"], wait).await {
            let _ = client.call("stop", json!({})).await;
            return Err(NoWay("guided flight did not finish before safety poll timeout".into()).into());
        }
        let snap = look(client, &options.limits, options).await?;
        verify_snapshot(client, &snap, baseline_hull_damage, &options.limits, options, "aborted flight for safety").await?;
        look_after(client, &snap, options).await;
        if let Some(ctx) = ctx.as_deref_mut() {
            ctx.tend_early_beams(client, &snap).await;
        }
        if !snap.is_shaded(options.limits.sunlit_k) && snap.external_k.is_finite() {
            options.note_sunlit_temp(snap.solar_system_id, snap.position, snap.external_k);
        }
        let flight = client.call("get_flight_input", json!({})).await?;
        if flight["guided"]["flight"].is_null() {
            return Ok(GuidedOutcome::Finished(snap));
        }
        let (distance_m, end) = match to {
            Destination::Point(point) => (snap.position.map(|pos| norm(sub(point, pos))), Some(point)),
            Destination::Object(ball_id) => {
                let told = client.call("get_direction", json!({"ball_id": ball_id})).await.unwrap_or_default();
                let distance_m = told["distance"].as_f64();
                let line = snap.position.zip(parse_vec3(&told["direction"])).zip(distance_m);
                (distance_m, line.map(|((here, line), far_m)| add(here, scale(line, far_m))))
            }
        };
        if let Some(ctx) = ctx.as_deref()
            && let Some(dist_m) = distance_m
            && ctx.stops_in_mild_sun(&snap, dist_m)
        {
            let _ = client.call("stop", json!({})).await;
            return Ok(GuidedOutcome::StoppedCloseEnough(snap));
        }
        // Look-back 656 Fix 1: in-flight SunEdgeGuard for guided flights (points, objects, docks).
        // Remembers the last shaded position; after 5 s in overheating sun checks whether the
        // remaining leg is feasible via check_sun_edge_infeasible_opts, emits loss_forecast ONLY
        // when infeasible, retreats back to shade at once, and fails with too_hot.
        if !options.escape_overridden()
            && !options.is_fleeing
            && !options.limits.allow_hot_salved_step
            && !snap.heat_immune
        {
            if snap.is_shaded(options.limits.sunlit_k) {
                if let Some(pos) = snap.position {
                    if let Some(prev_shaded) = last_shaded_pos
                        && norm(sub(pos, prev_shaded)) >= 40.0
                    {
                        deeper_shaded_pos = Some(prev_shaded);
                    }
                    last_shaded_pos = Some(pos);
                }
                sun_entered_at = None;
                sun_exposure_checked = false;
            } else if let Some(shade_pt) = deeper_shaded_pos.or(last_shaded_pos)
                && !sun_exposure_checked
                && let Some(rem_m) = distance_m
            {
                let entered = *sun_entered_at.get_or_insert_with(Instant::now);
                let confirmed = entered.elapsed() >= Duration::from_secs(5)
                    || snap.internal_k >= (snap.overheat_at_k - 100.0).max(100.0);
                if confirmed {
                    let way = snap.position.zip(end).map_or(Way::Unknown, |(here, end)| Way::Straight(here, end));
                    if let Some(refusal) = crate::exec::route::check_sun_edge_infeasible_opts(
                        client,
                        &snap,
                        shade_pt,
                        rem_m,
                        way,
                        options,
                        &options.limits,
                    )
                    .await
                    {
                        if let Ok(mut tracker) = options.loss_forecast.lock() {
                            tracker.update_step_heat(&snap, options);
                        }
                        if let Some(ctx) = ctx.as_deref_mut() {
                            ctx.darken_early_beams(client).await;
                        }
                        let _ = client.call("stop", json!({})).await;
                        let retreat_started = Instant::now();
                        let [rx, ry, rz] = refusal.shade_pt;
                        let _ = order_flight(
                            client,
                            json!({"ball_id": 0, "x": rx, "y": ry, "z": rz, "distance": 10.0, "go_around": true}),
                        )
                        .await;
                        let mut r_patience = Patience::new(options.max_flight_polls.min(180), poll);
                        loop {
                            check_signals(client, options, &options.limits, "sun-edge retreat", true).await?;
                            if !r_patience.wait(client, &["came_to_rest", "collision"], SOON.min(poll)).await {
                                break;
                            }
                            let Ok(rsnap) = read_safety_snapshot(client, &options.limits).await else {
                                break;
                            };
                            if rsnap.is_shaded(options.limits.sunlit_k)
                                && rsnap.position.is_some_and(|p| norm(sub(p, refusal.shade_pt)) <= 120.0)
                            {
                                break;
                            }
                            let rf = client.call("get_flight_input", json!({})).await.unwrap_or_default();
                            if rf["guided"]["flight"].is_null() {
                                break;
                            }
                        }
                        let _ = client.call("stop", json!({})).await;
                        let retreat_hits = client
                            .recent_events("collision", retreat_started.elapsed() + Duration::from_secs(1))
                            .map_or(0, |evs| evs.len());
                        let end_snap = read_safety_snapshot(client, &options.limits).await.ok();
                        let retreat_in_shade = end_snap
                            .as_ref()
                            .is_some_and(|s| s.is_shaded(options.limits.sunlit_k));
                        let retreat_note = if retreat_in_shade && retreat_hits == 0 {
                            "returned to shade".to_owned()
                        } else if retreat_in_shade {
                            format!("returned to shade after {retreat_hits} collision(s)")
                        } else {
                            let ext = end_snap.as_ref().map_or(snap.external_k, |s| s.external_k);
                            format!("retreat ended sunlit at {ext:.0} K ({retreat_hits} collision(s))")
                        };
                        options.log_decision(
                            "flight_too_hot",
                            json!({
                                "phase": "in_flight_sun_edge",
                                "remaining_m": refusal.remaining_m.round(),
                                "cruise_mps": refusal.cruise_mps.round(),
                                "remaining_s": refusal.remaining_s.round(),
                                "sunlit_k": refusal.sunlit_k_env.round(),
                                "internal_k": refusal.internal_k.round(),
                                "peak_k": refusal.peak_k.round(),
                                "peak_grace": (refusal.peak_grace * 100.0).round() / 100.0,
                                "overheat_at_k": refusal.overheat_at_k.round(),
                                "retreat_in_shade": retreat_in_shade,
                                "retreat_hits": retreat_hits,
                            }),
                        );
                        return Err(NoWay(format!(
                            "too_hot: remaining sunlit guided flight ({:.0} m at {:.0} m/s, ~{:.0} s) in {:.0} K sunlight would reach {:.0} K (grace {:.2} > {:.2}, overheat {:.0} K) from {:.0} K; {retreat_note} (max safe sunlit leg from cold is {:.0} m; carry at least {} Thermal Salve(s))",
                            refusal.remaining_m,
                            refusal.cruise_mps,
                            refusal.remaining_s,
                            refusal.sunlit_k_env,
                            refusal.peak_k,
                            refusal.peak_grace,
                            ghost_world::thermal::SAFE_PEAK_GRACE,
                            refusal.overheat_at_k,
                            refusal.internal_k,
                            refusal.max_safe_cold_m,
                            refusal.needed_salves,
                        ))
                        .into());
                    }
                    sun_exposure_checked = true;
                }
            }
        }
        let detours = flight["guided"]["detours"].as_u64().unwrap_or(0);
        let throttle = flight["throttle"].as_f64().unwrap_or(1.0);
        let suppressed = flight["suppressed"].as_bool() == Some(true);
        if detours >= DETOUR_STALL_MIN_DETOURS && snap.speed < 1.0 && throttle <= 0.01 {
            detour_stalls += 1;
            if detour_stalls >= DETOUR_STALL_POLLS {
                let _ = client.call("stop", json!({})).await;
                options.log_decision(
                    "guided_flight_detour_stall",
                    json!({
                        "detours": detours,
                        "distance_m": distance_m.map(f64::round),
                        "gap_m": gap_m,
                        "speed_mps": snap.speed,
                    }),
                );
                if distance_m.is_some_and(|d| d <= gap_m + DETOUR_STALL_CLOSE_SLACK_M) {
                    return Ok(GuidedOutcome::StoppedCloseEnough(snap));
                }
                return Ok(GuidedOutcome::DetourStalled(NoWay(format!(
                    "guided flight stalled in {detours} detours at throttle 0 and speed {:.2} m/s{}",
                    snap.speed,
                    distance_m.map_or(String::new(), |d| format!(" ({d:.0} m from target, gap {gap_m:.0} m)"))
                ))));
            }
        } else {
            detour_stalls = 0;
        }
        let pitch = flight["pitch"].as_f64().unwrap_or(0.0);
        let yaw = flight["yaw"].as_f64().unwrap_or(0.0);
        if !suppressed
            && throttle <= 0.05
            && snap.speed < 0.25
            && pitch.abs().max(yaw.abs()) >= TURNS_FOR_SURE
            && let (Some(nose), Some(pos)) = (parse_vec3(&flight["forward"]), snap.position)
        {
            let now = Instant::now();
            match align_stall {
                Some((since, start_nose, start_pos))
                    if norm(sub(nose, start_nose)) < ROTATION_STALL_RAD
                        && norm(sub(pos, start_pos)) < ROTATION_STALL_POS_M =>
                {
                    let stalled_for = now.saturating_duration_since(since);
                    if stalled_for >= NO_ROTATION_AUTHORITY_AFTER {
                        let _ = client.call("stop", json!({})).await;
                        let (online_thrusters, offline_thrusters, thruster_note) =
                            thruster_authority_summary(client).await;
                        options.log_decision(
                            "rendezvous_no_rotation_authority",
                            json!({
                                "source": "guided_align",
                                "held_still_s": (stalled_for.as_secs_f64() * 10.0).round() / 10.0,
                                "pitch": pitch,
                                "yaw": yaw,
                                "online_thrusters": online_thrusters,
                                "offline_thrusters": offline_thrusters,
                            }),
                        );
                        return Err(NoWay(format!(
                            "rendezvous_no_rotation_authority: guided align held still for {:.0}s under commanded pitch={:.2} yaw={:.2} ({thruster_note})",
                            stalled_for.as_secs_f64(),
                            pitch,
                            yaw
                        ))
                        .into());
                    }
                }
                _ => {
                    align_stall = Some((now, nose, pos));
                }
            }
        } else {
            align_stall = None;
        }
        if !suppressed
            && throttle >= 0.1
            && snap.speed < 0.25
            && snap.max_speed.is_none_or(|m| m > 1.0)
            && let Some(pos) = snap.position
        {
            let origin = *immobile_origin.get_or_insert(pos);
            if norm(sub(pos, origin)) < 1.0 {
                immobile_polls += 1;
                if immobile_polls >= GUIDED_IMMOBILE_POLLS {
                    let dock = client.call("get_dock_status", json!({})).await.unwrap_or_default();
                    let cause = classify_immobile_dock_status(&dock);
                    options.log_decision(
                        "ship_immobile",
                        json!({
                            "source": "guided_flight",
                            "cause": cause,
                            "polls": immobile_polls,
                            "throttle": throttle,
                            "speed_mps": snap.speed,
                            "max_speed_mps": snap.max_speed,
                            "suppressed": suppressed,
                            "guided": flight["guided"],
                            "position": pos,
                            "dock_status": dock,
                        }),
                    );
                    let _ = client.call("stop", json!({})).await;
                    if cause == "dock_status_captured" {
                        return Err(NoWay(
                            "ship will not move: get_dock_status shows approach.state=captured with docked=false (restart game client)".into(),
                        )
                        .into());
                    }
                    if cause == "docked" {
                        let _ = undock(client, options).await;
                    }
                    return Err(NoWay(format!(
                        "guided flight stalled ({cause}): throttle {throttle:.2} with speed {:.2} m/s and no motion",
                        snap.speed
                    ))
                    .into());
                }
            } else {
                immobile_origin = Some(pos);
                immobile_polls = 0;
            }
        } else {
            immobile_origin = None;
            immobile_polls = 0;
        }
        wait = match distance_m {
            Some(distance_m) if distance_m <= gap_m + ARRIVED_M => {
                return Ok(GuidedOutcome::Finished(snap));
            }
            Some(distance_m) => {
                arrival_due(distance_m - gap_m, ARRIVED_M, snap.speed, tau_s, poll)
            }
            None => poll,
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gmind_client::MockClient;

    fn listed(ships: &[(&str, f64)]) -> Value {
        let ships: Vec<Value> = ships.iter().map(|(id, gap_m)| json!({"ball_id": id, "name": format!("Hull {id}"), "distance": gap_m})).collect();
        json!({"ships": ships})
    }

    fn on_the_way_to_target() -> ManualFlightState {
        ManualFlightState { own_ids: vec!["own".into(), "own item".into()], target: ("target".into(), String::new()), ..Default::default() }
    }

    #[test]
    fn the_nearest_ships_around_are_noted_without_the_target_and_our_own() {
        let mut state = on_the_way_to_target();
        let mut ships = listed(&[("target", 900.0), ("far", 5_000.0), ("b", 40.0), ("own", 0.0), ("a", 0.0), ("berthed", 0.0), ("berthed too", 0.0), ("berthed to b", 45.0)]);
        for (n, host) in [(5, "own item"), (6, "own"), (7, "b")] {
            ships["ships"][n]["berth_host_id"] = json!(host);
        }
        note_ships_around(&mut state, &ships);
        let ids: Vec<&str> = state.around.iter().map(|ship| ship.ball_id.as_str()).collect();
        assert_eq!((ids.as_slice(), state.target.1.as_str()), (["a", "b", "berthed to b"].as_slice(), "Hull target"));
        let way = json!({"centre_distance": 60.0, "distance": 8.0, "direction": [0.0, 1.0, 0.0]});
        state.around[1].place = place_in(&way, [10.0, 0.0, 0.0]);
        assert_eq!(state.around[1].place, Some(([10.0, 60.0, 0.0], 52.0)));
        // A ship that stays keeps its place, and a batch never holds more calls than it may.
        let many: Vec<String> = (0..30).map(|n| format!("n{n}")).collect();
        let mut more: Vec<(&str, f64)> = many.iter().map(|id| (id.as_str(), 500.0)).collect();
        more.push(("b", 41.0));
        note_ships_around(&mut state, &listed(&more));
        assert!(state.around[0].ball_id == "b" && state.around[0].place.is_some());
        assert!(state.around.len() + 6 <= gmind_client::MAX_BATCH_CALLS);
    }

    #[tokio::test]
    async fn a_brush_with_a_ship_around_does_not_end_the_way_but_goes_on_only_so_often() {
        let (wait, options) = (Duration::from_millis(1), RunOptions::default());
        let mut client = MockClient::new();
        let mut state = on_the_way_to_target();
        note_ships_around(&mut state, &listed(&[("a", 0.0)]));
        for _ in 0..MOST_TOUCHES {
            client.push_event("collision", json!({"ball_id": "a", "intensity": 0.6}));
            wait_for_collision(&mut client, wait, &mut state, &options).await.unwrap();
        }
        client.push_event("collision", json!({"ball_id": "a", "intensity": 0.6}));
        let why = wait_for_collision(&mut client, wait, &mut state, &options).await.unwrap_err();
        assert!(why.to_string().contains("collision with Hull a (a)"), "{why}");
    }

    #[tokio::test]
    async fn a_hit_on_anything_else_ends_the_way_at_once_and_says_on_what() {
        let (wait, options) = (Duration::from_millis(1), RunOptions::default());
        let mut client = MockClient::new();
        client.set_default("list_collision_objects", json!({"objects": [{"ball_id": "rock", "name": "", "type_name": "Asteroid"}]}));
        let ships = listed(&[("target", 30.0), ("a", 0.0)]);
        for (payload, says) in [
            (json!({"ball_id": "target"}), "collision with the target Hull target (target)"),
            (json!({"ball_id": "piece", "name": "Loose Section"}), "collision with Loose Section (piece)"),
            (json!({"ball_id": "rock"}), "collision with Asteroid (rock)"),
            (json!({"ball_id": "gone"}), "collision with an unknown object (gone)"),
        ] {
            let mut state = on_the_way_to_target();
            note_ships_around(&mut state, &ships);
            client.push_event("collision", payload);
            let why = wait_for_collision(&mut client, wait, &mut state, &options).await.unwrap_err();
            assert!(why.downcast_ref::<NoWay>().is_some() && why.to_string().contains(says), "{why}");
        }
    }
}

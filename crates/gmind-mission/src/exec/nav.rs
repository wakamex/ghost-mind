//! Navigation executors: multi-hop Leap-chain travel, rock-field waypoint flight, backtrack to
//! clear cast, system scouting, static cast, and Creche exit.

use crate::exec::ExecContext;
use crate::exec::leap::{LeapLeg, LegState, coast_tau_s};
use crate::exec::pace::{Patience, SOON, Trend, arrival_due, coast_due};
use crate::guard::{cast_to_cold_space, evaluate_guard_chain};
use crate::resolve::{parse_vec3, resolve_ability, resolve_target};
use crate::runner::{
    RunOptions, find_cargo_item, fly_object_guarded, fly_point_guarded, handle_inflight_abort,
    surroundings_listed, wait_for_flight_unsuppressed,
};
use crate::safety::{SafetySnapshot, SafetyVerdict, evaluate_inflight, read_safety_snapshot};
use crate::step::Target;
use anyhow::{Context, Result, bail};
use ghost_world::safety_filter::ChainState;
use ghost_world::shapes::{Vec3, add, cross, norm, normalize, scale, sub};
use gmind_client::GhostClient;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// JSON request sent over stdin to an optional private local collision/octree detour hook.
/// Keeps client-extracted collision meshes and octree caches strictly outside public `gmind`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DetourQuery {
    pub solar_system_id: u64,
    pub from: Vec3,
    pub to: Vec3,
    pub ship_radius_m: f64,
    /// Set when the way leads near or through a structure, for which the answer may take 60 s.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub surroundings: Option<Surroundings>,
}

/// What stands around a ship at rest in `DetourQuery::from`, as the game tells it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Surroundings {
    /// The `objects` that `list_collision_objects` gives.
    pub objects: Vec<Value>,
    /// The replies to `get_collision_shapes` with `max_triangles` 100, one for each large object.
    pub samples: Vec<Value>,
}

/// JSON response returned over stdout by an optional private local collision/detour hook.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DetourReply {
    Clear,
    LeapVia { point: Vec3 },
    RockPath { waypoints: Vec<Vec3> },
    Shut,
}

/// Default maximum wall-clock duration allowed for one external `WaypointDetourHook` query so a
/// hung helper process can never stall the daemon's safety loop while leaving headroom for cold
/// startup and large rock-field octree queries.
pub const DEFAULT_DETOUR_HOOK_TIMEOUT: Duration = Duration::from_millis(1_500);

/// External local command implementing `DetourQuery` (stdin JSON) -> `DetourReply` (stdout JSON),
/// enforced with a strict execution timeout (`DEFAULT_DETOUR_HOOK_TIMEOUT` = 1,500 ms).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WaypointDetourHook {
    pub command: Vec<String>,
    pub timeout: Duration,
}

impl WaypointDetourHook {
    pub fn parse_spec(spec: &str) -> Result<Self> {
        let command: Vec<String> = spec.split_whitespace().map(str::to_owned).collect();
        if command.is_empty() {
            bail!("detour hook command cannot be empty");
        }
        Ok(Self {
            command,
            timeout: DEFAULT_DETOUR_HOOK_TIMEOUT,
        })
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout.max(Duration::from_millis(50));
        self
    }

    /// Queries the external local detour hook with a strict timeout, killing the child process if
    /// it fails to answer in time. Returns `DetourReply::Clear` if no command is configured.
    pub fn query(&self, req: &DetourQuery) -> Result<DetourReply> {
        use std::io::Read;

        if self.command.is_empty() {
            return Ok(DetourReply::Clear);
        }
        let body = serde_json::to_vec(req)?;
        let mut child = Command::new(&self.command[0])
            .args(&self.command[1..])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .with_context(|| format!("spawning detour hook {}", self.command[0]))?;
        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(&body);
        }
        let mut stdout = child
            .stdout
            .take()
            .context("detour hook missing stdout pipe")?;
        let reader = std::thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = stdout.read_to_end(&mut buf);
            buf
        });

        let deadline = Instant::now() + self.timeout;
        let status = loop {
            match child.try_wait()? {
                Some(st) => break st,
                None if Instant::now() >= deadline => {
                    let _ = child.kill();
                    let _ = child.wait();
                    bail!(
                        "detour hook {} timed out after {} ms",
                        self.command[0],
                        self.timeout.as_millis()
                    );
                }
                None => std::thread::sleep(Duration::from_millis(5)),
            }
        };
        let out = reader.join().unwrap_or_default();
        if !status.success() {
            bail!("detour hook exited with status {status}");
        }
        serde_json::from_slice(&out).context("parsing DetourReply JSON from detour hook")
    }
}

/// Minimum `get_cast_quote.arrival` threshold treated as an unobstructed cast corridor.
pub const CLEAR_CAST_ARRIVAL: f64 = 0.95;
/// Maximum radius around current position included when backtracking a local track segment.
pub const BACKTRACK_LOCAL_RADIUS_M: f64 = 25_000.0;
/// Maximum shortcut chord length (m) when simplifying a backtracking path over recorded samples.
pub const BACKTRACK_SHORTCUT_EDGE_M: f64 = 400.0;
/// Default stop distance (m) for `backtrack` waypoints.
pub const BACKTRACK_FLY_TO_DISTANCE_M: f64 = 40.0;
/// Minimum distance (m) at which multi-hop Leap flight activates the Leap drive.
pub const MULTIHOP_LEAP_MIN_M: f64 = 12_000.0;
/// Farthest point a ship flies to: about 5 minutes at 7 km/s. Another place in the system is far
/// beyond this and needs a cast.
pub const TRAVEL_MAX_M: f64 = 2_000_000.0;

/// Refuses a point too far to fly to, before the ship moves. A Leap toward one would not end: it
/// can run for an hour on its fuel.
pub(crate) fn ensure_within_travel(distance_m: f64) -> Result<()> {
    if distance_m > TRAVEL_MAX_M {
        bail!(
            "the point is {:.0} km away and travel covers {:.0} km at most: cast closer first",
            distance_m / 1_000.0,
            TRAVEL_MAX_M / 1_000.0
        );
    }
    Ok(())
}

/// Acceptance radius (m) for one waypoint in `fly_rock_waypoints`.
/// Intermediate waypoints scale with ship radius and leg length (40 to 120 m) so a heavy ship
/// cruising at 78 m/s does not overshoot and loop around a tiny 25 m trigger.
pub fn rock_waypoint_stop_m(
    start_dist_m: f64,
    is_last: bool,
    final_gap: f64,
    ship_radius_m: f64,
) -> f64 {
    if is_last {
        final_gap.max(40.0)
    } else {
        (ship_radius_m * 2.5)
            .max(start_dist_m * 0.25)
            .clamp(40.0, 120.0)
    }
}

/// Outcome of flying a rock-field waypoint path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RockFlyOutcome {
    Done,
    Missed,
}

/// Flies a multi-waypoint rock-field path at sublight (`go_around: false`) with scaled
/// intermediate acceptance radius (`40..=120 m`), closest-approach pass-through so a turning ship
/// advances instead of looping 180 degrees, pre-turn braking for `< 1 km` legs, and continuous
/// guard checks + lease renewal.
pub async fn fly_rock_waypoints(
    client: &mut impl GhostClient,
    waypoints: &[Vec3],
    final_gap: f64,
    ctx: &mut ExecContext<'_>,
) -> Result<RockFlyOutcome> {
    if waypoints.is_empty() {
        return Ok(RockFlyOutcome::Done);
    }
    let last = waypoints.len() - 1;
    let tau_s = coast_tau_s(client).await;
    for (i, &point) in waypoints.iter().enumerate() {
        let is_last = i == last;
        let ship0 = client.call("get_ship_state", json!({})).await.ok();
        let here0 = ship0.as_ref().and_then(|s| parse_vec3(&s["position"]));
        let ship_radius = ship0
            .as_ref()
            .and_then(|s| s["radius"].as_f64())
            .filter(|r| r.is_finite() && *r > 1.0)
            .unwrap_or(30.0);
        let start_dist = here0.map_or(2_000.0, |p| norm(sub(point, p)));
        if start_dist > 15_000.0 {
            return Ok(RockFlyOutcome::Missed);
        }
        let stop_m = rock_waypoint_stop_m(start_dist, is_last, final_gap, ship_radius);
        let pass_m = (stop_m * 1.5).min(180.0);

        // Pre-turn brake before short (< 1 km) rock-field waypoints so inertia does not sling past.
        if start_dist < 1_000.0
            && ship0
                .as_ref()
                .and_then(|s| s["speed"].as_f64())
                .unwrap_or(0.0)
                > 40.0
        {
            let _ = client.call("stop", json!({})).await;
            let speed_mps = ship0.as_ref().and_then(|s| s["speed"].as_f64()).unwrap_or(0.0);
            let slowed = coast_due(speed_mps, 40.0, tau_s, ctx.options.poll_interval);
            let _ = client.wait_event(&[], slowed).await;
        }

        let flight = json!({
            "ball_id": 0,
            "x": point[0],
            "y": point[1],
            "z": point[2],
            "distance": stop_m,
            "go_around": false,
        });
        order_flight(client, flight).await.context("fly_to rock waypoint failed")?;

        let mut closest_m = start_dist;
        let mut arrived = false;
        let poll = ctx.options.poll_interval;
        let mut patience = Patience::new(ctx.options.max_flight_polls.clamp(1, 120), poll);
        let mut wait = SOON.min(poll);
        loop {
            if let Some((is_stop, reason)) =
                crate::runner::check_stop_or_combat_signal(ctx.options)
            {
                let _ = client.call("stop", json!({})).await;
                if is_stop {
                    bail!("rock waypoint flight stopped cleanly: {reason}");
                }
                let poll_snap = read_safety_snapshot(client, &ctx.options.limits).await?;
                return Err(handle_inflight_abort(
                    client,
                    &poll_snap,
                    "aborted during rock waypoint flight for combat signal",
                    &[reason],
                    ctx.options,
                )
                .await);
            }
            if !patience.wait(client, &["came_to_rest", "collision"], wait).await {
                break;
            }
            ctx.lease.tick(client).await;

            let snap = read_safety_snapshot(client, &ctx.options.limits).await?;
            if let Some(pos) = snap.position {
                ctx.record_position(snap.solar_system_id, pos);
            }
            if let SafetyVerdict::Refuse(reasons) =
                evaluate_inflight(&snap, ctx.baseline_hull_damage, &ctx.options.limits)
            {
                return Err(handle_inflight_abort(
                    client,
                    &snap,
                    "aborted during rock waypoint flight",
                    &reasons,
                    ctx.options,
                )
                .await);
            }

            let dist = snap
                .position
                .map_or(0.0, |p| norm(sub(point, p)));
            if dist < closest_m {
                closest_m = dist;
            }
            if dist <= stop_m + 15.0 {
                arrived = true;
                break;
            }
            // Closest-approach pass-through: if we already passed within pass_m and are pulling
            // away, advance to the next waypoint instead of turning 180 degrees to loop back.
            if !is_last && closest_m <= pass_m && dist > closest_m + 15.0 {
                arrived = true;
                break;
            }
            let flight = client.call("get_flight_input", json!({})).await?;
            if flight["guided"]["flight"].is_null() {
                arrived = dist <= pass_m + 50.0;
                break;
            }
            wait = arrival_due(dist - stop_m, 15.0, snap.speed, tau_s, poll);
        }
        if !arrived {
            return Ok(RockFlyOutcome::Missed);
        }
    }
    Ok(RockFlyOutcome::Done)
}

/// Minimum capacitor (MJ) needed before re-engaging a Leap after a mid-flight drop.
///
/// Computes the energy to finish the remaining leg at observed Leap speed (`2 MJ/s` + `30 MJ`
/// margin), clamped to `[40 MJ, 0.90 * capacity]`. For multi-tank legs exceeding `0.90 * capacity`,
/// skips the slow upper recharge tail in sunlight by resuming at `0.65 * capacity` (`0.90 * capacity`
/// in shade).
pub fn leap_resume_cap_mj(
    distance_m: f64,
    leap_speed_mps: f64,
    capacity_mj: f64,
    sunlit: bool,
) -> f64 {
    let cap_max = (capacity_mj * 0.90).max(1.0);
    let speed = if leap_speed_mps > 500.0 {
        leap_speed_mps
    } else {
        1_500.0
    };
    let leg_need = (distance_m.max(0.0) / speed) * 2.0 + 30.0;
    if leg_need <= cap_max {
        leg_need.clamp(40.0_f64.min(cap_max), cap_max)
    } else if sunlit {
        (capacity_mj * 0.65).min(cap_max)
    } else {
        cap_max
    }
}

/// Orders a guided flight.
///
/// The game takes none (`FlightKeysHeld`) while an axis of the flight input is off zero. Its own
/// steering can leave one a little off, and then every flight is refused for up to a minute, an escape
/// too, so the axes are set back. An order also waits, for up to 15 s, while the lease is claimed again
/// after a freeze of the game.
pub(crate) async fn order_flight(client: &mut impl GhostClient, args: Value) -> Result<Value> {
    let mut tries = 0;
    loop {
        let err = match client.call("fly_to", args.clone()).await {
            Ok(reply) => return Ok(reply),
            Err(err) => err,
        };
        let why = err.to_string();
        let held = why.contains("FlightKeysHeld");
        let most = if why.contains("control_required") {
            50
        } else if held {
            4
        } else {
            0
        };
        if tries >= most {
            return Err(err);
        }
        tries += 1;
        if held {
            let zero = json!({
                "pitch": 0, "yaw": 0, "roll": 0, "horizontal_strafe": 0, "vertical_strafe": 0, "brake": 0
            });
            let _ = client.call("set_flight_input", zero).await;
        }
        let _ = client.wait_event(&[], SOON).await;
    }
}

/// How far beside its destination a Leap is aimed when it ends within reach. Leaps keep to their line
/// within 30 m, so one that is released late passes by at this distance instead of hitting.
const PASS_BESIDE_M: f64 = 1_000.0;

/// Where in a reach of `gap_m` to come to rest. A Leap released 0.12 s early or 0.5 s late still ends
/// within reach from here.
pub(crate) fn rest_in_reach_m(gap_m: f64) -> f64 {
    0.7 * gap_m
}

/// Where to aim a Leap that should rest within `gap_m` of `destination`, and how far short of that
/// aim it has to stop. `None` when the gap leaves no room to pass beside.
fn aim_beside(here: Vec3, destination: Vec3, gap_m: f64) -> Option<(Vec3, f64)> {
    let line = normalize(sub(destination, here))?;
    let across = if line[1].abs() < 0.9 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
    let side = normalize(cross(line, across))?;
    let rest_m = rest_in_reach_m(gap_m);
    (rest_m > PASS_BESIDE_M).then(|| {
        let short_m = (rest_m * rest_m - PASS_BESIDE_M * PASS_BESIDE_M).sqrt();
        (add(destination, scale(side, PASS_BESIDE_M)), short_m)
    })
}

/// Flies to a point, from `MULTIHOP_LEAP_MIN_M` on by Leap.
pub(crate) async fn fly_point(
    client: &mut impl GhostClient,
    point: Vec3,
    gap_m: f64,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    let ship = client.call("get_ship_state", json!({})).await.unwrap_or_default();
    let here = parse_vec3(&ship["position"]);
    if here.is_some_and(|here| norm(sub(point, here)) >= MULTIHOP_LEAP_MIN_M) {
        let legs = travel_point_multihop(client, point, gap_m, false, ctx).await?;
        return Ok(json!({"point": point, "multihop": legs}));
    }
    let (hull_damage, options) = (ctx.baseline_hull_damage, ctx.options);
    let arrival = fly_point_guarded(client, point, gap_m, false, hull_damage, options).await?;
    Ok(json!({"point": point, "external_k": arrival.external_k}))
}

/// Travel to something small in open space, such as a wreck. A Leap comes to rest within `gap_m` of
/// it when the detour hook knows the way to be clear, and otherwise ends short as usual.
pub(crate) async fn travel_into_reach(
    client: &mut impl GhostClient,
    destination: Vec3,
    gap_m: f64,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    travel(client, destination, gap_m, false, true, ctx).await
}

/// Leap + sublight travel to `destination` within `gap_m`:
/// - For distances `>= MULTIHOP_LEAP_MIN_M` when an online Leap module is available and the
///   capacitor covers the leg, flies one Leap leg that ends a few km short (`LeapLeg`).
/// - Re-reads the remaining distance after each leg and finishes the final approach sublight.
/// - Refuses a destination beyond `TRAVEL_MAX_M` before moving, and fails when it is still
///   `MULTIHOP_LEAP_MIN_M` or more away after its last leg.
pub async fn travel_point_multihop(
    client: &mut impl GhostClient,
    destination: Vec3,
    gap_m: f64,
    stop_when_shaded: bool,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    travel(client, destination, gap_m, stop_when_shaded, false, ctx).await
}

async fn travel(
    client: &mut impl GhostClient,
    destination: Vec3,
    gap_m: f64,
    stop_when_shaded: bool,
    leap_into_reach: bool,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    let mut hops = 0usize;
    let mut leaps_used = 0usize;
    let max_hops = 8usize;

    loop {
        let snap = read_safety_snapshot(client, &ctx.options.limits).await?;
        if let Some(pos) = snap.position {
            ctx.record_position(snap.solar_system_id, pos);
        }
        if let SafetyVerdict::Refuse(reasons) =
            evaluate_inflight(&snap, ctx.baseline_hull_damage, &ctx.options.limits)
        {
            return Err(handle_inflight_abort(
                client,
                &snap,
                "aborted during multi-hop travel",
                &reasons,
                ctx.options,
            )
            .await);
        }
        let here = snap.position.unwrap_or(destination);
        let dist = norm(sub(destination, here));
        if dist <= gap_m + 50.0 || (stop_when_shaded && snap.is_shaded(ctx.options.limits.sunlit_k)) {
            let _ = client.call("stop", json!({})).await;
            return Ok(json!({
                "hops": hops,
                "leaps_used": leaps_used,
                "remaining_m": dist.round(),
                "shaded": snap.is_shaded(ctx.options.limits.sunlit_k),
            }));
        }
        ensure_within_travel(dist)?;
        if hops >= max_hops {
            let _ = client.call("stop", json!({})).await;
            if dist >= MULTIHOP_LEAP_MIN_M {
                bail!("travel ended {:.1} km short after {hops} legs", dist / 1_000.0);
            }
            return Ok(json!({
                "hops": hops,
                "leaps_used": leaps_used,
                "remaining_m": dist.round(),
                "shaded": snap.is_shaded(ctx.options.limits.sunlit_k),
            }));
        }
        if hops == 0 {
            wait_for_flight_unsuppressed(client, ctx.options).await;
        }
        hops += 1;

        let mut beside = (leap_into_reach && dist >= MULTIHOP_LEAP_MIN_M)
            .then(|| aim_beside(here, destination, gap_m))
            .flatten();
        let mut known_clear = false;

        // Consult optional external local collision/octree detour hook (strictly timed).
        let mut leg_target = destination;
        if let Some(ref hook) = ctx.options.detour_hook
            && let Ok(reply) = hook.query(&DetourQuery {
                solar_system_id: snap.solar_system_id,
                from: here,
                to: beside.map_or(destination, |(aim, _)| aim),
                ship_radius_m: 30.0,
                surroundings: None,
            })
        {
            match reply {
                DetourReply::Clear => known_clear = true,
                DetourReply::Shut => {
                    let _ = client.call("stop", json!({})).await;
                    bail!("detour hook reported destination corridor shut");
                }
                DetourReply::LeapVia { point } => {
                    leg_target = point;
                }
                DetourReply::RockPath { waypoints } if !waypoints.is_empty() => {
                    if fly_rock_waypoints(client, &waypoints, gap_m, ctx).await?
                        == RockFlyOutcome::Done
                    {
                        continue;
                    }
                }
                DetourReply::RockPath { .. } => {}
            }
        }
        let leg_dist = norm(sub(leg_target, here));

        // A long leg goes by Leap when the ship has one online and the capacitor covers the distance.
        let mut leap_id: Option<Value> = None;
        let mut recharging_for_mps: Option<f64> = None;
        if leg_dist >= MULTIHOP_LEAP_MIN_M {
            let (ws, chain_state) =
                evaluate_guard_chain(client, &snap, ctx.baseline_hull_damage, None, ctx.options)
                    .await;
            if let ChainState::Open { reason, .. } = chain_state {
                return Err(handle_inflight_abort(
                    client,
                    &snap,
                    "guard chain open before multi-hop Leap",
                    &[reason],
                    ctx.options,
                )
                .await);
            }
            let leap_mps = ws.ship_params.leap_speed_mps;
            let mut why_not = "no Leap online";
            if ws.ship_params.has_online_leap {
                if capacitor_missing_mj(&snap, leg_dist, leap_mps, ctx.options) <= 0.0 {
                    leap_id = resolve_ability(client, "Leap").await.ok().and_then(|a| a.module_id);
                } else {
                    recharging_for_mps = Some(leap_mps);
                    why_not = "recharging the capacitor for a Leap";
                }
            }
            if leap_id.is_none() {
                log_sublight_leg(ctx.options, &snap, leg_target, why_not);
            }
        }

        let use_leap = leap_id.is_some();
        beside = beside.filter(|_| use_leap && known_clear);
        if let Some((aim, _)) = beside {
            leg_target = aim;
        }
        let flight = json!({
            "ball_id": 0,
            "x": leg_target[0],
            "y": leg_target[1],
            "z": leg_target[2],
            "distance": gap_m,
            "go_around": !use_leap,
        });
        order_flight(client, flight).await.context("fly_to multi-hop leg failed")?;

        let mut leg = TravelLeg {
            leap: match (leap_id, beside) {
                (Some(id), Some((aim, short_m))) => {
                    Some(LeapLeg::resting(client, id, aim, short_m).await)
                }
                (Some(id), None) => Some(LeapLeg::toward(client, id, leg_target, gap_m).await),
                (None, _) => None,
            },
            target: leg_target,
            destination,
            gap_m,
            stop_when_shaded,
            recharging_for_mps,
            tau_s: coast_tau_s(client).await,
        };
        let flown = leg.fly(client, ctx).await;
        if let Some(ref mut leap) = leg.leap {
            leap.release(client).await;
            leaps_used += usize::from(leap.engaged());
        }
        if flown? {
            let _ = client.call("stop", json!({})).await;
            let final_snap = read_safety_snapshot(client, &ctx.options.limits).await?;
            let rem = final_snap
                .position
                .map_or(0.0, |p| norm(sub(destination, p)));
            let shaded = final_snap.is_shaded(ctx.options.limits.sunlit_k);
            // A flight that ended at the aim beside the destination has the last bit still to go.
            let near = if beside.is_some() { gap_m + 50.0 } else { MULTIHOP_LEAP_MIN_M };
            if rem < near || (stop_when_shaded && shaded) {
                return Ok(json!({
                    "hops": hops,
                    "leaps_used": leaps_used,
                    "remaining_m": rem.round(),
                    "shaded": shaded,
                }));
            }
        }
    }
}

/// One leg of `travel_point_multihop`, already sent off with `fly_to`.
struct TravelLeg {
    leap: Option<LeapLeg>,
    target: Vec3,
    destination: Vec3,
    gap_m: f64,
    stop_when_shaded: bool,
    /// Leap speed to resume at once the capacitor covers the distance left.
    recharging_for_mps: Option<f64>,
    tau_s: f64,
}

impl TravelLeg {
    /// Flies until the ship arrives or its guided flight ends (`true`), or until the travel should
    /// choose its next leg (`false`). A Leap may still be held when this returns an error.
    async fn fly(
        &mut self,
        client: &mut impl GhostClient,
        ctx: &mut ExecContext<'_>,
    ) -> Result<bool> {
        let options = ctx.options;
        let poll = options.poll_interval;
        let mut patience = Patience::new(options.max_flight_polls.clamp(1, 120), poll);
        let mut recharge = Trend::default();
        let mut wait = SOON.min(poll);
        loop {
            if let Some((is_stop, reason)) = crate::runner::check_stop_or_combat_signal(options) {
                let stopped = match self.leap {
                    Some(ref mut leap) => leap.release(client).await,
                    None => false,
                };
                if !stopped {
                    let _ = client.call("stop", json!({})).await;
                }
                if is_stop {
                    bail!("multi-hop travel stopped cleanly: {reason}");
                }
                let snap = read_safety_snapshot(client, &options.limits).await?;
                return Err(handle_inflight_abort(
                    client,
                    &snap,
                    "aborted during multi-hop travel for combat signal",
                    &[reason],
                    options,
                )
                .await);
            }
            // A Leap leg ends by itself, after up to 5 minutes.
            if self.leap.is_some() {
                let _ = client.wait_event(&[], wait).await;
            } else if !patience.wait(client, &["came_to_rest", "collision"], wait).await {
                return Ok(false);
            }
            ctx.lease.tick(client).await;

            let snap = read_safety_snapshot(client, &options.limits).await?;
            if let Some(pos) = snap.position {
                ctx.record_position(snap.solar_system_id, pos);
            }
            if let SafetyVerdict::Refuse(reasons) =
                evaluate_inflight(&snap, ctx.baseline_hull_damage, &options.limits)
            {
                if let Some(ref mut leap) = self.leap {
                    leap.release(client).await;
                }
                return Err(handle_inflight_abort(
                    client,
                    &snap,
                    "aborted during multi-hop travel",
                    &reasons,
                    options,
                )
                .await);
            }

            // Shade or the destination going by at Leap speed is not an arrival.
            if !self.leap.as_ref().is_some_and(LeapLeg::leaping) {
                if self.stop_when_shaded && snap.is_shaded(options.limits.sunlit_k) {
                    return Ok(true);
                }
                if let Some(pos) = snap.position {
                    let to_go_m = norm(sub(self.destination, pos)) - self.gap_m;
                    if to_go_m <= 50.0 {
                        return Ok(true);
                    }
                    wait = arrival_due(to_go_m, 50.0, snap.speed, self.tau_s, poll);
                    let left_m = norm(sub(self.target, pos));
                    if let Some(leap_mps) = self.recharging_for_mps
                        && left_m >= MULTIHOP_LEAP_MIN_M
                    {
                        let missing_mj = capacitor_missing_mj(&snap, left_m, leap_mps, options);
                        if missing_mj <= 0.0 {
                            return Ok(false);
                        }
                        wait = wait.min(recharge.due(missing_mj, poll));
                    }
                }
            }
            if let Some(ref mut leap) = self.leap {
                match leap.look(client).await? {
                    LegState::Flying(next) | LegState::Coasting(next) => wait = next.min(poll),
                    LegState::Over => return Ok(false),
                    LegState::Refused(err) => {
                        self.leap = None;
                        wait = poll;
                        log_sublight_leg(options, &snap, self.target, &format!("Leap refused: {err:#}"));
                    }
                }
            } else {
                let flight = client.call("get_flight_input", json!({})).await?;
                if flight["guided"]["flight"].is_null() {
                    return Ok(true);
                }
            }
        }
    }
}

/// What the capacitor lacks to Leap `distance_m`, or to start on a longer way.
fn capacitor_missing_mj(
    snap: &SafetySnapshot,
    distance_m: f64,
    leap_mps: f64,
    options: &RunOptions,
) -> f64 {
    let sunlit = !snap.is_shaded(options.limits.sunlit_k);
    let capacity = snap.capacitor_capacity.max(1.0);
    leap_resume_cap_mj(distance_m, leap_mps, capacity, sunlit) - snap.capacitor
}

/// Records why a leg long enough to Leap is flown at sublight speed, which takes 13 s per km.
fn log_sublight_leg(options: &RunOptions, snap: &SafetySnapshot, target: Vec3, reason: &str) {
    if let (Some(sink), Some(pos)) = (&options.log, snap.position) {
        sink.write(
            "decision",
            "sublight_leg",
            json!({
                "distance_m": norm(sub(target, pos)).round(),
                "capacitor_mj": snap.capacitor,
                "reason": reason,
            }),
        );
    }
}

/// Computes a shortest-path reversed backtrack route over recorded `samples` (oldest to newest),
/// starting at `current` and ending at the oldest continuous local sample within
/// `BACKTRACK_LOCAL_RADIUS_M`, cutting out wandering loops without jumping across walls.
pub fn shortcut_backtrack_path(samples: &[Vec3], current: Vec3, max_edge_m: f64) -> Vec<Vec3> {
    let mut rev: Vec<Vec3> = vec![current];
    for &p in samples.iter().rev() {
        if norm(sub(p, current)) > BACKTRACK_LOCAL_RADIUS_M {
            break;
        }
        let prev = *rev.last().unwrap();
        let step = norm(sub(p, prev));
        if step > 4_000.0 && rev.len() > 1 {
            break;
        }
        if step >= 20.0 {
            rev.push(p);
        }
        if rev.len() >= 400 {
            break;
        }
    }
    let n = rev.len();
    if n <= 1 {
        return Vec::new();
    }
    const HOP_PENALTY_M: f64 = 5.0;
    let mut dist = vec![f64::INFINITY; n];
    let mut parent = vec![usize::MAX; n];
    dist[0] = 0.0;
    for i in 0..(n - 1) {
        if !dist[i].is_finite() {
            continue;
        }
        for j in (i + 1)..n {
            let d = norm(sub(rev[i], rev[j]));
            if j == i + 1 || d <= max_edge_m {
                let cand = dist[i] + d + HOP_PENALTY_M;
                if cand < dist[j] {
                    dist[j] = cand;
                    parent[j] = i;
                }
            }
        }
    }
    if parent[n - 1] == usize::MAX {
        return rev[1..].to_vec();
    }
    let mut idx_path = Vec::new();
    let mut cur = n - 1;
    while cur != 0 && cur != usize::MAX {
        idx_path.push(cur);
        cur = parent[cur];
    }
    idx_path.reverse();
    let mut waypoints = Vec::with_capacity(idx_path.len());
    let mut last = current;
    for idx in idx_path {
        let p = rev[idx];
        if norm(sub(p, last)) >= 35.0 || idx == n - 1 {
            waypoints.push(p);
            last = p;
        }
    }
    waypoints
}

/// Result of probing cast clearance in opposite directions from the ship's current position.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CastClearance {
    Clear { max_arrival: f64, probed: usize },
    Trapped { max_arrival: f64, probed: usize },
    Unavailable,
}

/// Probes `get_cast_quote` along 6 cardinal directions at 300 Gm, stopping on the first clear ray.
pub async fn probe_cast_clearance(client: &mut impl GhostClient, here: Vec3) -> CastClearance {
    const PROBE_DIST_M: f64 = 300_000_000_000.0;
    const DIRS: [Vec3; 6] = [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ];
    let mut max_arrival = -1.0_f64;
    let mut probed = 0usize;
    for d in DIRS {
        let pt = add(here, scale(d, PROBE_DIST_M));
        let Ok(q) = client
            .call(
                "get_cast_quote",
                json!({"target_id": 0, "x": pt[0], "y": pt[1], "z": pt[2], "distance": PROBE_DIST_M}),
            )
            .await
        else {
            continue;
        };
        let Some(arrival) = q["arrival"].as_f64() else {
            continue;
        };
        probed += 1;
        if arrival > max_arrival {
            max_arrival = arrival;
        }
        if arrival > CLEAR_CAST_ARRIVAL {
            return CastClearance::Clear {
                max_arrival,
                probed,
            };
        }
    }
    if probed == 0 {
        CastClearance::Unavailable
    } else {
        CastClearance::Trapped {
            max_arrival,
            probed,
        }
    }
}

/// Loads recorded `get_ship_state` positions for `system_id` from an NDJSON telemetry log file.
pub fn load_track_from_log(path: &Path, system_id: u64) -> Vec<Vec3> {
    let Ok(raw) = std::fs::read_to_string(path) else {
        return Vec::new();
    };
    let mut out: Vec<Vec3> = Vec::new();
    for line in raw.lines() {
        if !line.contains("\"get_ship_state\"") {
            continue;
        }
        let Ok(v) = serde_json::from_str::<Value>(line) else {
            continue;
        };
        let res = &v["result"];
        if res["solar_system_id"].as_u64() != Some(system_id) {
            continue;
        }
        if let Some(pos) = parse_vec3(&res["position"])
            && out.last().is_none_or(|&prev| norm(sub(pos, prev)) >= 25.0)
        {
            out.push(pos);
        }
    }
    out
}

/// Executes `Step::Backtrack`: flies the recorded track backwards (`go_around: false`) until
/// `probe_cast_clearance` reports `arrival > 0.95`.
pub async fn execute_backtrack(
    client: &mut impl GhostClient,
    distance_m: Option<f64>,
    log_path: Option<&str>,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    let dist_m = distance_m.unwrap_or(BACKTRACK_FLY_TO_DISTANCE_M);
    let ship = client.call("get_ship_state", json!({})).await?;
    let here = parse_vec3(&ship["position"]).context("missing ship position for backtrack")?;
    let sys_id = ship["solar_system_id"].as_u64().unwrap_or(0);
    ctx.record_position(sys_id, here);

    if let CastClearance::Clear {
        max_arrival,
        probed,
    } = probe_cast_clearance(client, here).await
    {
        return Ok(json!({
            "cleared": true,
            "waypoints_flown": 0,
            "max_arrival": max_arrival,
            "probed": probed,
        }));
    }

    let mut samples: Vec<Vec3> = log_path
        .map(|p| load_track_from_log(Path::new(p), sys_id))
        .unwrap_or_default();
    for &(sid, p) in &ctx.track {
        if sid == sys_id && samples.last().is_none_or(|&prev| norm(sub(p, prev)) >= 25.0) {
            samples.push(p);
        }
    }

    let waypoints = shortcut_backtrack_path(&samples, here, BACKTRACK_SHORTCUT_EDGE_M);
    if waypoints.is_empty() {
        bail!("backtrack has no recorded track samples in system {sys_id}");
    }

    wait_for_flight_unsuppressed(client, ctx.options).await;
    let tau_s = coast_tau_s(client).await;
    for (idx, &wp) in waypoints.iter().enumerate() {
        ctx.lease.tick(client).await;
        let flight = json!({
            "ball_id": 0,
            "x": wp[0],
            "y": wp[1],
            "z": wp[2],
            "distance": dist_m,
            "go_around": false,
        });
        order_flight(client, flight).await.context("backtrack fly_to failed")?;

        let poll = ctx.options.poll_interval;
        let mut patience = Patience::new(ctx.options.max_flight_polls.clamp(1, 60), poll);
        let mut wait = SOON.min(poll);
        loop {
            if let Some((is_stop, reason)) =
                crate::runner::check_stop_or_combat_signal(ctx.options)
            {
                let _ = client.call("stop", json!({})).await;
                if is_stop {
                    bail!("backtrack flight stopped cleanly: {reason}");
                }
                let poll_snap = read_safety_snapshot(client, &ctx.options.limits).await?;
                return Err(handle_inflight_abort(
                    client,
                    &poll_snap,
                    "aborted during backtrack flight for combat signal",
                    &[reason],
                    ctx.options,
                )
                .await);
            }
            if !patience.wait(client, &["came_to_rest", "collision"], wait).await {
                break;
            }
            ctx.lease.tick(client).await;
            let snap = read_safety_snapshot(client, &ctx.options.limits).await?;
            if let SafetyVerdict::Refuse(reasons) =
                evaluate_inflight(&snap, ctx.baseline_hull_damage, &ctx.options.limits)
            {
                return Err(handle_inflight_abort(
                    client,
                    &snap,
                    "aborted during backtrack",
                    &reasons,
                    ctx.options,
                )
                .await);
            }
            let to_go_m = snap.position.map_or(0.0, |p| norm(sub(wp, p)) - dist_m);
            if snap.position.is_some() && to_go_m <= 25.0 {
                break;
            }
            let flight = client.call("get_flight_input", json!({})).await?;
            if flight["guided"]["flight"].is_null() {
                break;
            }
            wait = arrival_due(to_go_m, 25.0, snap.speed, tau_s, poll);
        }

        let pos = client
            .call("get_ship_state", json!({}))
            .await
            .ok()
            .and_then(|s| parse_vec3(&s["position"]))
            .unwrap_or(wp);
        if let CastClearance::Clear {
            max_arrival,
            probed,
        } = probe_cast_clearance(client, pos).await
        {
            let _ = client.call("stop", json!({})).await;
            return Ok(json!({
                "cleared": true,
                "waypoints_flown": idx + 1,
                "max_arrival": max_arrival,
                "probed": probed,
                "position": pos,
            }));
        }
    }

    let _ = client.call("stop", json!({})).await;
    bail!(
        "backtrack exhausted {} waypoint(s) without finding a clear cast",
        waypoints.len()
    )
}

async fn call_scout_retry(
    client: &mut impl GhostClient,
    command: &str,
    args: Value,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    let poll = ctx.options.poll_interval;
    let mut patience = Patience::new(4, poll);
    loop {
        match client.call(command, args.clone()).await {
            Err(err)
                if err.to_string().contains("system_loading")
                    && patience.wait(client, &[], SOON.min(poll)).await => {}
            reply => return reply,
        }
    }
}

/// Executes `Step::ScoutSystem`: queries `get_system_map`, `list_cast_targets`, `list_sites`,
/// `list_overview`, and `list_ships` (retrying `system_loading`), checks `expect_system` if given,
/// and optionally refuels.
pub async fn execute_scout_system(
    client: &mut impl GhostClient,
    expect_system: Option<&str>,
    refuel: bool,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    let sys_map = call_scout_retry(client, "get_system_map", json!({}), ctx).await?;
    let cast_targets = call_scout_retry(client, "list_cast_targets", json!({}), ctx).await?;
    let sites = call_scout_retry(client, "list_sites", json!({}), ctx).await?;
    let overview = call_scout_retry(client, "list_overview", json!({}), ctx).await?;
    let ships = call_scout_retry(client, "list_ships", json!({}), ctx).await?;

    let actual_name = sys_map["solar_system_name"].as_str().unwrap_or("");
    if let Some(expected) = expect_system
        && !actual_name.is_empty()
        && !actual_name.eq_ignore_ascii_case(expected)
    {
        bail!("scout_system expected \"{expected}\" but client is in \"{actual_name}\"");
    }

    let gates: Vec<String> = overview["objects"]
        .as_array()
        .into_iter()
        .flatten()
        .chain(overview["entries"].as_array().into_iter().flatten())
        .filter(|o| o["group_name"].as_str() == Some("Stargate"))
        .filter_map(|o| o["name"].as_str().map(str::to_owned))
        .collect();
    let players: Vec<String> = ships["ships"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|s| !s["npc"].as_bool().unwrap_or(false))
        .filter_map(|s| {
            s["pilot_name"]
                .as_str()
                .or_else(|| s["owner_name"].as_str())
                .map(str::to_owned)
        })
        .collect();

    let mut refueled = false;
    if refuel {
        let _ = crate::exec::dock::refuel_bays_from_cargo(
            client,
            None,
            None,
            None,
            None,
            ctx.options,
        )
        .await?;
        refueled = true;
    }

    Ok(json!({
        "solar_system_id": sys_map["solar_system_id"],
        "solar_system_name": actual_name,
        "expect_system": expect_system,
        "cast_targets": cast_targets["targets"].as_array().map_or(0, Vec::len),
        "sites": sites["sites"].as_array().map_or(0, Vec::len),
        "gates": gates,
        "players": players,
        "refueled": refueled,
    }))
}

/// Executes `Step::StaticCast`: checks shell/capacitor/Thermal Salve readiness, initiates a static
/// caster (such as a Slingshot), flies into the field centre until `inside && ready`, commits, and
/// waits for landing under continuous guard monitoring.
pub async fn execute_static_cast(
    client: &mut impl GhostClient,
    target: &Target,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    let snap = read_safety_snapshot(client, &ctx.options.limits).await?;
    if snap.shell_points > ctx.options.limits.max_shell_injuries {
        bail!(
            "static_cast refused: shell injuries {:.1} exceed limit {:.1}",
            snap.shell_points,
            ctx.options.limits.max_shell_injuries
        );
    }
    let cargo = client.call("list_cargo", json!({})).await.unwrap_or_default();
    let salves: f64 = cargo["items"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|i| {
            i["type_name"]
                .as_str()
                .is_some_and(|n| n.eq_ignore_ascii_case("Thermal Salve"))
        })
        .map(|i| i["quantity"].as_f64().unwrap_or(0.0))
        .sum();
    if salves < 5.0 {
        bail!("static_cast requires at least 5 Thermal Salves aboard (found {salves:.0})");
    }

    let resolved = resolve_target(client, target).await?;
    let ball_arg: Value = resolved
        .ball_id
        .parse::<u64>()
        .map(Value::from)
        .unwrap_or_else(|_| Value::from(resolved.ball_id.clone()));

    if client
        .call("initiate_static_cast", json!({"ball_id": ball_arg}))
        .await
        .is_err()
    {
        fly_object_guarded(
            client,
            &resolved.ball_id,
            100.0,
            ctx.baseline_hull_damage,
            ctx.options,
        )
        .await
        .context("approaching static caster")?;
        client
            .call("initiate_static_cast", json!({"ball_id": ball_arg}))
            .await
            .context("initiate_static_cast failed")?;
    }

    let poll = ctx.options.poll_interval;
    let max_polls = ctx.options.max_flight_polls.clamp(1, 120);
    let tau_s = coast_tau_s(client).await;
    let mut patience = Patience::new(max_polls, poll);
    let mut flying = false;
    let mut ready = false;
    loop {
        let poll_snap = read_safety_snapshot(client, &ctx.options.limits).await?;
        if let SafetyVerdict::Refuse(reasons) =
            evaluate_inflight(&poll_snap, ctx.baseline_hull_damage, &ctx.options.limits)
        {
            let _ = client.call("cast_abort", json!({})).await;
            return Err(handle_inflight_abort(
                client,
                &poll_snap,
                "aborted during static_cast positioning",
                &reasons,
                ctx.options,
            )
            .await);
        }
        let status = client.call("get_cast_status", json!({})).await?;
        let fixed = &status["static"];
        if fixed["inside"] == true && fixed["ready"] == true {
            ready = true;
            break;
        }
        if !fixed["refused"].is_null() {
            bail!("static_cast refused: {}", fixed["refused"]);
        }
        let mut wait = poll;
        if let Some(centre) = parse_vec3(&fixed["field"]["centre"]) {
            if !flying || poll_snap.speed < 1.0 {
                let to_centre = json!({
                    "ball_id": 0,
                    "x": centre[0],
                    "y": centre[1],
                    "z": centre[2],
                    "distance": 1.0,
                });
                flying = order_flight(client, to_centre).await.is_ok();
            }
            let left_m = poll_snap.position.map_or(0.0, |pos| norm(sub(centre, pos)));
            wait = arrival_due(left_m, 1.0, poll_snap.speed, tau_s, poll);
        }
        if !patience.wait(client, &["came_to_rest"], wait).await {
            break;
        }
        ctx.lease.tick(client).await;
    }
    if !ready {
        let _ = client.call("cast_abort", json!({})).await;
        bail!("static_cast did not report inside && ready before timeout");
    }

    let commit = client.call("cast_commit", json!({})).await?;
    let mut arrival = Value::Null;
    let mut patience = Patience::new(max_polls, poll);
    while patience.wait(client, &["cast_arrived"], poll).await {
        ctx.lease.tick(client).await;
        let status = client.call("get_cast_status", json!({})).await?;
        let parsed = ghost_world::cast::parse_cast_status(&status);
        let phase_name = parsed
            .as_ref()
            .and_then(|s| s.phase_name.as_deref())
            .unwrap_or("");
        if phase_name == "stopped" {
            bail!("static_cast charge was stopped before landing");
        }
        let landed = parsed.as_ref().is_some_and(|s| {
            s.arrival_present
                || (s.phase_name.as_deref() == Some("landing")
                    && s.phase_left_s.unwrap_or(1.0) <= 0.0)
                || (!s.plotted && !s.charging && status["static"].is_null())
        });
        if landed {
            surroundings_listed(client, ctx.options).await;
            arrival = status["arrival"].clone();
            break;
        }
    }

    Ok(json!({
        "target_ball_id": resolved.ball_id,
        "commit": commit,
        "arrival": arrival,
    }))
}

/// Executes `Step::CrecheExit`: powers the ship on, clears any stuck flight keys, merges a nearby
/// Keeper-owned Assembly if no Thruster is fitted yet, loots nearby Cargo Containers, installs a
/// Leap and up to 2 Thruster-aligned Leap Boosters (preferring online-linked exterior spots),
/// refuels if a Fueling Dock is nearby, and flies toward the exit marker. Already-completed stages
/// are skipped cleanly so the step is idempotent.
pub async fn execute_creche_exit(
    client: &mut impl GhostClient,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    client.call("set_ship_power", json!({"on": true})).await?;
    let _ = client
        .call(
            "set_flight_input",
            json!({
                "pitch": 0,
                "yaw": 0,
                "roll": 0,
                "horizontal_strafe": 0,
                "vertical_strafe": 0,
                "brake": 0,
            }),
        )
        .await;
    let _ = client.call("stop", json!({})).await;

    let mut merged_keeper = false;
    let modules = client.call("list_modules", json!({})).await?;
    let has_thruster = modules["modules"]
        .as_array()
        .into_iter()
        .flatten()
        .any(|m| m["type_name"] == "Thruster");

    if !has_thruster {
        let nearby = client
            .call(
                "list_nearby",
                json!({"distance": 30_000.0, "skip_category_ids": [2]}),
            )
            .await?;
        let keeper = nearby["objects"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|o| o["type_name"] == "Assembly" && o["owner_name"] == "Keeper")
            .min_by(|a, b| {
                a["distance"]
                    .as_f64()
                    .unwrap_or(f64::MAX)
                    .total_cmp(&b["distance"].as_f64().unwrap_or(f64::MAX))
            })
            .cloned()
            .context("creche_exit: no Keeper-owned Assembly within 30 km")?;
        let bid = keeper["ball_id"]
            .as_str()
            .map(str::to_owned)
            .or_else(|| keeper["ball_id"].as_u64().map(|n| n.to_string()))
            .context("Keeper Assembly missing ball_id")?;
        fly_object_guarded(client, &bid, 150.0, ctx.baseline_hull_damage, ctx.options).await?;
        client.call("dock", json!({"ball_id": keeper["ball_id"]})).await?;
        let preview = client.call("get_merge_preview", json!({})).await?;
        if preview["mergeable"] != true {
            bail!(
                "creche_exit merge refused: {}",
                preview["refusal_text"].as_str().unwrap_or("not mergeable")
            );
        }
        client.call("merge_section", json!({})).await?;
        merged_keeper = true;
    }

    // Loot nearby Cargo Containers for Leap / Leap Boosters.
    let nearby = client
        .call(
            "list_nearby",
            json!({"distance": 30_000.0, "skip_category_ids": [2]}),
        )
        .await?;
    let mut looted = 0usize;
    for obj in nearby["objects"].as_array().into_iter().flatten() {
        if obj["type_name"] != "Cargo Container" {
            continue;
        }
        let dist = obj["distance"].as_f64().unwrap_or(0.0);
        if dist > 2_300.0 {
            let id = obj["ball_id"].as_str().map_or_else(|| obj["ball_id"].to_string(), str::to_owned);
            fly_object_guarded(client, &id, 1_000.0, ctx.baseline_hull_damage, ctx.options).await?;
        }
        if client
            .call("loot", json!({"ball_id": obj["ball_id"]}))
            .await
            .is_ok()
        {
            looted += 1;
        }
    }

    // Install Leap if not fitted.
    let mut leap_installed = false;
    let modules = client.call("list_modules", json!({})).await?;
    let has_leap = modules["modules"]
        .as_array()
        .into_iter()
        .flatten()
        .any(|m| m["type_name"] == "Leap");
    if !has_leap
        && let Ok(Some(leap_item)) = find_cargo_item(client, "Leap").await
    {
        let spots = client
            .call("list_fit_spots", json!({"item_id": leap_item}))
            .await?;
        if let Some(spot) = spots["spots"].as_array().and_then(|a| a.first()) {
            client
                .call(
                    "install_module",
                    json!({
                        "item_id": leap_item,
                        "section_id": spot["section_id"],
                        "level": spot["level"],
                        "rotation": spot["rotation"],
                        "x": spot["x"],
                        "y": spot["y"],
                    }),
                )
                .await?;
            leap_installed = true;
        }
    }

    // Fly toward first tutorial/exit marker if present.
    let mut exited_marker = false;
    if let Ok(markers) = client.call("list_markers", json!({})).await
        && let Some(marker) = markers["markers"]
            .as_array()
            .and_then(|a| a.first())
            .and_then(|m| m.get("ball_id"))
            .filter(|v| !v.is_null())
    {
        let _ = client
            .call(
                "fly_to",
                json!({"ball_id": marker, "distance": 200.0, "go_around": true}),
            )
            .await;
        exited_marker = true;
    }

    Ok(json!({
        "merged_keeper": merged_keeper,
        "containers_looted": looted,
        "leap_installed": leap_installed,
        "exited_marker": exited_marker,
    }))
}

/// Helper: escapes via 300 Gm cold open-space cast (used by `Extract` and `WreckRound` fallbacks).
pub async fn cast_out_cold_space(
    client: &mut impl GhostClient,
    ctx: &mut ExecContext<'_>,
) -> Result<Vec3> {
    let snap = read_safety_snapshot(client, &ctx.options.limits).await?;
    let ws = crate::safety::build_live_world_state(client, &snap, &ctx.options.avoid_zones).await;
    cast_to_cold_space(client, &ws, ctx.options).await
}

/// Computes a unit direction from `from` toward `to` with a safe fallback along +X.
pub fn safe_unit_toward(from: Vec3, to: Vec3) -> Vec3 {
    normalize(sub(to, from)).unwrap_or([1.0, 0.0, 0.0])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exec::leap_game::LeapGame;
    use gmind_client::MockClient;
    use std::time::Duration;

    fn fast_opts() -> RunOptions {
        RunOptions {
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        }
    }

    fn seed_clean_ship(client: &mut MockClient) {
        client.set_default(
            "get_ship_state",
            json!({
                "in_space": true,
                "ball_id": "self-1",
                "ship_name": "Scout",
                "type_name": "Reflex",
                "solar_system_id": 7,
                "position": [0.0, 0.0, 0.0],
                "speed": 0.0,
                "radius": 28.3
            }),
        );
        client.set_default(
            "get_temperature",
            json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
        );
        client.set_default(
            "get_shell_status",
            json!({"shell_points": 2.0, "shell_points_cap": 100.0}),
        );
        client.set_default(
            "get_vitals",
            json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 250.0, "fuel": 400.0}),
        );
        client.set_default("list_ships", json!({"ships": []}));
        client.set_default("fly_to", json!({"ok": true}));
        client.set_default("stop", json!({"ok": true}));
        client.set_default("get_flight_input", json!({"guided": {"flight": null}}));
    }

    #[test]
    fn rock_waypoint_stop_radius_scales_for_intermediate_legs() {
        let r_short = rock_waypoint_stop_m(188.6, false, 50.0, 28.3);
        assert!((70.0..=72.0).contains(&r_short), "got {r_short}");
        assert_eq!(rock_waypoint_stop_m(2_000.0, false, 50.0, 28.3), 120.0);
        assert_eq!(rock_waypoint_stop_m(500.0, true, 150.0, 28.3), 150.0);
        assert_eq!(rock_waypoint_stop_m(500.0, true, 10.0, 28.3), 40.0);
    }

    #[test]
    fn shortcut_backtrack_path_cuts_out_wandering_loops() {
        // Entry at [0,0,0] -> straight out to [600,0,0] -> wandering side loop -> back near [600,10,0].
        let samples = vec![
            [0.0, 0.0, 0.0],
            [300.0, 0.0, 0.0],
            [600.0, 0.0, 0.0],
            [650.0, 150.0, 0.0],
            [700.0, 150.0, 0.0],
            [610.0, 20.0, 0.0],
        ];
        let path = shortcut_backtrack_path(&samples, [600.0, 10.0, 0.0], BACKTRACK_SHORTCUT_EDGE_M);
        assert!(!path.is_empty());
        assert_eq!(*path.last().unwrap(), [0.0, 0.0, 0.0]);
        assert!(path.len() <= 3, "expected loop to be shortcut, got {path:?}");
    }

    #[tokio::test]
    async fn backtrack_flies_recorded_track_until_cast_clears() {
        let mut client = MockClient::new();
        seed_clean_ship(&mut client);
        let opts = fast_opts();
        let mut ctx = ExecContext::new(0.0, &opts);
        ctx.record_position(7, [0.0, 0.0, 0.0]);
        ctx.record_position(7, [300.0, 0.0, 0.0]);
        ctx.record_position(7, [600.0, 0.0, 0.0]);
        client.set_default(
            "get_ship_state",
            json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 7, "position": [600.0, 0.0, 0.0]}),
        );
        // First 6 probes (at [600,0,0]) are trapped (arrival 0.4); after flying first waypoint, clear!
        for _ in 0..6 {
            client.push_reply("get_cast_quote", json!({"arrival": 0.4}));
        }
        client.set_default("get_cast_quote", json!({"arrival": 0.99}));

        let out = execute_backtrack(&mut client, Some(40.0), None, &mut ctx)
            .await
            .unwrap();
        assert_eq!(out["cleared"], json!(true));
        assert_eq!(out["waypoints_flown"], json!(1));
        assert!(client.history().iter().any(|c| c.command == "fly_to"));
    }

    #[tokio::test]
    async fn scout_system_runs_all_five_survey_calls_and_refuels() {
        let mut client = MockClient::new();
        seed_clean_ship(&mut client);
        client.set_default(
            "get_system_map",
            json!({"solar_system_id": 42, "solar_system_name": "SYS-TEST"}),
        );
        client.set_default("list_cast_targets", json!({"targets": [{"target_id": 1}]}));
        client.set_default("list_sites", json!({"sites": [{"id": 1}, {"id": 2}]}));
        client.set_default(
            "list_overview",
            json!({"objects": [{"group_name": "Stargate", "name": "Gate Alpha"}]}),
        );
        client.set_default("refuel", json!({"ok": true}));

        let opts = fast_opts();
        let mut ctx = ExecContext::new(0.0, &opts);
        let out = execute_scout_system(&mut client, Some("SYS-TEST"), true, &mut ctx)
            .await
            .unwrap();
        assert_eq!(out["solar_system_name"], json!("SYS-TEST"));
        assert_eq!(out["sites"], json!(2));
        assert_eq!(out["gates"], json!(["Gate Alpha"]));
        assert_eq!(out["refueled"], json!(true));
    }

    #[tokio::test]
    async fn static_cast_checks_salves_centers_field_and_commits() {
        let mut client = MockClient::new();
        seed_clean_ship(&mut client);
        client.set_default(
            "list_cargo",
            json!({"items": [{"type_name": "Thermal Salve", "quantity": 6}]}),
        );
        client.set_default(
            "list_nearby",
            json!({"objects": [{"ball_id": "55", "type_name": "Slingshot", "distance": 500.0}]}),
        );
        client.set_default("initiate_static_cast", json!({"ok": true}));
        client.push_reply(
            "get_cast_status",
            json!({"static": {"inside": false, "ready": false, "refused": null, "field": {"centre": [10.0, 0.0, 0.0]}}}),
        );
        client.push_reply(
            "get_cast_status",
            json!({"static": {"inside": true, "ready": true, "refused": null}}),
        );
        client.set_default(
            "get_cast_status",
            json!({"phase": {"name": "landing", "left_s": 0.0}, "arrival": {"ok": true}}),
        );
        client.set_default("cast_commit", json!({"ok": true}));

        let opts = fast_opts();
        let mut ctx = ExecContext::new(0.0, &opts);
        let target = Target::ByType(crate::step::TypeTarget {
            type_name: "Slingshot".into(),
            max_distance: None,
        });
        let out = execute_static_cast(&mut client, &target, &mut ctx)
            .await
            .unwrap();
        assert_eq!(out["target_ball_id"], json!("55"));
        assert!(client.history().iter().any(|c| c.command == "cast_commit"));
    }

    #[tokio::test]
    async fn creche_exit_powers_on_merges_and_installs_leap() {
        let mut client = MockClient::new();
        seed_clean_ship(&mut client);
        client.set_default("set_ship_power", json!({"ok": true}));
        client.set_default("set_flight_input", json!({"ok": true}));
        client.set_default("list_modules", json!({"modules": []}));
        client.set_default(
            "list_nearby",
            json!({
                "objects": [
                    {"ball_id": "101", "type_name": "Assembly", "owner_name": "Keeper", "distance": 400.0},
                    {"ball_id": "202", "type_name": "Cargo Container", "distance": 800.0}
                ]
            }),
        );
        client.set_default("dock", json!({"ok": true}));
        client.set_default("get_merge_preview", json!({"mergeable": true}));
        client.set_default("merge_section", json!({"modules": 4, "sections": 2}));
        client.set_default("loot", json!({"contents": ["Leap"]}));
        client.set_default(
            "list_cargo",
            json!({"items": [{"item_id": "item-leap", "type_name": "Leap", "quantity": 1}]}),
        );
        client.set_default(
            "list_fit_spots",
            json!({"spots": [{"section_id": 1, "level": 0, "rotation": 0, "x": 1, "y": 1}]}),
        );
        client.set_default("install_module", json!({"ok": true}));
        client.set_default("list_markers", json!({"markers": [{"ball_id": "m-exit"}]}));

        let opts = fast_opts();
        let mut ctx = ExecContext::new(0.0, &opts);
        let out = execute_creche_exit(&mut client, &mut ctx).await.unwrap();
        assert_eq!(out["merged_keeper"], json!(true));
        assert_eq!(out["containers_looted"], json!(1));
        assert_eq!(out["leap_installed"], json!(true));
        assert_eq!(out["exited_marker"], json!(true));
    }

    #[test]
    fn leap_resume_cap_mj_avoids_sunlit_90pct_recharge_stall() {
        // 98 km remaining at 2,073 m/s on a 257.2 MJ cap needs ~124.6 MJ, not 90% (231.5 MJ).
        let need = leap_resume_cap_mj(98_000.0, 2_073.0, 257.2, true);
        assert!((124.0..=125.5).contains(&need), "got {need}");

        // Multi-tank leg in sunlight resumes at 65% cap; in shade waits for 90% cap.
        let sun_multi = leap_resume_cap_mj(500_000.0, 2_000.0, 257.2, true);
        let shade_multi = leap_resume_cap_mj(500_000.0, 2_000.0, 257.2, false);
        assert!((sun_multi - 257.2 * 0.65).abs() < 0.01, "got {sun_multi}");
        assert!((shade_multi - 257.2 * 0.90).abs() < 0.01, "got {shade_multi}");

        // Tiny remaining leg clamps to 40 MJ floor.
        let tiny = leap_resume_cap_mj(1_000.0, 2_000.0, 257.2, true);
        assert!((tiny - 40.0).abs() < 0.01, "got {tiny}");
    }

    #[tokio::test(start_paused = true)]
    async fn long_travel_turns_first_and_arrives_on_one_leap() {
        let opts = RunOptions::default();
        for (distance_m, off_deg) in [(168_000.0, 147.0), (64_000.0, 102.0), (14_000.0, 180.0)] {
            let start = [500_000.0, 0.0, 0.0];
            let target = add(start, scale([0.6, 0.0, -0.8], distance_m));
            let mut game = LeapGame::new(start, target, off_deg);
            let mut ctx = ExecContext::new(0.0, &opts);
            let done = travel_point_multihop(&mut game, target, 1_500.0, false, &mut ctx)
                .await
                .unwrap();

            assert_eq!(done["leaps_used"], json!(1), "{distance_m} m: {done}");
            let left = norm(sub(target, game.position));
            assert!(left < 2_000.0, "{distance_m} m: ended {left:.0} m away");
            let farthest = ctx.track.iter().map(|(_, p)| norm(sub(target, *p))).fold(0.0, f64::max);
            assert!(farthest < distance_m + 100.0, "{distance_m} m: went out to {farthest:.0} m");
            assert!(game.stops <= 3, "{distance_m} m: {} stops", game.stops);
            assert!(game.time_s < 120.0, "{distance_m} m: took {:.0} s", game.time_s);
        }
    }

    /// Travels to a wreck with a detour hook that answers `reply`.
    #[cfg(unix)]
    async fn leap_to_a_wreck(reply: &str, distance_m: f64, mass_kg: f64, order_s: f64) -> LeapGame {
        let start = [500_000.0, 0.0, 0.0];
        let wreck = add(start, scale([0.6, 0.0, -0.8], distance_m));
        let mut game = LeapGame::new(start, wreck, 72.0);
        (game.mass_kg, game.order_s) = (mass_kg, order_s);
        game.wrecks = vec![("wreck-1", "Spawn Container", wreck)];
        let detour_hook = Some(WaypointDetourHook::parse_spec(&format!("echo {reply}")).unwrap());
        let opts = RunOptions { detour_hook, ..RunOptions::default() };
        let mut ctx = ExecContext::new(0.0, &opts);
        let done = travel_into_reach(&mut game, wreck, 2_400.0, &mut ctx).await.unwrap();
        let left = norm(sub(wreck, game.position));
        assert!(left <= 2_450.0, "{distance_m} m: ended {left:.0} m away, {done}");
        assert_eq!(done["leaps_used"], json!(1), "{distance_m} m: {done}");
        game
    }

    #[cfg(unix)]
    #[tokio::test(start_paused = true)]
    async fn a_leap_to_a_wreck_rests_in_reach_of_it_and_a_late_release_passes_beside() {
        const CLEAR: &str = r#"{"kind":"clear"}"#;
        for distance_m in [14_000.0, 80_000.0, 360_000.0] {
            for mass_kg in [900_000.0, 1_750_000.0, 2_600_000.0] {
                for order_s in [0.05, 0.11, 0.2, 0.3] {
                    let game = leap_to_a_wreck(CLEAR, distance_m, mass_kg, order_s).await;
                    let case = format!("{distance_m} m, {mass_kg} kg, released in {order_s} s");
                    assert_eq!(game.flown_from.len(), 1, "{case}: flew the rest at sublight speed");
                    assert!(game.closest_m > 950.0, "{case}: came within {:.0} m", game.closest_m);
                }
                let late = leap_to_a_wreck(CLEAR, distance_m, mass_kg, 0.9).await;
                assert!(late.closest_m > 950.0, "came within {:.0} m", late.closest_m);
            }
        }
    }

    #[cfg(unix)]
    #[tokio::test(start_paused = true)]
    async fn a_leap_to_a_wreck_ends_short_unless_the_way_is_known_to_be_clear() {
        let game = leap_to_a_wreck("no-answer", 80_000.0, 1_750_000.0, 0.11).await;
        let from_m: Vec<_> =
            game.flown_from.iter().map(|(_, from)| norm(sub(game.wrecks[0].2, *from))).collect();
        assert!(from_m.len() == 2 && from_m[1] > 3_900.0, "flights began at {from_m:?} m");
    }

    #[tokio::test(start_paused = true)]
    async fn travel_leaps_as_soon_as_the_capacitor_covers_the_distance() {
        let target = [668_000.0, 0.0, 0.0];
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], target, 30.0);
        game.capacitor_mj = 10.0;
        let opts = RunOptions::default();
        let mut ctx = ExecContext::new(0.0, &opts);
        let done = travel_point_multihop(&mut game, target, 1_500.0, false, &mut ctx).await.unwrap();
        assert_eq!(done["leaps_used"], json!(1), "{done}");
        assert!(game.time_s < 150.0, "took {:.0} s", game.time_s);
    }

    #[tokio::test(start_paused = true)]
    async fn travel_refuses_a_point_out_of_reach_before_the_ship_moves() {
        let target = [128.0e9, 0.0, 0.0];
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], target, 0.0);
        let opts = RunOptions::default();
        let mut ctx = ExecContext::new(0.0, &opts);
        let err = travel_point_multihop(&mut game, target, 1_500.0, false, &mut ctx).await.unwrap_err();
        assert!(err.to_string().contains("cast closer first"), "{err}");
        assert_eq!((game.longest_flight_m, game.engaged.len()), (0.0, 0));
    }

    #[tokio::test(start_paused = true)]
    async fn travel_stopped_in_the_middle_of_a_leap_lets_it_go_with_one_stop() {
        let target = [668_000.0, 0.0, 0.0];
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], target, 0.0);
        let file = std::env::temp_dir().join(format!("gmind_leap_stop_{}.json", std::process::id()));
        game.stop_file = Some(file.clone());
        let opts = RunOptions { control_file: Some(file.clone()), ..RunOptions::default() };
        let mut ctx = ExecContext::new(0.0, &opts);
        let err = travel_point_multihop(&mut game, target, 1_500.0, false, &mut ctx).await.unwrap_err();
        let _ = std::fs::remove_file(&file);
        assert!(err.to_string().contains("stopped cleanly"), "{err}");
        assert_eq!((game.stops, game.leaping()), (1, false));
    }

    #[tokio::test(start_paused = true)]
    async fn travel_that_cannot_get_close_fails_instead_of_reporting_success() {
        let target = [668_000.0, 0.0, 0.0];
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], target, 90.0);
        game.held = true;
        let opts = RunOptions::default();
        let mut ctx = ExecContext::new(0.0, &opts);
        let err = travel_point_multihop(&mut game, target, 1_500.0, false, &mut ctx)
            .await
            .unwrap_err();
        assert_eq!(err.to_string(), "travel ended 168.0 km short after 8 legs");
        assert!(game.engaged.is_empty(), "a Leap started off the line");
    }

    #[tokio::test]
    async fn a_flight_waits_for_the_lease_to_be_claimed_again() {
        let mut client = MockClient::new();
        client.push_error(
            "fly_to",
            gmind_client::GameError::new(
                -32001,
                "control_required",
                "Claim writer control before changing this character.",
            ),
        );
        client.push_reply("fly_to", json!({"ok": true}));

        let flight = json!({"ball_id": 0, "x": 1.0, "y": 2.0, "z": 3.0});
        let out = order_flight(&mut client, flight).await.unwrap();
        assert_eq!(out["ok"], json!(true));
        assert_eq!(
            client.history().iter().filter(|c| c.command == "fly_to").count(),
            2
        );
        assert!(!client.history().iter().any(|c| c.command == "stop"));
    }

    #[tokio::test(start_paused = true)]
    async fn a_flight_sets_back_an_axis_that_the_game_left_off_zero() {
        let start = [500_000.0, 0.0, 0.0];
        let target = add(start, [0.0, 0.0, 5_000.0]);
        let mut game = LeapGame::new(start, target, 30.0);
        game.pitch = -0.014;
        let opts = RunOptions::default();
        let mut ctx = ExecContext::new(0.0, &opts);
        travel_point_multihop(&mut game, target, 500.0, false, &mut ctx).await.unwrap();
        assert_eq!((game.refused_flights, game.pitch), (1, 0.0));

        // Somebody who goes on holding a key keeps the ship.
        let mut client = MockClient::new();
        for _ in 0..20 {
            let held = "The game refused it (FlightKeysHeld)";
            client.push_error("fly_to", gmind_client::GameError::new(-32000, "game_error", held));
        }
        let err = order_flight(&mut client, json!({"ball_id": 0})).await.unwrap_err();
        assert!(err.to_string().contains("FlightKeysHeld"), "{err}");
        assert_eq!(client.wait_calls().len(), 4);
    }

    #[test]
    fn detour_reply_json_contract_round_trips() {
        let via: DetourReply =
            serde_json::from_str(r#"{"kind":"leap_via","point":[1.0,2.0,3.0]}"#).unwrap();
        assert_eq!(via, DetourReply::LeapVia { point: [1.0, 2.0, 3.0] });
        let path: DetourReply = serde_json::from_str(
            r#"{"kind":"rock_path","waypoints":[[10.0,0.0,0.0],[20.0,0.0,0.0]]}"#,
        )
        .unwrap();
        assert_eq!(
            path,
            DetourReply::RockPath {
                waypoints: vec![[10.0, 0.0, 0.0], [20.0, 0.0, 0.0]]
            }
        );
    }

    #[cfg(unix)]
    #[test]
    fn detour_hook_enforces_timeout_without_hanging() {
        let mut hook = WaypointDetourHook::parse_spec("sleep 5").unwrap();
        hook.timeout = Duration::from_millis(60);
        let started = Instant::now();
        let err = hook
            .query(&DetourQuery {
                solar_system_id: 1,
                from: [0.0, 0.0, 0.0],
                to: [1_000.0, 0.0, 0.0],
                ship_radius_m: 30.0,
                surroundings: None,
            })
            .unwrap_err();
        assert!(err.to_string().contains("timed out"), "{err:#}");
        assert!(
            started.elapsed() < Duration::from_secs(1),
            "detour hook took {:?} instead of timing out quickly",
            started.elapsed()
        );
    }
}

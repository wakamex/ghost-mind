//! Coordinated two-ship cast (`duo_cast`): close up within carry range, verify readiness (shield
//! down on the passenger and carry weight in the carrier's cast plot), carry the partner to the
//! destination, verify both ships arrived, and cast after at once if the passenger stayed behind.

use crate::exec::ExecContext;
use crate::exec::cast::{NOT_WITHIN_CARRY, SHIELDED, STAYS_BEHIND, execute_cast, hop, surroundings_listed};
use crate::exec::escape::Interrupted;
use crate::exec::flight::{RendezvousOutcome, rendezvous_with_ship};
use crate::exec::laid_cast::{BESIDE_M, LEFT_BEHIND, distance_m, is_called};
use crate::exec::leap::COASTED_MPS;
use crate::exec::pace::up_to;
use crate::exec::route::come_to_rest;
use crate::exec::shield;
use crate::fuel::{FuelHeadroom, check_bingo_fuel_for_cast};
use crate::overlay::SharedCastPolicy;
use crate::resolve::{norm, object_ball_id, parse_vec3, resolve_stargate, sub};
use crate::runner::{RunOptions, on_heap};
use crate::safety::list_ships;
use crate::step::DuoCastRole;
use anyhow::{Context, Result, bail};
use ghost_world::cast::{HOP_MIN_M, parse_cast_quote, parse_cast_status};
use ghost_world::shapes::Vec3;
use gmind_client::GhostClient;
use serde_json::{Value, json};
use std::time::Duration;
use tokio::time::Instant;

/// Default target separation when closing up into carry range (well inside the live carry field).
pub(crate) const DEFAULT_CARRY_GAP_M: f64 = 35.0;
/// Maximum allowed `gap_m` in a `duo_cast` step.
pub(crate) const MAX_CARRY_GAP_M: f64 = 150.0;
/// Default seconds to wait for rendezvous / carry before giving up or casting after.
pub(crate) const DEFAULT_WAIT_S: u64 = 180;
/// Minimum allowed `wait_s` in a `duo_cast` step.
pub(crate) const MIN_WAIT_S: u64 = 10;
/// Seconds to wait for a shield that is already dropping (`!active && max_speed == 0.0`).
const SHIELD_DROP_WAIT_S: u64 = 15;
/// Seconds without the carrier in `list_ships` (and no cast transit under way) before the
/// passenger concludes it was left behind and casts after at once (longer than ~3 s cast transit).
const LEFT_BEHIND_CONFIRM_S: f64 = 6.0;
/// Seconds the carrier waits at the destination for a left-behind partner to cast after.
const CATCHUP_WAIT_S: u64 = 90;
/// Distance drop between polls (m) that indicates the partner is actively closing in.
const PARTNER_CLOSING_DELTA_M: f64 = 15.0;
/// Distance within which the carrier pauses briefly if the passenger is already closing in.
const PARTNER_CLOSING_HOLD_M: f64 = 1_500.0;
/// Grace period (s) the passenger holds station at rest for the carrier to close in before
/// initiating its own rendezvous (prevents both ships leaping toward stale positions at once).
const RIDE_HOLD_FOR_CARRIER_S: f64 = 6.0;
/// Distance jump (m) from the starting anchor that proves a long cast transit occurred.
const CARRY_JUMP_M: f64 = 100_000.0;
/// Per-poll displacement (m) outside close-up flight that proves even a short carry hop (< 100 km) occurred.
const SHORT_CARRY_JUMP_M: f64 = 5_000.0;
/// Distance (m) from an explicit `point` destination beyond which a carry jump is treated as an
/// intermediate leg (midpoint split or `lose_others`) rather than final arrival.
const INTERMEDIATE_POINT_M: f64 = 150_000.0;
/// Polling cadence while waiting for partner rendezvous, shield drop, or carry transit.
/// Keeps wire usage well under the 20 req/s game limit during long waits.
const DUO_POLL: Duration = Duration::from_secs(1);
/// Minimum floor between polls after an early `object_added` wakeup so asteroid-belt bursts do not
/// spin the loop while waiting for a partner to appear.
const EARLY_EVENT_FLOOR: Duration = Duration::from_millis(500);
/// Pause between plot retries when carry weight has not appeared in `cast_plot` yet.
const PAYLOAD_RETRY_WAIT: Duration = Duration::from_secs(3);

/// Parameters for [`execute_duo_cast`].
pub(crate) struct DuoCastParams<'a> {
    pub role: DuoCastRole,
    pub partner: &'a str,
    pub gate_to: Option<&'a str>,
    pub point: Option<Vec3>,
    pub target_id: Option<u64>,
    pub refuel: bool,
    pub gap_m: Option<f64>,
    pub wait_s: Option<u64>,
}

/// Executes `Step::DuoCast` for either the carrier (`Carry`) or the passenger (`Ride`).
pub(crate) async fn execute_duo_cast(
    client: &mut impl GhostClient,
    params: &DuoCastParams<'_>,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    let partner = params.partner.trim();
    if partner.is_empty() {
        bail!("duo_cast requires a non-empty partner name");
    }
    let gap_m = params.gap_m.unwrap_or(DEFAULT_CARRY_GAP_M).clamp(5.0, MAX_CARRY_GAP_M);
    let wait_s = params.wait_s.unwrap_or(DEFAULT_WAIT_S).max(MIN_WAIT_S);

    if let Some((label, dist_m)) =
        already_at_destination(client, params.gate_to, params.point, params.target_id, ctx.options).await?
    {
        let partner_dist = find_partner(client, partner).await.ok().flatten().map(|s| distance_m(&s));
        return Ok(json!({
            "role": params.role,
            "partner": partner,
            "destination": label,
            "already_there": true,
            "distance_m": dist_m.round(),
            "carried": false,
            "cast_after": false,
            "partner_present": partner_dist.is_some(),
            "partner_distance_m": partner_dist.map(f64::round),
            "legs": 0,
        }));
    }

    match params.role {
        DuoCastRole::Carry => execute_carry(client, params, partner, gap_m, wait_s, ctx).await,
        DuoCastRole::Ride => execute_ride(client, params, partner, gap_m, wait_s, ctx).await,
    }
}

async fn execute_carry(
    client: &mut impl GhostClient,
    params: &DuoCastParams<'_>,
    partner: &str,
    gap_m: f64,
    wait_s: u64,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    ensure_shield_down(client, "carry", ctx).await?;
    let ready_m = (gap_m + 20.0).clamp(55.0, BESIDE_M - 10.0);
    let deadline = Instant::now() + Duration::from_secs(wait_s);
    let mut prev_dist: Option<f64> = None;
    let mut last_wait_reason: Option<&'static str> = None;

    loop {
        ctx.look(client, "preparing duo cast").await?;
        let Some(ship) = find_partner(client, partner).await? else {
            if Instant::now() >= deadline {
                bail!("duo_cast (carry) timed out: {partner} not in view within {wait_s}s");
            }
            if last_wait_reason != Some("partner_not_in_view") {
                last_wait_reason = Some("partner_not_in_view");
                ctx.options.log_decision(
                    "duo_cast_waiting",
                    json!({"role": "carry", "partner": partner, "reason": "partner_not_in_view"}),
                );
            }
            let waited_from = Instant::now();
            ctx.watch(client, &["object_added"], up_to(DUO_POLL, ctx.options.poll_interval), "waiting for duo cast partner")
                .await?;
            let floor = up_to(EARLY_EVENT_FLOOR, ctx.options.poll_interval);
            if waited_from.elapsed() < floor {
                ctx.watch(client, &[], floor - waited_from.elapsed(), "pacing duo cast partner check")
                    .await?;
            }
            continue;
        };
        let dist = distance_m(&ship);
        if dist > ready_m {
            let closing = prev_dist.is_some_and(|prev| prev - dist >= PARTNER_CLOSING_DELTA_M);
            prev_dist = Some(dist);
            if closing && dist <= PARTNER_CLOSING_HOLD_M && Instant::now() < deadline {
                if last_wait_reason != Some("partner_closing") {
                    last_wait_reason = Some("partner_closing");
                    ctx.options.log_decision(
                        "duo_cast_waiting",
                        json!({"role": "carry", "partner": partner, "distance_m": dist.round(), "reason": "partner_closing"}),
                    );
                }
                ctx.watch(
                    client,
                    &[],
                    up_to(Duration::from_millis(1500), ctx.options.poll_interval),
                    "waiting for duo cast partner to close up",
                )
                .await?;
                continue;
            }
            if let Some(ball_id) = object_ball_id(&ship) {
                last_wait_reason = None;
                close_up_to_partner(client, &ball_id, gap_m, ready_m, false, ctx).await?;
                prev_dist = None;
                continue;
            }
        }
        prev_dist = None;
        last_wait_reason = None;
        come_to_rest(client, ctx).await?;

        let carry_options = RunOptions { along: vec![partner.to_owned()], ..ctx.options.clone() };
        let cast_res = on_heap(|| {
            execute_cast(
                client,
                params.gate_to,
                params.point,
                params.target_id,
                params.refuel,
                ctx.baseline_hull_damage,
                &carry_options,
            )
        })
        .await;

        match cast_res {
            Ok(cast_val) => {
                let partner_dist = find_partner(client, partner).await.ok().flatten().map(|s| distance_m(&s));
                let summary = json!({
                    "role": "carry",
                    "partner": partner,
                    "carried": cast_val["already_there"] != true,
                    "partner_present": partner_dist.is_some(),
                    "partner_distance_m": partner_dist.map(f64::round),
                    "cast": cast_val,
                });
                ctx.options.log_decision("duo_cast_done", summary.clone());
                return Ok(summary);
            }
            Err(err) if err.is::<Interrupted>() => return Err(err),
            Err(err)
                if (err.to_string().contains(STAYS_BEHIND) || err.to_string().contains(NOT_WITHIN_CARRY))
                    && Instant::now() < deadline =>
            {
                ctx.options.log_decision(
                    "duo_cast_waiting_payload",
                    json!({"partner": partner, "distance_m": dist.round(), "error": err.to_string()}),
                );
                let tighter_m = gap_m.min(25.0);
                if let Some(cur) = find_partner(client, partner).await?
                    && distance_m(&cur) > tighter_m + 5.0
                    && let Some(ball_id) = object_ball_id(&cur)
                {
                    close_up_to_partner(client, &ball_id, tighter_m, tighter_m + 10.0, false, ctx).await?;
                } else {
                    ctx.watch(
                        client,
                        &[],
                        up_to(PAYLOAD_RETRY_WAIT, ctx.options.poll_interval),
                        "waiting for partner to appear in cast payload",
                    )
                    .await?;
                }
            }
            Err(err) if err.to_string().contains(LEFT_BEHIND) => {
                ctx.options.log_decision(
                    "duo_cast_waiting_catchup",
                    json!({"partner": partner, "wait_s": CATCHUP_WAIT_S}),
                );
                if let Some(partner_dist) = wait_for_partner_arrival(client, partner, CATCHUP_WAIT_S, ctx).await? {
                    let summary = json!({
                        "role": "carry",
                        "partner": partner,
                        "carried": false,
                        "partner_caught_up": true,
                        "partner_present": true,
                        "partner_distance_m": partner_dist.round(),
                    });
                    ctx.options.log_decision("duo_cast_done", summary.clone());
                    return Ok(summary);
                }
                return Err(err);
            }
            Err(err) => return Err(err),
        }
    }
}

async fn execute_ride(
    client: &mut impl GhostClient,
    params: &DuoCastParams<'_>,
    partner: &str,
    gap_m: f64,
    wait_s: u64,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    ensure_shield_down(client, "ride", ctx).await?;
    let ready_m = (gap_m + 15.0).clamp(50.0, BESIDE_M - 10.0);
    let mut anchor = ctx.look(client, "starting duo cast as passenger").await?;
    let can_cast = can_self_cast(client, anchor.position).await;
    let mut prev_pos = anchor.position;
    let initial_point_dist = params
        .point
        .zip(anchor.position)
        .map(|(p, from)| norm(sub(p, from)));
    let mut deadline = Instant::now() + Duration::from_secs(wait_s);
    let mut saw_partner = false;
    let mut was_close = false;
    let mut woke_cast_event = false;
    let mut partner_gone_since: Option<Instant> = None;
    let mut partner_far_since: Option<Instant> = None;
    let mut prev_partner_dist: Option<f64> = None;
    let mut last_wait_reason: Option<&'static str> = None;

    let cast_after_reason = loop {
        let snap = ctx.look(client, "waiting for duo cast").await?;
        let moved_from_anchor = anchor
            .position
            .zip(snap.position)
            .is_some_and(|(from, now)| norm(sub(now, from)) >= CARRY_JUMP_M)
            || snap.solar_system_id != anchor.solar_system_id;
        let step_jumped = prev_pos
            .zip(snap.position)
            .is_some_and(|(prev, now)| norm(sub(now, prev)) >= SHORT_CARRY_JUMP_M);
        let at_point = params
            .point
            .zip(snap.position)
            .is_some_and(|(p, now)| norm(sub(p, now)) < HOP_MIN_M);
        let carried_jump = moved_from_anchor || step_jumped || std::mem::take(&mut woke_cast_event);
        prev_pos = snap.position;

        if carried_jump || at_point {
            if params.gate_to.is_some() || params.target_id.is_some() {
                surroundings_listed(client, ctx.options).await;
            }
            let (is_intermediate, remaining_m) = if let Some((p, now)) = params.point.zip(snap.position) {
                let rem = norm(sub(p, now));
                let inter = rem > INTERMEDIATE_POINT_M
                    && initial_point_dist.is_some_and(|init| rem > init * 0.25);
                (inter, Some(rem))
            } else if let Some(g) = params.gate_to {
                let rem = resolve_stargate(client, g).await.ok().map(|gate| gate.distance_m);
                (rem.is_some_and(|d| d > INTERMEDIATE_POINT_M), rem)
            } else if let Some(tid) = params.target_id {
                let rem = client
                    .call("get_direction", json!({"ball_id": tid.to_string()}))
                    .await
                    .ok()
                    .and_then(|d| d["distance"].as_f64());
                (rem.is_some_and(|d| d > INTERMEDIATE_POINT_M), rem)
            } else {
                (false, None)
            };
            if is_intermediate {
                ctx.options.log_decision(
                    "duo_cast_intermediate_leg",
                    json!({
                        "partner": partner,
                        "remaining_m": remaining_m.map(f64::round),
                    }),
                );
                anchor = snap;
                prev_pos = anchor.position;
                deadline = Instant::now() + Duration::from_secs(wait_s);
                was_close = false;
                partner_gone_since = None;
                partner_far_since = None;
                prev_partner_dist = None;
                continue;
            }
            if params.gate_to.is_none() && params.target_id.is_none() {
                surroundings_listed(client, ctx.options).await;
            }
            let partner_dist = wait_for_partner_arrival(client, partner, 4, ctx).await?;
            let (cooldown_s, settle_left_s) = probe_post_carry_cooldown(client, anchor.position, snap.position).await;
            let summary = json!({
                "role": "ride",
                "partner": partner,
                "carried": true,
                "cast_after": false,
                "partner_present": partner_dist.is_some(),
                "partner_distance_m": partner_dist.map(f64::round),
                "post_carry_cooldown_s": cooldown_s,
                "post_carry_settle_left_s": settle_left_s,
            });
            ctx.options.log_decision("duo_cast_done", summary.clone());
            return Ok(summary);
        }

        if let Some(ship) = find_partner(client, partner).await? {
            saw_partner = true;
            partner_gone_since = None;
            let dist = distance_m(&ship);
            if dist <= BESIDE_M {
                was_close = true;
            }
            if can_cast && was_close && dist >= CARRY_JUMP_M {
                // Re-check our own position before assuming we were left behind: a carry landing
                // between ctx.look() and list_ships() moves both ships together.
                let fresh = ctx.look(client, "verifying carry after partner jump").await?;
                let carried_now = anchor
                    .position
                    .zip(fresh.position)
                    .is_some_and(|(from, now)| norm(sub(now, from)) >= CARRY_JUMP_M)
                    || prev_pos
                        .zip(fresh.position)
                        .is_some_and(|(prev, now)| norm(sub(now, prev)) >= SHORT_CARRY_JUMP_M)
                    || fresh.solar_system_id != anchor.solar_system_id;
                if carried_now {
                    continue;
                }
                break "partner cast away without carrying this ship";
            }
            if dist > ready_m {
                if snap.speed > COASTED_MPS {
                    come_to_rest(client, ctx).await?;
                    prev_pos = ctx.look(client, "holding station for duo cast carrier").await?.position;
                    continue;
                }
                let partner_closing = prev_partner_dist.is_some_and(|prev| prev - dist >= PARTNER_CLOSING_DELTA_M);
                prev_partner_dist = Some(dist);
                if partner_closing {
                    partner_far_since = Some(Instant::now());
                    if last_wait_reason != Some("carrier_closing") {
                        last_wait_reason = Some("carrier_closing");
                        ctx.options.log_decision(
                            "duo_cast_waiting",
                            json!({"role": "ride", "partner": partner, "distance_m": dist.round(), "reason": "carrier_closing"}),
                        );
                    }
                } else {
                    let since = *partner_far_since.get_or_insert_with(Instant::now);
                    if since.elapsed() < Duration::from_secs_f64(RIDE_HOLD_FOR_CARRIER_S) {
                        if last_wait_reason != Some("holding_for_carrier") {
                            last_wait_reason = Some("holding_for_carrier");
                            ctx.options.log_decision(
                                "duo_cast_waiting",
                                json!({"role": "ride", "partner": partner, "distance_m": dist.round(), "reason": "holding_for_carrier"}),
                            );
                        }
                    } else if let Some(ball_id) = object_ball_id(&ship) {
                        last_wait_reason = None;
                        let outcome = close_up_to_partner(client, &ball_id, gap_m, ready_m, true, ctx).await?;
                        prev_pos = ctx.look(client, "after duo cast close-up").await?.position;
                        if matches!(outcome, RendezvousOutcome::PartnerClosing(_)) {
                            partner_far_since = Some(Instant::now());
                            prev_partner_dist = None;
                            last_wait_reason = Some("yielded_to_carrier");
                            ctx.options.log_decision(
                                "duo_cast_waiting",
                                json!({"role": "ride", "partner": partner, "reason": "yielded_to_carrier"}),
                            );
                        } else {
                            partner_far_since = None;
                            prev_partner_dist = None;
                        }
                        continue;
                    }
                }
            } else {
                partner_far_since = None;
                prev_partner_dist = Some(dist);
                last_wait_reason = None;
                if snap.speed > COASTED_MPS {
                    come_to_rest(client, ctx).await?;
                    prev_pos = ctx.look(client, "at rest beside duo cast partner").await?.position;
                    continue;
                }
            }
        } else if can_cast && was_close {
            let in_transit = client
                .call("get_cast_status", json!({}))
                .await
                .ok()
                .and_then(|st| parse_cast_status(&st))
                .is_some_and(|st| st.under_way());
            if !in_transit {
                let since = *partner_gone_since.get_or_insert_with(Instant::now);
                if since.elapsed() >= Duration::from_secs_f64(LEFT_BEHIND_CONFIRM_S) {
                    break "partner departed without carrying this ship";
                }
            }
        } else if !can_cast && snap.speed > COASTED_MPS {
            come_to_rest(client, ctx).await?;
            prev_pos = ctx.look(client, "holding still while waiting for carrier").await?.position;
            continue;
        }

        if Instant::now() >= deadline {
            break "timed out waiting for partner cast";
        }
        let watch_events: &[&str] = if saw_partner {
            &["cast_arrived", "jumped"]
        } else {
            &["cast_arrived", "jumped", "object_added"]
        };
        let waited_from = Instant::now();
        let ev = ctx
            .watch(
                client,
                watch_events,
                up_to(DUO_POLL, ctx.options.poll_interval),
                "waiting for duo cast",
            )
            .await?;
        if let Some(ev) = ev {
            if matches!(ev["event"].as_str(), Some("cast_arrived" | "jumped")) {
                woke_cast_event = true;
            } else {
                let floor = up_to(EARLY_EVENT_FLOOR, ctx.options.poll_interval);
                if waited_from.elapsed() < floor {
                    ctx.watch(client, &[], floor - waited_from.elapsed(), "pacing duo cast watch")
                        .await?;
                }
            }
        }
    };

    if !can_cast {
        come_to_rest(client, ctx).await?;
        ctx.options.log_decision(
            "duo_cast_after",
            json!({
                "partner": partner,
                "reason": cast_after_reason,
                "can_cast": false,
                "skipped": true,
            }),
        );
        bail!(
            "duo_cast (ride) {cast_after_reason} after {wait_s}s (ship has no online Cast Vector Controller to cast after)"
        );
    }

    ctx.options.log_decision(
        "duo_cast_after",
        json!({"partner": partner, "reason": cast_after_reason}),
    );
    let solo_options = RunOptions { along: Vec::new(), ..ctx.options.clone() };
    let cast_val = on_heap(|| {
        execute_cast(
            client,
            params.gate_to,
            params.point,
            params.target_id,
            params.refuel,
            ctx.baseline_hull_damage,
            &solo_options,
        )
    })
    .await?;
    let partner_dist = find_partner(client, partner).await.ok().flatten().map(|s| distance_m(&s));
    let summary = json!({
        "role": "ride",
        "partner": partner,
        "carried": false,
        "cast_after": true,
        "reason": cast_after_reason,
        "partner_present": partner_dist.is_some(),
        "partner_distance_m": partner_dist.map(f64::round),
        "cast": cast_val,
    });
    ctx.options.log_decision("duo_cast_done", summary.clone());
    Ok(summary)
}

async fn find_partner(client: &mut impl GhostClient, partner: &str) -> Result<Option<Value>> {
    let listed = list_ships(client).await?;
    let mut matches: Vec<Value> = listed["ships"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|ship| ship["npc"] != true && is_called(ship, partner))
        .cloned()
        .collect();
    matches.sort_by(|a, b| distance_m(a).total_cmp(&distance_m(b)));
    Ok(matches.into_iter().next())
}

/// Ensures the ship's Displacement Shield is down (and waits briefly if it is already dropping).
async fn ensure_shield_down(
    client: &mut impl GhostClient,
    role: &str,
    ctx: &mut ExecContext<'_>,
) -> Result<()> {
    let deadline = Instant::now() + Duration::from_secs(SHIELD_DROP_WAIT_S);
    loop {
        let asks = [("list_abilities", json!({})), ("get_ship_state", json!({}))];
        let mut replies = client.call_batch(&asks).await?.into_iter();
        let abilities = replies.next().context("missing list_abilities")??;
        let ship = replies.next().context("missing get_ship_state")??;
        if shield::is_up(&abilities) {
            bail!("duo_cast ({role}) refused: {SHIELDED}");
        }
        if !shield::has_shield(&abilities) || ship["max_speed"].as_f64() != Some(0.0) {
            return Ok(());
        }
        if Instant::now() >= deadline {
            bail!("duo_cast ({role}) refused: {SHIELDED}");
        }
        ctx.watch(
            client,
            &[],
            up_to(DUO_POLL, ctx.options.poll_interval),
            "waiting for Displacement Shield to finish dropping",
        )
        .await?;
    }
}

async fn close_up_to_partner(
    client: &mut impl GhostClient,
    ball_id: &str,
    gap_m: f64,
    ready_m: f64,
    yield_if_partner_closing: bool,
    ctx: &mut ExecContext<'_>,
) -> Result<RendezvousOutcome> {
    let outcome = rendezvous_with_ship(
        client,
        ball_id,
        gap_m,
        ready_m,
        yield_if_partner_closing,
        ctx.baseline_hull_damage,
        ctx.options,
    )
    .await?;
    come_to_rest(client, ctx).await?;
    Ok(outcome)
}

async fn already_at_destination(
    client: &mut impl GhostClient,
    gate_to: Option<&str>,
    point: Option<Vec3>,
    target_id: Option<u64>,
    options: &RunOptions,
) -> Result<Option<(String, f64)>> {
    if let Some(p) = point {
        let ship = client.call("get_ship_state", json!({})).await?;
        let here = parse_vec3(&ship["position"]).context("ship position unavailable")?;
        let sys = ship["solar_system_id"].as_u64().unwrap_or(0);
        options.check_destination(sys, p)?;
        let dist = norm(sub(p, here));
        if dist < HOP_MIN_M {
            return Ok(Some(("point".to_owned(), dist)));
        }
    } else if let Some(g) = gate_to {
        let gate = resolve_stargate(client, g).await?;
        if gate.distance_m < HOP_MIN_M {
            return Ok(Some((format!("gate_to:{g}"), gate.distance_m)));
        }
    } else if target_id.is_none() {
        bail!("duo_cast requires gate_to, point, or target_id");
    }
    Ok(None)
}

async fn wait_for_partner_arrival(
    client: &mut impl GhostClient,
    partner: &str,
    wait_s: u64,
    ctx: &mut ExecContext<'_>,
) -> Result<Option<f64>> {
    let deadline = Instant::now() + Duration::from_secs(wait_s);
    loop {
        if let Some(ship) = find_partner(client, partner).await? {
            return Ok(Some(distance_m(&ship)));
        }
        if Instant::now() >= deadline {
            return Ok(None);
        }
        let waited_from = Instant::now();
        ctx.watch(
            client,
            &["object_added"],
            up_to(DUO_POLL, ctx.options.poll_interval),
            "waiting for duo cast partner arrival",
        )
        .await?;
        let floor = up_to(EARLY_EVENT_FLOOR, ctx.options.poll_interval);
        if waited_from.elapsed() < floor {
            ctx.watch(client, &[], floor - waited_from.elapsed(), "pacing duo cast arrival check")
                .await?;
        }
    }
}

/// Checks whether this ship can execute a solo in-system cast (has an online Cast Vector Controller).
async fn can_self_cast(client: &mut impl GhostClient, here: Option<Vec3>) -> bool {
    let Some(pos) = here else { return true };
    let target = [pos[0] + 50_000.0, pos[1], pos[2]];
    match client.call("get_cast_quote", hop(pos, target)).await {
        Ok(_) => true,
        Err(err) => {
            let low = format!("{err:#}").to_ascii_lowercase();
            !(low.contains("cast vector controller") || low.contains("refusenocastingvector"))
        }
    }
}

/// Probes `get_cast_quote` after being carried to record whether the carried ship received a cast
/// cooldown or emitter settle timer.
async fn probe_post_carry_cooldown(
    client: &mut impl GhostClient,
    origin: Option<Vec3>,
    now: Option<Vec3>,
) -> (Option<f64>, Option<f64>) {
    let Some(here) = now else { return (None, None) };
    let target = origin.filter(|from| norm(sub(*from, here)) >= HOP_MIN_M).unwrap_or([
        here[0] + 50_000.0,
        here[1],
        here[2],
    ]);
    let Ok(reply) = client.call("get_cast_quote", hop(here, target)).await else {
        return (None, None);
    };
    let Some(quote) = parse_cast_quote(&reply) else {
        return (None, None);
    };
    (Some(quote.cooldown_s), Some(quote.settle_left_s))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exec::leap_game::{LeapGame, Shield};
    use crate::lint::{LintOptions, Severity, lint_mission};
    use crate::mission::parse_mission_doc_str;
    use crate::runner::run_steps;
    use crate::step::parse_mission_str;
    use ghost_world::shapes::add;

    #[tokio::test(start_paused = true)]
    async fn duo_cast_carry_closes_up_waits_for_payload_and_carries_partner() {
        const HERE: Vec3 = [500_000.0, 0.0, 0.0];
        const DEST: Vec3 = [500_000.0, 0.0, 5.0e10];
        let mut game = LeapGame::new(HERE, DEST, 0.0);
        game.tribe = Some(vec!["Partner"]);
        game.players = vec![("Partner", add(HERE, [800.0, 0.0, 0.0]), [0.0; 3])];
        game.weighs_after_s = 2.0;

        let step = json!([{"do": "duo_cast", "role": "carry", "partner": "Partner", "point": DEST}]).to_string();
        let report = run_steps(&mut game, &parse_mission_str(&step).unwrap(), &RunOptions::default())
            .await
            .unwrap();
        let detail = &report.steps[0].detail;
        assert_eq!(detail["role"], "carry");
        assert_eq!(detail["carried"], true, "{detail}");
        assert_eq!(detail["partner_present"], true);
        assert_eq!(game.casts.len(), 1);
        assert_eq!(game.carried, vec!["Partner"]);
    }

    #[tokio::test(start_paused = true)]
    async fn duo_cast_carry_waits_for_partner_catchup_when_left_behind() {
        const HERE: Vec3 = [500_000.0, 0.0, 0.0];
        const DEST: Vec3 = [500_000.0, 0.0, 5.0e10];
        let mut game = LeapGame::new(HERE, DEST, 0.0);
        game.tribe = Some(vec!["Partner"]);
        game.players = vec![("Partner", add(HERE, [30.0, 0.0, 0.0]), [0.0; 3])];
        // Partner drifts out during cast formation so it stays behind, then casts after at t=60 s.
        game.later = vec![
            (20.0, |game| game.players[0].1[1] += 1_000.0),
            (60.0, |game| {
                game.players[0].1 = add(game.position, [4_000.0, 0.0, 0.0]);
            }),
        ];

        let step = json!([{"do": "duo_cast", "role": "carry", "partner": "Partner", "point": DEST}]).to_string();
        let report = run_steps(&mut game, &parse_mission_str(&step).unwrap(), &RunOptions::default())
            .await
            .unwrap();
        let detail = &report.steps[0].detail;
        assert_eq!(detail["role"], "carry");
        assert_eq!(detail["carried"], false);
        assert_eq!(detail["partner_caught_up"], true);
        assert_eq!(detail["partner_present"], true);
        assert_eq!(game.casts.len(), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn duo_cast_ride_checks_shield_closes_up_rides_along_and_casts_after_if_left_behind() {
        const HERE: Vec3 = [500_000.0, 0.0, 0.0];
        const DEST: Vec3 = [500_000.0, 0.0, 5.0e10];
        let step_json = json!([{"do": "duo_cast", "role": "ride", "partner": "Carrier", "point": DEST}]).to_string();
        let steps = parse_mission_str(&step_json).unwrap();

        // 1. Shield up on passenger is refused fast before closing up.
        let mut shielded = LeapGame::new(HERE, DEST, 0.0);
        shielded.shield = Some(Shield::up());
        shielded.players = vec![("Carrier", add(HERE, [500.0, 0.0, 0.0]), [0.0; 3])];
        let err = run_steps(&mut shielded, &steps, &RunOptions::default()).await.unwrap_err();
        assert!(err.to_string().contains("held_still"), "{err:#}");
        assert_eq!(shielded.flown_from.len(), 0);

        // 2. Shield down: closes up to Carrier and rides along when Carrier casts both to DEST.
        let mut carried = LeapGame::new(HERE, DEST, 0.0);
        carried.shield = Some(Shield::down());
        carried.tribe = Some(vec!["Carrier"]);
        carried.players = vec![("Carrier", add(HERE, [1_200.0, 0.0, 0.0]), [0.0; 3])];
        carried.later = vec![(50.0, |game| {
            game.position = DEST;
            game.players[0].1 = add(DEST, [35.0, 0.0, 0.0]);
            game.landed_s = game.time_s;
        })];
        let report = run_steps(&mut carried, &steps, &RunOptions::default()).await.unwrap();
        let detail = &report.steps[0].detail;
        assert_eq!(detail["role"], "ride");
        assert_eq!(detail["carried"], true, "{detail}");
        assert_eq!(detail["cast_after"], false);
        assert_eq!(detail["partner_present"], true);
        assert!(detail["post_carry_cooldown_s"].is_number(), "{detail}");
        assert_eq!(carried.casts.len(), 0, "carried ship should not burn a solo cast");

        // 3. Left behind when Carrier disappears from list_ships -> casts after at once.
        let mut left = LeapGame::new(HERE, DEST, 0.0);
        left.shield = Some(Shield::down());
        left.tribe = Some(vec!["Carrier"]);
        left.players = vec![("Carrier", add(HERE, [30.0, 0.0, 0.0]), [0.0; 3])];
        left.later = vec![(4.0, |game| game.players.clear())];
        let report = run_steps(&mut left, &steps, &RunOptions::default()).await.unwrap();
        let detail = &report.steps[0].detail;
        assert_eq!(detail["role"], "ride");
        assert_eq!(detail["carried"], false);
        assert_eq!(detail["cast_after"], true);
        assert_eq!(left.casts.len(), 1, "left-behind passenger must cast after at once");
    }

    #[test]
    fn duo_cast_json_round_trips_and_passes_strict_lint() {
        let src = r#"{
            "name": "Duo Hop",
            "steps": [
                {"do": "duo_cast", "role": "carry", "partner": "Wingman", "point": [100000.0, 0.0, 0.0], "refuel": true, "gap_m": 30.0, "wait_s": 120},
                {"do": "duo_cast", "role": "ride", "partner": "Lead", "gate_to": "SYS-B"}
            ]
        }"#;
        let doc = parse_mission_doc_str(src).unwrap();
        let report = lint_mission(&doc, LintOptions { strict: true });
        assert!(
            report.diagnostics.iter().all(|d| d.severity != Severity::Error),
            "{:?}",
            report.diagnostics
        );
        let round = parse_mission_doc_str(&serde_json::to_string(&doc).unwrap()).unwrap();
        assert_eq!(doc.steps, round.steps);
    }

    #[tokio::test(start_paused = true)]
    async fn duo_cast_ride_handles_two_leg_midpoint_short_hop_and_unclosed_blip() {
        const HERE: Vec3 = [500_000.0, 0.0, 0.0];
        const MID: Vec3 = [500_000.0, 0.0, 2.5e10];
        const DEST: Vec3 = [500_000.0, 0.0, 5.0e10];

        // 1. Two-leg carry (midpoint at t=4s, final DEST at t=14s): passenger stays in ride loop across MID.
        let step_json = json!([{"do": "duo_cast", "role": "ride", "partner": "Carrier", "point": DEST}]).to_string();
        let steps = parse_mission_str(&step_json).unwrap();
        let mut two_leg = LeapGame::new(HERE, DEST, 0.0);
        two_leg.tribe = Some(vec!["Carrier"]);
        two_leg.players = vec![("Carrier", add(HERE, [30.0, 0.0, 0.0]), [0.0; 3])];
        two_leg.later = vec![
            (4.0, |game| {
                game.position = MID;
                game.players[0].1 = add(MID, [30.0, 0.0, 0.0]);
                game.landed_s = game.time_s;
            }),
            (14.0, |game| {
                game.position = DEST;
                game.players[0].1 = add(DEST, [30.0, 0.0, 0.0]);
                game.landed_s = game.time_s;
            }),
        ];
        let report = run_steps(&mut two_leg, &steps, &RunOptions::default()).await.unwrap();
        let detail = &report.steps[0].detail;
        assert_eq!(detail["carried"], true, "{detail}");
        assert!(norm(sub(two_leg.position, DEST)) < 1_000.0, "must wait through midpoint until DEST");
        assert_eq!(two_leg.casts.len(), 0);

        // 2. Short carry hop (40 km < 100 km): detected by SHORT_CARRY_JUMP_M without waiting for wait_s.
        const SHORT_DEST: Vec3 = [500_000.0, 40_000.0, 0.0];
        let short_json =
            json!([{"do": "duo_cast", "role": "ride", "partner": "Carrier", "point": SHORT_DEST}]).to_string();
        let short_steps = parse_mission_str(&short_json).unwrap();
        let mut short_hop = LeapGame::new(HERE, SHORT_DEST, 0.0);
        short_hop.tribe = Some(vec!["Carrier"]);
        short_hop.players = vec![("Carrier", add(HERE, [30.0, 0.0, 0.0]), [0.0; 3])];
        short_hop.later = vec![(4.0, |game| {
            game.position = add(SHORT_DEST, [2_500.0, 0.0, 0.0]);
            game.players[0].1 = add(SHORT_DEST, [2_530.0, 0.0, 0.0]);
            game.landed_s = game.time_s;
        })];
        let report = run_steps(&mut short_hop, &short_steps, &RunOptions::default()).await.unwrap();
        let detail = &report.steps[0].detail;
        assert_eq!(detail["carried"], true, "{detail}");
        assert_eq!(short_hop.casts.len(), 0);

        // 3. Unshielded ship with max_speed == 0.0 does not stall 15 s in ensure_shield_down.
        let mut unshielded = gmind_client::MockClient::new();
        unshielded.set_default("list_abilities", json!({"modules": []}));
        unshielded.set_default("get_ship_state", json!({"max_speed": 0.0}));
        let opts = RunOptions::default();
        let mut ctx = ExecContext::new(0.0, &opts);
        let started = Instant::now();
        ensure_shield_down(&mut unshielded, "ride", &mut ctx).await.unwrap();
        assert!(started.elapsed() < Duration::from_secs(1), "unshielded ship must not stall");
    }

    #[tokio::test(start_paused = true)]
    async fn duo_cast_ride_holds_station_while_carrier_closes_in() {
        const HERE: Vec3 = [500_000.0, 0.0, 0.0];
        const DEST: Vec3 = [500_000.0, 0.0, 5.0e10];
        let step_json =
            json!([{"do": "duo_cast", "role": "ride", "partner": "Carrier", "point": DEST}]).to_string();
        let steps = parse_mission_str(&step_json).unwrap();

        let mut game = LeapGame::new(HERE, DEST, 0.0);
        game.shield = Some(Shield::down());
        game.tribe = Some(vec!["Carrier"]);
        // Carrier starts 2 km away and flies in steadily at 150 m/s until arriving at t=14s, then casts both at t=18s.
        game.players = vec![("Carrier", add(HERE, [2_000.0, 0.0, 0.0]), [-150.0, 0.0, 0.0])];
        game.later = vec![
            (13.0, |game| {
                game.players[0].1 = add(game.position, [30.0, 0.0, 0.0]);
                game.players[0].2 = [0.0; 3];
            }),
            (18.0, |game| {
                game.position = DEST;
                game.players[0].1 = add(DEST, [30.0, 0.0, 0.0]);
                game.landed_s = game.time_s;
            }),
        ];

        let report = run_steps(&mut game, &steps, &RunOptions::default()).await.unwrap();
        let detail = &report.steps[0].detail;
        assert_eq!(detail["carried"], true, "{detail}");
        assert_eq!(game.flown_from.len(), 0, "rider must not fly toward a closing carrier");
        assert_eq!(game.engaged.len(), 0, "rider must not Leap while carrier closes in");
    }

    #[tokio::test(start_paused = true)]
    async fn duo_cast_carry_tracks_and_hugs_moving_partner() {
        const HERE: Vec3 = [500_000.0, 0.0, 0.0];
        const DEST: Vec3 = [500_000.0, 0.0, 5.0e10];
        let step_json =
            json!([{"do": "duo_cast", "role": "carry", "partner": "Partner", "point": DEST}]).to_string();
        let steps = parse_mission_str(&step_json).unwrap();

        let mut game = LeapGame::new(HERE, DEST, 0.0);
        game.tribe = Some(vec!["Partner"]);
        // Partner drifts laterally at 18 m/s for 20 s from 1.2 km out, then settles at rest to be carried.
        game.players = vec![("Partner", add(HERE, [1_200.0, 200.0, 0.0]), [0.0, 18.0, 0.0])];
        game.later = vec![(20.0, |game| {
            game.players[0].2 = [0.0; 3];
        })];

        let report = run_steps(&mut game, &steps, &RunOptions::default()).await.unwrap();
        let detail = &report.steps[0].detail;
        assert_eq!(detail["role"], "carry");
        assert_eq!(detail["carried"], true, "{detail}");
        assert_eq!(game.carried, vec!["Partner"]);
        assert_eq!(game.casts.len(), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn duo_cast_ride_without_cast_drive_holds_still_and_times_out_without_casting() {
        const HERE: Vec3 = [500_000.0, 0.0, 0.0];
        const DEST: Vec3 = [500_000.0, 0.0, 5.0e10];
        let step_json =
            json!([{"do": "duo_cast", "role": "ride", "partner": "Carrier", "point": DEST, "wait_s": 12}])
                .to_string();
        let steps = parse_mission_str(&step_json).unwrap();

        let mut game = LeapGame::new(HERE, DEST, 0.0);
        game.no_cast_drive = true;
        game.tribe = Some(vec!["Carrier"]);
        // Carrier starts beside us, then leaves at t=4s; without a Cast Vector Controller the
        // rider must hold still until wait_s=12s rather than breaking early to cast after.
        game.players = vec![("Carrier", add(HERE, [30.0, 0.0, 0.0]), [0.0; 3])];
        game.later = vec![(4.0, |game| game.players.clear())];

        let started = Instant::now();
        let err = run_steps(&mut game, &steps, &RunOptions::default()).await.unwrap_err();
        assert!(started.elapsed() >= Duration::from_secs(12), "must wait full wait_s before timing out: {err:#}");
        assert!(err.to_string().contains("timed out"), "{err:#}");
        assert!(err.to_string().contains("Cast Vector Controller"), "{err:#}");
        assert_eq!(game.plots.len(), 0, "must never attempt cast_plot without a Cast Vector Controller");
        assert_eq!(game.casts.len(), 0, "must never attempt cast_commit without a Cast Vector Controller");
    }

    #[tokio::test(start_paused = true)]
    async fn duo_cast_ride_gate_to_stays_through_cold_space_dogleg() {
        const HERE: Vec3 = [6.0e10, 0.0, 0.0];
        const COLD: Vec3 = [6.0e10, 1.5e11, 0.0];
        const GATE: Vec3 = [-6.0e10, 0.0, 0.0];
        let gate_land: Vec3 = add(GATE, [20_000.0, 0.0, 0.0]);
        let step_json =
            json!([{"do": "duo_cast", "role": "ride", "partner": "Carrier", "gate_to": "SYS-B"}]).to_string();
        let steps = parse_mission_str(&step_json).unwrap();

        let mut game = LeapGame::new(HERE, gate_land, 0.0);
        game.gate = Some((GATE, 18_200.0));
        game.tribe = Some(vec!["Carrier"]);
        game.players = vec![("Carrier", add(HERE, [30.0, 0.0, 0.0]), [0.0; 3])];
        // Leg 1 at t=4s: carrier doglegs both ships to cold space (far from GATE).
        // Leg 2 at t=14s: carrier casts both ships to gate_land (20 km from gate centre, outside 18.2 km radius).
        game.later = vec![
            (4.0, |game| {
                game.position = COLD;
                game.players[0].1 = add(COLD, [30.0, 0.0, 0.0]);
                game.landed_s = game.time_s;
            }),
            (14.0, |game| {
                let land = add(GATE, [20_000.0, 0.0, 0.0]);
                game.position = land;
                game.players[0].1 = add(land, [30.0, 0.0, 0.0]);
                game.landed_s = game.time_s;
            }),
        ];
        let report = run_steps(&mut game, &steps, &RunOptions::default()).await.unwrap();
        let detail = &report.steps[0].detail;
        assert_eq!(detail["carried"], true, "{detail}");
        assert!(
            norm(sub(game.position, gate_land)) < 1_000.0,
            "rider must wait through cold-space dogleg until landing at GATE, ended at {:?}",
            game.position
        );
        assert_eq!(game.casts.len(), 0);
    }

    fn intent(ship: &str, depart_at_ms: u64, mass_t: f64, solo_cast_kg: f64, total_fuel_kg: f64, bingo_floor_kg: f64) -> CastIntent {
        CastIntent {
            ship: ship.to_owned(),
            solar_system_id: 30001,
            next_system_id: 30002,
            depart_at_ms,
            mass_t,
            solo_cast_kg,
            headroom: FuelHeadroom {
                bay_fuel_kg: total_fuel_kg,
                cargo_dfuel_kg: 0.0,
                producible_dfuel_kg: 0.0,
                total_fuel_kg,
                return_casts: 1,
                per_cast_kg: solo_cast_kg,
                trip_home_kg: bingo_floor_kg * 0.5,
                escape_reserve_kg: bingo_floor_kg * 0.5,
                bingo_floor_kg,
                ..FuelHeadroom::default()
            },
            in_combat_or_escape: false,
            cloaked: false,
            shielded: false,
            aborted: false,
        }
    }

    #[test]
    fn shared_cast_enforces_economic_gate_bingo_rotation_and_rider_fallback() {
        let mut policy = SharedCastPolicy {
            enabled: true,
            departure_window_s: 60,
            max_wait_s: 90,
            min_fuel_saved_kg: 50.0,
            max_detour_hops: 0,
        };

        // 1. Economic gate: carrier carries 2 ships (combined 400 t -> carrier_cast_kg = 200 kg vs 220 kg solo sum = 20 kg saved < 50 kg).
        let a_low_save = intent("Alpha", 10_000, 200.0, 100.0, 1_000.0, 300.0);
        let b_low_save = intent("Beta", 20_000, 200.0, 120.0, 1_000.0, 300.0);
        assert!(plan_shared_cast(&[a_low_save.clone(), b_low_save.clone()], &policy, "next").is_none());

        // With higher solo cost on Beta (200 kg -> 300 kg solo sum vs 200 kg carrier = 100 kg saved >= 50 kg), plan forms.
        let mut b_good = b_low_save;
        b_good.solo_cast_kg = 200.0;
        let plan = plan_shared_cast(&[a_low_save.clone(), b_good.clone()], &policy, "next").unwrap();
        assert_eq!(plan.carrier, "Alpha");
        assert_eq!(plan.riders, vec!["Beta".to_owned()]);
        assert!(plan.estimated_fuel_saved_kg >= 50.0);

        // 2. Combined-mass carrier bingo-fuel refusal: Alpha passes solo (450 - 100 = 350 >= 300),
        //    but fails combined-mass cast (450 - 200 = 250 < 300), so Beta must not pick Alpha and
        //    when Beta is shielded, no carrier is eligible.
        let mut a_tight = a_low_save;
        a_tight.headroom.total_fuel_kg = 450.0;
        a_tight.headroom.bay_fuel_kg = 450.0;
        let mut b_shielded = b_good.clone();
        b_shielded.shielded = true;
        assert!(plan_shared_cast(&[a_tight, b_shielded], &policy, "next").is_none());

        // 3. 2-hop carrier rotation: Hop 1 picks Alpha (higher fuel margin: 1200 vs 900);
        //    after deducting hop 1 carrier fuel (400 kg) from Alpha (now 800 vs 900), Hop 2 rotates to Beta.
        let mut hop1_a = intent("Alpha", 10_000, 200.0, 150.0, 1_200.0, 300.0);
        let hop1_b = intent("Beta", 25_000, 200.0, 220.0, 900.0, 300.0);
        let p1 = plan_shared_cast(&[hop1_a.clone(), hop1_b.clone()], &policy, "hop1").unwrap();
        assert_eq!(p1.carrier, "Alpha");
        hop1_a.headroom.total_fuel_kg -= p1.carrier_cast_kg;
        hop1_a.headroom.bay_fuel_kg = hop1_a.headroom.total_fuel_kg;
        // On hop 2 both have same efficiency (100 kg solo each on 200 t + 100 t rider = 150 kg vs 220 kg).
        let hop2_a = intent("Alpha", 80_000, 100.0, 110.0, hop1_a.headroom.total_fuel_kg, 300.0);
        let hop2_b = intent("Beta", 90_000, 200.0, 110.0, hop1_b.headroom.total_fuel_kg, 300.0);
        let p2 = plan_shared_cast(&[hop2_a, hop2_b], &policy, "hop2").unwrap();
        assert_eq!(p2.carrier, "Beta");

        // 4. Rider solo fallback on carrier abort, combat/escape, or max_wait_s timeout.
        let mut carrier = intent("Alpha", 10_000, 200.0, 100.0, 1_000.0, 300.0);
        assert_eq!(
            resolve_rider_action(Some(&carrier), 30, &policy),
            RiderAction::RideWith { carrier: "Alpha".to_owned() }
        );
        assert!(matches!(
            resolve_rider_action(Some(&carrier), 90, &policy),
            RiderAction::SoloFallback { .. }
        ));
        carrier.aborted = true;
        assert!(matches!(
            resolve_rider_action(Some(&carrier), 10, &policy),
            RiderAction::SoloFallback { .. }
        ));
        carrier.aborted = false;
        carrier.in_combat_or_escape = true;
        assert!(matches!(
            resolve_rider_action(Some(&carrier), 10, &policy),
            RiderAction::SoloFallback { .. }
        ));
        policy.enabled = false;
        assert!(plan_shared_cast(&[b_good], &policy, "next").is_none());
    }
}

/// Short-lived rendezvous/intent message exchanged via `gmind-comms` for N-ship shared casting.
#[derive(Debug, Clone, PartialEq)]
pub struct CastIntent {
    pub ship: String,
    pub solar_system_id: u64,
    pub next_system_id: u64,
    pub depart_at_ms: u64,
    pub mass_t: f64,
    pub solo_cast_kg: f64,
    pub headroom: FuelHeadroom,
    pub in_combat_or_escape: bool,
    pub cloaked: bool,
    pub shielded: bool,
    pub aborted: bool,
}

/// Planned N-ship shared cast for one hop.
#[derive(Debug, Clone, PartialEq)]
pub struct SharedCastPlan {
    pub carrier: String,
    pub riders: Vec<String>,
    pub combined_mass_t: f64,
    pub carrier_cast_kg: f64,
    pub estimated_fuel_saved_kg: f64,
    pub wait_s: u64,
}

/// Action for a rider waiting on a planned shared cast.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RiderAction {
    RideWith { carrier: String },
    SoloFallback { reason: String },
}

/// Plans an opportunistic N-ship shared cast for friendly ships in the same system heading to the
/// same next hop (`max_detour_hops == 0`) within `policy.departure_window_s`.
///
/// Enforces combined-mass bingo-fuel safety (`check_bingo_fuel_for_cast`) on the carrier, skips
/// any ship that is in combat/escape, cloaked, shielded, or aborted, requires
/// `estimated_fuel_saved_kg >= policy.min_fuel_saved_kg`, and selects the eligible carrier with
/// the highest post-cast fuel margin (naturally rotating carriers across multi-hop chains).
pub fn plan_shared_cast(
    intents: &[CastIntent],
    policy: &SharedCastPolicy,
    destination_label: &str,
) -> Option<SharedCastPlan> {
    if !policy.enabled || intents.len() < 2 {
        return None;
    }
    let eligible: Vec<&CastIntent> = intents
        .iter()
        .filter(|i| !i.aborted && !i.in_combat_or_escape && !i.cloaked && !i.shielded)
        .collect();
    if eligible.len() < 2 {
        return None;
    }
    let sys = eligible[0].solar_system_id;
    let next = eligible[0].next_system_id;
    if eligible.iter().any(|i| i.solar_system_id != sys || i.next_system_id != next) {
        return None;
    }
    let min_depart = eligible.iter().map(|i| i.depart_at_ms).min()?;
    let max_depart = eligible.iter().map(|i| i.depart_at_ms).max()?;
    let spread_s = (max_depart.saturating_sub(min_depart)).div_ceil(1000);
    if spread_s > policy.departure_window_s || spread_s > policy.max_wait_s {
        return None;
    }

    let combined_mass_t: f64 = eligible.iter().map(|i| i.mass_t.max(1.0)).sum();
    let solo_sum_kg: f64 = eligible.iter().map(|i| i.solo_cast_kg.max(0.0)).sum();

    let mut best: Option<(f64, SharedCastPlan)> = None;
    for carrier in &eligible {
        let carrier_cast_kg =
            carrier.solo_cast_kg.max(0.0) * (combined_mass_t / carrier.mass_t.max(1.0));
        if check_bingo_fuel_for_cast(&carrier.headroom, carrier_cast_kg, destination_label).is_err() {
            continue;
        }
        let saved_kg = solo_sum_kg - carrier_cast_kg;
        if saved_kg < policy.min_fuel_saved_kg {
            continue;
        }
        let margin_kg =
            carrier.headroom.total_fuel_kg - carrier_cast_kg - carrier.headroom.bingo_floor_kg;
        let riders: Vec<String> = eligible
            .iter()
            .filter(|i| i.ship != carrier.ship)
            .map(|i| i.ship.clone())
            .collect();
        let plan = SharedCastPlan {
            carrier: carrier.ship.clone(),
            riders,
            combined_mass_t,
            carrier_cast_kg,
            estimated_fuel_saved_kg: saved_kg,
            wait_s: spread_s,
        };
        if best.as_ref().is_none_or(|(bm, _)| margin_kg > *bm) {
            best = Some((margin_kg, plan));
        }
    }
    best.map(|(_, plan)| plan)
}

/// Hard anti-stall fallback for riders waiting on a shared cast: immediately falls back to solo
/// cast if `waited_s >= policy.max_wait_s` or the carrier aborts, flees/fights, cloaks, or shields.
pub fn resolve_rider_action(
    carrier_intent: Option<&CastIntent>,
    waited_s: u64,
    policy: &SharedCastPolicy,
) -> RiderAction {
    if waited_s >= policy.max_wait_s {
        return RiderAction::SoloFallback {
            reason: format!("rendezvous wait reached max_wait_s ({} s)", policy.max_wait_s),
        };
    }
    let Some(carrier) = carrier_intent else {
        return RiderAction::SoloFallback { reason: "carrier intent missing".to_owned() };
    };
    if carrier.aborted {
        return RiderAction::SoloFallback { reason: "carrier aborted shared cast".to_owned() };
    }
    if carrier.in_combat_or_escape {
        return RiderAction::SoloFallback { reason: "carrier entered combat or escape".to_owned() };
    }
    if carrier.cloaked || carrier.shielded {
        return RiderAction::SoloFallback { reason: "carrier cloaked or raised shield".to_owned() };
    }
    RiderAction::RideWith { carrier: carrier.ship.clone() }
}

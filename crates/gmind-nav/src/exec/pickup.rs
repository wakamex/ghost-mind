//! Takes loose pieces aboard, such as the ore that a cut breaks off.
//!
//! The game reels in one piece at a time, which takes 4 to 20 s whatever its size. A `take` in between ends the
//! reel before it, and that piece stays outside. No event tells that a piece has come aboard: it is gone from
//! space then, but also when it has joined another one or somebody else has taken it. So only the hold tells.

use crate::exec::ExecContext;
use crate::exec::dock::{is_full_hold_error, see_emptied};
use crate::exec::flight::{break_cloak, ensure_uncloaked, is_cloak_refusal};
use crate::exec::nav::{NoWay, check_here};
use crate::exec::pace::{Patience, up_to};
use crate::resolve::{ball_id_json_value, count_cargo_qty};
use anyhow::Result;
use ghost_world::shapes::parse_id_string;
use gmind_client::{GhostClient, MAX_BATCH_CALLS};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::time::Duration;

/// `take` reaches 2.5 km.
const REACH_M: f64 = 2_400.0;
/// Time between looks at a piece on its way, and how many there are at most, which is some 30 s.
const REEL_LOOK: Duration = Duration::from_millis(500);
const REEL_LOOKS: usize = 50;
/// How long to keep checking `list_cargo` after `get_direction` reports the piece gone from space:
/// the server removes the loose ball from space ~25-750 ms before the inventory update arrives.
const CARGO_SETTLE_LOOK: Duration = Duration::from_millis(250);
const CARGO_SETTLE_LOOKS: usize = 6;

/// What came aboard of one piece, and why not all of it did.
#[derive(Debug, PartialEq)]
pub struct Reeled {
    pub units: f64,
    pub left: Option<String>,
}

/// Takes one piece in reach aboard, and waits until it is in.
pub async fn reel_in(
    client: &mut impl GhostClient,
    ball_id: &str,
    type_name: &str,
    ctx: &mut ExecContext<'_>,
) -> Result<Reeled> {
    ensure_uncloaked(client, ctx, "taking loose item").await?;
    let before = count_cargo_qty(client, type_name).await?;
    // Forgets the boxes that came before.
    client.wait_event(&[], Duration::ZERO).await?;
    let take_started = tokio::time::Instant::now();
    if let Err(err) = client.call("take", json!({"ball_id": ball_id})).await {
        let err_text = format!("{err:#}");
        let within = take_started.elapsed().min(Duration::from_secs(12));
        if is_cloak_refusal(client, Some(&err_text), within).is_some() {
            if break_cloak(client, ctx, "take refused while cloaked").await? {
                let retry_started = tokio::time::Instant::now();
                if let Err(retry_err) = client.call("take", json!({"ball_id": ball_id})).await {
                    let retry_text = format!("{retry_err:#}");
                    let retry_within = retry_started.elapsed().min(Duration::from_secs(12));
                    if is_cloak_refusal(client, Some(&retry_text), retry_within).is_some() {
                        return Err(retry_err);
                    }
                    return Ok(Reeled { units: 0.0, left: Some(retry_text) });
                }
            } else {
                return Err(err);
            }
        } else {
            return Ok(Reeled { units: 0.0, left: Some(err_text) });
        }
    }
    let look = up_to(REEL_LOOK, ctx.options.poll_interval);
    let mut patience = Patience::new(REEL_LOOKS, look);
    let settle_look = up_to(CARGO_SETTLE_LOOK, ctx.options.poll_interval);
    let mut gone_since: Option<Patience> = None;
    loop {
        let step = if gone_since.is_some() { settle_look } else { look };
        let news = ctx.watch(client, &["prompt_opened"], step, "reeling in a piece").await?.unwrap_or_default();
        let text = |field: &str| news["payload"][field].as_str().unwrap_or("");
        let full = Some(text("prompt_id")).filter(|id| is_full_hold_error(id));
        // The hold after the piece: one that is gone has come aboard by then, or arrives in
        // `list_cargo` a few hundred milliseconds later.
        let is_gone = if gone_since.is_some() {
            true
        } else {
            match client.call("get_direction", json!({"ball_id": ball_id})).await {
                Ok(_) => false,
                Err(err) if err.to_string().contains("No object") => true,
                Err(err) => return Err(err),
            }
        };
        let units = (count_cargo_qty(client, type_name).await? - before).max(0.0);
        let left = if let Some(id) = full {
            let _ = client.call("answer_prompt", json!({"prompt_id": id, "option": "ok"})).await;
            Some(format!("{id}: {}", text("text")))
        } else if is_gone {
            if units > 0.0 {
                None
            } else {
                let settle = gone_since.get_or_insert_with(|| Patience::new(CARGO_SETTLE_LOOKS, settle_look));
                if settle.lasts(settle_look) {
                    continue;
                }
                Some("it was gone, and the hold had gained nothing".to_owned())
            }
        } else if patience.lasts(look) {
            continue;
        } else if units > 0.0 {
            Some("not enough cargo room for the rest of it".to_owned())
        } else {
            Some("it did not come".to_owned())
        };
        return Ok(Reeled { units, left });
    }
}

/// What a pickup brought, and the reason when it ended because the hold is full.
#[derive(Debug, Default)]
pub struct Pickup {
    pub pieces: usize,
    pub hold_full: Option<String>,
}

/// Takes the pieces around the ship aboard that `is_wanted` picks, until none is left or the hold is full. Leaves
/// out those in `missed`, and adds the ones that do not come, with the reason.
pub async fn pick_up(
    client: &mut impl GhostClient,
    is_wanted: impl Fn(&Value) -> bool,
    missed: &mut BTreeMap<String, String>,
    ctx: &mut ExecContext<'_>,
) -> Result<Pickup> {
    let mut picked = Pickup::default();
    loop {
        // Anew after each piece, because small ones that lie close together join.
        let around = json!({"distance": 4_000.0, "skip_category_ids": [2]});
        let nearby = client.call("list_nearby", around).await?;
        let objects = nearby["objects"].as_array().into_iter().flatten();
        let wanted = objects.filter(|object| is_wanted(object)).filter_map(|object| {
            let id = parse_id_string(&object["ball_id"]).filter(|id| !missed.contains_key(id))?;
            Some(Loose {
                id,
                type_name: object["type_name"].as_str()?.to_owned(),
                distance_m: object["distance"].as_f64().unwrap_or(0.0),
            })
        });
        let Some(piece) = next_piece(client, wanted.collect()).await? else {
            return Ok(picked);
        };
        if let Some(why) = come_into_reach(client, &piece.id, piece.distance_m, ctx).await? {
            missed.insert(piece.id, why);
            continue;
        }
        let reeled = reel_in(client, &piece.id, &piece.type_name, ctx).await?;
        picked.pieces += usize::from(reeled.units > 0.0);
        if let Some(why) = reeled.left {
            if is_full_hold_error(&why) {
                picked.hold_full = Some(why);
                return Ok(picked);
            }
            missed.insert(piece.id, why);
        }
    }
}

/// Flies to where the ship can take or open an object that is `distance_m` away. The reason when it does not get
/// there, or when a step that [flees raiders](crate::safety::SafetyLimits::flee_raiders) had better
/// [leave alone](check_here) what is within reach already.
pub async fn come_into_reach(
    client: &mut impl GhostClient,
    ball_id: &str,
    distance_m: f64,
    ctx: &mut ExecContext<'_>,
) -> Result<Option<String>> {
    let came = if distance_m > REACH_M {
        see_emptied(client, Some(json!({"ball_id": ball_id_json_value(ball_id)})), ctx).await?;
        Box::pin(approach_object_for_harvest(client, ball_id, 1_800.0, REACH_M, ctx)).await
    } else if ctx.limits.flee_raiders {
        check_here(client, ctx).await
    } else {
        Ok(())
    };
    match came {
        Err(err) if err.is::<NoWay>() => Ok(Some(err.to_string())),
        came => came.map(|()| None),
    }
}

struct Loose {
    id: String,
    type_name: String,
    distance_m: f64,
}

/// The biggest piece in reach, because it takes no longer than a small one, or else the nearest.
async fn next_piece(client: &mut impl GhostClient, mut loose: Vec<Loose>) -> Result<Option<Loose>> {
    loose.sort_by(|a, b| a.distance_m.total_cmp(&b.distance_m));
    let in_reach = loose.iter().take_while(|piece| piece.distance_m <= REACH_M).take(MAX_BATCH_CALLS);
    let asks: Vec<(&str, Value)> =
        in_reach.map(|piece| ("get_direction", json!({"ball_id": piece.id}))).collect();
    if asks.len() < 2 {
        return Ok(loose.into_iter().next());
    }
    let radius_m = |way: Result<Value>| {
        let way = way.unwrap_or_default();
        way["centre_distance"].as_f64().unwrap_or(0.0) - way["distance"].as_f64().unwrap_or(0.0)
    };
    let sizes: Vec<f64> = client.call_batch(&asks).await?.into_iter().map(radius_m).collect();
    let biggest = (0..sizes.len()).max_by(|a, b| sizes[*a].total_cmp(&sizes[*b]));
    Ok(biggest.map(|i| loose.swap_remove(i)))
}

/// What the ship could loot within `radius_m`: non-celestial containers from `list_nearby`, plus
/// category-2 `Wreck` and `Cargo Container` objects from `list_overview(lootable_only: true)`.
/// When `include_own_cans` is false (untyped `loot_nearby` or `kite_drill` kill looting), cans
/// thrown out by this ship itself (`list_nearby(mine: true)`) are excluded; when `include_own_cans`
/// is true (explicit `type: "Cargo Container"`), our own cans are included too (with a short-range
/// unfiltered `list_nearby` fallback if `list_overview` has not listed a freshly jettisoned can yet).
pub async fn lootable_within(
    client: &mut impl GhostClient,
    radius_m: f64,
    include_own_cans: bool,
) -> Result<Vec<Value>> {
    let nearby = client.call("list_nearby", json!({"distance": radius_m, "skip_category_ids": [2]})).await?;
    let mut objects = nearby["objects"].as_array().cloned().unwrap_or_default();
    let overview = client
        .call("list_overview", json!({"lootable_only": true, "limit": 100}))
        .await
        .unwrap_or_default();
    let overview_objs = overview["objects"].as_array().map(Vec::as_slice).unwrap_or(&[]);
    let is_can = |o: &Value| o["group_name"] == "Cargo Container";
    let push_unique = |objects: &mut Vec<Value>, object: &Value| {
        let want_id = parse_id_string(&object["ball_id"]);
        let exists = objects.iter().any(|o| match (&want_id, parse_id_string(&o["ball_id"])) {
            (Some(a), Some(b)) => a == &b,
            _ => o["ball_id"] == object["ball_id"],
        });
        if !exists {
            objects.push(object.clone());
        }
    };

    let own_cans: Option<Vec<Value>> = if include_own_cans || overview_objs.iter().any(is_can) {
        client
            .call("list_nearby", json!({"distance": radius_m, "mine": true}))
            .await
            .ok()
            .and_then(|res| res["objects"].as_array().cloned())
    } else {
        None
    };
    let is_own_can = |obj: &Value| {
        let Some(id) = parse_id_string(&obj["ball_id"]) else {
            return false;
        };
        own_cans.as_ref().is_none_or(|ours| {
            ours.iter().any(|o| parse_id_string(&o["ball_id"]).as_deref() == Some(id.as_str()))
        })
    };

    let mut overview_had_can = false;
    for object in overview_objs {
        let within = object["distance"].as_f64().is_some_and(|m| m <= radius_m);
        if !within {
            continue;
        }
        if is_can(object) {
            overview_had_can = true;
        }
        if object["group_name"] == "Wreck" || (is_can(object) && (include_own_cans || !is_own_can(object))) {
            push_unique(&mut objects, object);
        }
    }

    if include_own_cans {
        for object in own_cans.into_iter().flatten() {
            let within = object["distance"].as_f64().is_some_and(|m| m <= radius_m);
            if is_can(&object) && within {
                push_unique(&mut objects, &object);
            }
        }
        if !overview_had_can {
            let all = client
                .call("list_nearby", json!({"distance": radius_m.min(5_000.0)}))
                .await
                .unwrap_or_default();
            for object in all["objects"].as_array().into_iter().flatten() {
                let within = object["distance"].as_f64().is_some_and(|m| m <= radius_m);
                if is_can(object) && within {
                    push_unique(&mut objects, object);
                }
            }
        }
    }
    Ok(objects)
}

/// Whether `object_type` explicitly asks for a jettisoned cargo container ("can").
pub fn wants_cargo_container(object_type: Option<&str>) -> bool {
    object_type.is_some_and(|want| want.eq_ignore_ascii_case("Cargo Container"))
}

/// The objects among `objects` that a loot opens, with their ids, the nearest first: containers, caches, lockers, tanks
/// and what dead raiders leave, of `object_type` when it is given. The game marks those that somebody has emptied.
pub fn matching_loot_targets<'a>(objects: &'a [Value], object_type: Option<&str>) -> Vec<(String, &'a Value)> {
    let opens = |object: &Value| {
        matches!(
            object["group_name"].as_str(),
            Some("Spawn Container" | "Wreck" | "Cargo Container")
        ) || object["type_name"].as_str().is_some_and(|name| {
            ["Container", "Cache", "Locker", "Tank"].iter().any(|word| name.contains(word))
        })
    };
    let wanted = |object: &Value| {
        let kind = object["type_name"].as_str();
        let group = object["group_name"].as_str();
        object_type.is_none_or(|want| {
            kind.is_some_and(|kind| kind.eq_ignore_ascii_case(want))
                || group.is_some_and(|group| group.eq_ignore_ascii_case(want))
        })
    };
    let mut found: Vec<&Value> =
        objects.iter().filter(|object| wanted(object) && opens(object) && object["emptied"] != true).collect();
    let far_m = |object: &Value| object["distance"].as_f64().unwrap_or(f64::INFINITY);
    found.sort_by(|a, b| far_m(a).total_cmp(&far_m(b)));
    found.into_iter().filter_map(|object| Some((parse_id_string(&object["ball_id"])?, object))).collect()
}




use crate::exec::flight::wait_for_flight_unsuppressed;
use crate::exec::gate::{check_signals, verify_snapshot};
use crate::exec::leap::coast_tau_s;
use crate::exec::nav::{
    clear_held_throttle, go_beside, is_held_throttle_end, order_flight, safe_unit_toward,
    travel_near,
};
use crate::exec::pace::{SOON, arrival_due};
use crate::exec::route::back_off_if_touching;
use crate::resolve::{add, scale};
use crate::runner::on_heap;
use crate::safety::{SafetySnapshot, read_safety_snapshot, verify_unknown_player_speeds};
use anyhow::{Context, bail};
use ghost_world::shapes::{Sphere, Vec3};

/// Tells parked players from moving ones, which takes two looks at ships whose speed the game does not
/// give. That matters only where their distance and speed decide.
pub async fn tell_parked_from_moving(
    client: &mut impl GhostClient,
    snap: &mut SafetySnapshot,
    ctx: &mut ExecContext<'_>,
) {
    if ctx.limits.parked_ok
        && snap.nearby_players.iter().any(|p| !p.speed_known)
        && snap.danger.is_none()
    {
        let sample_wait = up_to(Duration::from_secs(2), ctx.options.poll_interval);
        verify_unknown_player_speeds(client, snap, &mut ctx.observed_ship_samples, sample_wait).await;
    }
}

/// Flies toward `ball_id`, most of a long way by Leap, and waits until the ship is within `arrive_range_m`
/// (or comes to rest), checking in-flight safety on every poll, so `start_mining` and
/// `take` never fire prematurely from out of range. Goes to its safest side when players make the near one
/// dangerous. When guided flight ends blocked against a touched structure, backs straight into open space
/// once and retries; if still blocked or short of `arrive_range_m`, fails with [`NoWay`].
pub async fn approach_object_for_harvest(
    client: &mut impl GhostClient,
    ball_id: &str,
    fly_gap_m: f64,
    arrive_range_m: f64,
    ctx: &mut ExecContext<'_>,
) -> Result<()> {
    let near_side = |body: &Sphere, here: Vec3| {
        add(body.center, scale(safe_unit_toward(body.center, here), body.radius + fly_gap_m))
    };
    if on_heap(|| go_beside(client, ball_id, near_side, arrive_range_m, ctx)).await? {
        return Ok(());
    }
    travel_near(client, ball_id, fly_gap_m, ctx).await?;
    crate::exec::route::check_sunlit_object_approach(
        client,
        ball_id,
        fly_gap_m,
        arrive_range_m,
        "harvest approach",
        ctx,
    )
    .await?;

    let mut backed_off = false;
    let mut throttle_retries = 0u8;
    let mut suggested_backoff: Option<Vec3> = None;
    'approach: loop {
        wait_for_flight_unsuppressed(client, ctx.options).await;
        let flight = json!({"ball_id": ball_id, "distance": fly_gap_m, "go_around": true});
        order_flight(client, flight).await.context("fly_to harvest object failed")?;

        let tau_s = coast_tau_s(client).await;
        let poll = ctx.options.poll_interval;
        let mut patience = Patience::new(ctx.options.max_flight_polls.max(1), poll);
        let mut wait = SOON.min(poll);
        let mut last_dist: Option<f64> = None;
        loop {
            check_signals(client, ctx.options, &ctx.limits, "harvest approach", true).await?;
            if !patience.wait(client, &["came_to_rest", "collision"], wait).await {
                let _ = client.call("stop", json!({})).await;
                return Err(NoWay("the approach did not end in time".into()).into());
            }

            let mut snap = read_safety_snapshot(client, &ctx.limits).await?;
            tell_parked_from_moving(client, &mut snap, ctx).await;
            verify_snapshot(
                client,
                &snap,
                ctx.baseline_hull_damage,
                &ctx.limits,
                ctx.options,
                "aborted while approaching harvest target",
            )
            .await?;

            wait = poll;
            if let Ok(dir) = client.call("get_direction", json!({"ball_id": ball_id})).await
                && let Some(cur_dist) = dir["distance"]
                    .as_f64()
                    .or_else(|| dir["centre_distance"].as_f64())
            {
                last_dist = Some(cur_dist);
                if cur_dist <= arrive_range_m {
                    return Ok(());
                }
                let (left_m, within_m) = (cur_dist - fly_gap_m, arrive_range_m - fly_gap_m);
                wait = arrival_due(left_m, within_m, snap.speed, tau_s, poll);
            }

            let fi = client.call("get_flight_input", json!({})).await.ok();
            let guided_done = fi.as_ref().is_some_and(|fi| fi["guided"]["flight"].is_null());
            if guided_done && snap.speed <= 2.0 {
                let end = fi
                    .as_ref()
                    .and_then(|fi| fi["guided"]["last_end"].as_str())
                    .unwrap_or_default();
                if is_held_throttle_end(end) && throttle_retries < 2 {
                    throttle_retries += 1;
                    clear_held_throttle(client, ctx.options).await;
                    continue 'approach;
                }
                let is_blocked = end.contains("blocked") || end.contains("no_way_round");
                if is_blocked && !backed_off {
                    backed_off = true;
                    if let Ok(Some(outcome)) =
                        back_off_if_touching(client, 150.0, 120.0, ctx).await
                    {
                        suggested_backoff = outcome.clear_point;
                        if outcome.moved_m >= 15.0 {
                            continue 'approach;
                        }
                    }
                }
                if !end.is_empty() && !end.starts_with("arrived") {
                    let msg = match suggested_backoff {
                        Some([x, y, z]) => format!(
                            "the flight ended short: {end} (clear backoff point [{x:.1}, {y:.1}, {z:.1}])"
                        ),
                        None => format!("the flight ended short: {end}"),
                    };
                    bail!(NoWay(msg));
                }
                if let Some(d) = last_dist
                    && d > arrive_range_m
                {
                    bail!(NoWay(format!(
                        "the flight ended short: blocked {d:.0} m from target (need <= {arrive_range_m:.0} m)"
                    )));
                }
                return Ok(());
            }
        }
    }
}

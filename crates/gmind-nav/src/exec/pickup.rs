//! Takes loose pieces aboard, such as the ore that a cut breaks off.
//!
//! The game reels in one piece at a time, which mostly takes 2 to 5 s whatever its size. A `take` in between ends the
//! reel before it, and that piece stays outside. No event tells that a piece has come aboard: it is gone from
//! space then, but also when it has joined another one or somebody else has taken it. So only the hold tells.

use crate::exec::ExecContext;
use crate::exec::dock::{is_full_hold_error, room_needed_m3, see_emptied};
use crate::exec::flight::{break_cloak, ensure_uncloaked, is_cloak_refusal};
use crate::exec::nav::{NoWay, check_here};
use crate::exec::pace::{Patience, up_to};
use crate::resolve::{ball_id_json_value, cargo_qty, count_cargo_qty};
use anyhow::Result;
use ghost_world::shapes::{Vec3, norm, parse_id_string, sub};
use gmind_client::{GhostClient, MAX_BATCH_CALLS};
use gmind_spec::track::place_in_view;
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

/// Whether `kind` harvests non-ore salvage debris rather than asteroid ore/regoliths.
pub fn is_debris_harvest_kind(kind: &str) -> bool {
    kind.to_ascii_lowercase().contains("debris")
}

/// Whether a cargo container from `list_cargo` can accept the yield of harvesting `kind`.
///
/// General (`dedicated != true`) holds accept everything. Dedicated `Ore Hold`s accept
/// asteroid ore (and fill first with it), while non-ore salvage debris requires a general hold
/// and other dedicated holds (such as Crude Matter Hold or Fuel Bay) cannot take asteroid ore.
pub fn hold_accepts_harvest(hold: &Value, kind: &str) -> bool {
    if hold["dedicated"] != true {
        return true;
    }
    if is_debris_harvest_kind(kind) {
        return false;
    }
    hold["name"]
        .as_str()
        .is_some_and(|n| n.to_ascii_lowercase().contains("ore hold"))
}

/// Returns true when `cargo` reports bounded free space across holds accepting `item_type` and
/// the largest accepting hold cannot fit the space required by `full_msg`.
pub fn accepting_hold_is_short(cargo: &Value, item_type: &str, full_msg: &str) -> bool {
    let Some(holds) = cargo["containers"].as_array() else {
        return false;
    };
    let mut best_free: Option<f64> = None;
    for hold in holds {
        if !crate::exec::can::container_accepts_item(hold, item_type) {
            continue;
        }
        match hold["free"].as_f64() {
            Some(f) if f.is_finite() => {
                best_free = Some(best_free.map_or(f.max(0.0), |cur| cur.max(f.max(0.0))));
            }
            _ => return false,
        }
    }
    let Some(free) = best_free else {
        return false;
    };
    match room_needed_m3(full_msg) {
        Some(needed) => free + 1e-6 < needed,
        None => free < 1.0,
    }
}

/// Outcome of checking a `prompt_opened` event against an in-flight `take` reel.
#[derive(Debug, PartialEq)]
pub enum FullHoldPrompt {
    /// Not a full-hold box caused by this reel (no event, non-full prompt, type-mismatched
    /// `NotEnoughCargoSpaceFor1Unit`, or accepting holds still have room).
    Ignored,
    /// The piece already left space and added units to the hold before or as the prompt arrived.
    PieceAboard { units: f64 },
    /// Our accepting holds cannot fit the piece; the prompt has been answered and the reel ended.
    HoldFull { message: String, units: f64 },
}

/// Checks whether a `prompt_opened` event is a full-hold refusal caused by our own in-flight
/// `take` reel (ignoring boxes from other orders, type-mismatched `NotEnoughCargoSpaceFor1Unit`
/// prompts, boxes arriving after our piece already came aboard, or boxes while our accepting holds
/// still have room). Answers the prompt only when it belongs to this reel.
pub async fn check_reel_full_hold_prompt(
    client: &mut impl GhostClient,
    event: Option<&Value>,
    ball_id: &str,
    type_name: &str,
    before_qty: f64,
    already_gone: bool,
) -> FullHoldPrompt {
    let Some(event) = event else {
        return FullHoldPrompt::Ignored;
    };
    if event["event"].as_str() != Some("prompt_opened") {
        return FullHoldPrompt::Ignored;
    }
    let payload = &event["payload"];
    let id = payload["prompt_id"].as_str().unwrap_or("");
    if !is_full_hold_error(id) {
        return FullHoldPrompt::Ignored;
    }
    let text = payload["text"].as_str().unwrap_or("");
    if id.to_ascii_lowercase().contains("notenoughcargospacefor1unit")
        && !text.is_empty()
        && !text
            .to_ascii_lowercase()
            .contains(&type_name.to_ascii_lowercase())
    {
        return FullHoldPrompt::Ignored;
    }
    let full_msg = format!("{id}: {text}");
    let cargo = client.call("list_cargo", json!({})).await.ok();
    let units = cargo
        .as_ref()
        .map(|c| (cargo_qty(c, type_name) - before_qty).max(0.0))
        .unwrap_or(0.0);
    let is_gone = already_gone
        || matches!(
            client.call("get_direction", json!({"ball_id": ball_id})).await,
            Err(err) if err.to_string().contains("No object")
        );
    if is_gone && units > 0.0 {
        return FullHoldPrompt::PieceAboard { units };
    }
    if !cargo
        .as_ref()
        .is_some_and(|c| accepting_hold_is_short(c, type_name, &full_msg))
    {
        return FullHoldPrompt::Ignored;
    }
    let _ = client
        .call("answer_prompt", json!({"prompt_id": id, "option": "ok"}))
        .await;
    FullHoldPrompt::HoldFull {
        message: full_msg,
        units,
    }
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
        let started = tokio::time::Instant::now();
        let news = ctx.watch(client, &["prompt_opened"], step, "reeling in a piece").await?;
        let waited = if news.is_some() { started.elapsed().min(step) } else { step };
        match check_reel_full_hold_prompt(
            client,
            news.as_ref(),
            ball_id,
            type_name,
            before,
            gone_since.is_some(),
        )
        .await
        {
            FullHoldPrompt::HoldFull { message, units } => {
                return Ok(Reeled { units, left: Some(message) });
            }
            FullHoldPrompt::PieceAboard { units } => {
                return Ok(Reeled { units, left: None });
            }
            FullHoldPrompt::Ignored => {}
        }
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
        let left = if is_gone {
            if units > 0.0 {
                None
            } else {
                let settle = gone_since.get_or_insert_with(|| Patience::new(CARGO_SETTLE_LOOKS, settle_look));
                if settle.lasts(waited) {
                    continue;
                }
                Some("it was gone, and the hold had gained nothing".to_owned())
            }
        } else if patience.lasts(waited) {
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

/// How the error begins of a loot that found nothing to open.
pub const NOTHING_THERE: &str = "nothing to loot";

/// What a ship destroyed at `at` left: the wreck or spawn container within `radius_m` that is nearest to it, as seen from
/// `here`, with its id and place. With `object_type`, the nearest thing of that type that a loot opens.
pub async fn left_at(
    client: &mut impl GhostClient,
    at: Vec3,
    radius_m: f64,
    here: Vec3,
    object_type: Option<&str>,
) -> Result<Option<(String, Value, Vec3)>> {
    let to_m = norm(sub(at, here));
    let lootable = lootable_within(client, to_m + radius_m, wants_cargo_container(object_type)).await?;
    let is_left = |object: &Value| matches!(object["group_name"].as_str(), Some("Wreck" | "Spawn Container"));
    let mut nearest: Option<(f64, (String, Value, Vec3))> = None;
    for (id, object) in matching_loot_targets(&lootable, object_type) {
        // The game tells how far away the surface of each is, so one much nearer than the place is not there.
        let is_near = object["distance"].as_f64().is_some_and(|m| m >= to_m - 2.0 * radius_m);
        if !is_near || (object_type.is_none() && !is_left(object)) {
            continue;
        }
        let Some(place) = place_in_view(client, object, here).await else { continue };
        let off_m = norm(sub(place, at));
        if off_m <= radius_m && nearest.as_ref().is_none_or(|(least_m, _)| off_m < *least_m) {
            nearest = Some((off_m, (id, object.clone(), place)));
        }
    }
    Ok(nearest.map(|(_, found)| found))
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
use ghost_world::shapes::Sphere;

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
    // A flight off other players keeps the lasers dark.
    ctx.darken_early_beams(client).await;
    let early_beams = ctx.early_beams.take();
    if on_heap(|| go_beside(client, ball_id, near_side, arrive_range_m, ctx)).await? {
        return Ok(());
    }
    ctx.early_beams = early_beams;
    travel_near(client, ball_id, fly_gap_m, ctx).await?;
    // With its lasers lit, a ship that comes to rest in reach needs no further flight order, for which they would go out.
    if ctx.has_early_beams_lit() {
        let snap = ctx.look(client, "arriving with the lasers lit").await?;
        let drift_m = snap.speed * coast_tau_s(client).await;
        let way = client.call("get_direction", json!({"ball_id": ball_id})).await.unwrap_or_default();
        if way["distance"].as_f64().is_some_and(|left_m| left_m + drift_m <= arrive_range_m) {
            return Ok(());
        }
    }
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
        ctx.darken_early_beams(client).await;
        order_flight(client, flight).await.context("fly_to harvest object failed")?;
        ctx.allow_early_beams();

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
            ctx.tend_early_beams(client, &snap).await;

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
                    ctx.darken_early_beams(client).await;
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

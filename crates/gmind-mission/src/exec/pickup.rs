//! Takes loose pieces aboard, such as the ore that a cut breaks off.
//!
//! The game reels in one piece at a time, which takes 4 to 20 s whatever its size. A `take` in between ends the
//! reel before it, and that piece stays outside. No event tells that a piece has come aboard: it is gone from
//! space then, but also when it has joined another one or somebody else has taken it. So only the hold tells.

use crate::exec::ExecContext;
use crate::exec::dock::{is_full_hold_error, see_emptied};
use crate::exec::flight::{break_cloak, ensure_uncloaked, is_cloak_refusal};
use crate::exec::harvest::approach_object_for_harvest;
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
pub(crate) struct Reeled {
    pub units: f64,
    pub left: Option<String>,
}

/// Takes one piece in reach aboard, and waits until it is in.
pub(crate) async fn reel_in(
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
pub(crate) struct Pickup {
    pub pieces: usize,
    pub hold_full: Option<String>,
}

/// Takes the pieces around the ship aboard that `is_wanted` picks, until none is left or the hold is full. Leaves
/// out those in `missed`, and adds the ones that do not come, with the reason.
pub(crate) async fn pick_up(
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
pub(crate) async fn come_into_reach(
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
pub(crate) async fn lootable_within(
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
pub(crate) fn wants_cargo_container(object_type: Option<&str>) -> bool {
    object_type.is_some_and(|want| want.eq_ignore_ascii_case("Cargo Container"))
}

/// The objects among `objects` that a loot opens, with their ids, the nearest first: containers, caches, lockers, tanks
/// and what dead raiders leave, of `object_type` when it is given. The game marks those that somebody has emptied.
pub(crate) fn matching_loot_targets<'a>(objects: &'a [Value], object_type: Option<&str>) -> Vec<(String, &'a Value)> {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exec::leap_game::{Corruption, LeapGame, REEL_S, STUCK, THEIRS};
    use crate::runner::RunOptions;
    use crate::telemetry::LogSink;
    use ghost_world::shapes::{Vec3, add, norm, parse_vec3, sub};
    use gmind_client::{GameError, MockClient};

    const HERE: Vec3 = [2.0e12, 0.0, 0.0];

    /// A ship at rest with loose pieces around it: id, units and distance.
    fn among(pieces: &[(&str, f64, f64)]) -> LeapGame {
        let mut game = LeapGame::new(HERE, [0.0; 3], 0.0);
        let place = |distance_m: f64| add(HERE, [0.0, 0.0, distance_m]);
        game.loose = pieces.iter().map(|&(id, units, at_m)| (id.to_owned(), units, place(at_m))).collect();
        game
    }

    async fn pick(game: &mut LeapGame) -> (Pickup, BTreeMap<String, String>) {
        let options = RunOptions::default();
        let mut missed = BTreeMap::new();
        let mut ctx = ExecContext::new(0.0, &options);
        let is_ore = |object: &Value| object["group_name"] == "Ore";
        let picked = pick_up(game, is_ore, &mut missed, &mut ctx).await.unwrap();
        (picked, missed)
    }

    #[tokio::test(start_paused = true)]
    async fn pieces_come_in_one_after_the_other_the_biggest_first() {
        let mut game = among(&[("small", 2.0, 100.0), ("big", 18.0, 900.0), ("far", 40.0, 3_600.0), ("mid", 12.0, 300.0)]);
        let (picked, missed) = pick(&mut game).await;
        assert_eq!(game.taken, ["big", "mid", "small", "far"]);
        assert_eq!((picked.pieces, picked.hold_full, missed.len()), (4, None, 0));
        assert_eq!((game.aboard, game.loose.len()), (72.0, 0));
        // The way to the far one takes some 20 s.
        assert!((4.0 * REEL_S..4.0 * REEL_S + 26.0).contains(&game.time_s), "{:.1} s", game.time_s);
        assert!((1.0..2.7).contains(&game.unread_s), "ships went unread for {:.1} s", game.unread_s);
    }

    #[tokio::test(start_paused = true)]
    async fn a_piece_that_the_ship_finds_no_way_to_is_left() {
        let mut game = among(&[("near", 5.0, 700.0), ("blocked", 40.0, 3_000.0), ("free", 5.0, -3_500.0)]);
        game.wall = |_, to| to[2] > HERE[2] + 300.0;
        game.wanders = true;
        let (picked, missed) = pick(&mut game).await;
        assert_eq!((picked.pieces, &game.taken), (2, &vec!["near".to_owned(), "free".to_owned()]));
        assert_eq!(missed["blocked"], "the approach did not end in time");
    }

    #[tokio::test(start_paused = true)]
    async fn a_piece_that_does_not_come_counts_for_nothing_and_is_left() {
        let mut game = among(&[(STUCK, 30.0, 700.0), (THEIRS, 20.0, 700.0), ("ours", 5.0, 700.0)]);
        let (picked, missed) = pick(&mut game).await;
        assert_eq!(game.taken, [STUCK, THEIRS, "ours"]);
        assert_eq!((picked.pieces, picked.hold_full, game.aboard), (1, None, 5.0));
        assert_eq!(missed[STUCK], "it did not come");
        assert_eq!(missed[THEIRS], "it was gone, and the hold had gained nothing");
        assert!(game.time_s < 30.0 + 2.0 * REEL_S + 3.0, "{:.1} s", game.time_s);
    }

    #[tokio::test(start_paused = true)]
    async fn a_piece_that_drifted_toward_players_is_left_to_them() {
        let mut game = among(&[("near", 5.0, 700.0), ("far", 40.0, 3_600.0)]);
        // Close enough to be too much danger at the far piece only.
        let place = |side: f64| add(HERE, [0.0, side, 16_000.0]);
        game.players = vec![("First", place(200.0), [0.0; 3]), ("Second", place(-200.0), [0.0; 3])];
        let (picked, missed) = pick(&mut game).await;
        assert_eq!((picked.pieces, &game.taken), (1, &vec!["near".to_owned()]));
        assert!(missed["far"].contains("other players are too close to it"), "{missed:?}");
        let step = r#"[{"do": "take_nearby", "type": "Silicate Ore"}]"#;
        let steps = crate::step::parse_mission_str(step).unwrap();
        let err = crate::runner::run_mission(&mut game, &steps, &RunOptions::default()).await.unwrap_err();
        assert!(format!("{err:#}").contains("took no \"Silicate Ore\": other players are too close"), "{err:#}");
        assert_eq!(game.position, HERE);
    }

    #[tokio::test(start_paused = true)]
    async fn a_full_hold_ends_the_pickup_and_says_so() {
        for (room, pieces, aboard, why) in [
            (18.0, 1, 18.0, "message:NotEnoughCargoSpace: 21.00 cargo units would be required"),
            (10.0, 1, 10.0, "not enough cargo room for the rest of it"),
            (0.0, 0, 0.0, "message:NotEnoughCargoSpace"),
        ] {
            let mut game = among(&[("big", 18.0, 900.0), ("mid", 12.0, 300.0), ("small", 2.0, 100.0)]);
            game.ore_room = room;
            let (picked, missed) = pick(&mut game).await;
            assert_eq!((picked.pieces, game.aboard, missed.len()), (pieces, aboard, 0), "{room}");
            assert!(picked.hold_full.as_deref().is_some_and(|full| full.contains(why)), "{:?}", picked.hold_full);
            assert!(!game.full_box, "left the box open");
        }
    }

    #[tokio::test]
    async fn a_piece_whose_cargo_updates_after_disappearing_from_space_still_counts() {
        let mut client = MockClient::new();
        client.set_default("take", json!({"issued": true}));
        // Initial before count (10), check right when No object arrives (10), first settle check (10),
        // second settle check (22 -> +12 arrived after inventory lag).
        client.push_reply("list_cargo", json!({"items": [{"type_name": "Pyroxenite", "quantity": 10.0}]}));
        client.push_reply("list_cargo", json!({"items": [{"type_name": "Pyroxenite", "quantity": 10.0}]}));
        client.push_reply("list_cargo", json!({"items": [{"type_name": "Pyroxenite", "quantity": 10.0}]}));
        client.set_default("list_cargo", json!({"items": [{"type_name": "Pyroxenite", "quantity": 22.0}]}));
        client.push_error("get_direction", GameError::new(-32000, "unknown_object", "No object piece-1 near your ship"));
        let options = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::default() };
        let mut ctx = ExecContext::new(0.0, &options);
        let reeled = reel_in(&mut client, "piece-1", "Pyroxenite", &mut ctx).await.unwrap();
        assert_eq!(reeled, Reeled { units: 12.0, left: None });
    }

    #[tokio::test]
    async fn a_failed_look_does_not_mean_that_the_piece_is_gone() {
        let mut client = MockClient::new();
        client.set_default("list_cargo", json!({"items": []})).set_default("take", json!({"issued": true}));
        client.push_error("get_direction", GameError::new(-32002, "rate_limited", "slow down"));
        let options = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::default() };
        let mut ctx = ExecContext::new(0.0, &options);
        let err = reel_in(&mut client, "piece-1", "Floe", &mut ctx).await.unwrap_err();
        assert!(err.to_string().contains("slow down"), "{err}");
    }

    /// What dead raiders left comes from another list of the game, behind everything else.
    #[test]
    fn a_loot_begins_with_the_nearest_and_leaves_out_what_is_emptied() {
        let object = |id: &str, group: &str, kind: &str, km: f64, emptied: Value| {
            json!({"ball_id": id, "group_name": group, "type_name": kind, "distance": km * 1_000.0, "emptied": emptied})
        };
        let objects = [
            object("rock", "Asteroid", "Silicate", 2.0, Value::Null),
            object("emptied", "Spawn Container", "Damaged Drifting Cache", 9.0, json!(true)),
            object("full", "Spawn Container", "Miner Wrecks", 29.0, json!(false)),
            object("kill-2", "Wreck", "Spilled Cargo", 28.0, Value::Null),
            object("kill-1", "Wreck", "Spilled Cargo", 25.0, Value::Null),
        ];
        for (kind, picked) in [
            (None, &["kill-1", "kill-2", "full"][..]),
            (Some("spilled cargo"), &["kill-1", "kill-2"]),
            (Some("Damaged Drifting Cache"), &[]),
        ] {
            let ids: Vec<String> = matching_loot_targets(&objects, kind).into_iter().map(|(id, _)| id).collect();
            assert_eq!(ids, picked, "{kind:?}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_loot_flies_on_and_ends_only_when_the_game_has_emptied_the_wreck() {
        let mut game = LeapGame::new(HERE, [0.0; 3], 0.0);
        let wreck = |id, m: f64| (id, "Wreck", add(HERE, [0.0, 0.0, m]));
        game.wrecks = vec![wreck("near", 2_000.0), wreck("far", 40_000.0)];
        game.emptied_s = 6.0;
        let away = json!({"do": "travel", "point": add(HERE, [100_000.0, 0.0, 0.0])});
        let steps = json!([{"do": "loot_nearby", "radius": 45_000}, away]).to_string();
        let steps = crate::step::parse_mission_str(&steps).unwrap();
        crate::runner::run_mission(&mut game, &steps, &RunOptions::default()).await.unwrap();
        assert_eq!(game.looted, ["near", "far"]);
    }

    #[tokio::test(start_paused = true)]
    async fn a_step_that_loots_throws_out_nothing_that_it_or_the_overlay_keeps() {
        let keep = json!({"Iron sulfide": 1.0e9});
        for step in [json!({"do": "loot_nearby"}), json!({"do": "wreck_round", "lookouts": []})] {
            for (by_step, by_overlay) in [(false, false), (true, false), (false, true)] {
                let mut game = LeapGame::new(HERE, [0.0; 3], 0.0);
                game.wrecks = vec![("wreck", "Wreck", add(HERE, [0.0, 1_000.0, 0.0]))];
                // Too little for the 24 m3 that a wreck brings.
                (game.room_m3, game.junk) = (Some(60.0), vec![1, 2]);
                let (mut step, mut options) = (step.clone(), RunOptions::default());
                if by_step {
                    step["keep"] = keep.clone();
                }
                if by_overlay {
                    std::sync::Arc::make_mut(&mut options.overlay).keep = serde_json::from_value(keep.clone()).unwrap();
                }
                let told = format!("{step}, overlay {by_overlay}");
                let steps = crate::step::parse_mission_str(&json!([step]).to_string()).unwrap();
                let out = crate::runner::run_steps(&mut game, &steps, &options).await;
                let kept = by_step || by_overlay;
                let expected = if kept { (0, 0) } else { (1, 1) };
                assert_eq!((game.looted.len(), game.cans.len()), expected, "{told}: {out:?}");
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_loot_leaves_what_lies_beside_a_raider_who_brings_corruption() {
        let mut game = LeapGame::new(HERE, [0.0; 3], 0.0);
        let at = |km: f64| add(HERE, [0.0, 0.0, 1_000.0 * km]);
        game.wrecks = vec![("beside it", "Wreck", at(30.0)), ("free", "Wreck", at(-35.0))];
        game.raiders = vec![("Armilla", at(33.0), [0.0; 3])];
        let steps = crate::step::parse_mission_str(r#"[{"do": "loot_nearby", "radius": 45000}]"#).unwrap();
        let report = crate::runner::run_mission(&mut game, &steps, &RunOptions::default()).await.unwrap();
        let detail = &report.steps[0].detail;
        assert_eq!((&detail["looted"], &game.looted), (&json!(1), &vec!["free"]));
        let why = "raiders are too close to it: estimate only (no hit): if every raider attacked now (\"Armilla\" 3.0 km), a hit would bring";
        assert!(detail["left"].as_str().unwrap().contains(why), "{detail}");
        // One that is within reach already stays closed as well, unless the pilot has taken an inoculation.
        game.wrecks = vec![("within reach", "Wreck", add(game.position, [0.0, 2_000.0, 0.0]))];
        game.raiders = vec![("Armilla", add(game.position, [0.0, 5_000.0, 0.0]), [0.0; 3])];
        game.corruption = Some(Corruption { inoculations: 1, ..Corruption::default() });
        for is_immune in [false, true] {
            let inoculation = json!({"do": "use", "type": "Psyche Inoculation"});
            let loot = json!({"do": "loot_nearby"});
            let steps = if is_immune { json!([inoculation, loot]) } else { json!([loot]) };
            let steps = crate::step::parse_mission_str(&steps.to_string()).unwrap();
            let report = crate::runner::run_mission(&mut game, &steps, &RunOptions::default()).await.unwrap();
            let looted: &[&str] = if is_immune { &["free", "within reach"] } else { &["free"] };
            assert_eq!(game.looted, looted, "{:?}", report.steps.last().unwrap().detail);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_loot_takes_what_dead_raiders_left_within_its_radius_and_logs_where_it_lay() {
        let mut game = LeapGame::new(HERE, [0.0; 3], 0.0);
        let left = add(HERE, [0.0, 0.0, 40_000.0]);
        game.wrecks = vec![("kill", "Wreck", left), ("beyond", "Wreck", add(HERE, [0.0, 0.0, -50_000.0]))];
        // One that the ship threw out, which the test game will not let it loot.
        game.cans = vec![("ours".to_owned(), add(HERE, [0.0, 2_000.0, 0.0]))];
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("watch.ndjson");
        let sink = LogSink::spawn(&path, "gmind-test").unwrap();
        let options = RunOptions { log: Some(sink.clone()), ..RunOptions::default() };
        let steps = crate::step::parse_mission_str(r#"[{"do": "loot_nearby", "radius": 45000}]"#).unwrap();
        let report = crate::runner::run_mission(&mut game, &steps, &options).await.unwrap();
        assert_eq!((&report.steps[0].detail["looted"], &game.looted), (&json!(1), &vec!["kill"]));
        sink.flush();
        let log = std::fs::read_to_string(&path).unwrap();
        let lines = log.lines().map(|line| serde_json::from_str::<Value>(line).unwrap());
        let looted: Vec<Value> = lines.filter(|line| line["name"] == "looted").map(|line| line["payload"].clone()).collect();
        assert_eq!(looted.len(), 1, "{looted:?}");
        let what = (&looted[0]["ball_id"], &looted[0]["type"], &looted[0]["group"]);
        assert_eq!(what, (&json!("kill"), &json!("Spilled Cargo"), &json!("Wreck")));
        let at = parse_vec3(&looted[0]["at"]).unwrap();
        assert!(norm(sub(at, left)) < 1.0, "{at:?}");
    }

    #[tokio::test]
    async fn lootable_within_finds_partner_and_own_cargo_containers() {
        // Partner's jettisoned fuel can 80 m away (category 2, only in list_overview) plus our own can.
        let mut client = MockClient::new();
        client.set_default("list_nearby", json!({"objects": []}));
        client.set_default(
            "list_overview",
            json!({"objects": [
                {"ball_id": "ally-can", "group_name": "Cargo Container", "type_name": "Cargo Container", "distance": 80.0, "lootable": true},
                {"ball_id": "our-can", "group_name": "Cargo Container", "type_name": "Cargo Container", "distance": 120.0, "lootable": true}
            ]}),
        );
        // First list_nearby (skip_category_ids: [2]) -> empty; second list_nearby (mine: true) -> our-can.
        client.push_reply("list_nearby", json!({"objects": []}));
        client.push_reply(
            "list_nearby",
            json!({"objects": [{"ball_id": "our-can", "group_name": "Cargo Container", "distance": 120.0}]}),
        );
        let untyped = lootable_within(&mut client, 5_000.0, false).await.unwrap();
        let ids: Vec<String> = matching_loot_targets(&untyped, None).into_iter().map(|(id, _)| id).collect();
        assert_eq!(ids, vec!["ally-can"], "untyped loot_nearby must see ally can and skip own thrown-out can");

        // Explicit Cargo Container finds both partner can and our own can.
        client.push_reply("list_nearby", json!({"objects": []}));
        client.push_reply(
            "list_nearby",
            json!({"objects": [{"ball_id": "our-can", "group_name": "Cargo Container", "distance": 120.0}]}),
        );
        let explicit = lootable_within(&mut client, 5_000.0, wants_cargo_container(Some("Cargo Container"))).await.unwrap();
        let ids: Vec<String> = matching_loot_targets(&explicit, Some("Cargo Container"))
            .into_iter()
            .map(|(id, _)| id)
            .collect();
        assert_eq!(ids, vec!["ally-can", "our-can"], "explicit Cargo Container must include own can too");

        // Fallback when list_overview omits a freshly jettisoned partner can even while our own can is present,
        // and deduplication across string vs integer ball_id encodings.
        let mut fallback_client = MockClient::new();
        fallback_client.set_default("list_overview", json!({"objects": []}));
        fallback_client.push_reply("list_nearby", json!({"objects": []})); // skip_category_ids: [2]
        fallback_client.push_reply(
            "list_nearby",
            json!({"objects": [{"ball_id": 9001, "group_name": "Cargo Container", "type_name": "Cargo Container", "distance": 120.0}]}),
        ); // mine: true
        fallback_client.push_reply(
            "list_nearby",
            json!({"objects": [
                {"ball_id": "9001", "group_name": "Cargo Container", "type_name": "Cargo Container", "distance": 120.0},
                {"ball_id": "fresh-can", "group_name": "Cargo Container", "type_name": "Cargo Container", "distance": 80.0}
            ]}),
        );
        let fallback = lootable_within(&mut fallback_client, 5_000.0, true).await.unwrap();
        let ids: Vec<String> = matching_loot_targets(&fallback, Some("Cargo Container"))
            .into_iter()
            .map(|(id, _)| id)
            .collect();
        assert_eq!(ids, vec!["fresh-can", "9001"]);
    }
}

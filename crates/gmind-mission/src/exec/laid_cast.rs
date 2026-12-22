//! Casts from Torches laid round the ship. They reach from star to star without fuel, but come down far off
//! their aim.
//!
//! Three live casts over 46 light years: three Torches lay 49 m from the centre of a ship of 28 m radius, the
//! cast was over 23 s after the lay, and the ship was in the other system after 38 s. A hull 44 m beside it,
//! which reached out of the ring, stayed behind, and so did a ship 6.5 km away. Merged to the ship, the same
//! hull came along.

use crate::daemon::LIGHT_SECOND_M;
use crate::exec::ExecContext;
use crate::exec::leap::{Around, LONGEST_LOOK_M, look_around};
use crate::exec::nav::{MULTIHOP_LEAP_MIN_M, travel_point_multihop};
use crate::exec::pace::{Patience, due_in};
use crate::exec::route::come_to_rest;
use crate::resolve::parse_vec3;
use crate::runner::{
    RunOptions, count_cargo_qty, emit_cast_completed_decision, ensure_fuel_for_return,
    fly_instead_of_cast, landing_failure, surroundings_listed,
};
use crate::safety::SafetySnapshot;
use anyhow::{Context, Result, bail};
use ghost_world::cast::{
    CastQuoteVerdict, HOP_MIN_M, evaluate_cast_quote, evaluate_hop_quote, parse_cast_quote,
    parse_cast_status,
};
use ghost_world::shapes::{Vec3, add, dot, norm, normalize, parse_id_string, scale, sub};
use gmind_client::GhostClient;
use serde_json::{Value, json};

const TORCH: &str = "Cast Torch";
/// The game lays up to three. From one Torch, a cast between two stars scatters over the whole way.
const TORCHES: usize = 3;
/// How much wider laid casts scatter than the game quotes. Four landings lay 5.1e12 m (rms) off the line
/// between the stars, at a quote of 1.3e12 m. Fitted casts scatter as quoted.
const SCATTER_PER_QUOTED: f64 = 4.0;
/// The chance a cast has to give of arriving, and of coming down where it should.
const SURE: f64 = 0.95;
/// A ship nearer than this might lie in the ring: ten times as far as the Torches lay.
const BESIDE_M: f64 = 500.0;
/// How often the ship flies aside when something is in the line of its cast, each time as far as the game looks.
/// Two flights of 50 km clear a ball 36 km wide, the size of a Stargate, wherever the ship is beside it, and after
/// a jump one nearly always does.
const FLIGHTS_ASIDE: usize = 2;
/// How near it comes to the place it flies to.
const ASIDE_GAP_M: f64 = 2_000.0;
/// Looks while the Emitters settle, and while the cast is under way.
const LOOKS: usize = 240;
/// Looks for the jump that ends a cast to another system: it began 4 s after the arrival, and the ship was
/// there 11 s later.
const JUMP_LOOKS: usize = 20;
/// Error of a cast after which a ship that was to come along is missing.
pub(crate) const LEFT_BEHIND: &str = "did not come along";

/// Where a cast goes: to a point in the system the ship is in, or to another system.
struct Goal {
    label: String,
    system_id: u64,
    to: Place,
}

enum Place {
    Point(Vec3),
    /// The size of the system, when it is known.
    System { size_m: Option<f64> },
}

/// Casts to another system or to a point in this one from Torches in the hold, and ends when the ship is
/// there. Flies aside first when something is in the line of the cast. Refuses before it lays the Torches when
/// the cast would scatter too far, when there is no way back, or when a ship beside this one is not named in
/// `along`. The star map knows the size of the systems the pilot has been to; for the others `size_ls` has to
/// give it. Fails when a ship that is named did not come along.
pub(crate) async fn execute_laid_cast(
    client: &mut impl GhostClient,
    system: Option<&str>,
    point: Option<Vec3>,
    size_ls: Option<f64>,
    along: &[String],
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    let options = ctx.options;
    let mut from = ctx.look(client, "preparing a laid cast").await?;
    let goal = match (system, point) {
        (Some(system), None) => system_goal(client, system, size_ls).await?,
        (None, Some(point)) => {
            options.check_destination(from.solar_system_id, point)?;
            let here = from.position.context("ship position unavailable")?;
            let way_m = norm(sub(point, here));
            if way_m < MULTIHOP_LEAP_MIN_M {
                let flight = fly_instead_of_cast(client, point, way_m, ctx.baseline_hull_damage, options);
                return Box::pin(flight).await;
            }
            Goal { label: "point".into(), system_id: from.solar_system_id, to: Place::Point(point) }
        }
        _ => bail!("laid_cast requires either system or point"),
    };
    let to_system = matches!(goal.to, Place::System { .. });
    if to_system && goal.system_id == from.solar_system_id {
        return Ok(json!({"destination": goal.label, "already_there": true, "legs": 0}));
    }
    // A step that is run again after its client lost the server may find its cast still under way, or over,
    // with the jump to the other system yet to come. The game keeps the record of the last cast, also when the
    // ship has come back since.
    let before = client.call("get_cast_status", json!({})).await?;
    let last = &before["arrival"];
    let looks = match parse_cast_status(&before) {
        Some(cast) if cast.under_way() => LOOKS,
        _ if to_system && last["solar_system_id"] == goal.system_id => JUMP_LOOKS,
        _ => 0,
    };
    if looks == 0 || !comes_down(client, &goal, &from, last, looks, ctx).await? {
        from = come_to_rest(client, ctx).await?;
        from = lay(client, &goal, from, along, ctx).await?;
        if !comes_down(client, &goal, &from, last, LOOKS, ctx).await? {
            bail!("laid cast to {} failed: the ship did not get there", goal.label);
        }
    }
    surroundings_listed(client, options).await;
    let status = client.call("get_cast_status", json!({})).await?;
    let landed = parse_cast_status(&status).context("malformed get_cast_status reply")?;
    let failure = landing_failure(client, &landed).await;
    emit_cast_completed_decision(
        client,
        &goal.label,
        from.position,
        Some(from.solar_system_id),
        None,
        to_system.then_some(goal.system_id),
        landed.arrival_outcome.as_deref().unwrap_or("arrived"),
        options,
    )
    .await;
    if let Some(reason) = failure {
        bail!("cast landing failed for {}: {reason}", goal.label);
    }
    let around = ships(client).await?;
    if let Some(missing) = along.iter().find(|name| !around.iter().any(|ship| ship.0 == **name)) {
        bail!("{missing} {LEFT_BEHIND} to {}", goal.label);
    }
    let torches_left = count_cargo_qty(client, TORCH).await?;
    Ok(json!({"destination": goal.label, "along": along, "torches_left": torches_left, "legs": 1}))
}

async fn system_goal(
    client: &mut impl GhostClient,
    system: &str,
    size_ls: Option<f64>,
) -> Result<Goal> {
    let map = client.call("get_map_info", json!({"system": system})).await?;
    let system_id = map["system_id"].as_u64().with_context(|| format!("the map has no id for {system}"))?;
    let label = map["title"].as_str().unwrap_or(system).to_owned();
    // The map lists what is in a system once the pilot has been there. Until then it guesses the size.
    let was_visited = map["celestials"].as_array().is_some_and(|listed| !listed.is_empty());
    let size_m = if was_visited {
        Some(system_size_m(&map).with_context(|| format!("the map gives no size for {system}"))?)
    } else {
        size_ls.filter(|size| *size > 0.0).map(|size| size * LIGHT_SECOND_M)
    };
    Ok(Goal { label, system_id, to: Place::System { size_m } })
}

/// How far a system's outermost Stargate is from its star, which the map shows in light seconds. The system
/// goes on to 2.5 times that: from there on a quote asks for the power of a cast to another star.
fn system_size_m(map: &Value) -> Option<f64> {
    let mut chips = map["header"].as_array()?.iter().filter_map(|chip| chip["text"].as_str());
    let light_seconds = chips.find_map(|text| text.strip_suffix(" LS"))?;
    light_seconds.replace(',', "").parse::<f64>().ok().map(|seconds| seconds * LIGHT_SECOND_M)
}

/// Lays the Torches round the ship at rest, once all is known that has to be before they are gone. Flies aside
/// first when something is in the line of the cast. Returns the state of the ship at the place where it laid them.
async fn lay(
    client: &mut impl GhostClient,
    goal: &Goal,
    mut from: SafetySnapshot,
    along: &[String],
    ctx: &mut ExecContext<'_>,
) -> Result<SafetySnapshot> {
    let label = &goal.label;
    let mut left: Vec<Vec3> = Vec::new();
    let order = loop {
        let (order, is_clear) = ready_to_lay(client, goal, &from, along, ctx).await?;
        if is_clear {
            break order;
        }
        if !along.is_empty() {
            bail!(
                "laid cast to {label} refused: something is in its line, and {} would stay behind when the ship \
                 flies aside",
                along.join(", ")
            );
        }
        if left.len() == FLIGHTS_ASIDE {
            bail!("laid cast to {label} refused: something is in its line, also {LONGEST_LOOK_M:.0} m to two sides");
        }
        let here = from.position.context("ship position unavailable")?;
        from = fly_aside(client, here, left.last().copied(), ctx).await?;
        left.push(here);
    };
    let laid = client.call("deploy_cast", order).await?;
    let count = laid["lanterns"].as_array().map_or(0, Vec::len);
    if count < TORCHES {
        let _ = client.call("cast_abort", json!({})).await;
        bail!("laid cast to {label} aborted: the game laid {count} of {TORCHES} Torches");
    }
    Ok(from)
}

/// Flies as far as the game looks, the free way that is most square to all that stands around the ship and to the
/// way it came from the place `before`.
async fn fly_aside(
    client: &mut impl GhostClient,
    here: Vec3,
    before: Option<Vec3>,
    ctx: &mut ExecContext<'_>,
) -> Result<SafetySnapshot> {
    let Around { free, mut blocked, .. } = look_around(client, LONGEST_LOOK_M).await?;
    blocked.extend(before.and_then(|before| normalize(sub(here, before))));
    let along_one = |way: &Vec3| blocked.iter().map(|other| dot(*way, *other).abs()).fold(0.0, f64::max);
    let aside = free.into_iter().min_by(|a, b| along_one(a).total_cmp(&along_one(b)));
    let place = add(here, scale(aside.context("no way around the ship is free")?, LONGEST_LOOK_M));
    if let Some(ref sink) = ctx.options.log {
        sink.write("decision", "cast_way_blocked", json!({"via": place}));
    }
    travel_point_multihop(client, place, ASIDE_GAP_M, ctx).await?;
    come_to_rest(client, ctx).await
}

/// Checks what has to be known before the Torches are gone. Returns the order that lays them, and whether nothing
/// is in the line of the cast.
async fn ready_to_lay(
    client: &mut impl GhostClient,
    goal: &Goal,
    from: &SafetySnapshot,
    along: &[String],
    ctx: &mut ExecContext<'_>,
) -> Result<(Value, bool)> {
    let label = &goal.label;
    let torches = count_cargo_qty(client, TORCH).await?;
    if torches < TORCHES as f64 {
        bail!("laid cast to {label} refused: it takes {TORCHES} Cast Torches, and the hold has {torches:.0}");
    }
    let (order, room_m) = match goal.to {
        // Down at least half way nearer to the point.
        Place::Point([x, y, z]) => {
            let way_m = norm(sub([x, y, z], from.position.context("ship position unavailable")?));
            (json!({"target_id": 0, "x": x, "y": y, "z": z, "distance": way_m}), way_m / 2.0)
        }
        // A cast to a star aims before it: four landings give 1.8 sizes, and the system ends at 2.5. So the
        // ship has about one size of room.
        Place::System { size_m: Some(size_m) } => (json!({"target_id": goal.system_id}), size_m),
        Place::System { size_m: None } => bail!(
            "laid cast to {label} refused: its size is unknown. The star map only guesses it until the pilot has \
             been there, and two such guesses were 2 and 14 times too large. Give the real size in `size_ls`"
        ),
    };
    let (quoted_m, is_clear) = quoted_scatter(client, &order, label, ctx).await?;
    let scatter_m = SCATTER_PER_QUOTED * quoted_m;
    let chance = chance_within(room_m, scatter_m);
    if chance < SURE {
        bail!(
            "laid cast to {label} refused: with a scatter of {scatter_m:.1e} m, the chance to come down within \
             the {room_m:.1e} m it has is {:.0}%",
            chance * 100.0
        );
    }
    let left = torches - TORCHES as f64;
    if matches!(goal.to, Place::System { .. }) {
        check_way_back(client, goal, from, scatter_m, left, ctx.options).await?;
    }
    check_company(client, label, along).await?;
    if is_clear && let Some(ref sink) = ctx.options.log {
        let plan = json!({"destination": label, "scatter_m": scatter_m, "room_m": room_m, "chance": chance,
            "torches_left": left, "along": along});
        sink.write("decision", "laid_cast", plan);
    }
    Ok((order, is_clear))
}

/// The scatter the game quotes for a laid cast, and whether nothing is in its line. Waits until a cast with a clear
/// line can go, which the Emitters take some time for after the last one.
async fn quoted_scatter(
    client: &mut impl GhostClient,
    order: &Value,
    label: &str,
    ctx: &mut ExecContext<'_>,
) -> Result<(f64, bool)> {
    let mut args = order.clone();
    args["lanterns"] = json!(TORCHES);
    let poll = ctx.options.poll_interval;
    let mut patience = Patience::new(LOOKS, poll);
    loop {
        ctx.look(client, "preparing a laid cast").await?;
        let reply = client.call("get_cast_quote", args.clone()).await?;
        let quote = parse_cast_quote(&reply).context("malformed get_cast_quote reply")?;
        let verdict = match order["distance"].is_null() {
            true => evaluate_cast_quote(&quote, SURE),
            false => evaluate_hop_quote(&quote, SURE, false),
        };
        let is_clear = match verdict {
            CastQuoteVerdict::Ready => true,
            CastQuoteVerdict::LowArrivalRisk { .. } => false,
            // The ship can fly aside while they settle.
            CastQuoteVerdict::WaitSettle { .. } if quote.arrival < SURE => false,
            CastQuoteVerdict::WaitSettle { seconds } | CastQuoteVerdict::WaitCooldown { seconds }
                if patience.wait(client, &[], due_in(seconds, poll)).await => continue,
            other => bail!("cast quote refused for {label}: {other:?}"),
        };
        let quoted_m = reply["landing_spread"].as_f64().context("the quote gives no landing_spread")?;
        return Ok((quoted_m, is_clear));
    }
}

/// The chance that a cast comes down within `room_m` of its aim. Over 224 fitted casts, the distances followed
/// this from the quoted scatter.
fn chance_within(room_m: f64, scatter_m: f64) -> f64 {
    1.0 - (-(room_m / scatter_m).powi(2)).exp()
}

/// Refuses a cast to a system the ship might not get back from: without a known route of Stargates, or Torches
/// that would reach this system as surely, and without the fuel for the way.
async fn check_way_back(
    client: &mut impl GhostClient,
    goal: &Goal,
    from: &SafetySnapshot,
    scatter_m: f64,
    torches_left: f64,
    options: &RunOptions,
) -> Result<()> {
    let (label, policy) = (&goal.label, &options.fuel_policy);
    if options.exempt_from_bingo || policy.home_system_id == Some(goal.system_id) {
        return Ok(());
    }
    let known = client.call("list_known_systems", json!({"query": label})).await?;
    let mut systems = known["systems"].as_array().into_iter().flatten();
    if !systems.any(|system| system["id"] == goal.system_id && system["stargate_jumps"].is_u64()) {
        let here = client.call("get_map_info", json!({"system": ""})).await?;
        let chance = chance_within(system_size_m(&here).unwrap_or(0.0), scatter_m);
        if torches_left < TORCHES as f64 || chance < SURE {
            bail!(
                "laid cast to {label} refused: no way back is known, neither by Stargates nor with the \
                 {torches_left:.0} Torches left, which take {TORCHES} and hit this system with a chance of {:.0}%",
                chance * 100.0
            );
        }
    }
    let casts = policy.estimate_return_casts(goal.system_id, None, false);
    let per_cast_kg = policy.effective_per_cast_kg();
    ensure_fuel_for_return(client, label, 0.0, per_cast_kg, casts, from.fuel, options).await
}

/// Name and distance of every ship around.
async fn ships(client: &mut impl GhostClient) -> Result<Vec<(String, f64)>> {
    let listed = client.call("list_ships", json!({})).await?;
    let ships = listed["ships"].as_array().into_iter().flatten().map(|ship| {
        let name = ship["name"].as_str().or_else(|| ship["type_name"].as_str()).unwrap_or("a ship");
        (name.to_owned(), ship["distance"].as_f64().unwrap_or(0.0))
    });
    Ok(ships.collect())
}

/// Refuses a cast when not exactly the ships in `along` are beside this one.
async fn check_company(client: &mut impl GhostClient, label: &str, along: &[String]) -> Result<()> {
    let mut beside = ships(client).await?;
    beside.retain(|ship| ship.1 < BESIDE_M);
    if let Some((name, distance_m)) = beside.iter().find(|ship| !along.contains(&ship.0)) {
        bail!(
            "laid cast to {label} refused: {name} is {distance_m:.0} m away and might come along. Name it in \
             `along`, or cast from more than {BESIDE_M:.0} m away"
        );
    }
    if let Some(name) = along.iter().find(|name| !beside.iter().any(|ship| ship.0 == **name)) {
        bail!("laid cast to {label} refused: {name} is not within {BESIDE_M:.0} m");
    }
    Ok(())
}

/// Waits until the ship has come down, and returns whether it has within so many `looks`. The step does
/// nothing else for the ship meanwhile: it would miss the cast if it moved, and the cast takes it out of any
/// danger.
async fn comes_down(
    client: &mut impl GhostClient,
    goal: &Goal,
    from: &SafetySnapshot,
    last_arrival: &Value,
    looks: usize,
    ctx: &mut ExecContext<'_>,
) -> Result<bool> {
    let (label, poll) = (&goal.label, ctx.options.poll_interval);
    let mut patience = Patience::new(looks, poll);
    let mut charged = false;
    loop {
        ctx.lease.tick(client).await;
        let ship = client.call("get_ship_state", json!({})).await?;
        if has_come_down(goal, from, &ship) {
            return Ok(true);
        }
        // The game refuses this while it loads the next system.
        let status = client.call("get_cast_status", json!({})).await.unwrap_or_default();
        if let Some(cast) = parse_cast_status(&status) {
            if charged && !cast.charging && cast.phase_name.as_deref() == Some("stopped") {
                bail!("laid cast to {label} failed: the game stopped the charge");
            }
            charged |= cast.charging;
            if cast.arrival_outcome.as_deref() == Some("broke") && status["arrival"] != *last_arrival {
                let reason = landing_failure(client, &cast).await.unwrap_or_default();
                bail!("cast landing failed for {label}: {reason}");
            }
        }
        if !patience.wait(client, &["cast_arrived", "jumped"], poll).await {
            return Ok(false);
        }
    }
}

/// Whether the ship is in the goal's system and no longer where it was. A ship cast to another system first
/// has that system's id and its old ball id and place, then neither of the two, and then new ones.
fn has_come_down(goal: &Goal, from: &SafetySnapshot, ship: &Value) -> bool {
    let moved = parse_vec3(&ship["position"]).is_some_and(|now| {
        parse_id_string(&ship["ball_id"]) != from.ship_ball_id
            || from.position.is_some_and(|before| norm(sub(now, before)) > HOP_MIN_M)
    });
    moved && ship["solar_system_id"] == goal.system_id
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exec::leap_game::LeapGame;
    use crate::overlay::AvoidZone;
    use crate::runner::CAUGHT_BY_OTHERS;
    use std::time::Duration;

    const HERE: Vec3 = [2.0e12, 0.0, 0.0];

    fn options() -> RunOptions {
        RunOptions { poll_interval: Duration::from_secs(1), ..RunOptions::default() }
    }

    /// A ship at rest with six Torches in the hold.
    fn ship() -> LeapGame {
        let mut game = LeapGame::new(HERE, [0.0; 3], 0.0);
        game.laid.torches = 6;
        game
    }

    /// The same ship where a jump leaves it, with the Stargate between it and SYS-B.
    fn beside_a_gate() -> LeapGame {
        let mut game = ship();
        game.gate = Some((add(HERE, [-31_000.0, 0.0, 0.0]), 18_200.0));
        game.laid.star = [-1.0, 0.0, 0.0];
        game
    }

    async fn cast(
        game: &mut LeapGame,
        to: (Option<&str>, Option<Vec3>),
        along: &[&str],
        options: &RunOptions,
    ) -> Result<Value> {
        let along: Vec<String> = along.iter().map(|name| (*name).to_owned()).collect();
        execute_laid_cast(game, to.0, to.1, None, &along, &mut ExecContext::new(0.0, options)).await
    }

    const NEXT: (Option<&str>, Option<Vec3>) = (Some("SYS-B"), None);

    #[tokio::test(start_paused = true)]
    async fn a_laid_cast_ends_when_the_ship_is_in_the_other_system() {
        let mut game = ship();
        game.laid.settled_s = 40.0;
        // What the cast before this one left behind.
        (game.outcome, game.phase) = (Some("broke"), Some("stopped"));
        let done = cast(&mut game, NEXT, &[], &options()).await.unwrap();
        assert_eq!((&done["destination"], &done["torches_left"]), (&json!("SYS-B"), &json!(3.0)));
        let [(laid_s, _, None)] = game.laid.laid[..] else {
            panic!("laid {:?}", game.laid.laid);
        };
        assert!((40.0..41.5).contains(&laid_s), "laid at {laid_s:.1} s");
        assert_eq!(game.jump_stage(), 4);
        assert!(game.time_s - laid_s < 40.0, "took {:.1} s", game.time_s - laid_s);
        assert_eq!((game.fuel_kg, game.casts.len()), (900.0, 0));

        let again = cast(&mut game, NEXT, &[], &options()).await.unwrap();
        assert_eq!((&again["already_there"], game.laid.laid.len()), (&json!(true), 1));

        // Back through a gate, the ship has to be cast there anew.
        game.jumped_s = None;
        let back_s = game.time_s;
        cast(&mut game, NEXT, &[], &options()).await.unwrap();
        assert_eq!((game.laid.laid.len(), game.jump_stage()), (2, 4));
        let after_s = game.laid.laid[1].0 - back_s;
        assert!(after_s < 40.0, "laid again after {after_s:.1} s");
    }

    #[tokio::test(start_paused = true)]
    async fn a_cast_to_a_star_is_refused_before_a_torch_is_gone() {
        type Change = fn(&mut LeapGame, &mut RunOptions);
        let from_home: Change = |_, options| {
            options.fuel_policy.home_system_id = Some(30_000_001);
            options.fuel_policy.per_cast_fuel_kg = Some(170.0);
        };
        let refused: [(&str, Change); 8] = [
            ("takes 3 Cast Torches, and the hold has 2", |game, _| game.laid.torches = 2),
            // A size that the quoted scatter alone would hit with a chance of 97%.
            ("is 19%", |game, _| game.laid.sizes[1] = "8,000 LS"),
            ("is 0%", |game, _| game.laid.scatter_m = 4.4e17),
            ("neither by Stargates nor with the 0 Torches left", |game, _| {
                (game.laid.torches, game.laid.by_gates, game.laid.sizes[0]) = (3, false, "50,000 LS");
            }),
            ("nor with the 3 Torches left, which take 3 and hit this system with a chance of 19%", |game, _| {
                game.laid.by_gates = false;
            }),
            ("below bingo floor 880 kg", from_home),
            ("Barge is 44 m away and might come along", |game, _| game.laid.hulls = vec![("Barge", 44.0)]),
            ("cast quote refused", |game, _| game.laid.settled_s = 1.0e6),
        ];
        for (why, change) in refused {
            let (mut game, mut options) = (ship(), options());
            change(&mut game, &mut options);
            if why.starts_with("below") {
                game.fuel_kg = 800.0;
            }
            let torches = game.laid.torches;
            let err = cast(&mut game, NEXT, &[], &options).await.unwrap_err();
            assert!(format!("{err:#}").contains(why), "{why}: {err:#}");
            assert_eq!((game.laid.laid.len(), game.laid.torches), (0, torches), "{why}");
        }

        let allowed: [Change; 4] = [
            |game, _| (game.laid.by_gates, game.laid.sizes[0]) = (false, "50,000 LS"),
            |game, options| {
                options.fuel_policy.home_system_id = Some(30_000_002);
                (game.laid.torches, game.laid.by_gates, game.fuel_kg) = (3, false, 0.0);
            },
            |game, _| game.laid.hulls = vec![("Barge", 600.0)],
            from_home,
        ];
        for (i, change) in allowed.into_iter().enumerate() {
            let (mut game, mut options) = (ship(), options());
            change(&mut game, &mut options);
            let done = cast(&mut game, NEXT, &[], &options).await;
            assert!(done.is_ok(), "{i}: {done:?}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn the_mission_gives_the_size_of_a_system_only_until_the_pilot_has_been_there() {
        for (visited, on_the_map, size_ls, why) in [
            (false, "50,000.5 LS", None, Some("its size is unknown")),
            (false, "50,000.5 LS", Some(-50_000.0), Some("its size is unknown")),
            (false, "50,000.5 LS", Some(8_000.0), Some("is 19%")),
            (false, "8,000 LS", Some(50_000.0), None),
            (true, "8,000 LS", Some(50_000.0), Some("is 19%")),
            (true, "50,000.5 LS", Some(8_000.0), None),
        ] {
            let (mut game, options) = (ship(), options());
            (game.laid.visited, game.laid.sizes[1]) = (visited, on_the_map);
            let mut ctx = ExecContext::new(0.0, &options);
            let done = execute_laid_cast(&mut game, NEXT.0, NEXT.1, size_ls, &[], &mut ctx).await;
            assert_eq!(game.laid.laid.len(), usize::from(why.is_none()), "{on_the_map} {size_ls:?}: {done:?}");
            if let Some(why) = why {
                assert!(done.unwrap_err().to_string().contains(why));
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_ship_beside_a_gate_flies_across_until_its_line_is_clear() {
        let through = [1.0e12, 0.0, 0.0];
        for (to, settled_s) in [(NEXT, 0.0), (NEXT, 100.0), ((None, Some(through)), 0.0)] {
            let mut game = beside_a_gate();
            (game.laid.settled_s, game.laid.scatter_m) = (settled_s, 104_000.0);
            cast(&mut game, to, &[], &options()).await.unwrap();
            let [(laid_s, speed_mps, _)] = game.laid.laid[..] else {
                panic!("laid {:?}", game.laid.laid);
            };
            assert!(laid_s < settled_s.max(80.0) + 1.5, "laid at {laid_s:.1} s");
            assert!(speed_mps < 2.0, "laid at {speed_mps:.1} m/s");
            let [(_, [x, ..])] = game.released[..] else {
                panic!("leapt {:?}", game.released);
            };
            assert!((x - HERE[0]).abs() < 1_000.0, "flew {:.0} m away from the gate", x - HERE[0]);
        }

        let mut game = beside_a_gate();
        game.laid.star = [1.0, 0.0, 0.0];
        cast(&mut game, NEXT, &[], &options()).await.unwrap();
        assert!(game.flown_from.is_empty(), "the line was clear");
    }

    #[tokio::test(start_paused = true)]
    async fn a_ship_flies_aside_twice_before_the_cast_is_refused() {
        // Square to the way the ship takes first, so that this alone does not clear it.
        let star = normalize([1.0, 1.0, 0.0]).unwrap();
        for (radius_m, laid) in [(60_000.0, 1), (80_000.0, 0)] {
            let mut game = ship();
            (game.laid.star, game.cover) = (star, Some((add(HERE, scale(star, 100_000.0)), radius_m)));
            let done = cast(&mut game, NEXT, &[], &options()).await;
            assert_eq!((game.laid.laid.len(), game.engaged.len()), (laid, 2), "{radius_m} m: {done:?}");
            if laid == 0 {
                let err = done.unwrap_err().to_string();
                assert!(err.contains("in its line, also 50000 m to two sides"), "{err}");
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_ship_does_not_fly_aside_from_a_hull_that_should_come_along() {
        let mut game = beside_a_gate();
        game.laid.hulls = vec![("Barge", 15.0)];
        let err = cast(&mut game, NEXT, &["Barge"], &options()).await.unwrap_err();
        assert!(err.to_string().contains("Barge would stay behind"), "{err}");
        assert_eq!((game.laid.torches, game.flown_from.len()), (6, 0));
    }

    #[tokio::test(start_paused = true)]
    async fn a_named_hull_has_to_be_there_before_and_after_the_cast() {
        for (distance_m, laid, why) in [
            (15.0, 1, None),
            (44.0, 1, Some("Barge did not come along to SYS-B")),
            (700.0, 0, Some("Barge is not within 500 m")),
        ] {
            let mut game = ship();
            game.laid.hulls = vec![("Barge", distance_m)];
            let done = cast(&mut game, NEXT, &["Barge"], &options()).await;
            assert_eq!(game.laid.laid.len(), laid, "{distance_m} m");
            match why {
                None => assert_eq!(done.unwrap()["along"], json!(["Barge"])),
                Some(why) => assert!(done.unwrap_err().to_string().contains(why)),
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_laid_cast_that_fails_says_why() {
        for (fails, why, within_s) in [
            (Some("stopped"), "the game stopped the charge", 8.0),
            (Some("broke"), "cast landing failed for SYS-B", 26.0),
            (None, "the game laid 1 of 3 Torches", 3.0),
        ] {
            let mut game = ship();
            game.laid.fails = fails;
            if fails.is_none() {
                game.laid.lays = 1;
            }
            let err = cast(&mut game, NEXT, &[], &options()).await.unwrap_err();
            assert!(format!("{err:#}").contains(why), "{err:#}");
            assert_eq!((game.laid.laid.len(), game.aborts), (1, usize::from(fails.is_none())), "{why}");
            assert!(game.time_s - game.laid.laid[0].0 < within_s, "{why} at {:.1} s", game.time_s);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_laid_cast_within_the_system_takes_neither_fuel_nor_a_way_back() {
        let there = [2.0e12, 0.0, 1.0e12];
        let to = (None, Some(there));
        let mut options = options();
        options.fuel_policy.home_system_id = Some(30_000_001);
        let mut game = ship();
        (game.laid.scatter_m, game.fuel_kg, game.laid.torches) = (104_000.0, 0.0, 3);
        game.velocity = [0.0, 0.0, 70.0];
        cast(&mut game, to, &[], &options).await.unwrap();
        assert_eq!((game.position, game.laid.torches), (there, 0));
        assert!(game.laid.laid[0].1 < 2.0, "laid at {:.1} m/s", game.laid.laid[0].1);

        // A scatter quoted as a quarter of the way is the whole way in fact.
        let mut game = ship();
        game.laid.scatter_m = 0.25e12;
        let err = cast(&mut game, to, &[], &options).await.unwrap_err();
        assert!(err.to_string().contains("refused"), "{err}");

        let mut game = ship();
        (game.laid.scatter_m, game.locus) = (104_000.0, Some((there, false)));
        let err = cast(&mut game, to, &[], &options).await.unwrap_err();
        assert!(err.to_string().contains(CAUGHT_BY_OTHERS), "{err}");

        let mut game = ship();
        cast(&mut game, (None, Some([2.0e12, 0.0, 9_000.0])), &[], &options).await.unwrap();
        assert_eq!((game.laid.torches, game.flown_from.len()), (6, 1), "near enough to fly");

        let system = Some(30_000_001);
        options.avoid_zones =
            vec![AvoidZone { name: "a trap".into(), solar_system_id: system, position: there, radius_m: 1.0e6 }];
        let mut game = ship();
        game.laid.scatter_m = 104_000.0;
        cast(&mut game, to, &[], &options).await.unwrap_err();
        assert_eq!(game.laid.torches, 6, "laid for a place to stay away from");
    }

    #[tokio::test(start_paused = true)]
    async fn a_step_that_runs_again_waits_for_the_cast_it_laid_before() {
        for later_s in [2.0, 24.0] {
            let mut game = ship();
            game.laid.visited = false;
            game.call("deploy_cast", json!({"target_id": 30_000_002})).await.unwrap();
            game.pass(later_s).await;
            cast(&mut game, NEXT, &[], &options()).await.unwrap();
            assert_eq!((game.laid.laid.len(), game.jump_stage()), (1, 4), "after {later_s} s");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_lost_connection_ends_the_step_and_not_the_cast() {
        let mut game = ship();
        game.lost_s = 10.0;
        let err = cast(&mut game, NEXT, &[], &options()).await.unwrap_err();
        assert!(format!("{err:#}").contains("No character is in session"), "{err:#}");
        assert!(game.time_s < 12.0, "after {:.1} s", game.time_s);
        assert_eq!(game.aborts, 0);
    }
}

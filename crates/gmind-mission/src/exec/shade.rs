//! Where the ship finds shade, and the way there.

use crate::exec::ExecContext;
use crate::exec::nav::{NoWay, TRAVEL_MAX_M, fly_into_shade, fly_point};
use crate::exec::pace::{FIRST_OBJECT, Patience, SOON, up_to};
use crate::resolve::{SHADE_GAP_M, compute_anti_sun_shade_point};
use crate::runner::RunOptions;
use crate::safety::{CRAFT_VERIFIED_SHADE_K, SHADE_STANDOFF_M, SafetySnapshot, build_live_world_state, see_company};
use anyhow::Result;
use ghost_world::safety_filter::{LiveOccluder, SafetyCalibration, WorldState, eligible_occluders};
use ghost_world::shapes::{Vec3, norm, sub};
use gmind_client::GhostClient;
use serde_json::{Value, json};

const DOING: &str = "seeking shade";
/// After so many flights the ship gives up.
const MAX_FLIGHTS: usize = 16;

/// A place in shade.
#[derive(Debug)]
pub(crate) struct Shade {
    pub point: Vec3,
    /// The body that it is behind, unless only the atlas knows the place.
    pub behind: Option<String>,
}

/// The shade that `ws` knows of within the reach of a flight: the nearest first, but places in a kill zone last.
fn known_shades(ws: &WorldState) -> Vec<Shade> {
    shades(ws, |point, _| point)
}

/// Where the ship gets into each of them, in the same order.
pub(crate) fn ways_into_shade(ws: &WorldState) -> Vec<Vec3> {
    shades(ws, |point, body| ws.way_into_shade(point, body)).into_iter().map(|shade| shade.point).collect()
}

fn shades(ws: &WorldState, place: impl Fn(Vec3, Option<&LiveOccluder>) -> Vec3) -> Vec<Shade> {
    let bodies = eligible_occluders(ws, &SafetyCalibration::default()).into_iter();
    let bodies = bodies.map(|(body, point, in_zone, _)| {
        (in_zone, Shade { point: place(point, Some(body)), behind: Some(body.ball_id.clone()) })
    });
    // (the atlas gives none that is in one)
    let remembered = ws.atlas_shades.iter().map(|&point| (false, Shade { point: place(point, None), behind: None }));
    let way_m = |shade: &Shade| norm(sub(shade.point, ws.rests()));
    let mut shades: Vec<(bool, Shade)> = bodies.chain(remembered).collect();
    shades.retain(|(_, shade)| way_m(shade) <= TRAVEL_MAX_M && !ws.gives_no_shade(shade.point));
    shades.sort_by(|(zone_a, a), (zone_b, b)| zone_a.cmp(zone_b).then(way_m(a).total_cmp(&way_m(b))));
    shades.into_iter().map(|(_, shade)| shade).collect()
}

/// The nearest shade within `radius_m` where the players around the ship leave it safe enough to stay.
pub(crate) async fn find_shade(
    client: &mut impl GhostClient,
    snap: &SafetySnapshot,
    radius_m: Option<f64>,
    options: &RunOptions,
) -> Option<Shade> {
    let (here, system) = (snap.position?, snap.solar_system_id);
    let mut ws = Box::pin(build_live_world_state(client, snap, &options.overlay.avoid_zones)).await;
    options.add_known_shade(system, &mut ws);
    let company = Box::pin(see_company(client, snap, &options.limits)).await;
    known_shades(&ws).into_iter().find(|shade| {
        radius_m.is_none_or(|radius_m| norm(sub(shade.point, here)) <= radius_m)
            && options.check_destination(system, shade.point).is_ok()
            && company.as_ref().is_none_or(|company| !company.danger_at(shade.point).must_leave())
    })
}

/// What [`seek_shade`] would do from where the ship is.
pub(crate) async fn preview(
    client: &mut impl GhostClient,
    snap: &SafetySnapshot,
    radius_m: Option<f64>,
    options: &RunOptions,
) -> Value {
    if snap.external_k < CRAFT_VERIFIED_SHADE_K {
        return json!({"action": "already_shaded", "external_k": snap.external_k});
    }
    let shade = find_shade(client, snap, radius_m, options).await;
    let way_m = shade.as_ref().zip(snap.position).map(|(shade, here)| norm(sub(shade.point, here)).round());
    let (point, behind) = shade.map(|shade| (shade.point, shade.behind)).unzip();
    json!({"action": "fly_to_shade", "shade_point": point, "behind": behind.flatten(), "flight_distance_m": way_m})
}

/// Brings the ship into the shade that [`find_shade`] finds, `clearance_m` behind a body. When it finds no way there, or
/// stands in the sun there after all, it goes on to the next.
pub(crate) async fn seek_shade(
    client: &mut impl GhostClient,
    radius_m: Option<f64>,
    clearance_m: Option<f64>,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    let (options, sunlit_k) = (ctx.options, ctx.limits.sunlit_k);
    let clearance_m = clearance_m.unwrap_or(SHADE_STANDOFF_M);
    let rests = |snap: &SafetySnapshot, flights: usize| {
        json!({"external_k": snap.external_k, "shaded": snap.is_shaded(sunlit_k), "flights": flights})
    };
    let mut why = "the ship knows of none that it can go to".to_owned();
    let mut saw_hot_sun = false;
    for flights in 0..MAX_FLIGHTS {
        let snap = ctx.look(client, DOING).await?;
        saw_hot_sun |= !snap.is_shaded(sunlit_k);
        let accept_k = if saw_hot_sun { sunlit_k } else { CRAFT_VERIFIED_SHADE_K };
        let mut shade = None;
        if snap.external_k >= accept_k {
            shade = find_shade(client, &snap, radius_m, options).await;
            if shade.is_none() && flights == 0 {
                // Just after a landing the bodies around the ship are not listed yet.
                ctx.watch(client, &["object_added"], up_to(FIRST_OBJECT, options.poll_interval), DOING).await?;
                shade = find_shade(client, &snap, radius_m, options).await;
            }
            // Sunlight too weak to heat the ship does it no harm.
            if shade.is_none() && !snap.is_in_mild_sun(sunlit_k) {
                break;
            }
        }
        let Some(Shade { point, behind }) = shade else { return Ok(rests(&snap, flights)) };
        // Already sitting at the nearest shade point in cooling shade (< sunlit_k, e.g. binary-star
        // shade behind a rock after Escape): stay put instead of leaving and blacklisting it.
        if snap.is_shaded(sunlit_k)
            && snap.position.is_some_and(|here| norm(sub(point, here)) <= SHADE_GAP_M + 150.0)
        {
            return Ok(rests(&snap, flights));
        }
        let flown = if let Some(body) = behind {
            let place = compute_anti_sun_shade_point(client, &body, clearance_m).await?;
            fly_into_shade(client, place, clearance_m, SHADE_GAP_M, ctx).await
        } else {
            fly_point(client, point, SHADE_GAP_M, ctx).await
        };
        why = match flown {
            Ok(ref detail) => {
                if detail["external_k"].as_f64().is_some_and(|k| k >= sunlit_k) {
                    saw_hot_sun = true;
                }
                let settle_k = if saw_hot_sun { sunlit_k } else { CRAFT_VERIFIED_SHADE_K };
                let snap = settle(client, settle_k, ctx).await?;
                if snap.external_k < settle_k {
                    return Ok(rests(&snap, flights + 1));
                }
                format!("it was {:.0} K where it should be", snap.external_k)
            }
            Err(err) if err.is::<NoWay>() => format!("{err:#}"),
            Err(err) => return Err(err),
        };
        options.no_shade.add(client, options.active_goal_id.as_deref(), &snap, point, &why);
    }
    Err(NoWay(format!("found no shade: {why}")).into())
}

/// Waits after a flight until the ship is in shade (`external_k < accept_k`) or at rest. The game
/// calls a flight over while the ship still does up to 27 m/s.
async fn settle(
    client: &mut impl GhostClient,
    accept_k: f64,
    ctx: &mut ExecContext<'_>,
) -> Result<SafetySnapshot> {
    let options = ctx.options;
    let mut patience = Patience::new(options.max_flight_polls, options.poll_interval);
    loop {
        let snap = ctx.look(client, DOING).await?;
        let is_there = snap.external_k < accept_k || snap.speed < 1.0;
        if is_there || !patience.wait(client, &["came_to_rest"], SOON.min(options.poll_interval)).await {
            return Ok(snap);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exec::leap_game::LeapGame;
    use crate::overlay::AvoidZone;
    use crate::runner::run_mission;
    use crate::step::parse_mission_str;
    use ghost_world::atlas::Atlas;

    const HERE: Vec3 = [500_000.0, 0.0, 0.0];

    /// A ship in the sun with a rock of 60 m at each of the places `off_m` to its side, which casts its shadow along x.
    fn beside_rocks(off_m: [f64; 2]) -> LeapGame {
        let mut game = LeapGame::with_small_rock();
        (game.rock, game.rock_hull, game.sunny_k) = (Some(([HERE[0], 0.0, off_m[0]], 60.0)), None, 200.0);
        game.others = vec![("rock-2", [HERE[0], 0.0, off_m[1]], 60.0)];
        game
    }

    /// Runs one `shade` step with these fields, and tells what it has found.
    async fn seek(game: &mut LeapGame, fields: &str, options: &RunOptions) -> Result<Value> {
        let steps = parse_mission_str(&format!(r#"[{{"do": "shade"{fields}}}]"#))?;
        let report = Box::pin(run_mission(game, &steps, options)).await?;
        Ok(report.steps[0].detail.clone())
    }

    /// An atlas that remembers one shade, `off_m` to the side of the ship.
    fn atlas_with(game: &LeapGame, off_m: f64) -> Atlas {
        let shade = json!({"point": [HERE[0] + 120.0, 0.0, off_m], "external_k": 2.7, "verified_ms": 1});
        let mut atlas = Atlas::default();
        atlas.system_mut(game.system_id()).record_verified_shade(serde_json::from_value(shade).unwrap());
        atlas
    }

    fn zone_at(off_m: f64) -> RunOptions {
        let position = [HERE[0], 0.0, off_m];
        let zone = AvoidZone { name: "Ambush".into(), solar_system_id: None, position, radius_m: 1_000.0 };
        RunOptions::out_of(vec![zone])
    }

    #[test]
    fn a_ship_gets_into_shade_well_behind_the_body_nearest_to_where_it_comes_to_rest() {
        let rock = |id: &str, off_m: f64| LiveOccluder {
            ball_id: id.into(),
            name: id.into(),
            pos: [HERE[0], 0.0, off_m],
            radius_m: 200.0,
            despawnable: false,
            is_decor: false,
            exact_shade_point: None,
        };
        for (speed_mps, ends_m) in [(0.0, -20_000.0), (6_000.0, 40_000.0)] {
            let occluders = vec![rock("beside", -20_000.0), rock("ahead", 40_000.0)];
            let ws = WorldState { pos: HERE, vel: [0.0, 0.0, speed_mps], occluders, ..WorldState::default() };
            let ways = ways_into_shade(&ws);
            assert_eq!(ways.len(), 2, "{ways:?}");
            let [x, _, z] = ways[0];
            // (the place lies on the line from the star through the rock)
            assert!((z - ends_m).abs() < 0.02 * ends_m.abs() && x >= HERE[0] + 2_000.0, "{speed_mps} m/s: {ways:?}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn the_ship_goes_to_the_nearest_shade_that_is_open_to_it() {
        let beside = |name, y: f64| (name, [HERE[0] + 1_000.0, y, 20_000.0], [0.0; 3]);
        type Change = fn(&mut LeapGame);
        let as_it_is: Change = |_| {};
        for (tag, off_m, change, options, flights, ends_m) in [
            ("nearest", [2_000.0, -4_000.0], as_it_is, RunOptions::default(), 1, 2_000.0),
            ("by Leap", [300_000.0, -600_000.0], as_it_is, RunOptions::default(), 1, 300_000.0),
            ("no way", [2_000.0, -4_000.0], |game| game.blocked = 1, RunOptions::default(), 2, -4_000.0),
            ("avoided", [2_000.0, -4_000.0], as_it_is, zone_at(2_000.0), 1, -4_000.0),
            ("near a zone", [20_000.0, -30_000.0], as_it_is, zone_at(26_000.0), 1, -30_000.0),
        ] {
            let mut game = beside_rocks(off_m);
            change(&mut game);
            let found = seek(&mut game, "", &options).await.unwrap();
            assert_eq!((&found["flights"], &found["shaded"]), (&json!(flights), &json!(true)), "{tag}: {found}");
            assert!(game.shaded() && (game.position[2] - ends_m).abs() < 60.0, "{tag}: {:?}", game.position);
        }
        // Players beside the nearest.
        let mut game = beside_rocks([20_000.0, -30_000.0]);
        game.players = vec![beside("First", 1_500.0), beside("Second", -1_500.0)];
        seek(&mut game, "", &RunOptions::default()).await.unwrap();
        assert!(game.shaded() && game.position[2] < -29_000.0, "{:?}", game.position);
    }

    #[tokio::test(start_paused = true)]
    async fn a_place_that_is_in_the_sun_after_all_is_left_for_the_next_and_remembered() {
        let mut game = LeapGame::with_deceptive_rock();
        (game.sunny_k, game.others) = (200.0, vec![("rock-2", [HERE[0], 0.0, -4_000.0], 60.0)]);
        let options = RunOptions::default();
        let found = seek(&mut game, "", &options).await.unwrap();
        assert_eq!((&found["flights"], game.shaded()), (&json!(2), true), "{found}");
        // The next search goes there at once.
        (game.position, game.velocity) = (HERE, [0.0; 3]);
        let found = seek(&mut game, "", &options).await.unwrap();
        assert_eq!((&found["flights"], game.shaded()), (&json!(1), true), "{found}");
        // The atlas remembers a place where no body stands any more.
        let mut game = beside_rocks([-6_000.0, 9e9]);
        let options = RunOptions { atlas: Some(atlas_with(&game, 3_000.0)), ..RunOptions::default() };
        let found = seek(&mut game, "", &options).await.unwrap();
        assert_eq!((&found["flights"], game.shaded()), (&json!(2), true), "{found}");
    }

    #[tokio::test(start_paused = true)]
    async fn a_ship_that_still_coasts_into_shade_is_not_judged_before_it_is_there() {
        let mut game = LeapGame::with_small_rock();
        (game.sunny_k, game.arrives_mps) = (200.0, 27.0);
        let found = seek(&mut game, "", &RunOptions::default()).await.unwrap();
        assert_eq!((&found["flights"], game.shaded()), (&json!(1), true), "{found}");
    }

    #[tokio::test(start_paused = true)]
    async fn the_fields_of_the_step_say_how_far_it_looks_and_how_near_the_body_it_goes() {
        let options = RunOptions::default();
        let mut game = beside_rocks([5_000.0, -9_000.0]);
        let refused = seek(&mut game, r#", "radius": 4000"#, &options).await.unwrap_err();
        assert!(format!("{refused:#}").contains("knows of none"), "{refused:#}");
        assert!(game.flown_from.is_empty());
        for (fields, behind_m) in [("", 60.0), (r#", "radius": 6000, "clearance": 700"#, 700.0)] {
            let mut game = beside_rocks([5_000.0, -9_000.0]);
            seek(&mut game, fields, &options).await.unwrap();
            let off_m = norm(sub(game.position, [HERE[0] + 60.0 + behind_m, 0.0, 5_000.0]));
            assert!(off_m < 60.0, "{fields}: {:?}", game.position);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn without_shade_only_a_strong_sun_fails_the_step() {
        let nowhere = [9e9, -9e9];
        for (sun_k, ends_well) in [(560.0, false), (250.0, true)] {
            let mut game = beside_rocks(nowhere);
            game.sun_k = sun_k;
            // No flight reaches the shade that the atlas remembers here.
            let options = RunOptions { atlas: Some(atlas_with(&game, 3e9)), ..RunOptions::default() };
            let ended = seek(&mut game, "", &options).await;
            assert_eq!(ended.is_ok(), ends_well, "{sun_k} K: {ended:?}");
            assert!(game.flown_from.is_empty());
        }
        // Just after a landing the game does not list the bodies around the ship yet.
        let mut game = beside_rocks(nowhere);
        game.news = vec![(0.6, "object_added")];
        game.later = vec![(0.6, |game| game.others.push(("rock-3", [HERE[0], 0.0, 3_000.0], 60.0)))];
        let found = seek(&mut game, "", &RunOptions::default()).await.unwrap();
        assert_eq!((&found["flights"], game.shaded()), (&json!(1), true), "{found}");
    }

    #[tokio::test(start_paused = true)]
    async fn the_ship_goes_into_shade_that_only_the_atlas_knows() {
        // Also where the sun is too weak to heat the ship.
        for sun_k in [560.0, 250.0] {
            let mut game = beside_rocks([9e9, -9e9]);
            game.sun_k = sun_k;
            game.others.push(("hidden", [HERE[0], 0.0, 3_000.0], 60.0));
            let options = RunOptions { atlas: Some(atlas_with(&game, 3_000.0)), ..RunOptions::default() };
            let found = seek(&mut game, "", &options).await.unwrap();
            assert_eq!((&found["flights"], game.shaded()), (&json!(1), true), "{sun_k} K: {found}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_hot_ship_settles_in_binary_star_cooling_shade_without_flying_back_into_sun() {
        // Binary-star cooling shade: direct sun is 457.8 K, behind a rock external_k drops to
        // 178.2 K (< sunlit_k 300 K, still > 50 K). Must accept it on the first flight, never
        // blacklist it in no_shade, and stay put if `shade` runs again while already parked there.
        let mut game = beside_rocks([2_000.0, -4_000.0]);
        (game.sun_k, game.sunny_k, game.shade_k) = (457.8, 380.0, 178.2);
        let options = RunOptions::default();
        let found = seek(&mut game, "", &options).await.unwrap();
        assert_eq!((&found["flights"], &found["shaded"]), (&json!(1), &json!(true)), "{found}");
        assert!(game.shaded() && (game.position[2] - 2_000.0).abs() < 60.0, "{:?}", game.position);
        let mut ws = WorldState::default();
        options.no_shade.leave_out(game.system_id(), &mut ws);
        assert!(ws.no_shade.is_empty(), "binary-star shade must not be blacklisted: {:?}", ws.no_shade);

        // Running `shade` again while already stopped in that 178.2 K shade stays put (0 flights).
        let stayed = seek(&mut game, "", &options).await.unwrap();
        assert_eq!((&stayed["flights"], &stayed["shaded"]), (&json!(0), &json!(true)), "{stayed}");
        assert!(game.shaded() && (game.position[2] - 2_000.0).abs() < 60.0, "{:?}", game.position);
    }
}

//! Flights that ships have made, flown again by the whole daemon in simulated sunlight, against a saved baseline.
//!
//! `flown_leaps.json` holds the Leaps, each in a frame of its own: the ship sets out from the origin with the star in the
//! direction of -x, and distances are in metres. `flown_leaps_baseline.json` holds what the daemon makes of them. A
//! change that loses a route, injures the pilot more or takes longer in all fails here. After a change that is
//! meant to do so, or that does better, run the test with `GMIND_ACCEPT_ROUTES=1` and commit the new baseline.

use super::*;
use ghost_world::atlas::AtlasShade;
use gmind_testgame::Sunlight;
use serde::{Deserialize, Serialize};

const STAR_AWAY_M: f64 = 1.5e10;
/// A ship that comes to rest this near to a known point of shade is in it.
const SHADE_REACHES_M: f64 = 700.0;
/// Twice what the longest of these trips takes with a good plan.
const LONGEST_TRIP_S: u64 = 700;
/// How much longer all routes together may take before the test fails.
const SLOWER: f64 = 1.02;

#[derive(Deserialize)]
struct FlownLeap {
    goal: Vec3,
    goal_in_shade: bool,
    start_in_shade: bool,
    sun_k: f64,
    internal_k: f64,
    leap_mps: f64,
    shades: Vec<Vec3>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Outcome {
    /// `None` when the ship does not get there alive.
    trip_s: Option<f64>,
    injuries: f64,
    peak_k: f64,
    /// Why the daemon gave the flight up.
    #[serde(skip_serializing_if = "Option::is_none")]
    refused: Option<String>,
}

async fn fly(number: usize, leap: &FlownLeap) -> Outcome {
    let place = |from_start: Vec3| add([STAR_AWAY_M, 0.0, 0.0], from_start);
    let (start, goal) = (place([0.0; 3]), place(leap.goal));
    let mut known: Vec<Vec3> = leap.shades.iter().map(|&shade| place(shade)).collect();
    known.extend(leap.start_in_shade.then_some(start));
    known.extend(leap.goal_in_shade.then_some(goal));

    let dir = temp_dir(&format!("flown_leap_{number}"));
    let mut sunlight = Sunlight::of(leap.sun_k, start, leap.internal_k);
    sunlight.shades = known.iter().map(|&shade| (shade, SHADE_REACHES_M)).collect();
    sunlight.goal = Some((goal, SHADE_REACHES_M, dir.join("daemon.control.json")));
    let mut atlas = ghost_world::Atlas::default();
    let system = atlas.system_mut(SYS_A);
    system.record_stars(&[[0.0; 3]], 1_000);
    system.frostline_m = Some(sunlight.frostline_m);
    system.shades = known
        .iter()
        .enumerate()
        .map(|(rock, &point)| AtlasShade {
            point,
            occluder_ball_id: format!("rock-{rock}"),
            occluder_type_name: "Asteroid".into(),
            external_k: 2.7,
            verified_ms: 1_000,
            notes: String::new(),
        })
        .collect();
    atlas.save(&dir.join("atlas.json")).unwrap();

    let mut game = LeapGame::new(start, goal, 0.0);
    game.set_leap_speed(leap.leap_mps);
    (game.ship.internal_k, game.sunlight) = (leap.internal_k, Some(sunlight));
    // Waits for room make the trip longer, which is what counts here.
    game.may_wait_s = f64::INFINITY;
    put_on_stack(&dir, &json!([{"do": "travel", "point": goal, "shade": leap.goal_in_shade}]).to_string());
    let (_, log) = Box::pin(watch_session(&mut game, &dir, LONGEST_TRIP_S, None)).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let sunlight = game.sunlight.unwrap();
    let trip_s = sunlight.ended_s.filter(|_| !sunlight.is_deadly()).map(f64::round);
    let error = named(&log, "goal_error").last().map(|error| error["error"].as_str().unwrap_or_default().to_owned());
    Outcome {
        trip_s,
        injuries: sunlight.injuries.floor(),
        peak_k: sunlight.peak_k.round(),
        refused: error.filter(|_| trip_s.is_none()),
    }
}

/// Every route on a paused clock of its own, on as many threads as there are.
fn fly_all(leaps: &[FlownLeap]) -> Vec<Outcome> {
    let threads = std::thread::available_parallelism().map_or(4, |count| count.get().div_ceil(2));
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut flown: Vec<(usize, Outcome)> = std::thread::scope(|scope| {
        let work = || {
            let mut flown = Vec::new();
            loop {
                let number = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(leap) = leaps.get(number) else { return flown };
                let clock = tokio::runtime::Builder::new_current_thread().enable_all().start_paused(true).build().unwrap();
                let flight = std::panic::AssertUnwindSafe(|| clock.block_on(fly(number, leap)));
                let outcome = std::panic::catch_unwind(flight).unwrap_or_else(|why| Outcome {
                    trip_s: None,
                    injuries: 0.0,
                    peak_k: 0.0,
                    refused: Some(why.downcast_ref::<String>().cloned().unwrap_or_else(|| "panicked".into())),
                });
                flown.push((number, outcome));
            }
        };
        let threads: Vec<_> = (0..threads).map(|_| scope.spawn(work)).collect();
        threads.into_iter().flat_map(|thread| thread.join().unwrap()).collect()
    });
    flown.sort_by_key(|(number, _)| *number);
    flown.into_iter().map(|(_, outcome)| outcome).collect()
}

/// What got worse from `before` to `now`, by route.
fn losses(before: &[Outcome], now: &[Outcome]) -> Vec<String> {
    let mut losses = Vec::new();
    let (mut before_s, mut now_s) = (0.0, 0.0);
    let injuries = |flown: &[Outcome]| flown.iter().map(|outcome| outcome.injuries).sum::<f64>();
    let (injuries_before, injuries_now) = (injuries(before), injuries(now));
    if injuries_now > injuries_before * SLOWER {
        losses.push(format!("all routes cost {injuries_now:.0} injuries instead of {injuries_before:.0}"));
    }
    for (number, (was, is)) in before.iter().zip(now).enumerate() {
        // Also where the ship did not get there: a refusal in shade is better than a try that burns the pilot.
        // One more is no loss: macOS rounds a sine otherwise than Linux, which moves a flight by a moment.
        if is.injuries > was.injuries + 1.0 {
            losses.push(format!("route {number} costs {:.0} injuries instead of {:.0}", is.injuries, was.injuries));
        }
        let Some(was_s) = was.trip_s else { continue };
        let Some(is_s) = is.trip_s else {
            losses.push(format!(
                "route {number} is lost ({was_s:.0} s before): peak {:.0} K, {:.0} injuries, {}",
                is.peak_k, is.injuries, is.refused.as_deref().unwrap_or("no error told")
            ));
            continue;
        };
        (before_s, now_s) = (before_s + was_s, now_s + is_s);
    }
    if now_s > before_s * SLOWER {
        losses.push(format!("the routes that both reach take {now_s:.0} s instead of {before_s:.0} s"));
    }
    losses
}

#[test]
fn every_leap_a_ship_has_flown_can_still_be_flown() {
    let leaps: Vec<FlownLeap> = serde_json::from_str(include_str!("flown_leaps.json")).unwrap();
    let flown = fly_all(&leaps);
    let reached: Vec<f64> = flown.iter().filter_map(|outcome| outcome.trip_s).collect();
    let injuries: f64 = flown.iter().map(|outcome| outcome.injuries).sum();
    println!("{} of {} reached in {:.0} s, {injuries:.0} injuries", reached.len(), leaps.len(), reached.iter().sum::<f64>());

    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/session/tests/flown_leaps_baseline.json");
    if std::env::var_os("GMIND_ACCEPT_ROUTES").is_some() {
        let lines: Vec<String> = flown.iter().map(|outcome| serde_json::to_string(outcome).unwrap()).collect();
        std::fs::write(&path, format!("[\n{}\n]\n", lines.join(",\n"))).unwrap();
        return;
    }
    let baseline: Vec<Outcome> = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    assert_eq!(baseline.len(), flown.len());
    let losses = losses(&baseline, &flown);
    assert!(losses.is_empty(), "{} losses against the baseline:\n{}", losses.len(), losses.join("\n"));
}

#[test]
fn a_lost_or_more_harmful_or_slower_route_counts_as_a_loss() {
    let outcome = |trip_s: Option<f64>, injuries: f64| Outcome { trip_s, injuries, peak_k: 400.0, refused: None };
    let before = [outcome(Some(100.0), 0.0), outcome(None, 0.0), outcome(Some(50.0), 2.0)];
    assert_eq!(losses(&before, &before), Vec::<String>::new());
    let now = [outcome(None, 0.0), outcome(None, 9.0), outcome(Some(60.0), 4.0)];
    let told = losses(&before, &now);
    let expected = [
        "all routes cost 13 injuries",
        "route 0 is lost",
        "route 1 costs 9",
        "route 2 costs 4",
        "the routes that both reach take 60 s",
    ];
    assert!(told.len() == expected.len() && told.iter().zip(expected).all(|(told, start)| told.starts_with(start)), "{told:?}");
}

#[tokio::test(start_paused = true)]
async fn every_route_lists_boosters_matching_its_leap_speed_for_planner_and_sim() {
    let leaps: Vec<FlownLeap> = serde_json::from_str(include_str!("flown_leaps.json")).unwrap();
    for (idx, leap) in leaps.iter().enumerate() {
        let mut game = LeapGame::new([STAR_AWAY_M, 0.0, 0.0], add([STAR_AWAY_M, 0.0, 0.0], leap.goal), 0.0);
        game.set_leap_speed(leap.leap_mps);
        let mods = game.call("list_modules", json!({})).await.unwrap();
        let parsed = ghost_world::wire::parse_fitted_modules(&mods);
        assert!(parsed.has_online_leap, "route {idx} must list an online Leap");
        let rel_err = (parsed.estimated_leap_speed_mps - leap.leap_mps).abs() / leap.leap_mps.max(1.0);
        assert!(
            rel_err <= 0.15,
            "route {idx}: listed boosters estimate {:.0} m/s but sim flies at {:.0} m/s (rel_err={rel_err:.2})",
            parsed.estimated_leap_speed_mps,
            leap.leap_mps
        );
        let abilities = game.call("list_abilities", json!({})).await.unwrap();
        let parsed_ab = ghost_world::wire::parse_abilities(&abilities);
        assert!(parsed_ab.leap_usable, "route {idx} must list Leap as usable in list_abilities");
        assert!(
            (ghost_world::wire::parse_fitted_modules(&abilities).estimated_leap_speed_mps
                - parsed.estimated_leap_speed_mps)
                .abs()
                < 1.0,
            "route {idx}: list_abilities boosters differ from list_modules"
        );
        let snap = crate::safety::read_safety_snapshot(&mut game, &SafetyLimits::default()).await.unwrap();
        let ship_params = crate::safety::read_leap_ship_params(&mut game, &snap).await;
        assert!(
            (ship_params.leap_speed_mps - parsed.estimated_leap_speed_mps).abs() < 1.0,
            "route {idx}: planner speed {:.0} m/s differs from listed module speed {:.0} m/s",
            ship_params.leap_speed_mps,
            parsed.estimated_leap_speed_mps
        );
    }
}

//! Flights that ships have made, flown again by the whole daemon in simulated sunlight, against a saved baseline.
//!
//! `flown_leaps.json` holds the Leaps, each in a frame of its own: the ship sets out from the origin with the star in the
//! direction of -x, and distances are in metres. `flown_leaps_baseline.json` holds what the daemon makes of them. A
//! change that loses a route, injures the pilot more or takes longer in all fails here. After a change that is
//! meant to do so, or that does better, run the test with `GMIND_ACCEPT_ROUTES=1` and commit the new baseline. Whatever
//! the baseline says, a route also fails that injures the pilot more than was forecast for its whole trip.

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
/// Per-route slowdown threshold: a single route getting more than this many seconds AND more than
/// `ROUTE_SLOWER_RATIO` slower than the baseline is reported individually.
const ROUTE_SLOWER_MIN_S: f64 = 20.0;
const ROUTE_SLOWER_RATIO: f64 = 1.30;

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
    /// Planner's pre-departure forecast total time (s), if `flight_plan` ran.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    forecast_s: Option<f64>,
    /// Planner's pre-departure forecast Shell injuries, if `flight_plan` ran.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    forecast_injuries: Option<f64>,
    /// Shell injuries forecast for the whole trip, with its escapes ([`total_forecast`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    total_forecast_injuries: Option<f64>,
}

/// The Shell injuries forecast for a whole trip: by its first plan, by each escape when it began, and by the first plan
/// after each escape. The other plans are for legs of a trip that is already counted, and a refused one is not flown.
fn total_forecast(log: &[Value]) -> Option<f64> {
    let mut total: Option<f64> = None;
    let mut plans_anew = true;
    for record in log {
        let payload = &record["payload"];
        let counts = match record["name"].as_str() {
            Some("escape_start") => {
                plans_anew = true;
                true
            }
            Some("flight_plan") if payload["reachable"] != false => std::mem::replace(&mut plans_anew, false),
            _ => false,
        };
        if let Some(injuries) = payload["expected_shell_injuries"].as_f64().filter(|_| counts) {
            *total.get_or_insert(0.0) += injuries;
        }
    }
    total
}

/// The routes that cost over one injury more than was forecast for the whole trip. Without a forecast none is expected.
fn beyond_forecast(flown: &[Outcome]) -> Vec<String> {
    let mut beyond = Vec::new();
    for (number, outcome) in flown.iter().enumerate() {
        let forecast = outcome.total_forecast_injuries.unwrap_or(0.0);
        if outcome.injuries > forecast + 1.0 {
            beyond.push(format!("route {number} costs {:.0} injuries, and {forecast:.1} were forecast", outcome.injuries));
        }
    }
    beyond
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
    put_on_stack(&dir, &json!([{"do": "flight", "to": "point", "point": goal}]).to_string());
    let (_, log) = Box::pin(watch_session(&mut game, &dir, LONGEST_TRIP_S, None)).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let sunlight = game.sunlight.unwrap();
    let trip_s = sunlight.ended_s.filter(|_| !sunlight.is_deadly()).map(f64::round);
    let error = named(&log, "goal_error").last().map(|error| error["error"].as_str().unwrap_or_default().to_owned());
    let plan = named(&log, "flight_plan").first().cloned();
    let forecast_s = plan.as_ref().and_then(|p| {
        let fl = p["total_flight_s"].as_f64()?;
        let cd = p["total_cooldown_s"].as_f64().unwrap_or(0.0);
        Some((fl + cd).round())
    });
    let forecast_injuries = plan.as_ref().and_then(|p| p["expected_shell_injuries"].as_f64());
    Outcome {
        trip_s,
        injuries: sunlight.injuries.floor(),
        peak_k: sunlight.peak_k.round(),
        refused: error.filter(|_| trip_s.is_none()),
        forecast_s,
        forecast_injuries,
        total_forecast_injuries: total_forecast(&log),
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
                    forecast_s: None,
                    forecast_injuries: None,
                    total_forecast_injuries: None,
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
        if is_s > was_s + ROUTE_SLOWER_MIN_S && is_s > was_s * ROUTE_SLOWER_RATIO {
            losses.push(format!(
                "route {number} takes {is_s:.0} s instead of {was_s:.0} s (+{:.0} s, +{:.0}%)",
                is_s - was_s,
                (is_s / was_s.max(1.0) - 1.0) * 100.0
            ));
        }
        (before_s, now_s) = (before_s + was_s, now_s + is_s);
    }
    if now_s > before_s * SLOWER {
        losses.push(format!("the routes that both reach take {now_s:.0} s instead of {before_s:.0} s"));
    }
    losses
}

const FLOWN_LEAPS_EVAL: gmind_testgame::eval_gate::EvalSpec<'static> =
    gmind_testgame::eval_gate::EvalSpec {
        name: "flown_leaps",
        root_crates: &["gmind-nav", "gmind-testgame"],
        extra_paths: &[
            "crates/gmind-mission/Cargo.toml",
            "crates/gmind-mission/src/",
        ],
        exclude_paths: &[
            "crates/gmind-mission/src/session/tests/arbiter.rs",
            "crates/gmind-mission/src/session/tests/creche_routes.rs",
            "crates/gmind-mission/src/session/tests/creche_routes.json",
            "crates/gmind-mission/src/session/tests/creche_routes_baseline.json",
            "crates/gmind-mission/src/session/tests/escape.rs",
            "crates/gmind-mission/src/session/tests/fight.rs",
            "crates/gmind-mission/src/session/tests/machines.rs",
            "crates/gmind-mission/src/session/tests/rounds.rs",
            "crates/gmind-mission/src/session/tests/runs.rs",
            "crates/gmind-mission/src/session/tests/script.rs",
            "crates/gmind-mission/src/spec_tests/",
            "crates/gmind-mission/src/daemon/tests.rs",
            "crates/gmind-mission/src/wire_replay.rs",
        ],
        force_env_vars: &["GMIND_ACCEPT_ROUTES"],
    };

#[test]
fn every_leap_a_ship_has_flown_can_still_be_flown() {
    let workspace_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("gmind-mission lives under crates/gmind-mission");
    gmind_testgame::eval_gate::run_or_skip(&FLOWN_LEAPS_EVAL, workspace_root, || {
        let leaps: Vec<FlownLeap> = serde_json::from_str(include_str!("flown_leaps.json")).unwrap();
        let flown = fly_all(&leaps);
        let reached: Vec<f64> = flown.iter().filter_map(|outcome| outcome.trip_s).collect();
        let injuries: f64 = flown.iter().map(|outcome| outcome.injuries).sum();
        println!(
            "{} of {} reached in {:.0} s, {injuries:.0} injuries",
            reached.len(),
            leaps.len(),
            reached.iter().sum::<f64>()
        );

        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("src/session/tests/flown_leaps_baseline.json");
        if std::env::var_os("GMIND_ACCEPT_ROUTES").is_some() {
            let lines: Vec<String> = flown
                .iter()
                .map(|outcome| serde_json::to_string(outcome).unwrap())
                .collect();
            std::fs::write(&path, format!("[\n{}\n]\n", lines.join(",\n"))).unwrap();
            return;
        }
        let baseline: Vec<Outcome> =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(baseline.len(), flown.len());
        let losses = losses(&baseline, &flown);
        assert!(
            losses.is_empty(),
            "{} losses against the baseline:\n{}",
            losses.len(),
            losses.join("\n")
        );
        let beyond = beyond_forecast(&flown);
        assert!(beyond.is_empty(), "{} routes beyond their forecast:\n{}", beyond.len(), beyond.join("\n"));
    });
}

#[test]
fn a_route_that_costs_over_one_injury_more_than_its_whole_trip_was_forecast_to_is_told() {
    let record = |name: &str, injuries: f64| json!({"name": name, "payload": {"expected_shell_injuries": injuries}});
    let mut refused = record("flight_plan", 50.0);
    refused["payload"]["reachable"] = json!(false);
    let log = [
        refused,
        record("flight_plan", 2.0),
        record("flight_plan", 1.0), // a leg of the first
        record("escape_start", 3.0),
        record("flight_plan", 4.0),
        record("flight_plan", 4.0), // a leg of the second
    ];
    assert_eq!((total_forecast(&log), total_forecast(&[])), (Some(9.0), None));

    let flown = |injuries: f64, total_forecast_injuries: Option<f64>| Outcome {
        trip_s: Some(100.0),
        injuries,
        peak_k: 600.0,
        refused: None,
        forecast_s: None,
        forecast_injuries: Some(2.0),
        total_forecast_injuries,
    };
    let told = beyond_forecast(&[flown(10.0, Some(9.0)), flown(11.0, Some(9.0)), flown(1.0, None), flown(2.0, None)]);
    assert_eq!(
        told,
        ["route 1 costs 11 injuries, and 9.0 were forecast", "route 3 costs 2 injuries, and 0.0 were forecast"]
    );
}

#[test]
fn a_lost_or_more_harmful_or_slower_route_counts_as_a_loss() {
    let outcome = |trip_s: Option<f64>, injuries: f64| Outcome {
        trip_s,
        injuries,
        peak_k: 400.0,
        refused: None,
        forecast_s: None,
        forecast_injuries: None,
        total_forecast_injuries: None,
    };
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

    // Per-route slowdown gate: only routes that are BOTH > 20 s AND > 30% slower are named, even
    // when another faster route hides the regression in the total sum.
    let per_before = [
        outcome(Some(100.0), 0.0), // +25 s (+25% <= 30%): not named
        outcome(Some(30.0), 0.0),  // +15 s (+50%, <= 20 s): not named
        outcome(Some(50.0), 0.0),  // +25 s (+50%, > 20 s and > 30%): named
        outcome(Some(200.0), 0.0), // -80 s faster, hiding the sum regression
    ];
    let per_now = [
        outcome(Some(125.0), 0.0),
        outcome(Some(45.0), 0.0),
        outcome(Some(75.0), 0.0),
        outcome(Some(120.0), 0.0),
    ];
    let per_losses = losses(&per_before, &per_now);
    assert_eq!(per_losses.len(), 1, "only route 2 should trip per-route slowdown: {per_losses:?}");
    assert!(
        per_losses[0].starts_with("route 2 takes 75 s instead of 50 s"),
        "{per_losses:?}"
    );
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

/// Starts in shade, flies to a point in 681 K sun, and remains in the daemon for 900 s.
/// Proves that clearing `planned_flight` on travel completion lets the daemon escape back to shade
/// with 0 Shell injuries instead of staying in the sun until the Shell dies.
async fn assert_escapes_back_to_shade(
    name: &str,
    sun_k: f64,
    away: Vec3,
    leap_mps: f64,
    steps: serde_json::Value,
    rock: Option<(Vec3, f64)>,
) {
    let place = |from_start: Vec3| add([STAR_AWAY_M, 0.0, 0.0], from_start);
    let (start, goal) = (place([0.0; 3]), place(away));
    let dir = temp_dir(&format!(
        "stays_{}",
        name.replace(|c: char| !c.is_alphanumeric(), "_")
    ));
    let mut sunlight = Sunlight::of(sun_k, start, 10.0);
    sunlight.shades = vec![(start, SHADE_REACHES_M)];
    let mut atlas = ghost_world::Atlas::default();
    let system = atlas.system_mut(SYS_A);
    system.record_stars(&[[0.0; 3]], 1_000);
    system.frostline_m = Some(sunlight.frostline_m);
    system.shades = vec![AtlasShade {
        point: start,
        occluder_ball_id: "rock-0".into(),
        occluder_type_name: "Asteroid".into(),
        external_k: 2.7,
        verified_ms: 1_000,
        notes: String::new(),
    }];
    atlas.save(&dir.join("atlas.json")).unwrap();
    let mut game = LeapGame::new(start, goal, 0.0);
    game.set_leap_speed(leap_mps);
    (game.ship.internal_k, game.sunlight) = (10.0, Some(sunlight));
    game.may_wait_s = f64::INFINITY;
    game.rock = rock.map(|(at, r)| (place(at), r));
    put_on_stack(
        &dir,
        &steps.to_string().replace("\"GOAL\"", &json!(goal).to_string()),
    );
    let _ = Box::pin(watch_session(&mut game, &dir, 900, None)).await;
    let _ = std::fs::remove_dir_all(&dir);
    let s = game.sunlight.as_ref().unwrap();
    assert!(
        s.shaded(game.position),
        "{name}: ship must return to shade instead of cooking in sun (dist {:.1} km, peak {:.0} K, inside {:.0} K, injuries {:.1})",
        norm(sub(game.position, start)) / 1e3,
        s.peak_k,
        s.internal_k,
        s.injuries
    );
    assert!(
        s.injuries < 0.5,
        "{name}: ship must return to shade with 0 injuries (got {:.1}, peak {:.0} K)",
        s.injuries,
        s.peak_k
    );
}

#[tokio::test(start_paused = true)]
async fn ship_left_in_hot_sun_after_planned_travel_escapes_back_to_shade() {
    let go = || json!([{"do": "flight", "to": "point", "point": "GOAL"}]);
    let then_wait = || json!([{"do": "flight", "to": "point", "point": "GOAL"}, {"do": "wait", "seconds": 600}]);
    assert_escapes_back_to_shade(
        "20 km Leap, then nothing",
        681.0,
        [0.0, 20_000.0, 0.0],
        4_000.0,
        go(),
        None,
    )
    .await;
    assert_escapes_back_to_shade(
        "20 km Leap, then wait 600 s",
        681.0,
        [0.0, 20_000.0, 0.0],
        4_000.0,
        then_wait(),
        None,
    )
    .await;
    assert_escapes_back_to_shade(
        "3 km engines, then wait 600 s",
        681.0,
        [0.0, 3_000.0, 0.0],
        4_000.0,
        then_wait(),
        None,
    )
    .await;
}

#[test]
fn sunny_goal_flights_refuse_or_turn_back_while_return_to_shade_is_still_safe() {
    let then_wait = || json!([{"do": "flight", "to": "point", "point": "GOAL"}, {"do": "wait", "seconds": 600}]);
    let raw_fly = json!([
        {"do": "call", "command": "fly_to", "arguments": {"x": STAR_AWAY_M, "y": 10_000.0, "z": 0.0}},
        {"do": "wait", "seconds": 600}
    ]);
    let mut cases: Vec<(String, f64, Vec3, f64, serde_json::Value)> = [
        (681.0, 120.0, 4_000.0),
        (681.0, 160.0, 4_000.0),
        (681.0, 250.0, 4_000.0),
        (681.0, 300.0, 4_000.0),
        (760.0, 180.0, 4_000.0),
        (760.0, 200.0, 4_000.0),
        (760.0, 250.0, 4_000.0),
        (760.0, 300.0, 4_000.0),
        (681.0, 120.0, 2_100.0),
        (681.0, 160.0, 2_100.0),
        (681.0, 200.0, 2_100.0),
        (760.0, 120.0, 2_100.0),
        (760.0, 160.0, 2_100.0),
    ]
    .into_iter()
    .map(|(sun_k, km, leap_mps)| {
        (
            format!("travel {km:.0} km {sun_k:.0} K {leap_mps:.0} m/s"),
            sun_k,
            [0.0, km * 1e3, 0.0],
            leap_mps,
            then_wait(),
        )
    })
    .collect();
    cases.push((
        "raw fly_to 10 km 681 K".to_owned(),
        681.0,
        [0.0, 10_000.0, 0.0],
        4_000.0,
        raw_fly,
    ));
    let threads = std::thread::available_parallelism().map_or(4, |c| c.get().min(cases.len()));
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                scope.spawn(|| {
                    while let Some(case) = cases.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
                        let clock = tokio::runtime::Builder::new_current_thread()
                            .enable_all()
                            .start_paused(true)
                            .build()
                            .unwrap();
                        clock.block_on(assert_escapes_back_to_shade(
                            &case.0,
                            case.1,
                            case.2,
                            case.3,
                            case.4.clone(),
                            None,
                        ));
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
    });
}

#[tokio::test(start_paused = true)]
async fn shell_injury_budget_reports_before_leaving_flies_10_refuses_0_and_checks_survival() {
    let place = |from_start: Vec3| add([STAR_AWAY_M, 0.0, 0.0], from_start);
    let start = place([0.0; 3]);
    let goal = place([260_000.0, 0.0, 0.0]);
    let mid_shade = place([130_000.0, 12_000.0, 0.0]);

    // Mission-level max_shell_injuries requires no extra rights (anyone can set it).
    let parsed_10 = crate::mission::parse_mission_doc_str(
        &json!({
            "format": 1,
            "max_shell_injuries": 10.0,
            "steps": [{"do": "flight", "to": "point", "point": goal}]
        })
        .to_string(),
    )
    .unwrap();
    assert_eq!(parsed_10.max_shell_injuries, Some(10.0));
    assert!(
        parsed_10.needed_rights().is_empty(),
        "max_shell_injuries must not require any extra permission rights: {:?}",
        parsed_10.needed_rights()
    );

    async fn run_case(
        start: Vec3,
        goal: Vec3,
        tag: &str,
        extra_shades: Vec<Vec3>,
        start_shell: f64,
        max_inj: Option<f64>,
    ) -> (bool, f64, bool, Option<Value>, Vec<Value>) {
        let dir = temp_dir(&format!("injury_budget_{tag}"));
        let mut known = vec![start, goal];
        known.extend(extra_shades);
        let mut sunlight = Sunlight::of(673.0, start, 20.0);
        sunlight.shades = known.iter().map(|&s| (s, SHADE_REACHES_M)).collect();
        sunlight.goal = Some((goal, SHADE_REACHES_M, dir.join("daemon.control.json")));
        let mut atlas = ghost_world::Atlas::default();
        let sys = atlas.system_mut(SYS_A);
        sys.record_stars(&[[0.0; 3]], 1_000);
        sys.frostline_m = Some(sunlight.frostline_m);
        sys.shades = known
            .iter()
            .enumerate()
            .map(|(i, &point)| AtlasShade {
                point,
                occluder_ball_id: format!("rock-{i}"),
                occluder_type_name: "Asteroid".into(),
                external_k: 2.7,
                verified_ms: 1_000,
                notes: String::new(),
            })
            .collect();
        atlas.save(&dir.join("atlas.json")).unwrap();

        let mut game = LeapGame::new(start, goal, 0.0);
        game.set_leap_speed(2_110.0);
        sunlight.injuries = start_shell;
        (game.ship.internal_k, game.sunlight) = (20.0, Some(sunlight));
        game.may_wait_s = f64::INFINITY;
        let mission = match max_inj {
            Some(limit) => json!({
                "format": 1,
                "max_shell_injuries": limit,
                "steps": [{"do": "flight", "to": "point", "point": goal}]
            }),
            None => json!([{"do": "flight", "to": "point", "point": goal}]),
        };
        put_on_stack(&dir, &mission.to_string());
        let (_, log) = Box::pin(watch_session(&mut game, &dir, 400, None)).await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let sun = game.sunlight.unwrap();
        let plan = named(&log, "flight_plan").first().cloned();
        let reached = sun.ended_s.is_some() && !sun.is_deadly();
        (reached, sun.injuries, game.flown_from.is_empty(), plan, log)
    }

    // 1. Mission accepting 0 injuries refuses a ~8-10 injury route before leaving and reports
    //    expected_shell_injuries in flight_plan without writing a flight_shell_injuries row.
    let (reached_0, _, stayed_0, plan_0, log_0) = run_case(start, goal, "limit0", vec![], 0.0, Some(0.0)).await;
    assert!(!reached_0 && stayed_0, "max_shell_injuries=0 must refuse before moving");
    assert!(
        named(&log_0, "flight_shell_injuries").is_empty(),
        "refused flight that never departed must not log flight_shell_injuries: {:?}",
        named(&log_0, "flight_shell_injuries")
    );
    let forecast_0 = plan_0
        .as_ref()
        .and_then(|p| p["expected_shell_injuries"].as_f64())
        .unwrap_or(0.0);
    assert!(
        (5.0..=10.0).contains(&forecast_0),
        "flight_plan must report ~8-10 expected_shell_injuries before leaving: {plan_0:?}"
    );

    // 2. Mission accepting 10 injuries flies the same ~8-10 injury route, reaches goal alive, and
    //    logs one flight_shell_injuries row comparing forecast, real (incl. cooling tail), and shell_before.
    let (reached_10, inj_10, _, plan_10, log_10) =
        run_case(start, goal, "limit10", vec![], 0.0, Some(10.0)).await;
    assert!(
        reached_10,
        "max_shell_injuries=10 must fly and reach destination (plan={plan_10:?}, errors={:?})",
        named(&log_10, "goal_error")
    );
    let expected_10 = plan_10
        .as_ref()
        .and_then(|p| p["expected_shell_injuries"].as_f64())
        .unwrap_or(0.0);
    assert!(
        expected_10 > 0.0 && expected_10 <= 10.0,
        "flight_plan must report expected_shell_injuries <= 10 before leaving: {plan_10:?}"
    );
    assert!(inj_10 < 20.0, "actual injuries stayed survivable: {inj_10:.1}");
    let rows_10 = named(&log_10, "flight_shell_injuries");
    assert_eq!(rows_10.len(), 1, "expected one flight_shell_injuries row: {rows_10:?}");
    assert_eq!(rows_10[0]["forecast"].as_f64(), Some(expected_10));
    assert_eq!(rows_10[0]["shell_before"].as_f64(), Some(0.0));
    assert_eq!(rows_10[0]["real"].as_f64(), Some(inj_10.floor()));
    assert_eq!(rows_10[0]["completed"], true);

    // 3. Mission naming no injury limit is NOT refused when forecast > 0; starting with 12
    //    existing Shell points logs shell_before=12 and real=(final - 12).
    let (reached_none, inj_none, _, plan_none, log_none) =
        run_case(start, goal, "unbounded", vec![], 12.0, None).await;
    assert!(
        reached_none,
        "mission without max_shell_injuries must fly survivable route (plan={plan_none:?}, errors={:?})",
        named(&log_none, "goal_error")
    );
    let rows_none = named(&log_none, "flight_shell_injuries");
    assert_eq!(rows_none.len(), 1, "expected one flight_shell_injuries row with prior injuries: {rows_none:?}");
    assert_eq!(rows_none[0]["shell_before"].as_f64(), Some(12.0));
    assert_eq!(rows_none[0]["real"].as_f64(), Some((inj_none.floor() - 12.0).max(0.0)));
    assert_eq!(rows_none[0]["completed"], true);
    assert_eq!(
        rows_none[0]["forecast"].as_f64(),
        plan_none.as_ref().and_then(|p| p["expected_shell_injuries"].as_f64())
    );

    // 4. Mission naming no injury limit still prefers a cheaper 0-injury intermediate shade detour
    //    and writes no flight_shell_injuries row when both forecast and real are 0.
    let (reached_detour, inj_detour, _, plan_detour, log_detour) =
        run_case(start, goal, "prefers_shade", vec![mid_shade], 0.0, None).await;
    assert!(reached_detour, "shade detour route must succeed: {plan_detour:?}");
    assert!(
        plan_detour
            .as_ref()
            .and_then(|p| p["expected_shell_injuries"].as_f64())
            .is_some_and(|v| v <= 0.01)
            && plan_detour
                .as_ref()
                .and_then(|p| p["cooling_stops"].as_u64())
                .unwrap_or(0)
                >= 1,
        "planner must prefer cheaper 0-injury shade detour even without injury limit: {plan_detour:?}"
    );
    assert!(inj_detour < 1.0, "0-injury shade detour should take 0 injuries, got {inj_detour:.1}");
    assert!(
        named(&log_detour, "flight_shell_injuries").is_empty(),
        "zero-forecast zero-injury flight must not log flight_shell_injuries: {:?}",
        named(&log_detour, "flight_shell_injuries")
    );

    // 5. Mission naming no injury limit counts expected injuries on top of existing shell_points
    //    and refuses when the Shell would not survive (94 existing + ~8-10 forecast >= 100 cap).
    let (reached_fatal, _, stayed_fatal, plan_fatal, _) =
        run_case(start, goal, "fatal_existing", vec![], 94.0, None).await;
    assert!(
        !reached_fatal && stayed_fatal,
        "94 existing + ~8-10 forecast >= 100 cap must refuse before leaving: {plan_fatal:?}"
    );
    assert!(
        plan_fatal
            .as_ref()
            .and_then(|p| p["survives"].as_bool())
            == Some(false),
        "flight_plan must report survives=false when existing + forecast exceeds cap: {plan_fatal:?}"
    );
}

#[tokio::test(start_paused = true)]
async fn hot_cast_then_leap_to_shade_logs_one_combined_flight_shell_injuries_row() {
    let start = [STAR_AWAY_M, 0.0, 0.0];
    let hot_dest = [STAR_AWAY_M * (470.0_f64 / 760.0).powi(2), 0.0, 0.0];
    let shade_pt = add(hot_dest, [0.0, 220_000.0, 0.0]);

    let dir = temp_dir("cast_then_leap_one_row");
    let mut sunlight = Sunlight::of(470.0, start, 450.0);
    sunlight.shades = vec![(shade_pt, SHADE_REACHES_M)];
    let mut atlas = ghost_world::Atlas::default();
    let sys = atlas.system_mut(SYS_A);
    sys.record_stars(&[[0.0; 3]], 1_000);
    sys.frostline_m = Some(sunlight.frostline_m);
    sys.shades.push(AtlasShade {
        point: shade_pt,
        occluder_ball_id: "rock-shade".into(),
        occluder_type_name: "Asteroid".into(),
        external_k: 2.7,
        verified_ms: 1_000,
        notes: String::new(),
    });
    atlas.save(&dir.join("atlas.json")).unwrap();

    let mut game = LeapGame::new(start, hot_dest, 0.0);
    game.fit_cast_gear();
    game.set_leap_speed(2_110.0);
    game.capacitor_capacity_mj = 8_000.0;
    game.capacitor_mj = 8_000.0;
    game.fuel_kg = 900.0;
    (game.ship.internal_k, game.sunlight) = (450.0, Some(sunlight));
    game.may_wait_s = f64::INFINITY;

    let mission = json!({
        "format": 1,
        "return_casts": 0,
        "fuel_reserve_kg": 0,
        "steps": [{"do": "cast", "point": hot_dest, "refuel": false}]
    });
    put_on_stack(&dir, &mission.to_string());
    let (_, log) = Box::pin(watch_session(&mut game, &dir, 400, None)).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);

    let sun = game.sunlight.unwrap();
    assert!(sun.shaded(game.position), "ship must escape to shade after hot cast: {:?}", game.position);
    assert!(!sun.injures && sun.injuries >= 1.0, "expected real post-cast escape injuries after cooling: {}", sun.injuries);
    let rows = named(&log, "flight_shell_injuries");
    assert_eq!(
        rows.len(),
        1,
        "hot cast + post-landing Leap to shade must produce ONE combined row: {rows:?}"
    );
    assert_eq!(rows[0]["source"], "cast");
    assert_eq!(rows[0]["completed"], true);
    assert_eq!(rows[0]["shell_before"].as_f64(), Some(0.0));
    assert!(rows[0]["forecast"].as_f64().is_some_and(|f| f > 0.0), "{rows:?}");
    assert_eq!(rows[0]["real"].as_f64(), Some(sun.injuries.floor()), "{rows:?}");
}

#[tokio::test(start_paused = true)]
async fn hot_cast_then_far_flight_logs_separate_cast_and_travel_rows() {
    let start = [STAR_AWAY_M, 0.0, 0.0];
    let hot_dest = [STAR_AWAY_M * (470.0_f64 / 760.0).powi(2), 0.0, 0.0];
    let shade_pt = add(hot_dest, [0.0, 220_000.0, 0.0]);
    let far_goal = add(hot_dest, [0.0, 620_000.0, 0.0]);

    let dir = temp_dir("cast_then_far_flight_two_rows");
    let mut sunlight = Sunlight::of(470.0, start, 450.0);
    sunlight.shades = vec![(shade_pt, SHADE_REACHES_M), (far_goal, SHADE_REACHES_M)];
    let mut atlas = ghost_world::Atlas::default();
    let sys = atlas.system_mut(SYS_A);
    sys.record_stars(&[[0.0; 3]], 1_000);
    sys.frostline_m = Some(sunlight.frostline_m);
    sys.shades.push(AtlasShade {
        point: shade_pt,
        occluder_ball_id: "rock-shade".into(),
        occluder_type_name: "Asteroid".into(),
        external_k: 2.7,
        verified_ms: 1_000,
        notes: String::new(),
    });
    sys.shades.push(AtlasShade {
        point: far_goal,
        occluder_ball_id: "rock-far".into(),
        occluder_type_name: "Asteroid".into(),
        external_k: 2.7,
        verified_ms: 1_000,
        notes: String::new(),
    });
    atlas.save(&dir.join("atlas.json")).unwrap();

    let mut game = LeapGame::new(start, hot_dest, 0.0);
    game.fit_cast_gear();
    game.set_leap_speed(2_110.0);
    game.capacitor_capacity_mj = 8_000.0;
    game.capacitor_mj = 8_000.0;
    game.fuel_kg = 900.0;
    (game.ship.internal_k, game.sunlight) = (450.0, Some(sunlight));
    game.may_wait_s = f64::INFINITY;

    let mission = json!({
        "format": 1,
        "return_casts": 0,
        "fuel_reserve_kg": 0,
        "steps": [
            {"do": "cast", "point": hot_dest, "refuel": false},
            {"do": "flight", "to": "point", "point": far_goal, "cast": false}
        ]
    });
    put_on_stack(&dir, &mission.to_string());
    let (_, log) = Box::pin(watch_session(&mut game, &dir, 900, None)).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);

    let sun = game.sunlight.unwrap();
    assert!(
        norm(sub(game.position, far_goal)) <= 2_000.0,
        "ship must reach far_goal, ended at {:?} (plans={:?}, errors={:?}, rows={:?})",
        game.position,
        named(&log, "flight_plan"),
        named(&log, "goal_error"),
        named(&log, "flight_shell_injuries"),
    );
    assert!(!sun.injures, "ship should finish cooling in shade at far_goal");
    let rows = named(&log, "flight_shell_injuries");
    assert_eq!(
        rows.len(),
        2,
        "hot cast then far flight must produce separate cast and travel rows: {rows:?}"
    );
    assert_eq!(rows[0]["source"], "cast");
    assert_eq!(rows[0]["completed"], true);
    assert_eq!(rows[0]["shell_before"].as_f64(), Some(0.0));
    let cast_forecast = rows[0]["forecast"].as_f64().unwrap_or(0.0);
    let cast_real = rows[0]["real"].as_f64().unwrap_or(0.0);
    let cast_after = rows[0]["shell_after"].as_f64().unwrap_or(0.0);
    assert!(
        cast_forecast > 5.0 && cast_forecast < 20.0 && cast_real > 5.0 && cast_real < 20.0,
        "cast row should compare cast forecast (~11) against shade recovery (~13): {rows:?}"
    );

    assert_eq!(rows[1]["source"], "travel");
    assert_eq!(rows[1]["completed"], true);
    assert_eq!(rows[1]["shell_before"].as_f64(), Some(cast_after), "{rows:?}");
    let travel_forecast = rows[1]["forecast"].as_f64().unwrap_or(0.0);
    let travel_real = rows[1]["real"].as_f64().unwrap_or(0.0);
    assert!(
        travel_forecast > 15.0 && travel_real > 10.0,
        "travel row should record the 400 km trip's own forecast (~29) and injuries (~21): {rows:?}"
    );
    assert_eq!(
        (cast_real + travel_real).round(),
        sun.injuries.floor().round(),
        "combined real injuries should account for the whole trip: {rows:?}"
    );
}

#[tokio::test(start_paused = true)]
async fn flight_to_shade_then_cast_marks_travel_incomplete() {
    let start = [STAR_AWAY_M * (470.0_f64 / 673.0).powi(2), 0.0, 0.0];
    let shade_goal = add(start, [0.0, 300_000.0, 0.0]);
    let cool_dest = [STAR_AWAY_M, 0.0, 0.0];

    let dir = temp_dir("flight_to_shade_then_cast_incomplete");
    let mut sunlight = Sunlight::of(470.0, cool_dest, 20.0);
    sunlight.shades = vec![(start, SHADE_REACHES_M), (shade_goal, SHADE_REACHES_M)];
    let mut atlas = ghost_world::Atlas::default();
    let sys = atlas.system_mut(SYS_A);
    sys.record_stars(&[[0.0; 3]], 1_000);
    sys.frostline_m = Some(sunlight.frostline_m);
    for (pt, id) in [(start, "rock-start"), (shade_goal, "rock-goal")] {
        sys.shades.push(AtlasShade {
            point: pt,
            occluder_ball_id: id.into(),
            occluder_type_name: "Asteroid".into(),
            external_k: 2.7,
            verified_ms: 1_000,
            notes: String::new(),
        });
    }
    atlas.save(&dir.join("atlas.json")).unwrap();

    let mut game = LeapGame::new(start, cool_dest, 0.0);
    game.fit_cast_gear();
    game.set_leap_speed(2_110.0);
    game.capacitor_capacity_mj = 8_000.0;
    game.capacitor_mj = 8_000.0;
    game.fuel_kg = 900.0;
    (game.ship.internal_k, game.sunlight) = (20.0, Some(sunlight));
    game.may_wait_s = f64::INFINITY;

    let mission = json!({
        "format": 1,
        "return_casts": 0,
        "fuel_reserve_kg": 0,
        "steps": [
            {"do": "flight", "to": "point", "point": shade_goal, "cast": false},
            {"do": "cast", "point": cool_dest, "refuel": false}
        ]
    });
    put_on_stack(&dir, &mission.to_string());
    let (_, log) = Box::pin(watch_session(&mut game, &dir, 900, None)).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);

    let sun = game.sunlight.unwrap();
    assert!(!sun.injures, "ship should finish cooling at cool_dest");
    let rows = named(&log, "flight_shell_injuries");
    assert_eq!(
        rows.len(),
        2,
        "flight to shade followed by immediate cast must produce travel + cast rows: {rows:?}"
    );
    assert_eq!(rows[0]["source"], "travel");
    assert_eq!(rows[0]["completed"], false, "travel replaced while heat_triggered must be incomplete: {rows:?}");
    assert_eq!(rows[1]["source"], "cast");
    assert_eq!(rows[1]["completed"], true, "{rows:?}");
}

#[tokio::test(start_paused = true)]
async fn flight_to_shade_then_cooled_flight_marks_first_completed() {
    let start = [STAR_AWAY_M * (470.0_f64 / 673.0).powi(2), 0.0, 0.0];
    let shade_goal = add(start, [0.0, 300_000.0, 0.0]);
    let second_shade = add(shade_goal, [0.0, 40_000.0, 0.0]);
    let cool_ref = [STAR_AWAY_M, 0.0, 0.0];

    let dir = temp_dir("flight_to_shade_then_cooled_flight_completed");
    let mut sunlight = Sunlight::of(470.0, cool_ref, 20.0);
    sunlight.shades = vec![
        (start, SHADE_REACHES_M),
        (shade_goal, SHADE_REACHES_M),
        (second_shade, SHADE_REACHES_M),
    ];
    let mut atlas = ghost_world::Atlas::default();
    let sys = atlas.system_mut(SYS_A);
    sys.record_stars(&[[0.0; 3]], 1_000);
    sys.frostline_m = Some(sunlight.frostline_m);
    for (pt, id) in [
        (start, "rock-start"),
        (shade_goal, "rock-goal"),
        (second_shade, "rock-second"),
    ] {
        sys.shades.push(AtlasShade {
            point: pt,
            occluder_ball_id: id.into(),
            occluder_type_name: "Asteroid".into(),
            external_k: 2.7,
            verified_ms: 1_000,
            notes: String::new(),
        });
    }
    atlas.save(&dir.join("atlas.json")).unwrap();

    let mut game = LeapGame::new(start, second_shade, 0.0);
    game.set_leap_speed(2_110.0);
    game.capacitor_capacity_mj = 8_000.0;
    game.capacitor_mj = 8_000.0;
    (game.ship.internal_k, game.sunlight) = (20.0, Some(sunlight));
    game.may_wait_s = f64::INFINITY;

    let mission = json!({
        "format": 1,
        "return_casts": 0,
        "fuel_reserve_kg": 0,
        "steps": [
            {"do": "flight", "to": "point", "point": shade_goal},
            {"do": "flight", "to": "point", "point": second_shade}
        ]
    });
    put_on_stack(&dir, &mission.to_string());
    let (_, log) = Box::pin(watch_session(&mut game, &dir, 900, None)).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);

    let sun = game.sunlight.unwrap();
    assert!(
        norm(sub(game.position, second_shade)) <= 2_000.0,
        "ship must reach second_shade, ended at {:?}",
        game.position
    );
    assert!(!sun.injures && sun.injuries >= 1.0, "expected full cooling-tail injuries: {}", sun.injuries);
    let rows = named(&log, "flight_shell_injuries");
    assert!(!rows.is_empty(), "expected at least one flight_shell_injuries row: {rows:?}");
    assert_eq!(rows[0]["source"], "travel");
    assert_eq!(
        rows[0]["completed"],
        true,
        "first flight whose cooling tail finished during next flight's pre-departure cool must be completed: {rows:?}"
    );
    assert!(rows[0]["forecast"].as_f64().is_some_and(|f| f > 5.0), "{rows:?}");
    assert_eq!(
        rows[0]["real"].as_f64(),
        Some(sun.injuries.floor()),
        "first flight row must include its full cooling-tail injuries: {rows:?}"
    );
}

#[tokio::test(start_paused = true)]
async fn refused_cast_commit_logs_no_flight_shell_injuries_row() {
    struct FailCastCommit(LeapGame);
    impl GhostClient for FailCastCommit {
        type Beside = <LeapGame as GhostClient>::Beside;
        async fn call(&mut self, command: &str, args: Value) -> Result<Value> {
            if command == "cast_commit" {
                anyhow::bail!("game_error (-32000): RefuseCastFailed");
            }
            self.0.call(command, args).await
        }
        async fn beside(&self) -> Result<Self::Beside> {
            self.0.beside().await
        }
        fn holds_lease(&self) -> bool {
            self.0.holds_lease()
        }
        async fn try_claim(&mut self, owner: &str, ttl_seconds: u32) -> Result<Value> {
            self.0.try_claim(owner, ttl_seconds).await
        }
        async fn release(&mut self) -> Result<()> {
            self.0.release().await
        }
        async fn wait_event(&mut self, names: &[&str], timeout: Duration) -> Result<Option<Value>> {
            self.0.wait_event(names, timeout).await
        }
        fn kept(&mut self) -> Option<gmind_client::KeptGuard<'_>> {
            self.0.kept()
        }
        fn since_landing(&self) -> Option<Duration> {
            self.0.since_landing()
        }
        fn recent_events(&self, name: &str, within: Duration) -> Option<Vec<Value>> {
            self.0.recent_events(name, within)
        }
        fn set_harmless(&self, ids: std::collections::HashSet<String>) {
            self.0.set_harmless(ids);
        }
        fn is_in_front(&self) -> Option<bool> {
            self.0.is_in_front()
        }
    }

    let start = [STAR_AWAY_M, 0.0, 0.0];
    let warm_dest = [STAR_AWAY_M * (470.0_f64 / 520.0).powi(2), 0.0, 0.0];
    let dir = temp_dir("refused_cast_commit_no_row");
    let sunlight = Sunlight::of(470.0, start, 450.0);
    let mut atlas = ghost_world::Atlas::default();
    let sys = atlas.system_mut(SYS_A);
    sys.record_stars(&[[0.0; 3]], 1_000);
    sys.frostline_m = Some(sunlight.frostline_m);
    atlas.save(&dir.join("atlas.json")).unwrap();

    let mut game = LeapGame::new(start, warm_dest, 0.0);
    game.fit_cast_gear();
    game.set_leap_speed(2_110.0);
    game.spread_per_gm_m = Some(60_000.0);
    game.fuel_kg = 900.0;
    (game.ship.internal_k, game.sunlight) = (450.0, Some(sunlight));
    game.may_wait_s = f64::INFINITY;

    let log_path = dir.join("watch.ndjson");
    let sink = gmind_spec::telemetry::LogSink::spawn(&log_path, "test").unwrap();
    let mut options = RunOptions::by(LocalOverlay::default());
    options.atlas = Some(atlas);
    options.log = Some(sink.clone());
    options.return_casts = Some(0);
    options.fuel_reserve_kg = Some(0.0);
    options.poll_interval = Duration::from_millis(200);
    let steps: Vec<crate::step::MissionStep> =
        serde_json::from_value(json!([{"do": "cast", "point": warm_dest, "refuel": false}])).unwrap();
    let mut wrapped = FailCastCommit(game);
    let err = Box::pin(crate::runner::run_mission(&mut wrapped, &steps, &options)).await;
    sink.flush();
    let log = decisions(&log_path);
    let _ = std::fs::remove_dir_all(&dir);

    assert!(err.is_err(), "refused cast_commit must fail the mission");
    assert!(
        named(&log, "flight_plan")
            .iter()
            .any(|p| p["expected_shell_injuries"].as_f64().is_some_and(|v| v > 0.0)),
        "expected positive cast_commit forecast before refusal: {:?}",
        named(&log, "flight_plan")
    );
    assert!(
        named(&log, "flight_shell_injuries").is_empty(),
        "refused cast_commit that never left must log no flight_shell_injuries row: {:?}",
        named(&log, "flight_shell_injuries")
    );
}

#[tokio::test(start_paused = true)]
async fn policy_stop_cancel_ends_flight_row_incomplete_without_counting_later_standing_injuries() {
    let start = [STAR_AWAY_M, 0.0, 0.0];
    let goal = add(start, [0.0, 260_000.0, 0.0]);
    let (dir, mut config) = in_folder("policy_stop_cancel_no_tail");
    let mut sunlight = Sunlight::of(673.0, start, 20.0);
    sunlight.shades = vec![(start, SHADE_REACHES_M), (goal, SHADE_REACHES_M)];
    let mut atlas = ghost_world::Atlas::default();
    let sys = atlas.system_mut(SYS_A);
    sys.record_stars(&[[0.0; 3]], 1_000);
    sys.frostline_m = Some(sunlight.frostline_m);
    sys.shades = vec![
        AtlasShade {
            point: start,
            occluder_ball_id: "rock-start".into(),
            occluder_type_name: "Asteroid".into(),
            external_k: 2.7,
            verified_ms: 1_000,
            notes: String::new(),
        },
        AtlasShade {
            point: goal,
            occluder_ball_id: "rock-goal".into(),
            occluder_type_name: "Asteroid".into(),
            external_k: 2.7,
            verified_ms: 1_000,
            notes: String::new(),
        },
    ];
    atlas.save(&dir.join("atlas.json")).unwrap();

    let mut game = LeapGame::new(start, goal, 0.0);
    game.set_leap_speed(2_110.0);
    (game.ship.internal_k, game.sunlight) = (20.0, Some(sunlight));
    game.may_wait_s = f64::INFINITY;

    let mission = json!({
        "format": 1,
        "max_shell_injuries": 20.0,
        "on_escape": "def on_escape(ctx):\n    if ctx['heat']['internal_k'] > 250.0:\n        return 'stop'\n    return 'stay'\n",
        "steps": [{"do": "flight", "to": "point", "point": goal}]
    });
    put_on_stack(&dir, &mission.to_string());

    let log_path = dir.join("watch.ndjson");
    let sink = gmind_spec::telemetry::LogSink::spawn(&log_path, "test").unwrap();
    config.max_ticks = 260;
    config.atlas_path = Some(dir.join("atlas.json"));
    let mut options = RunOptions::by(LocalOverlay::default());
    options.auto_escape = false;
    options.atlas = Some(atlas);
    options.log = Some(sink.clone());
    options.poll_interval = Duration::from_millis(200);
    let signals = Arc::clone(&game.signals);
    let stack = StackWatch::new(config.stack_file.clone());
    let mut session = Session::begin(
        &mut game,
        Some(&config),
        stack,
        &options,
        0,
        signals,
        LeaseHeartbeat::new(),
    )
    .await;
    let _ = Box::pin(session.run()).await;
    sink.flush();
    let log = decisions(&log_path);
    let _ = std::fs::remove_dir_all(&dir);

    let sun = game.sunlight.unwrap();
    assert!(
        !named(&log, "mission_policy_stop").is_empty(),
        "expected stop_goal_by_policy to cancel the running flight: {:?}",
        named(&log, "goal_error")
    );
    assert!(
        sun.injuries >= 5.0,
        "ship should take >= 5 standing injuries in sun after cancel, got {}",
        sun.injuries
    );
    let rows = named(&log, "flight_shell_injuries");
    assert_eq!(rows.len(), 1, "expected one incomplete row for cancelled flight: {rows:?}");
    assert_eq!(rows[0]["completed"], false, "cancelled flight must mark completed=false: {rows:?}");
    assert_eq!(
        rows[0]["real"].as_f64(),
        Some(0.0),
        "post-cancel standing injuries ({:.1}) must not be counted in cancelled flight row: {rows:?}",
        sun.injuries
    );
}

#[tokio::test(start_paused = true)]
async fn cast_shell_injury_budget_goes_without_limit_or_above_forecast_and_refuses_zero_or_fatal() {
    // 1. Standalone cast whose landing costs Shell injuries:
    //    Ship sits in warm sunlit space below overheat (470 K external, 470 K internal,
    //    grace 0.0, so Hold is safe with no escape cast and no shade cooling applies) and casts
    //    closer to the star (760 K external) with no nearby shade cover.
    let start = [STAR_AWAY_M, 0.0, 0.0];
    let ratio = (470.0_f64 / 760.0_f64).powi(2);
    let hot_cast_dest = [STAR_AWAY_M * ratio, 0.0, 0.0];

    #[allow(clippy::too_many_arguments)]
    async fn run_cast_case(
        start: Vec3,
        cast_dest: Vec3,
        sun_k_at_start: f64,
        start_in_shade: bool,
        start_internal_k: f64,
        start_grace: f64,
        tag: &str,
        start_shell: f64,
        max_inj: Option<f64>,
        sunlit_steps: Option<Vec<Value>>,
    ) -> (usize, usize, Option<Value>, Vec<Value>) {
        let dir = temp_dir(&format!("cast_injury_budget_{tag}"));
        let mut sunlight = Sunlight::of(sun_k_at_start, start, start_internal_k);
        sunlight.grace = start_grace;
        sunlight.injuries = start_shell;
        if start_in_shade {
            sunlight.shades = vec![(start, SHADE_REACHES_M)];
        }
        let mut atlas = ghost_world::Atlas::default();
        let sys = atlas.system_mut(SYS_A);
        sys.record_stars(&[[0.0; 3]], 1_000);
        sys.frostline_m = Some(sunlight.frostline_m);
        if start_in_shade {
            sys.shades = vec![AtlasShade {
                point: start,
                occluder_ball_id: "rock-start".into(),
                occluder_type_name: "Asteroid".into(),
                external_k: 2.7,
                verified_ms: 1_000,
                notes: String::new(),
            }];
        }
        atlas.save(&dir.join("atlas.json")).unwrap();

        let mut game = LeapGame::new(start, cast_dest, 0.0);
        game.fit_cast_gear();
        game.set_leap_speed(2_110.0);
        (game.ship.internal_k, game.sunlight) = (start_internal_k, Some(sunlight));
        game.may_wait_s = f64::INFINITY;
        let mut steps = vec![json!({"do": "cast", "point": cast_dest, "refuel": false})];
        steps.extend(sunlit_steps.into_iter().flatten());
        let mission = match max_inj {
            Some(limit) => json!({
                "format": 1,
                "max_shell_injuries": limit,
                "steps": steps,
            }),
            None => Value::Array(steps),
        };
        put_on_stack(&dir, &mission.to_string());
        let (_, log) = Box::pin(watch_session(&mut game, &dir, 140, None)).await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let forecast = named(&log, "flight_plan")
            .into_iter()
            .find(|p| p["expected_shell_injuries"].as_f64().is_some_and(|v| v > 0.0));
        let mission_casts = named(&log, "cast_completed")
            .into_iter()
            .filter(|c| c["source"] == "executor" && c["label"] != "escape_cast")
            .count();
        (mission_casts, named(&log, "mission_done").len(), forecast, log)
    }

    // (a) Refused with max_shell_injuries = 0 before committing any cast, logging forecast.
    let (casts_0, done_0, plan_0, log_0) = run_cast_case(
        start, hot_cast_dest, 470.0, false, 470.0, 0.0, "cast_limit0", 0.0, Some(0.0), None,
    )
    .await;
    assert_eq!(
        (casts_0, done_0),
        (0, 0),
        "max_shell_injuries=0 cast must refuse before committing: {:?}",
        named(&log_0, "goal_failed")
    );
    let forecast_0 = plan_0
        .as_ref()
        .and_then(|p| p["expected_shell_injuries"].as_f64())
        .unwrap_or(0.0);
    assert!(
        forecast_0 > 0.0,
        "refused cast must log expected_shell_injuries > 0 before leaving: {plan_0:?}"
    );

    // (b) Goes without a limit (None) and logs the forecast before leaving.
    let (casts_none, done_none, plan_none, log_none) = run_cast_case(
        start, hot_cast_dest, 470.0, false, 470.0, 0.0, "cast_unbounded", 0.0, None, None,
    )
    .await;
    assert!(
        casts_none >= 1 && done_none == 1,
        "cast without injury limit must go when Shell survives (casts={casts_none}, done={done_none}, plan={plan_none:?}, errors={:?})",
        named(&log_none, "goal_failed")
    );
    assert!(
        plan_none
            .as_ref()
            .and_then(|p| p["expected_shell_injuries"].as_f64())
            .is_some_and(|v| v > 0.0),
        "unbounded cast must report expected_shell_injuries before leaving: {plan_none:?}"
    );

    // (c) Goes with an explicit limit above the forecast.
    let above_limit = (forecast_0 + 10.0).ceil();
    let (casts_above, done_above, plan_above, log_above) = run_cast_case(
        start, hot_cast_dest, 470.0, false, 470.0, 0.0, "cast_above", 0.0, Some(above_limit), None,
    )
    .await;
    assert!(
        casts_above >= 1 && done_above == 1,
        "cast with limit {above_limit} above forecast {forecast_0} must go (casts={casts_above}, done={done_above}, errors={:?})",
        named(&log_above, "goal_failed")
    );
    assert!(
        plan_above
            .as_ref()
            .and_then(|p| p["expected_shell_injuries"].as_f64())
            .is_some_and(|v| v > 0.0 && v <= above_limit),
        "cast with limit above forecast must log forecast before leaving: {plan_above:?}"
    );

    // (d) Refused when existing shell_points + forecast would kill the Shell (even without limit).
    let fatal_start = (100.0 - forecast_0 + 0.5).clamp(90.0, 99.0);
    let (casts_fatal, done_fatal, plan_fatal, log_fatal) = run_cast_case(
        start, hot_cast_dest, 470.0, false, 470.0, 0.0, "cast_fatal", fatal_start, None, None,
    )
    .await;
    assert_eq!(
        (casts_fatal, done_fatal),
        (0, 0),
        "cast whose landing injuries would not survive must refuse before committing (start={fatal_start}, forecast={forecast_0}): {:?}",
        named(&log_fatal, "goal_failed")
    );
    assert_eq!(
        plan_fatal.as_ref().and_then(|p| p["survives"].as_bool()),
        Some(false),
        "fatal cast must report survives=false before leaving: {plan_fatal:?}"
    );

    // 2. Cold shade ship casting to 673 K sun followed by 14 km of sunlit sublight flight, in legs too
    //    short for a Leap: goes without a limit (reporting forecast before leaving) and is refused with 0.
    let sunlit_dest = [STAR_AWAY_M, 400_000.0, 0.0];
    let post_sun_legs: Vec<Value> = (1..=28)
        .map(|leg| add(sunlit_dest, [0.0, 500.0 * f64::from(leg), 0.0]))
        .map(|point| json!({"do": "flight", "to": "point", "point": point, "gap": 50}))
        .collect();
    let (post_casts_0, post_done_0, post_plan_0, post_log_0) = run_cast_case(
        start,
        sunlit_dest,
        673.0,
        true,
        20.0,
        0.0,
        "post_sun_limit0",
        0.0,
        Some(0.0),
        Some(post_sun_legs.clone()),
    )
    .await;
    assert_eq!(
        (post_casts_0, post_done_0),
        (0, 0),
        "cast + sunlit flight with max_shell_injuries=0 must refuse before leaving: {:?}",
        named(&post_log_0, "goal_failed")
    );
    assert!(
        post_plan_0
            .as_ref()
            .and_then(|p| p["expected_shell_injuries"].as_f64())
            .is_some_and(|v| v > 0.0),
        "refused cast + sunlit flight must log expected_shell_injuries before leaving: {post_plan_0:?}"
    );
    let (post_casts_none, _, post_plan_none, post_log_none) = run_cast_case(
        start,
        sunlit_dest,
        673.0,
        true,
        20.0,
        0.0,
        "post_sun_unbounded",
        0.0,
        None,
        Some(post_sun_legs),
    )
    .await;
    assert!(
        post_casts_none >= 1,
        "cast + sunlit flight without limit must depart when Shell survives (plan={post_plan_none:?}, errors={:?})",
        named(&post_log_none, "goal_failed")
    );
    assert!(
        post_plan_none
            .as_ref()
            .and_then(|p| p["expected_shell_injuries"].as_f64())
            .is_some_and(|v| v > 0.0),
        "unbounded cast + sunlit flight must log expected_shell_injuries before leaving: {post_plan_none:?}"
    );

    // 3. Recovery requirement: a hot cast without a limit refuses when there is neither a known
    //    shade near the landing nor fuel for a cast out, and goes once either a nearby shade or
    //    return-cast fuel is present.
    for (tag, dest_k, fuel_kg, shade_near_dest, expect_go) in [
        ("no_shade_low_fuel_760", 760.0, 200.0, false, false),
        ("no_shade_low_fuel_700", 700.0, 200.0, false, false),
        ("no_shade_low_fuel_680", 680.0, 200.0, false, false),
        ("nearby_shade_low_fuel_760", 760.0, 200.0, true, true),
        ("no_shade_return_fuel_760", 760.0, 900.0, false, true),
    ] {
        let dir = temp_dir(&format!("cast_recovery_{tag}"));
        let dest = [STAR_AWAY_M * (470.0_f64 / dest_k).powi(2), 0.0, 0.0];
        let mut sunlight = Sunlight::of(470.0, start, 470.0);
        let mut atlas = ghost_world::Atlas::default();
        let sys = atlas.system_mut(SYS_A);
        sys.record_stars(&[[0.0; 3]], 1_000);
        sys.frostline_m = Some(sunlight.frostline_m);
        if shade_near_dest {
            let shade_pt = add(dest, [0.0, 50_000.0, 0.0]);
            sunlight.shades.push((shade_pt, SHADE_REACHES_M));
            sys.shades.push(AtlasShade {
                point: shade_pt,
                occluder_ball_id: "rock-dest".into(),
                occluder_type_name: "Asteroid".into(),
                external_k: 2.7,
                verified_ms: 1_000,
                notes: String::new(),
            });
        }
        atlas.save(&dir.join("atlas.json")).unwrap();
        let mut game = LeapGame::new(start, dest, 0.0);
        game.fit_cast_gear();
        game.set_leap_speed(2_110.0);
        (game.ship.internal_k, game.sunlight) = (470.0, Some(sunlight));
        game.fuel_kg = fuel_kg;
        game.may_wait_s = f64::INFINITY;
        let mission = json!({
            "format": 1,
            "return_casts": 0,
            "fuel_reserve_kg": 0,
            "steps": [{"do": "cast", "point": dest, "refuel": false}],
        });
        put_on_stack(&dir, &mission.to_string());
        let (_, log) = Box::pin(watch_session(&mut game, &dir, 140, None)).await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let mission_casts = named(&log, "cast_completed")
            .into_iter()
            .filter(|c| c["source"] == "executor" && c["label"] != "escape_cast")
            .count();
        let injuries = game.sunlight.as_ref().unwrap().injuries;
        if expect_go {
            assert!(
                mission_casts >= 1,
                "{tag}: cast with recovery path must go (casts={mission_casts}, errors={:?})",
                named(&log, "goal_failed")
            );
        } else {
            assert_eq!(
                (mission_casts, named(&log, "mission_done").len()),
                (0, 0),
                "{tag}: hot cast with no shade and no fuel for cast out must refuse before committing (injuries={injuries:.1}): {:?}",
                named(&log, "goal_failed")
            );
            assert_eq!(injuries, 0.0, "{tag}: refused cast must take 0 injuries");
        }
    }
}

#[tokio::test(start_paused = true)]
async fn hot_cast_with_known_shade_at_420km_forecasts_real_distance_within_20pct_of_test_game() {
    let start = [STAR_AWAY_M, 0.0, 0.0];
    let hot_dest = [STAR_AWAY_M * (470.0_f64 / 585.0).powi(2), 0.0, 0.0];
    let shade_pt = add(hot_dest, [0.0, 420_000.0, 0.0]);

    let run_one = |tag: &'static str, record_shade: bool| async move {
        let dir = temp_dir(&format!("cast_shade_420km_{tag}"));
        let mut sunlight = Sunlight::of(470.0, start, 450.0);
        sunlight.shades = vec![(shade_pt, SHADE_REACHES_M)];
        let mut atlas = ghost_world::Atlas::default();
        let sys = atlas.system_mut(SYS_A);
        sys.record_stars(&[[0.0; 3]], 1_000);
        sys.frostline_m = Some(sunlight.frostline_m);
        if record_shade {
            sys.shades.push(AtlasShade {
                point: shade_pt,
                occluder_ball_id: "rock-420km".into(),
                occluder_type_name: "Asteroid".into(),
                external_k: 2.7,
                verified_ms: 1_000,
                notes: String::new(),
            });
        }
        atlas.save(&dir.join("atlas.json")).unwrap();

        let mut game = LeapGame::new(start, hot_dest, 0.0);
        game.fit_cast_gear();
        game.set_leap_speed(2_110.0);
        game.capacitor_capacity_mj = 8_000.0;
        game.capacitor_mj = 8_000.0;
        game.fuel_kg = 900.0;
        (game.ship.internal_k, game.sunlight) = (450.0, Some(sunlight));
        game.may_wait_s = f64::INFINITY;

        let mission = json!({
            "format": 1,
            "return_casts": 0,
            "fuel_reserve_kg": 0,
            "steps": [{"do": "cast", "point": hot_dest, "refuel": false}]
        });
        put_on_stack(&dir, &mission.to_string());
        let (_, log) = Box::pin(watch_session(&mut game, &dir, 600, None)).await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let forecast = named(&log, "flight_plan")
            .into_iter()
            .filter_map(|p| p["expected_shell_injuries"].as_f64())
            .fold(0.0_f64, f64::max);
        let sun = game.sunlight.unwrap();
        (forecast, sun.injuries, sun.shaded(game.position), log)
    };

    // 1. With known shade at 420 km, forecast budgets 420 km + spread and matches the test game's
    //    real escape injuries within 20%.
    let (forecast_420, real_420, shaded_420, log_420) = run_one("known_420km", true).await;
    assert!(shaded_420, "ship must reach 420 km shade: {:?}", named(&log_420, "goal_error"));
    assert!(
        real_420 >= 12.0 && forecast_420 >= 12.0,
        "420 km cast must forecast and take substantial injuries (forecast={forecast_420:.1}, real={real_420:.1})"
    );
    let rel_err = (forecast_420 - real_420).abs() / real_420.max(1.0);
    assert!(
        rel_err <= 0.20,
        "420 km forecast ({forecast_420:.1}) must match test game injuries ({real_420:.1}) within 20% (err={:.1}%)",
        rel_err * 100.0
    );

    // 2. With no known shade in atlas, the 200 km blind assumption stays (much smaller forecast).
    let (forecast_blind, _, _, _) = run_one("no_shade", false).await;
    assert!(
        forecast_blind < forecast_420 - 8.0,
        "without known shade, 200 km blind forecast ({forecast_blind:.1}) should stay well below 420 km forecast ({forecast_420:.1})"
    );
}

#[tokio::test(start_paused = true)]
async fn preflight_heat_check_counts_short_walled_point_flight_as_sublight_and_leaps_without_walls() {
    use crate::exec::nav::{DetourReply, WaypointDetourHook};

    let start = [STAR_AWAY_M, 0.0, 0.0];
    let goal = add(start, [0.0, 10_000.0, 0.0]); // 10 km: a Leap pays, but not round walls

    let run_case = |tag: &'static str, with_walls: bool| async move {
        let dir = temp_dir(&format!("preflight_walled_leap_{tag}"));
        let mut sunlight = Sunlight::of(760.0, start, 20.0);
        sunlight.shades = vec![(start, SHADE_REACHES_M), (goal, SHADE_REACHES_M)];
        sunlight.goal = Some((goal, SHADE_REACHES_M, dir.join("daemon.control.json")));

        let mut atlas = ghost_world::Atlas::default();
        let sys = atlas.system_mut(SYS_A);
        sys.record_stars(&[[0.0; 3]], 1_000);
        sys.frostline_m = Some(sunlight.frostline_m);
        sys.shades = vec![AtlasShade {
            point: goal,
            occluder_ball_id: "rock-goal".into(),
            occluder_type_name: "Asteroid".into(),
            external_k: 2.7,
            verified_ms: 1_000,
            notes: String::new(),
        }];
        atlas.save(&dir.join("atlas.json")).unwrap();

        let mut game = LeapGame::new(start, goal, 0.0);
        game.set_leap_speed(2_110.0);
        (game.ship.internal_k, game.sunlight) = (20.0, Some(sunlight));
        game.may_wait_s = f64::INFINITY;
        if with_walls {
            game.mock.set_default(
                "list_collision_objects",
                json!({"objects": [{
                    "ball_id": "wall-1",
                    "type_name": "Creche 01",
                    "pieces": 500,
                    "boxes": 20,
                    "radius": 2_000.0,
                    "gap": 1_500.0
                }]}),
            );
        } else {
            game.mock.set_default("list_collision_objects", json!({"objects": []}));
        }

        let detour = WaypointDetourHook::in_process(move |_| {
            if with_walls {
                Ok(DetourReply::RockPath {
                    waypoints: vec![goal],
                    turn_radii_m: None,
                })
            } else {
                Ok(DetourReply::Clear)
            }
        });
        let mission = json!({
            "format": 1,
            "max_shell_injuries": 0.0,
            "steps": [{"do": "flight", "to": "point", "point": goal}]
        });
        put_on_stack(&dir, &mission.to_string());
        let (_, log) = Box::pin(watch_session_with_detour(
            &mut game,
            &dir,
            200,
            None,
            LocalOverlay::default(),
            Some(detour),
        ))
        .await
        .unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let sun = game.sunlight.unwrap();
        let reached = sun.ended_s.is_some() && !sun.is_deadly();
        let moved_m = norm(sub(game.position, start));
        let plan = named(&log, "flight_plan").first().cloned();
        let failed = named(&log, "goal_failed");
        (reached, game.flown_from.is_empty(), !game.engaged.is_empty(), moved_m, plan, failed)
    };

    // 1. With walls within 10 km and detour_hook set: fly_to_point flies sublight, so
    //    preflight refuses before leaving and logs the sublight forecast in flight_plan.
    let (reached_w, no_fly_to_w, leaped_w, moved_w, plan_w, failed_w) =
        run_case("with_walls", true).await;
    assert!(
        !reached_w && no_fly_to_w && !leaped_w && moved_w < 1.0,
        "10 km walled hot-sun flight with max_shell_injuries=0 must refuse before leaving: moved={moved_w:.1} plan={plan_w:?}, failed={failed_w:?}"
    );
    let forecast_w = plan_w
        .as_ref()
        .and_then(|p| p["expected_shell_injuries"].as_f64())
        .unwrap_or(0.0);
    assert!(
        forecast_w > 0.0 && plan_w.as_ref().and_then(|p| p["reachable"].as_bool()) == Some(false),
        "flight_plan must log the sublight injury forecast before leaving: {plan_w:?}"
    );
    assert!(
        failed_w.iter().any(|f| {
            f["error"]
                .as_str()
                .is_some_and(|e| e.contains("too_hot") && e.contains("planned"))
        }),
        "expected preflight heat refusal, got: {failed_w:?}"
    );

    // 2. Without walls: the exact same 10 km flight goes by Leap and leaves cleanly.
    let (reached_open, no_fly_to_open, leaped_open, moved_open, plan_open, failed_open) =
        run_case("without_walls", false).await;
    assert!(
        reached_open && leaped_open && moved_open > 5_000.0,
        "10 km open hot-sun flight must go by Leap and reach goal (reached={reached_open}, no_fly_to={no_fly_to_open}, leaped={leaped_open}, moved={moved_open:.1}, plan={plan_open:?}, failed={failed_open:?})"
    );
}


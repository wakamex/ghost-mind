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
    /// Planner's pre-departure forecast total time (s), if `flight_plan` ran.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    forecast_s: Option<f64>,
    /// Planner's pre-departure forecast Shell injuries, if `flight_plan` ran.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    forecast_injuries: Option<f64>,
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
    });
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
    let go = || json!([{"do": "travel", "point": "GOAL"}]);
    let then_wait = || json!([{"do": "travel", "point": "GOAL"}, {"do": "wait", "seconds": 600}]);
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
    let then_wait = || json!([{"do": "travel", "point": "GOAL"}, {"do": "wait", "seconds": 600}]);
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


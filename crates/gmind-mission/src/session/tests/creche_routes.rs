//! Multi-chamber structure routes flown end to end by the full daemon in simulated 3D solid walls,
//! sunlight, and Shell injuries, against a saved baseline.
//!
//! `creche_routes.json` holds an anonymous, origin-relative hollow structure (`OrientedBox` slabs)
//! and 16 routes covering the five `nav_fuzz` strata (`interior`, `egress`, `ingress`, `long`,
//! `pocket`) with zero private world locations. `creche_routes_baseline.json` holds what the daemon
//! makes of them. Any change that sends a path through a wall, loses a route, injures the pilot
//! more, or slows the set down beyond tolerance fails here. After a change meant to improve the
//! baseline, run with `GMIND_ACCEPT_CRECHE_ROUTES=1` and commit the updated baseline.

use super::*;
use ghost_world::atlas::AtlasShade;
use ghost_world::shapes::OrientedBox;
use gmind_testgame::{Sunlight, WallWorld};
use serde::{Deserialize, Serialize};

const STAR_AWAY_M: f64 = 1.5e10;
const GOAL_REACH_M: f64 = 120.0;
const LONGEST_TRIP_S: u64 = 600;
const SLOWER: f64 = 1.02;

#[derive(Deserialize)]
struct CrecheRouteCorpus {
    /// `[center, half_extents]` pairs in local metres around the structure origin.
    structure_boxes: Vec<[Vec3; 2]>,
    /// Known verified shade points in local metres.
    shades: Vec<Vec3>,
    routes: Vec<CrecheRoute>,
}

#[derive(Clone, Deserialize)]
struct CrecheRoute {
    name: String,
    stratum: String,
    start: Vec3,
    goal: Vec3,
    step: String,
    sun_k: f64,
    internal_k: f64,
    leap_mps: f64,
    goal_in_shade: bool,
    direct_blocked: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct WallRouteOutcome {
    name: String,
    stratum: String,
    /// `None` when the ship did not reach the goal alive with zero wall hits.
    trip_s: Option<f64>,
    wall_hits: usize,
    min_clearance_m: f64,
    injuries: f64,
    peak_k: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    refused: Option<String>,
}

fn build_wall_world(corpus: &CrecheRouteCorpus) -> WallWorld {
    let origin = [STAR_AWAY_M, 0.0, 0.0];
    let boxes = corpus
        .structure_boxes
        .iter()
        .map(|&[center, half]| OrientedBox {
            center: add(origin, center),
            axes: [
                [half[0], 0.0, 0.0],
                [0.0, half[1], 0.0],
                [0.0, 0.0, half[2]],
            ],
        })
        .collect();
    WallWorld::new("creche-hull", "Structure", boxes)
}

async fn fly_route_case(
    number: usize,
    corpus: &CrecheRouteCorpus,
    wall_world: &WallWorld,
    route: &CrecheRoute,
    hook: crate::WaypointDetourHook,
) -> WallRouteOutcome {
    let origin = [STAR_AWAY_M, 0.0, 0.0];
    let place = |local: Vec3| add(origin, local);
    let (start, goal) = (place(route.start), place(route.goal));

    let dir = temp_dir(&format!("creche_route_{number}_{}", route.name));
    let mut sunlight = Sunlight::of(route.sun_k, origin, route.internal_k);
    sunlight.wall_scene = Some(wall_world.shadow_scene(origin, sunlight.frostline_m));
    sunlight.goal = Some((goal, GOAL_REACH_M, dir.join("daemon.control.json")));

    let mut atlas = ghost_world::Atlas::default();
    let system = atlas.system_mut(SYS_A);
    system.record_stars(&[[0.0; 3]], 1_000);
    system.frostline_m = Some(sunlight.frostline_m);
    let known: Vec<Vec3> = corpus.shades.iter().map(|&s| place(s)).collect();
    system.shades = known
        .iter()
        .enumerate()
        .map(|(idx, &point)| AtlasShade {
            point,
            occluder_ball_id: format!("creche-shade-{idx}"),
            occluder_type_name: "Structure".into(),
            external_k: 2.7,
            verified_ms: 1_000,
            notes: String::new(),
        })
        .collect();
    atlas.save(&dir.join("atlas.json")).unwrap();

    let mut game = LeapGame::new(start, goal, 0.0);
    game.set_leap_speed(route.leap_mps);
    game.ship.internal_k = route.internal_k;
    game.sunlight = Some(sunlight);
    game.wall_world = Some(wall_world.clone());
    game.may_wait_s = f64::INFINITY;

    let mission = match route.step.as_str() {
        "travel" => json!([{"do": "travel", "point": goal, "shade": route.goal_in_shade}]),
        _ => json!([{"do": "route", "point": goal}]),
    };
    put_on_stack(&dir, &mission.to_string());

    let (_, log) = Box::pin(watch_session_with_detour(
        &mut game,
        &dir,
        LONGEST_TRIP_S,
        None,
        LocalOverlay::default(),
        Some(hook),
    ))
    .await
    .unwrap();
    let _ = std::fs::remove_dir_all(&dir);

    let sunlight = game.sunlight.unwrap();
    let wall_hits = game.wall_hits;
    let min_clearance_m = if game.min_wall_clearance_m.is_finite() {
        (game.min_wall_clearance_m * 10.0).round() / 10.0
    } else {
        9999.0
    };
    let reached = sunlight.ended_s.filter(|_| !sunlight.is_deadly() && wall_hits == 0);
    let trip_s = reached.map(f64::round);
    let error = named(&log, "goal_error")
        .last()
        .map(|err| err["error"].as_str().unwrap_or_default().to_owned());
    let refused = if wall_hits > 0 {
        let first_pen = game
            .wall_hit_locations
            .first()
            .map(|(t, _, d)| format!("wall collision at {t:.1} s (depth {d:.1} m, {wall_hits} hits)"))
            .unwrap_or_else(|| format!("wall collision ({wall_hits} hits)"));
        Some(first_pen)
    } else {
        error.filter(|_| trip_s.is_none())
    };
    WallRouteOutcome {
        name: route.name.clone(),
        stratum: route.stratum.clone(),
        trip_s,
        wall_hits,
        min_clearance_m,
        injuries: sunlight.injuries.floor(),
        peak_k: sunlight.peak_k.round(),
        refused,
    }
}

fn fly_all_creche(corpus: &CrecheRouteCorpus, wall_world: &WallWorld) -> Vec<WallRouteOutcome> {
    let threads = std::thread::available_parallelism()
        .map_or(4, |count| count.get().div_ceil(2))
        .min(corpus.routes.len().max(1));
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut flown: Vec<(usize, WallRouteOutcome)> = std::thread::scope(|scope| {
        let work = || {
            let mut batch = Vec::new();
            loop {
                let idx = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(route) = corpus.routes.get(idx) else { return batch };
                let clock = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .start_paused(true)
                    .build()
                    .unwrap();
                let hook = wall_world.detour_hook();
                let run = std::panic::AssertUnwindSafe(|| {
                    clock.block_on(fly_route_case(idx, corpus, wall_world, route, hook))
                });
                let outcome = std::panic::catch_unwind(run).unwrap_or_else(|why| WallRouteOutcome {
                    name: route.name.clone(),
                    stratum: route.stratum.clone(),
                    trip_s: None,
                    wall_hits: 1,
                    min_clearance_m: 0.0,
                    injuries: 0.0,
                    peak_k: 0.0,
                    refused: Some(
                        why.downcast_ref::<String>()
                            .cloned()
                            .unwrap_or_else(|| "panicked".into()),
                    ),
                });
                batch.push((idx, outcome));
            }
        };
        let handles: Vec<_> = (0..threads).map(|_| scope.spawn(work)).collect();
        handles.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    flown.sort_by_key(|(idx, _)| *idx);
    flown.into_iter().map(|(_, out)| out).collect()
}

fn wall_losses(before: &[WallRouteOutcome], now: &[WallRouteOutcome]) -> Vec<String> {
    let mut losses = Vec::new();
    let (mut before_s, mut now_s) = (0.0, 0.0);
    let sum_injuries = |rows: &[WallRouteOutcome]| rows.iter().map(|o| o.injuries).sum::<f64>();
    let (inj_before, inj_now) = (sum_injuries(before), sum_injuries(now));
    if inj_now > inj_before * SLOWER {
        losses.push(format!("all creche routes cost {inj_now:.0} injuries instead of {inj_before:.0}"));
    }
    for (idx, (was, is)) in before.iter().zip(now).enumerate() {
        if is.wall_hits > 0 {
            losses.push(format!(
                "route {idx} ({}) hit a wall {} time(s) (min clearance {:.1} m): {}",
                is.name,
                is.wall_hits,
                is.min_clearance_m,
                is.refused.as_deref().unwrap_or("wall collision")
            ));
        }
        if is.injuries > was.injuries + 1.0 {
            losses.push(format!(
                "route {idx} ({}) costs {:.0} injuries instead of {:.0}",
                is.name, is.injuries, was.injuries
            ));
        }
        let Some(was_s) = was.trip_s else { continue };
        let Some(is_s) = is.trip_s else {
            losses.push(format!(
                "route {idx} ({}) is lost ({was_s:.0} s before): wall_hits={}, peak {:.0} K, {:.0} injuries, {}",
                is.name,
                is.wall_hits,
                is.peak_k,
                is.injuries,
                is.refused.as_deref().unwrap_or("no error told")
            ));
            continue;
        };
        before_s += was_s;
        now_s += is_s;
    }
    if now_s > before_s * SLOWER {
        losses.push(format!(
            "the creche routes that both reach take {now_s:.0} s instead of {before_s:.0} s"
        ));
    }
    losses
}

const CRECHE_ROUTES_EVAL: gmind_testgame::eval_gate::EvalSpec<'static> =
    gmind_testgame::eval_gate::EvalSpec {
        name: "creche_routes",
        root_crates: &["gmind-nav", "gmind-testgame", "gmind-spec"],
        extra_paths: &[
            "crates/gmind-mission/Cargo.toml",
            "crates/gmind-mission/src/",
        ],
        exclude_paths: &[
            "crates/gmind-mission/src/session/tests/arbiter.rs",
            "crates/gmind-mission/src/session/tests/escape.rs",
            "crates/gmind-mission/src/session/tests/fight.rs",
            "crates/gmind-mission/src/session/tests/flown_leaps.json",
            "crates/gmind-mission/src/session/tests/flown_leaps_baseline.json",
            "crates/gmind-mission/src/session/tests/machines.rs",
            "crates/gmind-mission/src/session/tests/rounds.rs",
            "crates/gmind-mission/src/session/tests/routes.rs",
            "crates/gmind-mission/src/session/tests/runs.rs",
            "crates/gmind-mission/src/session/tests/script.rs",
            "crates/gmind-mission/src/spec_tests/",
            "crates/gmind-mission/src/daemon/tests.rs",
            "crates/gmind-mission/src/wire_replay.rs",
        ],
        force_env_vars: &["GMIND_ACCEPT_CRECHE_ROUTES"],
    };

#[test]
fn creche_routes_fly_clear_of_walls_and_sun_against_baseline() {
    let workspace_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("gmind-mission lives under crates/gmind-mission");
    gmind_testgame::eval_gate::run_or_skip(&CRECHE_ROUTES_EVAL, workspace_root, || {
        let corpus: CrecheRouteCorpus =
            serde_json::from_str(include_str!("creche_routes.json")).unwrap();
        let wall_world = build_wall_world(&corpus);
        let origin = [STAR_AWAY_M, 0.0, 0.0];

        // Sanity-check every route's fixture geometry: free endpoints and real wall obstruction.
        for route in &corpus.routes {
            let s = add(origin, route.start);
            let g = add(origin, route.goal);
            assert!(
                wall_world.point_clearance_m(s) >= 28.3,
                "{}: start too close to wall ({:.1} m)",
                route.name,
                wall_world.point_clearance_m(s)
            );
            assert!(
                wall_world.point_clearance_m(g) >= 28.3,
                "{}: goal too close to wall ({:.1} m)",
                route.name,
                wall_world.point_clearance_m(g)
            );
            if route.direct_blocked {
                assert!(
                    wall_world.segment_penetrates(s, g, 28.3).is_some(),
                    "{}: expected straight line to intersect a wall",
                    route.name
                );
            }
        }

        let flown = fly_all_creche(&corpus, &wall_world);
        let reached: Vec<f64> = flown.iter().filter_map(|o| o.trip_s).collect();
        let wall_hits: usize = flown.iter().map(|o| o.wall_hits).sum();
        let injuries: f64 = flown.iter().map(|o| o.injuries).sum();
        println!(
            "{} of {} creche routes reached in {:.0} s, {wall_hits} wall hits, {injuries:.0} injuries",
            reached.len(),
            corpus.routes.len(),
            reached.iter().sum::<f64>(),
        );

        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("src/session/tests/creche_routes_baseline.json");
        if std::env::var_os("GMIND_ACCEPT_CRECHE_ROUTES").is_some() {
            let lines: Vec<String> = flown
                .iter()
                .map(|o| serde_json::to_string(o).unwrap())
                .collect();
            std::fs::write(&path, format!("[\n{}\n]\n", lines.join(",\n"))).unwrap();
            return;
        }
        let baseline: Vec<WallRouteOutcome> =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(baseline.len(), flown.len());
        let losses = wall_losses(&baseline, &flown);
        assert!(
            losses.is_empty(),
            "{} creche route losses against baseline:\n{}",
            losses.len(),
            losses.join("\n")
        );
    });
}

#[tokio::test(start_paused = true)]
async fn a_planner_that_sends_a_path_through_a_wall_fails_the_eval() {
    let corpus: CrecheRouteCorpus =
        serde_json::from_str(include_str!("creche_routes.json")).unwrap();
    let wall_world = build_wall_world(&corpus);

    // Check both a shaded interior bulkhead route and a hot sunlit exterior baffle route.
    for idx in [0usize, corpus.routes.len() - 1] {
        let route = &corpus.routes[idx];
        let good = fly_route_case(idx, &corpus, &wall_world, route, wall_world.detour_hook()).await;
        assert!(
            good.trip_s.is_some() && good.wall_hits == 0,
            "good planner must reach {} with 0 wall hits, got {good:?}",
            route.name
        );

        // A broken planner sends a direct chord straight through the obstructing wall.
        let broken_hook = crate::WaypointDetourHook::in_process(|query| {
            Ok(crate::DetourReply::RockPath {
                waypoints: vec![query.to],
                turn_radii_m: Some(vec![0.0]),
            })
        });
        let bad = fly_route_case(100 + idx, &corpus, &wall_world, route, broken_hook).await;
        assert!(
            bad.wall_hits > 0 && bad.trip_s.is_none(),
            "straight-through-wall planner on {} must record a wall collision and fail to reach, got {bad:?}",
            route.name
        );
        let losses = wall_losses(&[good], &[bad]);
        assert!(
            losses.iter().any(|l| l.contains("hit a wall")),
            "wall collision on {} must fail wall_losses, got {losses:?}",
            route.name
        );
    }
}

#[test]
fn a_wall_hit_or_lost_or_slower_or_more_harmful_route_counts_as_a_loss() {
    let ok = |name: &str, trip_s: Option<f64>, wall_hits: usize, injuries: f64| WallRouteOutcome {
        name: name.into(),
        stratum: "interior".into(),
        trip_s,
        wall_hits,
        min_clearance_m: if wall_hits > 0 { 0.0 } else { 42.0 },
        injuries,
        peak_k: 300.0,
        refused: None,
    };
    let before = [
        ok("r0", Some(100.0), 0, 0.0),
        ok("r1", Some(80.0), 0, 0.0),
        ok("r2", Some(50.0), 0, 1.0),
    ];
    assert!(wall_losses(&before, &before).is_empty());
    let now = [
        ok("r0", None, 1, 0.0),
        ok("r1", Some(90.0), 0, 3.0),
        ok("r2", Some(60.0), 0, 1.0),
    ];
    let told = wall_losses(&before, &now);
    assert!(told.iter().any(|s| s.contains("hit a wall")), "{told:?}");
    assert!(told.iter().any(|s| s.contains("is lost")), "{told:?}");
    assert!(told.iter().any(|s| s.contains("costs 3 injuries")), "{told:?}");
    assert!(told.iter().any(|s| s.contains("take 150 s instead of 130 s")), "{told:?}");
}

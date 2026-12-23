//! Cuts rock with a mining beam and keeps the beam on it. The beam cuts where its line first meets rock
//! that is left, so one held on the same point bores a hole and then cuts nothing.

use crate::exec::ExecContext;
use crate::exec::escape::{break_off, check_stop_or_combat_signal};
use crate::exec::harvest::tell_parked_from_moving;
use crate::exec::pace::{Patience, SOON, up_to, wait_for};
use crate::resolve::parse_vec3;
use crate::safety::{
    SafetySnapshot, SafetyVerdict, certify_aim_mining_live, certify_start_mining_live,
    ensure_certified, evaluate_inflight,
};
use anyhow::{Context, Result, anyhow, bail};
use ghost_world::shapes::{Vec3, add, cross, dot, norm, normalize, scale, sub};
use gmind_client::GhostClient;
use serde_json::{Value, json};
use std::f64::consts::PI;
use std::sync::Mutex;
use std::time::Duration;
use tokio::time::Instant;

/// Within this time after a small swing the beam reports whether it hits (28 of 31 swings).
const SETTLES: Duration = Duration::from_millis(500);
/// How often a beam gets that time when there is no other point to go to. One that slips off its rock is
/// back on it within 3.1 s (30 cuts), or not at all.
const LOOKS_IN_PLACE: usize = 7;
/// Distance from a hole to the next aim. The beam breaks off pieces about 15 m across.
const BESIDE_M: f64 = 25.0;

/// A rock, which can be part of an asteroid made of several: the beam cuts whichever is in front.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Rock {
    system: u64,
    centre: Vec3,
    radius_m: f64,
}

impl Rock {
    /// The rock as the ship sees it. `None` when the game does not say where it is.
    pub(crate) async fn see(
        client: &mut impl GhostClient,
        ball_id: &str,
        snap: &SafetySnapshot,
    ) -> Option<Self> {
        let ship = snap.position?;
        let way = client.call("get_direction", json!({"ball_id": ball_id})).await.ok()?;
        let surface_m = way["distance"].as_f64()?;
        let centre_m = way["centre_distance"].as_f64().unwrap_or(surface_m);
        Some(Self {
            system: snap.solar_system_id,
            centre: add(ship, scale(parse_vec3(&way["direction"])?, centre_m)),
            radius_m: centre_m - surface_m,
        })
    }

    /// Whether both are parts of the same asteroid, which overlap.
    pub(crate) fn is_at(&self, other: &Self) -> bool {
        let overlap_m = self.radius_m.max(other.radius_m);
        self.system == other.system && norm(sub(self.centre, other.centre)) < overlap_m
    }

    /// Points to aim at when the beam is through at `face`, all given from the rock's centre: ever farther
    /// around it, across the line of sight. They find what is left of the rock wherever it is, unless
    /// that is less than a third as wide.
    fn aims_around(&self, face: Vec3, ship: Vec3) -> Vec<Vec3> {
        let Some(sight) = normalize(sub(self.centre, ship)) else {
            return Vec::new();
        };
        let up = if sight[1].abs() < 0.9 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
        let right = normalize(cross(sight, up)).unwrap_or(up);
        let up = cross(right, sight);
        let golden_angle = PI * (3.0 - 5f64.sqrt());
        (1..)
            .map(f64::from)
            .map(|n| (BESIDE_M * n.powf(0.7), n * golden_angle))
            .take_while(|(away_m, _)| *away_m <= 2.0 * self.radius_m)
            .map(|(away_m, turn)| add(scale(right, away_m * turn.cos()), scale(up, away_m * turn.sin())))
            .map(|beside| add(face, beside))
            .filter(|aim| norm(sub(*aim, scale(sight, dot(*aim, sight)))) <= self.radius_m)
            .collect()
    }
}

/// Where in space the beam last hit each asteroid. The next cut there starts at that point, whichever of
/// its rocks is the target.
#[derive(Debug, Default)]
pub struct Faces(Mutex<Vec<(Rock, Vec3)>>);

impl Faces {
    /// The point as seen from the centre of `rock`, which is itself the aim for a rock not cut yet.
    fn of(&self, rock: &Rock) -> Vec3 {
        let faces = self.0.lock().expect("nothing panics while holding it");
        let cut = faces.iter().find(|(cut, _)| cut.is_at(rock));
        cut.map_or([0.0; 3], |(_, face)| sub(*face, rock.centre))
    }

    fn keep(&self, rock: Rock, face: Vec3) {
        let mut faces = self.0.lock().expect("nothing panics while holding it");
        faces.retain(|(cut, _)| !cut.is_at(&rock));
        faces.push((rock, face));
    }
}

/// How a cut went.
#[derive(Debug, Default)]
pub(crate) struct Cut {
    pub seconds: f64,
    /// How often the beam was moved.
    pub moves: usize,
    /// Whether the beam was seen on the rock.
    pub hit: bool,
    /// Whether no aim at the rock hit it any more.
    pub used_up: bool,
}

/// The beam of a laser, held on a point of a rock.
struct Beam<'a> {
    laser: &'a Value,
    ball_id: &'a str,
    rock: Option<Rock>,
    /// The point, given from the rock's centre.
    aim: Vec3,
    moves: usize,
    /// How the ship and its company were at the last look.
    snap: SafetySnapshot,
}

/// Holds the beam on a rock for `length`, from where the last cut there ended. When it hits nothing any
/// more it moves across the rock until it does, and the time for that is added.
pub(crate) async fn cut(
    client: &mut impl GhostClient,
    laser: &Value,
    ball_id: &str,
    rock: Option<Rock>,
    length: Duration,
    snap: &SafetySnapshot,
    ctx: &mut ExecContext<'_>,
) -> Result<Cut> {
    let options = ctx.options;
    let aim = rock.map_or([0.0; 3], |rock| options.faces.of(&rock));
    let mut beam = Beam { laser, ball_id, rock, aim, moves: 0, snap: snap.clone() };
    let zones = &options.overlay.avoid_zones;
    let start = certify_start_mining_live(client, snap, ball_id, beam.target(aim), zones).await;
    ensure_certified("harvest", start)?;
    beam.turn_on(client, ctx).await?;
    let cut = beam.hold(client, length, ctx).await;
    let _ = client.call("stop_mining", json!({"module_id": laser})).await;
    cut
}

impl Beam<'_> {
    /// Where in space a point of the rock is.
    fn target(&self, aim: Vec3) -> Option<Vec3> {
        self.rock.map(|rock| add(rock.centre, aim))
    }

    /// Whether the beam hits nothing, or something in front of the asteroid or behind it. The far side of
    /// its other rocks is at most two radii away, and the ship moves between two reads.
    fn misses(&self, state: &Value) -> bool {
        let seen = self.rock.zip(self.snap.position).zip(state["reach"].as_f64());
        let elsewhere = seen.is_some_and(|((rock, ship), reach)| {
            (reach - norm(sub(rock.centre, ship))).abs() > 3.0 * rock.radius_m
        });
        elsewhere || state["hitting"] == false
    }

    async fn hold(
        &mut self,
        client: &mut impl GhostClient,
        length: Duration,
        ctx: &mut ExecContext<'_>,
    ) -> Result<Cut> {
        let options = ctx.options;
        let started = Instant::now();
        let looks = length.as_secs().div_ceil(2).clamp(1, options.max_flight_polls.max(1) as u64);
        let poll = options.poll_interval;
        let mut patience = Patience::new(looks as usize, up_to(Duration::from_secs(2), poll));
        let mut searched = Duration::ZERO;
        let mut cut = Cut::default();
        loop {
            let left = (length + searched).saturating_sub(started.elapsed());
            let events = ["beam_failed", "beam_hit_changed", "module_empty"];
            if !patience.wait(client, &events, left.min(poll)).await
                || started.elapsed() >= length + searched
            {
                break;
            }
            let state = self.look(client, None, ctx).await?;
            if state["firing"] == false {
                break;
            }
            if !self.misses(&state) {
                cut.hit |= state["hitting"] == true;
                continue;
            }
            // Among crumbs the search takes longer than the cutting.
            if searched >= length {
                break;
            }
            let since = Instant::now();
            if !self.find_rock(client, ctx).await? {
                cut.used_up = true;
                break;
            }
            cut.hit = true;
            searched += since.elapsed();
        }
        cut.seconds = started.elapsed().as_secs_f64();
        cut.moves = self.moves;
        Ok(cut)
    }

    /// Moves a beam that hits nothing until it is on the rock again. False when it hits nowhere.
    async fn find_rock(
        &mut self,
        client: &mut impl GhostClient,
        ctx: &mut ExecContext<'_>,
    ) -> Result<bool> {
        let options = ctx.options;
        let seen = self.rock.zip(self.snap.position);
        let around = seen.map_or_else(Vec::new, |(rock, ship)| rock.aims_around(self.aim, ship));
        let in_place = if around.is_empty() { LOOKS_IN_PLACE } else { 1 };
        for aim in std::iter::repeat_n(self.aim, in_place).chain(around) {
            if aim != self.aim {
                let (Some(from), Some(to)) = (self.target(self.aim), self.target(aim)) else {
                    break;
                };
                let zones = &options.overlay.avoid_zones;
                let id = self.ball_id;
                let swing = certify_aim_mining_live(client, &self.snap, id, from, to, zones).await;
                if ensure_certified("harvest", swing).is_err() {
                    continue;
                }
                let point = json!({"module_id": self.laser, "x": aim[0], "y": aim[1], "z": aim[2]});
                if client.call("aim_mining", point).await.is_err() {
                    // The game has dropped the beam, which the next look at it shows.
                    return Ok(true);
                }
                self.aim = aim;
                self.moves += 1;
            }
            // What the beam crosses on its way says nothing about the aim, so no event ends this wait.
            wait_for(client, &[], up_to(SETTLES, options.poll_interval)).await;
            let state = self.look(client, None, ctx).await?;
            if !self.misses(&state) {
                if let Some((rock, face)) = self.rock.zip(self.target(self.aim)) {
                    options.faces.keep(rock, face);
                }
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Turns the beam on, as soon as the laser is over the cooldown from its last cut.
    async fn turn_on(
        &mut self,
        client: &mut impl GhostClient,
        ctx: &mut ExecContext<'_>,
    ) -> Result<()> {
        let poll = ctx.options.poll_interval;
        let mut patience = Patience::new(3, poll.min(Duration::from_secs(3)));
        let [x, y, z] = self.aim;
        let on = json!({"module_id": self.laser, "ball_id": self.ball_id, "x": x, "y": y, "z": z});
        let mut refused = None;
        loop {
            if !self.cooling(client).await {
                let Err(err) = client.call("start_mining", on.clone()).await else {
                    return Ok(());
                };
                let why = format!("{err:#}").to_ascii_lowercase();
                let passing = ["cooldown", "active", "stopping", "cannot activate", "cannotactivate"];
                if !passing.iter().any(|reason| why.contains(reason)) {
                    return Err(err).context("start_mining failed");
                }
                if why.contains("active") {
                    let _ = client.call("stop_mining", json!({"module_id": self.laser})).await;
                }
                refused = Some(err);
            }
            // No event tells when the laser is ready.
            if !patience.wait(client, &[], SOON.min(poll)).await {
                let err = refused.unwrap_or_else(|| anyhow!("the laser stays on cooldown"));
                return Err(err).context("start_mining failed");
            }
            if let Some(signal) = check_stop_or_combat_signal(ctx.options) {
                self.look(client, Some(signal), ctx).await?;
            }
        }
    }

    async fn cooling(&self, client: &mut impl GhostClient) -> bool {
        let abilities = client.call("list_abilities", json!({})).await.unwrap_or_default();
        let mut modules = abilities["modules"].as_array().into_iter().flatten();
        modules.any(|module| module["module_id"] == *self.laser && module["cooldown"] == true)
    }

    /// Looks after the ship during a cut, as often as in flight, and reads the state of the beam. Turns the beam off
    /// before the step ends for a stop or a `signal` from the game, and before the ship gets away from a danger.
    async fn look(
        &mut self,
        client: &mut impl GhostClient,
        signal: Option<(bool, String)>,
        ctx: &mut ExecContext<'_>,
    ) -> Result<Value> {
        let laser = json!({"module_id": self.laser});
        let signal = signal.or_else(|| check_stop_or_combat_signal(ctx.options));
        if let Some((true, reason)) = signal {
            let _ = client.call("stop_mining", laser).await;
            bail!("harvest stopped cleanly: {reason}");
        }
        if signal.is_some() || ctx.look_due().is_zero() {
            self.snap = ctx.read(client).await?;
            tell_parked_from_moving(client, &mut self.snap, ctx).await;
        }
        let mut reasons: Vec<String> = signal.into_iter().map(|(_, reason)| reason).collect();
        if let SafetyVerdict::Refuse(more) =
            evaluate_inflight(&self.snap, ctx.baseline_hull_damage, &ctx.limits)
        {
            reasons.extend(more);
        }
        if reasons.is_empty() {
            return Ok(client.call("get_beam_state", laser).await.unwrap_or_default());
        }
        let _ = client.call("stop_mining", laser).await;
        let label = "aborted during harvest";
        Err(break_off(client, label, &reasons).await)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exec::harvest::{HarvestParams, execute_harvest};
    use crate::exec::leap_game::LeapGame;
    use crate::runner::RunOptions;
    use crate::safety::SafetyLimits;
    use ghost_world::safety_filter::{NearbyPlayer, check_beam_corridor};
    use std::collections::BTreeMap;
    use std::sync::Arc;

    const CENTRE: Vec3 = [500_000.0, 0.0, 0.0];
    const RADIUS_M: f64 = 325.0;

    /// A ship in the shade of an asteroid of five rocks, `away_m` from its centre.
    fn asteroid(away_m: f64) -> LeapGame {
        let mut game = LeapGame::new(add(CENTRE, [away_m, 0.0, 0.0]), CENTRE, 0.0);
        game.rock = Some((CENTRE, RADIUS_M));
        game.parts = vec![("rock-2", 291.0), ("rock-3", 282.0), ("rock-4", 259.0), ("rock-5", 254.0)];
        game
    }

    async fn harvest(
        game: &mut LeapGame,
        opts: &RunOptions,
        max_cuts: usize,
        cut_s: u64,
    ) -> Result<Value> {
        let yields = BTreeMap::from([("Silicate Ore".to_owned(), 1.0)]);
        let params = HarvestParams {
            target: None,
            kind: "Silicate",
            stock: 1_000.0,
            yields: &yields,
            max_cuts: Some(max_cuts),
            cut_s: Some(cut_s),
            max_rock_s: None,
            search_range_m: None,
            require_clear_exit: None,
        };
        // Each is a step of its own.
        let opts = RunOptions { progress: Arc::default(), ..opts.clone() };
        execute_harvest(game, &params, &mut ExecContext::new(0.0, &opts)).await
    }

    #[tokio::test(start_paused = true)]
    async fn a_beam_that_is_through_moves_to_rock_and_later_cuts_start_there() {
        let opts = RunOptions::default();
        let mut game = asteroid(1_505.0);
        game.gone = vec![([0.0; 3], 12.0)];
        let out = harvest(&mut game, &opts, 2, 35).await.unwrap();
        assert_eq!(out["cuts"], 2);
        // Another mission, some minutes later.
        game.pass(600.0).await;
        harvest(&mut game, &opts, 1, 35).await.unwrap();

        let [(moved_s, found)] = game.aims[..] else {
            panic!("moved {} times", game.aims.len());
        };
        assert!(moved_s < 2.0, "moved after {moved_s:.1} s");
        assert!((norm(found) - 25.0).abs() < 0.1, "{found:?}");
        let rock = || "rock-1".to_owned();
        assert_eq!(game.cut_at, [(rock(), [0.0; 3]), (rock(), found), (rock(), found)]);
        assert!((104.5..106.5).contains(&game.on_rock_s), "{} s on rock", game.on_rock_s);
        let cuts_s: f64 = game.cuts_s.iter().sum();
        assert!(cuts_s - game.on_rock_s < 2.0, "{:?}", game.cuts_s);
    }

    #[tokio::test(start_paused = true)]
    async fn a_cut_lasts_until_the_beam_was_on_rock_long_enough() {
        let mut game = asteroid(1_505.0);
        game.bore_s = 10.0;
        harvest(&mut game, &RunOptions::default(), 1, 35).await.unwrap();
        assert_eq!(game.aims.len(), 3, "through every 10 s");
        assert!((35.0..37.0).contains(&game.on_rock_s), "{} s on rock", game.on_rock_s);
        assert!(game.cuts_s[0] < 40.0, "{:?}", game.cuts_s);
    }

    #[tokio::test(start_paused = true)]
    async fn a_cut_among_crumbs_ends_when_the_search_takes_longer() {
        let mut game = asteroid(1_505.0);
        game.bore_s = 0.8;
        harvest(&mut game, &RunOptions::default(), 1, 35).await.unwrap();
        assert!(game.aims.len() > 15, "{} aims", game.aims.len());
        assert!((40.0..75.0).contains(&game.cuts_s[0]), "{:?}", game.cuts_s);
    }

    #[tokio::test(start_paused = true)]
    async fn a_hit_turns_the_beam_off_before_the_ship_gets_away() {
        // On rock, and while the beam looks for some. `LeapGame` takes no cast with the beam on.
        for gone in [vec![], vec![([0.0; 3], 1_000.0)]] {
            let mut game = asteroid(1_505.0);
            game.fit_cast_gear();
            (game.gone, game.hits) = (gone, vec![(5.0, 30.0)]);
            let signals = Some(game.signals.clone());
            let opts = RunOptions { signals, ..RunOptions::default() };
            let cuts = r#"[{"do": "harvest", "kind": "Silicate", "yields": {"Silicate Ore": 1}, "stock": 1000, "cut_s": 35}]"#;
            let cuts = crate::step::parse_mission_str(cuts).unwrap();
            let err = Box::pin(crate::runner::run_mission(&mut game, &cuts, &opts)).await.unwrap_err();
            let err = format!("{err:#}");
            assert!(err.contains("displaced by escape Hit"), "{err}");
            assert_eq!((game.cuts_s.len(), game.cut_at.len()), (1, 1));
            assert!(game.cuts_s[0] < 7.0, "{:?}", game.cuts_s);
            assert_eq!(game.casts.len(), 1, "stayed: {err}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_rock_is_used_up_only_when_no_aim_hits_it() {
        for (gone, left) in [
            (([0.0; 3], 200.0), "a ring"),
            (([0.0, 130.0, 0.0], 260.0), "a piece below"),
            (([0.0, 0.0, -130.0], 260.0), "a piece on one side"),
        ] {
            let mut game = asteroid(1_505.0);
            game.gone = vec![gone];
            let out = harvest(&mut game, &RunOptions::default(), 1, 35).await.unwrap();
            assert_eq!(out["cuts"], 1, "{left}");
            assert!((34.0..36.0).contains(&game.on_rock_s), "{left}: {} s", game.on_rock_s);
        }

        let mut game = asteroid(1_505.0);
        game.gone = vec![([0.0; 3], 1_000.0)];
        let opts = RunOptions::default();
        let err = harvest(&mut game, &opts, 5, 35).await.unwrap_err();
        let err = format!("{err:#}");
        assert!(err.contains("1 place(s) with nothing left to cut"), "{err}");
        assert_eq!(game.cut_at.len(), 1, "the other rocks share the place: {:?}", game.cut_at);
        assert!(game.aims.len() > 30, "gave up after {}", game.aims.len());
        assert!(game.time_s < 60.0, "took {:.0} s", game.time_s);
        // Later harvests do not come back for it.
        game.position = add(game.position, [0.0, 40_000.0, 0.0]);
        (game.sunny_k, game.sun_k, game.hides) = (200.0, 22.7, |_, _| true);
        let flights = game.flown_from.len();
        let err = harvest(&mut game, &opts, 5, 35).await.unwrap_err().to_string();
        assert!(err.contains("(saw none; scans"), "{err}");
        assert_eq!(game.flown_from.len(), flights);
    }

    #[test]
    fn a_kept_point_is_the_same_for_every_rock_of_an_asteroid() {
        let rock = Rock { system: 1, centre: CENTRE, radius_m: 210.0 };
        let part = Rock { centre: add(CENTRE, [0.0, 72.0, 0.0]), radius_m: 200.0, ..rock };
        let faces = Faces::default();
        assert_eq!(faces.of(&rock), [0.0; 3], "not cut yet");
        faces.keep(part, add(CENTRE, [0.0, 90.0, 5.0]));
        faces.keep(rock, add(CENTRE, [0.0, 90.0, 30.0]));
        assert_eq!(faces.of(&rock), [0.0, 90.0, 30.0]);
        assert_eq!(faces.of(&part), [0.0, 18.0, 30.0]);
        let beside = Rock { centre: add(CENTRE, [0.0, 250.0, 0.0]), ..rock };
        let elsewhere = Rock { system: 2, ..rock };
        assert_eq!((faces.of(&beside), faces.of(&elsewhere)), ([0.0; 3], [0.0; 3]));
    }

    #[test]
    fn aims_find_all_that_is_left_of_a_rock_from_a_third_of_its_width_on() {
        let rock = Rock { system: 1, centre: CENTRE, radius_m: RADIUS_M };
        let left_m = RADIUS_M / 3.0;
        for sight in [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.6, 0.0, 0.8]] {
            let ship = sub(CENTRE, scale(sight, 1_505.0));
            let side = normalize(cross(sight, [0.3, 0.5, -0.4])).unwrap();
            let up = cross(side, sight);
            let across = |x: f64, y: f64| add(scale(side, x), scale(up, y));
            for face in [across(0.0, 0.0), across(280.0, 0.0), across(-150.0, 240.0)] {
                let mut aims = rock.aims_around(face, ship);
                assert!((norm(sub(aims[0], face)) - 25.0).abs() < 0.1 || norm(aims[0]) < RADIUS_M);
                assert!(aims.len() < 50, "{} aims", aims.len());
                assert!(aims.iter().all(|aim| norm(*aim) <= RADIUS_M && dot(*aim, sight).abs() < 1e-6));
                aims.push(face);
                for step in 0..2_500 {
                    let (x, y) = (f64::from(step % 50) - 24.5, f64::from(step / 50) - 24.5);
                    let left = across(x * 9.0, y * 9.0);
                    let found = aims.iter().any(|aim| norm(sub(*aim, left)) < left_m);
                    assert!(found || norm(left) > RADIUS_M - left_m, "missed {left:?} from {face:?}");
                }
            }
        }
        let small = Rock { radius_m: 20.0, ..rock };
        assert!(small.aims_around([0.0; 3], [0.0; 3]).is_empty());
    }

    #[tokio::test(start_paused = true)]
    async fn a_beam_that_slips_off_a_small_rock_gets_time_to_come_back() {
        for (beam_misses_s, seconds) in [
            ((f64::INFINITY, f64::INFINITY), 35.0..35.4),
            ((10.0, 13.1), 38.1..39.0),
            ((10.0, f64::INFINITY), 13.5..15.0),
        ] {
            let mut game = asteroid(1_505.0);
            (game.rock, game.parts) = (Some((CENTRE, 20.0)), Vec::new());
            game.beam_misses_s = beam_misses_s;
            let out = harvest(&mut game, &RunOptions::default(), 1, 35).await;
            assert_eq!(game.cuts_s.len(), 1, "{out:?}");
            assert!(game.aims.is_empty(), "{:?}", game.aims);
            let cut_s = game.cuts_s[0];
            assert!(seconds.contains(&cut_s), "beam off at {beam_misses_s:?}: cut of {cut_s:.1} s");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_beam_that_ends_on_something_else_is_not_on_the_rock() {
        for wall_m in [400.0, 4_000.0] {
            let mut game = asteroid(1_505.0);
            (game.gone, game.wall_m) = (vec![([0.0; 3], 12.0)], Some(wall_m));
            harvest(&mut game, &RunOptions::default(), 1, 35).await.unwrap();
            assert_eq!(game.aims.len(), 1, "wall at {wall_m} m");
            assert!((34.0..36.0).contains(&game.on_rock_s), "{} s on rock", game.on_rock_s);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn the_laser_fires_again_once_it_has_cooled() {
        let mut game = asteroid(1_505.0);
        // Too short for a piece to break off, so nothing happens between the cuts.
        let _ = harvest(&mut game, &RunOptions::default(), 2, 3).await;
        assert_eq!((game.cuts_s.len(), game.fired_hot), (2, 0));
        let idle_s = game.time_s - game.cuts_s.iter().sum::<f64>();
        assert!((2.3..5.0).contains(&idle_s), "{idle_s:.1} s without the beam");
    }

    #[tokio::test(start_paused = true)]
    async fn the_beam_does_not_swing_near_another_ship() {
        let beside = add(CENTRE, [0.0, 420.0, 0.0]);
        let limits = SafetyLimits { parked_ok: true, parked_ok_limit: Some(12), ..SafetyLimits::default() };
        let opts = RunOptions { limits, ..RunOptions::default() };
        let mut game = asteroid(2_600.0);
        game.players = vec![("Bystander", beside, [0.0; 3])];
        game.gone = vec![([0.0; 3], 1_000.0)];
        let ship = game.position;
        let err = format!("{:#}", harvest(&mut game, &opts, 1, 35).await.unwrap_err());
        assert!(err.contains("nothing left to cut"), "{err}");
        let bystander = NearbyPlayer {
            ball_id: "Bystander".into(), name: "Bystander".into(), pos: beside, radius_m: 30.0, speed_mps: 0.0,
        };
        let mut from = CENTRE;
        for (_, aim) in &game.aims {
            let to = add(CENTRE, *aim);
            let beam = check_beam_corridor(ship, to, Some(from), std::slice::from_ref(&bystander));
            assert!(beam.clear, "{}", beam.reason);
            from = to;
        }
        assert!((15..35).contains(&game.aims.len()), "{} of 39 aims", game.aims.len());
        // The ship is looked after as often as in flight, and not at each of them.
        let (looks, time_s) = (game.calls["list_ships"], game.time_s);
        assert!((0.4..0.7).contains(&(looks as f64 / time_s)), "{looks} looks in {time_s:.0} s");
    }
}

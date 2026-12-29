//! Cuts rock with a mining beam and keeps the beam on it. The beam cuts where its line first meets rock
//! that is left, so one held on the same point bores a hole and then cuts nothing.

use crate::exec::ExecContext;
use crate::exec::escape::break_off;
use crate::exec::gate::{check_signals, check_step_snapshot};
use crate::exec::harvest::tell_parked_from_moving;
use crate::exec::pace::{Patience, SOON, up_to, wait_for};
use crate::resolve::parse_vec3;
use crate::safety::{
    SafetySnapshot, certify_aim_mining_live, certify_start_mining_live,
    ensure_certified, near_the_beam,
};
use anyhow::{Context, Result, anyhow};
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
/// How often its line is looked at while a ship keeps the beam off, and how many times at most. Half of the Silphids
/// moved on within 6 to 15 s, and nine of ten within 13 to 33 s.
const SHIP_LOOK: Duration = Duration::from_secs(1);
const SHIP_LOOKS: usize = 30;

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
    /// How long the beam waited for ships to leave its line, and who did not, which ended the cut.
    pub waited_s: f64,
    pub blocked_by: Option<String>,
}

/// The beam of a laser, held on a point of a rock.
struct Beam<'a> {
    laser: &'a Value,
    ball_id: &'a str,
    rock: Option<Rock>,
    /// The point, given from the rock's centre.
    aim: Vec3,
    moves: usize,
    /// How the ship and its company were at the last look, and whether the line of the beam was looked at since.
    snap: SafetySnapshot,
    is_checked: bool,
    /// How long ships near its line have interrupted it, and who did not leave.
    paused: Duration,
    blocked_by: Option<String>,
}

/// Holds the beam on a rock for `length`, from where the last cut there ended. When it hits nothing any
/// more it moves across the rock until it does, and the time for that is added. It is off while another ship is near its
/// line, because a Silphid that it touches brings its Guard down on the ship.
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
    let (snap, paused, since) = (snap.clone(), Duration::ZERO, Instant::now());
    let mut beam = Beam { laser, ball_id, rock, aim, moves: 0, snap, is_checked: true, paused, blocked_by: None };
    let is_free = beam.has_free_line(client, ctx).await?;
    let (waited, mut cut) = (since.elapsed(), Cut::default());
    if is_free {
        let zones = &options.overlay.avoid_zones;
        let start = certify_start_mining_live(client, &beam.snap, ball_id, beam.target(aim), zones).await;
        ensure_certified("harvest", start)?;
        if beam.turn_on(client, ctx).await? {
            let held = beam.hold(client, length, ctx).await;
            let _ = client.call("stop_mining", json!({"module_id": laser})).await;
            cut = held?;
        } else {
            cut.used_up = true;
        }
    }
    Ok(Cut { waited_s: (waited + beam.paused).as_secs_f64(), blocked_by: beam.blocked_by, ..cut })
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
            let ends = length + searched + self.paused;
            let left = ends.saturating_sub(started.elapsed());
            let events = ["beam_failed", "beam_hit_changed", "module_empty"];
            if !patience.wait(client, &events, left.min(poll)).await || started.elapsed() >= ends {
                break;
            }
            let state = self.look(client, None, ctx).await?;
            if state["firing"] == false || !self.spares_ships(client, ctx).await? {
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
                cut.used_up = self.blocked_by.is_none();
                break;
            }
            cut.hit = true;
            searched += since.elapsed();
        }
        cut.seconds = started.elapsed().saturating_sub(self.paused).as_secs_f64();
        cut.moves = self.moves;
        Ok(cut)
    }

    /// Waits until no ship is near the line of the beam, which is off. False when one stays there.
    async fn has_free_line(&mut self, client: &mut impl GhostClient, ctx: &mut ExecContext<'_>) -> Result<bool> {
        let look = up_to(SHIP_LOOK, ctx.options.poll_interval);
        let mut patience = Patience::new(SHIP_LOOKS, look);
        let mut blocked = None;
        while let Some(who) = near_the_beam(client, &self.snap, self.target(self.aim)).await {
            if let Some(log) = &ctx.options.log {
                blocked.get_or_insert_with(|| crate::telemetry::Interval::new(log, crate::telemetry::Wait::AnotherAsset,
                    json!({"until":"beam_line_clear","timeout_ms":look.as_millis()*SHIP_LOOKS as u128})));
            }
            if !patience.wait(client, &[], look).await {
                self.blocked_by = Some(who);
                return Ok(false);
            }
            self.look(client, None, ctx).await?;
        }
        Ok(true)
    }

    /// Interrupts the beam while a ship is near its line, of which each look at the company tells anew. False when one
    /// stays there.
    async fn spares_ships(&mut self, client: &mut impl GhostClient, ctx: &mut ExecContext<'_>) -> Result<bool> {
        if std::mem::replace(&mut self.is_checked, true)
            || near_the_beam(client, &self.snap, self.target(self.aim)).await.is_none()
        {
            return Ok(true);
        }
        let since = Instant::now();
        let _ = client.call("stop_mining", json!({"module_id": self.laser})).await;
        let is_free = self.has_free_line(client, ctx).await?;
        let resumed = if is_free {
            self.turn_on(client, ctx).await?
        } else {
            false
        };
        self.paused += since.elapsed();
        Ok(resumed)
    }

    /// Moves a beam that hits nothing until it is on the rock again. False when it hits nowhere, and when ships near the
    /// line keep it from finding out.
    async fn find_rock(
        &mut self,
        client: &mut impl GhostClient,
        ctx: &mut ExecContext<'_>,
    ) -> Result<bool> {
        let options = ctx.options;
        let seen = self.rock.zip(self.snap.position);
        let around = seen.map_or_else(Vec::new, |(rock, ship)| rock.aims_around(self.aim, ship));
        let in_place = if around.is_empty() { LOOKS_IN_PLACE } else { 1 };
        let mut in_the_way = None;
        for aim in std::iter::repeat_n(self.aim, in_place).chain(around) {
            if aim != self.aim {
                let (Some(from), Some(to)) = (self.target(self.aim), self.target(aim)) else {
                    break;
                };
                let zones = &options.overlay.avoid_zones;
                let id = self.ball_id;
                let swing = certify_aim_mining_live(client, &self.snap, id, from, to, zones).await;
                let is_refused = ensure_certified("harvest", swing).is_err();
                let near = near_the_beam(client, &self.snap, Some(to)).await;
                if is_refused || near.is_some() {
                    in_the_way = near.or(in_the_way);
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
        self.blocked_by = in_the_way;
        Ok(false)
    }

    /// Turns the beam on, as soon as the laser is over the cooldown from its last cut.
    /// Returns `Ok(false)` when the target rock vanished before the beam started.
    async fn turn_on(
        &mut self,
        client: &mut impl GhostClient,
        ctx: &mut ExecContext<'_>,
    ) -> Result<bool> {
        let poll = ctx.options.poll_interval;
        let mut patience = Patience::new(3, poll.min(Duration::from_secs(3)));
        let [x, y, z] = self.aim;
        let on = json!({"module_id": self.laser, "ball_id": self.ball_id, "x": x, "y": y, "z": z});
        let mut refused = None;
        loop {
            if !self.cooling(client).await {
                let Err(err) = client.call("start_mining", on.clone()).await else {
                    return Ok(true);
                };
                let why = format!("{err:#}").to_ascii_lowercase();
                if why.contains("no object")
                    || why.contains("unknown_object")
                    || why.contains("near your ship")
                {
                    return Ok(false);
                }
                let passing = ["cooldown", "active", "stopping", "cannot activate", "cannotactivate"];
                if !passing.iter().any(|reason| why.contains(reason)) {
                    return Err(err).context("start_mining failed");
                }
                if why.contains("active") {
                    let _ = client.call("stop_mining", json!({"module_id": self.laser})).await;
                }
                refused = Some(err);
            }
            let _cooldown = ctx.options.log.as_ref().map(|log| crate::telemetry::Interval::new(
                log, crate::telemetry::Wait::Cooldown, json!({"until":"laser_ready","retry":refused.is_some()})
            ));
            // No event tells when the laser is ready.
            if !patience.wait(client, &[], SOON.min(poll)).await {
                let err = refused.unwrap_or_else(|| anyhow!("the laser stays on cooldown"));
                return Err(err).context("start_mining failed");
            }
            if let Err(err) = check_signals(client, ctx.options, &ctx.limits, "harvest", false).await {
                let _ = client.call("stop_mining", json!({"module_id": self.laser})).await;
                return Err(err);
            }
        }
    }

    async fn cooling(&self, client: &mut impl GhostClient) -> bool {
        let abilities = client.call("list_abilities", json!({})).await.unwrap_or_default();
        let mut modules = abilities["modules"].as_array().into_iter().flatten();
        modules.any(|module| module["module_id"] == *self.laser && module["cooldown"] == true)
    }

    /// Looks after the ship during a cut, as often as in flight, and reads the state of the beam. Turns the beam off
    /// before the step ends for a stop or a signal from the game, and before the ship gets away from a danger.
    async fn look(
        &mut self,
        client: &mut impl GhostClient,
        _signal: Option<(bool, String)>,
        ctx: &mut ExecContext<'_>,
    ) -> Result<Value> {
        let laser = json!({"module_id": self.laser});
        if let Err(err) = check_signals(client, ctx.options, &ctx.limits, "harvest", false).await {
            let _ = client.call("stop_mining", laser).await;
            return Err(err);
        }
        if ctx.look_due().is_zero() {
            (self.snap, self.is_checked) = (ctx.read(client).await?, false);
            tell_parked_from_moving(client, &mut self.snap, ctx).await;
        }
        if let Err(reasons) = check_step_snapshot(
            client,
            &self.snap,
            ctx.baseline_hull_damage,
            &ctx.limits,
            ctx.options,
        ) {
            let _ = client.call("stop_mining", laser).await;
            let label = "aborted during harvest";
            return Err(break_off(client, label, &reasons).await);
        }
        Ok(client.call("get_beam_state", laser).await.unwrap_or_default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exec::harvest::{HarvestParams, execute_harvest};
    use crate::exec::leap_game::LeapGame;
    use crate::runner::RunOptions;
    use crate::safety::{SafetyLimits, read_safety_snapshot};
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
            stock: Some(1_000.0),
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
        for name in ["Bystander", "Silphid"] {
            let mut game = asteroid(2_600.0);
            let ships = if name == "Silphid" { &mut game.raiders } else { &mut game.players };
            ships.push((name, beside, [0.0; 3]));
            (game.parts, game.gone) = (vec![], vec![([0.0; 3], 1_000.0)]);
            let ship = game.position;
            // There may be rock left on that side.
            let err = format!("{:#}", harvest(&mut game, &opts, 1, 35).await.unwrap_err());
            assert!(err.contains(&format!("1 left out, the last because {name} is ")), "{err}");
            assert!(err.contains(" m from the line of the beam"), "{err}");
            assert!(!err.contains("nothing left to cut"), "{err}");
            let ball = || name.to_owned();
            let bystander = NearbyPlayer { ball_id: ball(), name: ball(), pos: beside, radius_m: 30.0, speed_mps: 0.0 };
            let mut from = CENTRE;
            for (_, aim) in &game.aims {
                let to = add(CENTRE, *aim);
                let swept_from = (name == "Bystander").then_some(from);
                let beam = check_beam_corridor(ship, to, swept_from, std::slice::from_ref(&bystander));
                assert!(beam.clear, "{}", beam.reason);
                from = to;
            }
            assert!((15..38).contains(&game.aims.len()), "{} of 39 aims", game.aims.len());
            // The ship is looked after as often as in flight, and not at each of them.
            let (looks, time_s) = (game.calls["list_ships"], game.time_s);
            assert!((0.4..0.7).contains(&(looks as f64 / time_s)), "{looks} looks in {time_s:.0} s");
        }
    }

    /// How long a harvest of one cut takes with nobody around.
    async fn alone_s() -> f64 {
        let mut game = asteroid(1_505.0);
        harvest(&mut game, &RunOptions::default(), 1, 35).await.unwrap();
        game.time_s
    }

    #[tokio::test(start_paused = true)]
    async fn a_ship_that_crosses_its_line_interrupts_the_beam() {
        // It is within 280 m of the line from 12.4 to 23.6 s after the start.
        let crossing = ([500_900.0, 900.0, 0.0], [0.0, -50.0, 0.0]);
        let alone_s = alone_s().await;
        for name in ["Silphid", "Mate"] {
            let mut game = asteroid(1_505.0);
            let ships = if name == "Silphid" { &mut game.raiders } else { &mut game.players };
            ships.push((name, crossing.0, crossing.1));
            game.tribe = Some(vec!["Mate"]);
            let out = harvest(&mut game, &RunOptions::default(), 1, 35).await.unwrap();
            assert_eq!((&out["cuts"], game.cut_at.len(), game.aims.len()), (&json!(1), 2, 0), "{name}");
            assert!(game.beam_spared_m > 130.0, "{name} was {:.0} m from the beam", game.beam_spared_m);
            // It gets as long on the rock as without the ship, and waits hardly longer than for it.
            assert!((34.0..36.0).contains(&game.on_rock_s), "{name}: {} s on rock", game.on_rock_s);
            assert!((12.0..14.8).contains(&game.cuts_s[0]), "{name}: {:?}", game.cuts_s);
            let waited_s = game.time_s - alone_s;
            assert!((9.0..16.0).contains(&waited_s), "{name}: {waited_s:.1} s");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn the_beam_looks_on_for_rock_once_a_ship_has_crossed_its_line() {
        // A ring is left of the rock, which the beam finds after some 11 s. The ship crosses from 5 to 16 s.
        let mut game = asteroid(1_505.0);
        game.gone = vec![([0.0; 3], 200.0)];
        game.raiders = vec![("Silphid", [500_900.0, 530.0, 0.0], [0.0, -50.0, 0.0])];
        let out = harvest(&mut game, &RunOptions::default(), 1, 35).await.unwrap();
        assert_eq!((&out["cuts"], game.cut_at.len()), (&json!(1), 2));
        assert!(game.beam_spared_m > 130.0, "{:.0} m from the beam", game.beam_spared_m);
        assert!((34.0..36.0).contains(&game.on_rock_s), "{} s on rock", game.on_rock_s);
    }

    #[tokio::test(start_paused = true)]
    async fn a_rock_is_left_out_when_a_ship_stays_near_the_line_to_it() {
        let alone_s = alone_s().await;
        // In front of the rock, behind it where the beam ends that is through it, and beside the line or behind the ship.
        for (place, stays) in [
            ([500_900.0, 200.0, 0.0], true),
            ([490_000.0, -200.0, 0.0], true),
            ([500_900.0, 300.0, 0.0], false),
            ([485_000.0, 0.0, 0.0], false),
            ([501_800.0, 0.0, 0.0], false),
        ] {
            let field = |others: Vec<(&'static str, Vec3, f64)>| {
                let mut game = asteroid(1_505.0);
                (game.parts, game.others, game.raiders) = (vec![], others, vec![("Silphid", place, [0.0; 3])]);
                game
            };
            let mut game = field(vec![("rock-2", [501_505.0, 2_300.0, 0.0], 300.0)]);
            let out = harvest(&mut game, &RunOptions::default(), 1, 35).await.unwrap();
            assert_eq!(out["cuts"], 1, "{place:?}");
            let cut: Vec<&str> = game.cut_at.iter().map(|(id, _)| &id[..]).collect();
            assert_eq!(cut, [if stays { "rock-2" } else { "rock-1" }], "{place:?}");
            assert_eq!(game.time_s > alone_s + 29.0, stays, "{place:?}: {:.1} s", game.time_s);
            if stays {
                let err = harvest(&mut field(vec![]), &RunOptions::default(), 1, 35).await.unwrap_err();
                let why = "; 1 left out, the last because Silphid is 200 m from the line of the beam; ";
                assert!(format!("{err:#}").contains(why), "{err:#}");
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn the_ship_gets_away_from_an_attack_while_the_beam_waits_for_a_ship() {
        let mut game = asteroid(1_505.0);
        game.fit_cast_gear();
        (game.raiders, game.hits) = (vec![("Silphid", [500_900.0, 200.0, 0.0], [0.0; 3])], vec![(5.0, 30.0)]);
        game.later = vec![(5.0, |game| {
            game.raiders.extend(vec![("Wright", [500_900.0, 2_000.0, 0.0], [0.0; 3]); 2]);
            game.ship.hull_damage = 1_950.0;
        })];
        let opts = RunOptions { signals: Some(game.signals.clone()), ..RunOptions::default() };
        let cuts = r#"[{"do": "harvest", "kind": "Silicate", "yields": {"Silicate Ore": 1}, "stock": 1000}]"#;
        let cuts = crate::step::parse_mission_str(cuts).unwrap();
        let err = Box::pin(crate::runner::run_mission(&mut game, &cuts, &opts)).await.unwrap_err();
        assert!(format!("{err:#}").contains("displaced by escape Hit"), "{err:#}");
        assert_eq!((game.casts.len(), game.cut_at.len()), (1, 0));
        assert!(game.set_out_s < 12.0, "{:.1} s", game.set_out_s);
    }

    #[tokio::test(start_paused = true)]
    async fn without_the_place_of_the_rock_every_ship_nearby_is_in_the_way() {
        let near = Some("the game does not say where the rock is, and Silphid is near");
        for (away_m, near) in [(4_900.0, near), (5_100.0, None)] {
            let mut game = asteroid(1_505.0);
            game.raiders = vec![("Silphid", add(game.position, [away_m, 0.0, 0.0]), [0.0; 3])];
            let snap = read_safety_snapshot(&mut game, &SafetyLimits::default()).await.unwrap();
            assert_eq!(near_the_beam(&mut game, &snap, None).await.as_deref(), near);
        }
    }
}

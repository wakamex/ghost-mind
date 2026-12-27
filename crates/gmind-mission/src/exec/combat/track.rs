use super::*;
use crate::sightings::Sightings;
use std::sync::Arc;

/// Where the ship and its target are, and how they move.
#[derive(Debug, Clone)]
pub(super) struct Sight {
    /// When the ship looked.
    pub(super) at: Instant,
    pub(super) ship: Vec3,
    pub(super) ship_velocity: Vec3,
    /// Where the ship's nose points, when `get_flight_input` was read with the look.
    pub(super) ship_nose: Option<Vec3>,
    /// Commanded sublight engine speed along the nose (m/s), 0 when coasting or leaping.
    pub(super) engine_mps: f64,
    /// Where the target is, by its course where that is known.
    pub(super) target: Vec3,
    /// How the target moves and turns by the looks of the last few seconds. `None` while they are too few to tell,
    /// which fires no slug.
    pub(super) course: Option<Course>,
    /// The target's direction as seen from the ship: ahead, right and up.
    pub(super) bearing: [Value; 3],
    /// How far the target's hull reaches from its centre.
    pub(super) target_radius_m: f64,
    /// The system that the ship is in.
    pub(super) solar_system_id: Option<u64>,
    /// The time constant with which the ship slows down as it coasts.
    pub(super) coast_tau_s: f64,
    /// Whether the ship's state showed the speed limit of a Leap.
    pub(super) leaping: bool,
    /// Whether a Leap drove the target at the newest look, and how fast it went over the newest looks, by
    /// [`Track::target_leaps`].
    pub(super) target_leap: Option<(bool, f64)>,
    /// Recent speed of the target (m/s) over the newest looks spanning at least [`LEAP_SEEN_OVER_S`].
    pub(super) recent_speed_mps: Option<f64>,
}
impl Sight {
    /// How the target moves, where its course is known.
    pub(super) fn target_velocity(&self) -> Option<Vec3> {
        self.course.map(|course| course.velocity)
    }

    /// Observed speed of the target (m/s), combining the fitted course speed and the short-window
    /// (`>= 0.4 s`) displacement speed so sudden Leaps or weaves register within half a second.
    pub(super) fn target_speed_mps(&self) -> Option<f64> {
        match (self.course.map(|course| norm(course.velocity)), self.recent_speed_mps) {
            (Some(course), Some(recent)) => Some(course.max(recent)),
            (Some(course), None) => Some(course),
            (None, Some(recent)) => Some(recent),
            (None, None) => None,
        }
    }
}
/// Where the ship has seen another, to know how that one moves, how far off its course was a while later, and how the ship
/// itself slows down as it coasts, where that is known.
#[derive(Debug, Default)]
pub struct Track {
    pub(super) ball_id: Value,
    pub(super) seen: Vec<Seen>,
    pub(super) coast_tau_s: Option<f64>,
    pub(super) ship_item_id: Option<u64>,
    /// When the course of a look is due to be checked, and where it put the other ship by then.
    pub(super) forecasts: Vec<(Instant, Vec3)>,
    /// How far off such places were, in metres, since the owner last took them.
    pub checks: Vec<f64>,
}

/// One look at the other ship.
#[derive(Debug, Clone, Copy)]
pub(super) struct Seen {
    /// When the ship asked, and the time of the game's tick that the look showed, in seconds from an earlier look.
    pub(super) asked: Instant,
    pub(super) tick_s: f64,
    pub(super) ship: Vec3,
    pub(super) ship_velocity: Vec3,
    pub(super) target: Vec3,
}

/// The `drill_look` record of the look `seen` at the target `ball_id`: when it was, where the target and the ship were,
/// how fast and which way the ship went, and the target as its course of the last few seconds tells, where that is known.
pub(super) fn look_record(ball_id: &Value, seen: &Seen, target_velocity: Option<Vec3>) -> Value {
    let at_ms = now_ms().saturating_sub(u64::try_from(seen.asked.elapsed().as_millis()).unwrap_or(u64::MAX));
    let metres = |way: Vec3| way.map(f64::round);
    let tenths = |way: Vec3| way.map(|part| (part * 10.0).round() / 10.0);
    json!({
        "at_ms": at_ms,
        "target_ball_id": ball_id,
        "distance_m": norm(sub(seen.target, seen.ship)).round(),
        "target": metres(seen.target),
        "target_velocity": target_velocity.map(tenths),
        "target_mps": target_velocity.map(|velocity| (norm(velocity) * 10.0).round() / 10.0),
        "ship": metres(seen.ship),
        "ship_velocity": tenths(seen.ship_velocity),
    })
}

impl Track {
    /// Where `ball_id` was at `at`, between two looks around then.
    pub(super) fn place_at(&self, ball_id: &Value, at: Instant) -> Option<Vec3> {
        let before = self.seen.iter().rev().find(|seen| seen.asked <= at).filter(|_| self.ball_id == *ball_id)?;
        let after = self.seen.iter().find(|seen| seen.asked >= at)?;
        let span_s = (after.asked - before.asked).as_secs_f64();
        let share = if span_s > 0.0 { (at - before.asked).as_secs_f64() / span_s } else { 0.0 };
        Some(add(before.target, scale(sub(after.target, before.target), share)))
    }

    /// Asks the game for the ship's state and the direction to `ball_id` in one batch, so that both are of one tick.
    pub(super) async fn ask(client: &mut impl GhostClient, ball_id: &Value) -> [Option<Value>; 2] {
        let ([state, way, _], _) = Self::ask_more(client, ball_id, false, &[]).await;
        [state, way]
    }

    /// The ship's state, the direction to `ball_id`, and optionally the flight input (nose and throttle, when
    /// `with_nose` is true) in one batch with the directions to each of `others`, so that all are of one tick. Each of
    /// those is `None` where the look fails.
    pub(super) async fn ask_with(
        client: &mut impl GhostClient,
        ball_id: &Value,
        with_nose: bool,
        others: &[Value],
    ) -> ([Option<Value>; 3], Vec<Option<Value>>) {
        Self::ask_more(client, ball_id, with_nose, others).await
    }

    /// The same, and where `with_nose`, the flight input with where the nose points.
    pub(super) async fn ask_more(
        client: &mut impl GhostClient,
        ball_id: &Value,
        with_nose: bool,
        others: &[Value],
    ) -> ([Option<Value>; 3], Vec<Option<Value>>) {
        let mut calls = vec![("get_ship_state", json!({})), ("get_direction", json!({"ball_id": ball_id}))];
        if with_nose {
            calls.push(("get_flight_input", json!({})));
        }
        calls.extend(others.iter().map(|other| ("get_direction", json!({"ball_id": other["ball_id"]}))));
        let mut replies = client.call_batch(&calls).await.unwrap_or_default().into_iter().map(Result::ok);
        let mut next = || replies.next().flatten();
        let look = [next(), next(), if with_nose { next() } else { None }];
        (look, others.iter().map(|_| next()).collect())
    }

    /// Takes in what the game told of the ship's state, the direction to `ball_id`, and optionally the flight input
    /// (nose and throttle) for a question asked at `asked`. `None` also for a look asked before the newest, which tells
    /// nothing new. Invalidates any cached `coast_tau_s` when `state["ship_item_id"]` changes mid-session.
    pub(super) fn saw(
        &mut self,
        ball_id: &Value,
        asked: Instant,
        state: Option<&Value>,
        way: Option<&Value>,
        input: Option<&Value>,
    ) -> Option<Sight> {
        if self.ball_id != *ball_id {
            (self.ball_id, self.seen, self.forecasts) = (ball_id.clone(), Vec::new(), Vec::new());
        }
        if self.seen.last().is_some_and(|newest| newest.asked >= asked) {
            return None;
        }
        let read = state.zip(way).and_then(|(state, way)| {
            let ship = parse_vec3(&state["position"])?;
            let to_target = scale(parse_vec3(&way["direction"])?, way["centre_distance"].as_f64()?);
            Some((state, way, ship, add(ship, to_target)))
        });
        let Some((state, way, ship, target)) = read else {
            self.clear();
            return None;
        };
        if let Some(ship_id) = state["ship_item_id"].as_u64() {
            if self.ship_item_id.is_some_and(|prev| prev != ship_id) {
                self.coast_tau_s = None;
            }
            self.ship_item_id = Some(ship_id);
        }
        let ship_velocity = parse_vec3(&state["velocity"]).unwrap_or([0.0; 3]);
        let ship_nose = input.and_then(|input| parse_vec3(&input["forward"]));
        let engine_mps = state["max_speed"]
            .as_f64()
            .filter(|&max_mps| max_mps.is_finite() && max_mps > 0.0 && max_mps <= 500.0)
            .zip(
                input
                    .and_then(|input| input["throttle"].as_f64())
                    .or_else(|| state["speed_fraction"].as_f64())
                    .filter(|&t| t.is_finite() && (0.0..=1.0).contains(&t)),
            )
            .map_or(0.0, |(max_mps, throttle)| max_mps * throttle);
        // The game shows the places of its last tick, which the ship's own way since the last look times where it coasts
        // fast enough to tell, and else the clock.
        let tau_s = self.coast_tau_s.unwrap_or(COAST_TAU_S);
        let tick_s = self.seen.last().map_or(0.0, |was| {
            let clock_s = (asked - was.asked).as_secs_f64();
            let coasted = coasted_s((was.ship, was.ship_velocity), (ship, ship_velocity), tau_s);
            was.tick_s + coasted.filter(|coasted_s| *coasted_s < 2.0 * clock_s + 0.2).unwrap_or(clock_s)
        });
        self.seen.retain(|seen| asked - seen.asked < COURSE_KEPT);
        self.seen.push(Seen { asked, tick_s, ship, ship_velocity, target });
        self.check(asked);
        let course = self.course();
        if let Some(course) = course {
            self.forecasts.push((asked + Duration::from_secs_f64(AHEAD_S), course.place_after(AHEAD_S)));
        }
        Some(Sight {
            at: asked,
            ship,
            ship_velocity,
            ship_nose,
            engine_mps,
            target: course.map_or(target, |course| course.place),
            course,
            bearing: ["ahead", "right", "up"].map(|axis| way[axis].clone()),
            target_radius_m: way["centre_distance"].as_f64().zip(way["distance"].as_f64()).map_or(0.0, |(centre_m, m)| centre_m - m),
            solar_system_id: state["solar_system_id"].as_u64(),
            coast_tau_s: self.coast_tau_s.unwrap_or(COAST_TAU_S),
            leaping: shows_leap(state),
            target_leap: self.target_leaps(),
            recent_speed_mps: self.recent_speed_mps(),
        })
    }

    /// Recent speed of the target (m/s) over the newest looks spanning at least [`LEAP_SEEN_OVER_S`].
    pub(super) fn recent_speed_mps(&self) -> Option<f64> {
        let newest = self.seen.last()?;
        let prev = self.seen.iter().rev().find(|was| newest.tick_s - was.tick_s >= LEAP_SEEN_OVER_S)?;
        let dt = newest.tick_s - prev.tick_s;
        (dt > 0.0).then(|| norm(sub(newest.target, prev.target)) / dt)
    }

    /// Whether a Leap drove the other ship at the newest look, and how fast it went over the newest looks of
    /// [`LEAP_SEEN_OVER_S`] or more: a Leap drove it if it went faster than [`LEAPS_FROM_MPS`] and lost speed against the
    /// looks before them less than half as fast as a ship that coasts. `None` until the looks reach back so far twice.
    pub(super) fn target_leaps(&self) -> Option<(bool, f64)> {
        let newest = self.seen.last()?;
        let before = |seen: &Seen| self.seen.iter().rev().find(|was| seen.tick_s - was.tick_s >= LEAP_SEEN_OVER_S);
        let middle = before(newest)?;
        let oldest = before(middle)?;
        let speed = |from: &Seen, to: &Seen| norm(sub(to.target, from.target)) / (to.tick_s - from.tick_s);
        let (now_mps, was_mps) = (speed(middle, newest), speed(oldest, middle));
        let keeps = (-0.5 * (newest.tick_s - oldest.tick_s) / (2.0 * COAST_TAU_S)).exp();
        Some((now_mps > LEAPS_FROM_MPS && now_mps > was_mps * keeps, now_mps))
    }

    /// The course of the other ship by the looks at it.
    pub(super) fn course(&self) -> Option<Course> {
        Course::through(&self.looks())
    }

    /// Each look as the time of its tick and where it showed the other ship.
    pub(super) fn looks(&self) -> Vec<(f64, Vec3)> {
        self.seen.iter().map(|seen| (seen.tick_s, seen.target)).collect()
    }

    /// Checks each place that a course put the other ship in by a time that the looks have now passed, against where
    /// the looks around then show it, if one came within [`CHECKED_WITHIN`] before and one after.
    pub(super) fn check(&mut self, now: Instant) {
        let due: Vec<(Instant, Vec3)> = self.forecasts.extract_if(.., |(at, _)| *at <= now).collect();
        for (at, place) in due {
            let near = |seen: &&Seen| seen.asked.max(at) - seen.asked.min(at) <= CHECKED_WITHIN;
            let around = self.seen.iter().rev().find(|seen| seen.asked <= at).filter(near).is_some()
                && self.seen.iter().find(|seen| seen.asked >= at).filter(near).is_some();
            if let Some(was) = self.place_at(&self.ball_id, at).filter(|_| around) {
                self.checks.push(norm(sub(was, place)));
            }
        }
    }

    /// Whether the looks of the last few seconds tell the other ship's course, the newest of them young enough.
    pub(super) fn knows_course(&self) -> bool {
        self.seen.last().is_some_and(|seen| seen.asked.elapsed() < COURSE_FRESH) && self.course().is_some()
    }

    /// Whether the looks are enough to tell a turn of the other ship, which a drill waits for before its first slug.
    pub(super) fn tells_turn(&self) -> bool {
        Course::tells_turn(&self.looks())
    }

    pub(super) fn clear(&mut self) {
        (self.seen, self.forecasts) = (Vec::new(), Vec::new());
    }
}
/// A look at the ship and a target, by the target's ball id, when it was asked, and the game's answers to
/// `get_ship_state` and `get_direction`.
pub(super) type Look = (Value, Instant, Value, Value);

/// What a drill shares with its eyes, which look at its target every [`EYES_EVERY`] on a connection of their own, so
/// that the drill's connection keeps room for its orders and the course is known also right after a Leap: the target
/// to look at, and the looks that the drill has not taken in yet. A drill that moves shares with its helm, which flies
/// by the eyes' looks: whether it still moves, whether it fires now, whether the helm holds the ship or a Leap and when
/// its last Leap ended, how the target moves by the drill's track, and how the ship moved round each target.
#[derive(Default)]
pub(super) struct Eyes {
    pub(super) target: RefCell<Option<Value>>,
    pub(super) track: RefCell<Track>,
    pub(super) friends: RefCell<FriendTracks>,
    pub(super) sightings: Option<Arc<Sightings>>,
    pub(super) seen: RefCell<Vec<Look>>,
    /// The players' ships within a slug's reach, as `list_ships` gives them, at one of which every second look looks as
    /// well, each in turn, those looks, and how many looks the eyes took.
    pub(super) players: RefCell<Vec<Value>>,
    pub(super) players_seen: RefCell<Vec<Look>>,
    pub(super) looks: Cell<usize>,
    pub(super) for_helm: RefCell<Option<(Value, helm::Look)>>,
    pub(super) steers: Cell<bool>,
    pub(super) fires: Cell<bool>,
    /// Until when the last slug may still be in the gun.
    pub(super) slug_leaves: Cell<Option<Instant>>,
    pub(super) holds: Cell<bool>,
    pub(super) leaps: Cell<bool>,
    pub(super) leap_ended: Cell<Option<Instant>>,
    pub(super) target_velocity: Cell<Vec3>,
    pub(super) target_speed_mps: Cell<Option<f64>>,
    pub(super) misses: Cell<u32>,
    pub(super) moved: RefCell<Vec<Value>>,
    /// The target from which a line of the helm's strategy says to leave, the line, and how far away the target was.
    pub(super) breaks_off: RefCell<Option<(Value, String, f64)>>,
    /// Wakes `wait_looking` the moment `breaks_off` is set.
    pub(super) broke: tokio::sync::Notify,
    /// Wakes `steer` the moment a new look arrives or steering/firing state changes.
    pub(super) helm_wake: tokio::sync::Notify,
    /// Wakes `let_go_first` and `hold_leaps` the moment `steer` updates `holds` or `leaps`.
    pub(super) helm_done: tokio::sync::Notify,
}

/// How long the drill waits for the helm to let go of the ship or of its Leap.
pub(super) const LET_GO_WITHIN: Duration = Duration::from_secs(3);
/// A slug leaves the gun within so long of the time after the order by which the drill aims it, and no Leap may start
/// before: one would carry the slug off with the ship.
pub(super) const LEAVES_WITHIN: Duration = Duration::from_millis(100);

impl Eyes {
    /// Updates which ships are friends from the drill's `list_ships` look.
    pub(super) fn watch_friends(&self, listed: &[Value], asked: Instant) {
        self.friends.borrow_mut().set_listed(listed, asked);
    }

    /// Turns the eyes to `target`, as `list_ships` gives it.
    pub(super) fn watch(&self, target: Option<&Value>) {
        let ball_id = target.map(|target| target["ball_id"].clone());
        if *self.target.borrow() != ball_id {
            self.target_velocity.set([0.0; 3]);
            self.target_speed_mps.set(None);
            self.misses.set(0);
            self.track.borrow_mut().clear();
        }
        *self.target.borrow_mut() = ball_id;
        self.helm_wake.notify_one();
    }

    /// Updates the current consecutive-miss count for the watched target and wakes the helm so a
    /// `when misses >= N: leave` rule can break off at once.
    pub(super) fn set_misses(&self, misses: u32) {
        self.misses.set(misses);
        self.helm_wake.notify_one();
    }

    /// Updates whether the helm may steer, waking it immediately when steering stops or resumes.
    pub(super) fn set_steers(&self, steers: bool) {
        self.steers.set(steers);
        self.helm_wake.notify_one();
    }

    /// Updates whether the drill is holding leaps to fire, waking the helm immediately.
    pub(super) fn set_fires(&self, fires: bool) {
        self.fires.set(fires);
        self.helm_wake.notify_one();
    }

    /// Waits until the helm has let go of the ship, as it does once the eyes watch no target or the drill no longer moves.
    pub(super) async fn let_go_first(&self) {
        let gives_up = Instant::now() + LET_GO_WITHIN;
        while self.holds.get() {
            let remaining = gives_up.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                break;
            }
            let done = self.helm_done.notified();
            tokio::pin!(done);
            done.as_mut().enable();
            if !self.holds.get() {
                break;
            }
            if tokio::time::timeout(remaining, done).await.is_err() {
                break;
            }
        }
    }

    /// Whether the drill fires now or its last slug may not have left yet, so that no Leap may be on.
    pub(super) fn fires(&self) -> bool {
        self.fires.get() || self.slug_leaves.get().is_some_and(|until| Instant::now() < until)
    }

    /// Holds back the helm's Leaps for a slug and waits until none is on. Whether none is, and whether one ended so lately
    /// that the game may still show the ship faster than it moves.
    pub(super) async fn hold_leaps(&self) -> (bool, bool) {
        self.set_fires(true);
        let gives_up = Instant::now() + LET_GO_WITHIN;
        while self.leaps.get() {
            let remaining = gives_up.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                break;
            }
            let done = self.helm_done.notified();
            tokio::pin!(done);
            done.as_mut().enable();
            if !self.leaps.get() {
                break;
            }
            if tokio::time::timeout(remaining, done).await.is_err() {
                break;
            }
        }
        (!self.leaps.get(), self.leap_ended.get().is_some_and(|ended| ended.elapsed() < SETTLES_WITHIN))
    }

    /// Looks on `link` while `flown` runs, where the game takes another connection, and else leaves the looks to the
    /// drill. With a `helm` and its connection, the eyes look four times a second, and the helm flies by each look until
    /// `flown` is over, when it may still hold the ship.
    pub(super) async fn look_during<T>(
        &self,
        link: Option<impl GhostClient>,
        mut helm: Option<&mut (Helm, impl GhostClient)>,
        flown: impl Future<Output = T>,
    ) -> T {
        let Some(mut link) = link else {
            return flown.await;
        };
        let moves = helm.is_some();
        let looks = async {
            loop {
                let next = Instant::now() + if moves { helm::LOOK } else { EYES_EVERY };
                let target = self.target.borrow().clone();
                if let Some(ball_id) = target {
                    let asked = Instant::now();
                    let looks_idx = self.looks.replace(self.looks.get() + 1);
                    let others = pick_look_others(
                        &self.players.borrow(),
                        looks_idx,
                        moves,
                        &mut self.friends.borrow_mut(),
                        asked,
                    );
                    // Only what can be read: the drill's own looks tell when the target cannot be.
                    let ([state, way, input], found) = Track::ask_more(&mut link, &ball_id, moves, &others).await;
                    self.friends.borrow_mut().saw_all(&others, asked, state.as_ref(), &found);
                    if let Some(state) = &state {
                        let read = others.iter().zip(found);
                        let read = read.filter_map(|(other, way)| Some((other["ball_id"].clone(), asked, state.clone(), way?)));
                        self.players_seen.borrow_mut().extend(read);
                    }
                    if let (Some(state), Some(way)) = (state, way) {
                        let friends = if moves { self.friends.borrow().at(asked) } else { Vec::new() };
                        let look = input.as_ref().and_then(|input| helm::Look::read(asked, &state, &way, input, friends));
                        let mut track = self.track.borrow_mut();
                        if let Some(sight) = track.saw(&ball_id, asked, Some(&state), Some(&way), input.as_ref()) {
                            if let Some(velocity) = sight.target_velocity() {
                                self.target_velocity.set(velocity);
                            }
                            self.target_speed_mps.set(sight.target_speed_mps());
                        }
                        track.checks.clear();
                        drop(track);
                        self.seen.borrow_mut().push((ball_id.clone(), asked, state, way));
                        if let Some(look) = look {
                            *self.for_helm.borrow_mut() = Some((ball_id, look));
                            self.helm_wake.notify_one();
                        }
                    }
                }
                tokio::time::sleep_until(next).await;
            }
        };
        let steers = async {
            let Some((helm, link)) = helm.as_deref_mut() else {
                return std::future::pending().await;
            };
            loop {
                self.steer(helm, link).await;
            }
        };
        tokio::select! {
            biased;
            told = flown => told,
            () = looks => unreachable!("the eyes look until the drill ends"),
            () = steers => unreachable!("the helm steers until the drill ends"),
        }
    }

    /// Flies by the newest look that the helm has not flown by, while the drill moves and the eyes watch the target of that
    /// look, lets go of the ship once either ends, and of the Leap at once when the drill fires, or else waits a moment.
    pub(super) async fn steer(&self, helm: &mut Helm, link: &mut impl GhostClient) {
        let look = self.for_helm.borrow_mut().take();
        let watched = self.target.borrow().clone().filter(|_| self.steers.get());
        let leapt = helm.leaps();
        match look {
            Some((ball_id, look)) if watched.as_ref() == Some(&ball_id) => {
                (helm.fires, helm.target_velocity, helm.target_speed_mps, helm.misses) = (
                    self.fires(),
                    self.target_velocity.get(),
                    self.target_speed_mps.get(),
                    self.misses.get(),
                );
                let orders = helm.steer(&ball_id, &look, ESCAPE_LEAP_MIN_CAP_MJ, self.sightings.as_deref());
                if let Some(line) = helm.leaving().map(str::to_owned) {
                    // The drill ends at its next turn, and the escape flies the ship from then on.
                    *self.breaks_off.borrow_mut() = Some((ball_id, line, norm(look.to_target)));
                    self.broke.notify_waiters();
                    self.steers.set(false);
                    helm.let_go(link).await;
                } else {
                    // A Leap counts as on until the game has taken the order to let go of it.
                    self.holds.set(true);
                    self.leaps.set(leapt || helm.leaps());
                    helm.give(link, orders).await;
                }
            }
            _ if watched.as_ref().is_some_and(|id| {
                helm.leaving().is_none() && self.misses.get() != helm.misses && helm.tracks_target(id)
            }) =>
            {
                let ball_id = watched.expect("checked Some above");
                if let Some((line, distance_m)) =
                    helm.check_leave_now(&ball_id, self.target_speed_mps.get(), self.misses.get())
                {
                    *self.breaks_off.borrow_mut() = Some((ball_id, line, distance_m));
                    self.broke.notify_waiters();
                    self.steers.set(false);
                    helm.let_go(link).await;
                }
            }
            _ if watched.is_none() && helm.holds() => helm.let_go(link).await,
            _ if leapt && (self.fires() || helm.is_blind()) => helm.drop_leap(link).await,
            _ => {
                let wake = self.helm_wake.notified();
                tokio::pin!(wake);
                wake.as_mut().enable();
                if self.for_helm.borrow().is_some()
                    || watched.as_ref().is_some_and(|id| {
                        helm.leaving().is_none() && self.misses.get() != helm.misses && helm.tracks_target(id)
                    })
                    || (self.target.borrow().is_none() || !self.steers.get()) && helm.holds()
                    || leapt && (self.fires() || helm.is_blind())
                {
                    return;
                }
                if let Some(blind_at) = leapt.then(|| helm.blind_at()).flatten() {
                    let _ = tokio::time::timeout_at(blind_at, wake).await;
                } else {
                    wake.await;
                }
                return;
            }
        }
        if leapt && !helm.leaps() {
            self.leap_ended.set(Some(Instant::now()));
        }
        self.holds.set(helm.holds());
        self.leaps.set(helm.leaps());
        self.helm_done.notify_waiters();
        self.moved.borrow_mut().append(&mut helm.records);
    }
}
/// The player ships among `ships` that are near enough for the way of a slug to pass them.
pub(super) fn near_players(ships: &[Value]) -> impl Iterator<Item = &Value> {
    ships.iter().filter(|other| other["npc"] != true && within(other, SLUG_REACH_M))
}

/// The players' ships within a slug's reach, each with the looks at it and its size by them, so that a slug's way keeps
/// clear of where each will be as the slug flies past it.
#[derive(Debug, Default)]
pub(super) struct Passers(Vec<(Track, f64)>);

impl Passers {
    /// Takes in what one look told of the directions `found` to each of the ships `players`, in that order, with the
    /// ship's own `state` of the same tick, asked at `asked`. A look that cannot be read tells nothing.
    pub(super) fn saw_all(&mut self, players: &[Value], asked: Instant, state: Option<&Value>, found: &[Option<Value>]) {
        let Some(state) = state else {
            return;
        };
        for (player, way) in players.iter().zip(found) {
            if let Some(way) = way {
                self.saw(&player["ball_id"], asked, state, way);
            }
        }
    }

    /// Takes in a look at the player's ship `ball_id`.
    pub(super) fn saw(&mut self, ball_id: &Value, asked: Instant, state: &Value, way: &Value) {
        let index = self.0.iter().position(|(track, _)| track.ball_id == *ball_id).unwrap_or_else(|| {
            self.0.push((Track::default(), 0.0));
            self.0.len() - 1
        });
        let (track, radius_m) = &mut self.0[index];
        if let Some(sight) = track.saw(ball_id, asked, Some(state), Some(way), None) {
            *radius_m = sight.target_radius_m;
        }
        track.checks.clear();
    }

    /// Forgets the ships that are not among `players`.
    pub(super) fn keep(&mut self, players: &[Value]) {
        self.0.retain(|(track, _)| players.iter().any(|player| player["ball_id"] == track.ball_id));
    }

    /// Whether a slug along each of `ways` passes each of the players' ships among `ships` that are within its reach no
    /// nearer than [`passes_from_m`]: where the ship's course by the looks has it at each moment of the flight, and also
    /// anywhere along the way from where the newest look shows it, as a ship that jumped may be off its course. `false`
    /// where one comes nearer, and else `None` while the course of one of them is not known.
    pub(super) fn clear_of(&self, ways: &[SlugWay], ships: &[Value]) -> Option<bool> {
        let mut known = true;
        for ship in near_players(ships) {
            let Some((track, radius_m)) = self.0.iter().find(|(track, _)| track.ball_id == ship["ball_id"]) else {
                known = false;
                continue;
            };
            let passes_m = passes_from_m(*radius_m);
            let is_on_way = |place: Vec3| ways.iter().any(|way| way.misses_m(place) < passes_m);
            if track.seen.last().is_some_and(|newest| is_on_way(newest.target)) {
                return Some(false);
            }
            let course = track.seen.last().filter(|_| track.knows_course()).zip(track.course());
            let Some((newest, course)) = course else {
                known = false;
                continue;
            };
            let age_s = newest.asked.elapsed().as_secs_f64();
            if ways.iter().any(|way| nearest_pass_m(way, &course, age_s) < passes_m) {
                return Some(false);
            }
        }
        known.then_some(true)
    }
}

/// On the turn of `looks`, at most one of `players` (keeping the eyes' connection under the 20 req/s rate limit):
/// for one player on even looks (leaving odd looks for friend spacing), and for two or more players one per look in
/// round-robin so 2-3 players stay well within [`COURSE_FRESH`] at `helm::LOOK` (500-750 ms) and up to 4 at
/// `EYES_EVERY` (800 ms).
pub(super) fn in_turn(players: &[Value], looks: usize) -> Vec<Value> {
    if players.is_empty() {
        return Vec::new();
    }
    if players.len() == 1 {
        return if looks.is_multiple_of(2) { vec![players[0].clone()] } else { Vec::new() };
    }
    vec![players[looks % players.len()].clone()]
}

/// Picks at most one extra ship (`others`) for a background look so the connection stays under 20 req/s: a passer from
/// `players` by [`in_turn`], or else a friend due for helm spacing when `with_nose` is active.
pub(super) fn pick_look_others(
    players: &[Value],
    looks: usize,
    with_nose: bool,
    friends: &mut FriendTracks,
    asked: Instant,
) -> Vec<Value> {
    let mut others = in_turn(players, looks);
    if with_nose && others.is_empty() {
        let friend = friends.next_to_ask(asked);
        others.extend(friend.map(|ball_id| json!({"ball_id": ball_id})));
    }
    others
}
/// Which place of the overlay that stops slugs stands in the line from the ship to the target by `sight`, in words.
pub(super) fn slug_blocker(sight: &Sight, options: &RunOptions) -> Option<String> {
    let zone = options.overlay.slug_blocker(sight.solar_system_id?, sight.ship, sight.target, now_ms())?;
    Some(format!("\"{}\", which stops slugs", zone.name))
}

/// What blocks the line from the ship to the object `ball_id`, `range_m` away, where the game's thin look toward it meets
/// another hull first: what that is and how far away, or `None` where nothing does or the look fails. The look reaches
/// only as far as the object's centre, so that what stands behind it holds nothing.
pub(super) async fn blocker(client: &mut impl GhostClient, ball_id: &Value, range_m: f64) -> Option<String> {
    let reach = range_m.clamp(100.0, LONGEST_LOOK_M);
    let args = json!({"directions": "six", "reach": reach, "width": 0.0, "ball_id": ball_id});
    let around = client.call("look_around", args).await.ok()?;
    let mut looks = around["looks"].as_array()?.iter();
    let toward = looks.find(|look| look["name"] == "toward" && look["clear"] == false)?;
    let kind = toward["type_name"].as_str().filter(|kind| !kind.is_empty()).unwrap_or("a hull without a name");
    let at_m = toward["distance"].as_f64().unwrap_or(range_m);
    Some(format!("{kind} {:.1} km away", at_m / 1000.0))
}
/// Where the ship or other object that the game lists as `object` is, as seen from `here`.
pub(super) async fn place_in_view(client: &mut impl GhostClient, object: &Value, here: Vec3) -> Option<Vec3> {
    let way = client.call("get_direction", json!({"ball_id": object["ball_id"]})).await.ok()?;
    place_told(&way, here).map(|body| body.center)
}

/// A ball id as text, which the game gives as a number or a string.
pub(super) fn ball_id_text(id: &Value) -> Option<String> {
    id.as_str().map(str::to_owned).or_else(|| id.as_u64().map(|n| n.to_string()))
}

pub(super) fn within(ship: &Value, reach_m: f64) -> bool {
    ship["distance"].as_f64().is_some_and(|distance_m| distance_m <= reach_m)
}

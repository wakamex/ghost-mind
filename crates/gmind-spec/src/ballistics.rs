use crate::pace::wait_out;
use crate::run_options::{CRUISE_MPS, RunOptions, SLUG_REACH_M};
use crate::track::{Passers, Sight, Track, near_players, slug_blocker};
use ghost_world::flight::DRAG_ASIDE;
use ghost_world::lead::flown_s;
use ghost_world::safety_filter::{BEAM_STATIC_CLEARANCE_M, BEAM_STOP_REACTION_S, point_to_segment_distance};
use ghost_world::shapes::{Vec3, add, cross, dot, norm, normalize, scale, sub};
use ghost_world::track::Course;
use gmind_client::GhostClient;
use serde_json::{Value, json};
use std::cell::RefCell;
use std::time::Duration;
use tokio::time::Instant;

pub const BALLISTICS_EPSILON: f64 = 1e-9;
pub const AIM_EVERY: Duration = Duration::from_millis(100);
pub const AIM_FOR_AT_MOST_S: f64 = 1.5;
pub const MIN_PULSE_COAST_M: f64 = 3_000.0;
pub const LEAP_PULSE_GAIN_PER_S_M: f64 = 9_500.0;
pub const BEAM_SPEED_MPS: f64 = 1_000_000.0;
pub const COURSE_KEPT: Duration = Duration::from_secs(12);
pub const COURSE_FRESH: Duration = Duration::from_secs(1);
pub const EYES_EVERY: Duration = Duration::from_millis(200);
pub const PASS_STEP_S: f64 = 0.1;
pub const FIGHT_WATCHED: Duration = Duration::from_secs(3);
pub const CYCLES_FROM: Duration = Duration::from_millis(3_500);
pub const AHEAD_S: f64 = 4.0;
pub const CHECKED_WITHIN: Duration = Duration::from_secs(1);
pub const SETTLED: f64 = 0.01;
pub const SETTLES_WITHIN: Duration = Duration::from_secs(1);
pub const TOLD_WITHIN_S: f64 = 1.5;
pub const COAST_TAU_S: f64 = 4.0;
pub const LEAPS_FROM_MPS: f64 = 500.0;
pub const LEAP_SEEN_OVER_S: f64 = 0.4;

/// Exact constant-relative-velocity intercept solver: returns `(aim_point, flight_time_s)`
/// where `aim_point = target + (target_velocity - firer_velocity) * t`.
pub fn lead_point(
    muzzle: Vec3,
    firer_velocity: Vec3,
    target: Vec3,
    target_velocity: Vec3,
    speed: f64,
) -> Option<(Vec3, f64)> {
    if speed <= 0.0 {
        return None;
    }
    let d = sub(target, muzzle);
    let w = sub(target_velocity, firer_velocity);
    let a = dot(w, w) - speed * speed;
    let b = 2.0 * dot(d, w);
    let c = dot(d, d);
    if c < BALLISTICS_EPSILON {
        return Some((target, 0.0));
    }
    let t = if a.abs() < BALLISTICS_EPSILON {
        if b >= 0.0 {
            return None;
        }
        -c / b
    } else {
        let discriminant = b * b - 4.0 * a * c;
        if discriminant < 0.0 {
            return None;
        }
        let root = discriminant.sqrt();
        let r1 = (-b - root) / (2.0 * a);
        let r2 = (-b + root) / (2.0 * a);
        match (r1 > 0.0, r2 > 0.0) {
            (true, true) => r1.min(r2),
            (true, false) => r1,
            (false, true) => r2,
            (false, false) => return None,
        }
    };
    Some((add(target, scale(w, t)), t))
}
/// Planned short Leap pulse to hold the ship inside `[min_range_m, max_range_m]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LeapPulsePlan {
    pub heading: Vec3,
    pub pulse_s: f64,
    pub angle_deg: f64,
    pub predicted_gain_m: f64,
}

/// Projects `(ship_pos, ship_vel, target_pos)` forward across the launch delay `delay_s`, modeling
/// exponential coasting deceleration when moving above sublight max speed (`> 90 m/s`).
pub fn predict_coasting_launch(
    ship_pos: Vec3,
    ship_vel: Vec3,
    target_pos: Vec3,
    target_vel: Vec3,
    tau_s: f64,
    delay_s: f64,
) -> (Vec3, Vec3, Vec3) {
    let tau = tau_s.clamp(2.0, 15.0);
    let speed = norm(ship_vel);
    let (p_launch, v_launch) = if speed > 90.0 {
        let decay = (-delay_s / tau).exp();
        let disp = tau * (1.0 - decay);
        (add(ship_pos, scale(ship_vel, disp)), scale(ship_vel, decay))
    } else {
        (add(ship_pos, scale(ship_vel, delay_s)), ship_vel)
    };
    let t_launch = add(target_pos, scale(target_vel, delay_s));
    (p_launch, v_launch, t_launch)
}

/// Plans a short Leap pulse (`0.32..=1.00 s`) when the target closes near `min_range_m`, choosing
/// an oblique outward heading when a straight-away minimum pulse would overshoot `max_range_m`.
pub fn plan_leap_pulse(
    ship_pos: Vec3,
    ship_vel: Vec3,
    target_pos: Vec3,
    target_vel: Vec3,
    min_range_m: f64,
    max_range_m: f64,
    tau_s: f64,
) -> Option<LeapPulsePlan> {
    let diff = sub(ship_pos, target_pos);
    let r = norm(diff);
    if r >= max_range_m {
        return None;
    }
    let away = normalize(diff).unwrap_or([1.0, 0.0, 0.0]);
    let tau = tau_s.clamp(2.0, 15.0);
    let v_rad_away = dot(ship_vel, away);
    let v_close = dot(target_vel, away);
    let r_pred = r + v_rad_away * tau - v_close.max(0.0) * (tau + 4.0);
    let r_mid = 0.5 * (min_range_m + max_range_m);

    let need_pulse =
        r < min_range_m + 1_500.0 || (r_pred < min_range_m + 1_000.0 && r < r_mid + 500.0);
    if !need_pulse {
        return None;
    }

    let max_safe_gain = (max_range_m - r - 800.0).max(1_000.0);
    let desired_gain = (r_mid - r_pred).clamp(1_000.0, max_safe_gain);

    let (heading, pulse_s, angle_deg, predicted_gain_m) =
        if desired_gain < MIN_PULSE_COAST_M {
            let cos_t = (desired_gain / MIN_PULSE_COAST_M).clamp(0.30, 1.0);
            let sin_t = (1.0 - cos_t * cos_t).sqrt();
            let ref_axis = if away[2].abs() < 0.9 {
                [0.0, 0.0, 1.0]
            } else {
                [1.0, 0.0, 0.0]
            };
            let perp = normalize([
                away[1] * ref_axis[2] - away[2] * ref_axis[1],
                away[2] * ref_axis[0] - away[0] * ref_axis[2],
                away[0] * ref_axis[1] - away[1] * ref_axis[0],
            ])
            .unwrap_or([0.0, 1.0, 0.0]);
            let h = normalize(add(scale(away, cos_t), scale(perp, sin_t))).unwrap_or(away);
            (h, 0.32, cos_t.acos().to_degrees(), MIN_PULSE_COAST_M * cos_t)
        } else {
            let p_s = (desired_gain / LEAP_PULSE_GAIN_PER_S_M).clamp(0.32, 1.00);
            (away, p_s, 0.0, p_s * LEAP_PULSE_GAIN_PER_S_M)
        };

    Some(LeapPulsePlan {
        heading,
        pulse_s,
        angle_deg,
        predicted_gain_m,
    })
}

/// Computes `(unit_aim_direction, flight_time_s)` using `lead_point`.
pub fn compute_railgun_lead(
    ship_pos: Vec3,
    ship_vel: Vec3,
    target_pos: Vec3,
    target_vel: Vec3,
    slug_speed_mps: f64,
) -> Option<(Vec3, f64)> {
    let (aim_point, t) = lead_point(ship_pos, ship_vel, target_pos, target_vel, slug_speed_mps)?;
    let dir = normalize(sub(aim_point, ship_pos))?;
    Some((dir, t))
}
/// How near a slug along `way` comes to a ship that keeps to `course`, of a look `age_s` ago, while the slug flies.
pub fn nearest_pass_m(way: &SlugWay, course: &Course, age_s: f64) -> f64 {
    let steps = (way.flight_s / PASS_STEP_S).ceil().max(1.0) as usize;
    let apart = |step: usize| {
        let flown_s = (step as f64 * PASS_STEP_S).min(way.flight_s);
        sub(add(way.from, scale(way.velocity, flown_s)), course.place_after(age_s + way.leaves_in_s + flown_s))
    };
    let apart: Vec<Vec3> = (0..=steps).map(apart).collect();
    apart.windows(2).map(|pair| point_to_segment_distance([0.0; 3], pair[0], pair[1])).fold(f64::INFINITY, f64::min)
}

/// How near a slug may come to a player's ship of `radius_m`: as near as the beam corridor of ghost-world lets a way as
/// long as a slug's come to a ship that cruises, some 500 m beyond its hull.
pub fn passes_from_m(radius_m: f64) -> f64 {
    radius_m.max(25.0) + CRUISE_MPS * BEAM_STOP_REACTION_S + BEAM_STATIC_CLEARANCE_M
}
/// A shot's aim at its target.
#[derive(Clone, Copy)]
pub struct Aim {
    /// The direction to fire in.
    pub to: Vec3,
    /// The time from now until the slug is at the target.
    pub lead_s: f64,
    /// The way that the slug takes.
    pub way: SlugWay,
}

/// The way of a slug: where it leaves the gun, how fast and which way it flies from there, with the ship's velocity then
/// on top of its own, how long from now it leaves, and how long it flies until its reach ends.
#[derive(Debug, Clone, Copy)]
pub struct SlugWay {
    pub from: Vec3,
    pub velocity: Vec3,
    pub leaves_in_s: f64,
    pub flight_s: f64,
}

impl SlugWay {
    /// How near the way comes to `place`, anywhere from where the slug leaves to where its reach ends.
    pub fn misses_m(&self, place: Vec3) -> f64 {
        point_to_segment_distance(place, self.from, add(self.from, scale(self.velocity, self.flight_s)))
    }
}

/// The direction in which a slug fired now meets the target of `sight`, should it leave `delay_s` from now, and the
/// time from now until it does. The ship coasts from its look on, and the target keeps to its course, turning as it
/// turned. `None` while the course of the target is not known, or when no slug can catch it.
pub fn aim_after(sight: &Sight, slug_speed_mps: f64, delay_s: f64) -> Option<Aim> {
    if slug_speed_mps <= 0.0 {
        return None;
    }
    let course = sight.course?;
    let after_s = sight.at.elapsed().as_secs_f64() + delay_s;
    let ((muzzle, ship_velocity), target) = (coasted(sight, after_s), course.place_after(after_s));
    if course.turns == [0.0; 3] {
        let (to, flight_s) = compute_railgun_lead(muzzle, ship_velocity, target, course.velocity, slug_speed_mps)?;
        return Some(Aim { to, lead_s: delay_s + flight_s, way: way_after_at(muzzle, ship_velocity, to, slug_speed_mps, delay_s) });
    }
    // Solve `f(t) = |course.place_after(after_s + t) - (muzzle + ship_velocity * t)| - slug_speed_mps * t = 0` for the
    // earliest positive intercept using a coarse bracket scan followed by safeguarded Newton-bisection. Pure Newton can
    // enter a 2-cycle on the `t >= 0` clamp or fail if `|rel_vel| > slug_speed_mps` temporarily during a turn.
    let eval = |flight_s: f64| {
        let rel = sub(course.place_after(after_s + flight_s), add(muzzle, scale(ship_velocity, flight_s)));
        (rel, norm(rel) - slug_speed_mps * flight_s)
    };
    let (rel0, err0) = eval(0.0);
    if err0.abs() < 0.05 {
        let to = normalize(rel0)?;
        return Some(Aim { to, lead_s: delay_s, way: way_after_at(muzzle, ship_velocity, to, slug_speed_mps, delay_s) });
    }
    let step_s = (0.25 / norm(course.turns).max(0.25)).clamp(0.05, 0.5);
    let (mut lo, mut err_lo, mut hi, mut err_hi) = (0.0, err0, 0.0, err0);
    let mut bracketed = false;
    let mut scan_s = step_s;
    while scan_s <= 100.0 {
        let (rel, err_m) = eval(scan_s);
        if err_m.abs() < 0.05 {
            let to = normalize(rel)?;
            return Some(Aim {
                to,
                lead_s: delay_s + scan_s,
                way: way_after_at(muzzle, ship_velocity, to, slug_speed_mps, delay_s),
            });
        }
        if err_m <= 0.0 {
            (hi, err_hi, bracketed) = (scan_s, err_m, true);
            break;
        }
        (lo, err_lo) = (scan_s, err_m);
        scan_s += if scan_s > 12.0 { step_s * 4.0 } else { step_s };
    }
    if !bracketed {
        return None;
    }
    let mut flight_s = lo + (hi - lo) * (err_lo / (err_lo - err_hi));
    for _ in 0..32 {
        let (rel, err_m) = eval(flight_s);
        if err_m.abs() < 0.05 || (hi - lo) < 1e-9 {
            let to = normalize(rel)?;
            return Some(Aim {
                to,
                lead_s: delay_s + flight_s,
                way: way_after_at(muzzle, ship_velocity, to, slug_speed_mps, delay_s),
            });
        }
        if err_m > 0.0 {
            lo = flight_s;
        } else {
            hi = flight_s;
        }
        let dir = normalize(rel)?;
        let rel_vel = sub(course.velocity_after(after_s + flight_s), ship_velocity);
        let slope = dot(dir, rel_vel) - slug_speed_mps;
        let newton = if slope < -1e-3 { Some(flight_s - err_m / slope) } else { None };
        flight_s = match newton {
            Some(next_s) if next_s.is_finite() && next_s > lo && next_s < hi => next_s,
            _ => 0.5 * (lo + hi),
        };
    }
    None
}

/// The way of a slug fired now along `to` by `sight`, should it leave `delay_s` from now: from where the ship is then,
/// with the ship's velocity then on top of its own, for as long as the slug takes to fly as far as it can.
pub fn way_after(sight: &Sight, to: Vec3, slug_speed_mps: f64, delay_s: f64) -> SlugWay {
    let (from, ship_velocity) = coasted(sight, sight.at.elapsed().as_secs_f64() + delay_s);
    way_after_at(from, ship_velocity, to, slug_speed_mps, delay_s)
}

pub fn way_after_at(from: Vec3, ship_velocity: Vec3, to: Vec3, slug_speed_mps: f64, delay_s: f64) -> SlugWay {
    let velocity = add(scale(to, slug_speed_mps), ship_velocity);
    SlugWay { from, velocity, leaves_in_s: delay_s, flight_s: SLUG_REACH_M / slug_speed_mps }
}

/// Where the ship of `sight` is `after_s` after the look and how it moves then. When the ship's nose is known, models
/// nose-aligned drag (`tau_s`) toward the commanded sublight drive and stronger cross-nose drag (`DRAG_ASIDE = 1.5`)
/// without any sublight cutoff discontinuity; otherwise falls back to isotropic [`predict_coasting_launch`].
pub fn coasted(sight: &Sight, after_s: f64) -> (Vec3, Vec3) {
    let Sight { ship, ship_velocity, ship_nose, engine_mps, coast_tau_s, .. } = *sight;
    let tau = coast_tau_s.clamp(2.0, 15.0);
    if let Some(nose) = ship_nose.and_then(normalize) {
        let dt = after_s.max(0.0);
        let goes_ahead = scale(nose, engine_mps);
        let v_ahead = scale(nose, dot(ship_velocity, nose));
        let v_aside = sub(ship_velocity, v_ahead);
        let extra = sub(v_ahead, goes_ahead);
        let keeps = (-dt / tau).exp();
        let keeps_aside = (-dt * DRAG_ASIDE / tau).exp();
        let coasts = tau * (1.0 - keeps);
        let coasts_aside = (tau / DRAG_ASIDE) * (1.0 - keeps_aside);
        let muzzle = add(ship, add(scale(goes_ahead, dt), add(scale(extra, coasts), scale(v_aside, coasts_aside))));
        let velocity = add(goes_ahead, add(scale(extra, keeps), scale(v_aside, keeps_aside)));
        return (muzzle, velocity);
    }
    let (muzzle, velocity, _) = predict_coasting_launch(ship, ship_velocity, ship, [0.0; 3], tau, after_s);
    (muzzle, velocity)
}

/// The seconds between two looks of the ship at itself by its own way, where it was fast enough to tell and coasted from
/// one to the other: its speed fell within the band from pure cross-nose drag (`DRAG_ASIDE`) to nose-aligned drag,
/// within [`SETTLED`]. Just after a Leap, the game shows the ship hundreds of m/s too fast for a moment.
pub fn coasted_s(was: (Vec3, Vec3), now: (Vec3, Vec3), tau_s: f64) -> Option<f64> {
    let flown_s = flown_s(was, now).filter(|flown_s| *flown_s > 0.0)?;
    let slows = norm(now.1) / norm(was.1).max(1.0);
    let min_slows = (-flown_s * DRAG_ASIDE / tau_s).exp() - SETTLED;
    let max_slows = (-flown_s / tau_s).exp() + SETTLED;
    (slows >= min_slows && slows <= max_slows).then_some(flown_s)
}
/// The count, middle, 90th percentile and most of how far off the course of looks put targets [`AHEAD_S`] on.
pub fn off_record(off_m: &[f64]) -> Value {
    let mut sorted = off_m.to_vec();
    sorted.sort_by(f64::total_cmp);
    let at = |share: f64| sorted.get(((sorted.len() - 1) as f64 * share).round() as usize).copied();
    json!({"checks": sorted.len(), "median_m": at(0.5), "p90_m": at(0.9), "max_m": sorted.last()})
}

/// An order to fire that the game has taken: from which gun, when, along what aim, how fast its slug flies, and how
/// long after the order the drill takes it that the slug leaves.
pub struct Fired<'a> {
    pub module_id: &'a Value,
    pub at: Instant,
    pub aim: Vec3,
    pub slug_speed_mps: f64,
    pub launch_s: f64,
}

/// How the aim followed the target's lead after an order to fire.
pub struct Followed {
    /// The last aim that the game took before the slug left, by `launch_s`, along which it left.
    pub aim: Vec3,
    /// The time from the order until the slug was due at the target by that aim, when the game took any.
    pub lead_s: Option<f64>,
    /// What the drill logs of it with the shot.
    pub record: Value,
}

/// Turns the aim of the gun that has `fired` along the lead of the target `ball_id`, from a new look every
/// [`AIM_EVERY`], until the gun shows its cooldown: a single-shot weapon takes a new aim for the rest of its cycle. The
/// slug leaves along the last aim that the game took before the drill takes it to have left, which for the Railgun is
/// before the first new aim, as its slug leaves some 35 ms after the order and its cooldown shows long after. Each new
/// aim has to keep the slug's way as clear of the player ships `clear_of` as the shot's own had to, by the looks at them
/// in `passers` and those that come with each new look at the target, and the first that does not ends the turning.
pub async fn follow_lead(
    client: &mut impl GhostClient,
    fired: &Fired<'_>,
    track: &mut Track,
    passers: &mut Passers,
    ball_id: &Value,
    clear_of: &[Value],
    breaks_off: &RefCell<Option<(Value, String, f64)>>,
) -> Followed {
    let mut followed = Followed { aim: fired.aim, lead_s: None, record: Value::Null };
    // When the game took each new aim, from the order on.
    let (mut taken, mut refused, mut refusal) = (Vec::new(), 0, None);
    let since_s = || fired.at.elapsed().as_secs_f64();
    let ended = loop {
        if breaks_off.borrow().is_some() {
            break "the helm broke off".into();
        }
        wait_out(client, AIM_EVERY).await;
        if breaks_off.borrow().is_some() {
            break "the helm broke off".into();
        }
        // The gun reads ready until its cycle starts, and active until the slug has left.
        match held_up(client, fired.module_id).await {
            Some(why) if why != "active" => break why,
            _ if since_s() >= AIM_FOR_AT_MOST_S => break "the gun showed no cooldown".into(),
            _ => {}
        }
        let players: Vec<Value> = near_players(clear_of).cloned().collect();
        let asked = Instant::now();
        let ([state, way, input], found) = Track::ask_with(client, ball_id, true, &players).await;
        passers.saw_all(&players, asked, state.as_ref(), &found);
        let Some(sight) = track.saw(ball_id, asked, state.as_ref(), way.as_ref(), input.as_ref()) else {
            break "the target was out of sight".into();
        };
        // From the time that the look tells of until the slug leaves.
        let aimed_s = sight.at.saturating_duration_since(fired.at).as_secs_f64();
        let left_s = (fired.launch_s - aimed_s).max(0.0);
        let Some(Aim { to: aim, lead_s, way }) = aim_after(&sight, fired.slug_speed_mps, left_s) else {
            break if sight.course.is_some() { "the target was too fast to hit" } else { "the target's course was not known" }.into();
        };
        match passers.clear_of(&[way], clear_of) {
            Some(true) => {}
            Some(false) => break "a player ship was near the new line of fire".into(),
            None => break "the course of a player ship within reach was not known".into(),
        }
        match client.call("aim_weapon", weapon_aim_order(fired.module_id, aim)).await {
            Ok(_) => {
                let taken_s = since_s();
                taken.push((taken_s * 1_000.0).round() / 1_000.0);
                if taken_s < fired.launch_s {
                    (followed.aim, followed.lead_s) = (aim, Some(aimed_s + lead_s));
                }
            }
            Err(err) => {
                refused += 1;
                refusal.get_or_insert_with(|| format!("{err:#}"));
            }
        }
    };
    // Nought for an aim that did not turn, where the arc cosine of a dot product rounded below 1 is not.
    let turned_deg = norm(cross(fired.aim, followed.aim)).atan2(dot(fired.aim, followed.aim)).to_degrees();
    followed.record = json!({
        "aims_s": taken, "refused": refused, "refusal": refusal, "turned_deg": turned_deg, "ended": ended,
    });
    followed
}

/// JSON argument payload for `fire_weapon` and `aim_weapon`.
pub fn weapon_aim_order(module_id: &Value, aim: Vec3) -> Value {
    let [x, y, z] = aim;
    json!({"module_id": module_id, "x": x, "y": y, "z": z})
}

/// Computes the firing solution for `sight`, verifying that the slug reaches the intercept within [`SLUG_REACH_M`] and
/// that no overlay slug-blocking zone stands in the line.
pub fn check_aim_and_line(
    sight: &Sight,
    slug_speed_mps: f64,
    launch_s: f64,
    options: &RunOptions,
) -> Result<Aim, String> {
    let Some(aim) = aim_after(sight, slug_speed_mps, launch_s) else {
        return Err("the target is too fast to hit".into());
    };
    if (aim.lead_s - launch_s) * slug_speed_mps > SLUG_REACH_M {
        return Err("the target is beyond the reach of a slug".into());
    }
    if let Some(what) = slug_blocker(sight, options) {
        return Err(format!("line blocked by {what}"));
    }
    Ok(aim)
}

/// Why the weapon `module_id` cannot fire now, in the words of `list_abilities`. `None` when it can.
pub async fn held_up(client: &mut impl GhostClient, module_id: &Value) -> Option<String> {
    let abilities = client.call("list_abilities", json!({})).await.unwrap_or_default();
    why_held_up(&abilities, module_id)
}

/// Why the weapon `module_id` cannot fire, by what `list_abilities` told.
pub fn why_held_up(abilities: &Value, module_id: &Value) -> Option<String> {
    let mut modules = abilities["modules"].as_array().into_iter().flatten();
    let weapon = modules.find(|module| module["module_id"] == *module_id);
    let abilities = weapon.and_then(|weapon| weapon["abilities"].as_array());
    let fires = abilities.into_iter().flatten().find(|ability| {
        ability["commands"].as_array().is_some_and(|c| c.contains(&json!("fire_weapon")))
    });
    match fires {
        Some(ability) if ability["usable"] == true => None,
        Some(ability) => Some(ability["reason"].as_str().unwrap_or("not ready").to_owned()),
        None => Some("not listed".into()),
    }
}

//! Switches the guns on while a feral, a player we could fight, or a player who could attack is in view, or while a
//! mission still has a drill to fly, and off again once none of those has been present for [`CALM`] / [`REST`]. A
//! pilot keeps guns off for their fuel burn: a Railgun draws 2.61 MW (two burn ~16 kg/min of fuel on top of idle),
//! and the game takes only a second or two from the order until it is online.
//!
//! Every gun of the kind that fights comes on by `module_id`, as long as it holds charges and the generator can feed it
//! as well as everything else that is online, because a module that draws more than the generator has left trips the
//! main breaker, and then the Leap is down too. Once no feral, fightable/threatening player, escape, or drill has been
//! active for [`REST`] (at rest or while transiting in calm space), every online gun goes off, whoever switched it on.
//! Behind a raised Displacement Shield, guns are not armed and any online gun goes off without waiting [`REST`]; while
//! gate-cloaked, module switches are skipped because the game refuses them until uncloaked.

use crate::daemon_core::now_ms;
use crate::duel::{WhenAttacked, evaluate_duel_gate};
use crate::resolve::ResolvedModule;
use crate::raid::is_peaceful;
use crate::run_options::RunOptions;
use crate::safety::SafetySnapshot;
use ghost_world::wire::weapons;
use gmind_client::GhostClient;
use serde_json::{Value, json};
use std::sync::{Mutex, PoisonError};
use std::time::Duration;
use tokio::time::Instant;

/// How long no player, feral, or drill may have needed guns before the guns go off again. A contact at the edge of
/// reach comes and goes from one look to the next, and every switch keeps a gun from firing for a second or two.
#[doc(hidden)]
pub const CALM: Duration = Duration::from_secs(30);
/// How long after a look at the guns, or an order to them, the next one may come.
#[doc(hidden)]
pub const RECHECK: Duration = Duration::from_secs(10);
/// How long the ship stays calm (at rest or transiting with no escape, aggressor, threat, feral, or drill) before
/// every online gun goes off, whoever switched it on.
pub const REST: Duration = Duration::from_secs(30);
/// How often idle or shielded ticks recheck `list_modules` once zero online weapons have been observed.
#[doc(hidden)]
pub const IDLE_RECHECK: Duration = Duration::from_secs(60);

/// What the ship has done with its guns for a fight that may come. The runs of one daemon share it.
#[derive(Debug, Default)]
pub struct GunPower {
    state: Mutex<GunState>,
}

#[derive(Debug, Default)]
#[doc(hidden)]
pub struct GunState {
    /// The guns switched on here, until they are switched off again.
    #[doc(hidden)]
    pub switched_on: Vec<Value>,
    /// When a gun was last switched here, and whether on.
    switched: Option<(Instant, bool)>,
    /// When a player, feral, or drill last needed guns online.
    threat: Option<Instant>,
    /// When the guns were last looked at or switched, and whether that was to switch them on.
    checked: Option<(Instant, bool)>,
    /// Since when the ship has been calm with no escape, aggressor, threat, feral, or drill.
    rests_since: Option<Instant>,
    /// Since when the ship has been shielded with a drill queued, so a 1-tick shield-drop handoff does not flap while
    /// a held shield still disarms after [`REST`].
    shielded_drill_since: Option<Instant>,
    /// When `list_modules` last confirmed that zero weapons were online, so calm/shielded ticks recheck only every
    /// [`IDLE_RECHECK`] instead of every [`RECHECK`].
    confirmed_off_at: Option<Instant>,
    /// Set when a mission step's `power_gun` tried to switch guns on and every call failed (for example because the
    /// step lacked `ship` scope), so the daemon bypasses `RECHECK` on its next tick.
    retry_on_in_daemon: bool,
}

impl GunPower {
    #[doc(hidden)]
    pub fn state(&self) -> std::sync::MutexGuard<'_, GunState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Notes that the game has taken an order to switch the guns `module_ids` on or off.
    pub fn note(&self, module_ids: &[Value], online: bool) {
        let mut state = self.state();
        state.switched = Some((Instant::now(), online));
        state.switched_on.retain(|id| !module_ids.contains(id));
        if online {
            state.switched_on.extend_from_slice(module_ids);
            state.confirmed_off_at = None;
            state.retry_on_in_daemon = false;
        } else if let Some((_, was_on)) = &mut state.checked {
            *was_on = false;
        }
    }

    /// Notes that an explicit `set_module_online` step brought a module online, resetting idle confirmation and giving
    /// a full [`REST`] window before calm offlining checks again.
    pub fn note_manual_online(&self) {
        let mut state = self.state();
        state.confirmed_off_at = None;
        state.rests_since = None;
    }

    /// Notes that a step's `power_gun` failed to switch any gun online so the daemon retries without waiting [`RECHECK`].
    fn note_step_on_failed(&self) {
        self.state().retry_on_in_daemon = true;
    }

    /// Forgets what was done with the guns of a ship that the pilot has left.
    pub fn forget(&self) {
        *self.state() = GunState::default();
    }

    /// When a gun was last switched here, and whether on.
    pub fn switched(&self) -> Option<(Instant, bool)> {
        self.state().switched
    }
}

/// An order to switch guns on or off, and why.
#[derive(Debug, Clone, PartialEq)]
pub struct GunSwitch {
    pub module_ids: Vec<Value>,
    pub online: bool,
    pub why: String,
}

/// What the ship does that its guns are for.
#[derive(Debug, Clone, Copy, Default)]
pub struct Duty {
    /// No escape is active and nobody attacks the ship, so calm time counts toward switching idle guns off.
    pub rests: bool,
    /// A mission flies a drill still.
    pub drills: bool,
    /// Do not switch guns on during this look (for an unarmed drill, or a pilot drill before its checks pass).
    pub no_gun_on: bool,
    /// Player character number of the active pilot drill's target, excluded from gun power threats before its checks pass.
    pub skip_pilot: Option<u64>,
    /// The ship's Displacement Shield is raised (weapons cannot fight while shielded, and lowering the shield takes up
    /// to 11 s whereas bringing guns online takes 1 to 2 s).
    pub shielded: bool,
    /// The ship is under post-gate-jump cloak (the game refuses module switches while cloaked).
    pub cloaked: bool,
    /// True when called from the daemon's own `watch_gun` loop (full authority, outside `GuardedClient`).
    pub from_daemon: bool,
    /// True when autonomous feral fight-back is active on this tick.
    pub feral_fight: bool,
}

/// What a look at the guns is for.
enum Plan {
    /// Every online gun, because the Displacement Shield is raised.
    Shielded,
    /// The guns that were switched on here, once no feral, fightable/threatening player, or drill has been active for [`CALM`].
    Calm(Vec<Value>),
    /// Every gun that is on, since the ship has been calm for [`REST`].
    Rest,
    /// The guns of the kind that fights, with the reason they are needed now.
    On(String),
}

fn is_skipped(snap: &SafetySnapshot, ball_id: &str, skip_pilot: Option<u64>) -> bool {
    let Some(pid) = skip_pilot else { return false };
    snap.all_players
        .iter()
        .chain(&snap.aggressors)
        .chain(&snap.nearby_players)
        .any(|ship| ship.ball_id == ball_id && ship.pilot_id == Some(pid))
}

/// The nearest player who could attack the ship now, with the distance: one who locks or attacks it, or else one who could
/// hit it before it got away, or where distances decide, one within the clearance.
fn threat(snap: &SafetySnapshot, skip_pilot: Option<u64>) -> Option<(&str, f64)> {
    let skipped = |ball_id: &str| is_skipped(snap, ball_id, skip_pilot);
    let aggressor = snap
        .aggressors
        .iter()
        .find(|ship| !ship.npc && !ship.tribe_member && !skipped(&ship.ball_id))
        .map(|ship| (ship.name.as_str(), ship.distance_m));
    let comes = || match &snap.danger {
        Some(danger) => danger
            .attackers
            .iter()
            .find(|player| !skipped(&player.ball_id))
            .map(|player| (player.name.as_str(), player.distance_m)),
        None => snap
            .nearby_players
            .iter()
            .find(|ship| !skipped(&ship.ball_id))
            .map(|ship| (ship.name.as_str(), ship.distance_m)),
    };
    aggressor.or_else(comes)
}

/// The nearest non-peaceful feral (NPC ship) within weapon reach, without waiting for a lock or a shot.
#[doc(hidden)]
pub fn feral(snap: &SafetySnapshot, options: &RunOptions) -> Option<String> {
    let npc = snap
        .npcs
        .iter()
        .chain(snap.aggressors.iter().filter(|ship| ship.npc))
        .find(|ship| !is_peaceful(ship) && ship.distance_m.is_finite() && !options.limits.is_out_of_reach(ship))?;
    let label = if !npc.type_name.trim().is_empty() { npc.type_name.as_str() } else { npc.label() };
    Some(format!("\"{label}\" {:.1} km away is in view", npc.distance_m / 1_000.0))
}

/// The nearest non-friend player in view whom the ship could fight (by `when_attacked` or a passing duel-policy
/// opening/defend gate), excluding spar partners, `skip_pilot`, `never_attack`, `avoid_pilots`, and ships we leave on
/// sight.
#[doc(hidden)]
pub fn fightable_player(snap: &SafetySnapshot, options: &RunOptions, skip_pilot: Option<u64>) -> Option<String> {
    let rule = options.when_attacked();
    let policy = options.limits.duel_policy.as_deref();
    let never_attack = options.overlay.all_never_attack_ids();
    let now = now_ms();
    let hull_frac = if snap.hull_hp > 0.0 {
        ((snap.hull_hp - snap.hull_damage) / snap.hull_hp).clamp(0.0, 1.0)
    } else {
        1.0
    };
    for ship in &snap.all_players {
        if ship.friend
            || ship.tribe_member
            || ship.empty_hull
            || !ship.distance_m.is_finite()
            || options.limits.is_out_of_reach(ship)
            || options.limits.is_partner(ship)
            || is_skipped(snap, &ship.ball_id, skip_pilot)
        {
            continue;
        }
        if ship.pilot_id.is_some_and(|id| never_attack.contains(&id)) {
            continue;
        }
        if !ship.name.is_empty()
            && options
                .limits
                .avoid_pilots
                .iter()
                .any(|avoid| avoid.eq_ignore_ascii_case(&ship.name))
        {
            continue;
        }
        if snap.stronger.iter().any(|s| s.ball_id == ship.ball_id) {
            continue;
        }
        let can_attack = policy.is_some_and(|pol| {
            pol.attack(now, &ship.ship_name, &ship.name, ship.distance_m)
                .is_ok_and(|(opening, _)| hull_frac > opening.retreat_hp_frac)
        });
        let can_fight = match rule {
            WhenAttacked::Fight => true,
            WhenAttacked::Defend => {
                can_attack
                    || policy.is_some_and(|pol| {
                        evaluate_duel_gate(
                            Some(pol),
                            WhenAttacked::Defend,
                            now,
                            Some(&ship.name),
                            None,
                            &[],
                            ship.distance_m,
                            hull_frac,
                        )
                        .action
                        .is_fight()
                    })
            }
            WhenAttacked::Leave => can_attack,
        };
        if can_fight {
            return Some(format!("\"{}\" {:.1} km away is a player we could fight", ship.label(), ship.distance_m / 1_000.0));
        }
    }
    None
}

/// The switch that the guns need now: on while a feral, a player we could fight, or a player who could attack is in
/// view, or a mission flies a drill, as far as they are loaded and the generator can feed them; off once none of those
/// has been present for [`CALM`] / [`REST`], whoever switched them on; off immediately while the Displacement Shield
/// is raised (and never armed behind it); and `None` while gate-cloaked or when no change is needed.
/// It looks at the guns, or switches them off, once every [`RECHECK`] at most (and every [`IDLE_RECHECK`] once zero
/// online weapons have been confirmed), except that switching them on after a calm, rest, or shielded check runs at once.
pub async fn gun_switch(
    client: &mut impl GhostClient,
    snap: &SafetySnapshot,
    options: &RunOptions,
    duty: Option<Duty>,
) -> Option<GunSwitch> {
    let now = Instant::now();
    let duty = duty.unwrap_or_default();
    if duty.cloaked {
        return None;
    }
    let seen_threat = threat(snap, duty.skip_pilot);
    let who = seen_threat
        .filter(|_| !duty.no_gun_on && options.when_attacked() != WhenAttacked::Leave)
        .map(|(name, distance_m)| format!("\"{name}\" {:.1} km away could attack the ship", distance_m / 1_000.0));
    let seen_fightable = (!duty.no_gun_on).then(|| fightable_player(snap, options, duty.skip_pilot)).flatten();
    let seen_feral = (!duty.no_gun_on)
        .then(|| {
            feral(snap, options)
                .or_else(|| duty.feral_fight.then(|| "autonomous feral fight is active".to_owned()))
        })
        .flatten();
    let drills = duty.drills && !duty.no_gun_on;
    let arm_for = who.or(seen_fightable).or(seen_feral);
    let plan = {
        let mut state = options.gun_power.state();
        if !(duty.shielded && drills) {
            state.shielded_drill_since = None;
        }
        let plan = if duty.shielded {
            if drills {
                let since = *state.shielded_drill_since.get_or_insert(now);
                if now - since < REST {
                    return None;
                }
            }
            if state.checked.is_some_and(|(at, _)| now - at < RECHECK) {
                return None;
            }
            if state.switched_on.is_empty()
                && state.confirmed_off_at.is_some_and(|at| now - at < IDLE_RECHECK)
            {
                return None;
            }
            Plan::Shielded
        } else {
            if arm_for.is_some() || drills {
                state.threat = Some(now);
                state.confirmed_off_at = None;
            }
            if !duty.rests || drills || arm_for.is_some() {
                state.rests_since = None;
            }
            let rests_since = *state.rests_since.get_or_insert(now);
            let is_calm = state.threat.is_none_or(|at| now - at >= CALM);
            let bypass_recheck = duty.from_daemon && state.retry_on_in_daemon;
            if let Some(why) = arm_for {
                if !bypass_recheck && state.checked.is_some_and(|(at, was_on)| was_on && now - at < RECHECK) {
                    return None;
                }
                state.retry_on_in_daemon = false;
                Plan::On(why)
            } else if drills {
                if !bypass_recheck && state.checked.is_some_and(|(at, was_on)| was_on && now - at < RECHECK) {
                    return None;
                }
                state.retry_on_in_daemon = false;
                Plan::On("a mission flies a drill".to_owned())
            } else {
                if state.checked.is_some_and(|(at, _)| now - at < RECHECK) {
                    return None;
                }
                if is_calm && !state.switched_on.is_empty() {
                    Plan::Calm(state.switched_on.clone())
                } else if duty.rests && now - rests_since >= REST {
                    if state.confirmed_off_at.is_some_and(|at| now - at < IDLE_RECHECK) {
                        return None;
                    }
                    Plan::Rest
                } else {
                    return None;
                }
            }
        };
        state.checked = Some((now, matches!(plan, Plan::On(_))));
        plan
    };
    match plan {
        Plan::Calm(module_ids) => Some(GunSwitch {
            module_ids,
            online: false,
            why: "no feral or fightable player has been in view, and no mission flies a drill".into(),
        }),
        Plan::Shielded | Plan::Rest => {
            let modules = client.call("list_modules", json!({})).await.ok()?;
            let on = weapons(&modules).into_iter().filter(|gun| gun["online"] == true);
            let module_ids: Vec<Value> = on.map(|gun| gun["module_id"].clone()).collect();
            if module_ids.is_empty() {
                let mut state = options.gun_power.state();
                state.switched_on.clear();
                state.confirmed_off_at = Some(Instant::now());
                return None;
            }
            let why = match plan {
                Plan::Shielded => "the Displacement Shield is raised".to_owned(),
                Plan::Rest => format!(
                    "the ship has been calm for {} s with no feral, fightable player, or drill",
                    REST.as_secs()
                ),
                _ => unreachable!(),
            };
            Some(GunSwitch { module_ids, online: false, why })
        }
        Plan::On(why) => switch_on(client, why).await,
    }
}

/// Returns the primary combat weapon kind name (longest-range fitted combat weapon, matching
/// `switch_on` and `shoot_back`) and all fitted modules of that kind.
pub fn primary_weapon_kind_guns(modules: &Value) -> Option<(String, Vec<&Value>)> {
    let fitted = weapons(modules);
    let kind = |gun: &Value| gun["type_name"].as_str().or_else(|| gun["name"].as_str()).map(str::to_owned);
    let primary = kind(fitted.first()?)?;
    let guns: Vec<&Value> = fitted
        .into_iter()
        .filter(|gun| kind(gun).as_deref() == Some(primary.as_str()))
        .collect();
    Some((primary, guns))
}

/// Counts how many combat weapons among `guns` are already online plus offline weapons that can be
/// brought online inside the ship's remaining generator power headroom without tripping the breaker.
/// Skips offline weapons with `power_switch == false` or a non-empty `offline_reason`. When neither
/// `power_output` nor `power_draw` is reported (minimal mocks), treats switchable offline guns as
/// powerable so offline mock tests stay compatible.
pub fn powerable_gun_count(
    modules: &Value,
    power_output: Option<f64>,
    power_load: Option<f64>,
    guns: &[&Value],
) -> usize {
    let root = modules.get("result").unwrap_or(modules);
    let online = root["modules"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|module| module["online"] == true);
    let draws = online
        .filter_map(|module| module["power_draw"].as_f64().filter(|d| d.is_finite() && *d >= 0.0))
        .fold(0.0, |sum, draw| sum + draw);
    let mut used = power_load.map_or(draws, |load| load.max(draws));
    let mut count = 0usize;
    for gun in guns {
        if gun["online"] == true {
            count += 1;
            continue;
        }
        if gun["power_switch"].as_bool() == Some(false) {
            continue;
        }
        if gun["offline_reason"].as_str().is_some_and(|r| !r.trim().is_empty()) {
            continue;
        }
        match (gun["power_draw"].as_f64().filter(|d| d.is_finite() && *d >= 0.0), power_output) {
            (Some(needs), Some(output)) => {
                if used + needs <= output {
                    used += needs;
                    count += 1;
                }
            }
            _ => count += 1,
        }
    }
    count
}

/// Picks which offline guns among `candidates` hold charges and fit inside the generator's remaining powergrid
/// without tripping the main breaker, logging `gun_stays_off` for the first held gun.
fn pick_fed_guns<'a>(
    client: &mut impl GhostClient,
    modules: &Value,
    vitals: &Value,
    candidates: impl IntoIterator<Item = &'a Value>,
    why: &str,
) -> Vec<Value> {
    let online = modules["modules"].as_array().into_iter().flatten().filter(|module| module["online"] == true);
    let draws = online.filter_map(|module| module["power_draw"].as_f64()).fold(0.0, |sum, draw| sum + draw);
    let mut used = vitals["power_load"].as_f64().map_or(draws, |load| load.max(draws));
    let (mut fed, mut held) = (Vec::new(), None);
    for gun in candidates {
        let is_loaded = gun["charge"]["quantity"].as_f64().is_some_and(|charges| charges > 0.0);
        let held_why = match (gun["power_draw"].as_f64(), vitals["power_output"].as_f64()) {
            _ if !is_loaded => Some("it holds no charges".to_owned()),
            (Some(needs), Some(output)) if used + needs <= output => {
                used += needs;
                None
            }
            (Some(needs), Some(output)) => {
                Some(format!("it needs {needs:.2} MW, and {used:.2} of the generator's {output:.2} MW are in use"))
            }
            _ => Some("the game does not tell what it needs and what the generator gives".to_owned()),
        };
        match held_why {
            None => fed.push(gun["module_id"].clone()),
            Some(held_why) => drop(held.get_or_insert((gun["module_id"].clone(), held_why))),
        }
    }
    if let Some((module_id, held_why)) = held {
        let payload = json!({"module_id": module_id, "reason": format!("{why}, but the gun stays off: {held_why}")});
        client.log_change("gun_stays_off", &held_why, payload);
    }
    fed
}

/// Switches on every offline gun of the kind that reaches farthest, by `module_id`, as many as hold charges and the
/// generator can feed without tripping the main breaker.
async fn switch_on(client: &mut impl GhostClient, why: String) -> Option<GunSwitch> {
    let asks = [("list_modules", json!({})), ("get_vitals", json!({}))];
    let mut replies = client.call_batch(&asks).await.ok()?.into_iter();
    let (modules, vitals) = (replies.next()?.ok()?, replies.next()?.ok()?);
    let fitted = weapons(&modules);
    let kind = |gun: &Value| gun["type_name"].as_str().or_else(|| gun["name"].as_str()).map(str::to_owned);
    let fights = kind(fitted.first()?);
    let guns = fitted.iter().copied().filter(|gun| kind(gun) == fights && gun["online"] != true);
    let fed = pick_fed_guns(client, &modules, &vitals, guns, &why);
    (!fed.is_empty()).then_some(GunSwitch { module_ids: fed, online: true, why })
}

/// Brings online every loaded, generator-safe offline weapon in `wanted` (for example after a `pilot` or
/// `hunt_players` drill passes preflight when all fitted guns were switched offline at rest). Returns the module IDs
/// that accepted the online order.
pub async fn arm_drill_weapons(
    client: &mut impl GhostClient,
    wanted: &[ResolvedModule],
    options: &RunOptions,
    why: &str,
) -> Vec<Value> {
    let asks = [("list_modules", json!({})), ("get_vitals", json!({}))];
    let Ok(replies) = client.call_batch(&asks).await else { return Vec::new() };
    let mut replies = replies.into_iter();
    let (Some(Ok(modules)), Some(Ok(vitals))) = (replies.next(), replies.next()) else {
        return Vec::new();
    };
    let wanted_ids: Vec<&Value> = wanted.iter().map(|m| &m.module_id).collect();
    let candidates: Vec<&Value> = modules["modules"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|m| m["online"] != true && wanted_ids.contains(&&m["module_id"]))
        .collect();
    let fed = pick_fed_guns(client, &modules, &vitals, candidates, why);
    let mut switched = Vec::new();
    for module_id in &fed {
        let order = json!({"module_id": module_id, "online": true});
        if client.call("set_module_online", order).await.is_ok() {
            switched.push(module_id.clone());
        }
    }
    if !switched.is_empty() {
        options.gun_power.note(&switched, true);
        options.gun_power.state().checked = Some((Instant::now(), true));
        options.log_decision(
            "gun_power",
            json!({"online": true, "reason": why, "guns": switched.len(), "module_ids": switched}),
        );
    }
    switched
}

/// Switches the gun as [`gun_switch`] says, for a step that has the ship.
pub async fn power_gun(
    client: &mut impl GhostClient,
    snap: &SafetySnapshot,
    options: &RunOptions,
    drills: bool,
) {
    let cloaked = options.signals.as_ref().is_some_and(|signals| signals.is_cloaked());
    let shielded = if snap.cannot_move() {
        client
            .call("list_abilities", json!({}))
            .await
            .ok()
            .is_some_and(|abilities| crate::industry_types::shield_is_up(&abilities))
    } else {
        false
    };
    let duty = Duty {
        rests: snap.aggressors.is_empty(),
        drills,
        shielded,
        cloaked,
        ..Duty::default()
    };
    let Some(switch) = gun_switch(client, snap, options, Some(duty)).await else { return };
    let mut switched = Vec::new();
    for module_id in &switch.module_ids {
        let order = json!({"module_id": module_id, "online": switch.online});
        if client.call("set_module_online", order).await.is_ok() {
            switched.push(module_id.clone());
        }
    }
    if !switched.is_empty() {
        options.gun_power.note(&switched, switch.online);
        options.log_decision(
            "gun_power",
            json!({"online": switch.online, "reason": switch.why, "guns": switched.len(), "module_ids": switched}),
        );
    } else if switch.online {
        options.gun_power.note_step_on_failed();
    }
}


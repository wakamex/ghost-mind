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

use crate::daemon::now_ms;
use crate::duel::{WhenAttacked, evaluate_duel_gate};
use crate::resolve::ResolvedModule;
use crate::raid::is_peaceful;
use crate::runner::RunOptions;
use crate::safety::SafetySnapshot;
use ghost_world::wire::weapons;
use gmind_client::GhostClient;
use serde_json::{Value, json};
use std::sync::{Mutex, PoisonError};
use std::time::Duration;
use tokio::time::Instant;

/// How long no player, feral, or drill may have needed guns before the guns go off again. A contact at the edge of
/// reach comes and goes from one look to the next, and every switch keeps a gun from firing for a second or two.
const CALM: Duration = Duration::from_secs(30);
/// How long after a look at the guns, or an order to them, the next one may come.
const RECHECK: Duration = Duration::from_secs(10);
/// How long the ship stays calm (at rest or transiting with no escape, aggressor, threat, feral, or drill) before
/// every online gun goes off, whoever switched it on.
pub(crate) const REST: Duration = Duration::from_secs(30);
/// How often idle or shielded ticks recheck `list_modules` once zero online weapons have been observed.
const IDLE_RECHECK: Duration = Duration::from_secs(60);

/// What the ship has done with its guns for a fight that may come. The runs of one daemon share it.
#[derive(Debug, Default)]
pub struct GunPower {
    state: Mutex<GunState>,
}

#[derive(Debug, Default)]
struct GunState {
    /// The guns switched on here, until they are switched off again.
    switched_on: Vec<Value>,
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
    fn state(&self) -> std::sync::MutexGuard<'_, GunState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Notes that the game has taken an order to switch the guns `module_ids` on or off.
    pub(crate) fn note(&self, module_ids: &[Value], online: bool) {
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
    pub(crate) fn note_manual_online(&self) {
        let mut state = self.state();
        state.confirmed_off_at = None;
        state.rests_since = None;
    }

    /// Notes that a step's `power_gun` failed to switch any gun online so the daemon retries without waiting [`RECHECK`].
    fn note_step_on_failed(&self) {
        self.state().retry_on_in_daemon = true;
    }

    /// Forgets what was done with the guns of a ship that the pilot has left.
    pub(crate) fn forget(&self) {
        *self.state() = GunState::default();
    }

    /// When a gun was last switched here, and whether on.
    pub(crate) fn switched(&self) -> Option<(Instant, bool)> {
        self.state().switched
    }
}

/// An order to switch guns on or off, and why.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GunSwitch {
    pub module_ids: Vec<Value>,
    pub online: bool,
    pub why: String,
}

/// What the ship does that its guns are for.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Duty {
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
fn feral(snap: &SafetySnapshot, options: &RunOptions) -> Option<String> {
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
fn fightable_player(snap: &SafetySnapshot, options: &RunOptions, skip_pilot: Option<u64>) -> Option<String> {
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
pub(crate) async fn gun_switch(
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
pub(crate) fn primary_weapon_kind_guns(modules: &Value) -> Option<(String, Vec<&Value>)> {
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
pub(crate) fn powerable_gun_count(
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
pub(crate) async fn arm_drill_weapons(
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
pub(crate) async fn power_gun(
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
            .is_some_and(|abilities| crate::exec::shield::is_up(&abilities))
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exec::ExecContext;
    use crate::exec::leap_game::{Changes, LeapGame};
    use crate::overlay::LocalOverlay;
    use std::sync::Arc;

    /// When the gun was online and offline after a step had waited for a minute with the gun off, while Raider was
    /// 22 km away from 10 s to 20 s on, and how the wait ended.
    async fn step_waits(rule: WhenAttacked) -> (f64, f64, bool) {
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        game.fit_railgun("fire_weapon");
        game.gun.as_mut().unwrap().online_s = f64::INFINITY;
        let visit: Changes = vec![
            (10.0, |game| game.players = vec![("Raider", [500_000.0, 0.0, 22_000.0], [0.0; 3])]),
            (20.0, |game| game.players.clear()),
        ];
        game.later = visit;
        let overlay = Arc::new(LocalOverlay { when_attacked: rule, ..LocalOverlay::default() });
        let options = RunOptions { overlay, signals: Some(Arc::clone(&game.signals)), ..RunOptions::default() };
        let mut ctx = ExecContext::new(game.hull_damage(), &options);
        let ended = ctx.watch(&mut game, &[], Duration::from_secs(60), "waiting").await;
        let gun = game.gun.as_ref().unwrap();
        (gun.online_s, gun.offline_s, ended.is_ok())
    }

    #[tokio::test(start_paused = true)]
    async fn a_step_switches_the_gun_on_while_a_player_could_attack_and_off_after_the_calm() {
        // Off 30 s after the last look that saw Raider, and 0.2 s later in the game.
        let (online_s, offline_s, is_over) = step_waits(WhenAttacked::Defend).await;
        assert!(is_over && (10.0..15.0).contains(&online_s) && (48.0..53.0).contains(&offline_s), "{online_s} {offline_s}");
        let (online_s, _, is_over) = step_waits(WhenAttacked::Leave).await;
        assert!(is_over && online_s.is_infinite(), "{online_s}");
    }

    async fn apply_switch(game: &mut LeapGame, options: &RunOptions, duty: Duty) -> Option<GunSwitch> {
        let snap = crate::safety::read_safety_snapshot(game, &options.limits).await.unwrap();
        let switch = gun_switch(game, &snap, options, Some(duty)).await?;
        for module_id in &switch.module_ids {
            game.call("set_module_online", json!({"module_id": module_id, "online": switch.online})).await.unwrap();
        }
        options.gun_power.note(&switch.module_ids, switch.online);
        Some(switch)
    }

    #[tokio::test(start_paused = true)]
    async fn a_player_or_drill_right_after_rest_or_calm_switches_guns_on_without_waiting_recheck() {
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        game.fit_railgun("fire_weapon");
        game.gun.as_mut().unwrap().online_s = 0.0;
        let overlay = Arc::new(LocalOverlay { when_attacked: WhenAttacked::Defend, ..LocalOverlay::default() });
        let options = RunOptions { overlay, signals: Some(Arc::clone(&game.signals)), ..RunOptions::default() };
        let resting = Duty { rests: true, ..Duty::default() };

        // 1. After REST switches the gun off, a player arriving 1 s later switches it back on at once.
        assert_eq!(apply_switch(&mut game, &options, resting).await, None);
        tokio::time::advance(REST).await;
        let off = apply_switch(&mut game, &options, resting).await.expect("rest switches gun off");
        assert!(!off.online);

        tokio::time::advance(Duration::from_secs(1)).await;
        game.players = vec![("Raider", [500_000.0, 0.0, 22_000.0], [0.0; 3])];
        let on = apply_switch(&mut game, &options, resting).await.expect("threat right after rest switches gun on");
        assert!(on.online);

        // Repeated Plan::On checks within RECHECK stay throttled.
        tokio::time::advance(Duration::from_secs(1)).await;
        assert_eq!(apply_switch(&mut game, &options, resting).await, None);

        // 2. After CALM switches the gun off, a player arriving 1 s later switches it back on at once.
        game.players.clear();
        tokio::time::advance(CALM).await;
        let off = apply_switch(&mut game, &options, resting).await.expect("calm switches gun off");
        assert!(!off.online);

        tokio::time::advance(Duration::from_secs(1)).await;
        game.players = vec![("Raider", [500_000.0, 0.0, 22_000.0], [0.0; 3])];
        let on = apply_switch(&mut game, &options, resting).await.expect("threat right after calm switches gun on");
        assert!(on.online);

        // 3. After REST switches the gun off again, a drill starting 1 s later switches it on at once.
        game.players.clear();
        tokio::time::advance(CALM).await;
        assert!(apply_switch(&mut game, &options, resting).await.is_some_and(|s| !s.online));
        tokio::time::advance(Duration::from_secs(1)).await;
        let on = apply_switch(&mut game, &options, Duty { drills: true, ..Duty::default() })
            .await
            .expect("drill right after calm switches gun on");
        assert!(on.online);
    }

    #[tokio::test(start_paused = true)]
    async fn both_railguns_toggle_automatically_for_feral_or_fightable_player_and_respect_powergrid() {
        use crate::duel::{DUEL_POLICY_SCHEMA, DuelPolicy};
        use crate::exec::gun_game::Gun;
        use crate::exec::leap_game::{RAILGUN_ID, SECOND_RAILGUN_ID};
        use crate::safety::SafetyLimits;

        // 1. Both Railguns start off at rest. A Frail Mycena in view (no lock, no shot) switches BOTH on by module_id,
        // even under when_attacked = Leave, and both go off again after CALM once it leaves. Peaceful Silphids stay off.
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        game.fit_railgun("fire_weapon");
        game.gun.as_mut().unwrap().online_s = f64::INFINITY;
        game.second_gun = Some(Gun { id: SECOND_RAILGUN_ID, online_s: f64::INFINITY, loaded: 20, ..Gun::default() });
        let options = RunOptions { signals: Some(Arc::clone(&game.signals)), ..RunOptions::default() };
        let resting = Duty { rests: true, ..Duty::default() };

        // Peaceful Silphid alone does not switch guns on.
        game.raiders = vec![("Silphid Drone", [500_000.0, 0.0, 20_000.0], [0.0; 3])];
        assert_eq!(apply_switch(&mut game, &options, resting).await, None);

        // Frail Mycena in view (no lock or shot) brings BOTH Railguns online by module_id.
        game.raiders = vec![("Frail Mycena", [500_000.0, 0.0, 35_000.0], [0.0; 3])];
        let on = apply_switch(&mut game, &options, resting).await.expect("feral in view arms both Railguns");
        assert!(on.online);
        assert_eq!(on.module_ids, vec![json!(RAILGUN_ID), json!(SECOND_RAILGUN_ID)]);
        assert!(on.why.contains("Frail Mycena"), "{}", on.why);

        // Once the feral is gone and CALM elapses, both go back offline by module_id.
        game.raiders.clear();
        tokio::time::advance(CALM).await;
        let off = apply_switch(&mut game, &options, resting).await.expect("calm turns both Railguns off");
        assert!(!off.online);
        assert_eq!(off.module_ids, vec![json!(RAILGUN_ID), json!(SECOND_RAILGUN_ID)]);

        // 2. Powergrid cap: with only 3.0 MW available, only one 2.61 MW Railgun comes on so the breaker does not trip.
        tokio::time::advance(Duration::from_secs(1)).await;
        game.generator_mw = 3.0;
        game.raiders = vec![("Frail Mycena", [500_000.0, 0.0, 35_000.0], [0.0; 3])];
        let partial = apply_switch(&mut game, &options, resting).await.expect("one gun fits in 3.0 MW");
        assert!(partial.online);
        assert_eq!(partial.module_ids, vec![json!(RAILGUN_ID)]);

        // 3. A distant fightable player (60 km, outside danger/nearby_players) arms both Railguns when duel_policy has
        // a passing opening for them, and disarms after CALM once gone.
        game.generator_mw = 20.0;
        game.raiders.clear();
        tokio::time::advance(CALM).await;
        let _ = apply_switch(&mut game, &options, resting).await;
        tokio::time::advance(Duration::from_secs(1)).await;
        let policy_json = json!({
            "schema": DUEL_POLICY_SCHEMA,
            "valid_until_utc": "unix:9999999999",
            "us_hull_hp": 2100.0,
            "gate": {"min_p10_win": 0.90, "max_p90_lose": 0.05},
            "strategies": {"rush": ["otherwise: keep 4 km, circle"]},
            "openings": {
                "RivalShip": {
                    "pilot": "TargetPilot",
                    "opens": [{"max_range_m": 100000.0, "ways": [{"way": "rush", "kills": [0.95, 0.96], "dies": [0.01, 0.02], "retreat_hp_frac": 0.5}]}]
                }
            },
            "default_unknown": {"range_policy": []},
            "pilots": {}
        })
        .to_string();
        let policy = Arc::new(DuelPolicy::from_json_str(&policy_json).unwrap());
        let opts_fight = RunOptions {
            limits: SafetyLimits { duel_policy: Some(policy), ..SafetyLimits::default() },
            signals: Some(Arc::clone(&game.signals)),
            ..RunOptions::default()
        };
        game.players = vec![("TargetPilot", [500_000.0, 0.0, 60_000.0], [0.0; 3])];
        game.called.push(("TargetPilot", "RivalShip"));
        let on_player = apply_switch(&mut game, &opts_fight, resting)
            .await
            .expect("fightable player at 60 km arms both Railguns");
        assert!(on_player.online);
        assert_eq!(on_player.module_ids, vec![json!(RAILGUN_ID), json!(SECOND_RAILGUN_ID)]);
        assert!(on_player.why.contains("could fight"), "{}", on_player.why);
    }

    #[tokio::test(start_paused = true)]
    async fn fightable_player_exclusions_defend_gate_and_duty_guards_behave_as_configured() {
        use crate::duel::{DUEL_POLICY_SCHEMA, DuelPolicy};
        use crate::group_fire::Stronger;
        use crate::safety::{NearbyShipSummary, SafetyLimits};

        let policy_json = json!({
            "schema": DUEL_POLICY_SCHEMA,
            "valid_until_utc": "unix:9999999999",
            "us_hull_hp": 2100.0,
            "gate": {"min_p10_win": 0.90, "max_p90_lose": 0.05},
            "strategies": {"rush": ["otherwise: keep 4 km, circle"]},
            "openings": {
                "RivalShip": {
                    "pilot": "TargetPilot",
                    "opens": [{"max_range_m": 100000.0, "ways": [{"way": "rush", "kills": [0.95, 0.96], "dies": [0.01, 0.02], "retreat_hp_frac": 0.5}]}]
                }
            },
            "default_unknown": {"range_policy": []},
            "pilots": {
                "DefendFoe": {
                    "win_p10": 0.95,
                    "lose_p90": 0.02,
                    "retreat_hp_frac": 0.4,
                    "range_policy": [
                        {"max_range_m": 40000.0, "action": "hold_fire", "lose_p90": 0.02, "leave_lose_p90": 0.15},
                        {"max_range_m": 100000.0, "action": "leave", "lose_p90": 0.50, "leave_lose_p90": 0.01}
                    ]
                }
            }
        })
        .to_string();
        let policy = Arc::new(DuelPolicy::from_json_str(&policy_json).unwrap());

        let mut snap_game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        let empty_snap_base = crate::safety::read_safety_snapshot(&mut snap_game, &SafetyLimits::default()).await.unwrap();
        let base_ship = NearbyShipSummary {
            ball_id: "b1".to_owned(),
            name: "TargetPilot".to_owned(),
            ship_name: "RivalShip".to_owned(),
            pilot_id: Some(777),
            type_name: "Ship".to_owned(),
            distance_m: 60_000.0,
            ..NearbyShipSummary::default()
        };
        let base_snap = SafetySnapshot {
            hull_hp: 2100.0,
            hull_damage: 0.0,
            all_players: vec![base_ship.clone()],
            ..empty_snap_base.clone()
        };
        let base_opts = |rule| RunOptions {
            overlay: Arc::new(LocalOverlay { when_attacked: rule, ..LocalOverlay::default() }),
            limits: SafetyLimits { duel_policy: Some(Arc::clone(&policy)), ..SafetyLimits::default() },
            ..RunOptions::default()
        };

        // 1. Baseline opening passes, but hull_frac <= retreat_hp_frac (0.5) refuses to arm.
        assert!(fightable_player(&base_snap, &base_opts(WhenAttacked::Leave), None).is_some());
        let damaged = SafetySnapshot { hull_damage: 1100.0, ..base_snap.clone() };
        assert!(fightable_player(&damaged, &base_opts(WhenAttacked::Leave), None).is_none());

        // 2. Exclusions: friend, empty_hull, never_attack, stronger, spar partner, avoid_pilots.
        let mut friend_snap = base_snap.clone();
        friend_snap.all_players[0].friend = true;
        assert!(fightable_player(&friend_snap, &base_opts(WhenAttacked::Fight), None).is_none());

        let mut empty_snap = base_snap.clone();
        empty_snap.all_players[0].empty_hull = true;
        assert!(fightable_player(&empty_snap, &base_opts(WhenAttacked::Fight), None).is_none());

        let mut never_opts = base_opts(WhenAttacked::Fight);
        never_opts.overlay = Arc::new(LocalOverlay {
            when_attacked: WhenAttacked::Fight,
            never_attack: Some(vec![777]),
            ..LocalOverlay::default()
        });
        assert!(fightable_player(&base_snap, &never_opts, None).is_none());

        let mut stronger_snap = base_snap.clone();
        stronger_snap.stronger.push(Stronger {
            ball_id: "b1".to_owned(),
            name: "TargetPilot".to_owned(),
            distance_m: 60_000.0,
            loss: 0.5,
        });
        assert!(fightable_player(&stronger_snap, &base_opts(WhenAttacked::Fight), None).is_none());

        let mut partner_opts = base_opts(WhenAttacked::Fight);
        partner_opts.limits.spars_with = Some("b1".to_owned());
        assert!(fightable_player(&base_snap, &partner_opts, None).is_none());

        let mut avoid_opts = base_opts(WhenAttacked::Fight);
        avoid_opts.limits.avoid_pilots = vec!["targetpilot".to_owned()];
        assert!(fightable_player(&base_snap, &avoid_opts, None).is_none());

        // 3. WhenAttacked::Defend uses evaluate_duel_gate: passes at 30 km, fails at 80 km.
        let defend_ship = NearbyShipSummary {
            ball_id: "b2".to_owned(),
            name: "DefendFoe".to_owned(),
            ship_name: "OtherShip".to_owned(),
            pilot_id: Some(888),
            type_name: "Ship".to_owned(),
            distance_m: 30_000.0,
            ..NearbyShipSummary::default()
        };
        let near_defend = SafetySnapshot {
            hull_hp: 2100.0,
            all_players: vec![defend_ship.clone()],
            ..empty_snap_base.clone()
        };
        let far_defend = SafetySnapshot {
            hull_hp: 2100.0,
            all_players: vec![NearbyShipSummary { distance_m: 80_000.0, ..defend_ship }],
            ..empty_snap_base.clone()
        };
        assert!(fightable_player(&near_defend, &base_opts(WhenAttacked::Defend), None).is_some());
        assert!(fightable_player(&far_defend, &base_opts(WhenAttacked::Defend), None).is_none());

        // 4. duty.no_gun_on and duty.skip_pilot suppress feral and fightable_player arming.
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        game.fit_railgun("fire_weapon");
        game.gun.as_mut().unwrap().online_s = f64::INFINITY;
        game.raiders = vec![("Frail Mycena", [500_000.0, 0.0, 35_000.0], [0.0; 3])];
        let opts = RunOptions { signals: Some(Arc::clone(&game.signals)), ..RunOptions::default() };
        assert_eq!(apply_switch(&mut game, &opts, Duty { no_gun_on: true, ..Duty::default() }).await, None);

        // skip_pilot skips the targeted pilot in fightable_player.
        assert!(fightable_player(&base_snap, &base_opts(WhenAttacked::Leave), Some(777)).is_none());

        // 5. Out-of-reach targets (beyond weapon_reach_m, e.g. 589.9 km) do not arm guns under Fight or for ferals,
        // and guns previously armed go back off after CALM once the target moves out of reach.
        let mut far_player_snap = base_snap.clone();
        far_player_snap.all_players[0].distance_m = 589_900.0;
        assert!(fightable_player(&far_player_snap, &base_opts(WhenAttacked::Fight), None).is_none());
        let mut far_feral_snap = empty_snap_base.clone();
        far_feral_snap.npcs.push(NearbyShipSummary {
            ball_id: "npc-far".to_owned(),
            type_name: "Frail Mycena".to_owned(),
            npc: true,
            distance_m: 500_000.0,
            ..NearbyShipSummary::default()
        });
        assert!(feral(&far_feral_snap, &base_opts(WhenAttacked::Fight)).is_none());

        let mut reach_game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        reach_game.fit_railgun("fire_weapon");
        reach_game.gun.as_mut().unwrap().online_s = f64::INFINITY;
        let fight_opts = RunOptions {
            overlay: Arc::new(LocalOverlay { when_attacked: WhenAttacked::Fight, ..LocalOverlay::default() }),
            signals: Some(Arc::clone(&reach_game.signals)),
            ..RunOptions::default()
        };
        let resting = Duty { rests: true, ..Duty::default() };
        reach_game.players = vec![("TargetPilot", [500_000.0, 0.0, 40_000.0], [0.0; 3])];
        assert!(apply_switch(&mut reach_game, &fight_opts, resting).await.is_some_and(|s| s.online));
        // Target moves to 589.9 km (out of reach): after CALM, gun goes back off.
        reach_game.players = vec![("TargetPilot", [500_000.0, 0.0, 589_900.0], [0.0; 3])];
        tokio::time::advance(CALM).await;
        assert!(apply_switch(&mut reach_game, &fight_opts, resting).await.is_some_and(|s| !s.online));
    }

    #[tokio::test(start_paused = true)]
    async fn shielded_ship_disarms_immediately_suppresses_arming_and_rearms_when_lowered() {
        use crate::exec::gun_game::Gun;
        use crate::exec::leap_game::{RAILGUN_ID, SECOND_RAILGUN_ID};

        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        game.fit_railgun("fire_weapon");
        game.gun.as_mut().unwrap().online_s = 0.0;
        game.second_gun = Some(Gun { id: SECOND_RAILGUN_ID, online_s: 0.0, loaded: 20, ..Gun::default() });
        game.raiders = vec![("Frail Mycena", [500_000.0, 0.0, 35_000.0], [0.0; 3])];
        let overlay = Arc::new(LocalOverlay { when_attacked: WhenAttacked::Fight, ..LocalOverlay::default() });
        let options = RunOptions { overlay, signals: Some(Arc::clone(&game.signals)), ..RunOptions::default() };
        let shielded = Duty { rests: true, shielded: true, from_daemon: true, ..Duty::default() };

        // 1. Both online Railguns go off immediately (no 30 s wait) behind a raised shield, even with a feral in view.
        let off = apply_switch(&mut game, &options, shielded).await.expect("shielded ship disarms immediately");
        assert!(!off.online);
        assert_eq!(off.module_ids, vec![json!(RAILGUN_ID), json!(SECOND_RAILGUN_ID)]);
        assert_eq!(off.why, "the Displacement Shield is raised");

        // 2. After RECHECK, one list_modules confirms 0 online guns; subsequent shielded ticks skip list_modules until IDLE_RECHECK.
        tokio::time::advance(RECHECK).await;
        let before_confirm = game.calls.get("list_modules").copied().unwrap_or(0);
        assert_eq!(apply_switch(&mut game, &options, shielded).await, None);
        let after_confirm = game.calls.get("list_modules").copied().unwrap_or(0);
        assert_eq!(after_confirm, before_confirm + 1, "expected single confirmation list_modules");

        tokio::time::advance(IDLE_RECHECK - Duration::from_secs(5)).await;
        assert_eq!(apply_switch(&mut game, &options, shielded).await, None);
        assert_eq!(
            game.calls.get("list_modules").copied().unwrap_or(0),
            after_confirm,
            "confirmed-off shielded ticks must not poll list_modules before IDLE_RECHECK"
        );

        // 3. The moment the shield drops, both Railguns re-arm immediately without waiting RECHECK.
        tokio::time::advance(Duration::from_secs(1)).await;
        let unshielded = Duty { rests: true, shielded: false, from_daemon: true, ..Duty::default() };
        let on = apply_switch(&mut game, &options, unshielded).await.expect("unshielded ship re-arms at once");
        assert!(on.online);
        assert_eq!(on.module_ids, vec![json!(RAILGUN_ID), json!(SECOND_RAILGUN_ID)]);

        // 4. Shielded with a queued drill suppresses arming without immediately flapping, and still disarms after REST.
        tokio::time::advance(RECHECK).await;
        let shielded_drill = Duty { rests: true, drills: true, shielded: true, from_daemon: true, ..Duty::default() };
        assert_eq!(apply_switch(&mut game, &options, shielded_drill).await, None);
        tokio::time::advance(REST).await;
        let off_later = apply_switch(&mut game, &options, shielded_drill)
            .await
            .expect("held shield with queued drill still disarms after REST");
        assert!(!off_later.online);
        assert_eq!(off_later.why, "the Displacement Shield is raised");
    }

    #[tokio::test(start_paused = true)]
    async fn cloaked_ship_skips_gun_switches_until_uncloaked() {
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        game.fit_railgun("fire_weapon");
        game.gun.as_mut().unwrap().online_s = f64::INFINITY;
        game.raiders = vec![("Frail Mycena", [500_000.0, 0.0, 35_000.0], [0.0; 3])];
        let options = RunOptions { signals: Some(Arc::clone(&game.signals)), ..RunOptions::default() };

        // While cloaked, arming is skipped and no module RPC is issued.
        let cloaked = Duty { rests: true, cloaked: true, from_daemon: true, ..Duty::default() };
        assert_eq!(apply_switch(&mut game, &options, cloaked).await, None);
        assert_eq!(game.calls.get("set_module_online"), None);

        // Once uncloaked, arming runs immediately.
        let uncloaked = Duty { rests: true, cloaked: false, from_daemon: true, ..Duty::default() };
        let on = apply_switch(&mut game, &options, uncloaked).await.expect("uncloaked ship arms immediately");
        assert!(on.online);
    }

    #[tokio::test(start_paused = true)]
    async fn step_watch_disarms_preexisting_online_guns_after_rest_unless_drilling_and_daemon_retries_blocked_arm() {
        use crate::exec::gun_game::Gun;
        use crate::exec::leap_game::{RAILGUN_ID, SECOND_RAILGUN_ID};
        use crate::exec::gate::GuardedClient;

        // 1. Pre-existing online Railguns go off after REST (30 s) during a calm non-drill step watch.
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        game.fit_railgun("fire_weapon");
        game.gun.as_mut().unwrap().online_s = 0.0;
        game.second_gun = Some(Gun { id: SECOND_RAILGUN_ID, online_s: 0.0, loaded: 20, ..Gun::default() });
        let options = RunOptions { signals: Some(Arc::clone(&game.signals)), ..RunOptions::default() };
        let mut ctx = ExecContext::new(game.hull_damage(), &options);
        ctx.watch(&mut game, &[], Duration::from_secs(45), "transiting").await.unwrap();
        for gun in [&game.gun, &game.second_gun] {
            let offline_s = gun.as_ref().unwrap().offline_s;
            assert!((29.0..40.0).contains(&offline_s), "pre-existing gun did not go off after REST: {offline_s:.1} s");
        }

        // 2. With ctx.drills = true, guns stay online across a 45 s watch.
        let mut drill_game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        drill_game.fit_railgun("fire_weapon");
        drill_game.gun.as_mut().unwrap().online_s = 0.0;
        let drill_opts = RunOptions { signals: Some(Arc::clone(&drill_game.signals)), ..RunOptions::default() };
        let mut drill_ctx = ExecContext::new(drill_game.hull_damage(), &drill_opts);
        drill_ctx.drills = true;
        drill_ctx.watch(&mut drill_game, &[], Duration::from_secs(45), "drilling").await.unwrap();
        assert!(drill_game.gun.as_ref().unwrap().offline_s.is_infinite(), "drilling step must not disarm guns");

        // 3. If a non-ship-scoped step fails to switch guns on via GuardedClient, daemon watch_gun retries on the next tick.
        let mut scoped_game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        scoped_game.fit_railgun("fire_weapon");
        scoped_game.gun.as_mut().unwrap().online_s = f64::INFINITY;
        scoped_game.raiders = vec![("Frail Mycena", [500_000.0, 0.0, 35_000.0], [0.0; 3])];
        let scoped_opts = RunOptions {
            signals: Some(Arc::clone(&scoped_game.signals)),
            allowed_scopes: vec!["observe".into()],
            ..RunOptions::default()
        };
        let snap = crate::safety::read_safety_snapshot(&mut scoped_game, &scoped_opts.limits).await.unwrap();
        {
            let mut guarded = GuardedClient::new(&mut scoped_game, &scoped_opts, false);
            power_gun(&mut guarded, &snap, &scoped_opts, false).await;
        }
        assert!(scoped_game.gun.as_ref().unwrap().online_s.is_infinite(), "GuardedClient without ship must block online=true");
        tokio::time::advance(Duration::from_secs(1)).await;
        let daemon_duty = Duty { rests: true, from_daemon: true, ..Duty::default() };
        let on = apply_switch(&mut scoped_game, &scoped_opts, daemon_duty)
            .await
            .expect("daemon must bypass RECHECK after step arm was scope-blocked");
        assert!(on.online);
        assert_eq!(on.module_ids, vec![json!(RAILGUN_ID)]);
    }

    #[tokio::test(start_paused = true)]
    async fn arm_drill_weapons_brings_all_generator_safe_guns_online_and_tracks_them() {
        use crate::exec::gun_game::Gun;
        use crate::exec::leap_game::{RAILGUN_ID, SECOND_RAILGUN_ID};
        use crate::resolve::ResolvedModule;

        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        game.fit_railgun("fire_weapon");
        game.gun.as_mut().unwrap().online_s = f64::INFINITY;
        game.second_gun = Some(Gun { id: SECOND_RAILGUN_ID, online_s: f64::INFINITY, loaded: 20, ..Gun::default() });
        let options = RunOptions { signals: Some(Arc::clone(&game.signals)), ..RunOptions::default() };
        let wanted = vec![
            ResolvedModule { module_id: json!(RAILGUN_ID), type_name: "Railgun".into(), group_name: "Railgun".into(), online: false },
            ResolvedModule { module_id: json!(SECOND_RAILGUN_ID), type_name: "Railgun".into(), group_name: "Railgun".into(), online: false },
        ];

        // With 3.0 MW generator, only 1 Railgun comes on.
        game.generator_mw = 3.0;
        let partial = arm_drill_weapons(&mut game, &wanted, &options, "pilot drill passed checks").await;
        assert_eq!(partial, vec![json!(RAILGUN_ID)]);

        // With 20.0 MW generator, the remaining Railgun comes on too and both are tracked in gun_power.
        game.generator_mw = 20.0;
        let second = arm_drill_weapons(&mut game, &wanted[1..], &options, "pilot drill passed checks").await;
        assert_eq!(second, vec![json!(SECOND_RAILGUN_ID)]);
        assert_eq!(options.gun_power.state().switched_on, vec![json!(RAILGUN_ID), json!(SECOND_RAILGUN_ID)]);
    }

    #[tokio::test(start_paused = true)]
    async fn offline_after_and_step_behind_shield_keep_rearm_immediate_and_never_arm_shielded() {
        use crate::exec::leap_game::{RAILGUN_ID, Shield};

        // 1. After a drill armed guns (setting checked.was_on = true) and offline_after switched them off via
        //    gun_power.note(..., false), a threat 1 s later re-arms immediately without waiting RECHECK (10 s).
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        game.fit_railgun("fire_weapon");
        game.gun.as_mut().unwrap().online_s = f64::INFINITY;
        let overlay = Arc::new(LocalOverlay { when_attacked: WhenAttacked::Fight, ..LocalOverlay::default() });
        let options = RunOptions { overlay, signals: Some(Arc::clone(&game.signals)), ..RunOptions::default() };

        let drilling = Duty { rests: true, drills: true, from_daemon: true, ..Duty::default() };
        let on = apply_switch(&mut game, &options, drilling).await.expect("drill arms gun");
        assert!(on.online);
        // Simulate offline_after at the end of the drill 1 s later.
        tokio::time::advance(Duration::from_secs(1)).await;
        game.call("set_module_online", json!({"module_id": RAILGUN_ID, "online": false})).await.unwrap();
        options.gun_power.note(&[json!(RAILGUN_ID)], false);

        // 1 s after offline_after, a Raider arrives: must re-arm at once (not wait 8 s for RECHECK).
        tokio::time::advance(Duration::from_secs(1)).await;
        game.players = vec![("Raider", [500_000.0, 0.0, 22_000.0], [0.0; 3])];
        let resting = Duty { rests: true, from_daemon: true, ..Duty::default() };
        let rearmed = apply_switch(&mut game, &options, resting)
            .await
            .expect("threat right after offline_after must re-arm immediately");
        assert!(rearmed.online);
        assert_eq!(rearmed.module_ids, vec![json!(RAILGUN_ID)]);

        // 2. power_gun behind a raised Displacement Shield (snap.cannot_move() == true) does NOT arm weapons
        //    when a feral is in view, and disarms an already-online weapon immediately.
        let mut shielded_game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        shielded_game.fit_railgun("fire_weapon");
        shielded_game.gun.as_mut().unwrap().online_s = f64::INFINITY;
        shielded_game.shield = Some(Shield::up());
        shielded_game.raiders = vec![("Frail Mycena", [500_000.0, 0.0, 35_000.0], [0.0; 3])];
        let shielded_opts = RunOptions { signals: Some(Arc::clone(&shielded_game.signals)), ..RunOptions::default() };
        let snap = crate::safety::read_safety_snapshot(&mut shielded_game, &shielded_opts.limits).await.unwrap();
        assert!(snap.cannot_move(), "shielded ship must report cannot_move");
        power_gun(&mut shielded_game, &snap, &shielded_opts, false).await;
        assert!(
            shielded_game.gun.as_ref().unwrap().online_s.is_infinite(),
            "power_gun must not arm weapons behind a raised Displacement Shield"
        );

        let mut shielded_on = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        shielded_on.fit_railgun("fire_weapon");
        shielded_on.gun.as_mut().unwrap().online_s = 0.0;
        shielded_on.shield = Some(Shield::up());
        shielded_on.raiders = vec![("Frail Mycena", [500_000.0, 0.0, 35_000.0], [0.0; 3])];
        let shielded_on_opts = RunOptions { signals: Some(Arc::clone(&shielded_on.signals)), ..RunOptions::default() };
        let snap_on = crate::safety::read_safety_snapshot(&mut shielded_on, &shielded_on_opts.limits).await.unwrap();
        power_gun(&mut shielded_on, &snap_on, &shielded_on_opts, false).await;
        assert!(
            shielded_on.gun.as_ref().unwrap().offline_s.is_finite(),
            "power_gun must disarm online weapons behind a raised Displacement Shield"
        );
    }
}

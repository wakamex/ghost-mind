//! Switches the gun on while a player could attack the ship, so that it can fight back as `when_attacked` in the overlay
//! says, and off again once none could for a while. A pilot may keep the gun off for its power: a Railgun draws 2.61 MW,
//! and the game takes a second or two from the order until it is online.
//!
//! The gun comes on only when it holds charges and the generator can feed it as well as everything else that is online,
//! because a module that draws more than the generator has left trips the main breaker, and then the Leap is down too. It
//! goes off only after it was switched on here, so a gun that the pilot or a mission has switched on stays on.

use crate::duel::WhenAttacked;
use crate::runner::RunOptions;
use crate::safety::SafetySnapshot;
use ghost_world::wire::longest_weapon;
use gmind_client::GhostClient;
use serde_json::{Value, json};
use std::sync::{Mutex, PoisonError};
use std::time::Duration;
use tokio::time::Instant;

/// How long no player may have been able to attack the ship before the gun goes off again. A player at the edge of reach
/// comes and goes from one look to the next, and every switch keeps the gun from firing for a second or two.
const CALM: Duration = Duration::from_secs(30);
/// How long after a look at the gun, or an order to it, the next one may come.
const RECHECK: Duration = Duration::from_secs(10);

/// What the ship has done with its gun for a fight that may come. The runs of one daemon share it.
#[derive(Debug, Default)]
pub struct GunPower {
    state: Mutex<GunState>,
}

#[derive(Debug, Default)]
struct GunState {
    /// When the gun was switched on here, and which module it is, until it is switched off again.
    switched_on: Option<(Instant, Value)>,
    /// When a player could last attack the ship.
    threat: Option<Instant>,
    /// When the gun was last looked at for that, or switched off.
    checked: Option<Instant>,
}

impl GunPower {
    fn state(&self) -> std::sync::MutexGuard<'_, GunState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Notes that the game has taken an order to switch the gun `module_id` on or off.
    pub(crate) fn note(&self, module_id: &Value, online: bool) {
        self.state().switched_on = online.then(|| (Instant::now(), module_id.clone()));
    }

    /// Forgets what was done with the gun of a ship that the pilot has left.
    pub(crate) fn forget(&self) {
        *self.state() = GunState::default();
    }

    /// When the gun was switched on here, while it is meant to be on still.
    pub(crate) fn switched_on(&self) -> Option<Instant> {
        self.state().switched_on.as_ref().map(|(at, _)| *at)
    }
}

/// An order to switch the gun on or off, and why.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GunSwitch {
    pub module_id: Value,
    pub online: bool,
    pub why: String,
}

/// The nearest player who could attack the ship now, with the distance: one who locks or attacks it, or else one who could
/// hit it before it got away, or where distances decide, one within the clearance.
fn threat(snap: &SafetySnapshot) -> Option<(&str, f64)> {
    let aggressor = snap.aggressors.iter().find(|ship| !ship.npc).map(|ship| (ship.name.as_str(), ship.distance_m));
    let comes = || match &snap.danger {
        Some(danger) => danger.attackers.first().map(|player| (player.name.as_str(), player.distance_m)),
        None => snap.nearby_players.first().map(|ship| (ship.name.as_str(), ship.distance_m)),
    };
    aggressor.or_else(comes)
}

/// The switch that the gun needs now: on while a player could attack the ship and the overlay says to fight back, if it
/// is loaded and the generator can feed it, and off once no player could for [`CALM`], if it was switched on here. `None`
/// when it needs none, or cannot be switched on. It looks at the gun, or switches it off, once every [`RECHECK`] at
/// most.
pub(crate) async fn gun_switch(
    client: &mut impl GhostClient,
    snap: &SafetySnapshot,
    options: &RunOptions,
) -> Option<GunSwitch> {
    let now = Instant::now();
    let who = threat(snap).filter(|_| options.overlay.when_attacked != WhenAttacked::Leave);
    {
        let mut state = options.gun_power.state();
        if who.is_some() {
            state.threat = Some(now);
        }
        if state.checked.is_some_and(|at| now - at < RECHECK) {
            return None;
        }
        if who.is_none() {
            let is_calm = state.threat.is_none_or(|at| now - at >= CALM);
            let module_id = state.switched_on.as_ref().filter(|_| is_calm)?.1.clone();
            state.checked = Some(now);
            return Some(GunSwitch { module_id, online: false, why: "no player could attack the ship".into() });
        }
        state.checked = Some(now);
    }
    let (name, distance_m) = who?;
    let asks = [("list_modules", json!({})), ("get_vitals", json!({}))];
    let mut replies = client.call_batch(&asks).await.ok()?.into_iter();
    let (modules, vitals) = (replies.next()?.ok()?, replies.next()?.ok()?);
    let gun = longest_weapon(&modules)?;
    if gun["online"] == true {
        return None;
    }
    let online = modules["modules"].as_array().into_iter().flatten().filter(|module| module["online"] == true);
    let draws = online.filter_map(|module| module["power_draw"].as_f64()).fold(0.0, |sum, draw| sum + draw);
    let used = vitals["power_load"].as_f64().map_or(draws, |load| load.max(draws));
    let is_loaded = gun["charge"]["quantity"].as_f64().is_some_and(|charges| charges > 0.0);
    let held = match (gun["power_draw"].as_f64(), vitals["power_output"].as_f64()) {
        _ if !is_loaded => Some("it holds no charges".to_owned()),
        (Some(needs), Some(output)) if used + needs <= output => None,
        (Some(needs), Some(output)) => {
            Some(format!("it needs {needs:.2} MW, and {used:.2} of the generator's {output:.2} MW are in use"))
        }
        _ => Some("the game does not tell what it needs and what the generator gives".to_owned()),
    };
    let why = format!("\"{name}\" {:.1} km away could attack the ship", distance_m / 1_000.0);
    if let Some(held) = held {
        let payload = json!({"module_id": gun["module_id"], "reason": format!("{why}, but the gun stays off: {held}")});
        client.log_change("gun_stays_off", &held, payload);
        return None;
    }
    Some(GunSwitch { module_id: gun["module_id"].clone(), online: true, why })
}

/// Switches the gun as [`gun_switch`] says, for a step that has the ship.
pub(crate) async fn power_gun(client: &mut impl GhostClient, snap: &SafetySnapshot, options: &RunOptions) {
    let Some(switch) = gun_switch(client, snap, options).await else { return };
    let order = json!({"module_id": switch.module_id, "online": switch.online});
    if client.call("set_module_online", order).await.is_ok() {
        options.gun_power.note(&switch.module_id, switch.online);
        options.log_decision("gun_power", json!({"online": switch.online, "reason": switch.why}));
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
}

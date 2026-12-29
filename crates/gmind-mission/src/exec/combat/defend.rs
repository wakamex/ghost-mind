use super::*;
use std::collections::HashMap;

/// Why the weapon `module_id` cannot fire now, in the words of `list_abilities`. `None` when it can.
pub(super) async fn held_up(client: &mut impl GhostClient, module_id: &Value) -> Option<String> {
    let abilities = client.call("list_abilities", json!({})).await.unwrap_or_default();
    why_held_up(&abilities, module_id)
}

/// Why the weapon `module_id` cannot fire, by what `list_abilities` told.
pub(super) fn why_held_up(abilities: &Value, module_id: &Value) -> Option<String> {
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

pub(super) async fn charges(client: &mut impl GhostClient, module_id: &Value) -> Option<Value> {
    client.call("list_charges", json!({"module_id": module_id})).await.ok()
}

/// Orders the weapon `module_id` loaded from the hold, which puts back in cargo whatever the weapon holds.
/// Whether the game took the order, or `None` when the weapon is empty and nothing in the hold fits.
pub(super) async fn load(client: &mut impl GhostClient, module_id: &Value) -> Option<bool> {
    let Some(charges) = charges(client, module_id).await else {
        return Some(false);
    };
    let spare = &charges["available"][0]["type_id"];
    if spare.is_null() {
        return (!charges["loaded"].is_null()).then_some(false);
    }
    Some(client.call("load_charge", json!({"module_id": module_id, "type_id": spare})).await.is_ok())
}
/// Charges in the weapon and in the hold.
pub(super) fn count(charges: &Value) -> f64 {
    let stacks = charges["available"].as_array().into_iter().flatten().chain([&charges["loaded"]]);
    stacks.map(|stack| stack["quantity"].as_f64().unwrap_or(0.0)).sum()
}

/// The latest messages of the game, oldest first.
pub(super) async fn messages(client: &mut impl GhostClient) -> Option<Vec<Value>> {
    let told = client.call("list_game_messages", json!({"limit": 50})).await.ok()?;
    told["messages"].as_array().cloned()
}

/// All unclaimed messages of the ship's own fire since `after`, in chronological order, fetched with one
/// `list_game_messages` call. Used by continuous held-beam drills so multiple beam hits per tick do not
/// re-poll `list_game_messages` per hit.
pub(super) async fn all_told_after(client: &mut impl GhostClient, after: Option<f64>, claimed: &mut Vec<f64>) -> Vec<Value> {
    let Some(after) = after else {
        return Vec::new();
    };
    let Some(told) = messages(client).await else {
        return Vec::new();
    };
    let mut seen_at: Vec<(f64, usize)> = Vec::new();
    let mut out = Vec::new();
    for message in &told {
        let Some(at) = message["time"].as_f64().filter(|&at| at > after) else {
            continue;
        };
        let Some(dealt) = parse_combat_game_message(message).filter(|told| told["direction"] == "dealt") else {
            continue;
        };
        let count = match seen_at.iter_mut().find(|(t, _)| *t == at) {
            Some((_, n)) => {
                *n += 1;
                *n - 1
            }
            None => {
                seen_at.push((at, 1));
                0
            }
        };
        let already = claimed.iter().filter(|&&t| t == at).count();
        if count >= already {
            claimed.push(at);
            out.push(dealt);
        }
    }
    out
}

/// What the game has told of the ship's own fire since `after`: the first message of a hit that no other shot took, by
/// the times of those in `claimed`, which then holds this one too. Multiple hits sharing the same server message timestamp
/// are claimed in order. The game tells of a hit and of no miss, so a slug that missed may take the message of a later
/// slug's hit, which leaves the totals right.
pub(super) async fn told_after(client: &mut impl GhostClient, after: Option<f64>, claimed: &mut Vec<f64>) -> Option<Value> {
    let after = after?;
    let told = messages(client).await?;
    let mut seen_at: Vec<(f64, usize)> = Vec::new();
    for message in &told {
        let Some(at) = message["time"].as_f64().filter(|&at| at > after) else {
            continue;
        };
        let Some(dealt) = parse_combat_game_message(message).filter(|told| told["direction"] == "dealt") else {
            continue;
        };
        let count = match seen_at.iter_mut().find(|(t, _)| *t == at) {
            Some((_, n)) => {
                *n += 1;
                *n - 1
            }
            None => {
                seen_at.push((at, 1));
                0
            }
        };
        let already = claimed.iter().filter(|&&t| t == at).count();
        if count >= already {
            claimed.push(at);
            return Some(dealt);
        }
    }
    None
}
/// Where fight-back has seen the ship it shoots at, kept from one look of the daemon to the next, and the guns that
/// load on its order.
#[derive(Debug, Default)]
pub struct FightTrack {
    pub(super) track: Mutex<Track>,
    pub(super) friends: Mutex<FriendTracks>,
    pub(super) loading: Mutex<Vec<Value>>,
    /// The ship that fight-back last shot at or watched, and when.
    pub(super) watched: Mutex<Option<(Value, Instant)>>,
    /// The moves by which fight-back's last tick asked to fly, until the daemon takes them.
    pub(super) moves: Mutex<Option<FightMoves>>,
    /// The guns that fight-back fires, each with when it last gave the order to fire.
    pub(super) guns: Mutex<Vec<(Value, Option<Instant>)>>,
    /// How many slugs fight-back fired, and the record of each that is on its way, with when it gets to the target.
    pub(super) slugs: Mutex<(u64, Vec<(Instant, Value)>)>,
    /// The players' ships within a slug's reach at fight-back's last look before a slug, at one of which every second look
    /// between the daemon's ticks looks as well, each in turn, with how many such looks there were, and the looks at each.
    pub(super) players: Mutex<(Vec<Value>, usize)>,
    pub(super) passers: Mutex<Passers>,
    /// Targets that fight-back has already fired a slug at recently (within 60 s), so the fresh
    /// shield check runs right before the first slug of each fight.
    pub(super) fired_targets: Mutex<HashMap<String, Instant>>,
    /// Target ball_id for which `fight_shield_hold` was already logged while holding fire.
    pub(super) shield_hold_logged: Mutex<Option<String>>,
}

/// How the ship moves while it fights a pilot by the strategy that the duel policy gives for them: its lines, and how far
/// the guns reach, which is `my reach` to them.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct FightMoves {
    /// The name that the policy gives the strategy.
    pub name: Option<String>,
    pub lines: Vec<String>,
    pub reach_m: f64,
}

impl FightTrack {
    /// The ship that fight-back has shot at or watched within the last [`FIGHT_WATCHED`].
    pub(crate) fn watched(&self) -> Option<Value> {
        let watched = self.watched.lock().expect("nothing panics while holding it");
        watched.as_ref().filter(|(_, at)| at.elapsed() < FIGHT_WATCHED).map(|(ball_id, _)| ball_id.clone())
    }

    /// When fight-back's next look at the ship it watches is due: [`EYES_EVERY`] after the newest look at it, or
    /// [`helm::LOOK`] where a helm `steers` by the looks, so that the looks keep their pace however often the daemon's
    /// waits between its ticks end early. `None` while it watches none.
    pub(crate) fn next_look(&self, steers: bool) -> Option<Instant> {
        self.watched()?;
        let every = if steers { helm::LOOK } else { EYES_EVERY };
        let track = self.track.lock().expect("nothing panics while holding it");
        Some(track.seen.last().map_or_else(Instant::now, |newest| newest.asked + every))
    }

    /// Updates which ships are friends from the daemon's `SafetySnapshot::friends` (already filtered by `Friends::is_friend`).
    pub(crate) fn watch_friends(&self, listed: &[NearbyShipSummary]) {
        self.friends.lock().expect("nothing panics while holding it").set_summaries(listed, Instant::now());
    }

    /// Looks at the ship that fight-back watches on `link`, a connection of its own, so that its course comes from more
    /// looks than the daemon's one each tick. Where a helm steers by the looks, `with_nose`, it also asks where the nose
    /// points, and returns the ship looked at, what the look tells the helm, and how the ship moves by its course.
    pub(crate) async fn look(&self, link: &mut impl GhostClient, with_nose: bool) -> Option<(Value, helm::Look, Vec3, Option<f64>)> {
        let ball_id = self.watched()?;
        let asked = Instant::now();
        let others = {
            let mut players = self.players.lock().expect("nothing panics while holding it");
            players.1 += 1;
            let mut friends = self.friends.lock().expect("nothing panics while holding it");
            pick_look_others(&players.0, players.1 - 1, with_nose, &mut friends, asked)
        };
        let ([state, way, input], found) = Track::ask_more(link, &ball_id, with_nose, &others).await;
        self.friends.lock().expect("nothing panics while holding it").saw_all(&others, asked, state.as_ref(), &found);
        self.passers.lock().expect("nothing panics while holding it").saw_all(&others, asked, state.as_ref(), &found);
        // Only what can be read: fire-back's own look tells when the target cannot be.
        let (state, way) = state.zip(way)?;
        let friends = match with_nose {
            true => self.friends.lock().expect("nothing panics while holding it").at(asked),
            false => Vec::new(),
        };
        let look = input.as_ref().and_then(|input| helm::Look::read(asked, &state, &way, input, friends));
        let mut track = self.track.lock().expect("nothing panics while holding it");
        let sight = track.saw(&ball_id, asked, Some(&state), Some(&way), input.as_ref());
        let velocity = sight.as_ref().and_then(|sight| sight.target_velocity()).unwrap_or([0.0; 3]);
        let speed_mps = sight.as_ref().and_then(|sight| sight.target_speed_mps());
        Some((ball_id, look?, velocity, speed_mps))
    }

    /// Looks at the ship `target` right before an order to fire, and in the same tick at each of the players' ships
    /// `players`, at which the looks between the daemon's ticks look from then on as well. No sight where the look cannot
    /// be read, or the looks do not tell the target's course.
    pub(super) async fn sight_with(&self, client: &mut impl GhostClient, target: &str, players: &[Value]) -> Option<Sight> {
        let (ball_id, asked) = (json!(target), Instant::now());
        let with_nose = self
            .track
            .lock()
            .expect("nothing panics while holding it")
            .seen
            .last()
            .is_some_and(|seen| norm(seen.ship_velocity) > 1.0);
        let ([state, way, input], found) = Track::ask_with(client, &ball_id, with_nose, players).await;
        self.friends.lock().expect("nothing panics while holding it").saw_all(players, asked, state.as_ref(), &found);
        self.players.lock().expect("nothing panics while holding it").0 = players.to_vec();
        let mut passers = self.passers.lock().expect("nothing panics while holding it");
        passers.keep(players);
        passers.saw_all(players, asked, state.as_ref(), &found);
        drop(passers);
        let mut track = self.track.lock().expect("nothing panics while holding it");
        track.saw(&ball_id, asked, state.as_ref(), way.as_ref(), input.as_ref()).filter(|_| track.knows_course())
    }

    /// Keeps the slug that fight-back fired now at `target`, which gets there in `lead_s`, with whether a Leap drove the
    /// target as it left and how fast it went, and gives its number.
    pub(super) fn fired(&self, target: &str, lead_s: f64, leap: Option<(bool, f64)>) -> u64 {
        let mut slugs = self.slugs.lock().expect("nothing panics while holding it");
        slugs.0 += 1;
        let record = json!({
            "slug": slugs.0,
            "target_ball_id": target,
            "lead_s": lead_s,
            "arrives_ms": now_ms() + (lead_s * 1_000.0) as u64,
            "leaping_at_launch": leap.map(|(leaps, _)| leaps),
            "mps_at_launch": leap.map(|(_, mps)| mps),
        });
        slugs.1.push((Instant::now() + Duration::from_secs_f64(lead_s), record));
        slugs.0
    }

    /// The `fight_slug` records of the slugs that got to their target by the newest look, each with whether a Leap drove
    /// the target then and how fast it went, and how long after the slug that look came. A slug whose target the looks no
    /// longer follow comes without them, once the game would have told what it did.
    pub(crate) fn arrived(&self) -> Vec<Value> {
        let track = self.track.lock().expect("nothing panics while holding it");
        let (newest, watched, leap) = (track.seen.last().map(|seen| seen.asked), ball_id_text(&track.ball_id), track.target_leaps());
        let mut slugs = self.slugs.lock().expect("nothing panics while holding it");
        let mut arrived = Vec::new();
        slugs.1.retain_mut(|(arrives, record)| {
            let seen = newest.filter(|seen| seen >= arrives && watched.as_deref() == record["target_ball_id"].as_str());
            if let Some(seen) = seen {
                record["leaping_at_arrival"] = json!(leap.map(|(leaps, _)| leaps));
                record["mps_at_arrival"] = json!(leap.map(|(_, mps)| mps));
                record["seen_after_s"] = json!((seen - *arrives).as_secs_f64());
            } else if arrives.elapsed().as_secs_f64() <= TOLD_WITHIN_S {
                return true;
            }
            arrived.push(record.take());
            false
        });
        arrived
    }

    /// The moves that fight-back asked for since the daemon last took them, at the ship that it shoots at.
    pub(crate) fn take_moves(&self) -> Option<(Value, FightMoves)> {
        let moves = self.moves.lock().expect("nothing panics while holding it").take()?;
        Some((self.watched()?, moves))
    }

    /// Whether no Leap may be on, by what the guns did: right after an order to fire, as its slug may not have left yet,
    /// and from `before` the tick at `tick` on, when a gun may be ready to fire then.
    pub(crate) fn holds_leaps(&self, tick: Instant, before: Duration) -> bool {
        let guns = self.guns.lock().expect("nothing panics while holding it");
        let loading = self.loading.lock().expect("nothing panics while holding it");
        let leaves_within = Duration::from_secs_f64(LAUNCH_S) + LEAVES_WITHIN;
        let fires_now = guns.iter().any(|(_, fired)| fired.is_some_and(|fired| fired.elapsed() < leaves_within));
        let ready = |(gun, fired): &(Value, Option<Instant>)| !loading.contains(gun) && fired.is_none_or(|at| tick >= at + CYCLES_FROM);
        fires_now || Instant::now() + before >= tick && guns.iter().any(ready)
    }
}

/// One look of fight-back at the ship `target`, with the gun `module_id` that the pilot aims and every other gun of its
/// name that is online, so that each fires at its own pace. Each that can fire, once the course of the target is known,
/// fires with a lead, unless another player's ship is near the way of its slug or something stands in it, and only while
/// the capacitor that the daemon read at this tick, `capacitor_mj`, holds its slug and after it the Leap away, so that
/// two at once take 100 MJ. It loads an empty gun from the hold, and fails when none can fire for good, unpowered or
/// with nothing left to fire, which ends the fight.
pub(crate) async fn shoot_back(
    client: &mut impl GhostClient,
    module_id: &Value,
    target: &str,
    moves: Option<FightMoves>,
    mut capacitor_mj: f64,
    options: &RunOptions,
) -> Result<Value> {
    let kept = || options.fight_track.track.lock().expect("nothing panics while holding it");
    *options.fight_track.watched.lock().expect("nothing panics while holding it") = Some((json!(target), Instant::now()));
    let moves_on = moves.is_some();
    *options.fight_track.moves.lock().expect("nothing panics while holding it") = moves;
    let asked = Instant::now();
    let [state, way] = Track::ask(client, &json!(target)).await;
    let (mut sight, checks, need_tau) = {
        let mut track = kept();
        let sight = track.saw(&json!(target), asked, state.as_ref(), way.as_ref(), None).filter(|_| track.knows_course());
        let checks = std::mem::take(&mut track.checks);
        let moving = track.seen.last().is_some_and(|s| norm(s.ship_velocity) > 1.0);
        let need_tau = track.coast_tau_s.is_none() && (moving || moves_on);
        (sight, checks, need_tau)
    };
    if need_tau {
        let tau_s = coast_tau_s(client).await;
        kept().coast_tau_s = Some(tau_s);
        if let Some(sight) = sight.as_mut() {
            sight.coast_tau_s = tau_s;
        }
    }
    for off_m in checks {
        options.log_decision("fight_track", json!({"target_ball_id": target, "ahead_s": AHEAD_S, "off_m": off_m}));
    }
    let abilities = client.call("list_abilities", json!({})).await.unwrap_or_default();
    let modules = abilities["modules"].as_array().map_or(&[][..], Vec::as_slice);
    let name = modules.iter().find(|module| module["module_id"] == *module_id).map(|module| &module["name"]);
    let others = modules.iter().filter(|module| module["module_id"] != *module_id && module["online"] == true);
    let others = others.filter(|module| name.is_some_and(|name| module["name"] == *name)).map(|module| &module["module_id"]);
    let (mut guns, mut failed) = (Vec::new(), None);
    let ids: Vec<Value> = std::iter::once(module_id).chain(others).cloned().collect();
    // The helm of a fight by moves lets go of its Leaps for a gun that may fire, and no slug leaves during one.
    let leaping = moves_on && sight.as_ref().is_some_and(|sight| sight.leaping);
    // A gun reads ready until the game starts the cycle of an order, and a look that comes early may find it so.
    let ordered = options.fight_track.guns.lock().expect("nothing panics while holding it").clone();
    let cycles = |gun: &Value| ordered.iter().any(|(id, at)| id == gun && at.is_some_and(|at| at.elapsed() < CYCLES_FROM));
    let mut checked_ships: Option<Value> = None;
    let mut checked_blocker: Option<Option<String>> = None;
    for gun in &ids {
        let why = if leaping {
            Some("leaping".to_owned())
        } else if cycles(gun) {
            Some("cooldown".to_owned())
        } else {
            // A slug takes 30 MJ, and after the last one the capacitor still has to hold the Leap that gets the ship away.
            let short = capacitor_mj < SHOT_MIN_CAP_MJ;
            why_held_up(&abilities, gun).or_else(|| short.then(|| "capacitor".to_owned()))
        };
        if matches!(why.as_deref(), None | Some("empty")) && checked_ships.is_none() {
            let mut ships = client.call("list_ships", json!({})).await?;
            let listed = ships["ships"].as_array().map_or(&[][..], Vec::as_slice);
            let already_fired = {
                let mut map = options.fight_track.fired_targets.lock().expect("nothing panics while holding it");
                map.retain(|_, at| at.elapsed() < Duration::from_secs(60));
                map.contains_key(target)
            };
            let target_is_npc = listed
                .iter()
                .find(|s| ball_id_text(&s["ball_id"]).as_deref() == Some(target))
                .is_some_and(|s| s["npc"] == true);
            if !target_is_npc && client.kept().is_some() {
                know_tribe_now(client, options.limits.self_character_id)
                    .await
                    .context("could not list tribe members before firing")?;
            }
            let all_never = options.overlay.all_never_attack_ids();
            let never_slice = (!all_never.is_empty()).then_some(all_never.as_slice());
            let tribe_members = cached_tribe_members(client);
            if let Some(why) = fire_back_refusal(listed, target, never_slice, tribe_members.as_ref()) {
                bail!("{why}");
            }
            recall(client, &mut ships);
            let listed = ships["ships"].as_array().map_or(&[][..], Vec::as_slice);
            if !already_fired
                && let Some(feed) = &options.limits.shield_feed
                && let Some(ship) = listed.iter().find(|s| ball_id_text(&s["ball_id"]).as_deref() == Some(target))
                && let Some(pid) = character_id(&ship["pilot_id"])
            {
                let ship_name = ship["name"].as_str().unwrap_or("");
                let reading = feed.lookup_fresh(pid, ship_name, now_ms());
                if reading.state.is_raised() {
                    let mut logged = options.fight_track.shield_hold_logged.lock().expect("nothing panics while holding it");
                    if logged.as_deref() != Some(target) {
                        *logged = Some(target.to_owned());
                        let who = ship["pilot_name"].as_str().filter(|s| !s.is_empty()).unwrap_or("target");
                        let summary = reading.summary();
                        options.log_decision(
                            "fight_shield_hold",
                            json!({
                                "target_ball_id": target,
                                "pilot": pid,
                                "pilot_name": who,
                                "ship": ship_name,
                                "target_shield": reading,
                            }),
                        );
                        options.say(&format!(
                            "fight-back holding fire on {who} ({ship_name}): shield {summary}"
                        ));
                    }
                    return Ok(json!({
                        "fired": false,
                        "guns": [],
                        "why": "target_shield_raised",
                        "target_shield": reading,
                    }));
                }
            }
            checked_ships = Some(ships);
        }
        let mut fire_ctx = FireBackContext {
            target,
            moves_on,
            sight: sight.as_ref(),
            ships: checked_ships.as_ref(),
            checked_blocker: &mut checked_blocker,
        };
        match fire_back(client, gun, why.as_deref(), &mut fire_ctx, options).await {
            Ok(answer) => {
                if answer["fired"] == true {
                    capacitor_mj -= SLUG_MJ;
                }
                guns.push(answer);
            }
            Err(err) => failed = failed.or(Some(err)),
        }
    }
    let mut fired = options.fight_track.guns.lock().expect("nothing panics while holding it");
    let last = |gun: &Value| fired.iter().find(|(id, _)| id == gun).and_then(|(_, at)| *at);
    let now = Instant::now();
    let fires = |gun: &Value| guns.iter().any(|answer| answer["module_id"] == *gun && answer["fired"] == true);
    *fired = ids.iter().map(|gun| (gun.clone(), if fires(gun) { Some(now) } else { last(gun) })).collect();
    drop(fired);
    let any_fired = guns.iter().any(|gun| gun["fired"] == true);
    if any_fired {
        options
            .fight_track
            .fired_targets
            .lock()
            .expect("nothing panics while holding it")
            .insert(target.to_owned(), now);
        *options.fight_track.shield_hold_logged.lock().expect("nothing panics while holding it") = None;
    }
    match failed.filter(|_| guns.is_empty()) {
        Some(err) => Err(err),
        None => Ok(json!({"fired": any_fired, "guns": guns})),
    }
}

pub(super) struct FireBackContext<'a> {
    target: &'a str,
    moves_on: bool,
    sight: Option<&'a Sight>,
    ships: Option<&'a Value>,
    checked_blocker: &'a mut Option<Option<String>>,
}

/// Fires the gun `module_id`, which the last look at what the ship can do holds up for `why`, at the ship `ctx.target` by
/// `ctx.sight`, once the course of the target is known.
pub(super) async fn fire_back(
    client: &mut impl GhostClient,
    module_id: &Value,
    why: Option<&str>,
    ctx: &mut FireBackContext<'_>,
    options: &RunOptions,
) -> Result<Value> {
    let target = ctx.target;
    let sight = ctx.sight;
    let ships = ctx.ships;
    let checked_blocker = &mut *ctx.checked_blocker;
    let not_now = |why: &str| Ok(json!({"module_id": module_id, "fired": false, "why": why}));
    // The gun reads empty while it loads, and another order could start that over. Transient holds such as a Leap or low
    // capacitor must keep the loading state intact so the reload is not restarted on the next tick. Once a load finishes
    // under a moving helm, hold fire for one tick so `holds_leaps` drops any in-flight Leap before firing.
    let loading = || options.fight_track.loading.lock().expect("nothing panics while holding it");
    match why {
        None => {
            let mut loading = loading();
            let was_loading = loading.contains(module_id);
            loading.retain(|gun| gun != module_id);
            if was_loading && ctx.moves_on {
                return not_now("leaping");
            }
        }
        // It fires again once its cycle is over, or the Leap.
        Some(why @ ("cooldown" | "active" | "leaping" | "capacitor")) => return not_now(why),
        Some("empty") => {
            let was_loading = loading().contains(module_id);
            if !was_loading && load(client, module_id).await.context("the gun is out of charges")? {
                loading().push(module_id.clone());
            }
            return not_now("loading");
        }
        Some(why) => {
            loading().retain(|gun| gun != module_id);
            bail!("the gun cannot fire: {why}");
        }
    }
    let Some(sight) = sight else {
        return not_now("watching the target");
    };
    if let Err(why) = check_aim_and_line(sight, DEFAULT_SLUG_SPEED_MPS, LAUNCH_S, options) {
        return not_now(&why);
    }
    let blocked = match checked_blocker {
        Some(found) => found.clone(),
        None => {
            let found = blocker(client, &json!(target), norm(sub(sight.target, sight.ship))).await;
            *checked_blocker = Some(found.clone());
            found
        }
    };
    if let Some(what) = blocked {
        return not_now(&format!("line blocked by {what}"));
    }
    let mut others = match ships {
        Some(ships) => ships["ships"].as_array().cloned().unwrap_or_default(),
        None => list_ships(client).await?["ships"].as_array().cloned().unwrap_or_default(),
    };
    others.retain(|ship| ball_id_text(&ship["ball_id"]).as_deref() != Some(target));
    // The slug aims by a look of this moment, as the questions since the last one take time and a gun before this one may
    // have fired, and its way keeps clear of where the players' ships will be as it flies past them.
    let players: Vec<Value> = near_players(&others).cloned().collect();
    let Some(sight) = options.fight_track.sight_with(client, target, &players).await else {
        return not_now("watching the target");
    };
    if ctx.moves_on && sight.leaping {
        return not_now("leaping");
    }
    let Aim { to: aim, lead_s, way } = match check_aim_and_line(&sight, DEFAULT_SLUG_SPEED_MPS, LAUNCH_S, options) {
        Ok(aim) => aim,
        Err(why) => return not_now(&why),
    };
    match options.fight_track.passers.lock().expect("nothing panics while holding it").clear_of(&[way], &players) {
        Some(true) => {}
        Some(false) => return not_now("a player ship is near the line of fire"),
        None => return not_now("watching the players' ships within reach"),
    }
    let look_age_s = sight.at.elapsed().as_secs_f64();
    if let Err(err) = client.call("fire_weapon", weapon_aim_order(module_id, aim)).await {
        // It can still be cycling when it was ready just before.
        if format!("{err:#}").contains("cooldown") {
            return not_now("cooldown");
        }
        return Err(err).context("fire_weapon refused");
    }
    let slug = options.fight_track.fired(target, lead_s, sight.target_leap);
    let shot = json!({
        "fired": true,
        "slug": slug,
        "module_id": module_id,
        "target_ball_id": target,
        "range_m": norm(sub(sight.target, sight.ship)),
        "target_mps": sight.target_velocity().map(norm),
        "target_leaping": sight.target_leap.map(|(leaps, _)| leaps),
        "ship_mps": norm(sight.ship_velocity),
        "aim": aim,
        "lead_s": lead_s,
        "look_age_s": look_age_s,
    });
    if let Some(ref sink) = options.log {
        sink.write("decision", "fight_shot", shot.clone());
    }
    Ok(shot)
}

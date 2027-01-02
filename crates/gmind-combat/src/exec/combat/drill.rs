use super::*;
use crate::exec::pace::up_to;
use gmind_client::KillLeft;

pub fn is_blank_field(obj: &Value, key: &str) -> bool {
    obj.get(key)
        .and_then(Value::as_str)
        .is_none_or(|s| s.trim().is_empty())
}

pub fn is_one_of(ship_type: &str, allowed_types: &[String]) -> bool {
    allowed_types.iter().any(|allowed| allowed.eq_ignore_ascii_case(ship_type))
}

/// Whether `pilot` flies `ship`, as the game lists it.
pub fn is_pilot(ship: &Value, pilot: &str) -> bool {
    ship["pilot_name"].as_str().is_some_and(|name| name.eq_ignore_ascii_case(pilot))
}

/// Outcome of re-verifying a `pilot` target right before firing.
pub enum PilotCheck {
    Ok,
    Hold,
    End(String),
}

/// Whether `ship` is a player ship flown by character number `pilot_id`.
pub fn is_pilot_id(ship: &Value, pilot_id: u64) -> bool {
    ship["npc"] != true && character_id(&ship["pilot_id"]) == Some(pilot_id)
}

/// Whether the player `pilot_id` flying `ship` is a friend or member of the ship's own tribe, ignoring `spars_with` and
/// regardless of `avoid_pilots` or non-friend `pilot_profiles`.
pub fn is_friend_or_tribe(client: &mut impl GhostClient, ship: &Value, pilot_id: u64, limits: &SafetyLimits) -> bool {
    if client.kept().is_some_and(|kept| kept.tribe.as_ref().is_some_and(|(_, members)| members.contains(&pilot_id))) {
        return true;
    }
    let no_partner = SafetyLimits { spars_with: None, ..limits.clone() };
    let friends = Friends::of(client, &no_partner);
    let mut summary = NearbyShipSummary::read(ship);
    summary.pilot_id = Some(pilot_id);
    friends.is_friend(&summary) || friends.is_known(&summary)
}

/// Why a drill may not be flown against `pilot_id`, who flies `ship`: an armed one attacks no friend and no member of the
/// ship's tribe, and an unarmed one, which overlooks what its target does to the ship, takes nobody else.
pub fn wrong_pilot(
    client: &mut impl GhostClient,
    ship: &Value,
    pilot_id: u64,
    unarmed: bool,
    limits: &SafetyLimits,
) -> Option<String> {
    let why = match (is_friend_or_tribe(client, ship, pilot_id, limits), unarmed) {
        (true, false) => "is a friend or member of our tribe",
        (false, true) => "is not known as a friend or member of our tribe, and an unarmed drill takes nobody else",
        _ => return None,
    };
    Some(format!("kite_drill with pilot refused: pilot {pilot_id} {why}"))
}

/// Default minimum hours played required for `kite_drill` with `hunt_players = true` (0 = off;
/// hours played protect nobody by default).
pub const DEFAULT_HUNT_MIN_HOURS: f64 = 0.0;
/// Radius (m) within which a nearby Creche structure protects a `new_spawn` candidate in
/// `hunt_players` (never checked for non-`new_spawn` targets).
const HUNT_CRECHE_NEARBY_M: f64 = 300_000.0;
/// Time window (s) over which a candidate ship must move in 3D to count as really flying.
const HUNT_MOTION_SAMPLE: Duration = Duration::from_secs(3);
/// Minimum average 3D speed (m/s) across `HUNT_MOTION_SAMPLE` to count as really flying.
const HUNT_MIN_SPEED_MPS: f64 = ghost_world::ship_log::MOVING_MPS;
/// Minimum 3D displacement (m) across `HUNT_MOTION_SAMPLE` to count as really flying.
const HUNT_MIN_MOVED_M: f64 = 15.0;
/// Minimum seconds between self-scans when a drill or hunt watches an empty grid.
const DRILL_RESCAN_MIN: Duration = Duration::from_secs(30);

/// Checks whether a Creche structure is within `HUNT_CRECHE_NEARBY_M` of our ship.
/// Called lazily only when a `hunt_players` candidate is marked `new_spawn` in the duel policy so
/// normal grids and veterans/Creche campers incur zero extra RPCs and are never excluded by a Creche.
async fn nearby_creche_structure(
    client: &mut impl GhostClient,
    overlay: &crate::overlay::LocalOverlay,
) -> Option<String> {
    let nearby = match client.call("list_nearby", json!({"distance": HUNT_CRECHE_NEARBY_M})).await {
        Ok(nearby) => nearby,
        Err(_) => return Some("unknown (could not check nearby Creche structures)".to_owned()),
    };
    for obj in nearby["objects"].as_array().into_iter().flatten() {
        if obj["distance"].as_f64().is_some_and(|d| d > HUNT_CRECHE_NEARBY_M) {
            continue;
        }
        let name = obj["name"].as_str().unwrap_or("");
        let type_name = obj["type_name"].as_str().unwrap_or("");
        let group_name = obj["group_name"].as_str().unwrap_or("");
        let name_lc = name.to_ascii_lowercase();
        let type_lc = type_name.to_ascii_lowercase();
        let group_lc = group_name.to_ascii_lowercase();
        let is_creche = name_lc.contains("creche")
            || type_lc.contains("creche")
            || group_lc.contains("creche")
            || name_lc.contains("keeper's assembly")
            || type_lc.contains("keeper's assembly")
            || group_lc.contains("keeper's assembly")
            || overlay.creches.keys().any(|k| {
                k.eq_ignore_ascii_case(name)
                    || k.eq_ignore_ascii_case(type_name)
                    || k.eq_ignore_ascii_case(group_name)
            });
        if is_creche {
            let label = if !type_name.is_empty() {
                type_name
            } else if !name.is_empty() {
                name
            } else {
                group_name
            };
            return Some(label.to_owned());
        }
    }
    None
}

async fn sample_world_position(client: &mut impl GhostClient, ball_id: &str) -> Option<(Vec3, Instant)> {
    let asks = [("get_ship_state", json!({})), ("get_direction", json!({"ball_id": ball_id}))];
    let mut replies = client.call_batch(&asks).await.ok()?.into_iter();
    let state = replies.next()?.ok()?;
    let way = replies.next()?.ok()?;
    let here = parse_vec3(&state["position"])?;
    let dir = parse_vec3(&way["direction"])?;
    let dist = way["centre_distance"].as_f64().or_else(|| way["distance"].as_f64())?;
    Some((add(here, scale(dir, dist)), Instant::now()))
}

/// Looks up hours played for a pilot by checking the order's `hunt.pilot_hours` first
/// (matching character ID or case-insensitive pilot name) and falling back to `overlay.toml`.
fn hunt_hours_played(
    overlay: &crate::overlay::LocalOverlay,
    hunt: Option<&crate::step::HuntRoster>,
    pilot_id: u64,
    pilot_name: &str,
) -> Option<f64> {
    if let Some(roster) = hunt {
        let id_key = pilot_id.to_string();
        if let Some(&h) = roster.pilot_hours.get(&id_key) {
            return Some(h);
        }
        if !pilot_name.is_empty()
            && let Some((_, &h)) = roster
                .pilot_hours
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case(pilot_name))
        {
            return Some(h);
        }
    }
    overlay.hours_played(pilot_id, pilot_name)
}

enum HuntPick {
    Picked {
        pilot_id: u64,
        ball_id: String,
        moves: Vec<String>,
        max_loss: f64,
        min_win: f64,
        friendly_focus: bool,
    },
    None {
        why: String,
        skips: Vec<String>,
    },
}

/// Autonomously selects the fairest qualifying player ship in view:
/// skips `never_attack` (union of `overlay.toml`, sibling `never-attack.json`, and per-order
/// `hunt.never_attack`), friends/tribe, raised shields (with power left), `overlay.avoid_systems`,
/// basic non-casting starter ships (`openings.baby` or absent from `openings`), `openings.new_spawn`
/// players while near a Creche structure, explicit `min_hours` when set above 0 (default 0 = off,
/// so hours played protect nobody by default), parked ships (< 5 m/s / 15 m over 3 s in 3D), and
/// ships failing the duel policy gate. When a duel policy is loaded and multiple strangers are in
/// view, ranks all qualifying candidates by fairest duel odds (lowest worst-case loss, highest
/// worst-case win, then nearest range) instead of rejecting the whole grid. Without a duel policy,
/// still requires a solo stranger on grid. Returns `HuntPick::None` with explicit reasons whenever
/// no target qualifies within `params.watch`.
async fn pick_hunt_target(
    client: &mut impl GhostClient,
    params: &KiteDrillParams<'_>,
    ctx: &mut ExecContext<'_>,
    require_policy: bool,
    skip_balls: &std::collections::HashSet<String>,
    mut pack: Option<&mut crate::hunt_pack::PackCoord<'_>>,
) -> Result<HuntPick> {
    let mut skips: Vec<String> = Vec::new();
    let mut record_skip = |options: &RunOptions, payload: Value, summary: String| {
        if !skips.contains(&summary) {
            options.log_decision("hunt_skip", payload);
            skips.push(summary);
        }
    };
    let finish_none = |options: &RunOptions, skips: Vec<String>| -> HuntPick {
        let skips = if skips.is_empty() {
            let msg = "no non-friend piloted player ships seen in view".to_owned();
            options.log_decision("hunt_skip", json!({"reason": &msg}));
            vec![msg]
        } else {
            skips
        };
        let why = skips.join("; ");
        options.say(&format!("hunt_players picked nobody: {why}"));
        HuntPick::None { why, skips }
    };

    let step_never = params.hunt.and_then(|h| h.never_attack.as_deref());
    let overlay_never = ctx.options.overlay.never_attack.as_deref();
    if overlay_never.is_none() && !ctx.options.overlay.has_any_never_attack() && step_never.is_none() {
        let msg = "never_attack is not set in overlay.toml, never-attack.json, or step hunt.never_attack".to_owned();
        record_skip(ctx.options, json!({"reason": &msg}), msg);
        return Ok(finish_none(ctx.options, skips));
    }
    let is_never_attack = |pid: u64| {
        ctx.options.overlay.is_never_attack(pid)
            || step_never.is_some_and(|list| list.contains(&pid))
    };

    let me = match ctx.options.limits.self_character_id {
        Some(id) => Some(id),
        None => client
            .call("get_character_sheet", json!({}))
            .await
            .ok()
            .and_then(|sheet| character_id(&sheet["character_id"])),
    };
    let Some(me_id) = me else {
        let msg = "could not determine own character_id for tribe check".to_owned();
        record_skip(ctx.options, json!({"reason": &msg}), msg);
        return Ok(finish_none(ctx.options, skips));
    };
    if let Err(err) = refresh_tribe_now(client, Some(me_id)).await {
        let msg = format!("could not list tribe members: {err:#}");
        record_skip(ctx.options, json!({"reason": &msg}), msg);
        return Ok(finish_none(ctx.options, skips));
    }

    struct HuntCandidate {
        pid: u64,
        pilot_name: String,
        ship_name: String,
        ball_id: String,
        who: String,
        range_m: f64,
        hours: Option<f64>,
        max_loss: f64,
        min_win: f64,
        way_name: String,
        moves: Vec<String>,
        friendly_focus: bool,
    }

    let min_hours = params.min_hours.unwrap_or(DEFAULT_HUNT_MIN_HOURS);
    let deadline = Instant::now() + params.watch;
    // `(pilot_id, first_pos, first_at, confirmed_parked)`: once a candidate fails the 3 s motion
    // check, `confirmed_parked` stays true across its re-sampling windows so a parked fairer target
    // never starves a flying candidate behind it.
    let mut motion_tracks: std::collections::HashMap<String, (u64, Vec3, Instant, bool)> =
        std::collections::HashMap::new();
    let mut scan_cone: usize = 0;
    let mut solo_scan_order: Option<[usize; 10]> = None;
    let mut pack_ranked = false;
    let mut recent_contact_dirs: Vec<Vec3> = Vec::new();
    let mut scan_unavailable = false;
    let mut last_scan_sweep: Option<Instant> = None;
    let mut verified_duel_policy: Option<Option<&crate::duel::DuelPolicy>> = None;
    let mut callout_scans: std::collections::HashMap<String, u8> = std::collections::HashMap::new();
    let mut exhausted_callouts: std::collections::HashSet<String> = std::collections::HashSet::new();

    loop {
        let snap = ctx.look(client, "checking hunt area").await?;
        if ctx.options.overlay.avoid_systems.contains(&snap.solar_system_id) {
            let why = format!("system {} is in avoid_systems", snap.solar_system_id);
            record_skip(ctx.options, json!({"reason": &why}), why);
            return Ok(finish_none(ctx.options, skips));
        }
        let hull_frac = if snap.hull_hp > 0.0 {
            ((snap.hull_hp - snap.hull_damage) / snap.hull_hp).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let asks = [("get_ship_state", json!({})), ("list_ships", json!({}))];
        let mut replies = client.call_batch(&asks).await?.into_iter();
        let state = replies.next().context("missing get_ship_state")??;
        let ships = replies.next().context("missing list_ships")??;
        let own_ball_id = ball_id_text(&state["ball_id"]);
        let my_pos = parse_vec3(&state["position"]).unwrap_or([0.0; 3]);

        if let Some(pc) = pack.as_deref_mut() {
            let newly_called = pc.poll(snap.solar_system_id, my_pos).await;
            for callout in newly_called {
                ctx.options.log_decision(
                    "pack_callout_received",
                    json!({
                        "from": callout.from,
                        "pilot_id": callout.pilot_id,
                        "ball_id": callout.ball_id,
                        "position": callout.position,
                        "engaging": callout.engaging,
                    }),
                );
            }
        }

        let mut strangers: Vec<(u64, &Value)> = Vec::new();
        let mut friendly_on_grid = false;
        let mut unresolved_others = 0usize;
        for ship in ships["ships"].as_array().into_iter().flatten() {
            if ship["npc"] == true {
                continue;
            }
            if own_ball_id.is_some() && ball_id_text(&ship["ball_id"]) == own_ball_id {
                continue;
            }
            let Some(pid) = character_id(&ship["pilot_id"]) else {
                if ship["resolved"] != true {
                    unresolved_others += 1;
                }
                continue;
            };
            if me_id == pid {
                continue;
            }
            if is_friend_or_tribe(client, ship, pid, &ctx.limits) {
                friendly_on_grid = true;
                continue;
            }
            if let Some(bid) = ball_id_text(&ship["ball_id"])
                && skip_balls.contains(&bid)
            {
                continue;
            }
            strangers.push((pid, ship));
        }

        let active_policy = match verified_duel_policy {
            Some(cached) => cached,
            None => {
                let resolved = verify_drill_duel_policy(client, ctx.options, &mut Vec::new()).await;
                verified_duel_policy = Some(resolved);
                resolved
            }
        };
        let has_duel_table = active_policy.is_some();

        let mut candidates: Vec<HuntCandidate> = Vec::new();
        if !has_duel_table && strangers.len() + unresolved_others > 1 {
            let count = strangers.len() + unresolved_others;
            record_skip(
                ctx.options,
                json!({"reason": "not alone", "strangers": count, "unresolved": unresolved_others}),
                format!("not alone ({count} non-friend ships on grid)"),
            );
            motion_tracks.clear();
        } else if !strangers.is_empty() {
            let reach_limit_m = params.max_range_m.max(params.move_up_m);
            let mut nearby_creche_cache: Option<Option<String>> = None;
            for (pid, ship) in &strangers {
                let pid = *pid;
                let pilot_name = ship["pilot_name"].as_str().unwrap_or("");
                let ship_name = ship["name"].as_str().unwrap_or("");
                let range_m = ship["distance"].as_f64().unwrap_or(f64::INFINITY);
                let ball_id = ball_id_text(&ship["ball_id"]).unwrap_or_default();
                let who = if pilot_name.is_empty() {
                    format!("pilot {pid}")
                } else {
                    format!("{pilot_name} ({pid})")
                };

                if is_never_attack(pid) {
                    record_skip(
                        ctx.options,
                        json!({"pilot": pid, "pilot_name": pilot_name, "reason": "on never_attack"}),
                        format!("{who}: on never_attack"),
                    );
                    continue;
                }
                if let Some(reading) = ctx
                    .limits
                    .shield_feed
                    .as_ref()
                    .map(|feed| feed.lookup_fresh(pid, ship_name, now_ms()))
                    .filter(|reading| reading.state.is_raised() && reading.power_left_s.is_none_or(|s| s > 0.0))
                {
                    let detail = format!("target shield is {}", reading.summary());
                    record_skip(
                        ctx.options,
                        json!({"pilot": pid, "pilot_name": pilot_name, "ship": ship_name, "target_shield": reading, "reason": &detail}),
                        format!("{who}: {detail}"),
                    );
                    continue;
                }
                let hours = hunt_hours_played(&ctx.options.overlay, params.hunt, pid, pilot_name);
                if min_hours > 0.0 && hours.is_none_or(|h| !h.is_finite() || h < min_hours) {
                    let detail = match hours {
                        Some(h) => format!("{h:.1} h < {min_hours:.1} h minimum"),
                        None => format!("hours played unknown (need >= {min_hours:.1} h in overlay [pilot_hours] or step hunt.pilot_hours)"),
                    };
                    record_skip(
                        ctx.options,
                        json!({"pilot": pid, "pilot_name": pilot_name, "hours_played": hours, "min_hours": min_hours, "reason": &detail}),
                        format!("{who}: {detail}"),
                    );
                    continue;
                }
                let policy_pick = match active_policy {
                    Some(policy) => match policy.attack(now_ms(), ship_name, pilot_name, range_m) {
                        Ok((way, _lines)) if hull_frac <= way.retreat_hp_frac => Err(format!(
                            "hull fraction {hull_frac:.2} is at or below retreat threshold {:.2}",
                            way.retreat_hp_frac
                        )),
                        Ok((way, lines)) => {
                            let max_loss = if way.dies.is_empty() || way.dies.iter().any(|x| !x.is_finite()) {
                                1.0
                            } else {
                                way.dies.iter().copied().fold(f64::NEG_INFINITY, f64::max)
                            };
                            let min_win = if way.kills.is_empty() || way.kills.iter().any(|x| !x.is_finite()) {
                                0.0
                            } else {
                                way.kills.iter().copied().fold(f64::INFINITY, f64::min)
                            };
                            Ok((way.way.clone(), lines, max_loss, min_win))
                        }
                        Err(why) => Err(format!("{why:#}")),
                    },
                    None if require_policy => Err("no verified duel policy loaded for opportunistic switch".to_owned()),
                    None if !range_m.is_finite() || range_m > reach_limit_m => Err(format!(
                        "target distance {range_m:.0} m is outside hunt reach {reach_limit_m:.0} m"
                    )),
                    None if hull_frac <= DEFAULT_PILOT_RETREAT_HP_FRAC => Err(format!(
                        "hull fraction {hull_frac:.2} is at or below default retreat threshold {:.2}",
                        DEFAULT_PILOT_RETREAT_HP_FRAC
                    )),
                    None => Ok(("default".to_owned(), default_pilot_attack_moves(params.max_range_m), 0.0, 1.0)),
                };
                match policy_pick {
                    Err(why) => {
                        record_skip(
                            ctx.options,
                            json!({"pilot": pid, "pilot_name": pilot_name, "ship": ship_name, "range_m": range_m.round(), "reason": &why}),
                            format!("{who}: {why}"),
                        );
                    }
                    Ok((way_name, moves, max_loss, min_win)) if !ball_id.is_empty() => {
                        if active_policy.is_some_and(|policy| policy.is_new_spawn(ship_name, pilot_name)) {
                            let creche_hit = match &nearby_creche_cache {
                                Some(cached) => cached.as_deref(),
                                None => {
                                    let found = nearby_creche_structure(client, &ctx.options.overlay).await;
                                    nearby_creche_cache = Some(found);
                                    nearby_creche_cache.as_ref().and_then(|v| v.as_deref())
                                }
                            };
                            if let Some(label) = creche_hit {
                                let detail = format!("new spawn near Creche structure \"{label}\"");
                                record_skip(
                                    ctx.options,
                                    json!({"pilot": pid, "pilot_name": pilot_name, "ship": ship_name, "creche": label, "reason": &detail}),
                                    format!("{who}: {detail}"),
                                );
                                continue;
                            }
                        }
                        let friendly_focus = friendly_on_grid && (min_win < 0.99 || max_loss > 0.01);
                        candidates.push(HuntCandidate {
                            pid,
                            pilot_name: pilot_name.to_owned(),
                            ship_name: ship_name.to_owned(),
                            ball_id,
                            who,
                            range_m,
                            hours,
                            max_loss,
                            min_win,
                            way_name,
                            moves,
                            friendly_focus,
                        });
                    }
                    Ok(_) => {}
                }
            }
        }

        // Rank qualifying targets: active pack callout first, then friendly focus-fire when it
        // raises odds, then lowest worst-case loss, highest worst-case win, and nearest range.
        let active_callout_ball = pack
            .as_deref()
            .and_then(|pc| pc.active_callout(skip_balls))
            .map(|c| c.ball_id.clone());
        candidates.sort_by(|a, b| {
            let a_called = active_callout_ball.as_deref() == Some(a.ball_id.as_str());
            let b_called = active_callout_ball.as_deref() == Some(b.ball_id.as_str());
            b_called
                .cmp(&a_called)
                .then_with(|| b.friendly_focus.cmp(&a.friendly_focus))
                .then_with(|| a.max_loss.total_cmp(&b.max_loss))
                .then_with(|| b.min_win.total_cmp(&a.min_win))
                .then_with(|| a.range_m.total_cmp(&b.range_m))
        });

        let active_balls: std::collections::HashSet<&str> =
            candidates.iter().map(|c| c.ball_id.as_str()).collect();
        motion_tracks.retain(|bid, _| active_balls.contains(bid.as_str()));

        if !candidates.is_empty() {
            let mut waiting_on_fairer = false;
            let candidate_count = candidates.len();
            for cand in candidates {
                let Some((pos, at)) = sample_world_position(client, &cand.ball_id).await else {
                    continue;
                };
                if let Some(dir) = normalize(sub(pos, my_pos)) {
                    recent_contact_dirs.push(dir);
                    if recent_contact_dirs.len() > 4 {
                        recent_contact_dirs.remove(0);
                    }
                }
                if let Some(pc) = pack.as_deref_mut() {
                    let dir = normalize(sub(pos, my_pos));
                    if pc
                        .announce_target_found(
                            snap.solar_system_id,
                            cand.pid,
                            cand.ball_id.clone(),
                            Some(pos),
                            None,
                            Some(cand.range_m),
                            dir,
                            my_pos,
                            false,
                        )
                        .await
                    {
                        ctx.options.log_decision(
                            "pack_target_found",
                            json!({
                                "pilot_id": cand.pid,
                                "ball_id": cand.ball_id,
                                "position": pos,
                                "engaging": false,
                            }),
                        );
                    }
                }
                match motion_tracks.get(&cand.ball_id).copied() {
                    Some((prev_pid, first_pos, first_at, confirmed_parked)) if prev_pid == cand.pid => {
                        let dt = at.saturating_duration_since(first_at).as_secs_f64();
                        if dt >= HUNT_MOTION_SAMPLE.as_secs_f64() {
                            let moved_m = norm(sub(pos, first_pos));
                            let speed_mps = moved_m / dt.max(0.001);
                            if speed_mps >= HUNT_MIN_SPEED_MPS && moved_m >= HUNT_MIN_MOVED_M {
                                if !waiting_on_fairer {
                                    if let Some(pc) = pack.as_deref_mut() {
                                        let vel = [
                                            (pos[0] - first_pos[0]) / dt.max(0.001),
                                            (pos[1] - first_pos[1]) / dt.max(0.001),
                                            (pos[2] - first_pos[2]) / dt.max(0.001),
                                        ];
                                        let dir = normalize(sub(pos, my_pos));
                                        pc.announce_target_found(
                                            snap.solar_system_id,
                                            cand.pid,
                                            cand.ball_id.clone(),
                                            Some(pos),
                                            Some(vel),
                                            Some(cand.range_m),
                                            dir,
                                            my_pos,
                                            true,
                                        )
                                        .await;
                                    }
                                    let picked = json!({
                                        "pilot": cand.pid,
                                        "pilot_name": cand.pilot_name,
                                        "ship": cand.ship_name,
                                        "ball_id": cand.ball_id,
                                        "range_m": cand.range_m.round(),
                                        "hours_played": cand.hours,
                                        "speed_mps": (speed_mps * 10.0).round() / 10.0,
                                        "max_loss": cand.max_loss,
                                        "min_win": cand.min_win,
                                        "candidates": candidate_count,
                                        "duel_table": if has_duel_table { "policy" } else { "none (default moves)" },
                                        "way": cand.way_name,
                                        "moves": cand.moves,
                                    });
                                    ctx.options.log_decision("hunt_picked", picked);
                                    return Ok(HuntPick::Picked {
                                        pilot_id: cand.pid,
                                        ball_id: cand.ball_id,
                                        moves: cand.moves,
                                        max_loss: cand.max_loss,
                                        min_win: cand.min_win,
                                        friendly_focus: cand.friendly_focus,
                                    });
                                }
                            } else {
                                let detail =
                                    format!("parked / moving only {:.1} m/s ({moved_m:.1} m)", speed_mps);
                                record_skip(
                                    ctx.options,
                                    json!({"pilot": cand.pid, "pilot_name": cand.pilot_name, "speed_mps": (speed_mps * 10.0).round() / 10.0, "reason": &detail}),
                                    format!("{}: {detail}", cand.who),
                                );
                                motion_tracks.insert(cand.ball_id.clone(), (cand.pid, pos, at, true));
                            }
                        } else if !confirmed_parked {
                            waiting_on_fairer = true;
                        }
                    }
                    _ => {
                        motion_tracks.insert(cand.ball_id.clone(), (cand.pid, pos, at, false));
                        waiting_on_fairer = true;
                    }
                }
            }
        } else if strangers.is_empty() {
            motion_tracks.clear();
            let remaining = deadline.saturating_duration_since(Instant::now());
            if let Some(pc) = pack.as_deref_mut() {
                let mut skip_callout = skip_balls.clone();
                skip_callout.extend(exhausted_callouts.iter().cloned());
                if let Some(callout) = pc.active_callout(&skip_callout).cloned() {
                    if !scan_unavailable && remaining >= Duration::from_secs(2) {
                        let attempts = callout_scans.entry(callout.ball_id.clone()).or_insert(0);
                        *attempts += 1;
                        if *attempts >= 2 {
                            exhausted_callouts.insert(callout.ball_id.clone());
                        }
                        let aim_dir = if let Some(tpos) = callout.position {
                            sub(tpos, my_pos)
                        } else if let Some(dir) = callout.direction
                            && norm(sub(my_pos, callout.origin))
                                <= crate::hunt_pack::PACK_COLOCATED_M
                        {
                            dir
                        } else {
                            sub(callout.origin, my_pos)
                        };
                        let target_cone = crate::exec::scan::nearest_cone_index(aim_dir);
                        let known_balls: std::collections::HashSet<String> = ships["ships"]
                            .as_array()
                            .into_iter()
                            .flatten()
                            .filter_map(|s| ball_id_text(&s["ball_id"]))
                            .collect();
                        let own_id = own_ball_id.clone();
                        let outcome = crate::exec::scan::scan_one_cone(
                            client,
                            ctx,
                            target_cone,
                            remaining,
                            "pack_hunt_callout",
                            |listed| {
                                listed["ships"].as_array().into_iter().flatten().any(|s| {
                                    if s["npc"] == true {
                                        return false;
                                    }
                                    let Some(bid) = ball_id_text(&s["ball_id"]) else {
                                        return false;
                                    };
                                    if own_id.as_deref() == Some(bid.as_str())
                                        || known_balls.contains(&bid)
                                        || skip_balls.contains(&bid)
                                    {
                                        return false;
                                    }
                                    character_id(&s["pilot_id"]).is_none_or(|pid| pid != me_id)
                                })
                            },
                        )
                        .await?;
                        match outcome {
                            crate::exec::scan::ConeScanOutcome::Found => continue,
                            crate::exec::scan::ConeScanOutcome::Unavailable => {
                                scan_unavailable = true;
                            }
                            crate::exec::scan::ConeScanOutcome::Clear => continue,
                        }
                    }
                } else if pc.all_cones_cleared() {
                    if !params.repeat {
                        ctx.options.log_decision(
                            "pack_scan_complete",
                            json!({
                                "own_cones_scanned": pc.own_cleared_count(),
                                "pack_cones_covered": pc.cleared_count(),
                            }),
                        );
                        return Ok(HuntPick::None {
                            why: "pack scan complete (all 10 cones covered)".to_owned(),
                            skips,
                        });
                    }
                    let since = *last_scan_sweep.get_or_insert_with(Instant::now);
                    if since.elapsed() >= DRILL_RESCAN_MIN {
                        pc.reset_sweep();
                        pack_ranked = false;
                        last_scan_sweep = None;
                    }
                } else if !scan_unavailable && remaining >= Duration::from_secs(2) {
                    if !pack_ranked {
                        let mut contact_dirs = recent_contact_dirs.clone();
                        for callout in pc.active_callouts(skip_balls) {
                            let aim = if let Some(tpos) = callout.position {
                                sub(tpos, my_pos)
                            } else if let Some(dir) = callout.direction
                                && norm(sub(my_pos, callout.origin))
                                    <= crate::hunt_pack::PACK_COLOCATED_M
                            {
                                dir
                            } else {
                                sub(callout.origin, my_pos)
                            };
                            contact_dirs.push(aim);
                        }
                        let ranked = crate::exec::scan::gather_scan_cone_ranking(
                            client,
                            ctx,
                            Some(snap.solar_system_id),
                            Some(my_pos),
                            &contact_dirs,
                        )
                        .await;
                        pc.set_ranked_order(&ranked);
                        pack_ranked = true;
                    }
                    if let Some(cone) = pc.next_cone() {
                    let known_balls: std::collections::HashSet<String> = ships["ships"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .filter_map(|s| ball_id_text(&s["ball_id"]))
                        .collect();
                    let own_id = own_ball_id.clone();
                    let outcome = crate::exec::scan::scan_one_cone(
                        client,
                        ctx,
                        cone,
                        remaining,
                        "pack_hunt",
                        |listed| {
                            listed["ships"].as_array().into_iter().flatten().any(|s| {
                                if s["npc"] == true {
                                    return false;
                                }
                                let Some(bid) = ball_id_text(&s["ball_id"]) else {
                                    return false;
                                };
                                if own_id.as_deref() == Some(bid.as_str())
                                    || known_balls.contains(&bid)
                                    || skip_balls.contains(&bid)
                                {
                                    return false;
                                }
                                character_id(&s["pilot_id"]).is_none_or(|pid| pid != me_id)
                            })
                        },
                    )
                    .await?;
                    match outcome {
                        crate::exec::scan::ConeScanOutcome::Found => continue,
                        crate::exec::scan::ConeScanOutcome::Unavailable => {
                            scan_unavailable = true;
                        }
                        crate::exec::scan::ConeScanOutcome::Clear => {
                            pc.announce_cone_clear(snap.solar_system_id, cone, my_pos).await;
                            ctx.options.log_decision(
                                "pack_cone_clear",
                                json!({
                                    "cone": cone,
                                    "own_cones_scanned": pc.own_cleared_count(),
                                    "pack_cones_covered": pc.cleared_count(),
                                }),
                            );
                            if pc.all_cones_cleared() {
                                last_scan_sweep = Some(Instant::now());
                            }
                            continue;
                        }
                    }
                    }
                }
            } else {
                if scan_cone >= 10 && last_scan_sweep.is_some_and(|at| at.elapsed() >= DRILL_RESCAN_MIN) {
                    scan_cone = 0;
                    solo_scan_order = None;
                }
                if !scan_unavailable && scan_cone < 10 && remaining >= Duration::from_secs(2) {
                    let order = match solo_scan_order {
                        Some(o) => o,
                        None => {
                            let ranked = crate::exec::scan::gather_scan_cone_ranking(
                                client,
                                ctx,
                                Some(snap.solar_system_id),
                                Some(my_pos),
                                &recent_contact_dirs,
                            )
                            .await;
                            solo_scan_order = Some(ranked);
                            ranked
                        }
                    };
                    let cone_idx = order[scan_cone];
                    let known_balls: std::collections::HashSet<String> = ships["ships"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .filter_map(|s| ball_id_text(&s["ball_id"]))
                        .collect();
                    let own_id = own_ball_id.clone();
                    let outcome = crate::exec::scan::scan_one_cone(
                        client,
                        ctx,
                        cone_idx,
                        remaining,
                        "hunt_players",
                        |listed| {
                            listed["ships"].as_array().into_iter().flatten().any(|s| {
                                if s["npc"] == true {
                                    return false;
                                }
                                let Some(bid) = ball_id_text(&s["ball_id"]) else {
                                    return false;
                                };
                                if own_id.as_deref() == Some(bid.as_str())
                                    || known_balls.contains(&bid)
                                    || skip_balls.contains(&bid)
                                {
                                    return false;
                                }
                                character_id(&s["pilot_id"]).is_none_or(|pid| pid != me_id)
                            })
                        },
                    )
                    .await?;
                    match outcome {
                        crate::exec::scan::ConeScanOutcome::Found => {
                            scan_cone = 0;
                            solo_scan_order = None;
                            continue;
                        }
                        crate::exec::scan::ConeScanOutcome::Unavailable => scan_unavailable = true,
                        crate::exec::scan::ConeScanOutcome::Clear => {
                            scan_cone += 1;
                            if scan_cone >= 10 {
                                last_scan_sweep = Some(Instant::now());
                            }
                            continue;
                        }
                    }
                }
            }
        }

        let now = Instant::now();
        let motion_grace = deadline + HUNT_MOTION_SAMPLE + Duration::from_secs(1);
        if now >= motion_grace || (now >= deadline && motion_tracks.is_empty()) {
            return Ok(finish_none(ctx.options, skips));
        }
        ctx.watch(
            client,
            &["object_added"],
            up_to(Duration::from_secs(1), ctx.options.poll_interval),
            "watching for hunt target",
        )
        .await?;
    }
}

/// Default retreat hull fraction when no duel policy supplies moves.
const DEFAULT_PILOT_RETREAT_HP_FRAC: f64 = 0.40;

/// Maximum number of move-up legs a `pilot` drill will fly to close on a moving out-of-range target.
const MAX_PILOT_MOVE_UPS: u8 = 3;

/// Preferred standoff distance (m) when closing on a `pilot` target outside `max_range_m`.
/// Uses the `moves` strategy's `keep` / `close to` distance when specified and inside `max_range_m`,
/// otherwise stops inside `max_range_m` with room for `MOVE_UP_GAP_M`.
fn pilot_standoff_m(
    moves: Option<&ghost_world::strategy::Strategy>,
    min_range_m: Option<f64>,
    max_m: f64,
) -> f64 {
    use ghost_world::strategy::{Base, Go, Length};
    let cap = (max_m - 2.0 * MOVE_UP_GAP_M).max(3_000.0).min(max_m);
    let resolve = |len: Length| match len.from {
        Base::Zero => Some(len.plus),
        Base::MyReach => Some(max_m + len.plus),
        Base::TheirReach => None,
    };
    let extract = |go: Go| match go {
        Go::Keep(len) | Go::Close(len) => resolve(len),
        _ => None,
    };
    if let Some(strategy) = moves {
        let preferred = strategy
            .rules
            .iter()
            .filter(|r| r.when.is_empty())
            .find_map(|r| extract(r.order.go))
            .or_else(|| strategy.rules.iter().find_map(|r| extract(r.order.go)));
        if let Some(dist) = preferred
            && dist.is_finite()
            && dist > 0.0
        {
            return dist.clamp(3_000.0, cap);
        }
    }
    match min_range_m {
        Some(min_m) => cap.max((min_m + max_m) / 2.0).min(max_m),
        None => (max_m * 0.6).clamp(3_000.0, cap),
    }
}

/// Default maneuver lines for an ordered player attack when no duel table supplies flyable moves
/// and the mission did not specify `moves`: retreat at 40% hull and circle inside weapon reach.
fn default_pilot_attack_moves(max_range_m: f64) -> Vec<String> {
    let keep_km = ((max_range_m * 0.6) / 1_000.0).clamp(3.0, 24.0).round();
    vec![
        format!("when hull < {:.0}%: leave", DEFAULT_PILOT_RETREAT_HP_FRAC * 100.0),
        format!("otherwise: keep {keep_km:.0} km, circle"),
    ]
}

/// Checks live tribe protection and advisory inputs (`never_attack`, overlay friends, and the duel
/// policy) before an ordered `kite_drill` with `pilot`. Unarmed drills still require a friend or
/// tribe target. Armed ordered attacks always hard-refuse any live tribe member from
/// `list_tribe_members` (with an immediate refresh, failing closed if the tribe list cannot be
/// checked), with no local file needed; non-tribe `never_attack`, overlay friend profiles, and
/// duel policy remain advisory helpers logged loudly as `pilot_attack_advisory`.
pub async fn preflight_pilot(
    client: &mut impl GhostClient,
    params: &KiteDrillParams<'_>,
    pilot_id: u64,
    ctx: &mut ExecContext<'_>,
) -> Result<(Option<String>, Vec<String>)> {
    let me = match ctx.options.limits.self_character_id {
        Some(id) => Some(id),
        None => client
            .call("get_character_sheet", json!({}))
            .await
            .ok()
            .and_then(|sheet| character_id(&sheet["character_id"])),
    };
    if params.unarmed {
        // Whoever the game does not tell of is a friend only by the overlay.
        let _ = know_tribe_now(client, me).await;
        let ships = client.call("list_ships", json!({})).await?;
        let ship = ships["ships"].as_array().into_iter().flatten().find(|ship| is_pilot_id(ship, pilot_id));
        let Some(ship) = ship else { return Ok((None, Vec::new())) };
        if let Some(why) = wrong_pilot(client, ship, pilot_id, true, &ctx.options.limits) {
            bail!(why);
        }
        return Ok((ball_id_text(&ship["ball_id"]), Vec::new()));
    }

    let Some(me_id) = me else {
        bail!("kite_drill with pilot refused: the character number of the ship's own pilot is not known");
    };
    refresh_tribe_now(client, Some(me_id))
        .await
        .context("kite_drill with pilot refused: could not list tribe members")?;
    if is_tribe_member(client, pilot_id) {
        bail!("kite_drill with pilot refused: pilot {pilot_id} is a member of our tribe");
    }

    let mut warnings: Vec<String> = Vec::new();
    if ctx.options.overlay.never_attack.is_none() {
        warnings.push("never_attack is not set in overlay.toml".to_owned());
    }
    if ctx.options.overlay.is_never_attack(pilot_id) {
        warnings.push(format!("pilot {pilot_id} is on never_attack"));
    }

    let mut ships = client.call("list_ships", json!({})).await?;
    if !ships["ships"].as_array().into_iter().flatten().any(|ship| is_pilot_id(ship, pilot_id)) {
        let _ = crate::exec::scan::scan_until_target(client, ctx, "pilot_preflight", |listed| {
            listed["ships"].as_array().into_iter().flatten().any(|ship| is_pilot_id(ship, pilot_id))
        })
        .await?;
        ships = client.call("list_ships", json!({})).await?;
    }
    let ship = ships["ships"].as_array().into_iter().flatten().find(|ship| is_pilot_id(ship, pilot_id));
    let Some(ship) = ship else {
        bail!("kite_drill with pilot refused: pilot {pilot_id} is not in list_ships");
    };

    if let Some(why) = wrong_pilot(client, ship, pilot_id, false, &ctx.options.limits) {
        warnings.push(why);
    }
    let text = |key: &str| ship[key].as_str().unwrap_or_default();
    let range_m = ship["distance"].as_f64().unwrap_or(0.0);
    let active_policy = verify_drill_duel_policy(client, ctx.options, &mut warnings).await;
    let (way_name, kills, dies, lines, used_default) = match active_policy {
        Some(policy) => {
            let (picked, policy_warnings) = policy.advise_attack(now_ms(), text("name"), text("pilot_name"), range_m);
            warnings.extend(policy_warnings);
            match picked {
                Some((way, lines)) => (way.way.clone(), way.kills.clone(), way.dies.clone(), lines, false),
                None => ("default".to_owned(), Vec::new(), Vec::new(), default_pilot_attack_moves(params.max_range_m), true),
            }
        }
        None => {
            if !warnings.iter().any(|w| w.contains("duel policy")) {
                warnings.push("no duel policy loaded; using default attack moves and 40% hull retreat".to_owned());
            }
            ("default".to_owned(), Vec::new(), Vec::new(), default_pilot_attack_moves(params.max_range_m), true)
        }
    };
    log_pilot_advisory(ctx.options, pilot_id, text("name"), text("pilot_name"), &warnings);
    let opens = json!({
        "pilot": pilot_id,
        "ship": text("name"),
        "range_m": range_m.round(),
        "way": way_name,
        "kills": kills,
        "dies": dies,
        "moves": lines,
        "default_moves": used_default,
        "warnings": warnings,
    });
    ctx.options.log_decision("drill_opens", opens);
    Ok((ball_id_text(&ship["ball_id"]), lines))
}

async fn verify_drill_duel_policy<'a>(
    client: &mut impl GhostClient,
    options: &'a RunOptions,
    warnings: &mut Vec<String>,
) -> Option<&'a crate::duel::DuelPolicy> {
    let policy = options.limits.duel_policy.as_deref()?;
    if !policy.has_identity_labels() {
        return Some(policy);
    }
    let ship_item_id = if policy.us_ship_item_id.is_some() {
        client
            .call("get_ship_state", json!({}))
            .await
            .ok()
            .and_then(|s| s["ship_item_id"].as_u64())
    } else {
        None
    };
    let fit_modules = if policy.us_fit_modules.is_some() {
        client
            .call("list_modules", json!({}))
            .await
            .ok()
            .map(|m| crate::duel::DuelPolicy::canonical_fit_modules(&m))
    } else {
        None
    };
    if let Some(reason) = policy.identity_mismatch(ship_item_id, fit_modules.as_deref()) {
        let is_other_hull = matches!(
            (policy.us_ship_item_id, ship_item_id),
            (Some(t), Some(c)) if t != c
        );
        let event = if is_other_hull { "duel_policy_other_hull" } else { "duel_policy_mismatch" };
        options.log_decision(
            event,
            json!({
                "reason": reason,
                "table_ship_item_id": policy.us_ship_item_id,
                "current_ship_item_id": ship_item_id,
                "table_modules": policy.us_fit_modules.as_ref().map(Vec::len),
                "current_modules": fit_modules.as_ref().map(Vec::len),
            }),
        );
        warnings.push(format!("{reason}; falling back to default moves"));
        return None;
    }
    Some(policy)
}

fn log_pilot_advisory(options: &RunOptions, pilot_id: u64, ship: &str, pilot_name: &str, warnings: &[String]) {
    if warnings.is_empty() {
        return;
    }
    options.log_decision(
        "pilot_attack_advisory",
        json!({"pilot": pilot_id, "ship": ship, "pilot_name": pilot_name, "warnings": warnings}),
    );
    options.say(&format!("ATTACK ADVISORY (pilot {pilot_id}): {}", warnings.join("; ")));
}

pub fn ship_type_label(ship: &Value) -> Option<&str> {
    ship["type_name"]
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| ship["name"].as_str().filter(|s| !s.trim().is_empty()))
}

/// Strict ROE gate: only NPC ships whose `type_name` (or non-empty `name`) matches `allowed_types`,
/// that nobody flies and that belong to nobody but a faction of the game may be targeted by `KiteDrill`.
pub fn is_allowed_drill_target(ship: &Value, allowed_types: &[String]) -> bool {
    let owned_by_a_faction = ship["owner_id"].as_u64().is_some_and(|id| FACTION_IDS.contains(&id));
    ship["npc"] == true
        && is_blank_field(ship, "pilot_name")
        && (is_blank_field(ship, "owner_name") || owned_by_a_faction)
        && ship_type_label(ship).is_some_and(|label| is_one_of(label, allowed_types))
}
/// Parameters for `execute_kite_drill`.
#[derive(Clone)]
pub struct KiteDrillParams<'a> {
    /// The guns to fire, as `weapon` of the step names them.
    pub weapon: ModuleTarget,
    /// Types of the NPC ships to shoot at. Frail Mycenas when empty.
    pub allowed_types: &'a [String],
    /// Exact name of one empty, resting ship of our own or of a friend to fly round without firing.
    pub ship: Option<&'a str>,
    pub target_ball_id: Option<&'a str>,
    pub max_shots: usize,
    pub max_kills: Option<u32>,
    /// The kinds to shoot at with the kills still wanted of each, when the mission counts them.
    pub kills_wanted: &'a BTreeMap<String, u32>,
    /// Whether the drill loots what its kills left.
    pub loot_kills: bool,
    /// How far away and how long after a kill, where the step does not ask for it by itself.
    pub loot_limits: Option<LootKills>,
    /// Whether the kills that it has not looted are left to the daemon, which then loots them.
    pub leaves_kills: bool,
    /// Room in the hold, in m3, that has to be free for a loot.
    pub room_m3: f64,
    /// The ship leaps away from a target closer than this. Without it, the ship stays where it is.
    pub min_range_m: Option<f64>,
    pub max_range_m: f64,
    /// The farthest target that the drill moves up to.
    pub move_up_m: f64,
    /// How long the drill watches for a target while none is in reach.
    pub watch: Duration,
    pub slug_speed_mps: f64,
    /// The drill ends when any other ship but a friend's is this close.
    pub abort_other_m: Option<f64>,
    /// Whether a lock by a target ends the drill, or only damage to the ship.
    pub break_on_lock: bool,
    /// Whether the aim follows the target's lead after each order to fire, until the gun shows its cooldown.
    pub follow_lead: bool,
    /// Whether every second slug leaves with the other aim than `follow_lead` gives.
    pub alternate_follow_lead: bool,
    /// How long after each order to fire the drill takes it that the slug leaves the gun, which it aims by.
    pub launch_s: f64,
    /// The other time to aim by, for the third and fourth of every four slugs.
    pub alternate_launch_s: Option<f64>,
    /// Whether the drill fires no slug and leaves the gun as it is.
    pub unarmed: bool,
    /// The fastest that the ship may fly for the drill to fire.
    pub max_ship_mps: f64,
    /// The speed to which the drill leaps across the line to its target before each slug.
    pub cross_mps: Option<f64>,
    /// How the ship moves round its target while it fires, by the lines of a strategy.
    pub moves: Option<ghost_world::strategy::Strategy>,
    pub offline_after: bool,
    /// The character number of one player to attack (`pilot_id` in `list_ships`), in place of NPC ships.
    pub pilot: Option<u64>,
    /// Autonomously pick one qualifying flying solo player target in view by the standing hunt rule.
    pub hunt_players: bool,
    /// Minimum hours played required for `hunt_players` (defaults to 20.0).
    pub min_hours: Option<f64>,
    /// Optional per-order hunt roster (`pilot_hours`, `creche_systems`, `never_attack`) merged with overlay.
    pub hunt: Option<&'a crate::step::HuntRoster>,
    /// Optional patrol lookouts to visit in order during `hunt_players`.
    pub lookouts: Option<&'a [crate::step::WreckLookout]>,
    /// Optional pack coordination (`members`, optional `self_name`, optional `job_id`) for `hunt_players`.
    pub pack: Option<&'a crate::step::HuntPack>,
    /// Keep hunting across passes until fuel, slugs, hull, or an order on the stack ends it.
    pub repeat: bool,
    /// Run one `wreck_round` over known wreck fields between passes when no targets qualify.
    pub between_wrecks: bool,
    /// When `pilot` is not in `list_ships` on an armed drill, switch to a qualifying solo target in view with verified duel-policy odds.
    pub opportunistic: bool,
    /// A drill against the one manned ship whose pilot agrees to each slug, in place of NPC ships.
    pub spar: Option<SparParams<'a>>,
}

/// A drill against one manned ship whose pilot agrees to each slug over gmind comms.
#[derive(Clone)]
pub struct SparParams<'a> {
    /// The peer on the roster of gmind comms who agrees for the target.
    pub with: &'a str,
    /// The target's pilot, as the game lists the ship.
    pub pilot: &'a str,
    /// The spar ends after this many hits.
    pub max_hits: usize,
    /// It ends when the target tells fewer hull points left than these.
    pub min_target_hull: f64,
    /// It ends after a slug that did more damage than this.
    pub max_slug_damage: f64,
}

/// How far from where the slug met a target that it destroyed the drill looks for what the target left.
pub use gmind_spec::kills::{LEFT_WITHIN_M, LootKills};

/// How far a Leap away from close raiders may take the ship, as shares of the drill's reach.
pub const LEAP_OUT_SHARES: [f64; 4] = [0.25, 0.5, 0.75, 1.0];

/// What makes a place that a Leap could take the ship to worse than another, the most first.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct Worth {
    /// The danger estimate would make the ship leave.
    pub must_leave: bool,
    /// A raider that could hit the ship stands closer than the drill leaps back from, so that it would leap again.
    pub is_close: bool,
    /// The target would be out of reach, or closer than the drill leaps back from.
    pub loses_target: bool,
    /// Hull points that the raiders would take on average.
    pub damage: f64,
}

impl Worth {
    /// How good `point` is to be at, with ships of the game at these places, the target at `target`, the distances
    /// that the drill leaps back from and reaches, and `raid_by` the danger estimate.
    pub fn at(
        point: Vec3,
        places: &[(NearbyShipSummary, Vec3)],
        target: Option<Vec3>,
        (min_m, max_m): (f64, f64),
        raid_by: &impl Fn(Vec<NearbyShipSummary>) -> Raid,
    ) -> Self {
        let from_there = places.iter().map(|(ship, at)| NearbyShipSummary { distance_m: norm(sub(*at, point)), ..ship.clone() });
        let raid = raid_by(from_there.collect());
        let is_close = raid.raiders.iter().any(|raider| raider.distance_m <= min_m);
        let loses_target = target.is_some_and(|at| !(min_m..=max_m).contains(&norm(sub(at, point))));
        Self { must_leave: raid.must_leave(), is_close, loses_target, damage: raid.damage }
    }
}

/// A target that the drill destroyed.
pub struct Kill {
    pub ball_id: Value,
    pub type_name: Value,
    /// Where the slug met it, which is where it left what it had.
    pub at: Vec3,
    pub since: Instant,
}

impl Kill {
    /// Why it is no longer, or not yet, to be looted from so far away.
    fn out_of_limits(&self, off_m: f64, limits: &LootKills) -> Option<String> {
        if off_m > limits.within_m {
            return Some(format!("it lies {:.0} km away, beyond the {:.0} km of `loot_kills`", off_m / 1e3, limits.within_m / 1e3));
        }
        let is_late = self.since.elapsed().as_secs_f64() > limits.within_s;
        is_late.then(|| format!("it is longer ago than the {:.0} s of `loot_kills`", limits.within_s))
    }

    /// What `drill_summary` tells of a kill that the drill left, and why.
    pub fn left(&self, why: &str) -> Value {
        json!({"ball_id": self.ball_id, "type_name": self.type_name, "at": self.at, "why": why})
    }
}
pub struct Shot {
    pub at: Instant,
    pub at_ms: u64,
    pub target: Value,
    pub sight: Sight,
    pub aim: Vec3,
    /// Time until the slug is at the target.
    pub flight_s: f64,
    /// Where the target was when the slug got there, from the first looks around then. The drill keeps its looks for a
    /// short while only, and may leap while the slug flies.
    pub seen: Option<Vec3>,
    /// Time of the game's last message before the shot, by its own clock.
    pub after: Option<f64>,
    /// Charges aboard before the shot.
    pub slugs: Option<f64>,
    /// What the game told of it.
    pub told: Option<Value>,
    /// Time until the weapon could fire again.
    pub ready_s: Option<f64>,
    /// Its `drill_shot` record but for `ready_s`, once the drill knows what it did.
    pub outcome: Option<Value>,
    /// Which slug of a spar it is.
    pub slug: Option<u32>,
    /// Whether the aim was to follow the target's lead until the slug left, and how it did where the drill turned it.
    pub follow_lead: bool,
    pub follows: Option<Value>,
    /// Which of the drill's guns fired it, after how many of the drill's Leaps, and from which firing spot.
    pub gun: usize,
    pub leaps: usize,
    pub spot: usize,
    /// How long after the order the drill took it that the slug would leave, which it aimed by.
    pub launch_s: f64,
    /// How old the look by which the drill aimed it was when it gave the order.
    pub look_age_s: f64,
    /// When the other slugs were fired whose hits the game's messages cannot tell from this one's.
    pub mixed_with: Vec<u64>,
}

/// A gun that the drill fires.
pub struct Weapon {
    pub module: ResolvedModule,
    /// Charges aboard for it, in it and in the hold, as the drill counted them after its last shot.
    pub slugs: Option<f64>,
    /// Whether it loads on an order of the drill, which it does until it can fire.
    pub loading: bool,
    /// Whether it is empty and nothing in the hold fits it.
    pub spent: bool,
    /// When it fired the shot whose cycle it is in, and whether a look since has shown it held up. It still reads ready
    /// just after the order, until the game starts the cycle.
    pub cycle: Option<(Instant, bool)>,
    /// How soon after a shot it could fire again, at the soonest that the drill has seen.
    pub ready_after_s: Option<f64>,
    /// Whether this held-beam weapon is currently firing via `fire_weapon` and needs `aim_weapon` / `stop_weapon`.
    pub beam_firing: bool,
    /// When the current beam firing session started.
    pub beam_started: Option<Instant>,
    /// Epoch timestamp (ms) when the current beam firing session started.
    pub beam_started_ms: Option<u64>,
    /// Target ship snapshot when the beam started firing.
    pub beam_target: Option<Value>,
    /// Last aim direction sent to this beam via `fire_weapon` or `aim_weapon`.
    pub beam_aim: Option<Vec3>,
    /// Number of successful `aim_weapon` updates sent during the current beam hold.
    pub beam_aim_updates: usize,
    /// Target range (m) when the beam started firing.
    pub beam_range_m: f64,
    /// Cumulative `drill.hits` when this beam hold began, to judge whether any hit landed during it.
    pub beam_hits_at_start: usize,
    /// Earliest instant to retry firing this beam after a cooldown, heat, energy, or battery-cap refusal.
    pub beam_retry_at: Option<Instant>,
    /// Whether a battery-cap refusal for this extra laser has already been logged.
    pub beam_skip_logged: bool,
}

impl Weapon {
    pub fn new(module: ResolvedModule) -> Self {
        Self {
            module,
            slugs: None,
            loading: false,
            spent: false,
            cycle: None,
            ready_after_s: None,
            beam_firing: false,
            beam_started: None,
            beam_started_ms: None,
            beam_target: None,
            beam_aim: None,
            beam_aim_updates: 0,
            beam_range_m: 0.0,
            beam_hits_at_start: 0,
            beam_retry_at: None,
            beam_skip_logged: false,
        }
    }
}

/// The shots at one target between two Leaps of the drill, against which a target that heals has the least time.
pub struct Burst {
    pub ball_id: Value,
    pub kind: Option<String>,
    pub leaps: usize,
    /// When the first and the last shot were fired.
    pub from_ms: u64,
    pub to_ms: u64,
    pub shots: usize,
    /// The damage of each hit, in order.
    pub damage: Vec<f64>,
}

impl Burst {
    pub fn record(&self) -> Value {
        json!({
            "target_ball_id": self.ball_id,
            "target_type": self.kind,
            "fired_ms": self.from_ms,
            "span_s": self.to_ms.saturating_sub(self.from_ms) as f64 / 1_000.0,
            "shots": self.shots,
            "hits": self.damage.len(),
            "damage": self.damage,
        })
    }
}

pub struct Drill<'a> {
    pub params: &'a KiteDrillParams<'a>,
    pub allowed_types: &'a [String],
    /// The guns to fire, each at its own pace, and the name of the first.
    pub weapons: Vec<Weapon>,
    pub weapon: String,
    /// True when the drill's weapons are held beams (`Cutting Laser`, `Needle`, or `fire_mode == "beam"`).
    pub is_beam: bool,
    /// Game-clock baseline timestamp (`list_game_messages` `time`) for draining dealt beam hits.
    pub beam_after: Option<f64>,
    /// The other guns of the name, which join the drill once the game shows them online.
    pub idle: Vec<ResolvedModule>,
    /// True when an armed non-spar drill started with every fitted gun of its name offline, so all loaded,
    /// generator-safe guns are brought online once a shootable target is confirmed in view.
    pub arm_all_offline: bool,
    pub capacitor_mj: f64,
    /// What the drill saw of the ship at its last look.
    pub snapshot: Option<SafetySnapshot>,
    /// The ship at which the target's pilot last agreed to a slug, in a spar.
    pub spar_ship: Option<Value>,
    /// The ball id of the ship that `params.pilot` flew when the drill locked on; a change of ship ends the drill.
    pub pilot_ship: Option<String>,
    /// Reason a `pilot` drill must end immediately without firing another slug.
    pub pilot_ended: Option<String>,
    /// The raiders close to the ship when the drill last judged where to be, by ball id in order.
    pub judged_close: Vec<String>,
    pub ship_mps: f64,
    /// When the drill last looked at its target, by a look of its own or of its eyes.
    pub sighted: Option<Instant>,
    /// Most recent sight taken for `(ball_id, sight)`, reused by `shoot_beams` when `Eyes` already
    /// refreshed it on its dedicated connection to stay well inside the 20 req/s wire budget.
    pub last_sight: Option<(Value, Sight)>,
    pub eyes: &'a Eyes,
    /// How far off the course of each look put a target [`AHEAD_S`] later, by kind.
    pub ahead: BTreeMap<String, Vec<f64>>,
    /// Since when the ship has flown no faster than it does without a Leap, as far as the drill has seen.
    pub slow_since: Option<Instant>,
    /// The ship to shoot at as `list_ships` gives it, where it was at the last looks, the ships of friends and the
    /// others.
    pub target: Option<Value>,
    pub track: Track,
    pub friends: Vec<Value>,
    pub others: Vec<Value>,
    /// The players' ships among them within a slug's reach, with the looks at each.
    pub passers: Passers,
    /// Ball ids of the targets passed over for a friend near the line of fire, which the drill takes again once it
    /// has passed over every target in reach.
    pub passed: Vec<Value>,
    /// How often a friend near the line of fire held a shot.
    pub held_for_friends: usize,
    /// Latest raised-shield reading that held opening fire on a player target.
    pub held_for_shield: Option<crate::shields::TargetShieldReading>,
    /// When the drill first started holding opening fire for a raised shield.
    pub shield_held_since: Option<Instant>,
    /// Whether `drill_shield_hold` has already been logged for the current shield hold.
    pub shield_hold_logged: bool,
    /// Ball ids of the targets in reach to which something blocks the line from where the ship stands, and what that is,
    /// until the drill moves round.
    pub blocked: Vec<(Value, String)>,
    /// How often the drill has moved round a target since a slug last hit, and which way. A slug that hits nothing tells
    /// of no clear line, and what no look shows may stand on every way round.
    pub rounds: usize,
    pub round_way: Option<Vec3>,
    /// The target of the last slugs that should have met it and brought no hit, and how many in a row.
    pub unmet: Option<(Value, usize)>,
    /// Monotonic firing-spot generation incremented whenever the ship relocates, so stale in-flight slugs
    /// from an earlier spot cannot corrupt the new spot's probe or unmet state.
    pub spot: usize,
    /// Whether at least one slug has hit a target since the drill started or moved to this spot.
    pub spot_proved: bool,
    /// Whether an unseen blocker has stopped on-target slugs since a slug last hit.
    pub unmet_blocked: bool,
    /// How many targets at this spot have been blocked by unmet on-target slugs without a hit.
    pub spot_unmet_blocks: usize,
    /// The targets to which a cast quote checked the line since the drill last went round, and the one of them to which
    /// the quote saw something in the way or could not be had: the drill fires one slug at a time at that one until one
    /// hits, and leaves it after the first that should have met it and brought no hit.
    pub quoted: Vec<Value>,
    pub doubted: Option<Value>,
    /// The missions on the daemon's stack when the drill began.
    pub stacked: Vec<String>,
    /// A mission that needs the ship and was put on the stack since then, for which the drill ends.
    pub yields_to: Option<String>,
    /// The ships of the kinds to shoot at that the game lists, nearest first, also those of which no kill is wanted.
    pub raiders: Vec<Value>,
    /// Ball ids of the targets to which the drill tried to move up since it last destroyed one or stopped short.
    pub tried_moving_up: Vec<Value>,
    /// How far away the target was that the ship last moved up to.
    pub moved_up_from_m: Option<f64>,
    /// The kills still wanted of each kind, when the mission counts them.
    pub still_wanted: BTreeMap<String, u32>,
    /// The kills whose leftovers the drill has not tried to loot, and how many it looted.
    pub unlooted: Vec<Kill>,
    pub looted: usize,
    /// The kills that a target kept the drill from, each with the target and why, and those targets, at which it
    /// shoots whether or not more kills of their kind are wanted.
    pub guarded: Vec<(Kill, Value, String)>,
    pub guards: Vec<Value>,
    /// The kills that it left for good, and why.
    pub left: Vec<(Kill, String)>,
    /// When the drill last had a target in reach, began or moved up, from which it watches for another.
    pub watch_from: Instant,
    /// Next directional-scan step (`0..10`) within `scan_order` for self-scanning when no target
    /// is listed.
    pub scan_cone: usize,
    /// Usefulness-ranked 10-cone sweep order for the current `Drill` sweep.
    pub scan_order: Option<[usize; 10]>,
    /// Online Directional Scanner module id when resolved, or `None` before resolution.
    pub scanner_id: Option<Value>,
    /// When the current non-blocking directional scan cone was issued, if one is running.
    pub scan_in_flight: Option<Instant>,
    /// Earliest time the next scan cone may be issued after a `NOT_ENOUGH_ENERGY` pause.
    pub scan_retry_at: Option<Instant>,
    /// Whether `Drill` has already attempted a cloak-breaking pulse for the current scan attempt.
    pub scan_cloak_broken: bool,
    /// Set if no online scanner/sensor is fitted or the game refused scanning during this drill.
    pub scan_unavailable: bool,
    /// When the drill last completed a 10-cone sweep while no target was listed.
    pub last_scan: Option<Instant>,
    /// Whether the ship can still back off.
    pub leaps: bool,
    pub leap_pulses: usize,
    /// Which way the last Leap across the line to the target went and from where, and how much longer than by the model
    /// the next one has to be for the speed across that the mission names.
    pub crossed: Option<(Vec3, Vec3)>,
    pub cross_gain: f64,
    /// How many slugs the guns have fired.
    pub slugs_fired: usize,
    /// When the first slug was ordered, and the first that hit, in ms since the epoch.
    pub first_shot_ms: Option<u64>,
    pub first_hit_ms: Option<u64>,
    /// The `drill_look` records of the looks at the target that the drill has yet to log.
    pub looks: Vec<Value>,
    /// Why the last attempts to fire failed, since a shot.
    pub misfires: Vec<String>,
    /// The times of the game's messages of hits that the drill has put down to its shots, which take them in the order
    /// that they come.
    pub claimed: Vec<f64>,
    /// The targets (and firing-spot generations) of the slugs on their way, one for each, and the targets in reach
    /// that those should destroy, which the drill leaves to them.
    pub on_way: Vec<(Value, usize)>,
    pub doomed: Vec<Value>,
    /// The most damage that destroyed a target of each kind, as the drill saw.
    pub destroyed_by: BTreeMap<String, f64>,
    pub bursts: Vec<Burst>,
    pub shots: usize,
    pub hits: usize,
    pub misses: usize,
    /// Consecutive resolved misses fired at the current target (resets to 0 on hit or target change).
    pub miss_streak: Option<(Value, u32)>,
    pub kills: u32,
    /// The targets that it destroyed, by ball id.
    pub killed: Vec<Value>,
    /// The targets that its slugs hit, each with when the last of those slugs was fired and where it met the target.
    pub last_hits: Vec<(Value, u64, Vec3)>,
    /// When the drill last read which ships the game lists, and the targets in reach that it listed before and no
    /// longer lists, which the drill has yet to look into.
    pub listed_at: Option<Instant>,
    pub dropped: Vec<Value>,
    pub damage: f64,
    /// The most damage that one shot did.
    pub hardest: f64,
    /// Whether this drill has a helm to steer once a named ship is confirmed at rest.
    pub has_helm: bool,
    /// Whether the named ship has been confirmed at rest.
    pub ship_at_rest: bool,
    /// Why the named ship in view was refused, if it was.
    pub ship_refused: Option<String>,
    /// How many move-up legs this `pilot` drill has flown to close on an out-of-range target.
    pub pilot_move_ups: u8,
    /// Fallback distance and cross-speed stats from looks when flying a named ship without `moves`.
    pub ship_flight: ShipFlight,
}

#[derive(Default)]
pub struct ShipFlight {
    pub min_distance_m: f64,
    pub max_distance_m: f64,
    pub cross_mps_sum: f64,
    pub looks: usize,
    pub within_20pct_s: f64,
    pub first_m: Option<f64>,
    pub last_at: Option<Instant>,
}

impl ShipFlight {
    pub fn record(&mut self, asked: Instant, distance_m: f64, cross_mps: f64) {
        if self.looks == 0 {
            self.min_distance_m = distance_m;
            self.max_distance_m = distance_m;
            self.first_m = Some(distance_m);
        } else {
            self.min_distance_m = self.min_distance_m.min(distance_m);
            self.max_distance_m = self.max_distance_m.max(distance_m);
            if let (Some(last), Some(first_m)) = (self.last_at, self.first_m)
                && first_m > 0.0
                && (distance_m - first_m).abs() <= 0.20 * first_m
            {
                self.within_20pct_s += asked.saturating_duration_since(last).as_secs_f64();
            }
        }
        self.cross_mps_sum += cross_mps;
        self.looks += 1;
        self.last_at = Some(asked);
    }

    pub fn summary(&self) -> Option<(f64, f64, f64, f64)> {
        (self.looks > 0).then(|| (self.min_distance_m, self.max_distance_m, self.cross_mps_sum / self.looks as f64, self.within_20pct_s))
    }
}

/// Aggregates least/greatest distance, mean cross speed, and seconds within 20% from `drill_moved` records.
pub fn moved_summary(records: &[Value]) -> Option<(f64, f64, f64, f64)> {
    let mut min_m = f64::INFINITY;
    let mut max_m = 0.0_f64;
    let mut cross_sum = 0.0;
    let mut looks = 0usize;
    let mut within_s = 0.0;
    for rec in records {
        let Some(n) = rec["looks"].as_u64().filter(|&n| n > 0) else { continue };
        let Some(least) = rec["distance_m"]["least"].as_f64() else { continue };
        let Some(most) = rec["distance_m"]["most"].as_f64() else { continue };
        let mean_cross = rec["mean_cross_mps"].as_f64().unwrap_or(0.0);
        min_m = min_m.min(least);
        max_m = max_m.max(most);
        cross_sum += mean_cross * n as f64;
        looks += n as usize;
        within_s += rec["within_20pct_s"].as_f64().unwrap_or(0.0);
    }
    (looks > 0).then(|| (min_m, max_m, cross_sum / looks as f64, within_s))
}

/// Executes `Step::KiteDrill`: brings the weapon online, shoots at one allowed NPC ship after the other
/// and logs a `drill_shot` for each shot. A drill that leaps back from a close target also moves up once to one
/// that the game lists out of reach, and once again after each kill when it goes by the kills still wanted of each
/// kind. It may loot what its kills left. Its targets may lock the ship and shoot at it. The first damage ends the
/// drill, as does danger from anyone else, and the ship gets away. The ships of friends, as the overlay and the
/// ship's tribe make them, neither end a drill nor hold it up, but it fires no shot that passes near one.
pub async fn execute_kite_drill(
    client: &mut impl GhostClient,
    params: &KiteDrillParams<'_>,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    let prev_in_fight = ctx.limits.in_fight;
    if (params.pilot.is_some() || params.hunt_players) && !params.unarmed {
        ctx.limits.in_fight = true;
    }
    let mut logged_summary = false;
    let res = execute_kite_drill_inner(client, params, ctx, &mut logged_summary).await;
    ctx.limits.in_fight = prev_in_fight;
    if !logged_summary && let Some(ref sink) = ctx.options.log {
        let ended = match &res {
            Ok(val) => val["why"]
                .as_str()
                .or_else(|| val["ended"].as_str())
                .unwrap_or("ended")
                .to_owned(),
            Err(err) => format!("{err:#}"),
        };
        let weapon_label = match &params.weapon {
            ModuleTarget::ByName(name) => name.clone(),
            ModuleTarget::ByType(by) => by.type_name.clone(),
            ModuleTarget::ById(id) => id.to_string(),
        };
        let mut summary = json!({
            "weapon": weapon_label,
            "guns": 0,
            "shots_fired": 0,
            "hits": 0,
            "misses": 0,
            "kills": 0,
            "damage": 0.0,
            "ended": ended,
        });
        if params.hunt_players {
            summary["hunt_players"] = json!(true);
        }
        if let Some(pilot_id) = params.pilot {
            summary["pilot"] = json!(pilot_id);
        }
        sink.write("decision", "drill_summary", summary);
    }
    res
}

async fn execute_kite_drill_inner(
    client: &mut impl GhostClient,
    params: &KiteDrillParams<'_>,
    ctx: &mut ExecContext<'_>,
    logged_summary: &mut bool,
) -> Result<Value> {
    if params.hunt_players && params.pilot.is_none() {
        return execute_hunt_players(client, params, ctx, logged_summary).await;
    }
    let mut params = params.clone();
    let (initial_pilot_ship, opens) = match params.pilot {
        Some(pilot_id) => match preflight_pilot(client, &params, pilot_id, ctx).await {
            Ok(found) => found,
            Err(err) if format!("{err:#}").contains("is not in list_ships") => {
                if params.opportunistic && !params.unarmed {
                    let mut fallback = params.clone();
                    fallback.pilot = None;
                    fallback.hunt_players = true;
                    fallback.watch = Duration::ZERO;
                    let empty = std::collections::HashSet::new();
                    match pick_hunt_target(client, &fallback, ctx, true, &empty, None).await? {
                        HuntPick::Picked { pilot_id: new_pid, ball_id, moves, .. } => {
                            ctx.options.log_decision(
                                "target_switch",
                                json!({
                                    "original_pilot": pilot_id,
                                    "new_pilot": new_pid,
                                    "ball_id": ball_id,
                                    "reason": "original target not in list_ships; switched to qualifying target in view",
                                }),
                            );
                            ctx.options.say(&format!(
                                "target switch: pilot {pilot_id} gone; engaging pilot {new_pid} in view"
                            ));
                            params.pilot = Some(new_pid);
                            if !moves.is_empty() {
                                params.moves = None;
                            }
                            (Some(ball_id), moves)
                        }
                        HuntPick::None { why, .. } => {
                            let reason = format!(
                                "pilot {pilot_id} is not in list_ships (opportunistic fallback found no qualifying target: {why})"
                            );
                            return Ok(json!({
                                "ended": "target_absent",
                                "why": reason,
                                "pilot": pilot_id,
                                "shots_fired": 0,
                                "kills": 0,
                            }));
                        }
                    }
                } else {
                    return Ok(json!({
                        "ended": "target_absent",
                        "why": format!("pilot {pilot_id} is not in list_ships"),
                        "pilot": pilot_id,
                        "shots_fired": 0,
                        "kills": 0,
                    }));
                }
            }
            Err(err) => return Err(err),
        },
        None => (None, Vec::new()),
    };
    run_drill_engagement(client, params, initial_pilot_ship, opens, ctx, logged_summary).await
}

/// Returns `true` when a new candidate is clearly better than the current hunt target:
/// friendly focus-fire raises odds, death risk is at least 15 percentage points lower,
/// or death risk is comparable (+5 pp) while win odds are at least 20 percentage points higher.
pub fn should_switch_hunt_target(
    current_loss: f64,
    current_win: f64,
    current_focus: bool,
    cand_loss: f64,
    cand_win: f64,
    cand_focus: bool,
) -> bool {
    if cand_focus && !current_focus {
        return true;
    }
    if cand_loss + 0.15 < current_loss {
        return true;
    }
    cand_loss <= current_loss + 0.05 && cand_win > current_win + 0.20
}

/// Checks whether an open-ended hunt should stop for fuel, slugs, hull, or a new mission on stack.
async fn hunt_stop_condition(
    client: &mut impl GhostClient,
    ctx: &ExecContext<'_>,
    stacked_before: &[String],
) -> Option<String> {
    if let Some(id) = new_mission_on_stack(ctx.options, stacked_before) {
        return Some(format!("mission \"{id}\" was put on the stack"));
    }
    let vitals = client.call("get_vitals", json!({})).await.ok();
    let ship_state = client.call("get_ship_state", json!({})).await.ok();
    if let Some(ref v) = vitals {
        let hull_dmg = v["hull_damage"].as_f64().unwrap_or(0.0);
        if hull_dmg > ctx.baseline_hull_damage + 1.0 {
            return Some(format!("hull damaged ({hull_dmg:.0} > baseline {:.0})", ctx.baseline_hull_damage));
        }
        let policy = &ctx.options.overlay.fuel;
        if (policy.bingo_enforced() || ctx.options.has_fuel_override())
            && let Some(fuel_kg) = crate::fuel::tank_fuel_kg(v)
        {
            let sys = ship_state.as_ref().and_then(|s| s["solar_system_id"].as_u64()).unwrap_or(0);
            let pos = ship_state.as_ref().and_then(|s| parse_vec3(&s["position"]));
            let cargo = client.call("list_cargo", json!({})).await.ok();
            let casts = ctx.options.effective_return_casts(Some(sys), pos);
            let hr = crate::fuel::compute_fuel_headroom(
                fuel_kg,
                cargo.as_ref(),
                policy.effective_per_cast_kg(),
                casts,
                ctx.options.effective_fuel_reserve_kg(),
            );
            if hr.below_bingo {
                return Some(format!(
                    "fuel below bingo floor (total {:.0} kg < {:.0} kg)",
                    hr.total_fuel_kg, hr.bingo_floor_kg
                ));
            }
        }
    }
    if let Some(min_slugs) = ctx.options.overlay.slugs.effective_min_slugs() {
        let modules = client.call("list_abilities", json!({})).await.ok();
        let cargo = client.call("list_cargo", json!({})).await.ok();
        if let Some(ref c) = cargo {
            let count = crate::slug_print::count_slugs_aboard(modules.as_ref(), c);
            if count.total < min_slugs {
                return Some(format!("slugs below floor ({} < {min_slugs})", count.total));
            }
        }
    }
    None
}

async fn execute_hunt_players(
    client: &mut impl GhostClient,
    params: &KiteDrillParams<'_>,
    ctx: &mut ExecContext<'_>,
    logged_summary: &mut bool,
) -> Result<Value> {
    let spots: Vec<Option<&crate::step::WreckLookout>> = match params.lookouts {
        Some(list) if !list.is_empty() => list.iter().map(Some).collect(),
        _ => vec![None],
    };
    let mut pack_coord = if let Some(pack_cfg) = params.pack {
        let resolved_self = if let Some(ref explicit) = pack_cfg.self_name
            && !explicit.trim().is_empty()
        {
            explicit.trim().to_owned()
        } else {
            let ship_name = client
                .call("get_ship_state", json!({}))
                .await
                .ok()
                .and_then(|s| s["ship_name"].as_str().map(|n| n.trim().to_owned()))
                .filter(|n| !n.is_empty());
            match ship_name {
                Some(name) => pack_cfg
                    .members
                    .iter()
                    .find(|m| m.trim().eq_ignore_ascii_case(&name))
                    .map(|m| m.trim().to_owned())
                    .unwrap_or(name),
                None => pack_cfg
                    .members
                    .first()
                    .map(|m| m.trim().to_owned())
                    .unwrap_or_default(),
            }
        };
        let job = pack_cfg
            .job_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("pack")
            .to_owned();
        Some(crate::hunt_pack::PackCoord::new(
            ctx.options.messenger.as_deref(),
            &pack_cfg.members,
            &resolved_self,
            job,
        ))
    } else {
        None
    };
    let stacked_before = stacked_ids(ctx.options);
    let mut total_shots: usize = 0;
    let mut total_hits: usize = 0;
    let mut total_misses: usize = 0;
    let mut total_kills: u32 = 0;
    let mut total_looted: usize = 0;
    let mut total_damage: f64 = 0.0;
    let mut engagements: Vec<Value> = Vec::new();
    let mut all_skips: Vec<String> = Vec::new();
    let mut last_why = String::new();
    let mut stop_reason: Option<String> = None;
    let mut last_decision_key: Option<String> = None;
    let mut last_picked: Option<(u64, f64, f64, bool)> = None;
    let mut announce_once = |options: &RunOptions, kind: &str, key: String, msg: String| {
        if last_decision_key.as_deref() != Some(key.as_str()) {
            last_decision_key = Some(key);
            options.log_decision("hunt_decision", json!({"kind": kind, "reason": &msg}));
            options.say(&msg);
        }
    };

    let mut pass_idx = 0usize;
    'hunt: loop {
        if params.repeat
            && let Some(why) = hunt_stop_condition(client, ctx, &stacked_before).await
        {
            announce_once(ctx.options, "stopped", format!("stop:{why}"), format!("hunt stopped: {why}"));
            stop_reason = Some(why);
            break 'hunt;
        }
        let pass_engagements_before = engagements.len();

        'lookouts: for (spot_idx, spot) in spots.iter().enumerate() {
            if (pass_idx > 0 || spot_idx > 0)
                && let Some(pc) = pack_coord.as_mut()
            {
                pc.reset_sweep();
            }
            if let Some(lookout) = spot {
                let spot_name = lookout
                    .name
                    .clone()
                    .unwrap_or_else(|| format!("lookout {}", spot_idx + 1));
                let ship_pos = client
                    .call("get_ship_state", json!({}))
                    .await
                    .ok()
                    .and_then(|s| parse_vec3(&s["position"]));
                let far = ship_pos.is_none_or(|here| norm(sub(lookout.point, here)) > crate::exec::wreck::DEFAULT_CAST_OVER_M);
                if far {
                    match on_heap(|| {
                        crate::exec::cast::cast_near(
                            client,
                            None,
                            Some(lookout.point),
                            None,
                            false,
                            ctx.baseline_hull_damage,
                            ctx.options,
                        )
                    })
                    .await
                    {
                        Ok(_) => {}
                        Err(err) if err.is::<crate::exec::escape::Interrupted>() => return Err(err),
                        Err(err) => {
                            let msg = format!("{spot_name}: {err:#}");
                            ctx.options.log_decision(
                                "hunt_lookout_skipped",
                                json!({"lookout": spot_name, "point": lookout.point, "reason": format!("{err:#}")}),
                            );
                            all_skips.push(msg);
                            continue;
                        }
                    }
                }
            }

            let mut tried_balls: std::collections::HashSet<String> = std::collections::HashSet::new();
            loop {
                if let Some(id) = new_mission_on_stack(ctx.options, &stacked_before) {
                    let why = format!("mission \"{id}\" was put on the stack");
                    announce_once(ctx.options, "stopped", format!("stop:{why}"), format!("hunt stopped: {why}"));
                    stop_reason = Some(why);
                    break 'hunt;
                }
                let remaining_shots = params.max_shots.saturating_sub(total_shots);
                if remaining_shots == 0 {
                    stop_reason = Some("all shots fired".to_owned());
                    break 'hunt;
                }
                let remaining_kills = params.max_kills.map(|cap| cap.saturating_sub(total_kills));
                if remaining_kills == Some(0) {
                    stop_reason = Some("enough targets destroyed".to_owned());
                    break 'hunt;
                }
                let mut look_params = params.clone();
                look_params.max_shots = remaining_shots;
                look_params.max_kills = remaining_kills;
                match pick_hunt_target(
                    client,
                    &look_params,
                    ctx,
                    false,
                    &tried_balls,
                    pack_coord.as_mut(),
                )
                .await?
                {
                    HuntPick::None { why, skips } => {
                        last_why = why;
                        for s in skips {
                            if !all_skips.contains(&s) {
                                all_skips.push(s);
                            }
                        }
                        break;
                    }
                    HuntPick::Picked { pilot_id, ball_id, moves, max_loss, min_win, friendly_focus } => {
                        let focus_note = if friendly_focus { " (focusing with friendly ship)" } else { "" };
                        let switched = last_picked.is_some_and(|(prev_pid, prev_loss, prev_win, prev_focus)| {
                            prev_pid != pilot_id
                                && should_switch_hunt_target(
                                    prev_loss,
                                    prev_win,
                                    prev_focus,
                                    max_loss,
                                    min_win,
                                    friendly_focus,
                                )
                        });
                        last_picked = Some((pilot_id, max_loss, min_win, friendly_focus));
                        if switched {
                            announce_once(
                                ctx.options,
                                "switched",
                                format!("switched:{pilot_id}:{ball_id}"),
                                format!("hunt switched to better target pilot {pilot_id} (ball {ball_id}){focus_note}"),
                            );
                        } else {
                            announce_once(
                                ctx.options,
                                "chose",
                                format!("chose:{pilot_id}:{ball_id}"),
                                format!("hunt chose pilot {pilot_id} (ball {ball_id}){focus_note}"),
                            );
                        }
                        let mut engage = look_params;
                        engage.pilot = Some(pilot_id);
                        let mut round_logged = false;
                        let round_res =
                            run_drill_engagement(client, engage, Some(ball_id.clone()), moves, ctx, &mut round_logged)
                                .await;
                        if round_logged {
                            *logged_summary = true;
                        }
                        match round_res {
                            Ok(mut out) => {
                                out["pilot"] = json!(pilot_id);
                                let shots = out["shots_fired"].as_u64().unwrap_or(0) as usize;
                                let hits = out["hits"].as_u64().unwrap_or(0) as usize;
                                let misses = out["misses"].as_u64().unwrap_or(0) as usize;
                                let kills = out["kills"].as_u64().unwrap_or(0) as u32;
                                let looted = out["looted"].as_u64().unwrap_or(0) as usize;
                                let damage = out["damage"].as_f64().unwrap_or(0.0);
                                let ended = out["ended"].as_str().unwrap_or("").to_owned();
                                total_shots += shots;
                                total_hits += hits;
                                total_misses += misses;
                                total_kills += kills;
                                total_looted += looted;
                                total_damage += damage;
                                engagements.push(out);
                                if kills == 0 {
                                    tried_balls.insert(ball_id.clone());
                                }
                                if let Some(pc) = pack_coord.as_mut()
                                    && kills > 0
                                    && let Ok(st) = client.call("get_ship_state", json!({})).await
                                    && let Some(sys_id) = st["solar_system_id"].as_u64()
                                {
                                    pc.announce_target_done(sys_id, pilot_id, ball_id, ended.clone())
                                        .await;
                                }
                                if ended.starts_with(BROKE_OFF)
                                    || ended.contains("was put on the stack")
                                    || ended.contains("does not fire")
                                    || ended.contains("stays \"")
                                {
                                    announce_once(
                                        ctx.options,
                                        "stopped",
                                        format!("stop:{ended}"),
                                        format!("hunt stopped: {ended}"),
                                    );
                                    stop_reason = Some(ended);
                                    break 'hunt;
                                }
                            }
                            Err(err) if err.is::<crate::exec::escape::Interrupted>() => return Err(err),
                            Err(err) => {
                                tried_balls.insert(ball_id);
                                let msg = format!("pilot {pilot_id}: {err:#}");
                                if !all_skips.contains(&msg) {
                                    all_skips.push(msg);
                                }
                            }
                        }
                    }
                }
            }
            if stop_reason.is_some() {
                break 'lookouts;
            }
        }

        if !params.repeat {
            break 'hunt;
        }
        pass_idx += 1;
        if engagements.len() == pass_engagements_before {
            if params.between_wrecks {
                announce_once(
                    ctx.options,
                    "between",
                    "between:wreck_round".to_owned(),
                    "hunt found no qualifying targets; running wreck_round in between".to_owned(),
                );
                let wreck_params = crate::exec::wreck::WreckRoundParams {
                    lookouts: None,
                    return_to: None,
                    room: None,
                    standoff_m: None,
                    refuel: Some(true),
                    fuel_floor_kg: None,
                    min_fd_per_min: None,
                    cast_over_m: None,
                    nearby_m: None,
                    scanner_id: None,
                    clear: None,
                };
                match Box::pin(crate::exec::wreck::execute_wreck_round(client, &wreck_params, ctx)).await {
                    Ok(_) => {}
                    Err(err) if err.is::<crate::exec::escape::Interrupted>() => return Err(err),
                    Err(err) => {
                        ctx.options.log_decision(
                            "hunt_between_error",
                            json!({"error": format!("{err:#}")}),
                        );
                    }
                }
            } else {
                let pause = params.watch.min(Duration::from_secs(15));
                ctx.watch(
                    client,
                    &["object_added", "ship_warped_in"],
                    pause,
                    "waiting for hunt target",
                )
                .await?;
            }
        }
    }

    if engagements.is_empty() {
        let why = if !last_why.is_empty() {
            last_why
        } else if !all_skips.is_empty() {
            all_skips.join("; ")
        } else {
            "no qualifying targets found".to_owned()
        };
        let mut out = json!({
            "hunt_players": true,
            "picked": null,
            "why": why,
            "skips": all_skips,
            "shots_fired": 0,
            "hits": 0,
            "kills": 0,
        });
        if let Some(pc) = pack_coord.as_ref() {
            out["pack_own_cones_scanned"] = json!(pc.own_cleared_count());
            out["pack_cones_covered"] = json!(pc.cleared_count());
        }
        return Ok(out);
    }

    if engagements.len() == 1 && params.lookouts.is_none() {
        let mut single = engagements.remove(0);
        single["hunt_players"] = json!(true);
        if let Some(pc) = pack_coord.as_ref() {
            single["pack_own_cones_scanned"] = json!(pc.own_cleared_count());
            single["pack_cones_covered"] = json!(pc.cleared_count());
        }
        return Ok(single);
    }

    let ended = stop_reason.unwrap_or_else(|| {
        if !last_why.is_empty() {
            format!("no more qualifying targets ({last_why})")
        } else {
            "hunt complete".to_owned()
        }
    });
    let mut summary = json!({
        "hunt_players": true,
        "shots_fired": total_shots,
        "hits": total_hits,
        "misses": total_misses,
        "kills": total_kills,
        "looted": total_looted,
        "damage": total_damage,
        "engagements": engagements,
        "ended": ended,
    });
    if let Some(pc) = pack_coord.as_ref() {
        summary["pack_own_cones_scanned"] = json!(pc.own_cleared_count());
        summary["pack_cones_covered"] = json!(pc.cleared_count());
    }
    if let Some(ref sink) = ctx.options.log {
        sink.write("decision", "hunt_summary", summary.clone());
    }
    Ok(summary)
}

fn new_mission_on_stack(options: &RunOptions, before: &[String]) -> Option<String> {
    stacked_ids(options)
        .into_iter()
        .find(|id| !before.contains(id))
}

async fn run_drill_engagement(
    client: &mut impl GhostClient,
    mut params: KiteDrillParams<'_>,
    initial_pilot_ship: Option<String>,
    opens: Vec<String>,
    ctx: &mut ExecContext<'_>,
    logged_summary: &mut bool,
) -> Result<Value> {
    ctx.unarmed = params.unarmed;
    ctx.drills = !params.unarmed && params.ship.is_none();
    let frail = ["Frail Mycena".to_owned()];
    if let Some(name) = params.ship {
        anyhow::ensure!(!name.trim().is_empty(), "kite_drill ship must not be empty");
        anyhow::ensure!(params.unarmed, "kite_drill with ship requires unarmed: true");
        anyhow::ensure!(params.allowed_types.is_empty(), "kite_drill cannot set both ship and types");
        anyhow::ensure!(params.spar.is_none(), "kite_drill cannot set both ship and spar");
        anyhow::ensure!(!params.loot_kills, "kite_drill with ship cannot set loot_kills");
        anyhow::ensure!(params.kills_wanted.is_empty(), "kite_drill with ship cannot set kills_wanted");
        anyhow::ensure!(params.target_ball_id.is_none(), "kite_drill cannot set both ship and target_ball_id");
    }
    let (weapons, idle, arm_all_offline, is_beam) = if params.ship.is_some() {
        let virtual_gun = ResolvedModule {
            module_id: Value::Null,
            type_name: "unarmed".into(),
            group_name: String::new(),
            online: false,
        };
        (vec![Weapon::new(virtual_gun)], Vec::new(), false, false)
    } else {
        let fitted = resolve_modules(client, &params.weapon).await.context("kite_drill weapon not fitted")?;
        let is_beam = fitted.first().is_some_and(|m| is_beam_weapon_name(&m.type_name));
        // Every gun of the name that is online, or else the first, which the drill switches on (and once a target is
        // confirmed in reach, every loaded, generator-safe fitted gun if all of them started offline, or for beams
        // whenever any extra beam is still offline, since `gun_power` does not auto-arm Cutting Lasers). Any other gun
        // joins once it comes online, as one does that a mission switched on just before. A spar fires one.
        let (mut online, mut idle): (Vec<_>, Vec<_>) = fitted.into_iter().partition(|module| module.online);
        let arm_all_offline = (online.is_empty() || is_beam)
            && !idle.is_empty()
            && !params.unarmed
            && params.spar.is_none();
        if online.is_empty() && !idle.is_empty() {
            online.push(idle.remove(0));
        }
        if params.spar.is_some() {
            (online, idle) = (online.into_iter().take(1).collect(), Vec::new());
        }
        (online.into_iter().map(Weapon::new).collect(), idle, arm_all_offline, is_beam)
    };
    let old_max_range_m = params.max_range_m;
    if !params.unarmed
        && params.ship.is_none()
        && let Some(reach_m) = drill_weapon_range_m(&weapons[0].module.type_name)
    {
        if params.max_range_m > reach_m {
            params.move_up_m = params.move_up_m.max(params.max_range_m);
            params.max_range_m = reach_m;
        }
        if let Some(min_m) = params.min_range_m.as_mut() {
            *min_m = min_m.min((reach_m - 2_000.0).max(0.0));
        }
    }
    let opens = if params.max_range_m < old_max_range_m && opens == default_pilot_attack_moves(old_max_range_m) {
        default_pilot_attack_moves(params.max_range_m)
    } else {
        opens
    };
    if params.moves.is_none() && !opens.is_empty() {
        params.moves = Some(helm::drill_strategy(&opens)?);
        // As for a drill with moves of its own, which keeps its distance by them and fires at any speed.
        (params.max_ship_mps, params.min_range_m, params.cross_mps) = (f64::INFINITY, None, None);
    }
    let params = &params;
    if params.ship.is_some()
        && ctx.limits.self_character_id.is_none()
        && let Ok(sheet) = client.call("get_character_sheet", json!({})).await
    {
        ctx.limits.self_character_id = character_id(&sheet["character_id"]);
    }
    let mut eyes = Eyes {
        sightings: ctx.limits.sightings.clone(),
        ..Eyes::default()
    };
    let link = client.beside().await.ok();
    let mut helm = match &params.moves {
        Some(moves) => {
            let (mut h, hlink) = helm_for(client, moves.clone(), params.max_range_m, link.is_some()).await?;
            if params.ship.is_some() {
                h.set_min_distance(NAMED_SHIP_MIN_M);
            }
            Some((h, hlink))
        }
        None => None,
    };
    let has_helm = helm.is_some();
    eyes.set_steers(has_helm && params.ship.is_none());
    let tau_s = match &helm {
        Some((h, _)) => h.tau_s(),
        None => coast_tau_s(client).await,
    };
    eyes.track.get_mut().coast_tau_s = Some(tau_s);
    let mut drill = Drill {
        params,
        allowed_types: if params.pilot.is_some() || params.spar.is_some() {
            &[]
        } else if params.allowed_types.is_empty() {
            &frail
        } else {
            params.allowed_types
        },
        weapon: weapons[0].module.type_name.clone(),
        weapons,
        is_beam,
        beam_after: None,
        idle,
        arm_all_offline,
        capacitor_mj: 0.0,
        snapshot: None,
        spar_ship: None,
        pilot_ship: initial_pilot_ship,
        pilot_ended: None,
        judged_close: Vec::new(),
        ship_mps: 0.0,
        sighted: None,
        last_sight: None,
        eyes: &eyes,
        ahead: BTreeMap::new(),
        slow_since: None,
        target: None,
        track: Track { coast_tau_s: Some(tau_s), ..Track::default() },
        friends: Vec::new(),
        others: Vec::new(),
        passers: Passers::default(),
        passed: Vec::new(),
        held_for_friends: 0,
        held_for_shield: None,
        shield_held_since: None,
        shield_hold_logged: false,
        blocked: Vec::new(),
        rounds: 0,
        round_way: None,
        unmet: None,
        spot: 0,
        spot_proved: false,
        unmet_blocked: false,
        spot_unmet_blocks: 0,
        quoted: Vec::new(),
        doubted: None,
        stacked: stacked_ids(ctx.options),
        yields_to: None,
        raiders: Vec::new(),
        tried_moving_up: Vec::new(),
        moved_up_from_m: None,
        still_wanted: params.kills_wanted.clone(),
        unlooted: Vec::new(),
        looted: 0,
        guarded: Vec::new(),
        guards: Vec::new(),
        left: Vec::new(),
        watch_from: Instant::now(),
        scan_cone: 0,
        scan_order: None,
        scanner_id: None,
        scan_in_flight: None,
        scan_retry_at: None,
        scan_cloak_broken: false,
        scan_unavailable: false,
        last_scan: None,
        leaps: true,
        leap_pulses: 0,
        crossed: None,
        cross_gain: 1.0,
        slugs_fired: 0,
        first_shot_ms: None,
        first_hit_ms: None,
        looks: Vec::new(),
        misfires: Vec::new(),
        claimed: Vec::new(),
        on_way: Vec::new(),
        doomed: Vec::new(),
        destroyed_by: BTreeMap::new(),
        bursts: Vec::new(),
        shots: 0,
        hits: 0,
        misses: 0,
        miss_streak: None,
        kills: 0,
        killed: Vec::new(),
        last_hits: Vec::new(),
        listed_at: None,
        dropped: Vec::new(),
        damage: 0.0,
        hardest: 0.0,
        has_helm,
        ship_at_rest: false,
        ship_refused: None,
        pilot_move_ups: 0,
        ship_flight: ShipFlight::default(),
    };
    if let Some(ref id) = drill.pilot_ship {
        ctx.limits.spars_with = Some(id.clone());
        ctx.options.progress.set(&json!({"spars_with": id}));
    }
    let flown = async {
        match &params.spar {
            Some(spar) => on_heap(|| drill.spar(client, spar, ctx)).await,
            None => on_heap(|| drill.run(client, ctx)).await,
        }
    };
    let ended = on_heap(|| eyes.look_during(link, helm.as_mut(), flown)).await;
    // On the drill's own connection, which no order of the helm may have been cut off on.
    if let Some((helm, _)) = helm.as_mut() {
        helm.let_go(client).await;
        eyes.moved.borrow_mut().append(&mut helm.records);
    }
    let circle_stats = params.ship.and_then(|_| moved_summary(&eyes.moved.borrow()).or_else(|| drill.ship_flight.summary()));
    drill.log_moved(ctx);
    if params.pilot.is_some() {
        ctx.limits.spars_with = None;
        let mut so_far = ctx.options.progress.value();
        if let Some(map) = so_far.as_object_mut() {
            map.remove("spars_with");
        }
        let ship_changed = drill.pilot_ended.as_deref().is_some_and(|s| s.contains("changed ship"))
            || match &ended {
                Ok(why) => why.contains("changed ship"),
                Err(e) => format!("{e:#}").contains("changed ship"),
            };
        if so_far.get("breaks_off_from").is_none()
            && drill.held_for_shield.is_none()
            && (drill.shots > 0 || ship_changed)
            && !params.unarmed
            && ctx.limits.max_death_chance < 1.0
            && ctx.options.when_attacked() == crate::duel::WhenAttacked::Leave
            && let Some(ref ship_id) = drill.pilot_ship
        {
            let alive = match client.call("list_ships", json!({})).await {
                Ok(listed) => listed["ships"].as_array().is_none_or(|ships| {
                    ships.iter().any(|ship| ball_id_text(&ship["ball_id"]).as_deref() == Some(ship_id.as_str()))
                }),
                Err(_) => true,
            };
            if alive {
                so_far["breaks_off_from"] = json!(ship_id);
            }
        }
        ctx.options.progress.set(&so_far);
    }
    if params.offline_after && !params.unarmed {
        let mut offlined = Vec::new();
        for weapon in &drill.weapons {
            if client
                .call("set_module_online", json!({"module_id": weapon.module.module_id, "online": false}))
                .await
                .is_ok()
            {
                offlined.push(weapon.module.module_id.clone());
            }
        }
        if !offlined.is_empty() {
            ctx.options.gun_power.note(&offlined, false);
        }
    }
    let mut summary = json!({
        "weapon": drill.weapon,
        "guns": if params.ship.is_some() { 0 } else { drill.weapons.len() },
        "shots_fired": drill.shots,
        "hits": drill.hits,
        "first_shot_ms": drill.first_shot_ms,
        "first_hit_ms": drill.first_hit_ms,
        "misses": drill.misses,
        "kills": drill.kills,
        "damage": drill.damage,
        "leap_pulses": drill.leap_pulses,
        "moved_up_from_m": drill.moved_up_from_m,
        "held_for_friends": drill.held_for_friends,
        "bursts": drill.bursts.iter().map(Burst::record).collect::<Vec<_>>(),
        "ahead_4s": drill.ahead.iter().map(|(kind, off_m)| (kind.clone(), off_record(off_m))).collect::<serde_json::Map<_, _>>(),
        "ended": match &ended { Ok(why) => why.clone(), Err(err) => format!("{err:#}") },
    });
    if params.unarmed {
        summary["unarmed"] = json!(true);
    }
    if drill.shots == 0
        && let Some(ref reading) = drill.held_for_shield
    {
        summary["held_for_shield"] = json!(reading);
    }
    if let Some(ship) = params.ship {
        summary["ship"] = json!(ship);
        if let Some((min_distance_m, max_distance_m, mean_cross_mps, within_20pct_s)) = circle_stats {
            summary["min_distance_m"] = json!(min_distance_m);
            summary["max_distance_m"] = json!(max_distance_m);
            summary["mean_cross_mps"] = json!(mean_cross_mps);
            summary["within_20pct_s"] = json!(within_20pct_s);
        }
    }
    if !params.kills_wanted.is_empty() {
        summary["kills_wanted"] = json!(drill.still_wanted);
    }
    if params.loot_kills {
        summary["looted"] = json!(drill.looted);
        let guarded = drill.guarded.iter().map(|(kill, _, why)| kill.left(why));
        let untried = drill.unlooted.iter().map(|kill| kill.left("the drill ended first"));
        let left = drill.left.iter().map(|(kill, why)| kill.left(why));
        summary["left"] = json!(left.chain(guarded).chain(untried).collect::<Vec<_>>());
    }
    drill.hand_over_kills(client).await;
    if let Some(ref sink) = ctx.options.log {
        sink.write("decision", "drill_summary", summary.clone());
        *logged_summary = true;
    }
    let why = ended?;
    if drill.shots == 0 && drill.held_for_shield.is_some() {
        return Ok(summary);
    }
    if drill.shots == 0 && !why.starts_with(BROKE_OFF) {
        bail!("kite_drill fired 0 shots: {why}");
    }
    Ok(summary)
}

/// The helm of a drill that moves by `moves`, with a connection of its own for its orders, where the drill's eyes have one
/// for their looks, by which it flies, as `has_eyes` says.
pub async fn helm_for<G: GhostClient>(
    client: &mut G,
    moves: ghost_world::strategy::Strategy,
    reach_m: f64,
    has_eyes: bool,
) -> Result<(Helm, G::Beside)> {
    anyhow::ensure!(has_eyes, "a drill that moves needs a connection of its own for its looks at the target");
    let helm = helm_of(client, moves, reach_m).await?;
    let link = client.beside().await.context("a drill that moves needs a connection of its own for its orders")?;
    Ok((helm, link))
}

/// A helm that flies `moves` with the ship's Leap, by the ship's rules of flight, where its guns reach `reach_m`.
pub async fn helm_of(client: &mut impl GhostClient, moves: ghost_world::strategy::Strategy, reach_m: f64) -> Result<Helm> {
    let ship = client.call("get_ship_state", json!({})).await?["ball_id"].as_str().map(str::to_owned);
    let leap = crate::resolve::resolve_usable_leap_id(client, ship.as_deref()).await;
    let leap = leap.context("moving by a strategy needs a Leap")?;
    let cached_leap_mps = client
        .kept()
        .and_then(|kept| kept.leap.clone())
        .filter(|(id, _)| Some(id.as_str()) == ship.as_deref())
        .map(|(_, mps)| mps);
    let cached_online_leaps = client
        .kept()
        .and_then(|kept| kept.online_leaps.clone())
        .filter(|(id, ids)| Some(id.as_str()) == ship.as_deref() && !ids.is_empty())
        .map(|(_, ids)| ids.len());
    let (leap_mps, online_leaps) = match (cached_leap_mps, cached_online_leaps) {
        (Some(mps), Some(n)) => (mps, n),
        (mps_opt, n_opt) => {
            let parsed = parse_fitted_modules(&client.call("list_modules", json!({})).await.unwrap_or_default());
            (
                mps_opt.unwrap_or(parsed.estimated_leap_speed_mps),
                n_opt.unwrap_or(parsed.online_leap_engines.max(1)),
            )
        }
    };
    let stats = client.call("get_ship_stats", json!({})).await?;
    let flyer = helm::flyer(&stats, leap_mps).context("the ship's mass is not known, by which it moves by a strategy")?;
    let leap_mw = ghost_world::leap::leaps_drain_mw(online_leaps);
    Ok(Helm::new(moves, reach_m, leap, flyer).with_leap_mw(leap_mw))
}

/// How fast the Leap of the ship `ship` goes: as the client measured it, or else as the fitted modules have it.
pub async fn leap_speed_mps(client: &mut impl GhostClient, ship: Option<&str>) -> f64 {
    let measured = client.kept().and_then(|kept| kept.leap.clone()).filter(|(id, _)| Some(id.as_str()) == ship);
    match measured {
        Some((_, leap_mps)) => leap_mps,
        None => parse_fitted_modules(&client.call("list_modules", json!({})).await.unwrap_or_default()).estimated_leap_speed_mps,
    }
}

impl Drill<'_> {
    /// Shoots until there is a reason to end, which it returns, and then counts and logs the shots still on their way
    /// (or releases any active held beams with `stop_weapon`), with what is known of them by then.
    pub async fn run(
        &mut self,
        client: &mut impl GhostClient,
        ctx: &mut ExecContext<'_>,
    ) -> Result<String> {
        if self.is_beam {
            let ended = on_heap(|| self.shoot_beams(client, ctx)).await.map(|why| self.broke_off(ctx).unwrap_or(why));
            self.stop_all_beams(client, "drill ended", ctx).await;
            self.drain_beam_messages(client, ended.is_ok(), ctx).await;
            self.credit_beam_late_kills(ctx);
            return ended;
        }
        let mut pending = Vec::new();
        let ended = on_heap(|| self.shoot(client, &mut pending, ctx)).await.map(|why| self.broke_off(ctx).unwrap_or(why));
        self.log_rest(client, &mut pending, ended.is_ok(), ctx).await;
        ended
    }

    /// Ends the drill if a line of its moves has said to leave.
    pub fn broke_off(&self, ctx: &mut ExecContext<'_>) -> Option<String> {
        let (ball_id, line, distance_m) = self.eyes.breaks_off.borrow_mut().take()?;
        Some(self.break_off(&ball_id, &line, distance_m, ctx))
    }

    /// Ends the drill by the line `line` of its moves that says to leave, with the target `ball_id` `distance_m` away, and
    /// leaves the ship to the escape: the step's progress names the target, from which the daemon gets the ship away. The
    /// step is done then, as one that failed would fly again after the escape.
    pub fn break_off(&self, ball_id: &Value, line: &str, distance_m: f64, ctx: &mut ExecContext<'_>) -> String {
        let id = ball_id_text(ball_id).unwrap_or_default();
        ctx.limits.spars_with = None;
        let mut so_far = ctx.options.progress.value();
        if let Some(kept) = so_far.as_object_mut() {
            kept.remove("spars_with");
        }
        if self.params.ship.is_none() && !id.is_empty() {
            if !so_far.is_object() {
                so_far = json!({});
            }
            so_far["breaks_off_from"] = json!(id);
        }
        ctx.options.progress.set(&so_far);
        let record = json!({"target_ball_id": id, "line": line, "distance_m": distance_m.round()});
        ctx.options.log_decision("drill_break_off", record);
        format!("{BROKE_OFF} from {id} by its moves: {line}")
    }

    pub fn refuse_ship(&mut self, why: String) {
        self.ship_refused.get_or_insert(why);
        self.ship_at_rest = false;
        self.target = None;
        self.eyes.set_steers(false);
        self.eyes.watch(None);
    }

    /// Shoots until there is a reason to end, which it returns. `pending` holds the shots whose records it has not logged.
    pub async fn shoot(
        &mut self,
        client: &mut impl GhostClient,
        pending: &mut Vec<Shot>,
        ctx: &mut ExecContext<'_>,
    ) -> Result<String> {
        let vitals = client.call("get_vitals", json!({})).await?;
        ctx.baseline_hull_damage = vitals["hull_damage"].as_f64().unwrap_or(0.0);
        let weapon = self.weapon.clone();
        loop {
            self.eyes.set_fires(false);
            if let Some(why) = self.broke_off(ctx) {
                return Ok(why);
            }
            let settled = on_heap(|| self.settle(client, pending, ctx)).await?;
            if let Some(why) = self.broke_off(ctx) {
                return Ok(why);
            }
            if let Some(why) = settled {
                return Ok(format!("the {weapon} stays \"{why}\""));
            }
            if let Some(why) = self.pilot_ended.take() {
                return Ok(why);
            }
            if let Some(why) = self.ship_refused.take() {
                self.eyes.set_steers(false);
                self.eyes.watch(None);
                self.eyes.let_go_first().await;
                return Ok(why);
            }
            if let Some(id) = self.yields_to.take() {
                return Ok(format!("mission \"{id}\" was put on the stack"));
            }
            if self.misfires.len() >= MISFIRES {
                return Ok(format!("the {weapon} does not fire: {}", self.misfires.join("; ")));
            }
            let done = if self.shots >= self.params.max_shots.max(1) {
                Some("all shots fired")
            } else {
                self.has_enough_kills().then_some("enough targets destroyed")
            };
            if let Some(why) = done {
                self.eyes.set_steers(false);
                self.eyes.let_go_first().await;
                if let Some(why) = self.broke_off(ctx) {
                    return Ok(why);
                }
                if self.loot_next(client, ctx).await? {
                    continue;
                }
                return Ok(why.into());
            }
            let near = self.params.abort_other_m.unwrap_or(0.0);
            if let Some(ship) = self.others.iter().find(|ship| within(ship, near)) {
                let label = ship_type_label(ship).unwrap_or("another ship");
                return Ok(format!("{label} within {:.0} km", near / 1000.0));
            }
            if self.params.ship.is_none() && self.leap_out(client, ctx).await? {
                continue;
            }
            if let Some((ball_id, unmet)) = self.take_unmet_reached() {
                let what = format!("what no look shows: {} that should have met the target hit nothing", slugs(unmet));
                self.doubted = None;
                self.block_beside(client, ball_id, unmet, what, ctx).await;
                continue;
            }
            if self.target.is_none() {
                self.eyes.let_go_first().await;
                if let Some(why) = self.broke_off(ctx) {
                    return Ok(why);
                }
                // A target that kept it from a kill and has gone keeps it from none, now that the drill knows what its
                // slugs did.
                self.guards.retain(|guard| self.raiders.iter().any(|ship| ship["ball_id"] == *guard));
                if self.loot_next(client, ctx).await? {
                    continue;
                }
                if let Some((_, what)) = self.blocked.first().cloned() {
                    if self.go_round(client, ctx).await? {
                        continue;
                    }
                    return Ok(format!("line blocked by {what}"));
                }
                if self.params.ship.is_none()
                    && let Some((from_m, point)) = self.plan_move_up(client, ctx).await
                {
                    self.move_up(client, from_m, point, ctx).await?;
                    continue;
                }
                if self.watch_from.elapsed() < self.params.watch {
                    self.scan_or_wait_without_target(client, ctx).await?;
                    continue;
                }
                let reach_km = self.params.max_range_m / 1000.0;
                if let Some(pilot_id) = self.params.pilot {
                    return Ok(format!("pilot {pilot_id} is not within {reach_km:.0} km"));
                }
                if let Some(name) = self.params.ship {
                    return Ok(format!("{NO_SHIP} \"{name}\" within {reach_km:.0} km"));
                }
                let types: Vec<_> = self.allowed_types.iter().filter(|kind| self.wants_kind(kind)).collect();
                return Ok(format!("{NO_TARGET} {types:?} within {reach_km:.0} km"));
            }
            if self.shield_hold_logged
                && self.shots == 0
                && !self.params.unarmed
                && let Some(pilot_id) = self.params.pilot
                && let Some(feed) = &ctx.limits.shield_feed
                && let Some(ref target) = self.target
            {
                let ship_name = target["name"].as_str().unwrap_or("");
                let reading = feed.lookup_fresh(pilot_id, ship_name, now_ms());
                if reading.state.is_raised() {
                    let summary = reading.summary();
                    let since = *self.shield_held_since.get_or_insert_with(Instant::now);
                    self.held_for_shield = Some(reading);
                    if self.params.watch.is_zero() || since.elapsed() >= self.params.watch {
                        return Ok(format!("target shield is {summary} (held fire)"));
                    }
                    self.eyes.set_fires(false);
                    wait_for(client, &[], LOOK).await;
                    continue;
                }
            }
            if self.arm_all_offline {
                self.arm_all_offline = false;
                let wanted: Vec<ResolvedModule> = self
                    .weapons
                    .iter()
                    .map(|w| w.module.clone())
                    .chain(self.idle.iter().cloned())
                    .collect();
                let why = if self.params.pilot.is_some() {
                    "pilot drill passed checks"
                } else {
                    "a drill starts with guns offline"
                };
                let armed = crate::exec::gun_power::arm_drill_weapons(client, &wanted, ctx.options, why).await;
                if !armed.is_empty() {
                    let (joined, rest): (Vec<_>, Vec<_>) =
                        std::mem::take(&mut self.idle).into_iter().partition(|m| armed.contains(&m.module_id));
                    self.idle = rest;
                    self.weapons.extend(joined.into_iter().map(Weapon::new));
                }
            }
            if self.params.moves.is_some() {
                // No slug leaves during a Leap, and right after one the game may show the ship faster than it moves.
                match self.eyes.hold_leaps().await {
                    (false, _) => continue,
                    (true, true) => self.wait_for_true_state(client).await,
                    (true, false) => {}
                }
                if let Some(why) = self.broke_off(ctx) {
                    return Ok(why);
                }
            }
            let Some(sight) = self.sight(client).await.filter(|sight| sight.course.is_some()) else {
                continue;
            };
            if self.back_off(client, &sight, ctx).await {
                continue;
            }
            let sight = match self.params.cross_mps {
                Some(cross_mps) => match self.cross(client, &sight, cross_mps, ctx).await {
                    Ok(Some(sight)) => sight,
                    Ok(None) => continue,
                    Err(why) => return Ok(why),
                },
                None => sight,
            };
            // The game answers a look at a ship that it has removed with where that ship was, but lists it no more. A drill
            // that has not read the list within a look, as during a Leap across, reads it again and fires at no target that
            // the game no longer lists.
            let sight = if self.listed_at.is_none_or(|at| at.elapsed() >= LOOK) {
                let aimed_at = self.target.as_ref().map(|target| target["ball_id"].clone());
                on_heap(|| self.look(client, ctx)).await?;
                if let Some(why) = self.pilot_ended.take() {
                    return Ok(why);
                }
                if self.yields_to.is_some() || self.target.as_ref().map(|target| &target["ball_id"]) != aimed_at.as_ref() {
                    continue;
                }
                // The ship has moved on meanwhile, fast after a Leap.
                match self.sight(client).await.filter(|sight| sight.course.is_some()) {
                    Some(sight) => sight,
                    None => continue,
                }
            } else {
                sight
            };
            if self.params.ship.is_none() {
                let Some(ways) = self.ways(&sight) else {
                    let why = if sight.course.is_some() { "the target is too fast to hit" } else { "the target's course is not known" };
                    return Ok(why.into());
                };
                match self.passes_players(client, &ways).await {
                    Ok(true) => {}
                    Ok(false) => continue,
                    Err(why) => return Ok(why),
                }
                let ball_id = self.target.as_ref().map_or(Value::Null, |target| target["ball_id"].clone());
                if let Some(what) = slug_blocker(&sight, ctx.options) {
                    self.block(ball_id, what, ctx);
                    continue;
                }
                if let Some(what) = blocker(client, &ball_id, norm(sub(sight.target, sight.ship))).await {
                    self.block(ball_id, what, ctx);
                    continue;
                }
                let stands = sight.course.is_some_and(|course| norm(course.velocity) < STILL_MPS);
                if stands && !self.quoted.contains(&ball_id) {
                    self.quote_line(client, ball_id, &sight, ctx).await;
                }
            }
            if let Some(why) = self.broke_off(ctx) {
                return Ok(why);
            }
            match self.fire_volley(client, pending, ctx).await {
                Ok(0) => {
                    if let Some(why) = self.pilot_ended.take().or_else(|| self.broke_off(ctx)) {
                        return Ok(why);
                    }
                    if self.target.is_some() {
                        self.eyes.set_fires(false);
                        let pace = if self.shield_hold_logged { LOOK } else { SOON.min(ctx.options.poll_interval) };
                        wait_for(client, &[], pace).await;
                    }
                }
                Ok(_) => {}
                Err(why) => return Ok(why),
            }
        }
    }

    /// Counts and logs the shots of `pending` that are left once the drill has stopped waiting for its guns, with what is
    /// known of them by then.
    pub async fn log_rest(
        &mut self,
        client: &mut impl GhostClient,
        pending: &mut Vec<Shot>,
        stayed: bool,
        ctx: &ExecContext<'_>,
    ) {
        for mut fired in std::mem::take(pending) {
            if fired.outcome.is_some() || self.judge(client, &mut fired, stayed).await {
                fired.log(ctx.options.log.as_ref());
            }
        }
    }

    /// Runs one directional-scan cone step or waits `LOOK` while watching an empty grid.
    async fn scan_or_wait_without_target(
        &mut self,
        client: &mut impl GhostClient,
        ctx: &mut ExecContext<'_>,
    ) -> Result<()> {
        let remaining = self.params.watch.saturating_sub(self.watch_from.elapsed());
        if self.scan_cone >= 10 && self.last_scan.is_some_and(|at| at.elapsed() >= DRILL_RESCAN_MIN) {
            self.scan_cone = 0;
            self.scan_order = None;
        }
        if self.raiders.is_empty()
            && self.params.spar.is_none()
            && self.params.ship.is_none()
            && !self.scan_unavailable
            && self.scan_cone < 10
            && remaining >= Duration::from_secs(2)
        {
            if let Some(started) = self.scan_in_flight {
                if started.elapsed() >= crate::exec::scan::SCAN_LONGEST {
                    self.scan_in_flight = None;
                    self.scan_cone += 1;
                    if self.scan_cone >= 10 {
                        self.last_scan = Some(Instant::now());
                    }
                }
            } else if self.scan_retry_at.is_none_or(|at| Instant::now() >= at) {
                self.scan_retry_at = None;
                if self.scanner_id.is_none() {
                    match client.call("list_modules", json!({})).await {
                        Ok(modules) => {
                            if let Some(id) = crate::exec::scan::online_scanner_id(&modules) {
                                self.scanner_id = Some(id);
                            } else {
                                self.scan_unavailable = true;
                            }
                        }
                        Err(_) => self.scan_unavailable = true,
                    }
                }
                if let Some(scanner) = self.scanner_id.clone() {
                    let order = match self.scan_order {
                        Some(o) => o,
                        None => {
                            let ranked = crate::exec::scan::gather_scan_cone_ranking(
                                client,
                                ctx,
                                self.snapshot.as_ref().map(|s| s.solar_system_id),
                                self.snapshot.as_ref().and_then(|s| s.position),
                                &[],
                            )
                            .await;
                            self.scan_order = Some(ranked);
                            ranked
                        }
                    };
                    let cone_idx = order[self.scan_cone];
                    let _ = crate::exec::flight::ensure_uncloaked(client, ctx, "kite_drill scan").await?;
                    let _ = client.wait_event(&[], Duration::ZERO).await;
                    let dirs = crate::exec::scan::all_around_directions();
                    let [x, y, z] = dirs[cone_idx];
                    let cone = json!({
                        "module_id": scanner,
                        "angle": crate::exec::scan::CONE_ANGLE_DEG,
                        "x": x,
                        "y": y,
                        "z": z,
                    });
                    let scan_ordered = Instant::now();
                    match client.call("directional_scan", cone).await {
                        Ok(_) => {
                            self.scan_in_flight = Some(scan_ordered);
                            ctx.options.log_decision(
                                "drill_scan",
                                json!({
                                    "why": "kite_drill",
                                    "cone": cone_idx + 1,
                                    "cone_aim": [x, y, z],
                                }),
                            );
                        }
                        Err(err) if format!("{err:#}").to_ascii_lowercase().contains("busy") => {
                            self.scan_in_flight = Some(scan_ordered);
                        }
                        Err(err) => {
                            let err_text = format!("{err:#}");
                            let within = scan_ordered.elapsed().min(crate::exec::scan::SCAN_LONGEST);
                            let retried = if !self.scan_cloak_broken
                                && crate::exec::flight::is_cloak_refusal(client, Some(&err_text), within).is_some()
                            {
                                self.scan_cloak_broken = true;
                                crate::exec::flight::break_cloak(
                                    client,
                                    ctx,
                                    "kite_drill scan refused while cloaked",
                                )
                                .await?
                            } else {
                                false
                            };
                            if retried {
                                self.scan_retry_at = Some(Instant::now());
                            } else {
                                self.scan_unavailable = true;
                                ctx.options.log_decision(
                                    "drill_scan",
                                    json!({"why": "kite_drill", "cone": self.scan_cone + 1, "refused": err_text}),
                                );
                            }
                        }
                    }
                }
            }
        }
        if let Some(started) = self.scan_in_flight {
            if let Ok(Some(ev)) = client.wait_event(&["scan_finished"], LOOK).await
                && ev["event"] == "scan_finished"
            {
                self.scan_in_flight = None;
                let within = started.elapsed().min(crate::exec::scan::SCAN_LONGEST);
                let is_energy = ev["payload"]["outcome"] == "failed"
                    && ev["payload"]["reason"] == "NOT_ENOUGH_ENERGY";
                if is_energy {
                    self.scan_retry_at =
                        Some(Instant::now() + up_to(Duration::from_secs(4), ctx.options.poll_interval));
                } else if let Err(err) = gmind_nav::exec::scan::check_scan_within(client, &ev, within) {
                    let err_text = format!("{err:#}");
                    let retried = if !self.scan_cloak_broken
                        && crate::exec::flight::is_cloak_refusal(client, Some(&err_text), within).is_some()
                    {
                        self.scan_cloak_broken = true;
                        crate::exec::flight::break_cloak(
                            client,
                            ctx,
                            "kite_drill scan refused while cloaked",
                        )
                        .await?
                    } else {
                        false
                    };
                    if retried {
                        self.scan_retry_at = Some(Instant::now());
                    } else {
                        self.scan_unavailable = true;
                        ctx.options.log_decision(
                            "drill_scan",
                            json!({"why": "kite_drill", "cone": self.scan_cone + 1, "refused": err_text}),
                        );
                    }
                } else {
                    self.scan_cloak_broken = false;
                    self.scan_cone += 1;
                    if self.scan_cone >= 10 {
                        self.last_scan = Some(Instant::now());
                    }
                }
            }
        } else {
            wait_out(client, LOOK).await;
        }
        Ok(())
    }

    /// Direct aim `(muzzle, unit_direction, centre_range_m)` for an instantaneous held beam from `sight`,
    /// compensating for look age without slow-slug projectile lead.
    fn beam_aim(sight: &Sight) -> Option<(Vec3, Vec3, f64)> {
        let age_s = sight.at.elapsed().as_secs_f64();
        let (muzzle, _) = coasted(sight, age_s);
        let target_pos = sight.course.map_or(sight.target, |course| course.place_after(age_s));
        let to_target = sub(target_pos, muzzle);
        let range_m = norm(to_target);
        let dir = normalize(to_target)?;
        Some((muzzle, dir, range_m))
    }

    /// Represents an instantaneous beam ray of length `reach_m` as a `SlugWay` for player-clearance checks.
    fn beam_slug_way(muzzle: Vec3, dir: Vec3, reach_m: f64) -> SlugWay {
        SlugWay {
            from: muzzle,
            velocity: scale(dir, BEAM_SPEED_MPS),
            leaves_in_s: 0.0,
            flight_s: (reach_m / BEAM_SPEED_MPS).max(1e-6),
        }
    }

    fn any_beam_firing(&self) -> bool {
        self.weapons.iter().any(|w| w.beam_firing)
    }

    /// Stops one firing beam weapon (sending `stop_weapon` when `send_stop` is true and armed) and
    /// logs its `drill_shot` record.
    async fn stop_beam(
        &mut self,
        client: &mut impl GhostClient,
        gun: usize,
        reason: &str,
        send_stop: bool,
        ctx: &ExecContext<'_>,
    ) {
        if !self.weapons.get(gun).is_some_and(|w| w.beam_firing) {
            return;
        }
        let module_id = self.weapons[gun].module.module_id.clone();
        if send_stop && !self.params.unarmed {
            let _ = client.call("stop_weapon", json!({"module_id": &module_id})).await;
        }
        self.record_stopped_beam(gun, reason, ctx);
    }

    fn record_stopped_beam(&mut self, gun: usize, reason: &str, ctx: &ExecContext<'_>) {
        let Some(weapon) = self.weapons.get_mut(gun) else { return };
        if !weapon.beam_firing {
            return;
        }
        weapon.beam_firing = false;
        let started = weapon.beam_started.take();
        let started_ms = weapon.beam_started_ms.take().unwrap_or_else(now_ms);
        let target = weapon.beam_target.take().unwrap_or(Value::Null);
        let aim = weapon.beam_aim.take();
        let aim_updates = std::mem::take(&mut weapon.beam_aim_updates);
        let range_m = weapon.beam_range_m;
        let hits_at_start = weapon.beam_hits_at_start;
        let type_name = weapon.module.type_name.clone();
        let module_id = weapon.module.module_id.clone();

        self.shots += 1;
        let hit = self.hits > hits_at_start;
        if !hit && !self.params.unarmed {
            self.misses += 1;
        }
        if let Some(sink) = ctx.options.log.as_ref() {
            let record = json!({
                "shot": self.shots,
                "fired_ms": started_ms,
                "weapon": type_name,
                "module_id": module_id,
                "target_ball_id": target["ball_id"],
                "target_type": ship_type_label(&target),
                "range_m": range_m,
                "aim": aim,
                "beam": true,
                "duration_s": started.map_or(0.0, |at| at.elapsed().as_secs_f64()),
                "aim_updates": aim_updates,
                "hit": hit,
                "stop_reason": reason,
                "unarmed": self.params.unarmed.then_some(true),
            });
            sink.write("decision", "drill_shot", record);
        }
    }

    /// Releases every actively firing beam with `stop_weapon` immediately, drains any final dealt hit
    /// messages once, and logs the completed `drill_shot` records. Idempotent when no beam is firing.
    async fn stop_all_beams(
        &mut self,
        client: &mut impl GhostClient,
        reason: &str,
        ctx: &ExecContext<'_>,
    ) {
        let active: Vec<usize> = self
            .weapons
            .iter()
            .enumerate()
            .filter(|(_, w)| w.beam_firing)
            .map(|(i, _)| i)
            .collect();
        if active.is_empty() {
            return;
        }
        if !self.params.unarmed {
            for &gun in &active {
                let module_id = self.weapons[gun].module.module_id.clone();
                let _ = client.call("stop_weapon", json!({"module_id": module_id})).await;
            }
        }
        self.drain_beam_messages(client, true, ctx).await;
        for gun in active {
            self.record_stopped_beam(gun, reason, ctx);
        }
    }

    /// Drains all unclaimed dealt combat messages since `self.beam_after`, updating `hits`, `damage`,
    /// `bursts`, `last_hits`, and immediate kills.
    async fn drain_beam_messages(
        &mut self,
        client: &mut impl GhostClient,
        stayed: bool,
        ctx: &ExecContext<'_>,
    ) {
        if self.params.unarmed || self.params.ship.is_some() {
            return;
        }
        let messages = all_told_after(client, self.beam_after, &mut self.claimed).await;
        if messages.is_empty() {
            return;
        }
        let active_target = self
            .target
            .clone()
            .or_else(|| self.weapons.iter().find_map(|w| w.beam_target.clone()));
        let last_pos = self.track.seen.last().map(|s| s.target).unwrap_or([0.0; 3]);
        for told in messages {
            let hit = told["hit"] == true;
            let damage = told["damage"].as_f64().unwrap_or(0.0);
            let hit_ms = now_ms();
            if hit {
                self.misfires.clear();
                self.hits += 1;
                self.damage += damage;
                self.hardest = self.hardest.max(damage);
                self.first_hit_ms.get_or_insert(hit_ms);
                (self.unmet, self.rounds, self.round_way) = (None, 0, None);
                (self.spot_proved, self.unmet_blocked, self.spot_unmet_blocks) = (true, false, 0);
                if let Some(ref target) = active_target {
                    let ball_id = &target["ball_id"];
                    self.doubted.take_if(|d| d == ball_id);
                    if self.bursts.last().is_none_or(|b| b.ball_id != *ball_id || b.leaps != self.leap_pulses) {
                        self.bursts.push(Burst {
                            ball_id: ball_id.clone(),
                            kind: ship_type_label(target).map(str::to_owned),
                            leaps: self.leap_pulses,
                            from_ms: hit_ms,
                            to_ms: hit_ms,
                            shots: 0,
                            damage: Vec::new(),
                        });
                    }
                    if let Some(burst) = self.bursts.last_mut() {
                        burst.shots += 1;
                        burst.to_ms = burst.to_ms.max(hit_ms);
                        burst.damage.push(damage);
                    }
                    self.last_hits.retain(|(id, ..)| id != ball_id);
                    self.last_hits.push((ball_id.clone(), hit_ms, last_pos));
                }
            }
            if stayed
                && told["kill"] == true
                && let Some(ref target) = active_target
                && !self.killed.contains(&target["ball_id"])
            {
                let ball_id = &target["ball_id"];
                let record = json!({
                    "target_ball_id": ball_id,
                    "target_type": ship_type_label(target),
                    "fired_ms": self.first_shot_ms.unwrap_or(hit_ms),
                });
                ctx.options.log_decision("drill_kill", record);
                self.count_kill(target, last_pos);
            }
        }
    }

    /// Credits kills for targets hit by our beams that disappeared from `list_ships` while in reach.
    fn credit_beam_late_kills(&mut self, ctx: &ExecContext<'_>) {
        if self.params.unarmed {
            self.dropped.clear();
            return;
        }
        for target in std::mem::take(&mut self.dropped) {
            let ball_id = &target["ball_id"];
            if self.killed.contains(ball_id) {
                continue;
            }
            let Some(&(_, fired_ms, at)) = self.last_hits.iter().find(|(id, ..)| id == ball_id) else {
                continue;
            };
            let record = json!({
                "target_ball_id": ball_id,
                "target_type": ship_type_label(&target),
                "fired_ms": fired_ms,
            });
            ctx.options.log_decision("drill_kill", record);
            self.count_kill(&target, at);
        }
    }

    /// Handles `beam_failed` and `module_empty` events for held beam weapons.
    async fn handle_beam_event(
        &mut self,
        client: &mut impl GhostClient,
        event: &Value,
        ctx: &ExecContext<'_>,
    ) {
        if self.params.unarmed {
            return;
        }
        let kind = event["event"].as_str().unwrap_or("");
        let payload = &event["payload"];
        let mid = &payload["module_id"];
        let matched = (!mid.is_null() && *mid != json!(0))
            .then(|| self.weapons.iter().position(|w| w.module.module_id == *mid))
            .flatten();

        if kind == "module_empty" {
            if let Some(gun) = matched {
                self.stop_beam(client, gun, "module empty", true, ctx).await;
                let module_id = self.weapons[gun].module.module_id.clone();
                if !self.weapons[gun].loading && !self.weapons[gun].spent {
                    match load(client, &module_id).await {
                        Some(true) => self.weapons[gun].loading = true,
                        Some(false) => {}
                        None => self.weapons[gun].spent = true,
                    }
                }
                self.weapons[gun].beam_retry_at = Some(Instant::now() + BEAM_RETRY_AFTER);
            }
            return;
        }

        if kind != "beam_failed" {
            return;
        }
        let reason = payload["reason"].as_str().unwrap_or("beam_failed");
        let lower = reason.to_ascii_lowercase();
        ctx.options.log_decision(
            "drill_beam_failed",
            json!({"module_id": mid, "reason": reason, "cause": payload["cause"]}),
        );
        if let Some(gun) = matched {
            self.stop_beam(client, gun, reason, true, ctx).await;
            if lower.contains("nocharges") || lower.contains("empty") {
                let module_id = self.weapons[gun].module.module_id.clone();
                match load(client, &module_id).await {
                    Some(true) => self.weapons[gun].loading = true,
                    Some(false) => {}
                    None => self.weapons[gun].spent = true,
                }
                self.weapons[gun].beam_retry_at = Some(Instant::now() + BEAM_RETRY_AFTER);
            } else if lower.contains("toohot") {
                self.weapons[gun].beam_retry_at = Some(Instant::now() + BEAM_HOT_BACKOFF);
            } else {
                self.weapons[gun].beam_retry_at = Some(Instant::now() + BEAM_RETRY_AFTER);
            }
        } else if lower.contains("notenoughenergy") {
            self.stop_all_beams(client, reason, ctx).await;
            let retry_at = Instant::now() + BEAM_RETRY_AFTER;
            for w in &mut self.weapons {
                w.beam_retry_at = Some(retry_at);
            }
        } else if lower.contains("nocharges") {
            let firing: Vec<usize> = self
                .weapons
                .iter()
                .enumerate()
                .filter(|(_, w)| w.beam_firing)
                .map(|(i, _)| i)
                .collect();
            for gun in firing {
                let module_id = self.weapons[gun].module.module_id.clone();
                if let Some(ch) = charges(client, &module_id).await
                    && ch["loaded"].is_null()
                {
                    self.stop_beam(client, gun, reason, true, ctx).await;
                    match load(client, &module_id).await {
                        Some(true) => self.weapons[gun].loading = true,
                        Some(false) => {}
                        None => self.weapons[gun].spent = true,
                    }
                    self.weapons[gun].beam_retry_at = Some(Instant::now() + BEAM_RETRY_AFTER);
                }
            }
        } else if lower.contains("toohot") {
            let held = self.held_up(client).await;
            let to_stop: Vec<usize> = self
                .weapons
                .iter()
                .enumerate()
                .filter(|(i, w)| w.beam_firing && matches!(held.get(*i).and_then(Option::as_deref), Some("cooldown" | "offline" | "empty")))
                .map(|(i, _)| i)
                .collect();
            for gun in to_stop {
                self.stop_beam(client, gun, reason, true, ctx).await;
                self.weapons[gun].beam_retry_at = Some(Instant::now() + BEAM_HOT_BACKOFF);
            }
        }
    }

    /// Runs a held-beam combat drill (`Cutting Laser` / `Needle` / `fire_mode == "beam"`):
    /// fires every runnable beam simultaneously with `fire_weapon`, keeps each active beam aimed at
    /// the target with `aim_weapon`, and releases every active beam with `stop_weapon` whenever the
    /// drill holds fire, switches targets, leaps, breaks off, or ends.
    pub async fn shoot_beams(
        &mut self,
        client: &mut impl GhostClient,
        ctx: &mut ExecContext<'_>,
    ) -> Result<String> {
        let vitals = client.call("get_vitals", json!({})).await?;
        ctx.baseline_hull_damage = vitals["hull_damage"].as_f64().unwrap_or(0.0);
        if self.params.ship.is_none() {
            self.beam_after = Some(
                messages(client)
                    .await
                    .and_then(|told| told.last().and_then(|m| m["time"].as_f64()))
                    .unwrap_or(0.0),
            );
        }
        let weapon = self.weapon.clone();
        let pause = SOON.min(ctx.options.poll_interval);
        let mut patience = Patience::new(READY_LOOKS, pause);
        let mut looked: Option<Instant> = None;
        let mut last_msg_drain = Instant::now();
        let mut switching = vec![false; self.weapons.len()];

        loop {
            self.eyes.set_fires(false);
            self.take_in();
            self.log_moved(ctx);

            if let Some(why) = self.broke_off(ctx) {
                self.stop_all_beams(client, "broke off", ctx).await;
                return Ok(why);
            }

            // Drain any already-queued `beam_failed` / `module_empty` events without blocking.
            for _ in 0..16 {
                match client.wait_event(&["beam_failed", "module_empty"], Duration::ZERO).await {
                    Ok(Some(ev)) => self.handle_beam_event(client, &ev, ctx).await,
                    _ => break,
                }
            }

            // Periodic 1 s look (safety, list_ships, capacitor, target presence, stack yield).
            let did_look = if looked.is_none_or(|at| at.elapsed() >= LOOK) {
                let prev_target = self.target.as_ref().map(|t| t["ball_id"].clone());
                on_heap(|| self.look(client, ctx)).await?;
                looked = Some(Instant::now());
                self.drain_beam_messages(client, true, ctx).await;
                last_msg_drain = Instant::now();
                if self.target.as_ref().map(|t| &t["ball_id"]) != prev_target.as_ref() {
                    self.stop_all_beams(client, "target changed or gone", ctx).await;
                    self.credit_beam_late_kills(ctx);
                } else if !self.dropped.is_empty() {
                    self.credit_beam_late_kills(ctx);
                }
                true
            } else {
                false
            };

            if !did_look && self.any_beam_firing() && last_msg_drain.elapsed() >= LOOKS_EVERY {
                self.drain_beam_messages(client, true, ctx).await;
                last_msg_drain = Instant::now();
            }

            if let Some(why) = self.broke_off(ctx) {
                self.stop_all_beams(client, "broke off", ctx).await;
                return Ok(why);
            }
            if let Some(why) = self.pilot_ended.take() {
                self.stop_all_beams(client, "pilot ended", ctx).await;
                return Ok(why);
            }
            if let Some(why) = self.ship_refused.take() {
                self.stop_all_beams(client, "ship refused", ctx).await;
                self.eyes.set_steers(false);
                self.eyes.watch(None);
                self.eyes.let_go_first().await;
                return Ok(why);
            }
            if let Some(id) = self.yields_to.take() {
                self.stop_all_beams(client, "yielded to stack", ctx).await;
                return Ok(format!("mission \"{id}\" was put on the stack"));
            }
            if !self.any_beam_firing() && self.misfires.len() >= MISFIRES {
                return Ok(format!("the {weapon} does not fire: {}", self.misfires.join("; ")));
            }
            let done = if self.has_enough_kills() {
                Some("enough targets destroyed")
            } else if !self.any_beam_firing() && self.shots >= self.params.max_shots.max(1) {
                Some("all shots fired")
            } else {
                None
            };
            if let Some(why) = done {
                self.stop_all_beams(client, why, ctx).await;
                self.eyes.set_steers(false);
                self.eyes.let_go_first().await;
                if let Some(why) = self.broke_off(ctx) {
                    return Ok(why);
                }
                if self.loot_next(client, ctx).await? {
                    looked = None;
                    continue;
                }
                return Ok(why.into());
            }
            let near = self.params.abort_other_m.unwrap_or(0.0);
            if let Some(label) = self
                .others
                .iter()
                .find(|ship| within(ship, near))
                .map(|ship| ship_type_label(ship).unwrap_or("another ship").to_owned())
            {
                self.stop_all_beams(client, "other ship too close", ctx).await;
                return Ok(format!("{label} within {:.0} km", near / 1000.0));
            }
            if self.params.ship.is_none() && self.params.min_range_m.is_some() {
                let min_m = self.params.min_range_m.unwrap_or(0.0);
                let target_id = self.target.as_ref().map(|t| &t["ball_id"]);
                let close_other_npc = self
                    .raiders
                    .iter()
                    .chain(&self.others)
                    .any(|s| s["npc"] == true && within(s, min_m) && target_id != Some(&s["ball_id"]));
                if close_other_npc {
                    self.stop_all_beams(client, "leaping from close raiders", ctx).await;
                    if self.leap_out(client, ctx).await? {
                        looked = None;
                        continue;
                    }
                }
            }

            // No target currently in reach: stop beams, loot/go-round/move-up/scan/watch.
            if self.target.is_none() {
                self.stop_all_beams(client, "no target in reach", ctx).await;
                self.eyes.let_go_first().await;
                if let Some(why) = self.broke_off(ctx) {
                    return Ok(why);
                }
                self.guards.retain(|guard| self.raiders.iter().any(|ship| ship["ball_id"] == *guard));
                if self.loot_next(client, ctx).await? {
                    looked = None;
                    continue;
                }
                if let Some((_, what)) = self.blocked.first().cloned() {
                    if self.go_round(client, ctx).await? {
                        looked = None;
                        continue;
                    }
                    return Ok(format!("line blocked by {what}"));
                }
                if self.params.ship.is_none()
                    && let Some((from_m, point)) = self.plan_move_up(client, ctx).await
                {
                    self.move_up(client, from_m, point, ctx).await?;
                    looked = None;
                    continue;
                }
                if self.watch_from.elapsed() < self.params.watch {
                    self.scan_or_wait_without_target(client, ctx).await?;
                    looked = None;
                    continue;
                }
                let reach_km = self.params.max_range_m / 1000.0;
                if let Some(pilot_id) = self.params.pilot {
                    return Ok(format!("pilot {pilot_id} is not within {reach_km:.0} km"));
                }
                if let Some(name) = self.params.ship {
                    return Ok(format!("{NO_SHIP} \"{name}\" within {reach_km:.0} km"));
                }
                let types: Vec<_> = self.allowed_types.iter().filter(|kind| self.wants_kind(kind)).collect();
                return Ok(format!("{NO_TARGET} {types:?} within {reach_km:.0} km"));
            }

            let target = self.target.clone().expect("checked Some above");

            // Check target Displacement Shield (both before opening fire and mid-fight while beams run).
            if !self.params.unarmed
                && let Some(pilot_id) = self.params.pilot
                && let Some(feed) = &ctx.limits.shield_feed
            {
                let ship_name = target["name"].as_str().unwrap_or("");
                let reading = feed.lookup_fresh(pilot_id, ship_name, now_ms());
                let who = target["pilot_name"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .unwrap_or("target");
                if reading.state.is_raised() {
                    self.stop_all_beams(client, "target shield raised", ctx).await;
                    let summary = reading.summary();
                    if !self.shield_hold_logged {
                        self.shield_hold_logged = true;
                        ctx.options.log_decision(
                            "drill_shield_hold",
                            json!({
                                "pilot": pilot_id,
                                "pilot_name": who,
                                "ship": ship_name,
                                "target_shield": reading,
                            }),
                        );
                        ctx.options.say(&format!(
                            "kite_drill holding fire on {who} ({ship_name}): shield {summary}"
                        ));
                    }
                    let since = *self.shield_held_since.get_or_insert_with(Instant::now);
                    self.held_for_shield = Some(reading);
                    if self.params.watch.is_zero() || since.elapsed() >= self.params.watch {
                        return Ok(format!("target shield is {summary} (held fire)"));
                    }
                    patience = Patience::new(READY_LOOKS, pause);
                    tokio::select! {
                        biased;
                        () = self.eyes.broke.notified() => {}
                        _ = client.wait_event(&[], LOOK) => {}
                    }
                    continue;
                } else if self.shield_hold_logged {
                    self.shield_hold_logged = false;
                    self.shield_held_since = None;
                    self.held_for_shield = None;
                    let summary = reading.summary();
                    ctx.options.log_decision(
                        "drill_shield_clear",
                        json!({
                            "pilot": pilot_id,
                            "pilot_name": who,
                            "ship": ship_name,
                            "target_shield": reading,
                        }),
                    );
                    ctx.options.say(&format!(
                        "kite_drill shield clear on {who} ({ship_name}): {summary}"
                    ));
                }
            }

            // Bring any offline Cutting Lasers with lenses and power headroom online once target is confirmed.
            if self.arm_all_offline {
                self.arm_all_offline = false;
                let wanted: Vec<ResolvedModule> = self
                    .weapons
                    .iter()
                    .map(|w| w.module.clone())
                    .chain(self.idle.iter().cloned())
                    .collect();
                let why = if self.params.pilot.is_some() {
                    "pilot drill passed checks"
                } else {
                    "a beam drill arms its lasers"
                };
                let armed = crate::exec::gun_power::arm_drill_weapons(client, &wanted, ctx.options, why).await;
                if !armed.is_empty() {
                    let (joined, rest): (Vec<_>, Vec<_>) =
                        std::mem::take(&mut self.idle).into_iter().partition(|m| armed.contains(&m.module_id));
                    self.idle = rest;
                    self.weapons.extend(joined.into_iter().map(Weapon::new));
                    switching.resize(self.weapons.len(), false);
                }
            }

            // Do not hold beams across a helm Leap; release cleanly and resume as soon as the Leap drops.
            if self.params.moves.is_some() && self.eyes.leaps.get() {
                self.stop_all_beams(client, "helm leaping", ctx).await;
                patience = Patience::new(READY_LOOKS, pause);
                tokio::select! {
                    biased;
                    () = self.eyes.broke.notified() => {}
                    _ = client.wait_event(&["beam_failed", "module_empty"], BEAM_AIM_EVERY) => {}
                }
                continue;
            }

            let (sight, used_cached_sight) = match self.last_sight.as_ref().filter(|(id, s)| {
                *id == target["ball_id"] && s.at.elapsed() < Duration::from_millis(350)
            }) {
                Some((_, s)) => (Some(s.clone()), true),
                None => (self.sight(client).await, false),
            };
            let Some(sight) = sight else {
                self.stop_all_beams(client, "target out of sight", ctx).await;
                looked = None;
                continue;
            };

            if self.params.min_range_m.is_some_and(|min_m| self.leaps && norm(sub(sight.target, sight.ship)) < min_m) {
                self.stop_all_beams(client, "backing off", ctx).await;
                if self.back_off(client, &sight, ctx).await {
                    looked = None;
                    continue;
                }
            }

            let Some((muzzle, aim_dir, range_m)) = Self::beam_aim(&sight) else {
                self.stop_all_beams(client, "no aim direction", ctx).await;
                continue;
            };
            let surface_m = (range_m - sight.target_radius_m).max(0.0);
            if surface_m > self.params.max_range_m + 50.0 {
                self.stop_all_beams(client, "target out of range", ctx).await;
                looked = None;
                continue;
            }

            if self.params.ship.is_none() {
                let beam_way = [Self::beam_slug_way(muzzle, aim_dir, self.params.max_range_m)];
                match (
                    self.passers.clear_of(&beam_way, &self.others),
                    self.passers.clear_of(&beam_way, &self.friends),
                ) {
                    (Some(false), _) => {
                        self.stop_all_beams(client, "player ship near line of fire", ctx).await;
                        return Ok("a player ship is near the line of fire".into());
                    }
                    (_, Some(false)) => {
                        self.stop_all_beams(client, "friend near line of fire", ctx).await;
                        self.pass_over(client).await;
                        looked = None;
                        continue;
                    }
                    (None, _) | (_, None) => {
                        self.stop_all_beams(client, "waiting for passer course", ctx).await;
                        wait_out(client, Duration::from_millis(350)).await;
                        continue;
                    }
                    (Some(true), Some(true)) => {}
                }
                let ball_id = target["ball_id"].clone();
                if let Some(what) = slug_blocker(&sight, ctx.options) {
                    self.stop_all_beams(client, "line blocked", ctx).await;
                    self.block(ball_id, what, ctx);
                    continue;
                }
                if !self.any_beam_firing()
                    && let Some(what) = blocker(client, &ball_id, range_m).await
                {
                    self.block(ball_id, what, ctx);
                    continue;
                }
            }

            // Capacitor guard: drop beams before starving the escape Leap reserve.
            if self.any_beam_firing() && self.capacitor_mj < BEAM_MIN_CAP_MJ {
                self.stop_all_beams(client, "short of capacitor", ctx).await;
                wait_for(client, &[], LOOK).await;
                continue;
            }

            // Refresh aim on every currently firing beam when direction has moved.
            let firing_indices: Vec<usize> = self
                .weapons
                .iter()
                .enumerate()
                .filter(|(_, w)| w.beam_firing)
                .map(|(i, _)| i)
                .collect();
            let mut aim_calls = 0usize;
            for gun in firing_indices {
                if self.eyes.breaks_off.borrow().is_some() {
                    break;
                }
                let unchanged = self.weapons[gun]
                    .beam_aim
                    .is_some_and(|prev| dot(prev, aim_dir) >= 0.999_999_995);
                if unchanged {
                    continue;
                }
                if self.params.unarmed {
                    self.weapons[gun].beam_aim = Some(aim_dir);
                    self.weapons[gun].beam_aim_updates += 1;
                    continue;
                }
                aim_calls += 1;
                let module_id = self.weapons[gun].module.module_id.clone();
                match client.call("aim_weapon", weapon_aim_order(&module_id, aim_dir)).await {
                    Ok(_) => {
                        self.weapons[gun].beam_aim = Some(aim_dir);
                        self.weapons[gun].beam_aim_updates += 1;
                    }
                    Err(err) => {
                        let lower = format!("{err:#}").to_ascii_lowercase();
                        if lower.contains("not_firing") || lower.contains("not firing") {
                            self.stop_beam(client, gun, "dropped by game", false, ctx).await;
                            self.weapons[gun].beam_retry_at = Some(Instant::now() + Duration::from_secs(1));
                        }
                    }
                }
            }

            if self.eyes.breaks_off.borrow().is_some() {
                continue;
            }

            // Check `list_abilities` when any idle laser is eligible to fire or on the 1 s look tick
            // (to catch newly-online lasers or a firing laser that silently went empty/offline/cooldown).
            let now = Instant::now();
            let has_eligible_idle = self.weapons.iter().any(|w| {
                !w.beam_firing && !w.spent && w.beam_retry_at.is_none_or(|at| now >= at)
            });
            let mut last_held_why: Option<String> = None;
            if has_eligible_idle || did_look || !self.any_beam_firing() {
                let held_up = self.held_up(client).await;
                switching.resize(self.weapons.len(), false);

                // Stop any firing laser that `list_abilities` reports empty/offline/cooldown after startup grace.
                for (gun, held) in held_up.iter().enumerate() {
                    if self.weapons[gun].beam_firing
                        && self.weapons[gun]
                            .beam_started
                            .is_some_and(|at| at.elapsed() >= Duration::from_secs(1))
                        && let Some(why @ ("empty" | "offline" | "cooldown")) = held.as_deref()
                    {
                        self.stop_beam(client, gun, why, true, ctx).await;
                        self.weapons[gun].beam_retry_at = Some(Instant::now() + BEAM_RETRY_AFTER);
                    }
                }

                // Reload empty lasers and bring offline lasers online.
                for ((weapon_slot, held), switching_slot) in
                    self.weapons.iter_mut().zip(&held_up).zip(&mut switching)
                {
                    let why = held.as_deref();
                    weapon_slot.loading &= why.is_some();
                    if why == Some("empty") && !weapon_slot.loading && !weapon_slot.spent {
                        let module_id = weapon_slot.module.module_id.clone();
                        match load(client, &module_id).await {
                            Some(true) => weapon_slot.loading = true,
                            Some(false) => {}
                            None => weapon_slot.spent = true,
                        }
                    }
                    if why == Some("offline") && !*switching_slot {
                        let module_id = weapon_slot.module.module_id.clone();
                        let on = json!({"module_id": &module_id, "online": true});
                        if client.call("set_module_online", on).await.is_ok() {
                            *switching_slot = true;
                            ctx.options.gun_power.note(std::slice::from_ref(&module_id), true);
                        }
                    }
                }
                if self.weapons.iter().all(|w| w.spent) && !self.any_beam_firing() {
                    return Ok(format!("the {weapon} stays \"out of charges\""));
                }

                // Fire every runnable non-firing laser.
                let can_open_more = self.capacitor_mj >= BEAM_START_CAP_MJ
                    && self.ship_mps <= self.params.max_ship_mps
                    && (self.any_beam_firing() || self.shots < self.params.max_shots.max(1));
                let ready: Vec<usize> = if can_open_more {
                    (0..self.weapons.len())
                        .filter(|&gun| {
                            !self.weapons[gun].beam_firing
                                && !self.weapons[gun].spent
                                && held_up[gun].is_none()
                                && self.weapons[gun].beam_retry_at.is_none_or(|at| now >= at)
                        })
                        .collect()
                } else {
                    Vec::new()
                };

                if !ready.is_empty() {
                    let mut pilot_ok = true;
                    if !self.any_beam_firing()
                        && let Some(pilot_id) = self.params.pilot
                    {
                        match self.verify_pilot_before_fire(client, pilot_id, &target, ctx).await {
                            PilotCheck::Ok => {}
                            PilotCheck::Hold => pilot_ok = false,
                            PilotCheck::End(why) => {
                                self.pilot_ended = Some(why);
                                pilot_ok = false;
                            }
                        }
                    }
                    if pilot_ok {
                        for gun in ready {
                            if self.eyes.breaks_off.borrow().is_some() {
                                break;
                            }
                            let module_id = self.weapons[gun].module.module_id.clone();
                            let fired_ok = if self.params.unarmed {
                                Ok(json!({"issued": true}))
                            } else {
                                client.call("fire_weapon", weapon_aim_order(&module_id, aim_dir)).await
                            };
                            match fired_ok {
                                Ok(_) => {
                                    let started_ms = now_ms();
                                    let w = &mut self.weapons[gun];
                                    w.beam_firing = true;
                                    w.beam_started = Some(Instant::now());
                                    w.beam_started_ms = Some(started_ms);
                                    w.beam_target = Some(target.clone());
                                    w.beam_aim = Some(aim_dir);
                                    w.beam_aim_updates = 0;
                                    w.beam_range_m = range_m;
                                    w.beam_hits_at_start = self.hits;
                                    w.beam_retry_at = None;
                                    self.slugs_fired += 1;
                                    self.first_shot_ms.get_or_insert(started_ms);
                                    self.misfires.clear();
                                }
                                Err(err) => {
                                    let msg = format!("{err:#}");
                                    let lower = msg.to_ascii_lowercase();
                                    if lower.contains("empty") || lower.contains("nocharges") {
                                        match load(client, &module_id).await {
                                            Some(true) => self.weapons[gun].loading = true,
                                            Some(false) => {}
                                            None => self.weapons[gun].spent = true,
                                        }
                                        self.weapons[gun].beam_retry_at = Some(Instant::now() + BEAM_RETRY_AFTER);
                                    } else if lower.contains("cooldown")
                                        || lower.contains("toohot")
                                        || lower.contains("active")
                                    {
                                        self.weapons[gun].beam_retry_at = Some(Instant::now() + BEAM_RETRY_AFTER);
                                    } else if self.any_beam_firing() {
                                        // Another beam is already firing (for example concurrent battery / Handling
                                        // Room cap reached on an extra laser): back off this laser cleanly without
                                        // aborting the firing beams.
                                        if !self.weapons[gun].beam_skip_logged {
                                            self.weapons[gun].beam_skip_logged = true;
                                            ctx.options.log_decision(
                                                "drill_beam_skipped",
                                                json!({"module_id": &module_id, "reason": &msg}),
                                            );
                                        }
                                        self.weapons[gun].beam_retry_at = Some(Instant::now() + BEAM_REFUSED_BACKOFF);
                                    } else {
                                        self.misfires.push(msg);
                                        self.weapons[gun].beam_retry_at = Some(Instant::now() + BEAM_RETRY_AFTER);
                                    }
                                }
                            }
                        }
                    }
                } else if !self.any_beam_firing() {
                    if self.capacitor_mj < BEAM_START_CAP_MJ {
                        last_held_why = Some("short of capacitor".into());
                    } else if self.ship_mps > self.params.max_ship_mps {
                        last_held_why = Some("ship moving too fast".into());
                    } else {
                        let mut whys: Vec<&str> = held_up.iter().filter_map(Option::as_deref).collect();
                        whys.sort_unstable();
                        whys.dedup();
                        last_held_why = Some(if whys.is_empty() {
                            "cooldown".into()
                        } else {
                            whys.join(", ")
                        });
                    }
                }
            }

            if self.any_beam_firing() {
                patience = Patience::new(READY_LOOKS, pause);
                let calls_per_tick = aim_calls.max(1)
                    + if used_cached_sight { 0 } else { 2 + self.players().len() };
                let aim_pace = Duration::from_millis((calls_per_tick as u64 * 100).max(250));
                let ev = tokio::select! {
                    biased;
                    () = self.eyes.broke.notified() => None,
                    ev = client.wait_event(&["beam_failed", "module_empty"], aim_pace) => ev.ok().flatten(),
                };
                if let Some(ev) = ev {
                    self.handle_beam_event(client, &ev, ctx).await;
                }
            } else {
                if !patience.lasts(pause) {
                    let why = last_held_why.unwrap_or_else(|| "not ready".into());
                    return Ok(format!("the {weapon} stays \"{why}\""));
                }
                let ev = tokio::select! {
                    biased;
                    () = self.eyes.broke.notified() => None,
                    ev = client.wait_event(&["beam_failed", "module_empty"], pause) => ev.ok().flatten(),
                };
                if let Some(ev) = ev {
                    self.handle_beam_event(client, &ev, ctx).await;
                }
            }
        }
    }

    /// Waits until a gun can fire and the course of the target is known, following meanwhile what each shot of `pending`
    /// does. Each gun fires at its own pace while the slugs of the others are on their way: it can fire again once a
    /// look after its last shot has shown it in its cycle and then ready, and the drill looks for that from a little
    /// before it could after an earlier shot. A shot counts as soon as it is known what it did, and is logged once its
    /// gun could fire again, or at once when it ends the drill, which then waits for nothing more. A spar fires its next
    /// slug only once it knows what the last did. Returns what is still missing when the time for that is over.
    pub async fn settle(
        &mut self,
        client: &mut impl GhostClient,
        pending: &mut Vec<Shot>,
        ctx: &mut ExecContext<'_>,
    ) -> Result<Option<String>> {
        let pause = SOON.min(ctx.options.poll_interval);
        let mut patience = Patience::new(READY_LOOKS, pause);
        let mut looked: Option<Instant> = None;
        let mut switching = vec![false; self.weapons.len()];
        self.on_way = on_way(pending);
        loop {
            self.take_in();
            self.log_moved(ctx);
            if self.ship_refused.is_some() || self.eyes.breaks_off.borrow().is_some() {
                return Ok(None);
            }
            if looked.is_none_or(|at| at.elapsed() >= LOOK) {
                on_heap(|| self.look(client, ctx)).await?;
                looked = Some(Instant::now());
                if self.yields_to.is_some()
                    || self.ship_refused.is_some()
                    || self.eyes.breaks_off.borrow().is_some()
                    || self.pilot_ended.is_some()
                    || self.params.pilot.is_some() && self.target.is_none() && self.watch_from.elapsed() >= self.params.watch
                {
                    return Ok(None);
                }
            }
            self.credit_late_kills(pending, ctx);
            let held_up = self.held_up(client).await;
            switching.resize(self.weapons.len(), false);
            // The game's message of a hit names no slug, so two slugs at one target that get there within the time it
            // takes to tell cannot be told apart. Each says so in its record.
            let pairs = (0..pending.len()).flat_map(|one| (0..pending.len()).map(move |other| (one, other)));
            let mixed: Vec<(usize, u64)> = pairs
                .filter(|&(one, other)| one != other && pending[one].is_mixed_with(&pending[other]))
                .map(|(one, other)| (one, pending[other].at_ms))
                .collect();
            for (one, at_ms) in mixed {
                if !pending[one].mixed_with.contains(&at_ms) {
                    pending[one].mixed_with.push(at_ms);
                }
            }
            let (mut known, mut index) = (true, 0);
            while let Some(fired) = pending.get_mut(index) {
                if fired.seen.is_none() {
                    fired.seen = self.track.place_at(&fired.target["ball_id"], fired.arrives());
                }
                let is_known = fired.follow(client, &mut self.claimed).await;
                if is_known && fired.outcome.is_none() {
                    if !self.judge(client, fired, true).await {
                        pending.remove(index);
                        continue;
                    }
                    // What it did may leave a target to the drill again, or take one away.
                    looked = None;
                }
                known &= is_known;
                index += 1;
            }
            self.on_way = on_way(pending);
            // A gun can fire again once a look after its last shot has shown it in its cycle and then ready, or else once
            // what the shot did is known.
            for (gun, (weapon, why)) in self.weapons.iter_mut().zip(&held_up).enumerate() {
                weapon.loading &= why.is_some();
                let Some((at, shown)) = weapon.cycle.as_mut() else {
                    continue;
                };
                *shown |= why.is_some();
                let (at, shown) = (*at, *shown);
                let shot = pending.iter_mut().find(|fired| fired.gun == gun && fired.at == at);
                if why.is_none() && (shown || shot.as_ref().is_none_or(|shot| shot.outcome.is_some())) {
                    let ready_s = at.elapsed().as_secs_f64();
                    if shown {
                        weapon.ready_after_s = Some(weapon.ready_after_s.map_or(ready_s, |soonest| soonest.min(ready_s)));
                        shot.into_iter().for_each(|shot| shot.ready_s = Some(ready_s));
                    }
                    weapon.cycle = None;
                }
            }
            let done = self.is_done();
            let cycles: Vec<Option<Instant>> = self.weapons.iter().map(|weapon| weapon.cycle.map(|(at, _)| at)).collect();
            for fired in pending.extract_if(.., |fired| fired.outcome.is_some() && (done || cycles[fired.gun] != Some(fired.at))) {
                fired.log(ctx.options.log.as_ref());
            }
            if done || self.eyes.breaks_off.borrow().is_some() || self.unmet_reached() {
                return Ok(None);
            }
            // A gun is due as soon after its last shot as it could fire after an earlier one, and the drill looks quickly
            // from a pause before, as it may have seen that a pause late.
            let due = self.weapons.iter().filter_map(|weapon| match weapon.cycle {
                Some((at, true)) => weapon.ready_after_s.map(|ready_s| at + Duration::from_secs_f64(ready_s)),
                _ => None,
            });
            let wait = due.min().map_or(pause, |due| {
                due.saturating_duration_since(Instant::now() + pause).clamp(QUICK.min(pause), pause)
            });
            for ((weapon, why), switching) in self.weapons.iter_mut().zip(&held_up).zip(&mut switching) {
                if why.as_deref() == Some("empty") && !weapon.loading && !weapon.spent {
                    weapon.loading = true;
                    weapon.spent = load(client, &weapon.module.module_id).await.is_none();
                }
                // The gun goes offline some time after a drill before this one switched it off.
                if why.as_deref() == Some("offline") && !*switching {
                    let on = json!({"module_id": weapon.module.module_id, "online": true});
                    if client.call("set_module_online", on).await.is_ok() {
                        *switching = true;
                        ctx.options.gun_power.note(std::slice::from_ref(&weapon.module.module_id), true);
                    }
                }
            }
            if self.weapons.iter().all(|weapon| weapon.spent) {
                return Ok(Some("out of charges".into()));
            }
            let can_fire = |gun: usize| held_up[gun].is_none() && self.weapons[gun].cycle.is_none();
            let missing = if !(0..held_up.len()).any(can_fire) {
                // A gun that has fired is in its cycle, also before the look shows it.
                let mut whys: Vec<&str> = held_up.iter().map(|why| why.as_deref().unwrap_or("cooldown")).collect();
                whys.sort_unstable();
                whys.dedup();
                Some(whys.join(", "))
            } else if self.shots + self.on_way.len() >= self.params.max_shots.max(1) {
                Some("its last slugs on their way".into())
            } else if self.capacitor_mj < SHOT_MIN_CAP_MJ {
                Some("short of capacitor".into())
            } else if self.target.is_none() && !self.doomed.is_empty() {
                Some("waiting for the slugs on their way".into())
            } else {
                // A spar, a cast-quote-doubted line, and an unproved NPC spot wait for probe slugs to resolve before
                // pouring extra volleys into an unseen blocker.
                let target = self.target.as_ref().map(|target| &target["ball_id"]);
                let spar_wait = self.params.spar.is_some() && !known;
                let probe_wait = target.is_some_and(|ball_id| self.probe_waits(ball_id));
                if probe_wait {
                    patience = Patience::new(READY_LOOKS, pause);
                }
                let has_aim = !spar_wait && !probe_wait && self.has_looked_enough();
                (!has_aim).then(|| {
                    if probe_wait {
                        "waiting for probe slugs to resolve".into()
                    } else {
                        "without an aim".into()
                    }
                })
            };
            // Without a target, the drill waits for the ship to slow down until the game lists the ships around, which
            // takes some 12 s after a Leap at 2 km/s, and only then for an aim.
            if self.params.pilot.is_none() && self.target.is_none() && self.slow_since.is_none() {
                patience = Patience::new(READY_LOOKS, pause);
            }
            if missing.is_none() || !patience.lasts(wait) {
                return Ok(missing);
            }
            // The last slug has left a gun, which may load while it cools down. It reads empty while it loads, and
            // another order could start that over, so the drill orders the load again after the cooldown only when the
            // game refuses this one.
            if let Some(event) = self.wait_looking(client, wait, looked.map(|at| at + LOOK)).await {
                let is_empty = event["event"] == "module_empty";
                let emptied = self.weapons.iter_mut().find(|weapon| {
                    !self.params.unarmed && is_empty && !weapon.loading && event["payload"]["module_id"] == weapon.module.module_id
                });
                match emptied {
                    Some(weapon) => weapon.loading = load(client, &weapon.module.module_id).await == Some(true),
                    None => looked = None,
                }
            }
        }
    }

    /// Waits up to `wait` for the game to tell that a gun is empty, and looks at the target meanwhile as often as
    /// [`LOOKS_EVERY`] has it, where the eyes do not, but for a look that would come less than half that before the
    /// drill's next look around is due, which sees the target as well.
    pub async fn wait_looking(&mut self, client: &mut impl GhostClient, wait: Duration, looks_around: Option<Instant>) -> Option<Value> {
        let until = Instant::now() + wait;
        loop {
            self.take_in();
            if self.eyes.breaks_off.borrow().is_some() {
                return None;
            }
            let look_at = self.sighted.filter(|_| self.target.is_some()).map(|at| at + LOOKS_EVERY);
            let look_at = look_at.filter(|look_at| looks_around.is_none_or(|due| *look_at + LOOKS_EVERY / 2 < due));
            let ends = look_at.map_or(until, |look_at| look_at.min(until));
            let event = tokio::select! {
                biased;
                () = self.eyes.broke.notified() => return None,
                event = client.wait_event(&["module_empty"], ends.saturating_duration_since(Instant::now())) => event,
            };
            if let Ok(Some(event)) = event {
                return Some(event);
            }
            if ends >= until || self.eyes.breaks_off.borrow().is_some() {
                return None;
            }
            self.sight(client).await;
        }
    }

    /// Looks after the ship, and then for the target.
    pub async fn look(
        &mut self,
        client: &mut impl GhostClient,
        ctx: &mut ExecContext<'_>,
    ) -> Result<()> {
        let options = ctx.options;
        check_stop_only(client, options, "kite_drill").await?;
        if let Some(id) = self.newly_stacked(options) {
            self.yields_to = Some(id);
            return Ok(());
        }
        // Its targets may attack the ship, so what is told of that calls for no escape after the drill. The target of a
        // spar, pilot attack, or a named resting ship is left to the loop.
        if let Some(signals) = options.signals.as_ref().filter(|_| {
            self.params.spar.is_none() && self.params.pilot.is_none() && self.params.ship.is_none()
        }) {
            signals.take_under_fire();
            signals.take_locked();
        }
        // One batch tells what the guard needs, the ships around and where the target is.
        let sighted = self.target.as_ref().map(|target| target["ball_id"].clone());
        let also: Vec<(&str, Value)> = sighted.iter().map(|ball_id| ("get_direction", json!({"ball_id": ball_id}))).collect();
        let asked = Instant::now();
        let (mut snap, [state, mut ships], mut way) = read_safety_snapshot_with(client, &ctx.limits, &also).await?;
        on_heap(|| judge_players(client, &mut snap, &ctx.limits, options, false, false)).await;
        let mut without_targets = snap.clone();
        if !self.params.break_on_lock && self.params.ship.is_none() {
            let is_target = |ship: &NearbyShipSummary| {
                ship.npc && is_one_of(&ship.type_name, self.allowed_types)
            };
            without_targets.aggressors.retain(|ship| !is_target(ship));
        }
        verify_snapshot(client, &without_targets, ctx.baseline_hull_damage, &ctx.limits, options, "aborted during kite_drill").await?;
        ctx.baseline_hull_damage = ctx.baseline_hull_damage.min(snap.hull_damage);
        self.capacitor_mj = snap.capacitor;
        self.slow_since = (snap.speed <= CRUISE_MPS).then(|| self.slow_since.unwrap_or_else(Instant::now));
        let own_ball_id = snap.ship_ball_id.clone();
        self.snapshot = Some(snap);

        let raw_ships = ships["ships"].as_array().cloned().unwrap_or_default();
        if let Some(pilot_id) = self.params.pilot {
            if let Some(ship_id) = self.pilot_ship.clone() {
                let on_other = raw_ships.iter().find(|ship| {
                    is_pilot_id(ship, pilot_id) && ball_id_text(&ship["ball_id"]).as_deref() != Some(ship_id.as_str())
                });
                let same_ship = raw_ships.iter().find(|ship| ball_id_text(&ship["ball_id"]).as_deref() == Some(ship_id.as_str()));
                if let Some(other) = on_other {
                    let other_id = ball_id_text(&other["ball_id"]).unwrap_or_default();
                    if !other_id.is_empty() {
                        self.pilot_ship = Some(other_id.clone());
                    }
                    self.pilot_ended = Some(format!("pilot {pilot_id} changed ship from {ship_id} to {other_id}"));
                } else if let Some(same) = same_ship {
                    let other_pilot = character_id(&same["pilot_id"]).is_some_and(|id| id != pilot_id);
                    if other_pilot || same["npc"] == true {
                        self.pilot_ended = Some(format!("ship {ship_id} is no longer flown by pilot {pilot_id}"));
                    }
                }
            } else if let Some(ship) = raw_ships.iter().find(|ship| is_pilot_id(ship, pilot_id)) {
                if !self.params.unarmed && is_tribe_member(client, pilot_id) {
                    self.pilot_ended = Some(format!(
                        "kite_drill with pilot refused: pilot {pilot_id} is a member of our tribe"
                    ));
                } else if self.params.unarmed
                    && let Some(why) = wrong_pilot(client, ship, pilot_id, true, &ctx.options.limits)
                {
                    self.pilot_ended = Some(why);
                } else if let Some(id) = ball_id_text(&ship["ball_id"]) {
                    self.pilot_ship = Some(id.clone());
                    ctx.limits.spars_with = Some(id.clone());
                    ctx.options.progress.set(&json!({"spars_with": id}));
                }
            }
        }

        recall(client, &mut ships);
        // A target that the game no longer lists may have been destroyed by a slug that the drill has judged already.
        if self.params.ship.is_none()
            && let Some(now) = ships["ships"].as_array()
        {
            let reach_m = self.params.max_range_m;
            let lists = |ship: &&Value| now.iter().any(|listed| listed["ball_id"] == ship["ball_id"]);
            let gone: Vec<Value> = self.raiders.iter().filter(|ship| within(ship, reach_m) && !lists(ship)).cloned().collect();
            self.dropped.extend(gone);
            self.listed_at = Some(Instant::now());
        } else if ships["ships"].is_array() {
            self.listed_at = Some(Instant::now());
        }
        let recalled = ships["ships"].as_array().cloned().unwrap_or_default();
        let friends = Friends::of(client, &ctx.limits);
        // In a pilot drill target identification uses raw ships (never recalled pilot_id), while non-targets use
        // recalled ships so a friend or NPC whose details drop for one look does not land in `others`.
        let (raiders, others): (Vec<_>, Vec<_>) = if let Some(pilot_id) = self.params.pilot {
            let raiders: Vec<_> = raw_ships.into_iter().filter(|ship| is_pilot_id(ship, pilot_id)).collect();
            let is_pilot_ship = |ship: &Value| {
                raiders.iter().any(|r| r["ball_id"] == ship["ball_id"])
                    || self.pilot_ship.as_deref().is_some_and(|id| ball_id_text(&ship["ball_id"]).as_deref() == Some(id))
            };
            let others: Vec<_> = recalled.into_iter().filter(|ship| !is_pilot_ship(ship)).collect();
            (raiders, others)
        } else if let Some(name) = self.params.ship {
            let is_named = |ship: &Value| {
                let not_self = own_ball_id.as_deref().is_none_or(|id| ball_id_text(&ship["ball_id"]).as_deref() != Some(id));
                not_self && ship["name"].as_str() == Some(name)
            };
            let (matched, rest): (Vec<_>, Vec<_>) = recalled.into_iter().partition(is_named);
            match matched.len() {
                0 => {
                    self.ship_at_rest = false;
                    self.eyes.set_steers(false);
                    (Vec::new(), rest)
                }
                1 => {
                    let ship = matched.into_iter().next().unwrap();
                    let me = ctx.limits.self_character_id.or_else(|| {
                        character_id(&state["character_id"]).or_else(|| character_id(&state["owner_id"]))
                    });
                    let owner_id = character_id(&ship["owner_id"]).filter(|&id| id != 0);
                    let is_own = me.is_some() && owner_id == me;
                    let mut owner = NearbyShipSummary::read(&ship);
                    owner.pilot_id = owner_id;
                    owner.name = ship["owner_name"].as_str().map(str::trim).unwrap_or("").to_owned();
                    let is_friend = friends.is_friend(&owner);
                    let has_pilot = character_id(&ship["pilot_id"]).is_some() || !is_blank_field(&ship, "pilot_name");
                    if ship["npc"] == true {
                        self.refuse_ship(format!("{REFUSED_SHIP}: \"{name}\" is an NPC ship"));
                        (Vec::new(), rest)
                    } else if has_pilot {
                        self.refuse_ship(format!("{REFUSED_SHIP}: ship \"{name}\" has a pilot aboard"));
                        (Vec::new(), rest)
                    } else if !(is_own || is_friend) {
                        self.refuse_ship(format!("{REFUSED_SHIP}: ship \"{name}\" belongs to a stranger"));
                        (Vec::new(), rest)
                    } else if ship["speed"].as_f64().is_some_and(|mps| mps >= STILL_MPS) {
                        self.refuse_ship(format!("{REFUSED_SHIP}: ship \"{name}\" is moving"));
                        (Vec::new(), rest)
                    } else {
                        if ship["speed"].as_f64().is_some() {
                            self.ship_at_rest = true;
                            self.eyes.set_steers(self.has_helm);
                        }
                        (vec![ship], rest)
                    }
                }
                n => {
                    self.refuse_ship(format!("{REFUSED_SHIP}: {n} ships named \"{name}\" in view"));
                    (Vec::new(), rest)
                }
            }
        } else {
            // In a spar the ship of the target's pilot is no stranger, but only the one that they agreed for is a target.
            let is_target = |ship: &Value| match &self.params.spar {
                Some(spar) => ship["npc"] == false && is_pilot(ship, spar.pilot),
                None => is_allowed_drill_target(ship, self.allowed_types),
            };
            recalled.into_iter().partition(is_target)
        };
        let is_friend = |ship: &Value| friends.is_friend(&NearbyShipSummary::read(ship));
        let is_unpiloted_wreck = |ship: &Value| {
            crate::safety::is_empty_hull(ship)
                && ship["targeting_me"] != true
                && ship["attacking_me"] != true
                && (ship["group_name"]
                    .as_str()
                    .is_some_and(|g| g.eq_ignore_ascii_case("Wreck"))
                    || ship["type_name"]
                        .as_str()
                        .is_some_and(|t| t.to_ascii_lowercase().contains("wreck")))
        };
        (self.friends, self.others) = others
            .into_iter()
            .filter(|ship| !is_unpiloted_wreck(ship))
            .partition(is_friend);
        let players = self.players();
        self.passers.keep(&players);
        *self.eyes.players.borrow_mut() = players;
        self.raiders = raiders;
        let reach_m = self.params.max_range_m;
        let is_wanted = |ship: &Value| match self.params.spar {
            Some(_) => self.spar_ship.as_ref().is_some_and(|id| ship["ball_id"] == *id),
            None if self.params.ship.is_some() => true,
            None => self.is_wanted(ship),
        };
        let in_reach = |ship: &&Value| within(ship, reach_m) && is_wanted(ship);
        let targets: Vec<Value> = self.raiders.iter().filter(in_reach).cloned().collect();
        // A target that leaves reach may come back on another line.
        self.blocked.retain(|(id, _)| targets.iter().any(|ship| ship["ball_id"] == *id));
        // The slugs on their way to a target that they should destroy are left to it, and the drill counts on that kill:
        // it turns to a target that it would still want then, or waits.
        let (doomed, targets): (Vec<Value>, Vec<Value>) = targets.into_iter().partition(|ship| self.is_doomed(ship));
        let mut targets: Vec<Value> = targets.into_iter().filter(|ship| self.still_wants(ship, &doomed)).collect();
        self.doomed = doomed;
        targets.retain(|ship| self.blocked.iter().all(|(id, _)| ship["ball_id"] != *id));
        if targets.iter().all(|ship| self.passed.contains(&ship["ball_id"])) {
            self.passed.clear();
        }
        targets.retain(|ship| !self.passed.contains(&ship["ball_id"]));
        let last = self.target.take();
        let same = targets.iter().find(|ship| last.as_ref().is_some_and(|last| last["ball_id"] == ship["ball_id"]));
        if same.is_none() {
            self.track.clear();
        }
        // The game lists the nearest first.
        self.target = same.or(targets.first()).cloned();
        if self.target.is_some() {
            self.watch_from = Instant::now();
            self.scan_cone = 0;
            self.scan_order = None;
            self.scan_in_flight = None;
            self.last_scan = None;
        }
        self.eyes.watch(self.target.as_ref());
        self.eyes.watch_friends(&self.friends, asked);
        self.take_in();
        let way = way.pop().and_then(Result::ok);
        match (sighted, self.target.as_ref().map(|target| target["ball_id"].clone())) {
            (Some(was), Some(ball_id)) if was == ball_id => _ = self.saw(&ball_id, asked, Some(&state), way.as_ref(), None),
            _ => _ = self.sight(client).await,
        }
        Ok(())
    }

    /// Leaves the target for a friend near the line of fire until the next look, when the drill turns to the next
    /// target, or to this one anew.
    pub async fn pass_over(&mut self, client: &mut impl GhostClient) {
        if let Some(target) = self.target.take() {
            self.passed.push(target["ball_id"].clone());
        }
        self.eyes.watch(None);
        self.eyes.set_fires(false);
        self.held_for_friends += 1;
        wait_out(client, LOOK).await;
    }

    /// Leaves the target `ball_id`, to which `what` blocks the line from where the ship stands, until the drill moves
    /// round.
    pub fn block(&mut self, ball_id: Value, mut what: String, ctx: &ExecContext<'_>) {
        let ship_name = self
            .target
            .as_ref()
            .filter(|target| target["ball_id"] == ball_id)
            .and_then(|target| target["name"].as_str())
            .unwrap_or("")
            .to_owned();
        if self.target.as_ref().is_some_and(|target| target["ball_id"] == ball_id) {
            self.target = None;
            self.eyes.watch(None);
        }
        let kind = self.raiders.iter().find(|ship| ship["ball_id"] == ball_id).map(|ship| ship["type_name"].clone());
        let mut record = json!({"target_ball_id": ball_id, "type_name": kind, "by": what});
        if let Some(pilot_id) = self.params.pilot
            && let Some(feed) = &ctx.limits.shield_feed
        {
            let reading = feed.lookup_fresh(pilot_id, &ship_name, now_ms());
            record["target_shield"] = json!(reading);
            if reading.state.is_raised() {
                what = format!("{what}; target shield is {}", reading.summary());
                record["by"] = json!(&what);
            }
        }
        ctx.options.log_decision("drill_line_blocked", record);
        self.blocked.push((ball_id, what));
    }

    /// Asks the game before the first slug at the target `ball_id`, which stands still, whether a cast along the line to
    /// [`QUOTE_SHORT_M`] short of its hull would break on the way. The game's quote counts what stands along a cast from
    /// where the ship is, also where the thin look before each slug saw the line clear. Where the cast would break, or
    /// the game gives no quote, the line is in doubt.
    pub async fn quote_line(&mut self, client: &mut impl GhostClient, ball_id: Value, sight: &Sight, ctx: &ExecContext<'_>) {
        let way = sub(sight.target, sight.ship);
        let hop_m = norm(way) - sight.target_radius_m - QUOTE_SHORT_M;
        let quote = match normalize(way).filter(|_| hop_m >= SHORTEST_HOP_M) {
            Some(along) => {
                let [x, y, z] = add(sight.ship, scale(along, hop_m));
                let hop = json!({"target_id": 0, "x": x, "y": y, "z": z, "distance": hop_m});
                client.call("get_cast_quote", hop).await.map_err(|err| format!("{err:#}"))
            }
            None => Err(format!("its hull is within {:.0} m", SHORTEST_HOP_M + QUOTE_SHORT_M)),
        };
        // A quote without its arrival tells nothing of the line.
        let quoted = quote.as_ref().ok().filter(|quote| quote["arrival"].is_number()).and_then(parse_cast_quote);
        let in_doubt = quoted.as_ref().is_none_or(|quote| quote.may_break());
        ctx.options.log_decision("drill_line_quoted", json!({
            "target_ball_id": ball_id,
            "type_name": self.target.as_ref().and_then(ship_type_label),
            "range_m": norm(way),
            "arrival": quoted.map(|quote| quote.arrival),
            "in_doubt": in_doubt,
            "why": quote.err(),
        }));
        self.quoted.push(ball_id.clone());
        if in_doubt {
            self.doubted = Some(ball_id);
        }
    }

    /// Advances the firing-spot generation after the ship relocates, clearing per-spot probe state so
    /// stale in-flight slugs from an earlier spot cannot prove or block the new spot.
    pub fn new_spot(&mut self) {
        self.spot = self.spot.saturating_add(1);
        self.spot_proved = false;
        self.spot_unmet_blocks = 0;
        self.unmet = None;
    }

    /// Threshold of consecutive on-target unmet slugs that marks `ball_id` as blocked by an unseen obstacle.
    pub fn unmet_threshold(&self, ball_id: &Value) -> usize {
        if self.doubted.as_ref() == Some(ball_id) || self.unmet_blocked {
            1
        } else {
            UNMET
        }
    }

    /// Whether `self.unmet` has already reached the unseen-blocker threshold for its target.
    pub fn unmet_reached(&self) -> bool {
        self.unmet
            .as_ref()
            .is_some_and(|(ball_id, unmet)| *unmet >= self.unmet_threshold(ball_id))
    }

    /// Takes `self.unmet` when it has reached the unseen-blocker threshold for its target.
    pub fn take_unmet_reached(&mut self) -> Option<(Value, usize)> {
        let reached = self.unmet_reached();
        if reached { self.unmet.take() } else { None }
    }

    /// Maximum number of unresolved on-target shots allowed before waiting for hit confirmation.
    /// Spars and cast-quote-doubted lines always probe one slug at a time; pilot, named-ship, and
    /// unarmed drills otherwise keep unrestricted multi-gun cadence; armed NPC drills cap unresolved
    /// shots at `1` once an unseen blocker has stopped slugs, leave proved spots unrestricted, and
    /// cap unproved spots at `UNMET`.
    pub fn probe_limit(&self, ball_id: &Value) -> Option<usize> {
        if self.params.spar.is_some() {
            return Some(1);
        }
        if !self.params.unarmed && self.doubted.as_ref() == Some(ball_id) {
            return Some(1);
        }
        if self.params.pilot.is_some() || self.params.ship.is_some() || self.params.unarmed {
            return None;
        }
        if self.unmet_blocked {
            return Some(1);
        }
        if self.spot_proved {
            return None;
        }
        Some(UNMET)
    }

    /// Count of still-in-flight slugs from the current firing spot (excluding targets already blocked)
    /// that count against the probe cap on `ball_id`.
    pub fn in_flight_for_probe(&self, ball_id: &Value) -> usize {
        self.on_way
            .iter()
            .filter(|(id, spot)| {
                *spot == self.spot
                    && !self.blocked.iter().any(|(b, _)| b == id)
                    && (!self.spot_proved || id == ball_id)
            })
            .count()
    }

    /// Count of unmet plus still-in-flight slugs relevant to the probe cap on `ball_id`.
    pub fn unproved_for(&self, ball_id: &Value) -> usize {
        let unmet = self.unmet.as_ref().filter(|(id, _)| id == ball_id).map_or(0, |(_, n)| *n);
        unmet + self.in_flight_for_probe(ball_id)
    }

    /// Whether firing at `ball_id` must wait for in-flight probe slugs to resolve.
    pub fn probe_waits(&self, ball_id: &Value) -> bool {
        self.in_flight_for_probe(ball_id) > 0
            && self
                .probe_limit(ball_id)
                .is_some_and(|limit| self.unproved_for(ball_id) >= limit)
    }

    /// Leaves the target `ball_id`, which `unmet` slugs that should have met it missed for `what`, until the drill moves
    /// round, and with it the other targets in reach that stand within [`BESIDE_M`] of it (or all remaining in-reach
    /// targets from this spot once two separate targets here or a post-round probe are blocked without a hit).
    pub async fn block_beside(
        &mut self,
        client: &mut impl GhostClient,
        ball_id: Value,
        unmet: usize,
        what: String,
        ctx: &ExecContext<'_>,
    ) {
        let was_unmet_blocked = self.unmet_blocked;
        self.unmet_blocked = true;
        self.spot_unmet_blocks = self.spot_unmet_blocks.saturating_add(1);
        let block_all_here = self.spot_unmet_blocks >= 2 || (self.rounds > 0 && was_unmet_blocked);
        let reach_m = self.params.max_range_m;
        let is_left = |ship: &Value| self.blocked.iter().any(|(id, _)| ship["ball_id"] == *id);
        let others: Vec<Value> =
            self.raiders.iter().filter(|ship| ship["ball_id"] != ball_id && within(ship, reach_m) && !is_left(ship)).cloned().collect();
        let missed = self.raiders.iter().find(|ship| ship["ball_id"] == ball_id).cloned();
        self.block(ball_id, what, ctx);
        if others.is_empty() {
            return;
        }
        let kind = missed.as_ref().and_then(ship_type_label).unwrap_or("target").to_owned();
        if block_all_here {
            let reason = format!("what kept {} from the {kind} and other targets from this spot", slugs(unmet));
            for ship in others {
                self.block(ship["ball_id"].clone(), reason.clone(), ctx);
            }
            return;
        }
        let Some(missed) = missed else {
            return;
        };
        // Only how far they stand from each other counts, so their places are taken from the ship.
        let Some(at) = place_in_view(client, &missed, [0.0; 3]).await else {
            return;
        };
        for ship in others {
            let Some(apart_m) = place_in_view(client, &ship, [0.0; 3]).await.map(|place| norm(sub(place, at))) else {
                continue;
            };
            if apart_m <= BESIDE_M {
                let what = format!("what kept {} from the {kind} {apart_m:.0} m away", slugs(unmet));
                self.block(ship["ball_id"].clone(), what, ctx);
            }
        }
    }

    /// A mission that needs the ship and was put on the stack since the drill began. A drill fires for as long as
    /// nothing else is asked of the ship, and a mission that only works the machines goes on beside it.
    pub fn newly_stacked(&self, options: &RunOptions) -> Option<String> {
        let path = options.stack_file.as_deref()?;
        let stack = load_stack_file(path).ok()?;
        let flies = |entry: &StackFileEntry| stack_entry_flies(path, entry);
        let is_new = |entry: &&StackFileEntry| !self.stacked.contains(&entry.id) && flies(entry);
        stack.missions.iter().find(is_new).map(|entry| entry.id.clone())
    }

    /// Leaps round the nearest target to which the line is blocked, to where the ship stands as far from it and
    /// `ROUND_DEG` further round, the same way each time: at most `ROUNDS` times before a slug hits, only to a place
    /// that the overlay allows, and where no other ship stands near. Whether the ship leapt.
    pub async fn go_round(&mut self, client: &mut impl GhostClient, ctx: &mut ExecContext<'_>) -> Result<bool> {
        let Some((ball_id, _)) = self.blocked.first().cloned() else {
            return Ok(false);
        };
        match self.round_place(client, &ball_id, ctx).await {
            Ok((way, point)) => {
                let round = self.rounds + 1;
                ctx.options.log_decision("drill_goes_round", json!({"target_ball_id": ball_id, "point": point, "round": round}));
                (self.rounds, self.round_way) = (round, Some(way));
                self.blocked.clear();
                self.quoted.clear();
                self.new_spot();
                Ok(self.leap_to(client, point, ctx).await)
            }
            Err(why) => {
                ctx.options.log_decision("drill_cannot_go_round", json!({"target_ball_id": ball_id, "why": why}));
                Ok(false)
            }
        }
    }

    /// Where the drill would go round the target `ball_id` to, and which way round that is, or why it may not.
    pub async fn round_place(
        &self,
        client: &mut impl GhostClient,
        ball_id: &Value,
        ctx: &ExecContext<'_>,
    ) -> Result<(Vec3, Vec3), String> {
        if self.rounds >= ROUNDS {
            return Err(format!("it went round {ROUNDS} times since a slug last hit"));
        }
        let unknown = || "where the ship and the target stand is not known".to_owned();
        let ship = client.call("get_ship_state", json!({})).await.map_err(|err| format!("{err:#}"))?;
        let (here, system) = (parse_vec3(&ship["position"]).ok_or_else(unknown)?, ship["solar_system_id"].as_u64());
        let target = self.raiders.iter().find(|ship| ship["ball_id"] == *ball_id).ok_or_else(unknown)?;
        let centre = place_in_view(client, target, here).await.ok_or_else(unknown)?;
        let from = sub(here, centre);
        let line = normalize(from).ok_or_else(unknown)?;
        let kept = self.round_way.and_then(|way| normalize(sub(way, scale(line, dot(way, line)))));
        let way = kept.or_else(|| perpendicular(line)).ok_or_else(unknown)?;
        let (sin, cos) = ROUND_DEG.to_radians().sin_cos();
        let point = add(centre, add(scale(from, cos), scale(way, norm(from) * sin)));
        ctx.options.check_destination(system.unwrap_or(0), point).map_err(|why| format!("{why:#}"))?;
        if let Some(zone) = ctx.options.overlay.slug_blocker(system.unwrap_or(0), point, centre, now_ms()) {
            return Err(format!("\"{}\", which stops slugs, stands in the line from there", zone.name));
        }
        match self.crowd_near(client, here, point).await {
            Some((why, _)) => Err(why),
            None => Ok((way, point)),
        }
    }

    /// Chooses a target out of reach to move up to, when it may leap back from a close target. It tries each target
    /// once, and again after it destroyed one or stopped short on its way. It takes the one that stands farthest from
    /// the other ships that the game lists, friends' aside, up to the drill's reach, and the nearest of those that
    /// stand as far apart. It shoots at it from some 4 km inside its reach, or halfway to where the ship would leap
    /// back when that is farther, on the way from the target to the ship. The drill chooses to go there, so it keeps
    /// away from any company that it might shoot near or be shot by: no other ship but a friend's may be within the
    /// drill's reach of there, nor within `abort_other_m`. Where it finds no such place, the log says why. Returns how
    /// far away the target is, and the point.
    /// Plans a move-up approach for a `pilot` drill whose target is listed outside `max_range_m`,
    /// closing from any listed distance to the drill's firing standoff while preserving avoid-zone,
    /// slug-blocker, `abort_other_m`, `group_fire` (other players), and `Raid` (NPC) safety checks.
    async fn plan_pilot_move_up(
        &mut self,
        client: &mut impl GhostClient,
        ctx: &mut ExecContext<'_>,
    ) -> Option<(f64, Vec3)> {
        if self.pilot_move_ups >= MAX_PILOT_MOVE_UPS {
            return None;
        }
        let max_m = self.params.max_range_m;
        let target = self
            .raiders
            .iter()
            .find(|ship| {
                !within(ship, max_m)
                    && ship["distance"].as_f64().is_some_and(f64::is_finite)
                    && self.is_wanted(ship)
            })?
            .clone();
        if self.params.moves.is_none() && self.params.min_range_m.is_none() {
            self.pilot_move_ups = MAX_PILOT_MOVE_UPS;
            let why = "pilot drill needs moves or min_range_m to move up to an out-of-range target";
            ctx.options.log_decision("drill_cannot_move_up", json!({"why": why, "targets": 1}));
            return None;
        }
        let ship = client.call("get_ship_state", json!({})).await.ok()?;
        let (here, system) = (parse_vec3(&ship["position"])?, ship["solar_system_id"].as_u64().unwrap_or(0));
        let Some(there) = place_in_view(client, &target, here).await else {
            self.pilot_move_ups = MAX_PILOT_MOVE_UPS;
            ctx.options.log_decision(
                "drill_cannot_move_up",
                json!({"why": "where the target pilot stands is not known"}),
            );
            return None;
        };
        let (Some(way), from_m) = (normalize(sub(here, there)), norm(sub(there, here))) else {
            return None;
        };
        if from_m <= max_m {
            return None;
        }
        if self.params.hunt_players && from_m > self.params.move_up_m.max(max_m) {
            return None;
        }
        let back_m = pilot_standoff_m(self.params.moves.as_ref(), self.params.min_range_m, max_m);
        let final_point = add(there, scale(way, back_m));
        let full_leg_m = norm(sub(final_point, here));
        let max_leg_m = crate::exec::nav::TRAVEL_MAX_M - 10_000.0;
        let (point, is_final_leg) = if full_leg_m > crate::exec::nav::TRAVEL_MAX_M {
            let step_dir = normalize(sub(final_point, here))?;
            (add(here, scale(step_dir, max_leg_m)), false)
        } else {
            (final_point, true)
        };
        let leg_m = norm(sub(point, here));
        let label = |ship: &Value| ship_type_label(ship).unwrap_or("another ship").to_owned();

        let mut refusal: Option<String> = None;
        if let Err(why) = ctx.options.check_destination(system, point) {
            refusal = Some(format!("{why:#}"));
        } else if is_final_leg
            && let Some(zone) = ctx.options.overlay.slug_blocker(system, point, there, now_ms())
        {
            refusal = Some(format!("\"{}\", which stops slugs, stands in the line from there", zone.name));
        } else if let Some(near_m) = self.params.abort_other_m {
            for other in self.others.iter().filter(|other| within(other, leg_m + near_m)) {
                let Some(at) = place_in_view(client, other, here).await else {
                    refusal = Some(format!("where {} stands is not known", label(other)));
                    break;
                };
                let off_m = norm(sub(at, point));
                if off_m <= near_m {
                    refusal = Some(format!(
                        "{} stands {:.1} km from where it would shoot from",
                        label(other),
                        off_m / 1000.0
                    ));
                    break;
                }
            }
        }
        if refusal.is_none()
            && let Some(snap) = self.snapshot.clone()
        {
            let target_id = ball_id_text(&target["ball_id"]);
            let clearance_m = ctx.limits.player_clearance_m.max(0.0);
            let mut other_players: Vec<NearbyShipSummary> = snap
                .all_players
                .iter()
                .filter(|p| {
                    !p.friend
                        && !p.empty_hull
                        && !p.is_shielded_non_aggressor()
                        && target_id.as_deref() != Some(p.ball_id.as_str())
                })
                .cloned()
                .collect();
            for p in &mut other_players {
                if p.position.is_none()
                    && p.distance_m <= leg_m + max_m.max(clearance_m).max(50_000.0)
                    && let Some(raw) = self
                        .others
                        .iter()
                        .find(|o| ball_id_text(&o["ball_id"]).as_deref() == Some(p.ball_id.as_str()))
                {
                    p.position = place_in_view(client, raw, here).await;
                }
            }
            if !other_players.is_empty() {
                if let Some(danger) = &snap.danger {
                    let company = crate::group_fire::Company::new(
                        here,
                        other_players,
                        ctx.limits.arms.clone(),
                        danger,
                    );
                    let at_point = company.danger_up_to(point);
                    if at_point.must_leave() {
                        refusal = Some(format!("other players near approach point: {}", at_point.reason()));
                    }
                } else if ctx.limits.in_fight && !ctx.limits.keep_distance {
                    if let Some(stronger) = snap
                        .stronger
                        .iter()
                        .find(|s| other_players.iter().any(|p| p.ball_id == s.ball_id))
                    {
                        refusal = Some(format!("stronger newcomer near approach point: {}", stronger.reason()));
                    }
                } else {
                    for p in &other_players {
                        match p.position {
                            Some(at) => {
                                let off_m = norm(sub(at, point));
                                if off_m <= clearance_m {
                                    refusal = Some(format!(
                                        "other player {} stands {:.1} km from approach point (clearance {:.1} km)",
                                        p.label(),
                                        off_m / 1000.0,
                                        clearance_m / 1000.0
                                    ));
                                    break;
                                }
                            }
                            None if !p.distance_m.is_finite() || p.distance_m <= leg_m + clearance_m => {
                                refusal = Some(format!(
                                    "where other player {} stands is not known while group_fire has no Leap model",
                                    p.label()
                                ));
                                break;
                            }
                            None => {}
                        }
                    }
                }
            }
            if refusal.is_none() && !snap.npcs.is_empty() {
                let (raid, _, _) = crate::exec::nav::listed_raiders_at(client, &snap, here, point, ctx).await;
                if raid.is_to_be_avoided() {
                    refusal = Some(format!("raiders near approach point: {}", raid.reason()));
                }
            }
        }

        if let Some(why) = refusal {
            self.pilot_move_ups = MAX_PILOT_MOVE_UPS;
            ctx.options.log_decision(
                "drill_cannot_move_up",
                json!({"targets": [{"target_ball_id": target["ball_id"], "from_m": from_m.round(), "why": why}]}),
            );
            return None;
        }
        ctx.options.log_decision(
            "drill_moves_up",
            json!({
                "target_ball_id": target["ball_id"],
                "pilot": self.params.pilot,
                "from_m": from_m.round(),
                "standoff_m": back_m.round(),
            }),
        );
        Some((from_m, point))
    }

    pub async fn plan_move_up(&mut self, client: &mut impl GhostClient, ctx: &mut ExecContext<'_>) -> Option<(f64, Vec3)> {
        if self.params.pilot.is_some() {
            return self.plan_pilot_move_up(client, ctx).await;
        }
        // A drill moves up no farther than `move_up_m`, by default twice its reach, so that it stays near where the
        // mission brought the ship.
        let (max_m, move_up_m) = (self.params.max_range_m, self.params.move_up_m);
        let untried = |ship: &&Value| !self.tried_moving_up.contains(&ship["ball_id"]) && self.is_wanted(ship);
        let out_of_reach = |ship: &&Value| !within(ship, max_m) && within(ship, move_up_m);
        let chosen_from: Vec<Value> = self.raiders.iter().filter(untried).filter(out_of_reach).cloned().collect();
        if chosen_from.is_empty() {
            return None;
        }
        let Some(min_m) = self.params.min_range_m else {
            self.tried_moving_up.extend(chosen_from.iter().map(|ship| ship["ball_id"].clone()));
            let why = "it moves up only where it leaps back from a close target, as hop_trigger_m or min_range_m asks unless \
                       leap_backoff is false";
            ctx.options.log_decision("drill_cannot_move_up", json!({"why": why, "targets": chosen_from.len()}));
            return None;
        };
        if !self.leaps {
            return None;
        }
        // Each choice is made once, as reading where all these ships are takes many requests.
        self.tried_moving_up.extend(chosen_from.iter().map(|ship| ship["ball_id"].clone()));
        let ship = client.call("get_ship_state", json!({})).await.ok()?;
        let (here, system) = (parse_vec3(&ship["position"])?, ship["solar_system_id"].as_u64().unwrap_or(0));
        let near_m = max_m.max(self.params.abort_other_m.unwrap_or(0.0));
        let label = |ship: &Value| ship_type_label(ship).unwrap_or("another ship").to_owned();
        // Only ships this close can be near a target or a point, and the places of all of them have to be known.
        let mut others = Vec::new();
        for other in self.others.iter().filter(|other| within(other, move_up_m + near_m)) {
            let Some(at) = place_in_view(client, other, here).await else {
                let why = format!("where {} stands is not known", label(other));
                ctx.options.log_decision("drill_cannot_move_up", json!({"why": why}));
                return None;
            };
            others.push((other, at));
        }
        let mut targets = Vec::new();
        for target in self.raiders.iter().filter(|target| within(target, move_up_m + max_m)) {
            targets.extend(place_in_view(client, target, here).await.map(|at| (target, at)));
        }
        let apart_m = |(target, at): &(&Value, Vec3)| {
            let all = targets.iter().filter(|(other, _)| other["ball_id"] != target["ball_id"]).map(|(_, place)| place);
            all.chain(others.iter().map(|(_, place)| place)).map(|place| norm(sub(*place, *at))).fold(max_m, f64::min)
        };
        let may_go = |(target, _): &&(&Value, Vec3)| chosen_from.iter().any(|ship| ship["ball_id"] == target["ball_id"]);
        let mut ranked: Vec<_> = targets.iter().filter(may_go).map(|target| (target, apart_m(target))).collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        let back_m = (max_m - 2.0 * MOVE_UP_GAP_M).max((min_m + max_m) / 2.0);
        let mut refused = Vec::new();
        for ((target, there), apart_m) in ranked {
            let (Some(way), from_m) = (normalize(sub(here, *there)), norm(sub(*there, here))) else {
                continue;
            };
            let point = add(*there, scale(way, back_m));
            let off_m = |(_, place): &&(&Value, Vec3)| norm(sub(*place, point));
            let nearest = others.iter().filter(|other| off_m(other) <= near_m).min_by(|a, b| off_m(a).total_cmp(&off_m(b)));
            let stopper = ctx.options.overlay.slug_blocker(system, point, *there, now_ms());
            let why = match (nearest, ctx.options.check_destination(system, point), stopper) {
                (Some(other), _, _) => format!("{} stands {:.1} km from where it would shoot from", label(other.0), off_m(&other) / 1000.0),
                (None, Err(why), _) => format!("{why:#}"),
                (None, Ok(()), Some(zone)) => format!("\"{}\", which stops slugs, stands in the line from there", zone.name),
                (None, Ok(()), None) => {
                    let (id, kind) = (&target["ball_id"], &target["type_name"]);
                    let why = json!({"target_ball_id": id, "type_name": kind, "from_m": from_m.round(), "apart_m": apart_m.round()});
                    ctx.options.log_decision("drill_moves_up", why);
                    return Some((from_m, point));
                }
            };
            refused.push(json!({"target_ball_id": target["ball_id"], "type_name": target["type_name"], "from_m": from_m.round(), "why": why}));
        }
        ctx.options.log_decision("drill_cannot_move_up", json!({"targets": refused}));
        None
    }

    /// Flies to `point`, from where the drill shoots at a target `from_m` away. The ship stops short where the game
    /// lists a ship that it did not when the ship set out, but one of the kinds that the drill shoots at, and then the
    /// drill judges anew where to move up to.
    pub async fn move_up(
        &mut self,
        client: &mut impl GhostClient,
        from_m: f64,
        point: Vec3,
        ctx: &mut ExecContext<'_>,
    ) -> Result<()> {
        let listed = list_ships(client).await?;
        let listed = listed["ships"].as_array().into_iter().flatten();
        let listed = listed.map(|ship| NearbyShipSummary::read(ship).ball_id).collect();
        ctx.lookout = Some(Lookout { listed, expected: self.allowed_types.to_vec() });
        let flown = fly_point(client, point, MOVE_UP_GAP_M, ctx).await;
        ctx.lookout = None;
        if flown?["multihop"]["stopped_short"] == true {
            self.tried_moving_up.clear();
        }
        if self.params.pilot.is_some() {
            self.pilot_move_ups = self.pilot_move_ups.saturating_add(1);
        }
        self.moved_up_from_m = Some(from_m);
        self.new_spot();
        self.watch_from = Instant::now();
        Ok(())
    }

    /// Loots what the nearest kill left that the drill has not tried to loot, as long as no ship but a friend's
    /// stands near it: no target within the distance that the drill leaps back from, nor another ship within its
    /// reach or `abort_other_m`, of those that the game listed at the last look. A kill that a target keeps it from
    /// it tries again once that target is gone. Whether there was such a kill.
    pub async fn loot_next(&mut self, client: &mut impl GhostClient, ctx: &mut ExecContext<'_>) -> Result<bool> {
        if !self.params.loot_kills {
            return Ok(false);
        }
        let guards = &self.guards;
        let free = self.guarded.extract_if(.., |(_, guard, _)| !guards.contains(guard)).map(|(kill, ..)| kill);
        self.unlooted.extend(free);
        if self.unlooted.is_empty() {
            return Ok(false);
        }
        let ship = client.call("get_ship_state", json!({})).await?;
        let Some(here) = parse_vec3(&ship["position"]) else {
            return Ok(false);
        };
        let off_m = |kill: &Kill| norm(sub(kill.at, here));
        let nearest = (0..self.unlooted.len()).min_by(|&a, &b| off_m(&self.unlooted[a]).total_cmp(&off_m(&self.unlooted[b])));
        let kill = self.unlooted.swap_remove(nearest.unwrap_or(0));
        let limit = self.params.loot_limits.as_ref().and_then(|limits| kill.out_of_limits(off_m(&kill), limits));
        let tried = if let Some(why) = limit {
            Err((why, None))
        } else if let Some(crowd) = self.crowd_near(client, here, kill.at).await {
            Err(crowd)
        } else {
            self.loot_kill(client, &kill, here, ctx).await?.map_err(|why| (why, None))
        };
        match tried {
            Ok(()) => {
                self.looted += 1;
                self.new_spot();
            }
            Err((why, guard)) => {
                let what = json!({"ball_id": kill.ball_id, "type_name": kill.type_name});
                ctx.options.log_decision("kill_not_looted", json!({"kill": what, "why": why}));
                match guard {
                    Some(guard) => {
                        if !self.guards.contains(&guard) {
                            self.guards.push(guard.clone());
                        }
                        self.guarded.push((kill, guard, why));
                    }
                    None => self.left.push((kill, why)),
                }
            }
        }
        self.watch_from = Instant::now();
        Ok(true)
    }

    /// Leaves the kills that the drill has not looted to the daemon, for what kept it from them may pass, and takes its others
    /// out of what the looks at the ships around have booked.
    async fn hand_over_kills(&mut self, client: &mut impl GhostClient) {
        if self.killed.is_empty() {
            return;
        }
        let ship = client.call("get_ship_state", json!({})).await.unwrap_or_default();
        let guarded = std::mem::take(&mut self.guarded).into_iter().map(|(kill, ..)| kill);
        let refused = std::mem::take(&mut self.left).into_iter().map(|(kill, _)| kill);
        let left: Vec<Kill> = std::mem::take(&mut self.unlooted).into_iter().chain(guarded).chain(refused).collect();
        let Some(mut kept) = client.kept() else { return };
        let is_ours = |id: &str| self.killed.iter().any(|killed| ball_id_text(killed).as_deref() == Some(id));
        kept.struck.retain(|id, _| !is_ours(id));
        kept.kills.retain(|kill| !is_ours(&kill.ball_id));
        let Some(system) = ship["solar_system_id"].as_u64().filter(|_| self.params.leaves_kills) else { return };
        kept.kills.extend(left.into_iter().filter_map(|kill| {
            Some(KillLeft {
                ball_id: ball_id_text(&kill.ball_id)?,
                type_name: kill.type_name.as_str().unwrap_or_default().to_owned(),
                at: kill.at,
                within_m: LEFT_WITHIN_M,
                solar_system_id: system,
                since: Instant::now(),
            })
        }));
    }

    /// Flies to what `kill` left, loots it and stays until the game has emptied it. Why it does not.
    pub async fn loot_kill(
        &self,
        client: &mut impl GhostClient,
        kill: &Kill,
        here: Vec3,
        ctx: &mut ExecContext<'_>,
    ) -> Result<Result<(), String>> {
        let Some((id, object, at)) = left_at(client, kill.at, LEFT_WITHIN_M, here, None).await? else {
            return Ok(Err("nothing lies where it was destroyed".into()));
        };
        let way = client.call("get_direction", json!({"ball_id": object["ball_id"]})).await.ok();
        if let Some(why) = come_into_reach(client, &id, way.and_then(|way| way["distance"].as_f64()).unwrap_or(0.0), ctx).await? {
            return Ok(Err(why));
        }
        let answer = match loot_with_room(client, &id, self.params.room_m3, ctx).await? {
            Ok(answer) => answer,
            Err(err) => return Ok(Err(format!("{err:#}"))),
        };
        let killed = json!({"ball_id": kill.ball_id, "type_name": kill.type_name});
        let (kind, group, contents) = (&object["type_name"], &object["group_name"], &answer["contents"]);
        let looted = json!({"ball_id": id, "type": kind, "group": group, "at": at, "kill": killed, "contents": contents});
        ctx.options.log_decision("looted", looted);
        see_emptied(client, None, ctx).await?;
        Ok(Ok(()))
    }

    /// Why the drill keeps away from `point`: a target within the distance that it leaps back from, which it also
    /// returns, or another ship but a friend's within its reach or `abort_other_m`, of those that the game listed at
    /// the last look.
    pub async fn crowd_near(&self, client: &mut impl GhostClient, here: Vec3, point: Vec3) -> Option<(String, Option<Value>)> {
        let to_m = norm(sub(point, here));
        let close_m = self.params.min_range_m.unwrap_or(0.0);
        let near_m = self.params.max_range_m.max(self.params.abort_other_m.unwrap_or(0.0));
        let raiders = self.raiders.iter().map(|ship| (ship, close_m, true));
        for (ship, keep_m, is_target) in raiders.chain(self.others.iter().map(|ship| (ship, near_m, false))) {
            // Only a ship this close to the ship can be that close to the point.
            if keep_m <= 0.0 || !within(ship, to_m + keep_m) {
                continue;
            }
            let label = ship_type_label(ship).unwrap_or("another ship");
            let Some(at) = place_in_view(client, ship, here).await else {
                return Some((format!("where {label} stands is not known"), None));
            };
            let apart_m = norm(sub(at, point));
            if apart_m <= keep_m {
                let guard = is_target.then(|| ship["ball_id"].clone());
                return Some((format!("{label} stands {:.1} km from it", apart_m / 1000.0), guard));
            }
        }
        None
    }

    /// Whether the ship flies no faster than the drill may fire at, as after a Leap once it has slowed down, and has
    /// watched the target for long enough to know its course. Without a target, whether the game has had the time to
    /// list the ships around since the ship slowed down.
    pub fn has_looked_enough(&self) -> bool {
        match &self.target {
            Some(_) if self.ship_mps > self.params.max_ship_mps => false,
            Some(_) if self.params.ship.is_some() && !self.ship_at_rest => false,
            Some(_) => self.track.knows_course() && self.track.tells_turn(),
            None => self.params.pilot.is_some() || self.slow_since.is_some_and(|since| since.elapsed() >= SHIPS_LISTED),
        }
    }

    /// Looks at the ship after a Leap until the game shows it as it moves. For a moment after a Leap ends, the game goes
    /// on moving the ship as the Leap would have, until the server's word that it ended arrives, and then puts it back,
    /// so that a look then shows the ship hundreds of m/s too fast. The game shows it as it moves once two looks in a row
    /// show it slowing down as it coasts, timed by how far it has come between them, as the game's places are of its
    /// last tick. A ship too slow to time by its way is shown as it moves.
    pub async fn wait_for_true_state(&self, client: &mut impl GhostClient) {
        let tau_s = self.track.coast_tau_s.unwrap_or(COAST_TAU_S);
        let ends = Instant::now() + SETTLES_WITHIN;
        let mut last: Option<(Vec3, Vec3)> = None;
        while Instant::now() < ends && self.eyes.breaks_off.borrow().is_none() {
            let state = client.call("get_ship_state", json!({})).await.unwrap_or_default();
            let Some(now) = parse_vec3(&state["position"]).zip(parse_vec3(&state["velocity"])) else {
                return;
            };
            let coasts = |was: (Vec3, Vec3)| flown_s(was, now).is_none() || coasted_s(was, now, tau_s).is_some();
            if flown_s(now, now).is_none() || last.is_some_and(coasts) {
                return;
            }
            if last.is_none_or(|was| flown_s(was, now).is_some_and(|dt| dt > 0.0)) {
                last = Some(now);
            }
            wait_out(client, QUICK).await;
        }
    }

    /// Looks where the target is, after taking in what the eyes saw, so that a shot aims by a look of this moment, and in
    /// the same tick where each player's ship within a slug's reach is. `None` when there is no target, or the look at it
    /// cannot be read.
    pub async fn sight(&mut self, client: &mut impl GhostClient) -> Option<Sight> {
        let ball_id = self.target.as_ref().map(|target| target["ball_id"].clone())?;
        self.take_in();
        let players = self.players();
        let asked = Instant::now();
        let with_nose = self.ship_mps > 1.0 || self.has_helm;
        let ([state, way, input], found) = Track::ask_with(client, &ball_id, with_nose, &players).await;
        self.eyes.friends.borrow_mut().saw_all(&players, asked, state.as_ref(), &found);
        self.passers.saw_all(&players, asked, state.as_ref(), &found);
        self.saw(&ball_id, asked, state.as_ref(), way.as_ref(), input.as_ref())
    }

    /// Whether a slug along `ways` keeps clear of where each player's ship will be as it flies past, by their courses, or
    /// else why the drill ends where it would pass near a stranger's. Where it would pass near a friend's, the drill passes
    /// over its target first, and where the course of one is not known yet, it waits for the next looks, which tell it
    /// within a second of the first.
    pub async fn passes_players(&mut self, client: &mut impl GhostClient, ways: &[SlugWay]) -> Result<bool, String> {
        match (self.passers.clear_of(ways, &self.others), self.passers.clear_of(ways, &self.friends)) {
            (Some(false), _) => Err("a player ship is near the line of fire".into()),
            (_, Some(false)) => {
                self.pass_over(client).await;
                Ok(false)
            }
            (None, _) | (_, None) => {
                wait_out(client, EYES_EVERY).await;
                Ok(false)
            }
            (Some(true), Some(true)) => Ok(true),
        }
    }

    /// The players' ships, of friends and strangers, within the reach of a slug, at which the drill looks with its target
    /// so that each slug keeps clear of them.
    pub fn players(&self) -> Vec<Value> {
        near_players(&self.others).chain(near_players(&self.friends)).cloned().collect()
    }

    /// Looks at the target until its course is known and could show a turn, for at most as long as the looks that tell it
    /// span, as after a Leap that saw no look at it.
    pub async fn sight_course(&mut self, client: &mut impl GhostClient) -> Option<Sight> {
        let until = Instant::now() + Duration::from_secs_f64(ghost_world::track::WINDOW_S);
        loop {
            let sight = self.sight(client).await;
            let known = sight.as_ref().is_none_or(|sight| sight.course.is_some() && self.track.tells_turn());
            if known || Instant::now() >= until {
                return sight;
            }
            wait_out(client, LOOKS_EVERY).await;
        }
    }

    /// Takes in the looks of the eyes at the drill's target and at the players' ships, oldest first.
    pub fn take_in(&mut self) {
        let mut looks = std::mem::take(&mut *self.eyes.seen.borrow_mut());
        looks.sort_by_key(|look| look.1);
        let target = self.target.as_ref().map(|target| target["ball_id"].clone());
        for (ball_id, asked, state, way) in looks.into_iter().filter(|look| target.as_ref() == Some(&look.0)) {
            self.saw(&ball_id, asked, Some(&state), Some(&way), None);
        }
        let mut looks = std::mem::take(&mut *self.eyes.players_seen.borrow_mut());
        looks.sort_by_key(|look| look.1);
        for (ball_id, asked, state, way) in looks {
            self.passers.saw(&ball_id, asked, &state, &way);
        }
    }

    /// Takes in what the game told of the ship's state and the direction to the target `ball_id` for a question asked at
    /// `asked`, and how far off its course put the target where the looks now tell.
    pub fn saw(
        &mut self,
        ball_id: &Value,
        asked: Instant,
        state: Option<&Value>,
        way: Option<&Value>,
        input: Option<&Value>,
    ) -> Option<Sight> {
        self.sighted = self.sighted.max(Some(asked));
        let sight = self.track.saw(ball_id, asked, state, way, input);
        let checked = std::mem::take(&mut self.track.checks);
        if let Some(target) = self.target.as_ref().filter(|_| !checked.is_empty()) {
            let kind = ship_type_label(target).unwrap_or("target").to_owned();
            self.ahead.entry(kind).or_default().extend(checked);
        }
        let sight = sight?;
        if let Some(seen) = self.track.seen.last().filter(|seen| seen.asked == asked) {
            self.looks.push(look_record(ball_id, seen, sight.target_velocity()));
        }
        self.ship_mps = norm(sight.ship_velocity);
        if let Some(velocity) = sight.target_velocity() {
            self.eyes.target_velocity.set(velocity);
        }
        if let Some(name) = self.params.ship {
            let to_target = sub(sight.target, sight.ship);
            let distance_m = norm(to_target);
            let line = normalize(to_target).unwrap_or([1.0, 0.0, 0.0]);
            let rel = sub(sight.ship_velocity, sight.target_velocity().unwrap_or([0.0; 3]));
            let cross_mps = norm(sub(rel, scale(line, dot(rel, line))));
            self.ship_flight.record(asked, distance_m, cross_mps);
            if let Some(course) = sight.course {
                if norm(course.velocity) >= STILL_MPS {
                    self.refuse_ship(format!("{REFUSED_SHIP}: ship \"{name}\" is moving"));
                } else if !self.ship_at_rest {
                    self.ship_at_rest = true;
                    self.eyes.set_steers(self.has_helm);
                }
            }
        }
        self.last_sight = Some((ball_id.clone(), sight.clone()));
        Some(sight)
    }

    /// Logs the looks at the target, and how the ship moved round each target that the helm has left, since the drill
    /// last did.
    pub fn log_moved(&mut self, ctx: &ExecContext<'_>) {
        for record in self.looks.drain(..) {
            ctx.options.log_decision("drill_look", record);
        }
        for record in self.eyes.moved.take() {
            ctx.options.log_decision("drill_moved", record);
        }
    }

    /// Why each gun cannot fire now, by one look at what the ship can do, once the guns that this look shows online
    /// have joined the drill. An unarmed drill's guns count as ready as they are, so that the drill neither loads them
    /// nor switches them on.
    pub async fn held_up(&mut self, client: &mut impl GhostClient) -> Vec<Option<String>> {
        if self.params.unarmed {
            return vec![None; self.weapons.len()];
        }
        let abilities = client.call("list_abilities", json!({})).await.unwrap_or_default();
        let is_online = |module: &ResolvedModule| {
            let mut modules = abilities["modules"].as_array().into_iter().flatten();
            modules.any(|listed| listed["module_id"] == module.module_id && listed["online"] == true)
        };
        let (joined, idle): (Vec<_>, Vec<_>) = std::mem::take(&mut self.idle).into_iter().partition(is_online);
        self.idle = idle;
        self.weapons.extend(joined.into_iter().map(Weapon::new));
        if !self.is_beam
            && abilities["modules"].as_array().is_some_and(|modules| {
                self.weapons.iter().any(|w| {
                    modules
                        .iter()
                        .any(|m| m["module_id"] == w.module.module_id && m["fire_mode"] == "beam")
                })
            })
        {
            self.is_beam = true;
        }
        self.weapons.iter().map(|weapon| why_held_up(&abilities, &weapon.module.module_id)).collect()
    }

    /// Leaps away from a target that is closer than the mission wants. Whether the ship did.
    pub async fn back_off(
        &mut self,
        client: &mut impl GhostClient,
        sight: &Sight,
        ctx: &mut ExecContext<'_>,
    ) -> bool {
        let pulse = self.params.min_range_m.filter(|_| self.leaps).and_then(|min_m| {
            let max_m = self.params.max_range_m.max(min_m + 2_000.0);
            let (ship, ship_velocity, target, velocity) = (sight.ship, sight.ship_velocity, sight.target, sight.target_velocity());
            let tau_s = self.track.coast_tau_s.unwrap_or(COAST_TAU_S);
            plan_leap_pulse(ship, ship_velocity, target, velocity.unwrap_or_default(), min_m, max_m, tau_s)
        });
        let Some(pulse) = pulse else {
            return false;
        };
        self.leap_to(client, add(sight.ship, scale(pulse.heading, pulse.predicted_gain_m + 2_000.0)), ctx).await
    }

    /// Leaps away when NPC ships that could hit the ship, by the danger estimate, stand closer than the drill leaps
    /// back from, other than the target, from which it backs off. It goes to the best place a Leap of up to the drill's
    /// reach away in 26 directions, by [`Worth`], when that is better than staying. It judges this once for each set of
    /// raiders that close, and again when one comes or goes. When the Leap does not engage, for heat or capacitor, the
    /// drill breaks off, so that the ship casts away. Whether the ship leapt.
    pub async fn leap_out(&mut self, client: &mut impl GhostClient, ctx: &mut ExecContext<'_>) -> Result<bool> {
        let (Some(min_m), Some(snap)) = (self.params.min_range_m, self.snapshot.as_ref()) else {
            return Ok(false);
        };
        let limits = &ctx.options.limits;
        let npcs: Vec<&Value> = self.raiders.iter().chain(&self.others).filter(|ship| ship["npc"] == true).collect();
        let target = self.target.as_ref().map(|target| target["ball_id"].clone());
        let close = npcs.iter().filter(|ship| within(ship, min_m) && target.as_ref() != Some(&ship["ball_id"]));
        let close = snap.raid_by(close.map(|ship| NearbyShipSummary::read(ship)), limits).raiders;
        let mut ids: Vec<String> = close.iter().map(|raider| raider.ball_id.clone()).collect();
        ids.sort();
        if ids.is_empty() || ids == self.judged_close {
            self.judged_close = ids;
            return Ok(false);
        }
        let Ok(state) = client.call("get_ship_state", json!({})).await else {
            return Ok(false);
        };
        let Some(here) = parse_vec3(&state["position"]) else {
            return Ok(false);
        };
        let (system, max_m) = (state["solar_system_id"].as_u64().unwrap_or(0), self.params.max_range_m);
        // Only these could hurt the ship where a Leap takes it, and the target has to stay in reach.
        let could_hurt = |ship: &NearbyShipSummary| {
            let nearest = NearbyShipSummary { distance_m: (ship.distance_m - max_m).max(0.0), ..ship.clone() };
            target.as_ref().is_some_and(|id| ship.ball_id == *id) || !snap.raid_by([nearest].into_iter(), limits).raiders.is_empty()
        };
        let mut places = Vec::new();
        for ship in npcs.iter().map(|ship| (*ship, NearbyShipSummary::read(ship))).filter(|(_, read)| could_hurt(read)) {
            places.extend(place_in_view(client, ship.0, here).await.map(|at| (ship.1, at)));
        }
        let target = places.iter().find(|(ship, _)| target.as_ref().is_some_and(|id| ship.ball_id == *id));
        let target = target.map(|(_, at)| *at);
        let raid_by = |raiders: Vec<NearbyShipSummary>| snap.raid_by(raiders.into_iter(), limits);
        let worth = |point| Worth::at(point, &places, target, (min_m, max_m), &raid_by);
        let steps = [-1.0, 0.0, 1.0];
        let ways = steps.into_iter().flat_map(|x| steps.into_iter().flat_map(move |y| steps.map(move |z| [x, y, z])));
        let points = ways.filter_map(normalize).flat_map(|way| LEAP_OUT_SHARES.map(|share| add(here, scale(way, share * max_m))));
        let points = points.filter(|point| ctx.options.check_destination(system, *point).is_ok());
        let stay = worth(here);
        let mut best = (here, stay);
        for point in points {
            let there = worth(point);
            if there < best.1 {
                best = (point, there);
            }
        }
        self.judged_close = ids;
        let near: Vec<_> = close.iter().map(|raider| json!({"type_name": raider.type_name, "distance_m": raider.distance_m.round()})).collect();
        let damage = |of: f64| (of * 10.0).round() / 10.0;
        if best.0 == here {
            ctx.options.log_decision("drill_stays", json!({"close": near, "damage_here": damage(stay.damage)}));
            return Ok(false);
        }
        let (leap_m, there_hp) = (norm(sub(best.0, here)).round(), damage(best.1.damage));
        let why = json!({"close": near, "leap_m": leap_m, "damage_here": damage(stay.damage), "damage_there": there_hp});
        ctx.options.log_decision("drill_leaps_out", why);
        if self.leap_to(client, best.0, ctx).await {
            return Ok(true);
        }
        let listed = close.iter().map(|raider| format!("{} {:.1} km", raider.label(), raider.distance_m / 1000.0));
        let why = format!("{} within {:.0} km, and the Leap away did not engage", listed.collect::<Vec<_>>().join(", "), min_m / 1000.0);
        Err(break_off(client, "aborted during kite_drill", &[why]).await)
    }

    /// Leaps to `point`. Whether the Leap engaged, which it has to for the drill to back off again.
    pub async fn leap_to(&mut self, client: &mut impl GhostClient, point: Vec3, ctx: &mut ExecContext<'_>) -> bool {
        self.leaps = false;
        let module = match crate::exec::leap::kept_online_leap_id(client, None, None) {
            Some(id) => Some(id),
            None => crate::resolve::resolve_usable_leap_id(client, None).await,
        };
        if let Some(module) = module {
            let [x, y, z] = point;
            let flight = json!({"ball_id": 0, "x": x, "y": y, "z": z, "distance": 500.0, "go_around": false});
            let _ = order_flight(client, flight).await;
            let mut leg = LeapLeg::toward(client, module, point, 500.0, ctx.options).await;
            self.leaps = leg.fly(client, true).await;
            self.leap_pulses += usize::from(self.leaps);
            if self.leaps {
                self.new_spot();
            }
        }
        self.leaps
    }

    /// Leaps across the line to the target before a slug, to the other side than the last time, so that the ship stays
    /// where it is: square to the line from halfway between here and where the last Leap across began, so that the two
    /// go opposite ways. A ship let go after `t` s comes to rest `leap_mps * t` beyond where it would have without the
    /// Leap, and the Leap goes as far beyond that as the model has the ship let go at `cross_mps`, times what the speed
    /// across at the look after the last one called for. That look is the one by which the guns fire, and is `None`
    /// where there was none. `Err` says why the drill ends, when the ship cannot leap across.
    pub async fn cross(
        &mut self,
        client: &mut impl GhostClient,
        sight: &Sight,
        cross_mps: f64,
        ctx: &mut ExecContext<'_>,
    ) -> Result<Option<Sight>, String> {
        let from = self.crossed.map_or(sight.ship, |(_, began)| scale(add(sight.ship, began), 0.5));
        let line = normalize(sub(sight.target, from)).unwrap_or([1.0, 0.0, 0.0]);
        let square = |way: Vec3| normalize(sub(way, scale(line, dot(way, line))));
        let way = self.crossed.and_then(|(way, _)| square(scale(way, -1.0))).or_else(|| perpendicular(line));
        let module = match crate::exec::leap::kept_online_leap_id(client, None, None) {
            Some(id) => Some(id),
            None => crate::resolve::resolve_usable_leap_id(client, None).await,
        };
        let (Some(way), Some(module)) = (way, module) else {
            return Err("the ship has no Leap to cross the line with".into());
        };
        let ship = self.snapshot.as_ref().and_then(|snap| snap.ship_ball_id.clone());
        let leap_mps = leap_speed_mps(client, ship.as_deref()).await;
        if leap_mps <= cross_mps {
            return Err(format!("the ship leaps at {leap_mps:.0} m/s, too slow to cross the line at {cross_mps:.0} m/s"));
        }
        let tau_s = coast_tau_s(client).await;
        self.track.coast_tau_s = Some(tau_s);
        let beyond_m = self.cross_gain * leap_mps * tau_s * (leap_mps / (leap_mps - cross_mps)).ln();
        let rests = add(sight.ship, scale(sight.ship_velocity, tau_s));
        let system = self.snapshot.as_ref().map_or(0, |snap| snap.solar_system_id);
        let to = |way: Vec3| (way, add(rests, scale(way, beyond_m)));
        let allowed = [to(way), to(scale(way, -1.0))].into_iter().find(|(_, point)| ctx.options.check_destination(system, *point).is_ok());
        let Some((way, point)) = allowed else {
            return Err("no place across the line to the target is allowed".into());
        };
        let [x, y, z] = point;
        let _ = order_flight(client, json!({"ball_id": 0, "x": x, "y": y, "z": z, "distance": 500.0, "go_around": false})).await;
        let mut leg = LeapLeg::into(client, module, point, leap_mps, ctx.options).await;
        if !leg.fly(client, true).await {
            return Err("the Leap across the line to the target did not engage".into());
        }
        (self.leap_pulses, self.crossed) = (self.leap_pulses + 1, Some((way, sight.ship)));
        self.wait_for_true_state(client).await;
        let after = self.sight_course(client).await;
        let across_mps = after.as_ref().map_or(0.0, |after| dot(after.ship_velocity, way));
        if across_mps > 0.0 {
            self.cross_gain = (self.cross_gain * cross_mps / across_mps).clamp(0.5, 2.0);
        }
        Ok(after)
    }

    /// Re-verifies right before an order to fire that a `pilot` target is still in the newest raw `list_ships`, still
    /// flown by `pilot_id`, and (when armed) still not on `never_attack` or a friend/tribe member. Holds fire without
    /// ending the drill on a transient `list_ships` failure, a missing target, or a missing `pilot_id`.
    pub async fn verify_pilot_before_fire(
        &mut self,
        client: &mut impl GhostClient,
        pilot_id: u64,
        target: &Value,
        _ctx: &ExecContext<'_>,
    ) -> PilotCheck {
        let target_id = ball_id_text(&target["ball_id"]).unwrap_or_default();
        let Ok(ships) = client.call("list_ships", json!({})).await else {
            return PilotCheck::Hold;
        };
        let entries = ships["ships"].as_array().map_or(&[][..], Vec::as_slice);
        if let Some(other) = entries.iter().find(|ship| {
            is_pilot_id(ship, pilot_id) && ball_id_text(&ship["ball_id"]).as_deref() != Some(target_id.as_str())
        }) {
            let other_id = ball_id_text(&other["ball_id"]).unwrap_or_default();
            if !other_id.is_empty() {
                self.pilot_ship = Some(other_id.clone());
            }
            return PilotCheck::End(format!("pilot {pilot_id} changed ship from {target_id} to {other_id}"));
        }
        let Some(ship) = entries.iter().find(|ship| ball_id_text(&ship["ball_id"]).as_deref() == Some(target_id.as_str())) else {
            return PilotCheck::Hold;
        };
        let other_pilot = character_id(&ship["pilot_id"]).is_some_and(|id| id != pilot_id);
        if other_pilot || ship["npc"] == true {
            return PilotCheck::End(format!("ship {target_id} is no longer flown by pilot {pilot_id}"));
        }
        if !is_pilot_id(ship, pilot_id) {
            return PilotCheck::Hold;
        }
        PilotCheck::Ok
    }

    /// Fires one ready gun (used by a spar, which fires one slug per consent). `Ok(None)` when none fired, or `Err`
    /// when a stranger enters the line of fire on the fresh sight.
    pub async fn fire(&mut self, client: &mut impl GhostClient, ctx: &ExecContext<'_>) -> Result<Option<Shot>, String> {
        let mut fired = Vec::new();
        self.fire_volley(client, &mut fired, ctx).await?;
        Ok(fired.pop())
    }

    /// Fires every gun that is ready right now in one salvo (keeping `eyes.fires` held and sharing the pre-fire
    /// `list_abilities`, pilot verification, and `list_game_messages` checks across the salvo), refreshing `sight` and
    /// player clearance right before each gun fires. Stops after one gun when firing one-by-one (spar, doubted line,
    /// `cross_mps`, or `follow_lead`) or once the target is already doomed or capacitor/shot limits are reached.
    /// Returns `Err` when a stranger enters the line of fire on a fresh sight.
    pub async fn fire_volley(
        &mut self,
        client: &mut impl GhostClient,
        pending: &mut Vec<Shot>,
        ctx: &ExecContext<'_>,
    ) -> Result<usize, String> {
        let Some(target) = self.target.clone() else {
            return Ok(0);
        };
        let held_up = self.held_up(client).await;
        let ready: Vec<usize> =
            (0..held_up.len()).filter(|&gun| held_up[gun].is_none() && self.weapons[gun].cycle.is_none()).collect();
        drop(held_up);
        if ready.is_empty()
            || self.shots + self.on_way.len() >= self.params.max_shots.max(1)
            || self.capacitor_mj < SHOT_MIN_CAP_MJ
        {
            return Ok(0);
        }
        if let Some(pilot_id) = self.params.pilot {
            match self.verify_pilot_before_fire(client, pilot_id, &target, ctx).await {
                PilotCheck::Ok => {}
                PilotCheck::Hold => return Ok(0),
                PilotCheck::End(why) => {
                    self.pilot_ended = Some(why);
                    return Ok(0);
                }
            }
            // Fresh shield check right before the first slug: hold fire while raised; unknown or stale does not stop.
            if self.shots == 0
                && self.on_way.is_empty()
                && !self.params.unarmed
                && let Some(feed) = &ctx.limits.shield_feed
            {
                let ship_name = target["name"].as_str().unwrap_or("");
                let reading = feed.lookup_fresh(pilot_id, ship_name, now_ms());
                let who = target["pilot_name"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .unwrap_or("target");
                if reading.state.is_raised() {
                    let summary = reading.summary();
                    if !self.shield_hold_logged {
                        self.shield_hold_logged = true;
                        ctx.options.log_decision(
                            "drill_shield_hold",
                            json!({
                                "pilot": pilot_id,
                                "pilot_name": who,
                                "ship": ship_name,
                                "target_shield": reading,
                            }),
                        );
                        ctx.options.say(&format!(
                            "kite_drill holding fire on {who} ({ship_name}): shield {summary}"
                        ));
                    }
                    let since = *self.shield_held_since.get_or_insert_with(Instant::now);
                    self.held_for_shield = Some(reading);
                    if self.params.watch.is_zero() || since.elapsed() >= self.params.watch {
                        self.pilot_ended = Some(format!("target shield is {summary} (held fire)"));
                    }
                    return Ok(0);
                }
                if self.shield_hold_logged {
                    self.shield_hold_logged = false;
                    self.shield_held_since = None;
                    self.held_for_shield = None;
                    let summary = reading.summary();
                    ctx.options.log_decision(
                        "drill_shield_clear",
                        json!({
                            "pilot": pilot_id,
                            "pilot_name": who,
                            "ship": ship_name,
                            "target_shield": reading,
                        }),
                    );
                    ctx.options.say(&format!(
                        "kite_drill shield clear on {who} ({ship_name}): {summary}"
                    ));
                }
            }
        }
        let clear_of: Vec<Value> = self.others.iter().chain(&self.friends).cloned().collect();
        // What the game tells from here on is of this salvo or a later one.
        let after = if self.params.ship.is_some() {
            None
        } else {
            messages(client).await.map(|told| told.last().and_then(|m| m["time"].as_f64()).unwrap_or(0.0))
        };
        let one_by_one = self.params.spar.is_some()
            || self.params.cross_mps.is_some()
            || self.doubted.as_ref() == Some(&target["ball_id"]);
        let probe_cap = self.probe_limit(&target["ball_id"]);
        let mut count_fired = 0;
        for gun in ready {
            if self.shots + self.on_way.len() >= self.params.max_shots.max(1)
                || self.capacitor_mj < SHOT_MIN_CAP_MJ
                || self.eyes.breaks_off.borrow().is_some()
                || (count_fired > 0 && self.is_doomed(&target))
                || probe_cap.is_some_and(|limit| self.unproved_for(&target["ball_id"]) >= limit)
            {
                break;
            }
            let weapon = &mut self.weapons[gun];
            if !self.params.unarmed && weapon.slugs.is_none() {
                weapon.slugs = charges(client, &weapon.module.module_id).await.map(|charges| count(&charges));
            }
            // Each slug aims by a look of this moment, and its way keeps clear of where players' ships will be.
            let Some(sight) = self.sight(client).await else {
                break;
            };
            if self.params.ship.is_none() {
                let Some(ways) = self.ways(&sight) else {
                    break;
                };
                match (self.passers.clear_of(&ways, &self.others), self.passers.clear_of(&ways, &self.friends)) {
                    (Some(true), Some(true)) => {}
                    (Some(false), _) => return Err("a player ship is near the line of fire".into()),
                    (_, Some(false)) => {
                        self.pass_over(client).await;
                        break;
                    }
                    (None, _) | (_, None) => break,
                }
            }
            let Some(shot) = self.fire_gun(client, gun, &target, sight, after, &clear_of).await else {
                break;
            };
            let unarmed = self.params.unarmed;
            let followed = shot.follow_lead;
            let weapon = &mut self.weapons[gun];
            weapon.cycle = Some((shot.at, false));
            // Its next shot counts from one slug fewer, also where the drill has not counted them since.
            weapon.slugs = weapon.slugs.map(|slugs| if unarmed { slugs } else { slugs - 1.0 });
            self.slugs_fired += 1;
            self.first_shot_ms.get_or_insert(shot.at_ms);
            pending.push(shot);
            self.on_way = on_way(pending);
            count_fired += 1;
            if one_by_one || followed {
                break;
            }
        }
        Ok(count_fired)
    }

    /// Whether the gun of the next slug turns its aim along the target's lead until the slug has left: as the mission
    /// says, or the other way for every second slug where it alternates.
    pub fn follows_lead(&self) -> bool {
        self.params.follow_lead != (self.params.alternate_follow_lead && self.slugs_fired % 2 == 1)
    }

    /// How long after its order to fire the drill takes it that the next slug leaves, which it aims by: as the mission
    /// says, or the other time for the third and fourth of every four slugs where it alternates, so that each time sees
    /// the ship leap across the line to both sides.
    pub fn launch_s(&self) -> f64 {
        let other = self.params.alternate_launch_s.filter(|_| (self.slugs_fired / 2) % 2 == 1);
        other.unwrap_or(self.params.launch_s)
    }

    /// The ways that a slug fired now by `sight`, with the aim of the next slug, could take: from where the ship is when
    /// it leaves by the time that the slug aims by, and by the other where the drill alternates, as only one of them is
    /// right. `None` when the target is too fast to hit.
    pub fn ways(&self, sight: &Sight) -> Option<Vec<SlugWay>> {
        let speed_mps = self.params.slug_speed_mps;
        let to = aim_after(sight, speed_mps, self.launch_s())?.to;
        let times = [Some(self.params.launch_s), self.params.alternate_launch_s].into_iter().flatten();
        Some(times.map(|leaves_s| way_after(sight, to, speed_mps, leaves_s)).collect())
    }

    /// Fires the gun `gun` at `target` by `sight`, and turns its aim where the mission says so. `None` when the game
    /// refuses that.
    pub async fn fire_gun(
        &mut self,
        client: &mut impl GhostClient,
        gun: usize,
        target: &Value,
        sight: Sight,
        after: Option<f64>,
        clear_of: &[Value],
    ) -> Option<Shot> {
        let (module_id, slugs, launch_s) = (self.weapons[gun].module.module_id.clone(), self.weapons[gun].slugs, self.launch_s());
        let Aim { to: aim, lead_s: flight_s, .. } = aim_after(&sight, self.params.slug_speed_mps, launch_s)?;
        if !self.params.unarmed
            && let Some(reach_m) = ghost_world::wire::combat_weapon_range_m(&self.weapons[gun].module.type_name)
            && (flight_s - launch_s).max(0.0) * self.params.slug_speed_mps > reach_m
        {
            return None;
        }
        let look_age_s = sight.at.elapsed().as_secs_f64();
        let order = weapon_aim_order(&module_id, aim);
        if self.eyes.breaks_off.borrow().is_some() {
            return None;
        }
        if !self.params.unarmed {
            if let Err(err) = client.call("fire_weapon", order).await {
                self.misfires.push(err.to_string());
                return None;
            }
            self.capacitor_mj -= SLUG_MJ;
        }
        let (at, at_ms, turns) = (Instant::now(), now_ms(), self.follows_lead());
        let until = at + Duration::from_secs_f64(launch_s) + LEAVES_WITHIN;
        self.eyes.slug_leaves.set(Some(self.eyes.slug_leaves.get().map_or(until, |prev| prev.max(until))));
        let (mut aim, mut flight_s, mut follows) = (aim, flight_s, None);
        if turns && !self.params.unarmed {
            let fired = Fired { module_id: &module_id, at, aim, slug_speed_mps: self.params.slug_speed_mps, launch_s };
            // On the heap, so that the drill's other ways to fire leave room on the stack for the loop around it.
            let followed = on_heap(|| {
                follow_lead(
                    client,
                    &fired,
                    &mut self.track,
                    &mut self.passers,
                    &target["ball_id"],
                    clear_of,
                    &self.eyes.breaks_off,
                )
            })
            .await;
            (aim, flight_s, follows) = (followed.aim, followed.lead_s.unwrap_or(flight_s), Some(followed.record));
        }
        let (target, told, ready_s, outcome, slug, leaps, spot) =
            (target.clone(), None, None, None, None, self.leap_pulses, self.spot);
        Some(Shot {
            at, at_ms, target, sight, aim, flight_s, seen: None, after, slugs, told, ready_s, outcome, slug, follow_lead: turns,
            follows, gun, leaps, spot, launch_s, look_age_s, mixed_with: Vec::new(),
        })
    }

    /// Whether the drill has fired all its shots, or destroyed as many targets as it may.
    pub fn is_done(&self) -> bool {
        let has_all_hits = self.params.spar.as_ref().is_some_and(|spar| self.hits >= spar.max_hits);
        self.shots >= self.params.max_shots.max(1) || self.has_enough_kills() || has_all_hits
    }

    /// Whether the drill has destroyed as many targets as it may, or all that it wants of each kind.
    pub fn has_enough_kills(&self) -> bool {
        // The targets that keep it from its kills are wanted as well.
        let has_all_wanted = !self.still_wanted.is_empty() && self.still_wanted.values().all(|left| *left == 0);
        (has_all_wanted && self.guards.is_empty()) || self.params.max_kills.is_some_and(|most| self.kills >= most)
    }

    /// Whether the drill shoots at `ship`, of a kind that it may shoot at: the target that the mission names if it
    /// does, and of a kind of which kills are still wanted.
    pub fn is_wanted(&self, ship: &Value) -> bool {
        if let Some(pilot_id) = self.params.pilot {
            return is_pilot_id(ship, pilot_id)
                && self.pilot_ship.as_deref().is_none_or(|id| ball_id_text(&ship["ball_id"]).as_deref() == Some(id));
        }
        let named = self.params.target_ball_id.is_none_or(|id| ship["ball_id"].as_str() == Some(id));
        let is_guard = self.guards.contains(&ship["ball_id"]);
        named && (is_guard || ship_type_label(ship).is_some_and(|kind| self.wants_kind(kind)))
    }

    /// Counts `target` among the drill's kills, with where its wreck should be, `at`.
    pub fn count_kill(&mut self, target: &Value, at: Vec3) {
        let ball_id = &target["ball_id"];
        let kind = ship_type_label(target).unwrap_or_default();
        let dealt: f64 = self.bursts.iter().filter(|burst| burst.ball_id == *ball_id).flat_map(|burst| &burst.damage).sum();
        let most = self.destroyed_by.entry(kind.to_owned()).or_default();
        *most = most.max(dealt);
        if let Some(left) = self.still_wanted.iter_mut().find(|(wanted, _)| wanted.eq_ignore_ascii_case(kind)) {
            *left.1 = left.1.saturating_sub(1);
        }
        // The drill goes on to the next target, wherever that is. Its last look may still list this one, which the game no
        // longer knows, and that would keep the drill from its own wreck.
        self.tried_moving_up.clear();
        self.guards.retain(|guard| guard != ball_id);
        self.raiders.retain(|ship| ship["ball_id"] != *ball_id);
        self.kills += 1;
        self.killed.push(ball_id.clone());
        if self.params.loot_kills || self.params.leaves_kills {
            let (ball_id, type_name) = (ball_id.clone(), target["type_name"].clone());
            self.unlooted.push(Kill { ball_id, type_name, at, since: Instant::now() });
        }
    }

    /// Counts among the kills each target that the drill's slugs hit and that the game stopped listing while it was in
    /// reach. The game lists a ship that a slug destroyed for a while longer, so the drill may have judged that slug before
    /// it knew. The last slug that hit the target takes the kill: its `drill_shot` says so where the drill has not logged
    /// it yet, and a `drill_kill` record names its `fired_ms` otherwise.
    pub fn credit_late_kills(&mut self, pending: &mut [Shot], ctx: &ExecContext<'_>) {
        let mut undecided = Vec::new();
        for target in std::mem::take(&mut self.dropped) {
            let ball_id = &target["ball_id"];
            // A slug of which the drill does not know yet what it did may be the one that destroyed it.
            if pending.iter().any(|shot| shot.outcome.is_none() && shot.target["ball_id"] == *ball_id) {
                undecided.push(target);
                continue;
            }
            let Some(&(_, fired_ms, at)) = self.last_hits.iter().find(|(id, ..)| id == ball_id) else {
                continue;
            };
            if self.killed.contains(ball_id) {
                continue;
            }
            let shot = pending.iter_mut().find(|shot| shot.at_ms == fired_ms && shot.target["ball_id"] == *ball_id);
            match shot.and_then(|shot| shot.outcome.as_mut()) {
                Some(record) => record["kill"] = json!(true),
                None => {
                    let record = json!({"target_ball_id": ball_id, "target_type": ship_type_label(&target), "fired_ms": fired_ms});
                    ctx.options.log_decision("drill_kill", record);
                }
            }
            self.count_kill(&target, at);
        }
        self.dropped = undecided;
    }

    /// Whether the slugs on their way to `ship` should destroy it, by the most damage that destroyed one of its kind and
    /// what the hits on its kind did on average, as the drill saw both. A target that took more than that already is
    /// tougher than those, and only what is known of it counts.
    pub fn is_doomed(&self, ship: &Value) -> bool {
        let ball_id = &ship["ball_id"];
        let on_way = self.on_way.iter().filter(|(id, _)| id == ball_id).count();
        let Some(kind) = ship_type_label(ship).filter(|_| on_way > 0) else {
            return false;
        };
        let Some(destroys) = self.destroyed_by.get(kind) else {
            return false;
        };
        let hits = |of: &dyn Fn(&Burst) -> bool| -> Vec<f64> {
            self.bursts.iter().filter(|burst| of(burst)).flat_map(|burst| burst.damage.iter().copied()).collect()
        };
        let on_kind = hits(&|burst| burst.kind.as_deref() == Some(kind));
        let dealt: f64 = hits(&|burst| burst.ball_id == *ball_id).iter().sum();
        let per_hit = on_kind.iter().sum::<f64>() / on_kind.len().max(1) as f64;
        dealt < *destroys && dealt + on_way as f64 * per_hit >= *destroys
    }

    /// Whether the drill still wants to destroy `ship` once the `doomed` targets are destroyed, which it then counts
    /// among its kills. A target that keeps it from a kill is wanted as well.
    pub fn still_wants(&self, ship: &Value, doomed: &[Value]) -> bool {
        if self.guards.contains(&ship["ball_id"]) {
            return true;
        }
        let kind = ship_type_label(ship).unwrap_or_default();
        let of_kind = doomed.iter().filter(|other| ship_type_label(other).is_some_and(|other| other.eq_ignore_ascii_case(kind)));
        let left = self.still_wanted.iter().find(|(wanted, _)| wanted.eq_ignore_ascii_case(kind)).map(|(_, left)| *left as usize);
        let kills = self.kills as usize + doomed.len();
        let has_room = self.params.max_kills.is_none_or(|most| kills < most as usize);
        has_room && left.is_none_or(|left| left > of_kind.count())
    }

    /// Whether kills of `kind` are still wanted, which they all are when the mission does not count them.
    pub fn wants_kind(&self, kind: &str) -> bool {
        let is_wanted = |(wanted, left): (&String, &u32)| *left > 0 && wanted.eq_ignore_ascii_case(kind);
        self.still_wanted.is_empty() || self.still_wanted.iter().any(is_wanted)
    }

    /// Counts what `shot` did and keeps its record in it. False when no slug left the weapon. A target that was
    /// hit and is gone while the ship `stayed` is destroyed, and a slug still on its way is neither a hit nor a
    /// miss.
    pub async fn judge(&mut self, client: &mut impl GhostClient, shot: &mut Shot, stayed: bool) -> bool {
        let told = match &shot.told {
            Some(told) => Some(told.clone()),
            None => told_after(client, shot.after, &mut self.claimed).await,
        };
        // A drill can end while its slug is on its way, and then what the slug did is not known.
        let known = told.is_some() || shot.is_due();
        let weapon = &mut self.weapons[shot.gun];
        let left = if self.params.unarmed {
            None
        } else {
            charges(client, &weapon.module.module_id).await.map(|charges| count(&charges))
        };
        // The slugs that a gun loads may show nowhere until they are in. A count from then would make its next shot
        // look as if no slug left.
        weapon.slugs = left.filter(|_| !weapon.loading);
        if !self.params.unarmed && told.is_none() && shot.slugs.zip(left).is_some_and(|(before, left)| left >= before) {
            self.misfires.push("no slug left it".into());
            return false;
        }
        self.misfires.clear();
        let told = told.unwrap_or_default();
        let (hit, damage) = (told["hit"] == true, told["damage"].as_f64().unwrap_or(0.0));
        let ball_id = &shot.target["ball_id"];
        let need_gone = !self.params.unarmed && stayed && hit && told["kill"] != true && !self.killed.contains(ball_id);
        let gone = if need_gone {
            let ships = client.call("list_ships", json!({})).await.unwrap_or_default();
            ships["ships"].as_array().is_some_and(|s| s.iter().all(|s| s["ball_id"] != *ball_id))
        } else {
            false
        };
        // Two slugs that both hit a target that the second destroys may both be judged once it is gone, and the first
        // takes the kill.
        let kill = !self.params.unarmed && !self.killed.contains(ball_id) && (told["kill"] == true || (stayed && hit && gone));
        self.shots += 1;
        self.hits += usize::from(hit);
        self.misses += usize::from(known && !hit);
        self.damage += damage;
        self.hardest = self.hardest.max(damage);
        if self.bursts.last().is_none_or(|burst| burst.ball_id != *ball_id || burst.leaps != shot.leaps) {
            let (ball_id, kind, from_ms) = (ball_id.clone(), ship_type_label(&shot.target).map(str::to_owned), shot.at_ms);
            self.bursts.push(Burst { ball_id, kind, leaps: shot.leaps, from_ms, to_ms: from_ms, shots: 0, damage: Vec::new() });
        }
        if let Some(burst) = self.bursts.last_mut() {
            (burst.shots, burst.to_ms) = (burst.shots + 1, burst.to_ms.max(shot.at_ms));
            burst.damage.extend(hit.then_some(damage));
        }
        let Sight { at: looked, ship, ship_velocity, target, course, ref bearing, .. } = shot.sight;
        // Where the slug was to meet the target, which is where a target that it destroys leaves its wreck.
        let meets_s = (shot.at - looked).as_secs_f64() + shot.flight_s;
        let meets_at = course.map_or(target, |course| course.place_after(meets_s));
        if hit {
            self.first_hit_ms = Some(self.first_hit_ms.map_or(shot.at_ms, |first| first.min(shot.at_ms)));
            self.last_hits.retain(|(id, ..)| id != ball_id);
            self.last_hits.push((ball_id.clone(), shot.at_ms, meets_at));
        }
        let target_velocity = course.map(|course| course.velocity);
        // Where the target was when the slug got there, as the drill saw it, and how far that was from the slug's way.
        let seen = shot.seen.or_else(|| self.track.place_at(ball_id, shot.arrives()));
        let (muzzle, slug_velocity) = shot.slug_way(self.params.slug_speed_mps);
        let line = normalize(slug_velocity);
        let across = |way: Vec3| line.map_or(norm(way), |line| norm(sub(way, scale(line, dot(way, line)))));
        let miss_m = seen.map(|at| across(sub(at, muzzle)));
        let same_spot = shot.spot == self.spot;
        if hit {
            if same_spot {
                (self.unmet, self.rounds, self.round_way) = (None, 0, None);
                (self.spot_proved, self.unmet_blocked, self.spot_unmet_blocks) = (true, false, 0);
                self.doubted.take_if(|doubted| doubted == ball_id);
            }
            if self.miss_streak.as_ref().is_some_and(|(id, _)| id == ball_id) {
                self.miss_streak = None;
            }
            if self.eyes.target.borrow().as_ref() == Some(ball_id) {
                self.eyes.set_misses(0);
            }
        } else if known && !self.params.unarmed {
            let streak = self
                .miss_streak
                .take()
                .filter(|(id, _)| id == ball_id)
                .map_or(1, |(_, n)| n.saturating_add(1));
            self.miss_streak = Some((ball_id.clone(), streak));
            if self.eyes.target.borrow().as_ref() == Some(ball_id) {
                self.eyes.set_misses(streak);
                if self.params.moves.is_some() {
                    tokio::task::yield_now().await;
                }
            }
            if same_spot
                && miss_m.is_some_and(|miss_m| miss_m <= MET_M)
                && !self.blocked.iter().any(|(id, _)| id == ball_id)
            {
                let unmet = self.unmet.take().filter(|(id, _)| id == ball_id).map_or(1, |(_, unmet)| unmet + 1);
                self.unmet = Some((ball_id.clone(), unmet));
            }
        }
        if kill {
            self.count_kill(&shot.target, meets_at);
        }
        shot.outcome = Some(json!({
            "shot": self.shots,
            "fired_ms": shot.at_ms,
            "weapon": self.weapons[shot.gun].module.type_name,
            "module_id": self.weapons[shot.gun].module.module_id,
            "target_ball_id": ball_id,
            "target_type": ship_type_label(&shot.target),
            "range_m": norm(sub(target, ship)),
            "target_mps": target_velocity.map(norm),
            "turn_deg_s": course.map(|course| norm(course.turns).to_degrees()),
            "ship_mps": norm(ship_velocity),
            "ahead_right_up": bearing,
            "aim": shot.aim,
            "meets_at": meets_at,
            "lead_s": shot.flight_s,
            "launch_s": shot.launch_s,
            "look_age_s": shot.look_age_s,
            "crossing_mps": target_velocity.map(across),
            "swerve_m": seen.map(|at| norm(sub(at, meets_at))),
            "miss_m": miss_m,
            "hit": known.then_some(hit),
            "damage": known.then_some(damage),
            "text": told["text"],
            "kill": known.then_some(kill),
            "mixed_with": (!shot.mixed_with.is_empty()).then(|| shot.mixed_with.clone()),
            "slugs_left": left,
            "follow_lead": shot.follow_lead,
            "follows": shot.follows,
            "unarmed": self.params.unarmed.then_some(true),
        }));
        if let (Some(slug), Some(record)) = (shot.slug, shot.outcome.as_mut()) {
            record["slug"] = json!(slug);
        }
        true
    }
}

impl Shot {
    /// Looks at what the shot did and whether its gun is `ready` again. Whether the first is known. A message of a hit
    /// that it takes counts among those `claimed`.
    pub async fn follow(&mut self, client: &mut impl GhostClient, claimed: &mut Vec<f64>) -> bool {
        let since_s = self.at.elapsed().as_secs_f64();
        if self.outcome.is_some() {
            return true;
        }
        if self.told.is_none() && since_s >= self.flight_s {
            self.told = told_after(client, self.after, claimed).await;
        }
        self.told.is_some() || self.is_due()
    }

    /// Where its slug left the gun, by the drill's lead for a ship that coasts from its look on, and the slug's velocity,
    /// with the ship's on top of its own. A ship that crosses the line at speed carries a slug kilometres beside the
    /// line of its aim.
    pub fn slug_way(&self, slug_speed_mps: f64) -> (Vec3, Vec3) {
        let leaves_s = (self.at - self.sight.at).as_secs_f64() + self.launch_s;
        let (muzzle, velocity) = coasted(&self.sight, leaves_s);
        (muzzle, add(scale(self.aim, slug_speed_mps), velocity))
    }

    /// When the slug is at the target.
    pub fn arrives(&self) -> Instant {
        self.at + Duration::from_secs_f64(self.flight_s)
    }

    /// Whether a message of a hit could be of this slug as well as of `other`: both go to one target and get there
    /// within the time that the game takes to tell.
    pub fn is_mixed_with(&self, other: &Shot) -> bool {
        let apart = self.arrives().max(other.arrives()) - self.arrives().min(other.arrives());
        self.target["ball_id"] == other.target["ball_id"] && apart.as_secs_f64() < TOLD_WITHIN_S
    }

    /// Whether the game would have told by now what the slug did.
    pub fn is_due(&self) -> bool {
        self.at.elapsed().as_secs_f64() >= self.flight_s + TOLD_WITHIN_S
    }

    /// Logs the `drill_shot` record, with the time until the weapon could fire again, which is null when the
    /// drill ended before it could.
    pub fn log(self, log: Option<&LogSink>) {
        if let (Some(mut record), Some(sink)) = (self.outcome, log) {
            record["ready_s"] = json!(self.ready_s);
            sink.write("decision", "drill_shot", record);
        }
    }
}
/// The ids of the missions on the daemon's stack, when there is one.
pub fn stacked_ids(options: &RunOptions) -> Vec<String> {
    let stack = options.stack_file.as_deref().and_then(|path| load_stack_file(path).ok());
    stack.map(|stack| stack.missions.into_iter().map(|entry| entry.id).collect()).unwrap_or_default()
}
/// The targets of the slugs of `pending` that are on their way, one for each.
/// `n` slugs in words.
pub fn slugs(n: usize) -> String {
    if n == 1 { "a slug".into() } else { format!("{n} slugs") }
}

pub fn on_way(pending: &[Shot]) -> Vec<(Value, usize)> {
    pending
        .iter()
        .filter(|shot| shot.outcome.is_none())
        .map(|shot| (shot.target["ball_id"].clone(), shot.spot))
        .collect()
}

#[cfg(test)]
mod fuel_override_tests {
    use super::*;
    use crate::overlay::LocalOverlay;
    use gmind_client::MockClient;

    #[tokio::test]
    async fn hunt_stop_condition_honors_mission_fuel_overrides() {
        let mut overlay = LocalOverlay::default();
        overlay.fuel.home_system_id = Some(30_000_099);
        overlay.fuel.return_casts_from_away = Some(4);
        overlay.fuel.escape_reserve_kg = Some(200.0);
        overlay.fuel.per_cast_fuel_kg = Some(170.0);
        overlay.fuel.bingo_enforce = Some(true);

        let mut client = MockClient::new();
        client.set_default("get_vitals", json!({"hull_damage": 0.0, "fuel": 300.0}));
        client.set_default(
            "get_ship_state",
            json!({"solar_system_id": 30_000_001, "position": [0.0, 0.0, 0.0]}),
        );
        client.set_default("list_cargo", json!({"items": []}));

        // Default mission (floor = 4*170 + 200 = 880 kg): stops at 300 kg.
        let default_opts = RunOptions::by(overlay.clone());
        let ctx_def = ExecContext::new(0.0, &default_opts);
        let stop_def = hunt_stop_condition(&mut client, &ctx_def, &[]).await;
        assert!(
            stop_def.as_deref().is_some_and(|s| s.contains("880 kg")),
            "default hunt must stop below 880 kg floor: {stop_def:?}"
        );

        // Zero overrides (floor = 0 kg): does not stop at 300 kg.
        let mut zero_opts = default_opts.clone();
        zero_opts.fuel_reserve_kg = Some(0.0);
        zero_opts.return_casts = Some(0);
        let ctx_zero = ExecContext::new(0.0, &zero_opts);
        assert_eq!(hunt_stop_condition(&mut client, &ctx_zero, &[]).await, None);

        // Custom override (return_casts=1, fuel_reserve_kg=200 -> floor 370 kg): stops at 300 kg.
        let mut custom_opts = default_opts.clone();
        custom_opts.fuel_reserve_kg = Some(200.0);
        custom_opts.return_casts = Some(1);
        let ctx_custom = ExecContext::new(0.0, &custom_opts);
        let stop_custom = hunt_stop_condition(&mut client, &ctx_custom, &[]).await;
        assert!(
            stop_custom.as_deref().is_some_and(|s| s.contains("370 kg")),
            "custom hunt must stop below 370 kg floor: {stop_custom:?}"
        );
    }
}

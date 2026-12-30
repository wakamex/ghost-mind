use super::*;

/// Passive diff tracker over periodic `get_character_sheet` polls. Emits `decision/skills_event`
/// markers whenever an Ascension, Crown weave/change, Memory card purchase, Implant fit/remove,
/// or session boundary occurs so offline skill-rate analysis can exclude discontinuous jumps.
#[derive(Debug, Default, Clone)]
pub struct CharacterSheetTracker {
    initialized: bool,
    incarnation: Option<String>,
    crown: Option<bool>,
    crown_cooldown_seconds: Option<f64>,
    shell_memory_ids: BTreeSet<String>,
    char_memory_ids: BTreeSet<String>,
    crown_memory_ids: BTreeSet<String>,
    implants: Option<BTreeSet<String>>,
    module_implants: Option<BTreeSet<String>>,
    total_acquired_complexity: Option<f64>,
    total_inherited_complexity: Option<f64>,
}

fn memory_id_str(m: &Value) -> Option<String> {
    m["memory_id"]
        .as_u64()
        .map(|n| n.to_string())
        .or_else(|| m["memory_id"].as_str().map(str::to_owned))
        .or_else(|| m["id"].as_u64().map(|n| n.to_string()))
        .or_else(|| m["id"].as_str().map(str::to_owned))
}

fn collect_memory_ids(
    arr: Option<&Vec<Value>>,
) -> (BTreeSet<String>, BTreeSet<String>, HashMap<String, String>) {
    let mut ids = BTreeSet::new();
    let mut on_crown = BTreeSet::new();
    let mut titles = HashMap::new();
    for m in arr.into_iter().flatten() {
        if let Some(id) = memory_id_str(m) {
            if m["on_crown"] == true {
                on_crown.insert(id.clone());
            }
            if let Some(t) = m["title"].as_str() {
                titles.insert(id.clone(), t.to_owned());
            }
            ids.insert(id);
        }
    }
    (ids, on_crown, titles)
}

fn sum_skill_complexities(skills: &Value) -> (Option<f64>, Option<f64>) {
    let mut acq_sum = 0.0;
    let mut inh_sum = 0.0;
    let mut saw_acq = false;
    let mut saw_inh = false;

    let mut visit = |entry: &Value| {
        if let Some(a) = entry["acquired"]
            .as_f64()
            .or_else(|| entry["acquired_complexity"].as_f64())
        {
            acq_sum += a;
            saw_acq = true;
        }
        if let Some(i) = entry["inherited"]
            .as_f64()
            .or_else(|| entry["inherited_complexity"].as_f64())
        {
            inh_sum += i;
            saw_inh = true;
        }
    };

    if let Some(arr) = skills.as_array() {
        for entry in arr {
            visit(entry);
        }
    } else if let Some(obj) = skills.as_object() {
        for entry in obj.values() {
            visit(entry);
        }
    }

    (saw_acq.then_some(acq_sum), saw_inh.then_some(inh_sum))
}

fn collect_implant_set(val: &Value) -> Option<BTreeSet<String>> {
    let arr = val.as_array()?;
    let mut set = BTreeSet::new();
    for item in arr {
        let label = item["type_name"]
            .as_str()
            .or_else(|| item["name"].as_str())
            .or_else(|| item.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .or_else(|| item["item_id"].as_u64().map(|n| n.to_string()))
            .or_else(|| item["type_id"].as_u64().map(|n| n.to_string()));
        if let Some(l) = label {
            set.insert(l);
        }
    }
    Some(set)
}

fn diff_implant_sets(
    prev: &BTreeSet<String>,
    curr: &BTreeSet<String>,
    source: &str,
) -> Option<Value> {
    if prev == curr {
        return None;
    }
    let added: Vec<String> = curr.difference(prev).cloned().collect();
    let removed: Vec<String> = prev.difference(curr).cloned().collect();
    let event_type = match (!added.is_empty(), !removed.is_empty()) {
        (true, false) => "implant_fitted",
        (false, true) => "implant_removed",
        _ => "implant_changed",
    };
    Some(json!({
        "event_type": event_type,
        "source": source,
        "added_implants": added,
        "removed_implants": removed,
        "implants": curr.iter().cloned().collect::<Vec<_>>(),
    }))
}

impl CharacterSheetTracker {
    /// Observes a `list_modules` snapshot for any fitted implant modules (on/off or added/removed).
    pub fn observe_modules(&mut self, mods: &Value) -> Vec<Value> {
        let Some(arr) = mods["modules"].as_array() else {
            return Vec::new();
        };
        let mut curr = BTreeSet::new();
        for m in arr {
            let ty = m["type_name"].as_str().unwrap_or("");
            let grp = m["group_name"]
                .as_str()
                .or_else(|| m["group"].as_str())
                .unwrap_or("");
            let cat = m["category_name"]
                .as_str()
                .or_else(|| m["category"].as_str())
                .unwrap_or("");
            let is_implant = ty.to_ascii_lowercase().contains("implant")
                || grp.to_ascii_lowercase().contains("implant")
                || cat.to_ascii_lowercase().contains("implant");
            if is_implant && m["online"] != false {
                let id = m["module_id"]
                    .as_u64()
                    .map(|n| n.to_string())
                    .or_else(|| m["module_id"].as_str().map(str::to_owned))
                    .unwrap_or_default();
                curr.insert(format!("{ty}:{id}"));
            }
        }
        let mut out = Vec::new();
        if let Some(ref prev) = self.module_implants
            && let Some(ev) = diff_implant_sets(prev, &curr, "list_modules")
        {
            out.push(ev);
        }
        self.module_implants = Some(curr);
        out
    }

    /// Observes one `get_character_sheet` RPC result and returns zero or more structured
    /// `decision/skills_event` payloads marking discontinuous events to exclude from activity rates.
    pub fn observe(&mut self, sheet: &Value) -> Vec<Value> {
        let Some(obj) = sheet.as_object() else {
            return Vec::new();
        };
        if obj.is_empty() {
            return Vec::new();
        }

        let incarnation = sheet["incarnation"]
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let crown = sheet["crown"].as_bool();
        let crown_cd = sheet["crown_cooldown_seconds"].as_f64();
        let (shell_ids, shell_crown_ids, shell_titles) =
            collect_memory_ids(sheet["memories"].as_array());
        let (char_ids, char_crown_ids, char_titles) =
            collect_memory_ids(sheet["character_memories"].as_array());
        let mut crown_mem_ids = shell_crown_ids;
        crown_mem_ids.extend(char_crown_ids);
        let (acq_total, inh_total) = sum_skill_complexities(&sheet["skills"]);
        let sheet_implants = sheet.get("implants").and_then(collect_implant_set);

        let mut events = Vec::new();
        if !self.initialized {
            self.initialized = true;
            events.push(json!({
                "event_type": "session_start",
                "source": "character_sheet",
                "incarnation": incarnation,
                "crown": crown,
                "shell_memory_count": shell_ids.len(),
                "character_memory_count": char_ids.len(),
                "total_acquired_complexity": acq_total,
                "total_inherited_complexity": inh_total,
            }));
        } else {
            let mut saw_ascend = false;
            let inc_changed = match (&self.incarnation, &incarnation) {
                (Some(prev), Some(curr)) => prev != curr,
                _ => false,
            };
            let new_char_ids: Vec<String> =
                char_ids.difference(&self.char_memory_ids).cloned().collect();
            let shell_reset = !self.shell_memory_ids.is_empty()
                && sheet["memories"].is_array()
                && shell_ids.len() < self.shell_memory_ids.len();
            let acq_dropped = match (self.total_acquired_complexity, acq_total) {
                (Some(prev), Some(curr)) => curr + 1e-6 < prev,
                _ => false,
            };
            if inc_changed || (!new_char_ids.is_empty() && (shell_reset || acq_dropped)) {
                saw_ascend = true;
                events.push(json!({
                    "event_type": "ascend",
                    "source": "character_sheet",
                    "prev_incarnation": self.incarnation,
                    "incarnation": incarnation,
                    "banked_memory_ids": new_char_ids,
                    "prev_acquired_complexity": self.total_acquired_complexity,
                    "acquired_complexity": acq_total,
                }));
            }

            let cooldown_jumped = match (self.crown_cooldown_seconds, crown_cd) {
                (None, Some(c)) if c > 0.0 => true,
                (Some(prev), Some(curr)) if curr > prev + 5.0 => true,
                _ => false,
            };
            if cooldown_jumped {
                events.push(json!({
                    "event_type": "crown_woven",
                    "source": "character_sheet",
                    "prev_cooldown_s": self.crown_cooldown_seconds,
                    "cooldown_s": crown_cd,
                }));
            }

            let crown_flipped = match (self.crown, crown) {
                (Some(prev), Some(curr)) => prev != curr,
                _ => false,
            };
            let crown_mems_changed = !crown_mem_ids.is_empty()
                && crown_mem_ids != self.crown_memory_ids
                && !saw_ascend;
            if crown_flipped || crown_mems_changed {
                let kind = match (self.crown, crown) {
                    (Some(false), Some(true)) => "crown_fitted",
                    (Some(true), Some(false)) => "crown_removed",
                    _ => "crown_changed",
                };
                events.push(json!({
                    "event_type": kind,
                    "source": "character_sheet",
                    "prev_crown": self.crown,
                    "crown": crown,
                    "crown_memory_ids": crown_mem_ids.iter().cloned().collect::<Vec<_>>(),
                }));
            }

            if !saw_ascend {
                let new_shell_ids: Vec<String> = shell_ids
                    .difference(&self.shell_memory_ids)
                    .cloned()
                    .collect();
                let mut added_ids = new_shell_ids;
                for id in &new_char_ids {
                    if !added_ids.contains(id) {
                        added_ids.push(id.clone());
                    }
                }
                let inh_jumped = !crown_flipped
                    && match (self.total_inherited_complexity, inh_total) {
                        (Some(prev), Some(curr)) => curr > prev + 1e-6,
                        _ => false,
                    };
                if !added_ids.is_empty() || inh_jumped {
                    let added_titles: Vec<String> = added_ids
                        .iter()
                        .filter_map(|id| {
                            shell_titles
                                .get(id)
                                .or_else(|| char_titles.get(id))
                                .cloned()
                        })
                        .collect();
                    events.push(json!({
                        "event_type": "memory_card_bought",
                        "source": "character_sheet",
                        "added_memory_ids": added_ids,
                        "added_titles": added_titles,
                        "prev_inherited_complexity": self.total_inherited_complexity,
                        "inherited_complexity": inh_total,
                    }));
                }
            }
        }

        if let Some(curr_implants) = sheet_implants {
            if let Some(ref prev_implants) = self.implants
                && let Some(ev) = diff_implant_sets(prev_implants, &curr_implants, "character_sheet")
            {
                events.push(ev);
            }
            self.implants = Some(curr_implants);
        }
        if incarnation.is_some() {
            self.incarnation = incarnation;
        }
        if crown.is_some() {
            self.crown = crown;
        }
        self.crown_cooldown_seconds = crown_cd;
        if sheet["memories"].is_array() {
            self.shell_memory_ids = shell_ids;
        }
        if sheet["character_memories"].is_array() {
            self.char_memory_ids = char_ids;
        }
        if !crown_mem_ids.is_empty() || crown == Some(false) {
            self.crown_memory_ids = crown_mem_ids;
        }
        if acq_total.is_some() {
            self.total_acquired_complexity = acq_total;
        }
        if inh_total.is_some() {
            self.total_inherited_complexity = inh_total;
        }

        events
    }
}

/// Configuration for read-only `gmind daemon shadow` (Pipe 1 events + Pipe 2 staggered 1 Hz polls,
/// zero writer lease, emitting `watch.ndjson` v1 + `psf_snapshot` / `psf_calibration`).
#[derive(Debug, Clone)]
pub struct ShadowConfig {
    pub atlas_path: Option<PathBuf>,
    /// Optional local `overlay.toml` path watched for mtime hot-reloads (for example from a
    /// periodic on-chain hunter/intel exporter).
    pub overlay_path: Option<PathBuf>,
    pub tick_interval: Duration,
    /// Optional cap on total shadow ticks (`0` = run until interrupted).
    pub max_ticks: u64,
    /// Optional duration cap (when `Some`, exits cleanly once elapsed).
    pub max_duration: Option<Duration>,
    /// Optional control file watched for `gmind daemon stop`.
    pub control_file: Option<PathBuf>,
    /// Character ID recorded in `meta/start` for speedrun/viewer consumers.
    pub character_id: Option<u64>,
    /// Character name recorded in `meta/start`.
    pub character_name: Option<String>,
    /// Accepted Ghost Protocol event names from Pipe 1 `subscribe`, recorded in `meta/start`.
    pub subscribed_events: Vec<String>,
}

/// Summary returned by `run_shadow_session`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShadowReport {
    pub ticks: u64,
    pub events_received: u64,
    pub psf_snapshots_emitted: u64,
    pub contacts_seen: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum ContactLevel {
    Watch = 1,
    Closing = 2,
    Evade = 3,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct TrackedContact {
    last_distance_m: f64,
    last_pos: Option<[f64; 3]>,
    last_seen: Instant,
    pub(super) last_level: ContactLevel,
}

/// Tracks every observed player across ticks (profiled and unprofiled), computing closing speed
/// and (when `list_ships` omits other ships' speed on Sigils 0.8.3.0+) deriving observed speed
/// from consecutive 3D world-frame positions or distance deltas, updating `ws.nearby_players`
/// and emitting `decision/contact` on first sighting and on escalation (`watch` -> `closing` ->
/// `evade`).
///
/// A contact is one to evade when the ship has to leave by its [`SafetySnapshot::danger`], or by its
/// distance, speed and profile where that does not decide. A `stranded` ship evades attackers only.
#[derive(Debug, Default)]
pub(crate) struct ContactTracker {
    pub(super) seen: HashMap<String, TrackedContact>,
    /// Whether the ship is leaving the players around it, which it does until none of them could hit it
    /// any more, so that it does not stop as soon as the danger is just small enough to stay.
    leaving: bool,
}

impl ContactTracker {
    /// Returns `true` when any non-tribe stranger in `snap.all_players` is observed closing
    /// toward our ship relative to the previous tracked sample.
    pub(crate) fn has_closing_stranger(&self, snap: &SafetySnapshot) -> bool {
        let now = Instant::now();
        snap.all_players
            .iter()
            .filter(|ship| !ship.tribe_member)
            .any(|ship| {
                let Some(prev) = self.seen.get(&ship.ball_id) else {
                    return false;
                };
                let dt = now.duration_since(prev.last_seen).as_secs_f64().max(0.1);
                let delta = prev.last_distance_m - ship.distance_m;
                let rate = (delta / dt).max(0.0);
                delta > 50.0 || rate >= 25.0
            })
    }

    pub(crate) fn evaluate_tick(
        &mut self,
        snap: &SafetySnapshot,
        limits: &SafetyLimits,
        overlay: &LocalOverlay,
        ws: &mut ghost_world::safety_filter::WorldState,
        sink: Option<&LogSink>,
    ) -> u64 {
        let now = Instant::now();
        let players = if snap.all_players.is_empty() {
            &snap.nearby_players
        } else {
            &snap.all_players
        };
        let active_ids: HashSet<&str> = players.iter().map(|p| p.ball_id.as_str()).collect();
        self.seen.retain(|id, _| active_ids.contains(id.as_str()));
        self.leaving = snap.danger.as_ref().is_some_and(|danger| {
            danger.must_leave() || (self.leaving && !danger.attackers.is_empty())
        });
        ws.threats.leap_first = self.leaving;

        let mut emitted = 0u64;
        for ship in players {
            let prev = self.seen.get(&ship.ball_id).copied();
            // Extract real world-frame 3D position resolved via `get_direction` (skipping the
            // synthetic `[ship_pos[0] + dist, ship_pos[1], ship_pos[2]]` fallback).
            let resolved_pos = ship.position.or_else(|| {
                let np = ws.nearby_players.iter().find(|n| n.ball_id == ship.ball_id)?;
                let is_synthetic = snap.position.is_some_and(|sp| {
                    (np.pos[0] - (sp[0] + ship.distance_m)).abs() < 1e-3
                        && (np.pos[1] - sp[1]).abs() < 1e-3
                        && (np.pos[2] - sp[2]).abs() < 1e-3
                });
                (!is_synthetic).then_some(np.pos)
            });

            let (closing, closing_mps, observed_speed_mps) = match prev {
                Some(p) => {
                    let dt = now.duration_since(p.last_seen).as_secs_f64().max(0.1);
                    let delta = p.last_distance_m - ship.distance_m;
                    let rate = (delta / dt).max(0.0);
                    let is_closing = delta > 50.0 || rate >= 25.0;
                    let derived_speed = if let (Some(a), Some(b)) = (p.last_pos, resolved_pos) {
                        ghost_world::shapes::norm(ghost_world::shapes::sub(b, a)) / dt
                    } else if snap.speed < crate::safety::CRAFT_PARKED_SPEED_MPS {
                        delta.abs() / dt
                    } else {
                        (rate - snap.speed).max(0.0)
                    };
                    (is_closing, rate, derived_speed)
                }
                None => (false, 0.0, 0.0),
            };

            let effective_speed_mps = if ship.speed_known {
                ship.speed_mps
            } else {
                observed_speed_mps
            };
            if !ship.speed_known
                && let Some(np) = ws
                    .nearby_players
                    .iter_mut()
                    .find(|n| n.ball_id == ship.ball_id)
            {
                np.speed_mps = effective_speed_mps;
            }
            let mut effective_ship = ship.clone();
            effective_ship.speed_mps = effective_speed_mps;

            let profile = overlay.find_pilot_profile(&ship.name);
            let tier_str = if let Some(p) = profile {
                p.tier.as_str()
            } else if !ship.name.is_empty()
                && overlay
                    .avoid_pilots
                    .iter()
                    .any(|h| h.eq_ignore_ascii_case(&ship.name))
            {
                "avoid_pilot"
            } else {
                "unknown"
            };
            let cast_str = profile
                .map(|p| p.cast_ability.as_str())
                .unwrap_or("unknown");

            let in_clearance = ship.distance_m <= limits.player_clearance_m;
            let counts = snap.danger.as_ref().is_some_and(|danger| danger.counts(&ship.ball_id));
            let stronger = snap.stronger.iter().find(|other| other.ball_id == ship.ball_id);
            let attacks_us = ship.attacking_me || (ship.targeting_me && !(snap.left_only && limits.is_left(ship)));
            let on_sight = stronger.map(|other| PilotThreatAction::Evade { prefer_cast: true, reason: other.reason() });
            let overlay_action = if ship.is_shielded_non_aggressor() && !attacks_us {
                PilotThreatAction::Watch {
                    reason: format!(
                        "player \"{}\" sighted at {:.1} km with Displacement Shield raised",
                        ship.name,
                        ship.distance_m / 1000.0,
                    ),
                }
            } else {
                on_sight.unwrap_or_else(|| match &snap.danger {
                    None if !snap.stranded && !limits.in_fight => overlay.evaluate_pilot_threat(&effective_ship, closing),
                    Some(danger)
                        if self.leaving && danger.to_leave().any(|p| p.ball_id == ship.ball_id) =>
                        PilotThreatAction::Evade {
                        prefer_cast: false,
                        reason: if danger.must_leave() {
                            danger.reason()
                        } else {
                            "still leaving the players around the ship".into()
                        },
                    },
                    _ if counts || in_clearance || tier_str != "unknown" => PilotThreatAction::Watch {
                        reason: format!(
                            "player \"{}\" sighted at {:.1} km, {}",
                            ship.name,
                            ship.distance_m / 1000.0,
                            if snap.stranded {
                                "and nothing fitted could get the ship away"
                            } else {
                                "not enough to keep the ship from getting away"
                            }
                        ),
                    },
                    _ => PilotThreatAction::Ignore,
                })
            };

            let (level, action_taken, prefer_cast, reason, mark_hostile_evade) = match overlay_action
            {
                PilotThreatAction::Evade {
                    prefer_cast,
                    reason,
                } => (ContactLevel::Evade, "evade", prefer_cast, reason, true),
                PilotThreatAction::Watch { reason } => {
                    if attacks_us {
                        (
                            ContactLevel::Evade,
                            "evade",
                            false,
                            format!(
                                "pilot \"{}\" ({:.1} km) targeting/attacking",
                                ship.name,
                                ship.distance_m / 1000.0
                            ),
                            true,
                        )
                    } else if closing {
                        (ContactLevel::Closing, "watch", false, reason, false)
                    } else {
                        (ContactLevel::Watch, "watch", false, reason, false)
                    }
                }
                PilotThreatAction::Ignore => {
                    let is_explicit_neutral =
                        profile.is_some_and(|p| p.tier == crate::overlay::PilotThreatTier::Neutral);
                    if attacks_us {
                        (
                            ContactLevel::Evade,
                            "evade",
                            false,
                            format!(
                                "player \"{}\" ({:.1} km) targeting/attacking",
                                ship.name,
                                ship.distance_m / 1000.0
                            ),
                            true,
                        )
                    } else if ship.attacks_from_afar {
                        let (who, km) = (&ship.name, ship.distance_m / 1000.0);
                        let why = format!("player \"{who}\" attacks from {km:.1} km, where no weapon reaches");
                        (ContactLevel::Watch, "watch", false, why, false)
                    } else if in_clearance && !limits.in_fight {
                        // FCU quad Cutting Laser lethality guard (~1.7-4.6 s TTK inside 12 km):
                        // any fast/closing unknown player inside clearance, or any unprofiled
                        // non-neutral unknown inside 15 km when parked_ok is not set, triggers
                        // known_hostile_evade immediately so the ship Leaps clear past 15 km
                        // BEFORE first hit instead of waiting for combat damage.
                        let fast_or_closing =
                            !is_explicit_neutral && (closing || effective_speed_mps >= 25.0);
                        let close_unknown_fcu = !is_explicit_neutral
                            && ship.distance_m <= ghost_world::cast::FCU_LEAP_CLEAR_RANGE_M
                            && limits.parked_ok_limit.is_none()
                            && overlay.parked_ok != Some(true);
                        if fast_or_closing || close_unknown_fcu {
                            (
                                ContactLevel::Evade,
                                "evade",
                                false,
                                format!(
                                    "player \"{}\" within {:.1} km (speed {:.0} m/s, closing {:.0} m/s)",
                                    ship.name,
                                    ship.distance_m / 1000.0,
                                    effective_speed_mps,
                                    closing_mps
                                ),
                                true,
                            )
                        } else {
                            (
                                ContactLevel::Watch,
                                "watch",
                                false,
                                format!(
                                    "nearby player \"{}\" sighted at {:.1} km",
                                    ship.name,
                                    ship.distance_m / 1000.0
                                ),
                                false,
                            )
                        }
                    } else {
                        continue;
                    }
                }
            };

            if mark_hostile_evade {
                ws.threats.known_hostile_evade = true;
                if let Some(pos) = resolved_pos.or_else(|| {
                    ws.nearby_players
                        .iter()
                        .find(|n| n.ball_id == ship.ball_id)
                        .map(|n| n.pos)
                }) {
                    let here = snap.position.unwrap_or(ws.pos);
                    let closer = ws.threats.known_hostile_pos.is_none_or(|cur| {
                        ghost_world::shapes::norm(ghost_world::shapes::sub(pos, here))
                            < ghost_world::shapes::norm(ghost_world::shapes::sub(cur, here))
                    });
                    if closer {
                        ws.threats.known_hostile_pos = Some(pos);
                    }
                }
            }

            let is_first_or_escalated = match prev {
                None => true,
                Some(p) => level > p.last_level,
            };

            self.seen.insert(
                ship.ball_id.clone(),
                TrackedContact {
                    last_distance_m: ship.distance_m,
                    last_pos: resolved_pos,
                    last_seen: now,
                    last_level: prev
                        .map(|p| p.last_level.max(level))
                        .unwrap_or(level),
                },
            );

            if is_first_or_escalated {
                emitted += 1;
                let reaction = match level {
                    ContactLevel::Evade => {
                        if prefer_cast {
                            "evade_far"
                        } else {
                            "evade_course"
                        }
                    }
                    ContactLevel::Closing => "close_company",
                    ContactLevel::Watch => {
                        if in_clearance {
                            "close_company"
                        } else {
                            "tolerated"
                        }
                    }
                };
                if let Some(s) = sink {
                    s.write(
                        "decision",
                        "contact",
                        json!({
                            "name": ship.name,
                            "pilot": ship.name,
                            "ball_id": ship.ball_id,
                            "distance_m": ship.distance_m.round(),
                            "speed_mps": (effective_speed_mps * 10.0).round() / 10.0,
                            "speed_derived": !ship.speed_known,
                            "closing_mps": (closing_mps * 10.0).round() / 10.0,
                            "closing": closing,
                            "tier": tier_str,
                            "kind": tier_str,
                            "cast_ability": cast_str,
                            "reaction": reaction,
                            "action_taken": action_taken,
                            "action": action_taken,
                            "prefer_cast": prefer_cast,
                            "reason": reason,
                        }),
                    );
                }
            }
        }

        emitted
    }
}

/// Runs a 100% read-only shadow observer session (NO writer lease):
/// - Consumes live events from `signals` (populated by Pipe 1 `into_events`),
/// - Runs batched 1 Hz polls (`read_live_tick_batch`) + cached per-system occluder/sun/module
///   geometry + batched 3D player position resolution + staggered `list_nearby` / `list_overview`
///   / `list_cargo` on Pipe 2, emitting full `watch.ndjson` v1 records (`meta/start`,
///   `psf_calibration`, polls, events, `psf_snapshot`, `contact`, `mode`) compatible with
///   `ghost-replay`, `ghost-speedrun`, `ghost-players`, `ghost-alarm`, and dashboards.
pub async fn run_shadow_session(
    client: &mut impl GhostClient,
    sink: &LogSink,
    signals: Arc<EventSignals>,
    config: &ShadowConfig,
    overlay: &LocalOverlay,
) -> Result<ShadowReport> {
    sink.write(
        "meta",
        "start",
        json!({
            "mode": "shadow",
            "version": crate::BUILD_VERSION,
            "git_sha": crate::GIT_SHA,
            "pid": std::process::id(),
            "read_only": true,
            "character_id": config.character_id,
            "character_name": config.character_name,
            "events": config.subscribed_events,
        }),
    );
    sink.write("decision", "mode", json!({"mode": "shadow"}));

    let atlas = config
        .atlas_path
        .as_deref()
        .and_then(|p| Atlas::load(p).ok())
        .unwrap_or_default();
    let mut live_overlay = overlay.clone();
    let mut self_char_id = config.character_id;
    let mut character_sheet_tracker = CharacterSheetTracker::default();
    let mut last_character_sheet_at: Option<Instant> = None;
    if self_char_id.is_none()
        && let Ok(sheet) = client.call("get_character_sheet", json!({})).await
    {
        self_char_id = sheet["character_id"]
            .as_u64()
            .or_else(|| sheet["character_id"].as_str().and_then(|s| s.parse().ok()));
        last_character_sheet_at = Some(Instant::now());
        for ev in character_sheet_tracker.observe(&sheet) {
            sink.write("decision", "skills_event", ev);
        }
    }
    let mut limits = live_overlay.tighten_limits(SafetyLimits {
        self_character_id: self_char_id,
        ..SafetyLimits::default()
    });
    let cal = SafetyCalibration::default();
    let env = RiskEnvelope::default();

    let mut poll_cache = StaggeredPollCache::new();
    let mut contacts = ContactTracker::default();
    let mut last_chain_key: Option<String> = None;
    let mut baseline_hull = None;
    let mut prev_hull_damage: Option<(f64, Instant)> = None;
    let mut prev_pos: Option<ghost_world::shapes::Vec3> = None;
    let mut prev_sys: Option<u64> = None;
    let mut overview_tick = 0u64;
    let mut ticks = 0u64;
    let mut psf_snapshots_emitted = 0u64;
    let mut contacts_seen = 0u64;
    let started = Instant::now();

    loop {
        if let Some(ref ctrl) = config.control_file
            && stop_requested(ctrl).is_some()
        {
            clear_control_file(ctrl);
            break;
        }
        if config.max_ticks > 0 && ticks >= config.max_ticks {
            break;
        }
        if let Some(max_dur) = config.max_duration
            && started.elapsed() >= max_dur
        {
            break;
        }

        let tick_started = Instant::now();
        ticks += 1;
        if let Some(ref ov_path) = config.overlay_path
            && let written @ Some(_) = overlay_written(ov_path)
            && live_overlay.written != written
        {
            live_overlay.written = written;
            if let Ok(reloaded) = load_overlay_from(ov_path) {
                sink.write(
                    "decision",
                    "overlay_reloaded",
                    json!({
                        "avoid_zones": reloaded.avoid_zones.len(),
                        "avoid_pilots": reloaded.avoid_pilots.len(),
                        "pilot_profiles": reloaded.pilot_profiles.len(),
                        "known_weapons": reloaded.arms.known_pilots(),
                    }),
                );
                live_overlay = reloaded;
                limits = live_overlay.tighten_limits(SafetyLimits {
                    self_character_id: self_char_id,
                    ..SafetyLimits::default()
                });
            }
        }
        if signals.take_object_changed() {
            poll_cache.notify_object_event();
        }
        if signals.take_dock_changed() {
            poll_cache.invalidate_modules();
        }

        sink.pulse();
        let (snap, extras) = read_live_tick_batch(client, &limits, &mut poll_cache).await?;
        // Nothing read from one ship holds for another.
        if extras.new_ship {
            (baseline_hull, prev_hull_damage, prev_pos, prev_sys) = (None, None, None, None);
        }
        // Passive repair tracking: emit `decision/repair` whenever hull_damage decreases.
        if let Some((prev_hd, prev_at)) = prev_hull_damage
            && snap.hull_damage + 0.05 < prev_hd
        {
            sink.write(
                "decision",
                "repair",
                json!({
                    "hull_damage_before": prev_hd,
                    "hull_damage_after": snap.hull_damage,
                    "hp_repaired": prev_hd - snap.hull_damage,
                    "hull_hp": snap.hull_hp,
                    "dt_s": prev_at.elapsed().as_secs_f64(),
                }),
            );
        }
        prev_hull_damage = Some((snap.hull_damage, Instant::now()));

        if let Some(landed_in) = signals.take_cast_arrived() {
            let now = (snap.solar_system_id, snap.position);
            sink.write("decision", "cast_completed", passive_cast((prev_sys, prev_pos), landed_in, now));
        }

        // Passive gate jump logging with destination system security/status.
        if let Some(jump) = signals.take_gate_jumps().last() {
            let map_info = client
                .call("get_map_info", json!({"system": ""}))
                .await
                .ok();
            let (dest_name, dest_security, dest_status) = map_info
                .as_ref()
                .map(extract_system_security)
                .unwrap_or((None, None, None));
            sink.write(
                "decision",
                "gate_jump",
                json!({
                    "source": "passive",
                    "origin_system_id": jump.from,
                    "dest_system_id": jump.to,
                    "dest_system_name": dest_name,
                    "dest_security": dest_security,
                    "dest_status": dest_status,
                }),
            );
        }
        if snap.solar_system_id != 0 {
            prev_sys = Some(snap.solar_system_id);
        }
        if let Some(p) = snap.position {
            prev_pos = Some(p);
        }

        // Passive post-scan signature strength logging when Pipe 1 fires `scan_finished`.
        if signals.take_scan_finished()
            && let Ok(sigs) = client.call("list_signatures", json!({})).await
        {
            sink.write("decision", "scan_event", summarize_scan_signatures(&sigs));
        }

        let base_hull = hull_base(&mut baseline_hull, snap.hull_damage, signals.take_got_away());

        // Staggered `list_overview` (20 s parked / 6 s moving) to match watch.ndjson consumers.
        let overview_period = if snap.speed >= crate::safety::CRAFT_PARKED_SPEED_MPS {
            6
        } else {
            20
        };
        if ticks == 1 || ticks.saturating_sub(overview_tick) >= overview_period {
            overview_tick = ticks;
            let _ = client.call("list_overview", json!({})).await;
        }

        if signals.has_pending_loss() {
            let respawn = client.call("get_respawn_state", json!({})).await.ok();
            signals.resolve_pending_loss(
                respawn.as_ref(),
                (now_ms() / 1_000) as i64,
                Some(snap.solar_system_id),
                Some(sink),
            );
        }
        // Passive 60 s `get_character_sheet`, `get_respawn_state`, and `list_nest` (when fitted) polls
        // for full-precision skills/memories/respawn telemetry.
        if last_character_sheet_at
            .is_none_or(|t| t.elapsed() >= CHARACTER_SHEET_POLL_INTERVAL)
        {
            last_character_sheet_at = Some(Instant::now());
            if let Ok(sheet) = client.call("get_character_sheet", json!({})).await {
                signals.set_ascend_offered(sheet["ascend_offered"] == true);
                for ev in character_sheet_tracker.observe(&sheet) {
                    sink.write("decision", "skills_event", ev);
                }
            }
            let _ = client.call("get_respawn_state", json!({})).await;
            if let Some(mods) = poll_cache.cached_modules() {
                for ev in character_sheet_tracker.observe_modules(mods) {
                    sink.write("decision", "skills_event", ev);
                }
                if let Some(nest_id) = crate::session::nest_module_id(mods) {
                    let _ = client.call("list_nest", json!({"module_id": nest_id})).await;
                }
            }
        }

        let mut ws =
            build_live_world_state_from_tick(client, &snap, &extras, &live_overlay, &mut poll_cache)
                .await;
        atlas.populate_world_state(snap.solar_system_id, &mut ws);

        // Apply live Pipe 1 combat events (catches manual Cutting Laser hits without attacking_me).
        if signals.take_under_fire() {
            ws.threats.under_active_fire = true;
            ws.threats.attacking_me = true;
        }
        if signals.take_locked() {
            ws.threats.targeting_me = true;
        }
        if snap.hull_damage > base_hull + 0.5 {
            ws.threats.hull_damage_rose = true;
        }

        contacts_seen += contacts.evaluate_tick(&snap, &limits, &live_overlay, &mut ws, Some(sink));

        let state = chain(&ws, &env, &cal);
        let chain_key = match &state {
            ChainState::Closed { best_backup, .. } => {
                format!("Closed:{:?}", best_backup.primitive)
            }
            ChainState::Open { contact, plan, .. } => {
                format!(
                    "Open:{contact:?}:{:?}",
                    plan.as_ref().map(|p| &p.primitive)
                )
            }
        };
        if last_chain_key.as_deref() != Some(chain_key.as_str()) {
            last_chain_key = Some(chain_key);
            sink.write_chain_snapshot("shadow_chain", None, &ws, &env, &state);
            psf_snapshots_emitted += 1;
        }

        let remaining = config.tick_interval.saturating_sub(tick_started.elapsed());
        if remaining > Duration::ZERO {
            signals.wait_or_timeout(remaining).await;
        }
    }

    signals.flush_pending_loss(Some(sink));
    Ok(ShadowReport {
        ticks,
        events_received: signals.events_received.load(Ordering::Relaxed),
        psf_snapshots_emitted,
        contacts_seen,
    })
}


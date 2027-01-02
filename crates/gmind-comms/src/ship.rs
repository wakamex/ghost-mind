//! A ship that its owner shows to others on the roster.
//!
//! The owner names each of them, and until when, in `[[shares]]` of the local `comms.toml`. From then on the process of
//! `gmind daemon run` hands them the newest records of its log, as they stand there, and their `gmind comms watch` writes
//! these into one log for each ship. A relay keeps only the newest report, and does not learn whose ship it tells of.

use crate::config::{CommsConfig, Share, now_unix_secs};
use crate::missed::relay_lists;
use crate::{
    ClientGuard, RELAY_ANSWERS_WITHIN, Relays, connect_client, find_active_peer_for_pubkey, listed_relays,
    load_nostr_keys,
    load_roster, parse_nostr_pubkey, parse_relays, pubkey_to_npub, with_reasons,
};
use anyhow::{Context, Result, anyhow, bail};
use flate2::Compression;
use flate2::read::DeflateDecoder;
use flate2::write::DeflateEncoder;
use gmind_mission::telemetry::{DayLog, civil_date};
use gmind_mission::when::LogLines;
use gmind_mission::{PeerEntry, Right, TribeRoster, sanitize_pack_name};
use nostr::nips::nip44;
use nostr::prelude::{
    Event, EventBuilder, Filter, FinalizeEvent, Keys, Kind, PublicKey, RelayUrl, SecretKey, Tag, Timestamp,
};
use nostr_sdk::prelude::RelayStatus;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::fmt;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;
use tokio::time::{Instant, MissedTickBehavior};

/// How often a report goes out when idle.
pub const REPORT_EVERY: Duration = Duration::from_secs(20);
/// How often a report goes out while ship state (position, vitals, shell, temperature) is changing.
const ACTIVE_REPORT_EVERY: Duration = Duration::from_secs(5);
/// Minimum spacing between sampled trail entries per state poll when values change.
const STATE_SAMPLE_MS: u64 = 1_000;
/// Maximum number of recent changed state samples bundled in each `now` report.
const MAX_STATE_TRAIL: usize = 60;
/// Fast-changing state polls whose 1 s changed samples are batched in `state_trail`.
const TRAIL_STATE: [&str; 4] = ["get_ship_state", "get_vitals", "get_shell_status", "get_temperature"];
/// Minimum spacing between two immediate reports triggered by a new player entering `list_ships`.
const MIN_NEW_PLAYER_REPORT: Duration = Duration::from_secs(3);
/// How long after one report of a list the next one waits, in reports.
const LIST_WAITS: u32 = 3;
/// How many of the last events, decisions, and step operations each report repeats, so that a lost one takes none with it.
const REPEATS: usize = 80;
/// How long a relay keeps a report.
const KEPT_S: u64 = 86_400;
/// How long a relay keeps an order, and how long it counts.
pub(crate) const ORDER_HOLDS_S: u64 = 600;
/// How long a relay keeps a target shield reading snapshot.
pub(crate) const SHIELDS_HOLDS_S: u64 = 120;
/// How long the relay lists of those who see the ship count as known.
const LISTS_HOLD: Duration = Duration::from_secs(3_600);
/// The most that a report may hold.
const MAX_REPORT_BYTES: u64 = 4 << 20;
/// A relay keeps the newest event of this kind for each author and topic.
pub(crate) const REPORT: Kind = Kind::ApplicationSpecificData;

/// Lists are long, so each is a report of its own and goes out only when it has changed.
const LISTS: [&str; 4] = ["list_cargo", "list_industry", "list_modules", "list_sections"];
/// Everything else comes together in one report.
pub(crate) const NOW: &str = "now";
const START: &str = "start";
const SHARE: &str = "share";
/// What somebody who may fly the ship wants it to do goes the other way.
pub(crate) const ORDER: &str = "order";
/// External target shield readings pushed by an authorized co-pilot.
pub(crate) const SHIELDS: &str = "shields";
const STATE: [&str; 9] = [
    "get_character_sheet",
    "get_flight_input",
    "get_respawn_state",
    "get_shell_status",
    "get_ship_state",
    "get_temperature",
    "get_vitals",
    "list_nest",
    "list_ships",
];
/// Sensitive local records that a ship-log receiver never stores, even from a future sender.
const NEVER_RECEIVE: [&str; 3] = ["chat_message", "get_wallet", "sign_dapp_message"];
/// Step lifecycle and progress operation records shared with co-pilots so stuck-mission monitors
/// see planned waits, blocks, resumptions, and step transitions on shared ships.
const OPERATIONS: [&str; 12] = [
    "activity_changed",
    "progress_changed",
    "step_blocked",
    "step_cancelled",
    "step_completed",
    "step_entered",
    "step_failed",
    "step_resumed",
    "step_timed_out",
    "step_waiting",
    "wait_entered",
    "wait_exited",
];
/// Decision snapshots kept as latest-state (like `STATE` polls) in every `now` report so
/// viewers always have the current thermal model, and whether the power is off on purpose, without
/// displacing event/decision `NEWS`.
const LATEST_DECISIONS: [&str; 2] = ["power_off", "trip_heat_ship"];
/// What happens to the ship, and what gmind decides. Messages of the game's chat are not among it.
const NEWS: [&str; 149] = [
    "arbiter",
    "cast_quote",
    "client_recovery",
    "client_stuck",
    "daemon_disconnected",
    "daemon_stopped",
    "escape_overridden",
    "escape_shade_choice",
    "flight_too_hot",
    "held",
    "lease",
    "look_around",
    "rejoin_modules_restored",
    "session_state",
    "attacked_by",
    "auto_enter_game",
    "auto_enter_game_ambiguous",
    "auto_respawn_error",
    "auto_respawn_no_emergency_shell",
    "auto_respawn_scope_missing",
    "auto_respawn_severed",
    "auto_respawned",
    "auto_update_check_error",
    "auto_update_staged",
    "auto_update_swap_error",
    "auto_update_swapping",
    "auto_update_waiting",
    "can_put",
    "can_put_waiting",
    "can_take",
    "cast_arrived",
    "cast_completed",
    "cast_waiting",
    "cast_way_blocked",
    "collision",
    "contact",
    "contact_shields",
    "copilot_order",
    "detach_section",
    "craft_delivered_section",
    "craft_jettisoned_uncollectable",
    "craft_output_too_large",
    "craft_refused",
    "craft_shortages",
    "crafted",
    "create_crown",
    "creche_bay",
    "creche_exit",
    "crown_shell",
    "death_screen",
    "dock_changed",
    "drill_beam_failed",
    "drill_beam_skipped",
    "drill_break_off",
    "drill_cannot_go_round",
    "drill_cannot_move_up",
    "drill_kill",
    "drill_line_blocked",
    "drill_moves_up",
    "drill_opens",
    "drill_scan",
    "drill_shield_clear",
    "drill_shield_hold",
    "drill_shot",
    "drill_summary",
    "dropped_goods",
    "duel_policy_mismatch",
    "duo_cast_after",
    "duo_cast_done",
    "duo_cast_intermediate_leg",
    "duo_cast_waiting",
    "duo_cast_waiting_catchup",
    "duo_cast_waiting_payload",
    "escape_cast",
    "fetch_error",
    "fetch_ok",
    "fight_or_leave",
    "fight_shield_hold",
    "friendly_fire_graze",
    "fuel_low",
    "game_message",
    "gate_jump",
    "goal_error",
    "goal_failed",
    "goal_removed",
    "group_fire",
    "guided_flight_clear_overlap",
    "guided_flight_cleared_overlap",
    "guided_flight_detour_stall",
    "heat_guard",
    "held",
    "hold_stuck",
    "hull_critical",
    "hull_low",
    "incoming_shot",
    "inspect",
    "jump_cargo_rebalanced",
    "jumped",
    "laid_cast_alert",
    "laid_cast_missed",
    "leap_ends_elsewhere",
    "locked_by",
    "lookout_left",
    "loss_forecast",
    "mission_check_in",
    "mission_done",
    "mission_paused",
    "mode",
    "module_empty",
    "never_attack_refused",
    "not_emptied",
    "not_home",
    "order_failed",
    "pack_callout_received",
    "pack_cone_clear",
    "pack_scan_complete",
    "pack_target_found",
    "pilot_ascended",
    "raid",
    "rendezvous_no_rotation_authority",
    "rendezvous_touched",
    "repair",
    "reserve_low",
    "respawn_map",
    "rock_left_out",
    "round_done",
    "route_leg_hit",
    "route_obstacle_replan",
    "route_plan_fallback",
    "scan_around",
    "scan_event",
    "server_shutdown",
    "shell_injured",
    "shield_after_failure",
    "shield_dropped",
    "ship_immobile",
    "ship_lost",
    "skills_event",
    "slug_dodge",
    "slugs_low",
    "status_effect_armed",
    "status_effect_disarmed",
    "status_effect_triggered",
    "step_mismatch",
    "target_opportunity",
    "target_switch",
    "unexplained_stop",
    "wait_peer_done",
    "wrecks_opened",
];

/// Somebody who sees the ship.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Viewer {
    pub alias: String,
    pub key: PublicKey,
    /// Until when, in seconds since 1970.
    pub until_s: u64,
    /// Whether they may fly it as well, and what their missions may do besides that.
    pub fly: Option<Vec<Right>>,
}

/// Formats a Unix timestamp in seconds as `YYYY-MM-DDTHH:MM:SSZ`.
pub fn format_utc_timestamp(secs: u64) -> String {
    let day = secs / 86_400;
    let rem = secs % 86_400;
    let hour = rem / 3_600;
    let min = (rem % 3_600) / 60;
    let sec = rem % 60;
    format!("{}T{hour:02}:{min:02}:{sec:02}Z", civil_date(day))
}

/// Share access metadata reported to a viewer in a watched ship's log.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShipAccess {
    /// Until when the viewer's access holds, in seconds since 1970.
    pub until_s: u64,
    /// Human-readable UTC timestamp (`YYYY-MM-DDTHH:MM:SSZ`).
    pub until_utc: String,
    /// `None` if view-only; `Some(rights)` if allowed to fly the ship with those extra rights.
    pub fly: Option<Vec<Right>>,
    /// Timestamp (ms since 1970) when the owner's daemon observed this grant.
    pub observed_at_ms: u64,
}

impl ShipAccess {
    /// Parses a `kind == "meta", name == "share"` record line from a watched ship's log.
    pub fn from_record_line(line: &str) -> Option<Self> {
        let record: Value = serde_json::from_str(line).ok()?;
        if record["kind"].as_str()? != "meta" || record["name"].as_str()? != SHARE {
            return None;
        }
        let observed_at_ms = record["ts_ms"].as_u64()?;
        let payload = record.get("payload")?;
        let until_s = payload["until_s"].as_u64()?;
        let until_utc = payload["until_utc"]
            .as_str()
            .map(str::to_owned)
            .unwrap_or_else(|| format_utc_timestamp(until_s));
        let fly = match payload.get("fly") {
            Some(Value::Array(items)) => {
                let mut rights = Vec::with_capacity(items.len());
                for item in items {
                    let right: Right = serde_json::from_value(item.clone()).ok()?;
                    rights.push(right);
                }
                Some(rights)
            }
            Some(Value::Null) | None => None,
            _ => return None,
        };
        Some(Self { until_s, until_utc, fly, observed_at_ms })
    }
}

/// Returns the latest reported share access from a watched ship's `.ndjson` log.
pub fn latest_ship_access(log_path: &Path) -> Result<Option<ShipAccess>> {
    if !log_path.exists() {
        return Ok(None);
    }
    let mut latest = None;
    for line in LogLines::new(log_path) {
        if let Some(access) = ShipAccess::from_record_line(&line) {
            latest = Some(access);
        }
    }
    Ok(latest)
}

impl Viewer {
    /// The day (UTC) on which that ends.
    pub fn until(&self) -> String {
        civil_date(self.until_s / 86_400)
    }

    /// Bech32 npub of this viewer.
    pub fn npub(&self) -> Result<String> {
        pubkey_to_npub(&self.key)
    }

    /// The exact UTC timestamp (`YYYY-MM-DDTHH:MM:SSZ`) on which that ends.
    pub fn until_utc(&self) -> String {
        format_utc_timestamp(self.until_s)
    }

    /// Builds the synthetic `meta`/`share` record line sent to this viewer.
    fn share_record(&self, ts_ms: u64, seq: u64) -> String {
        let fly: Value = match &self.fly {
            Some(rights) => Value::Array(rights.iter().map(|r| Value::String(r.as_str().to_owned())).collect()),
            None => Value::Null,
        };
        serde_json::json!({
            "v": 1,
            "seq": seq,
            "ts_ms": ts_ms,
            "src": "gmind-comms",
            "kind": "meta",
            "name": SHARE,
            "payload": {
                "until_s": self.until_s,
                "until_utc": self.until_utc(),
                "fly": fly,
            }
        })
        .to_string()
    }

    /// Whether they may fly the ship, and with missions that do this.
    pub(crate) fn has(&self, right: Right) -> bool {
        self.fly.as_ref().is_some_and(|granted| granted.contains(&right))
    }
}

impl fmt::Display for Viewer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} until {}", self.alias, self.until())?;
        let Some(rights) = &self.fly else { return Ok(()) };
        let rights: Vec<&str> = ["may fly it"].into_iter().chain(rights.iter().map(|right| right.as_str())).collect();
        write!(f, " ({})", rights.join(", "))
    }
}

/// Whether `key` is explicitly revoked in `roster.toml` or belongs to a `shut_out` tribe character.
pub(crate) fn is_key_blocked(cfg: &CommsConfig, raw_roster: &TribeRoster, key: &PublicKey) -> bool {
    let is_revoked = raw_roster
        .peers
        .iter()
        .any(|peer| peer.revoked && parse_nostr_pubkey(&peer.npub).ok() == Some(*key));
    is_revoked || crate::tribe::Known::load(cfg).is_shut_out(raw_roster, key)
}

/// Effective roster for ship sharing, viewing, orders, and shield pushes: unions `roster.toml`,
/// chain-verified `members.json`, and any non-expired direct-key shares (excluding revoked and
/// `shut_out` keys).
pub(crate) fn effective_ship_roster(cfg: &CommsConfig, roster_path: &Path) -> Result<TribeRoster> {
    let raw_roster = load_roster(roster_path)?;
    let mut people = crate::tribe::people(cfg, roster_path)?.roster;
    let now_s = now_unix_secs();
    for share in cfg.shares.iter().filter(|share| share.direct && share.until_s > now_s) {
        let Ok(key) = parse_nostr_pubkey(&share.npub) else { continue };
        if is_key_blocked(cfg, &raw_roster, &key) || find_active_peer_for_pubkey(&people, &key).is_some() {
            continue;
        }
        let Ok(npub) = pubkey_to_npub(&key) else { continue };
        people.peers.push(PeerEntry {
            alias: npub.clone(),
            npub,
            kind: gmind_mission::PeerKind::Agent,
            revoked: false,
            outside_room: true,
        });
    }
    Ok(people)
}

/// Resolves a peer for ship sharing, orders, or shield pushes across `roster.toml`, chain-joined
/// `members.json`, and direct `npub`/64-char hex pubkeys. Returns `(alias, key, is_direct)`.
pub(crate) fn resolve_ship_peer(cfg: &CommsConfig, roster_path: &Path, name: &str) -> Result<(String, PublicKey, bool)> {
    let target = name.trim();
    let raw_roster = load_roster(roster_path)?;
    let people = crate::tribe::people(cfg, roster_path)?.roster;
    if let Some(peer) = people
        .find_active_peer_by_alias(target)
        .or_else(|| crate::tribe::called_by_chain(&people, target))
        .or_else(|| people.find_active_peer_by_npub(target))
    {
        return Ok((peer.alias.clone(), parse_nostr_pubkey(&peer.npub)?, false));
    }
    if let Ok(pk) = parse_nostr_pubkey(target) {
        if let Some(peer) = find_active_peer_for_pubkey(&people, &pk) {
            return Ok((peer.alias.clone(), pk, false));
        }
        if is_key_blocked(cfg, &raw_roster, &pk) {
            bail!("peer \"{target}\" is revoked or shut out");
        }
        return Ok((pubkey_to_npub(&pk)?, pk, true));
    }
    if raw_roster
        .peers
        .iter()
        .any(|peer| peer.revoked && peer.alias.eq_ignore_ascii_case(target))
    {
        bail!("peer \"{target}\" is revoked in roster.toml");
    }
    bail!(
        "nobody on your roster or tribe is called \"{target}\", and it is no npub: add them with `gmind roster peer-add`, join your tribe with `gmind comms join`, or pass an npub"
    )
}

/// Who sees the ship now: whom the owner has named for a time that is not over, and who is still
/// active on the roster, in the chain-verified tribe, or explicitly shared directly by key.
fn viewers(cfg: &CommsConfig, raw_roster: &TribeRoster, people_roster: &TribeRoster) -> Vec<Viewer> {
    let now_s = now_unix_secs();
    let shares = cfg.shares.iter().filter(|share| share.until_s > now_s);
    let known = shares.filter_map(|share| {
        let key = parse_nostr_pubkey(&share.npub).ok()?;
        if is_key_blocked(cfg, raw_roster, &key) {
            return None;
        }
        let alias = match find_active_peer_for_pubkey(people_roster, &key) {
            Some(peer) => peer.alias.clone(),
            None if share.direct => pubkey_to_npub(&key).ok()?,
            None => return None,
        };
        Some(Viewer { alias, key, until_s: share.until_s, fly: share.fly.clone() })
    });
    known.collect()
}

/// Who sees the ship now, by the files that say so.
pub fn ship_viewers(config: &Path, roster: &Path) -> Result<Vec<Viewer>> {
    if !config.exists() {
        return Ok(Vec::new());
    }
    let cfg = CommsConfig::load(config)?;
    let raw_roster = load_roster(roster)?;
    let people = crate::tribe::people(&cfg, roster)?.roster;
    Ok(viewers(&cfg, &raw_roster, &people))
}

/// Shows the ship to somebody on the roster, in the chain-verified tribe, or by direct npub/hex
/// pubkey for `duration_s` seconds from now, and lets them fly it if `fly` says so, instead of
/// what was agreed with them before.
pub fn share_ship_for(
    config: &Path,
    roster: &Path,
    name: &str,
    duration_s: u64,
    fly: Option<Vec<Right>>,
) -> Result<()> {
    anyhow::ensure!(duration_s > 0, "share duration must be positive");
    let cfg = CommsConfig::load(config)?;
    let (_alias, key, direct) = resolve_ship_peer(&cfg, roster, name)?;
    let npub = pubkey_to_npub(&key)?;
    CommsConfig::edit(config, |cfg| {
        cfg.shares.retain(|other| parse_nostr_pubkey(&other.npub).ok() != Some(key));
        cfg.shares.push(Share {
            npub,
            until_s: now_unix_secs().saturating_add(duration_s),
            fly,
            direct,
        });
        Ok(())
    })
}

/// Shows the ship to somebody on the roster, in the tribe, or by direct npub/hex for so many days
/// from now, and lets them fly it if `fly` says so, instead of what was agreed with them before.
pub fn share_ship(config: &Path, roster: &Path, name: &str, days: u64, fly: Option<Vec<Right>>) -> Result<()> {
    share_ship_for(config, roster, name, days.saturating_mul(86_400), fly)
}

/// Shows the ship to them no longer. Matches roster aliases (including revoked peers), chain-joined
/// tribe names (with or without ` (tribe)`), and raw npub/hex pubkeys.
pub fn unshare_ship(config: &Path, roster: &Path, name: &str) -> Result<()> {
    let target = name.trim();
    let cfg = CommsConfig::load(config)?;
    let raw_peers = load_roster(roster)?.peers;
    let chain_peers = crate::tribe::people(&cfg, roster).map(|p| p.roster.peers).unwrap_or_default();
    let plain_target = target.trim_end_matches(" (tribe)");
    let matches_alias = |peer: &PeerEntry| {
        peer.alias.eq_ignore_ascii_case(target)
            || peer.alias.trim_end_matches(" (tribe)").eq_ignore_ascii_case(plain_target)
    };
    let mut called: Vec<PublicKey> = raw_peers
        .iter()
        .chain(&chain_peers)
        .filter(|peer| matches_alias(peer))
        .filter_map(|peer| parse_nostr_pubkey(&peer.npub).ok())
        .collect();
    if let Ok(pk) = parse_nostr_pubkey(target) {
        called.push(pk);
    }
    CommsConfig::edit(config, |cfg| {
        let before = cfg.shares.len();
        cfg.shares.retain(|share| !parse_nostr_pubkey(&share.npub).is_ok_and(|key| called.contains(&key)));
        if cfg.shares.len() == before {
            bail!("you do not show your ship to anybody called \"{name}\"");
        }
        Ok(())
    })
}

/// A record of the daemon's log that others may get.
#[derive(Clone)]
struct Record {
    topic: &'static str,
    name: String,
    /// Its time and its number, by which a later one is told from an earlier one.
    at: (u64, u64),
    /// Tells it from one that says something else.
    content: u64,
    line: String,
}

/// Strips volatile running-job countdown fields from `list_industry` before hashing for change
/// detection so a running job does not re-send on every tick, only when a job starts, finishes,
/// or changes state/recipe/runs.
fn strip_industry_progress(val: &mut Value) {
    match val {
        Value::Object(map) => {
            for key in ["seconds_left", "remaining_s", "progress", "elapsed_s"] {
                map.remove(key);
            }
            for v in map.values_mut() {
                strip_industry_progress(v);
            }
        }
        Value::Array(arr) => {
            for v in arr {
                strip_industry_progress(v);
            }
        }
        _ => {}
    }
}

impl Record {
    /// `None` for one that stays with the owner.
    fn of(line: &str) -> Option<Self> {
        let record: Value = serde_json::from_str(line).ok()?;
        let name = record["name"].as_str()?;
        let topic = match record["kind"].as_str()? {
            "meta" if name == START => START,
            "poll" if record.get("result").is_none() => return None,
            "poll" if STATE.contains(&name) => NOW,
            "poll" => LISTS.into_iter().find(|list| *list == name)?,
            "decision" if LATEST_DECISIONS.contains(&name) => NOW,
            "event" | "decision" if NEWS.contains(&name) => NOW,
            "operation" if OPERATIONS.contains(&name) => NOW,
            _ => return None,
        };
        let at = (record["ts_ms"].as_u64()?, record["seq"].as_u64()?);
        let mut content = DefaultHasher::new();
        if topic == "list_industry" {
            let mut normalized = record["result"].clone();
            strip_industry_progress(&mut normalized);
            normalized.to_string().hash(&mut content);
        } else {
            record.get("payload").unwrap_or(&record["result"]).to_string().hash(&mut content);
        }
        Some(Self { topic, name: name.to_owned(), at, content: content.finish(), line: line.trim_end().to_owned() })
    }
}

/// A record parsed on the receiver side from a peer's ship report.
struct ReceivedRecord {
    topic: String,
    at: (u64, u64),
    line: String,
}

impl ReceivedRecord {
    /// Forward-compatible parser for incoming peer ship reports. Unlike [`Record::of`] (which keeps the sender
    /// allowlist strict), the receiver accepts unknown future poll, event, and decision record names so an older
    /// watcher does not drop new telemetry added by a newer daemon. Sensitive local records such as
    /// `chat_message` are still rejected.
    fn of(line: &str) -> Option<Self> {
        let record: Value = serde_json::from_str(line).ok()?;
        let name = record["name"].as_str().filter(|name| !name.is_empty())?;
        if NEVER_RECEIVE.contains(&name) {
            return None;
        }
        let topic = match record["kind"].as_str()? {
            "meta" if name == START => START.to_owned(),
            "meta" if name == SHARE => SHARE.to_owned(),
            "poll" if record.get("result").is_none() => return None,
            "poll" if STATE.contains(&name) => NOW.to_owned(),
            "poll" => name.to_owned(),
            "event" | "decision" | "operation" => NOW.to_owned(),
            _ => return None,
        };
        let at = (record["ts_ms"].as_u64()?, record["seq"].as_u64()?);
        Some(Self { topic, at, line: line.trim_end().to_owned() })
    }
}

/// The newest records of the daemon's log.
#[derive(Default)]
struct Ship {
    latest: BTreeMap<String, Record>,
    news: VecDeque<Record>,
    state_trail: VecDeque<Record>,
    last_sampled_ms: HashMap<String, u64>,
    has_changed_state: bool,
}

impl Ship {
    fn take(&mut self, record: Record) {
        if NEWS.contains(&&*record.name) || OPERATIONS.contains(&&*record.name) {
            self.news.push_back(record);
            if self.news.len() > REPEATS {
                self.news.pop_front();
            }
        } else {
            if TRAIL_STATE.contains(&record.name.as_str())
                || LATEST_DECISIONS.contains(&record.name.as_str())
            {
                match self.latest.get(&record.name) {
                    None => self.has_changed_state = true,
                    Some(prev) if prev.content != record.content => {
                        self.has_changed_state = true;
                        if TRAIL_STATE.contains(&record.name.as_str()) {
                            let due = self
                                .last_sampled_ms
                                .get(&record.name)
                                .is_none_or(|&ms| record.at.0.saturating_sub(ms) >= STATE_SAMPLE_MS);
                            if due {
                                self.last_sampled_ms.insert(record.name.clone(), record.at.0);
                                self.state_trail.push_back(record.clone());
                                if self.state_trail.len() > MAX_STATE_TRAIL {
                                    self.state_trail.pop_front();
                                }
                            }
                        }
                    }
                    Some(_) => {}
                }
            }
            self.latest.insert(record.name.clone(), record);
        }
    }

    fn take_changed_state(&mut self) -> bool {
        std::mem::take(&mut self.has_changed_state)
    }

    /// What there is to say on a topic, after a number that is another one when there is something new.
    fn report(&self, topic: &str) -> Option<(u64, String)> {
        if topic != NOW {
            return self.latest.get(topic).map(|list| (list.content, list.line.clone()));
        }
        let state = self.latest.values().filter(|record| [START, NOW].contains(&record.topic));
        let mut records: Vec<&Record> = state.chain(&self.news).chain(&self.state_trail).collect();
        records.sort_by_key(|record| record.at);
        records.dedup_by_key(|record| record.at);
        let lines: Vec<&str> = records.iter().map(|record| &*record.line).collect();
        Some((records.last()?.at.0, lines.join("\n")))
    }
}

/// The author of what goes to somebody: always the same one, so that a relay keeps only the newest, but one that nobody
/// can tie to us.
pub(crate) fn author(ours: &Keys, receiver: &PublicKey) -> Result<Keys> {
    let secret = Sha256::new().chain_update("gmind ship report").chain_update(ours.secret_key().as_secret_bytes());
    let secret = secret.chain_update(receiver.as_bytes()).finalize();
    Ok(Keys::new(SecretKey::from_slice(&secret).context("making a key for ship reports")?))
}

/// Only we and the receiver can seal and open it, so it needs no signature of ours. Whose it is stands in front, because
/// a relay could hand our own report back.
pub(crate) fn sealed_text(ours: &Keys, receiver: &PublicKey, text: &str) -> Result<String> {
    let mut packed = DeflateEncoder::new(ours.public_key().as_bytes().to_vec(), Compression::default());
    packed.write_all(text.as_bytes())?;
    Ok(nip44::encrypt(ours.secret_key(), receiver, packed.finish()?, nip44::Version::V2)?)
}

/// The text in it, if the one with this key has sealed it for us.
pub(crate) fn unsealed(ours: &Keys, sender: &PublicKey, sealed: &str) -> Option<String> {
    let opened = nip44::decrypt_to_bytes(ours.secret_key(), sender, sealed).ok()?;
    let packed = opened.strip_prefix(sender.as_bytes())?;
    let mut text = String::new();
    DeflateDecoder::new(packed).take(MAX_REPORT_BYTES).read_to_string(&mut text).ok()?;
    Some(text)
}

/// An event that a relay hands only to the receiver's gmind, and keeps for so long.
pub(crate) fn addressed(
    author: &Keys,
    receiver: &PublicKey,
    topic: &str,
    content: String,
    at_s: u64,
    kept_s: u64,
) -> Result<Event> {
    let tags = [
        Tag::identifier(topic),
        Tag::public_key(*receiver),
        Tag::expiration(Timestamp::from(at_s + kept_s)),
    ];
    Ok(EventBuilder::new(REPORT, content).tags(tags).custom_created_at(Timestamp::from(at_s)).finalize(author)?)
}

#[cfg(test)]
pub(crate) fn seal(ours: &Keys, receiver: &PublicKey, topic: &str, text: &str) -> Result<Event> {
    seal_at(ours, receiver, topic, text, now_unix_secs())
}

pub(crate) fn seal_at(
    ours: &Keys,
    receiver: &PublicKey,
    topic: &str,
    text: &str,
    at_s: u64,
) -> Result<Event> {
    let kept_s = match topic {
        ORDER => ORDER_HOLDS_S,
        SHIELDS => SHIELDS_HOLDS_S,
        _ => KEPT_S,
    };
    let content = sealed_text(ours, receiver, text)?;
    addressed(&author(ours, receiver)?, receiver, topic, content, at_s, kept_s)
}

/// What relays have for us on these topics.
pub(crate) fn sealed_for(us: PublicKey, topics: &[&str]) -> Filter {
    Filter::new().kind(REPORT).pubkey(us).identifiers(topics.iter().copied())
}

/// The reports of ships that relays have for us.
pub(crate) fn reports_for(us: PublicKey) -> Filter {
    sealed_for(us, &[&[NOW], &LISTS[..]].concat())
}

/// Who on the roster sealed this for us, and its text.
pub(crate) fn open<'a>(ours: &Keys, roster: &'a TribeRoster, event: &Event) -> Option<(&'a PeerEntry, String)> {
    roster.active_peers().find_map(|peer| {
        Some((peer, unsealed(ours, &parse_nostr_pubkey(&peer.npub).ok()?, &event.content)?))
    })
}

/// The way to some of those on the roster.
pub(crate) struct Post {
    keys: Keys,
    client: ClientGuard,
    relays: HashMap<PublicKey, Vec<RelayUrl>>,
    opened: Instant,
}

impl Post {
    /// Asks our relays where each of them gets messages, and connects to those relays.
    pub(crate) async fn open(cfg: &CommsConfig, receivers: Vec<PublicKey>) -> Result<Self> {
        let (keys, ours) = (load_nostr_keys(&cfg.key_path)?, parse_relays(&cfg.relays)?);
        // A relay that wants to know who calls gets a key that says nothing.
        let nobody = Keys::generate();
        let reached = Relays::reach(&nobody, &ours).await?;
        let (lists, _) = relay_lists(cfg, &reached, &receivers).await?;
        reached.close().await;
        let listed = lists.iter().map(|list| list.as_ref().map(|list| listed_relays(list, &ours)).unwrap_or_default());
        let relays: HashMap<PublicKey, Vec<RelayUrl>> = receivers.into_iter().zip(listed).collect();
        let all: BTreeSet<String> = relays.values().flatten().map(ToString::to_string).collect();
        let client = connect_client(&nobody, &Vec::from_iter(all)).await?;
        client.connect().and_wait(RELAY_ANSWERS_WITHIN).await;
        Ok(Self { keys, client, relays, opened: Instant::now() })
    }

    /// Whether this connection's cached recipient relay lists are still fresh.
    pub(crate) fn is_fresh(&self) -> bool {
        let is_whole = self.relays.values().all(|relays| !relays.is_empty());
        self.opened.elapsed() < if is_whole { LISTS_HOLD } else { LISTS_HOLD / 12 }
    }

    /// Whether this post has a cached relay list for `key`.
    pub(crate) fn has_recipient(&self, key: &PublicKey) -> bool {
        self.relays.contains_key(key)
    }

    /// All recipient keys currently cached by this post.
    pub(crate) fn recipients(&self) -> impl Iterator<Item = PublicKey> + '_ {
        self.relays.keys().copied()
    }

    /// Whether it leads to all of these. The list of somebody who had none is looked for again sooner.
    fn leads_to(&self, viewers: &[Viewer]) -> bool {
        self.is_fresh() && viewers.iter().all(|viewer| self.relays.contains_key(&viewer.key))
    }

    pub(crate) async fn send(&self, alias: &str, key: &PublicKey, topic: &str, text: &str) -> Result<()> {
        self.send_bounded(alias, key, topic, text, now_unix_secs(), None).await
    }

    pub(crate) async fn send_bounded(
        &self,
        alias: &str,
        key: &PublicKey,
        topic: &str,
        text: &str,
        at_s: u64,
        per_relay_timeout: Option<Duration>,
    ) -> Result<()> {
        let theirs = &self.relays[key];
        if theirs.is_empty() {
            bail!("your relays have no relay list of {alias}");
        }
        let known = self.client.relays().await;
        let is_up = |url: &&RelayUrl| known.get(url).is_some_and(|relay| relay.status() == RelayStatus::Connected);
        let up: Vec<RelayUrl> = theirs.iter().filter(is_up).cloned().collect();
        if up.is_empty() {
            bail!("none of the relays of {alias} can be reached");
        }
        let sealed = seal_at(&self.keys, key, topic, text, at_s)?;
        if let Some(limit) = per_relay_timeout {
            let sends = up.into_iter().map(|url| {
                let client = (*self.client).clone();
                let sealed = sealed.clone();
                async move {
                    match tokio::time::timeout(
                        limit,
                        client.send_event(&sealed).to([url.clone()]).save_into_database(false),
                    )
                    .await
                    {
                        Ok(Ok(sent)) if !sent.success.is_empty() => Ok(()),
                        Ok(Ok(sent)) => Err((url, with_reasons(&sent.failed.into_iter().collect()))),
                        Ok(Err(err)) => Err((url, format!("{err:#}"))),
                        Err(_) => Err((url, format!("timed out after {:.1} s", limit.as_secs_f64()))),
                    }
                }
            });
            let results = futures_util::future::join_all(sends).await;
            if results.iter().any(Result::is_ok) {
                return Ok(());
            }
            let failed: BTreeMap<RelayUrl, String> = results.into_iter().filter_map(Result::err).collect();
            bail!("no relay took it: {}", with_reasons(&failed));
        }
        let sent = self.client.send_event(&sealed).to(up).save_into_database(false).await?;
        if sent.success.is_empty() {
            bail!("no relay took it: {}", with_reasons(&sent.failed.into_iter().collect()));
        }
        Ok(())
    }

    pub(crate) async fn close(self) {
        self.client.shutdown().await;
    }
}

/// The last grant observed for a viewer and the `(ts_ms, seq)` stamped on its `share` record.
struct GrantStamp {
    until_s: u64,
    fly: Option<Vec<Right>>,
    ts_ms: u64,
    seq: u64,
}

/// Hands the ship's news to those who see it.
#[derive(Default)]
struct Sender {
    post: Option<Post>,
    /// What each of them has got of each topic, if it went well, and when.
    sent: HashMap<(PublicKey, &'static str), (Option<u64>, Instant)>,
    /// Last `created_at` Unix second stamped per `(viewer, topic)` so rapid updates (such as a
    /// shutdown flush within the same second as the prior report) strictly advance the NIP-33
    /// replaceable event timestamp instead of colliding on `created_at` tie-breaking.
    last_created_at: HashMap<(PublicKey, &'static str), u64>,
    /// The last grant observed for each viewer, and the `(ts_ms, seq)` stamped on its `share` record.
    grants: HashMap<PublicKey, GrantStamp>,
}

impl Sender {
    /// Returns the `(ts_ms, seq)` stamp for `viewer`'s current grant, advancing it only when `until_s` or `fly` changes.
    fn grant_stamp(grants: &mut HashMap<PublicKey, GrantStamp>, viewer: &Viewer) -> (u64, u64) {
        let now_ms = now_unix_secs() * 1_000;
        match grants.get_mut(&viewer.key) {
            Some(stamp) if stamp.until_s == viewer.until_s && stamp.fly == viewer.fly => (stamp.ts_ms, stamp.seq),
            Some(stamp) => {
                let next_ts = now_ms.max(stamp.ts_ms);
                let next_seq = if next_ts == stamp.ts_ms { stamp.seq + 1 } else { 0 };
                stamp.until_s = viewer.until_s;
                stamp.fly = viewer.fly.clone();
                stamp.ts_ms = next_ts;
                stamp.seq = next_seq;
                (next_ts, next_seq)
            }
            None => {
                grants.insert(
                    viewer.key,
                    GrantStamp { until_s: viewer.until_s, fly: viewer.fly.clone(), ts_ms: now_ms, seq: 0 },
                );
                (now_ms, 0)
            }
        }
    }

    /// Sends each of them what is new for them in parallel, and tells how that went. A list waits
    /// for `list_waits` after its last report.
    async fn send(
        &mut self,
        cfg: &CommsConfig,
        viewers: &[Viewer],
        ship: &Ship,
        list_waits: Duration,
    ) -> Vec<(String, Result<()>)> {
        let topics: Vec<&'static str> = [NOW].into_iter().chain(LISTS).collect();
        self.send_topics(cfg, viewers, ship, &topics, list_waits, None).await
    }

    /// Sends final `NOW` reports (including `daemon_stopped`) to all viewers in parallel with a
    /// bounded per-relay timeout so one silent relay cannot starve other viewers or stall shutdown.
    async fn send_shutdown(
        &mut self,
        cfg: &CommsConfig,
        viewers: &[Viewer],
        ship: &Ship,
        per_relay_timeout: Duration,
    ) -> Vec<(String, Result<()>)> {
        self.send_topics(cfg, viewers, ship, &[NOW], Duration::ZERO, Some(per_relay_timeout)).await
    }

    async fn send_topics(
        &mut self,
        cfg: &CommsConfig,
        viewers: &[Viewer],
        ship: &Ship,
        topics: &[&'static str],
        list_waits: Duration,
        per_relay_timeout: Option<Duration>,
    ) -> Vec<(String, Result<()>)> {
        self.sent.retain(|(key, _), _| viewers.iter().any(|viewer| viewer.key == *key));
        self.last_created_at
            .retain(|(key, _), _| viewers.iter().any(|viewer| viewer.key == *key));
        self.grants.retain(|key, _| viewers.iter().any(|viewer| viewer.key == *key));
        if viewers.is_empty() || !self.post.as_ref().is_some_and(|post| post.leads_to(viewers)) {
            if let Some(old) = self.post.take() {
                old.close().await;
            }
            if viewers.is_empty() {
                return Vec::new();
            }
        }
        let post = match self.post.take() {
            Some(post) => Ok(post),
            None => Post::open(cfg, viewers.iter().map(|viewer| viewer.key).collect()).await,
        };
        let post = match post {
            Ok(post) => self.post.insert(post),
            Err(why) => return viewers.iter().map(|viewer| (viewer.alias.clone(), Err(anyhow!("{why:#}")))).collect(),
        };
        struct QueuedReport {
            topic: &'static str,
            content: u64,
            at_s: u64,
            text: String,
        }
        let mut plan: Vec<(String, PublicKey, Vec<QueuedReport>)> = Vec::with_capacity(viewers.len());
        let now_s = now_unix_secs();
        for viewer in viewers {
            let mut items = Vec::new();
            for &topic in topics {
                let Some((base_content, mut text)) = ship.report(topic) else { continue };
                let content = if topic == NOW {
                    let (ts_ms, seq) = Self::grant_stamp(&mut self.grants, viewer);
                    let share_line = viewer.share_record(ts_ms, seq);
                    text.push('\n');
                    text.push_str(&share_line);
                    let mut h = DefaultHasher::new();
                    base_content.hash(&mut h);
                    share_line.hash(&mut h);
                    h.finish()
                } else {
                    base_content
                };
                let waits = if topic == NOW { Duration::ZERO } else { list_waits };
                let last = self.sent.get(&(viewer.key, topic));
                if last.is_some_and(|(told, when)| *told == Some(content) || when.elapsed() < waits) {
                    continue;
                }
                let prev_s = self.last_created_at.entry((viewer.key, topic)).or_insert(0);
                let at_s = now_s.max(*prev_s + 1);
                *prev_s = at_s;
                items.push(QueuedReport { topic, content, at_s, text });
            }
            plan.push((viewer.alias.clone(), viewer.key, items));
        }
        let post_ref: &Post = post;
        let viewer_futs = plan.into_iter().map(|(alias, key, items)| async move {
            let mut all = Ok(());
            let mut outcomes = Vec::with_capacity(items.len());
            for item in items {
                let went = post_ref
                    .send_bounded(&alias, &key, item.topic, &item.text, item.at_s, per_relay_timeout)
                    .await;
                let ok = went.is_ok();
                all = all.and(went);
                outcomes.push((item.topic, item.content, ok));
            }
            (alias, key, all, outcomes)
        });
        let results = futures_util::future::join_all(viewer_futs).await;
        let mut went = Vec::with_capacity(results.len());
        let now = Instant::now();
        for (alias, key, all, outcomes) in results {
            for (topic, content, ok) in outcomes {
                self.sent.insert((key, topic), (ok.then_some(content), now));
            }
            went.push((alias, all));
        }
        went
    }
}

/// Extracts non-NPC player ship `ball_id`s from a `list_ships` log line.
fn player_ball_ids(line: &str) -> Option<BTreeSet<String>> {
    let record: Value = serde_json::from_str(line).ok()?;
    if record["kind"] != "poll" || record["name"] != "list_ships" {
        return None;
    }
    let ships = record["result"]["ships"].as_array()?;
    let ids = ships
        .iter()
        .filter(|s| s["npc"] != true && !s["pilot_id"].is_null())
        .filter_map(|s| {
            s["ball_id"]
                .as_str()
                .map(str::to_owned)
                .or_else(|| s["ball_id"].as_u64().map(|n| n.to_string()))
        })
        .collect();
    Some(ids)
}

fn is_urgent_news_record(name: &str) -> bool {
    matches!(
        name,
        "copilot_order"
            | "daemon_disconnected"
            | "daemon_stopped"
            | "mission_check_in"
            | "mission_done"
            | "mission_paused"
            | "goal_failed"
            | "laid_cast_alert"
            | "loss_forecast"
            | "ship_immobile"
            | "target_opportunity"
            | "target_switch"
    )
}

/// Follows the daemon's log and hands what is new in it to everybody who sees the ship. `tell` hears for each of them
/// how that goes, the first time and whenever it changes. Sends on the normal `every` cadence and immediately (paced
/// by at least 3 s) when a new player ship enters `list_ships`.
pub async fn show_ship(
    config: PathBuf,
    roster: PathBuf,
    log: PathBuf,
    every: Duration,
    tell: impl Fn(&str, Option<&str>),
) {
    show_ship_inner(config, roster, log, every, false, std::future::pending(), tell).await;
}

/// Like [`show_ship`], stopping once `shutdown` resolves after draining any final records from
/// `log` and publishing one last report (bypassing the normal cadence so urgent exit records such
/// as `daemon_stopped` reach viewers before the process exits).
pub async fn show_ship_until(
    config: PathBuf,
    roster: PathBuf,
    log: PathBuf,
    every: Duration,
    shutdown: impl std::future::Future<Output = ()>,
    tell: impl Fn(&str, Option<&str>),
) {
    show_ship_inner(config, roster, log, every, false, shutdown, tell).await;
}

/// Like [`show_ship`], for a read-only `gmind daemon shadow` observer: streams the ship's log to
/// every active share viewer while advertising `fly: null` in `meta/share` so peers and fleet
/// views see the ship without treating it as accepting flight orders.
pub async fn show_ship_read_only(
    config: PathBuf,
    roster: PathBuf,
    log: PathBuf,
    every: Duration,
    tell: impl Fn(&str, Option<&str>),
) {
    show_ship_inner(config, roster, log, every, true, std::future::pending(), tell).await;
}

/// Like [`show_ship_read_only`], flushing any trailing log records once `shutdown` resolves.
pub async fn show_ship_read_only_until(
    config: PathBuf,
    roster: PathBuf,
    log: PathBuf,
    every: Duration,
    shutdown: impl std::future::Future<Output = ()>,
    tell: impl Fn(&str, Option<&str>),
) {
    show_ship_inner(config, roster, log, every, true, shutdown, tell).await;
}

const SHUTDOWN_PER_RELAY_TIMEOUT: Duration = Duration::from_millis(2_500);
const SHUTDOWN_FLUSH_TIMEOUT: Duration = Duration::from_secs(3);

async fn show_ship_inner(
    config: PathBuf,
    roster: PathBuf,
    log: PathBuf,
    every: Duration,
    read_only: bool,
    shutdown: impl std::future::Future<Output = ()>,
    tell: impl Fn(&str, Option<&str>),
) {
    let (mut lines, mut ship, mut sender) = (LogLines::from_now_on(&log), Ship::default(), Sender::default());
    let mut told: HashMap<String, Option<String>> = HashMap::new();
    let poll_every = every.min(Duration::from_secs(1));
    let alert_pace = every.min(MIN_NEW_PLAYER_REPORT);
    let active_pace = every.min(ACTIVE_REPORT_EVERY);
    let mut ticks = tokio::time::interval(poll_every);
    ticks.set_missed_tick_behavior(MissedTickBehavior::Delay);
    let mut last_sent: Option<Instant> = None;
    let mut last_players: BTreeSet<String> = BTreeSet::new();
    let mut current_players: BTreeSet<String> = BTreeSet::new();
    let mut has_urgent_news = false;
    let mut pending_shutdown = false;
    tokio::pin!(shutdown);
    loop {
        let mut shutting_down = std::mem::take(&mut pending_shutdown);
        if !shutting_down {
            tokio::select! {
                biased;
                _ = &mut shutdown => {
                    shutting_down = true;
                }
                _ = ticks.tick() => {}
            }
        }
        let mut saw_new_records = false;
        for line in lines.by_ref() {
            if let Some(ids) = player_ball_ids(&line) {
                current_players = ids;
            }
            if let Some(record) = Record::of(&line) {
                saw_new_records = true;
                if is_urgent_news_record(record.name.as_str()) {
                    has_urgent_news = true;
                }
                ship.take(record);
            }
        }
        let should_send = if shutting_down {
            saw_new_records || has_urgent_news || ship.has_changed_state || last_sent.is_none()
        } else {
            let has_new_player = current_players.iter().any(|id| !last_players.contains(id));
            let due_regular = last_sent
                .map_or(saw_new_records || ship.has_changed_state, |at| at.elapsed() >= every);
            let due_active = ship.has_changed_state && last_sent.is_none_or(|at| at.elapsed() >= active_pace);
            let due_alert = (has_new_player || has_urgent_news) && last_sent.is_none_or(|at| at.elapsed() >= alert_pace);
            due_regular || due_active || due_alert
        };
        if !should_send {
            if shutting_down {
                break;
            }
            continue;
        }
        last_sent = Some(Instant::now());
        last_players = current_players.clone();
        has_urgent_news = false;
        let _ = ship.take_changed_state();
        let known = || {
            let cfg = CommsConfig::load(&config)?;
            let raw_roster = load_roster(&roster)?;
            let people = crate::tribe::people(&cfg, &roster)?.roster;
            let mut list = viewers(&cfg, &raw_roster, &people);
            if read_only {
                for viewer in &mut list {
                    viewer.fly = None;
                }
            }
            Ok((list, cfg))
        };
        let went = match known() {
            Ok((viewers, cfg)) if shutting_down => {
                match tokio::time::timeout(
                    SHUTDOWN_FLUSH_TIMEOUT,
                    sender.send_shutdown(&cfg, &viewers, &ship, SHUTDOWN_PER_RELAY_TIMEOUT),
                )
                .await
                {
                    Ok(went) => went,
                    Err(_) => vec![("everybody".to_owned(), Err(anyhow!("timed out flushing final ship report")))],
                }
            }
            Ok((viewers, cfg)) => {
                tokio::select! {
                    biased;
                    _ = &mut shutdown => {
                        pending_shutdown = true;
                        continue;
                    }
                    went = sender.send(&cfg, &viewers, &ship, every * LIST_WAITS) => went,
                }
            }
            // Without settings there is nobody to show it to.
            Err(_) if !config.exists() => {
                if shutting_down {
                    break;
                }
                continue;
            }
            Err(why) => vec![("everybody".to_owned(), Err(why))],
        };
        told.retain(|who, _| went.iter().any(|(name, _)| name == who));
        for (who, went) in went {
            let why = went.err().map(|why| format!("{why:#}"));
            if told.get(&who) != Some(&why) {
                tell(&who, why.as_deref());
                told.insert(who, why);
            }
        }
        if shutting_down {
            break;
        }
    }
    if let Some(old) = sender.post.take() {
        let _ = tokio::time::timeout(Duration::from_millis(200), old.close()).await;
    }
}

/// Reads the trailing `tail_bytes` of an NDJSON file as UTF-8, discarding any partial first line
/// (including mid-UTF-8 byte sequences) when the file is larger than `tail_bytes`.
fn read_ndjson_tail(path: &Path, tail_bytes: u64) -> Option<String> {
    use std::io::{Seek, SeekFrom};

    let meta = std::fs::metadata(path).ok()?;
    let len = meta.len();
    let mut file = std::fs::File::open(path).ok()?;
    let truncated = len > tail_bytes;
    if truncated {
        file.seek(SeekFrom::Start(len - tail_bytes)).ok()?;
    }
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes).ok()?;
    if bytes.is_empty() {
        return None;
    }
    let slice = if truncated {
        match bytes.iter().position(|&b| b == b'\n') {
            Some(pos) => &bytes[pos + 1..],
            None => &bytes[..],
        }
    } else {
        &bytes[..]
    };
    if slice.is_empty() {
        return None;
    }
    Some(String::from_utf8_lossy(slice).into_owned())
}

/// Picks the newest `NOW` ship report from `theirs` among sealed relay events addressed to `ours`.
/// Ship reports are signed by a derived per-pair key, so authentication uses `unsealed(ours, theirs, ...)`.
fn newest_peer_now_report<'a>(
    ours: &Keys,
    theirs: &PublicKey,
    events: impl IntoIterator<Item = &'a Event>,
) -> Option<String> {
    let mut best: Option<(u64, String)> = None;
    for event in events {
        let Some(records) = unsealed(ours, theirs, &event.content) else {
            continue;
        };
        let created = event.created_at.as_secs();
        if best.as_ref().is_none_or(|(ts, _)| created >= *ts) {
            best = Some((created, records));
        }
    }
    best.map(|(_, records)| records)
}

/// Returns the newest shared ship-report NDJSON records for peer `name`: reads the tail of
/// `<comms>/ships/<alias>.ndjson` when `gmind comms watch` updated it within 30 s, and otherwise
/// fetches the peer's latest encrypted `NOW` report directly from the configured Nostr relays.
pub async fn latest_peer_report(config: &Path, roster: &Path, name: &str) -> Result<Option<String>> {
    const LOCAL_FRESH_S: u64 = 30;
    const TAIL_BYTES: u64 = 65_536;

    let cfg = CommsConfig::load(config)?;
    let (owner_alias, theirs, _) = resolve_ship_peer(&cfg, roster, name)?;

    if let Ok(safe_name) = sanitize_pack_name(&owner_alias) {
        let local_path = cfg.inbox_path.with_file_name("ships").join(format!("{safe_name}.ndjson"));
        if let Ok(meta) = std::fs::metadata(&local_path)
            && let Ok(modified) = meta.modified()
            && modified.elapsed().is_ok_and(|age| age.as_secs() <= LOCAL_FRESH_S)
            && let Some(text) = read_ndjson_tail(&local_path, TAIL_BYTES)
        {
            return Ok(Some(text));
        }
    }

    let keys = load_nostr_keys(&cfg.key_path)?;
    let ears = connect_client(&keys, &cfg.relays).await?;
    // Ship reports are authored by a per-pair key derived from the sender's secret, not by `theirs`,
    // so filter by our recipient pubkey + NOW identifier and authenticate `theirs` via `unsealed`.
    let filter = sealed_for(keys.public_key(), &[NOW]);
    let fetched = ears.fetch_events(filter).timeout(RELAY_ANSWERS_WITHIN).await;
    ears.shutdown().await;
    let events = fetched?;
    Ok(newest_peer_now_report(&keys, &theirs, events.iter()))
}

/// The logs of the ships that others show us, one for each of them.
pub(crate) struct ShipLogs {
    dir: PathBuf,
    logs: HashMap<String, ShipLog>,
}

struct ShipLog {
    log: DayLog,
    /// How far each topic is written down.
    newest: HashMap<String, (u64, u64)>,
    /// Last `(until_s, fly)` grant written, so owner daemon restarts do not duplicate unchanged share records.
    last_share: Option<(u64, Option<Vec<Right>>)>,
}

impl ShipLogs {
    /// The logs in the folder `ships` beside the inbox.
    pub(crate) fn beside(inbox: &Path) -> Self {
        Self { dir: inbox.with_file_name("ships"), logs: HashMap::new() }
    }

    /// Writes down what a report has that those before it did not.
    pub(crate) fn take(&mut self, alias: &str, report: &str) -> Result<()> {
        let ship = match self.logs.entry(alias.to_owned()) {
            Entry::Occupied(ship) => ship.into_mut(),
            Entry::Vacant(free) => {
                let path = self.dir.join(format!("{}.ndjson", sanitize_pack_name(alias)?));
                eprintln!("gmind comms watch: what {alias}'s ship reports goes into {}", path.display());
                free.insert(ShipLog::open(path)?)
            }
        };
        for record in report.lines().filter_map(ReceivedRecord::of) {
            let is_start = record.topic == START;
            let is_share = record.topic == SHARE;
            let newest = ship.newest.entry(record.topic).or_default();
            if record.at > *newest {
                *newest = record.at;
                if is_share
                    && let Some(access) = ShipAccess::from_record_line(&record.line)
                {
                    let grant = (access.until_s, access.fly.clone());
                    if ship.last_share.as_ref() == Some(&grant) {
                        continue;
                    }
                    ship.last_share = Some(grant);
                    ship.log.write(&record.line, record.at.0, false)?;
                    let mode = if access.fly.is_some() { "see+fly" } else { "see" };
                    eprintln!("gmind comms watch: {alias}'s ship access ({mode}) until {}", access.until_utc);
                } else {
                    ship.log.write(&record.line, record.at.0, is_start)?;
                }
            }
        }
        Ok(())
    }
}

impl ShipLog {
    /// Goes on in a log that is there already.
    fn open(path: PathBuf) -> Result<Self> {
        let log = DayLog::open(path.clone()).with_context(|| format!("opening the log {}", path.display()))?;
        let mut newest: HashMap<String, (u64, u64)> = HashMap::new();
        let mut last_share = None;
        for record in LogLines::new(&path).filter_map(|line| ReceivedRecord::of(&line)) {
            if record.topic == SHARE
                && let Some(access) = ShipAccess::from_record_line(&record.line)
            {
                last_share = Some((access.until_s, access.fly));
            }
            let at = newest.entry(record.topic).or_default();
            *at = record.at.max(*at);
        }
        Ok(Self { log, newest, last_share })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::{Member, relay};
    use crate::{WatchOptions, watch_inbox};
    use gmind_mission::load_roster_from;
    use nostr_sdk::local_relay::{LocalRelayBuilder, WritePolicy, WritePolicyResult};
    use serde_json::json;
    use std::net::SocketAddr;
    use std::pin::Pin;
    use std::sync::{Arc, Mutex};
    use tokio::task::JoinHandle;

    /// Well over a second, because a relay may keep either of two reports from the same second, and on a busy computer
    /// one goes out late.
    const EVERY: Duration = Duration::from_millis(1_800);
    const DAY_S: u64 = 86_400;

    #[tokio::test]
    async fn a_report_finds_its_way_also_while_no_relay_tells_it() {
        let dir = tempfile::tempdir().unwrap();
        let (told, told_url) = relay(LocalRelayBuilder::default).await;
        let (_other, other_url) = relay(LocalRelayBuilder::default).await;
        let (_own, own_url) = relay(LocalRelayBuilder::default).await;
        let alice = Member::new(dir.path(), "alice", &[&told_url, &other_url]).await;
        let bob = Member::new(dir.path(), "bob", &[&told_url, &own_url]).await;
        bob.publishes(&[], &[]).await;
        let (cfg, key) = (CommsConfig::load(&alice.config).unwrap(), bob.keys().public_key());
        let known = async || Post::open(&cfg, vec![key]).await.unwrap().relays[&key].len();
        assert_eq!(known().await, 2);
        told.shutdown();
        assert_eq!(known().await, 2);
    }

    /// Notes the topic of each report that a relay gets.
    #[derive(Debug, Clone, Default)]
    struct Notes(Arc<Mutex<Vec<String>>>);

    impl WritePolicy for Notes {
        fn admit_event<'a>(
            &'a self,
            event: &'a Event,
            _: &'a SocketAddr,
        ) -> Pin<Box<dyn Future<Output = WritePolicyResult> + Send + 'a>> {
            if event.kind == REPORT {
                self.0.lock().unwrap().push(event.tags.identifier().unwrap().to_owned());
            }
            Box::pin(async { WritePolicyResult::Accept })
        }
    }

    impl Notes {
        fn count(&self, topic: &str) -> usize {
            self.0.lock().unwrap().iter().filter(|noted| *noted == topic).count()
        }
    }

    /// The record of the daemon's log that it writes `n` seconds after some moment.
    fn record(n: u64, kind: &str, name: &str, says: &str) -> String {
        let says = json!({"says": says});
        let mut record = json!({"v": 1, "seq": n, "ts_ms": 1_800_000_000_000 + 1_000 * n, "kind": kind, "name": name});
        record[if kind == "poll" { "result" } else { "payload" }] = says;
        record.to_string()
    }

    /// The daemon of a member, which shows the ship while it writes its log.
    struct Daemon {
        log: PathBuf,
        told: Arc<Mutex<Vec<String>>>,
        shows: JoinHandle<()>,
    }

    impl Daemon {
        async fn of(owner: &Member) -> Self {
            let log = owner.config.with_file_name("watch.ndjson");
            std::fs::write(&log, record(0, "poll", "get_vitals", "before the start") + "\n").unwrap();
            let told = Arc::new(Mutex::new(Vec::new()));
            let hears = Arc::clone(&told);
            let tell = move |who: &str, why: Option<&str>| {
                hears.lock().unwrap().push(format!("{who}: {}", why.unwrap_or("sees it")));
            };
            let shows = tokio::spawn(show_ship(owner.config.clone(), owner.roster.clone(), log.clone(), EVERY, tell));
            // It begins with what comes after this.
            tokio::task::yield_now().await;
            Self { log, told, shows }
        }

        fn logs(&self, records: &[String]) {
            let mut log = std::fs::OpenOptions::new().append(true).open(&self.log).unwrap();
            log.write_all((records.join("\n") + "\n").as_bytes()).unwrap();
        }

        fn told(&self) -> Vec<String> {
            self.told.lock().unwrap().clone()
        }
    }

    fn watches(member: &Member) -> JoinHandle<Result<()>> {
        tokio::spawn(watch_inbox(WatchOptions {
            roster_path: member.roster.clone(),
            config_path: member.config.clone(),
            inbox_override: None,
            hook_cmd: None,
            hook_timeout: Duration::from_secs(5),
            wake_on_backfill: false,
            max_duration: None,
        }))
    }

    /// Waits until this is so.
    async fn until(what: &str, is_so: impl Fn() -> bool) {
        for _ in 0..1_000 {
            if is_so() {
                return;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        panic!("{what}: not within 20 s");
    }

    #[tokio::test]
    async fn whoever_the_owner_names_gets_a_log_of_the_ship_like_the_daemons_own() {
        let dir = tempfile::tempdir().unwrap();
        let notes = Notes::default();
        let (_relay, url) = relay(|| LocalRelayBuilder::default().write_policy(notes.clone())).await;
        let alice = Member::new(dir.path(), "alice", &[&url]).await;
        let bob = Member::new(dir.path(), "bob", &[&url]).await;
        alice.knows(&[("bob", &bob)]);
        bob.knows(&[("Alice", &alice)]);
        bob.publishes(&[], &[]).await;
        let seen = CommsConfig::load(&bob.config).unwrap().inbox_path.with_file_name("ships").join("Alice.ndjson");
        let has = |records: &[String]| {
            std::fs::read_to_string(&seen).is_ok_and(|log| {
                log.lines().filter(|line| ShipAccess::from_record_line(line).is_none()).eq(records)
            })
        };

        let watcher = watches(&bob);
        let daemon = Daemon::of(&alice).await;
        let start = record(1, "meta", "start", "a daemon");
        let hit = record(6, "event", "attacked_by", "somebody");
        daemon.logs(&[
            start.clone(),
            record(2, "poll", "get_ship_state", "there"),
            record(3, "poll", "get_ship_state", "here"),
            record(4, "event", "chat_message", "private"),
            record(5, "poll", "get_wallet", "rich"),
            hit.clone(),
            record(7, "poll", "list_cargo", "ore"),
        ]);
        tokio::time::sleep(2 * EVERY).await;
        assert_eq!((notes.count("now"), daemon.told()), (0, vec![]), "nobody has been named");

        share_ship(&alice.config, &alice.roster, "bob", 1, None).unwrap();
        let ore = record(7, "poll", "list_cargo", "ore");
        let mut expected = vec![start, record(3, "poll", "get_ship_state", "here"), hit, ore];
        until("the first report", || has(&expected)).await;
        assert_eq!(daemon.told(), ["bob: sees it"]);

        // The hold is told of only when it holds something else, the state each time.
        for n in 0..4 {
            daemon.logs(&[record(10 + n, "poll", "get_ship_state", "here"), record(20 + n, "poll", "list_cargo", "ore")]);
            tokio::time::sleep(EVERY).await;
        }
        assert_eq!(notes.count("list_cargo"), 1);
        daemon.logs(&[record(30, "poll", "list_cargo", "more ore")]);
        until("another report of the hold", || notes.count("list_cargo") == 2).await;
        let last = record(30, "poll", "list_cargo", "more ore") + "\n";
        until("its last line", || std::fs::read_to_string(&seen).unwrap().ends_with(&last)).await;

        // One that changes all the time does not go out all the time, and nothing goes out when there is nothing new.
        let before = notes.count("now");
        daemon.logs(&[record(31, "poll", "list_cargo", "most ore")]);
        tokio::time::sleep(EVERY).await;
        assert_eq!((notes.count("list_cargo"), notes.count("now")), (2, before));
        until("the next report of the hold", || notes.count("list_cargo") == 3).await;
        let last = record(31, "poll", "list_cargo", "most ore") + "\n";
        until("the last line of that", || std::fs::read_to_string(&seen).unwrap().ends_with(&last)).await;

        // A watcher that starts again gets the last reports again, and writes down only what is new.
        watcher.abort();
        expected = std::fs::read_to_string(&seen)
            .unwrap()
            .lines()
            .filter(|line| ShipAccess::from_record_line(line).is_none())
            .map(str::to_owned)
            .collect();
        let watcher = watches(&bob);
        daemon.logs(&[record(32, "poll", "get_ship_state", "gone")]);
        expected.push(record(32, "poll", "get_ship_state", "gone"));
        until("what came after that", || has(&expected)).await;

        unshare_ship(&alice.config, &alice.roster, "bob").unwrap();
        tokio::time::sleep(EVERY).await;
        let reports = notes.0.lock().unwrap().len();
        daemon.logs(&[record(33, "poll", "get_ship_state", "secret")]);
        tokio::time::sleep(2 * EVERY).await;
        assert_eq!(notes.0.lock().unwrap().len(), reports, "bob sees the ship no longer");
        assert!(has(&expected));
        assert_eq!(daemon.told(), ["bob: sees it"], "it tells only what changes");
        assert!(!daemon.shows.is_finished() && !watcher.is_finished());
    }

    #[tokio::test]
    async fn somebody_who_is_named_later_sees_the_ship_as_well() {
        let dir = tempfile::tempdir().unwrap();
        let (_relay, url) = relay(LocalRelayBuilder::default).await;
        let alice = Member::new(dir.path(), "alice", &[&url]).await;
        let (bob, eve) = (Member::new(dir.path(), "bob", &[&url]).await, Member::new(dir.path(), "eve", &[&url]).await);
        alice.knows(&[("bob", &bob), ("eve", &eve)]);
        for viewer in [&bob, &eve] {
            viewer.publishes(&[], &[]).await;
        }
        let daemon = Daemon::of(&alice).await;
        daemon.logs(&[record(1, "poll", "get_ship_state", "here")]);
        let mut told = Vec::new();
        for name in ["bob", "eve"] {
            share_ship(&alice.config, &alice.roster, name, 1, None).unwrap();
            told.push(format!("{name}: sees it"));
            until(name, || daemon.told() == told).await;
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn the_owner_hears_once_that_a_report_does_not_get_through_and_once_that_it_does_again() {
        let dir = tempfile::tempdir().unwrap();
        let notes = Notes::default();
        let (_relay, url) = relay(|| LocalRelayBuilder::default().write_policy(notes.clone())).await;
        let line = crate::tests::Line::to(&url).await;
        let alice = Member::new(dir.path(), "alice", &[&line.url]).await;
        let bob = Member::new(dir.path(), "bob", &[&url]).await;
        alice.knows(&[("bob", &bob)]);
        share_ship(&alice.config, &alice.roster, "bob", 1, None).unwrap();
        let daemon = Daemon::of(&alice).await;
        daemon.logs(&[record(1, "poll", "get_ship_state", "here")]);
        until("a word of it", || daemon.told().len() == 1).await;
        assert_eq!(daemon.told(), ["bob: your relays have no relay list of bob"]);
        daemon.shows.abort();

        bob.publishes(&[&line.url], &[&url]).await;
        let daemon = Daemon::of(&alice).await;
        daemon.logs(&[record(1, "poll", "get_ship_state", "here"), record(2, "poll", "list_cargo", "ore")]);
        // Both are out then, and the relay has answered.
        until("the first report", || daemon.told() == ["bob: sees it"]).await;
        line.cut();
        for n in 3..6 {
            daemon.logs(&[record(n, "poll", "get_ship_state", "here")]);
            tokio::time::sleep(EVERY).await;
        }
        let before = notes.count("now");
        daemon.logs(&[record(6, "poll", "list_cargo", "more ore")]);
        tokio::time::sleep(2 * EVERY).await;
        line.mend();
        until("the next report", || notes.count("now") > before).await;
        until("three words of it", || daemon.told().len() == 3).await;
        let told = daemon.told();
        assert_eq!((&*told[0], &*told[2]), ("bob: sees it", "bob: sees it"), "{told:?}");
        assert!(told[1].contains("none of the relays of bob can be reached"), "{told:?}");
        until("what has changed meanwhile", || notes.count("list_cargo") == 2).await;
    }

    #[tokio::test(start_paused = true)]
    async fn the_relay_lists_are_read_again_and_sooner_when_somebody_had_none() {
        let [alice, bob, eve] = [(); 3].map(|()| Keys::generate());
        let viewer = |keys: &Keys| Viewer { alias: String::new(), key: keys.public_key(), until_s: 0, fly: None };
        let listed = [RelayUrl::parse("ws://127.0.0.1:1").unwrap()];
        for (relays, minutes, holds) in [(&listed[..], 59, true), (&listed, 61, false), (&[], 4, true), (&[], 6, false)] {
            let relays = HashMap::from([(bob.public_key(), relays.to_vec())]);
            let post = Post {
                keys: alice.clone(),
                client: ClientGuard::new(nostr_sdk::prelude::Client::default()),
                relays,
                opened: Instant::now(),
            };
            tokio::time::advance(Duration::from_secs(60 * minutes)).await;
            assert_eq!(post.leads_to(&[viewer(&bob)]), holds, "after {minutes} min");
            assert!(!post.leads_to(&[viewer(&bob), viewer(&eve)]), "eve has been named since");
        }
    }

    #[tokio::test]
    async fn only_somebody_on_the_roster_sees_a_ship_and_only_until_the_day_that_was_agreed() {
        let dir = tempfile::tempdir().unwrap();
        let alice = Member::new(dir.path(), "alice", &["ws://127.0.0.1:1"]).await;
        let bob = Member::new(dir.path(), "bob", &["ws://127.0.0.1:1"]).await;
        let (config, roster) = (&*alice.config, &*alice.roster);
        let see = || ship_viewers(config, roster).unwrap().into_iter().map(|viewer| viewer.alias).collect::<Vec<_>>();
        alice.knows(&[]);
        assert!(share_ship(config, roster, "bob", 1, None).unwrap_err().to_string().contains("nobody on your roster"));
        alice.knows(&[("bob", &bob)]);
        assert!(unshare_ship(config, roster, "bob").is_err() && see().is_empty());

        // The days count from now on, and what was agreed before no longer does.
        for days in [30, 2] {
            share_ship(config, roster, "BOB", days, None).unwrap();
            let left_s = CommsConfig::load(config).unwrap().shares[0].until_s - now_unix_secs();
            assert!((days * DAY_S - 5..=days * DAY_S).contains(&left_s), "{left_s} s left");
        }
        assert_eq!((see(), CommsConfig::load(config).unwrap().shares.len()), (vec!["bob".to_owned()], 1));

        let mut cfg = CommsConfig::load(config).unwrap();
        cfg.shares[0].until_s = now_unix_secs();
        cfg.save(config).unwrap();
        assert!(see().is_empty(), "the time is over");

        // Somebody else who is called bob now does not see it, and neither does the one who has been revoked.
        share_ship(config, roster, &bob.npub, 1, None).unwrap();
        let other = Member::new(dir.path(), "other", &["ws://127.0.0.1:1"]).await;
        alice.knows(&[("bob", &other)]);
        assert!(see().is_empty());
        alice.knows(&[("bob", &bob)]);
        assert_eq!(see(), ["bob"]);
        let mut peers = load_roster_from(roster).unwrap();
        peers.revoke_peer("bob");
        gmind_mission::save_roster_to(roster, &peers).unwrap();
        assert!(see().is_empty());
        unshare_ship(config, roster, "bob").unwrap();
        assert!(CommsConfig::load(config).unwrap().shares.is_empty());
    }

    #[tokio::test]
    async fn a_report_opens_only_for_whom_it_is_meant_and_does_not_tell_others_whose_it_is() {
        let dir = tempfile::tempdir().unwrap();
        let [alice, bob, eve] = ["alice", "bob", "eve"].map(|name| Member::new(dir.path(), name, &["ws://127.0.0.1:1"]));
        let (alice, bob, eve) = (alice.await, bob.await, eve.await);
        let all = [("alice", &alice), ("bob", &bob), ("eve", &eve)];
        for member in [&alice, &bob, &eve] {
            member.knows(&all);
        }
        let opens = |member: &Member, event: &Event| {
            let roster = load_roster_from(&member.roster).unwrap();
            open(&member.keys(), &roster, event).map(|(owner, report)| (owner.alias.clone(), report))
        };
        let text = record(1, "poll", "get_ship_state", "here");
        let seals = |viewer: &Member, topic: &str| {
            seal(&alice.keys(), &viewer.keys().public_key(), topic, &text).unwrap()
        };
        let report = seals(&bob, NOW);
        assert_eq!(opens(&bob, &report), Some(("alice".to_owned(), text.clone())));
        assert_eq!((opens(&eve, &report), opens(&alice, &report)), (None, None));
        let huge = "x".repeat(MAX_REPORT_BYTES as usize + 9);
        let huge = seal(&alice.keys(), &bob.keys().public_key(), NOW, &huge).unwrap();
        assert_eq!(opens(&bob, &huge).unwrap().1.len() as u64, MAX_REPORT_BYTES);
        // Handed back to its owner by the one who got it, it is not that one's ship.
        let back = EventBuilder::new(REPORT, report.content.clone()).finalize(&bob.keys()).unwrap();
        assert_eq!(opens(&alice, &back), None);
        let mut peers = load_roster_from(&bob.roster).unwrap();
        peers.revoke_peer("alice");
        gmind_mission::save_roster_to(&bob.roster, &peers).unwrap();
        assert_eq!(opens(&bob, &report), None, "he has revoked alice");

        let authors = [&report, &seals(&bob, "list_cargo"), &seals(&eve, NOW)].map(|event| event.pubkey);
        assert_eq!(authors[0], authors[1], "a relay keeps the newest of each topic");
        assert_ne!(authors[0], authors[2], "nobody can tell that both see the same ship");
        assert!(authors.iter().all(|author| *author != alice.keys().public_key()));
        assert!(!format!("{report:?}").contains(&alice.keys().public_key().to_hex()));
        let ends = report.tags.expiration().unwrap().as_secs();
        assert_eq!(ends - report.created_at.as_secs(), DAY_S);
    }

    #[test]
    fn a_log_of_a_ship_goes_on_where_it_was_and_takes_only_what_may_be_told() {
        let dir = tempfile::tempdir().unwrap();
        let logs = || ShipLogs::beside(&dir.path().join("inbox.ndjson"));
        let file = |name: &str| std::fs::read_to_string(dir.path().join("ships").join(name)).unwrap_or_default();
        let next_day = DAY_S + 5;
        let failed = r#"{"v":1,"seq":4,"ts_ms":1800000004000,"kind":"poll","name":"get_vitals","error":"no answer"}"#;
        let report = [
            record(1, "meta", "start", "a daemon"),
            record(2, "event", "chat_message", "hello"),
            record(3, "poll", "get_vitals", "whole"),
            failed.to_owned(),
            "no record".to_owned(),
        ];
        let mut first = logs();
        first.take("al/ice", &report.join("\n")).unwrap();
        first.take("al/ice", &report.join("\n")).unwrap();
        logs().take("al/ice", &report.join("\n")).unwrap();
        let written = [report[0].clone(), report[2].clone()].join("\n") + "\n";
        assert_eq!(file("al-ice.ndjson"), written);
        // An older list that comes late is new all the same, and an older state is not.
        let late = [record(2, "poll", "list_cargo", "ore"), record(2, "poll", "get_vitals", "older")];
        first.take("al/ice", &late.join("\n")).unwrap();
        assert_eq!(file("al-ice.ndjson"), written.clone() + &late[0] + "\n");

        // It begins a new file each day, like the daemon's.
        let tomorrow = record(next_day, "poll", "get_vitals", "whole");
        first.take("al/ice", &tomorrow).unwrap();
        assert_eq!(file("al-ice-2027-01-15.ndjson"), written.clone() + &late[0] + "\n");
        assert_eq!(file("al-ice.ndjson"), report[0].clone() + "\n" + &tomorrow + "\n");
        first.take("bob", &report[0]).unwrap();
        assert_eq!(file("bob.ndjson"), report[0].clone() + "\n");
    }

    #[test]
    fn a_report_repeats_the_last_news_and_holds_the_newest_of_each_answer() {
        let mut ship = Ship::default();
        assert_eq!(ship.report(NOW), None);
        for n in 0..100 {
            ship.take(Record::of(&record(2 * n, "poll", "get_vitals", "whole")).unwrap());
            ship.take(Record::of(&record(2 * n + 1, "event", "game_message", &format!("{n}"))).unwrap());
        }
        let (number, text) = ship.report(NOW).unwrap();
        let records: Vec<_> = text.lines().filter_map(Record::of).collect();
        assert_eq!((number, records.len()), (1_800_000_199_000, REPEATS + 1));
        assert!(records.is_sorted_by_key(|record| record.at));
        assert_eq!(records.iter().filter(|record| record.name == "get_vitals").count(), 1);
        assert_eq!(ship.report("list_cargo"), None);
        // Drill summaries and reasons are forwarded in ship news logs.
        for name in [
            "drill_opens",
            "drill_shot",
            "drill_summary",
            "drill_break_off",
            "drill_line_blocked",
            "drill_cannot_go_round",
            "drill_moves_up",
            "drill_cannot_move_up",
            "escape_cast",
            "laid_cast_alert",
            "loss_forecast",
            "order_failed",
            "target_opportunity",
            "target_switch",
        ] {
            let line = record(500, "decision", name, "ok");
            assert!(Record::of(&line).is_some(), "{name} must be forwarded in NEWS");
        }
        assert!(is_urgent_news_record("laid_cast_alert"));
        let activity_line = record(501, "operation", "activity_changed", "ok");
        assert!(
            Record::of(&activity_line).is_some(),
            "activity_changed must be forwarded in OPERATIONS"
        );
    }

    #[test]
    fn player_ball_ids_tracks_non_npc_players_only() {
        let line = r#"{"kind":"poll","name":"list_ships","result":{"ships":[
            {"ball_id":"101","pilot_id":42001,"npc":false},
            {"ball_id":202,"pilot_id":42002,"npc":false},
            {"ball_id":"303","pilot_id":42003,"npc":true},
            {"ball_id":"404","pilot_id":null,"npc":false}
        ]}}"#;
        let ids = player_ball_ids(line).unwrap();
        assert_eq!(ids, BTreeSet::from(["101".to_owned(), "202".to_owned()]));
        assert_eq!(player_ball_ids(r#"{"kind":"poll","name":"get_vitals","result":{}}"#), None);
    }

    #[test]
    fn receiver_accepts_unknown_future_records_while_sender_stays_strict() {
        let future_decision = record(10, "decision", "future_tactic_v2", "ok");
        let future_event = record(11, "event", "future_sensor_ping", "ping");
        let future_list = record(9, "poll", "list_future_drones", "[]");
        let local_grid = record(12, "decision", "grid_look", "coords");
        let local_wreck = record(13, "decision", "emptied_wreck", "coords");
        let chat = record(14, "event", "chat_message", "private");
        let wallet = record(15, "poll", "get_wallet", "0xsecret");
        let sign = record(16, "poll", "sign_dapp_message", "sig");
        let other_meta = record(17, "meta", "calibration", "cfg");

        // Sender allowlist stays strict: none of the unknown or local-only records are exported.
        for line in [&future_decision, &future_event, &future_list, &local_grid, &local_wreck, &chat, &wallet, &sign, &other_meta] {
            assert!(Record::of(line).is_none(), "sender must not share {line}");
        }

        // Receiver ingests unknown future decisions, events, and polls, and persists watermarks across reopen,
        // while still refusing sensitive local records and non-start meta records.
        let dir = tempfile::tempdir().unwrap();
        let inbox = dir.path().join("inbox.ndjson");
        let report = [
            record(1, "meta", "start", "daemon"),
            future_decision.clone(),
            future_event.clone(),
            chat,
            wallet,
            sign,
            other_meta,
        ];
        let mut logs = ShipLogs::beside(&inbox);
        logs.take("peer", &report.join("\n")).unwrap();
        // A slightly older unknown poll arrives after NOW advanced and still lands on its own topic watermark.
        logs.take("peer", &future_list).unwrap();
        // Reopening from disk preserves watermarks and avoids duplicating any record.
        let mut reopened = ShipLogs::beside(&inbox);
        reopened.take("peer", &report.join("\n")).unwrap();
        reopened.take("peer", &future_list).unwrap();

        let written = std::fs::read_to_string(dir.path().join("ships").join("peer.ndjson")).unwrap();
        assert_eq!(
            written,
            [report[0].clone(), future_decision, future_event, future_list].join("\n") + "\n"
        );
    }

    #[test]
    fn share_record_roundtrips_and_ship_logs_track_latest_access() {
        let key = Keys::generate().public_key();
        let view_only = Viewer { alias: "bob".into(), key, until_s: 1_800_000_000, fly: None };
        assert_eq!(view_only.until_utc(), "2027-01-15T08:00:00Z");
        let line1 = view_only.share_record(1_799_900_000_000, 0);
        let line1_restarted = view_only.share_record(1_799_900_000_500, 0);
        let parsed1 = ShipAccess::from_record_line(&line1).unwrap();
        assert_eq!(parsed1.until_s, 1_800_000_000);
        assert_eq!(parsed1.until_utc, "2027-01-15T08:00:00Z");
        assert_eq!(parsed1.fly, None);
        assert_eq!(parsed1.observed_at_ms, 1_799_900_000_000);

        let can_fly = Viewer {
            alias: "bob".into(),
            key,
            until_s: 1_800_086_400,
            fly: Some(vec![Right::OtherShips]),
        };
        let line2 = can_fly.share_record(1_799_900_001_000, 0);
        let parsed2 = ShipAccess::from_record_line(&line2).unwrap();
        assert_eq!(parsed2.until_s, 1_800_086_400);
        assert_eq!(parsed2.until_utc, "2027-01-16T08:00:00Z");
        assert_eq!(parsed2.fly, Some(vec![Right::OtherShips]));

        let dir = tempfile::tempdir().unwrap();
        let inbox = dir.path().join("inbox.ndjson");
        let ship_log = dir.path().join("ships").join("alice.ndjson");
        let mut logs = ShipLogs::beside(&inbox);
        logs.take("alice", &line1).unwrap();
        // Repeating the same stamp is deduplicated.
        logs.take("alice", &line1).unwrap();
        // Owner daemon restart with a newer stamp but unchanged grant is also deduplicated.
        logs.take("alice", &line1_restarted).unwrap();
        let mut reopened = ShipLogs::beside(&inbox);
        reopened.take("alice", &view_only.share_record(1_799_900_000_900, 0)).unwrap();
        assert_eq!(std::fs::read_to_string(&ship_log).unwrap().lines().count(), 1);
        assert_eq!(latest_ship_access(&ship_log).unwrap(), Some(parsed1));

        // Extending the share with a newer stamp writes a new line and updates latest_ship_access.
        reopened.take("alice", &line2).unwrap();
        assert_eq!(std::fs::read_to_string(&ship_log).unwrap().lines().count(), 2);
        assert_eq!(latest_ship_access(&ship_log).unwrap(), Some(parsed2));
    }

    #[tokio::test]
    async fn viewer_sees_share_expiry_and_receives_extension_without_new_telemetry() {
        let dir = tempfile::tempdir().unwrap();
        let (_relay, url) = relay(LocalRelayBuilder::default).await;
        let alice = Member::new(dir.path(), "alice", &[&url]).await;
        let bob = Member::new(dir.path(), "bob", &[&url]).await;
        alice.knows(&[("bob", &bob)]);
        bob.knows(&[("alice", &alice)]);
        bob.publishes(&[], &[]).await;

        share_ship(&alice.config, &alice.roster, "bob", 1, None).unwrap();
        let initial_until = ship_viewers(&alice.config, &alice.roster).unwrap()[0].until_s;

        let daemon = Daemon::of(&alice).await;
        let watch = watches(&bob);
        daemon.logs(&[record(1, "poll", "get_vitals", "whole")]);

        let bob_ship_log = CommsConfig::load(&bob.config).unwrap().inbox_path.with_file_name("ships").join("alice.ndjson");
        until("bob receives initial share access", || {
            latest_ship_access(&bob_ship_log)
                .ok()
                .flatten()
                .is_some_and(|a| a.until_s == initial_until && a.fly.is_none())
        })
        .await;

        // Extend the share and grant fly permission WITHOUT logging any new telemetry.
        share_ship(&alice.config, &alice.roster, "bob", 3, Some(vec![Right::OtherShips])).unwrap();
        let extended_until = ship_viewers(&alice.config, &alice.roster).unwrap()[0].until_s;
        assert!(extended_until > initial_until);

        until("bob receives extended share access", || {
            latest_ship_access(&bob_ship_log)
                .ok()
                .flatten()
                .is_some_and(|a| a.until_s == extended_until && a.fly == Some(vec![Right::OtherShips]))
        })
        .await;

        daemon.shows.abort();
        watch.abort();
    }

    #[test]
    fn list_industry_is_shared_and_ignores_volatile_progress_ticks() {
        let mk = |seq: u64, state: &str, secs: u64| {
            serde_json::json!({
                "kind": "poll",
                "name": "list_industry",
                "ts_ms": 1_700_000_000_000u64 + seq * 1000,
                "seq": seq,
                "result": {"modules": [{"module_id": 7, "kind": "printer", "job": {"recipe_id": 77, "state": state, "seconds_left": secs}}]}
            })
            .to_string()
        };
        let r1 = Record::of(&mk(1, "running", 120)).expect("list_industry must be shared");
        let r2 = Record::of(&mk(2, "running", 100)).expect("list_industry must be shared");
        let r3 = Record::of(&mk(3, "ready", 0)).expect("list_industry must be shared");
        assert_eq!(r1.topic, "list_industry");
        assert_eq!(r1.content, r2.content, "volatile seconds_left must not trigger re-send");
        assert_ne!(r1.content, r3.content, "state change running -> ready must trigger re-send");
    }

    #[test]
    fn ship_batches_changed_state_trail_and_shares_daemon_lifecycle_records() {
        let mk_state = |seq: u64, ts_ms: u64, spd: f64| {
            serde_json::json!({
                "kind": "poll",
                "name": "get_ship_state",
                "ts_ms": ts_ms,
                "seq": seq,
                "result": {"speed": spd, "position": [spd * 10.0, 0.0, 0.0]}
            })
            .to_string()
        };
        let mut ship = Ship::default();
        // Unchanged readings do not add duplicate trail entries.
        ship.take(Record::of(&mk_state(1, 10_000, 0.0)).unwrap());
        assert!(ship.take_changed_state());
        ship.take(Record::of(&mk_state(2, 12_000, 0.0)).unwrap());
        assert!(!ship.take_changed_state(), "identical state must not mark changed");

        // Changing 1 s readings are batched into state_trail and emitted deduplicated in NOW.
        ship.take(Record::of(&mk_state(3, 13_000, 15.0)).unwrap());
        ship.take(Record::of(&mk_state(4, 14_000, 30.0)).unwrap());
        ship.take(Record::of(&mk_state(5, 15_000, 45.0)).unwrap());
        assert!(ship.take_changed_state());

        let (_, report) = ship.report(NOW).unwrap();
        let state_lines: Vec<&str> = report.lines().filter(|l| l.contains("\"get_ship_state\"")).collect();
        assert_eq!(state_lines.len(), 3, "expected 3 changed 1 s samples: {state_lines:?}");

        // daemon_stopped, daemon_disconnected, and auto_update_waiting are shared in NEWS.
        for name in [
            "daemon_stopped",
            "daemon_disconnected",
            "auto_update_waiting",
            "auto_update_swap_error",
            "skills_event",
            "respawn_map",
            "drill_beam_failed",
            "drill_beam_skipped",
            "drill_kill",
            "dropped_goods",
        ] {
            let line = serde_json::json!({
                "kind": "decision",
                "name": name,
                "ts_ms": 20_000,
                "seq": 10,
                "payload": {"reason": "test"}
            })
            .to_string();
            assert_eq!(Record::of(&line).map(|r| r.topic), Some(NOW), "{name} must be shared");
        }
    }

    #[test]
    fn ship_forwards_respawn_state_character_sheet_and_nest_polls_in_now() {
        let mut ship = Ship::default();
        let sheet_old = serde_json::json!({
            "kind": "poll",
            "name": "get_character_sheet",
            "ts_ms": 10_000,
            "seq": 1,
            "result": {
                "character_id": 42,
                "ascend_offered": false,
                "memories": [{"id": "m1", "on_crown": false}],
                "character_memories": []
            }
        })
        .to_string();
        let sheet_new = serde_json::json!({
            "kind": "poll",
            "name": "get_character_sheet",
            "ts_ms": 70_000,
            "seq": 2,
            "result": {
                "character_id": 42,
                "ascend_offered": true,
                "memories": [{"id": "m1", "on_crown": false}],
                "character_memories": [{"id": "m0", "on_crown": true}]
            }
        })
        .to_string();
        let nest = serde_json::json!({
            "kind": "poll",
            "name": "list_nest",
            "ts_ms": 70_100,
            "seq": 3,
            "result": {
                "active_shell": {"item_id": 1001, "crowned": true},
                "shells": [{"item_id": 1002, "crowned": false, "yours": true}]
            }
        })
        .to_string();
        let respawn = serde_json::json!({
            "kind": "poll",
            "name": "get_respawn_state",
            "ts_ms": 70_200,
            "seq": 4,
            "result": {"phase": "none"}
        })
        .to_string();

        for line in [&sheet_old, &sheet_new, &nest, &respawn] {
            let rec = Record::of(line).expect("respawn telemetry poll must be shared");
            assert_eq!(rec.topic, NOW);
            ship.take(rec);
        }
        assert!(
            !ship.take_changed_state(),
            "slow respawn polls must not trigger 5 s fast state_trail bursts"
        );
        let (_, report) = ship.report(NOW).unwrap();
        let sheet_lines: Vec<&str> = report.lines().filter(|l| l.contains("\"get_character_sheet\"")).collect();
        assert_eq!(sheet_lines.len(), 1, "only latest get_character_sheet should be in NOW: {sheet_lines:?}");
        assert!(sheet_lines[0].contains("\"ascend_offered\":true"));
        assert!(sheet_lines[0].contains("\"character_memories\""));
        assert!(report.contains("\"list_nest\""));
        assert!(report.contains("\"get_respawn_state\""));

        // Receiver still rejects sensitive records.
        let wallet = serde_json::json!({
            "kind": "poll",
            "name": "get_wallet",
            "ts_ms": 70_300,
            "seq": 5,
            "result": {}
        })
        .to_string();
        assert!(ReceivedRecord::of(&wallet).is_none());
    }

    #[test]
    fn latest_peer_report_helpers_decrypt_sealed_pair_key_and_read_multibyte_tail() {
        let alice = Keys::generate();
        let bob = Keys::generate();
        let carol = Keys::generate();

        // Real seal() uses a derived per-pair author key (event.pubkey != sender pubkey).
        let older = addressed(
            &author(&bob, &alice.public_key()).unwrap(),
            &alice.public_key(),
            NOW,
            sealed_text(&bob, &alice.public_key(), "{\"ts_ms\":1000,\"name\":\"get_ship_state\"}\n").unwrap(),
            100,
            KEPT_S,
        )
        .unwrap();
        let newer = addressed(
            &author(&bob, &alice.public_key()).unwrap(),
            &alice.public_key(),
            NOW,
            sealed_text(&bob, &alice.public_key(), "{\"ts_ms\":2000,\"name\":\"get_ship_state\"}\n").unwrap(),
            200,
            KEPT_S,
        )
        .unwrap();
        let other = seal(&carol, &alice.public_key(), NOW, "{\"ts_ms\":9000,\"name\":\"get_ship_state\"}\n").unwrap();
        assert_ne!(newer.pubkey, bob.public_key(), "sealed reports must use per-pair derived author key");

        let picked = newest_peer_now_report(&alice, &bob.public_key(), [&older, &other, &newer]).unwrap();
        assert!(picked.contains("2000"), "expected newest report from bob, got: {picked}");
        assert!(!picked.contains("9000"), "must ignore carol's event");

        // Local tail seek past > 64 KiB landing mid-multibyte UTF-8 sequence must skip partial first line cleanly.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("wingman.ndjson");
        let mut content = Vec::new();
        // Repeat a line with a 4-byte emoji so the cut lands mid-UTF-8 or mid-line reliably.
        let line = "{\"msg\":\"🚀 café pad 0123456789\"}\n".as_bytes();
        while content.len() < 80_000 {
            content.extend_from_slice(line);
        }
        content.extend_from_slice(b"{\"ts_ms\":42000,\"name\":\"mission_done\"}\n");
        std::fs::write(&path, &content).unwrap();

        let tail = read_ndjson_tail(&path, 65_536).unwrap();
        assert!(tail.starts_with('{'), "tail must start on a complete line boundary: {:?}", &tail[..40.min(tail.len())]);
        assert!(tail.contains("\"ts_ms\":42000"), "tail must preserve final record");
    }

    #[test]
    fn shared_ship_forwards_step_operations_and_step_mismatch() {
        let mut ship = Ship::default();
        let ops = [
            "step_entered",
            "step_waiting",
            "step_blocked",
            "step_resumed",
            "step_failed",
            "step_timed_out",
            "step_cancelled",
            "step_completed",
            "progress_changed",
        ];
        for (i, name) in ops.iter().enumerate() {
            let line = serde_json::json!({
                "kind": "operation",
                "name": name,
                "ts_ms": 1_800_000_000_000u64 + (i as u64) * 1000,
                "seq": i as u64 + 1,
                "mission": "haul-1",
                "step_index": 0,
                "payload": {"goal_id": "haul-1", "step_index": 0, "do": "flight", "to": "point", "reason": "cooldown"},
            })
            .to_string();
            let rec = Record::of(&line).unwrap_or_else(|| panic!("Record::of dropped operation {name}"));
            assert_eq!(rec.topic, NOW);
            assert!(ReceivedRecord::of(&line).is_some(), "ReceivedRecord::of dropped operation {name}");
            ship.take(rec);
        }
        let mismatch = serde_json::json!({
            "kind": "decision",
            "name": "step_mismatch",
            "ts_ms": 1_800_000_020_000u64,
            "seq": 20,
            "payload": {
                "goal_id": "haul-1",
                "step": 0,
                "do": "flight", "to": "point",
                "expected": "moving",
                "seen": "parked",
                "for_s": 25.0,
                "reason": "shield up",
            },
        })
        .to_string();
        let rec = Record::of(&mismatch).expect("Record::of must forward decision/step_mismatch");
        assert_eq!(rec.topic, NOW);
        assert!(ReceivedRecord::of(&mismatch).is_some());
        ship.take(rec);

        let (_ts, report) = ship.report(NOW).unwrap();
        for name in ops {
            assert!(report.contains(&format!("\"name\":\"{name}\"")), "report missing {name}");
        }
        assert!(report.contains("\"name\":\"step_mismatch\""), "report missing step_mismatch");
    }

    #[test]
    fn every_report_tells_whether_the_power_is_off_on_purpose() {
        let mut ship = Ship::default();
        let mut tell = |name: &str, seq: u64, payload: Value| {
            let line = serde_json::json!({
                "kind": "decision", "name": name, "ts_ms": 1_800_000_000_000u64 + seq, "seq": seq, "payload": payload,
            });
            ship.take(Record::of(&line.to_string()).unwrap());
            ship.report(NOW).unwrap().1
        };
        let mut rests = tell("power_off", 1, serde_json::json!({"on_purpose": true}));
        assert!(rests.contains(r#""on_purpose":true"#), "{rests}");
        // A long rest has more news than a report repeats.
        for seq in 2..200 {
            rests = tell("mission_check_in", seq, serde_json::json!({"n": seq}));
        }
        assert!(rests.contains(r#""on_purpose":true"#), "{rests}");
        let is_back = tell("power_off", 200, serde_json::json!({"on_purpose": false}));
        assert!(is_back.contains(r#""on_purpose":false"#) && !is_back.contains(r#""on_purpose":true"#), "{is_back}");
    }

    #[test]
    fn shared_ship_forwards_trip_heat_ship_as_latest_state_and_route_decisions_in_news() {
        let mut ship = Ship::default();
        let line1 = serde_json::json!({
            "kind": "decision",
            "name": "trip_heat_ship",
            "ts_ms": 1_800_000_001_000u64,
            "seq": 1,
            "payload": {"external_k": 2.7, "shaded": true, "solar_system_id": 1, "ship": {"internal_k": 200.0}},
        })
        .to_string();
        let line2 = serde_json::json!({
            "kind": "decision",
            "name": "trip_heat_ship",
            "ts_ms": 1_800_000_002_000u64,
            "seq": 2,
            "payload": {"external_k": 666.0, "shaded": false, "solar_system_id": 1, "ship": {"internal_k": 310.0}},
        })
        .to_string();
        for line in [&line1, &line2] {
            let rec = Record::of(line).expect("Record::of must accept decision/trip_heat_ship");
            assert_eq!(rec.topic, NOW);
            assert!(ReceivedRecord::of(line).is_some());
            ship.take(rec);
        }
        assert!(ship.has_changed_state, "trip_heat_ship change must mark has_changed_state");
        assert!(ship.news.is_empty(), "trip_heat_ship must live in latest, not news");
        assert!(ship.latest.contains_key("trip_heat_ship"));

        for (idx, name) in ["route_obstacle_replan", "route_plan_fallback"].iter().enumerate() {
            let line = serde_json::json!({
                "kind": "decision",
                "name": name,
                "ts_ms": 1_800_000_003_000u64 + idx as u64 * 1000,
                "seq": 3 + idx as u64,
                "payload": {"reason": "test"},
            })
            .to_string();
            let rec = Record::of(&line).unwrap_or_else(|| panic!("Record::of dropped {name}"));
            assert_eq!(rec.topic, NOW);
            ship.take(rec);
        }
        let (_ts, report) = ship.report(NOW).unwrap();
        assert!(report.contains("\"name\":\"trip_heat_ship\"") && report.contains("310.0"));
        assert!(!report.contains("200.0"), "latest must replace older trip_heat_ship snapshot");
        assert!(report.contains("\"name\":\"route_obstacle_replan\""));
        assert!(report.contains("\"name\":\"route_plan_fallback\""));
    }

    #[test]
    fn mission_check_in_and_mission_paused_are_shared_in_now_and_marked_urgent() {
        let mut ship = Ship::default();
        let check_in = serde_json::json!({
            "kind": "decision",
            "name": "mission_check_in",
            "ts_ms": 1_800_000_010_000u64,
            "seq": 10u64,
            "payload": {
                "goal_id": "haul-1",
                "order_id": "ord-131-a",
                "progress_s": 120,
                "detail": "on track"
            }
        })
        .to_string();
        let paused = serde_json::json!({
            "kind": "decision",
            "name": "mission_paused",
            "ts_ms": 1_800_000_020_000u64,
            "seq": 11u64,
            "payload": {
                "goal_id": "haul-1",
                "order_id": "ord-131-a",
                "reason": "paused"
            }
        })
        .to_string();

        let rec_ci = Record::of(&check_in).expect("Record::of must accept decision/mission_check_in");
        assert_eq!(rec_ci.topic, NOW);
        assert!(is_urgent_news_record(&rec_ci.name));
        assert!(ReceivedRecord::of(&check_in).is_some());
        ship.take(rec_ci);

        let rec_paused = Record::of(&paused).expect("Record::of must accept decision/mission_paused");
        assert_eq!(rec_paused.topic, NOW);
        assert!(is_urgent_news_record(&rec_paused.name));
        assert!(ReceivedRecord::of(&paused).is_some());
        ship.take(rec_paused);

        let (_ts, report) = ship.report(NOW).expect("NOW report must contain shared mission decisions");
        let lines: Vec<Value> = report
            .lines()
            .map(|l| serde_json::from_str(l).expect("valid json line"))
            .collect();
        let ci_line = lines
            .iter()
            .find(|v| v["kind"] == "decision" && v["name"] == "mission_check_in")
            .expect("NOW report must deliver decision/mission_check_in");
        assert_eq!(ci_line["payload"]["order_id"], "ord-131-a");

        let paused_line = lines
            .iter()
            .find(|v| v["kind"] == "decision" && v["name"] == "mission_paused")
            .expect("NOW report must deliver decision/mission_paused");
        assert_eq!(paused_line["payload"]["order_id"], "ord-131-a");
        assert_eq!(paused_line["payload"]["reason"], "paused");
    }

    #[tokio::test]
    async fn shadow_session_shares_log_read_only_without_lease_or_accepting_orders() {
        use gmind_client::MockClient;
        use gmind_mission::telemetry::{LogSink, LoggingClient};
        use gmind_mission::{EventSignals, LocalOverlay, ShadowConfig, run_shadow_session};

        let dir = tempfile::tempdir().unwrap();
        let notes = Notes::default();
        let (_relay, url) = relay(|| LocalRelayBuilder::default().write_policy(notes.clone())).await;
        let alice = Member::new(dir.path(), "alice", &[&url]).await;
        let bob = Member::new(dir.path(), "bob", &[&url]).await;
        let carol = Member::new(dir.path(), "carol", &[&url]).await;
        alice.knows(&[("bob", &bob), ("carol", &carol)]);
        bob.knows(&[("Alice", &alice)]);
        carol.knows(&[("Alice", &alice)]);
        bob.publishes(&[], &[]).await;
        carol.publishes(&[], &[]).await;

        // Bob has a log-only share; Carol also has the right to fly in [[shares]].
        share_ship(&alice.config, &alice.roster, "bob", 1, None).unwrap();
        share_ship(&alice.config, &alice.roster, "carol", 1, Some(vec![Right::OtherShips])).unwrap();

        let make_shadow_client = || {
            let mut raw = MockClient::new();
            raw.set_holds_lease(false);
            // Fails immediately if shadow ever calls claim_lease or any mutating/flight command.
            raw.set_strict_lease_check(true);
            raw.set_default(
                "get_ship_state",
                json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 1, "position": [10_000.0, 0.0, 0.0], "speed": 0.0}),
            );
            // Sunlit + hot + hostile nearby to prove shadow never triggers escape or flight.
            raw.set_default(
                "get_temperature",
                json!({"external": 680.0, "internal": 495.0, "overheat_at": 500.0}),
            );
            raw.set_default("get_shell_status", json!({"shell_points": 5.0, "shell_points_cap": 100.0}));
            raw.set_default(
                "get_vitals",
                json!({"hull_hp": 2000.0, "hull_damage": 120.0, "capacitor": 240.0, "capacitor_capacity": 250.0, "fuel": 400.0}),
            );
            raw.set_default(
                "list_ships",
                json!({"ships": [{"ball_id": "p-hostile", "npc": false, "pilot_id": 99, "pilot_name": "ScoutAnon", "distance": 9_000.0, "speed": 600.0}]}),
            );
            raw.set_default("get_dock_status", json!({"docked": false, "docking_mode": false}));
            raw.set_default("get_flight_input", json!({"guided": {"flight": null}}));
            raw.set_default("get_cast_status", json!({"plotted": false}));
            raw.set_default("list_abilities", json!({"ship_powered": true, "abilities": []}));
            raw.set_default("list_overview", json!({"objects": []}));
            raw.set_default("list_nearby", json!({"objects": []}));
            raw.set_default("get_direction", json!({"direction": [0.0, 1.0, 0.0], "centre_distance": 9_000.0, "distance": 9_000.0}));
            raw.set_default("get_collision_shapes", json!({"shapes": []}));
            raw.set_default("list_cargo", json!({"items": [{"type_name": "Ice", "quantity": 10}]}));
            raw.set_default("list_modules", json!({"modules": []}));
            raw.set_default("list_landmarks", json!({"landmarks": [{"kind": "Sun", "position": [0.0, 0.0, 0.0]}]}));
            raw
        };

        // 1. Without sharing on (e.g. a shadow run testing a new version), nothing is published.
        let unshared_log = dir.path().join("unshared_shadow.ndjson");
        let unshared_sink = LogSink::spawn(&unshared_log, "gmind-shadow").unwrap();
        let mut unshared_logged = LoggingClient::new(make_shadow_client(), unshared_sink.clone());
        let unshared_cfg = ShadowConfig {
            atlas_path: None,
            overlay_path: None,
            tick_interval: Duration::ZERO,
            max_ticks: 2,
            max_duration: None,
            control_file: None,
            character_id: Some(12345),
            character_name: Some("ShadowShip".into()),
            subscribed_events: vec!["game_message".into()],
        };
        run_shadow_session(
            &mut unshared_logged,
            &unshared_sink,
            EventSignals::new(),
            &unshared_cfg,
            &LocalOverlay::default(),
        )
        .await
        .unwrap();
        unshared_sink.flush();
        let notes_before_share = notes.0.lock().unwrap().len();
        assert_eq!(
            notes_before_share, 0,
            "shadow run without sharing enabled must publish nothing to relays"
        );

        // 2. With sharing on (`show_ship_read_only`), Bob and Carol both receive the ship log,
        //    fleet view sees Alice's shadow telemetry with `fly: None`, and an order sent by Carol
        //    (despite her flight right in [[shares]]) is never accepted and shadow never leases,
        //    flies, or escapes.
        let bob_watcher = watches(&bob);
        let carol_watcher = watches(&carol);
        let shared_log = alice.config.with_file_name("shadow.ndjson");
        let shared_sink = LogSink::spawn(&shared_log, "gmind-shadow").unwrap();
        let shown_to = Arc::new(Mutex::new(Vec::<String>::new()));
        let shown_ref = Arc::clone(&shown_to);
        let show_task = tokio::spawn(show_ship_read_only(
            alice.config.clone(),
            alice.roster.clone(),
            shared_log.clone(),
            EVERY,
            move |who: &str, why: Option<&str>| {
                if why.is_none() {
                    shown_ref.lock().unwrap().push(who.to_owned());
                }
            },
        ));
        tokio::task::yield_now().await;

        // Carol (who has the right to fly in [[shares]]) sends a flight order to Alice's relay.
        let order_ev = seal(
            &carol.keys(),
            &alice.keys().public_key(),
            ORDER,
            &json!({"at_ms": 1_800_000_000_000u64, "order": {"fly": "[{\"do\":\"shade\"}]"}}).to_string(),
        )
        .unwrap();
        let carol_client = connect_client(&carol.keys(), std::slice::from_ref(&url)).await.unwrap();
        carol_client.send_event(&order_ev).await.unwrap();
        carol_client.shutdown().await;

        // Run shadow session under hot + hostile combat telemetry; verify it never escapes or mutates.
        let signals = EventSignals::new();
        let mut shared_logged = LoggingClient::new(make_shadow_client(), shared_sink.clone());
        let shared_cfg = ShadowConfig {
            atlas_path: None,
            overlay_path: None,
            tick_interval: Duration::ZERO,
            max_ticks: 3,
            max_duration: None,
            control_file: None,
            character_id: Some(12345),
            character_name: Some("ShadowShip".into()),
            subscribed_events: vec!["game_message".into()],
        };
        let rep = run_shadow_session(
            &mut shared_logged,
            &shared_sink,
            signals,
            &shared_cfg,
            &LocalOverlay::default(),
        )
        .await
        .unwrap();
        assert_eq!(rep.ticks, 3);
        shared_sink.flush();

        // Confirm zero mutating/lease/flight commands were ever issued.
        let called: Vec<String> = shared_logged
            .inner()
            .history()
            .iter()
            .map(|c| c.command.clone())
            .collect();
        for forbidden in ["claim_lease", "fly_to", "stop", "cast_plot", "cast_execute", "activate_module"] {
            assert!(
                !called.iter().any(|c| c == forbidden),
                "shadow must never call {forbidden}: {called:?}"
            );
        }
        assert!(
            !alice.config.with_file_name("stack.toml").exists(),
            "shadow must never create or write stack.toml for incoming orders"
        );

        let bob_seen = CommsConfig::load(&bob.config)
            .unwrap()
            .inbox_path
            .with_file_name("ships")
            .join("Alice.ndjson");
        let carol_seen = CommsConfig::load(&carol.config)
            .unwrap()
            .inbox_path
            .with_file_name("ships")
            .join("Alice.ndjson");
        until("bob and carol receive shadow log", || {
            let ready = |p: &Path| {
                std::fs::read_to_string(p).is_ok_and(|raw| {
                    raw.contains("\"mode\":\"shadow\"")
                        && raw.contains("\"name\":\"get_ship_state\"")
                        && raw.contains("\"name\":\"list_cargo\"")
                })
            };
            ready(&bob_seen) && ready(&carol_seen)
        })
        .await;

        // Fleet view helpers read Alice's shadow log cleanly and report read-only (`fly: None`)
        // even for Carol who holds flight rights in [[shares]].
        let bob_access = latest_ship_access(&bob_seen).unwrap().expect("bob ship access");
        let carol_access = latest_ship_access(&carol_seen).unwrap().expect("carol ship access");
        assert_eq!(bob_access.fly, None);
        assert_eq!(
            carol_access.fly, None,
            "shadow read-only sharing must advertise fly: None even to a peer with flight rights"
        );
        assert!(
            notes.0.lock().unwrap().len() > notes_before_share,
            "sharing on must publish ship reports (unshared published {notes_before_share} prior notes)"
        );

        show_task.abort();
        bob_watcher.abort();
        carol_watcher.abort();
    }

    #[tokio::test]
    async fn a_relay_keeps_the_last_of_several_reports_from_one_second() {
        let dir = tempfile::tempdir().unwrap();
        let (_relay, url) = relay(LocalRelayBuilder::default).await;
        let alice = Member::new(dir.path(), "alice", &[&url]).await;
        let bob = Member::new(dir.path(), "bob", &[&url]).await;
        bob.publishes(&[], &[]).await;
        let reached = Relays::reach(&bob.keys(), &[RelayUrl::parse(&url).unwrap()]).await.unwrap();
        let cfg = CommsConfig::load(&alice.config).unwrap();
        let until_s = now_unix_secs() + 3_600;
        let viewers = [Viewer { alias: "bob".into(), key: bob.keys().public_key(), until_s, fly: None }];

        let (mut ship, mut sender) = (Ship::default(), Sender::default());
        for n in 1..=8 {
            let line = record(n, "poll", "get_ship_state", "here");
            ship.take(Record::of(&line).unwrap());
            for (_, went) in sender.send(&cfg, &viewers, &ship, Duration::ZERO).await {
                went.unwrap();
            }
            let (found, _) = reached.all(sealed_for(viewers[0].key, &[NOW]), 1).await;
            let kept = newest_peer_now_report(&bob.keys(), &alice.keys().public_key(), &found).unwrap();
            assert!(kept.contains(&line), "report {n} is not the one that the relay keeps: {kept}");
        }
    }

    #[tokio::test]
    async fn show_ship_until_flushes_daemon_stopped_immediately_on_shutdown_bypassing_cadence() {
        use gmind_mission::telemetry::LogSink;

        let dir = tempfile::tempdir().unwrap();
        let (_relay, url) = relay(LocalRelayBuilder::default).await;
        let alice = Member::new(dir.path(), "alice", &[&url]).await;
        let bob = Member::new(dir.path(), "bob", &[&url]).await;
        alice.knows(&[("bob", &bob)]);
        bob.knows(&[("Alice", &alice)]);
        bob.publishes(&[], &[]).await;
        share_ship(&alice.config, &alice.roster, "bob", 1, None).unwrap();

        let log_path = dir.path().join("watch.ndjson");
        let sink = LogSink::spawn(&log_path, "gmind-daemon").unwrap();
        sink.flush();

        let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel::<()>();
        // Long cadence (300 s) so normal ticks and even alert_pace (3 s) cannot publish the
        // shutdown record immediately unless show_ship_until flushes on shutdown.
        let show_task = tokio::spawn(show_ship_until(
            alice.config.clone(),
            alice.roster.clone(),
            log_path.clone(),
            Duration::from_secs(300),
            async move {
                let _ = shutdown_rx.await;
            },
            |_, _| {},
        ));
        let bob_watcher = watches(&bob);
        tokio::task::yield_now().await;

        // First record triggers the initial report (last_sent is now fresh).
        sink.write("decision", "mode", json!({"from": "Init", "to": "Rest"}));
        sink.flush();

        let bob_seen = CommsConfig::load(&bob.config)
            .unwrap()
            .inbox_path
            .with_file_name("ships")
            .join("Alice.ndjson");
        until("bob receives initial report", || {
            std::fs::read_to_string(&bob_seen)
                .is_ok_and(|raw| raw.contains("\"name\":\"mode\""))
        })
        .await;

        // Immediately write daemon_stopped and signal shutdown while alert_pace (3 s) is still hot.
        let started = Instant::now();
        sink.write("decision", "daemon_stopped", json!({"reason": "signal: SIGTERM"}));
        sink.flush();
        let _ = shutdown_tx.send(());
        tokio::time::timeout(Duration::from_secs(5), show_task)
            .await
            .expect("show_ship_until must finish promptly on shutdown")
            .unwrap();
        assert!(
            started.elapsed() < Duration::from_secs(3),
            "shutdown flush must bypass alert_pace (elapsed {:?})",
            started.elapsed()
        );

        until("bob receives flushed daemon_stopped record", || {
            std::fs::read_to_string(&bob_seen).is_ok_and(|raw| {
                raw.contains("\"name\":\"daemon_stopped\"")
                    && raw.contains("\"reason\":\"signal: SIGTERM\"")
            })
        })
        .await;
        bob_watcher.abort();
    }

    #[tokio::test]
    async fn show_ship_until_delivers_daemon_stopped_with_silent_relay_idle_and_in_flight() {
        use gmind_mission::telemetry::LogSink;
        use std::sync::atomic::{AtomicBool, Ordering};

        #[derive(Clone, Debug, Default)]
        struct SilentReports {
            stall: Arc<AtomicBool>,
            hit: Arc<tokio::sync::Notify>,
        }

        impl WritePolicy for SilentReports {
            fn admit_event<'a>(
                &'a self,
                event: &'a Event,
                _: &'a SocketAddr,
            ) -> Pin<Box<dyn Future<Output = WritePolicyResult> + Send + 'a>> {
                let stall = event.kind == REPORT && self.stall.load(Ordering::SeqCst);
                let hit = Arc::clone(&self.hit);
                Box::pin(async move {
                    if stall {
                        hit.notify_waiters();
                        tokio::time::sleep(Duration::from_secs(60)).await;
                    }
                    WritePolicyResult::Accept
                })
            }
        }

        for in_flight in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            let (_good_relay, url_good) = relay(LocalRelayBuilder::default).await;
            let silent = SilentReports::default();
            let silent_policy = silent.clone();
            let (_silent_relay, url_silent) =
                relay(move || LocalRelayBuilder::default().write_policy(silent_policy.clone())).await;

            // Alice uses the good relay for relay-list discovery; Bob (alphabetically first)
            // lists BOTH the silent relay and the good relay; Carol (second) uses the good relay.
            let alice = Member::new(dir.path(), "alice", &[&url_good]).await;
            let bob = Member::new(dir.path(), "bob", &[&url_good]).await;
            let carol = Member::new(dir.path(), "carol", &[&url_good]).await;
            alice.knows(&[("bob", &bob), ("carol", &carol)]);
            bob.knows(&[("Alice", &alice)]);
            carol.knows(&[("Alice", &alice)]);
            bob.publishes(&[&url_silent, &url_good], &[]).await;
            carol.publishes(&[&url_good], &[]).await;
            share_ship(&alice.config, &alice.roster, "bob", 1, None).unwrap();
            share_ship(&alice.config, &alice.roster, "carol", 1, None).unwrap();

            let log_path = dir.path().join("watch.ndjson");
            let sink = LogSink::spawn(&log_path, "gmind-daemon").unwrap();
            sink.flush();

            let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel::<()>();
            let cadence = if in_flight {
                Duration::from_millis(200)
            } else {
                Duration::from_secs(300)
            };
            let show_task = tokio::spawn(show_ship_until(
                alice.config.clone(),
                alice.roster.clone(),
                log_path.clone(),
                cadence,
                async move {
                    let _ = shutdown_rx.await;
                },
                |_, _| {},
            ));
            let bob_watcher = watches(&bob);
            let carol_watcher = watches(&carol);
            tokio::task::yield_now().await;

            // Establish the initial report while relays are healthy so Post is open.
            sink.write("decision", "mode", json!({"from": "Init", "to": "Rest"}));
            sink.flush();

            let bob_seen = CommsConfig::load(&bob.config)
                .unwrap()
                .inbox_path
                .with_file_name("ships")
                .join("Alice.ndjson");
            let carol_seen = CommsConfig::load(&carol.config)
                .unwrap()
                .inbox_path
                .with_file_name("ships")
                .join("Alice.ndjson");
            until("bob and carol receive initial report", || {
                let ok = |p: &Path| {
                    std::fs::read_to_string(p).is_ok_and(|raw| raw.contains("\"name\":\"mode\""))
                };
                ok(&bob_seen) && ok(&carol_seen)
            })
            .await;

            // Turn Bob's first relay silent.
            silent.stall.store(true, Ordering::SeqCst);
            if in_flight {
                // Trigger a regular report and wait until the silent relay actually holds it in flight.
                let notified = silent.hit.notified();
                sink.write("decision", "mode", json!({"from": "Rest", "to": "Mission"}));
                sink.flush();
                tokio::time::timeout(Duration::from_secs(5), notified)
                    .await
                    .expect("regular report should enter silent relay before shutdown");
            }

            // Now log daemon_stopped and signal shutdown.
            let started = Instant::now();
            sink.write("decision", "daemon_stopped", json!({"reason": "signal: SIGTERM"}));
            sink.flush();
            let _ = shutdown_tx.send(());
            tokio::time::timeout(Duration::from_secs(4), show_task)
                .await
                .unwrap_or_else(|_| panic!("in_flight={in_flight}: show_ship_until must finish within 4 s"))
                .unwrap();
            let elapsed = started.elapsed();
            assert!(
                elapsed < Duration::from_secs(4),
                "in_flight={in_flight}: shutdown flush took {elapsed:?} (>= 4 s)"
            );

            until("carol and bob receive daemon_stopped despite silent relay", || {
                let ok = |p: &Path| {
                    std::fs::read_to_string(p).is_ok_and(|raw| {
                        raw.contains("\"name\":\"daemon_stopped\"")
                            && raw.contains("\"reason\":\"signal: SIGTERM\"")
                    })
                };
                ok(&carol_seen) && ok(&bob_seen)
            })
            .await;

            bob_watcher.abort();
            carol_watcher.abort();
        }
    }
}

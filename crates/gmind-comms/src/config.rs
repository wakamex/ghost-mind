//! Local comms configuration (`comms.toml`) and receiver-side wake policy.
//!
//! All personal keys, relays, inbox paths, and wake rules stay strictly local and are never shared
//! through `roster.toml` or mission packs. Senders cannot override a receiver's wake policy.

use anyhow::{Context, Result, bail};
use gmind_mission::{PeerKind, Right};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// Domain-separation entropy for Windows DPAPI sealing of the local Nostr `nsec` key file.
pub const COMMS_NSEC_DPAPI_ENTROPY: &[u8] = b"gmind-comms nsec v1";

/// Maximum plaintext message size (bytes) accepted by `gmind comms send`, well inside NIP-44's
/// hard 65,535-byte ceiling while comfortably fitting large signed `.gmind` missions.
pub const MAX_PLAINTEXT_BYTES: usize = 32 * 1024;

/// How many people one message can go to. Each of them gets a copy of their own, which names all of them.
pub const MAX_ROOM_PEERS: usize = 100;

/// How far back a relay is asked for messages from before the time up to which it has told everything: senders stamp a
/// kind 1059 gift wrap up to 48 hours into the past (NIP-59), and an hour more covers clocks that disagree.
pub const NIP59_LOOKBACK_SECS: u64 = 49 * 3600;

/// Uncalibrated initial default: maximum messages per minute sent to a single recipient.
pub const DEFAULT_SEND_RATE_LIMIT_PER_MIN: u32 = 6;

/// Uncalibrated initial default: maximum hook wakes per minute triggered by a single sender.
pub const DEFAULT_WAKE_RATE_LIMIT_PER_MIN: u32 = 4;

/// Uncalibrated initial default: maximum inner rumor IDs persisted in the local dedup store.
pub const DEFAULT_MAX_SEEN_RUMORS: usize = 10_000;

/// Legacy starter public Nostr relays written by earlier versions of `gmind comms init`.
/// Unmodified `comms.toml` files still carrying this exact set opt into automatic relay healing.
pub const LEGACY_STARTER_RELAYS: &[&str] = &[
    "wss://nos.lol",
    "wss://relay.primal.net",
    "wss://offchain.pub",
];

/// Starter public Nostr relays empirically verified for NIP-17 kind 1059 gift wraps, kind 10050
/// inbox relay lists, and kind 30078 ship/co-pilot reports, written into `comms.toml` by
/// `gmind comms init` when `--relay` is omitted.
pub const DEFAULT_STARTER_RELAYS: &[&str] = &[
    "wss://relay.primal.net",
    "wss://relay.ditto.pub",
    "wss://nostr.data.haus",
];

/// Ordered fallback pool of public relays probed locally by automatic relay maintenance when a
/// managed relay stops storing NIP-17 or kind 30078 events.
pub const CANDIDATE_RELAYS: &[&str] = &[
    "wss://relay.primal.net",
    "wss://relay.ditto.pub",
    "wss://nostr.data.haus",
    "wss://nostr.bitcoiner.social",
    "wss://nos.lol",
    "wss://offchain.pub",
];

/// Public relays observed to accept NIP-17 gift wraps and fail to retain them afterwards.
/// A copy is still sent when listed by a recipient, but it does not count as confirmed delivery.
pub const KNOWN_LOSSY_RELAYS: &[&str] = &[
    "wss://relay.damus.io",
    "wss://relay.nostr.net",
    "wss://relay.snort.social",
];

/// Normalizes a relay URL string for set comparison (lowercase, trimmed, without trailing slash).
pub fn normalize_relay_key(url: &str) -> String {
    url.trim().trim_end_matches('/').to_ascii_lowercase()
}

/// Returns true if `relays` matches the exact legacy starter set (ignoring order, case, and trailing slash).
pub fn is_legacy_starter_relays(relays: &[String]) -> bool {
    same_relay_set(relays, LEGACY_STARTER_RELAYS)
}

/// Returns true if `relays` matches the current starter set (ignoring order, case, and trailing slash).
pub fn is_default_starter_relays(relays: &[String]) -> bool {
    same_relay_set(relays, DEFAULT_STARTER_RELAYS)
}

fn same_relay_set(relays: &[String], expected: &[&str]) -> bool {
    if relays.len() != expected.len() {
        return false;
    }
    let got: std::collections::BTreeSet<String> = relays.iter().map(|r| normalize_relay_key(r)).collect();
    let want: std::collections::BTreeSet<String> = expected.iter().map(|r| normalize_relay_key(r)).collect();
    got == want
}

/// Returns true if `url` is in [`KNOWN_LOSSY_RELAYS`].
pub fn is_known_lossy_relay(url: &str) -> bool {
    let key = normalize_relay_key(url);
    KNOWN_LOSSY_RELAYS.iter().any(|bad| normalize_relay_key(bad) == key)
}

/// Receiver-side hook wake mode configured in local `comms.toml`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WakeMode {
    /// Wake the local hook on any verified roster peer (human or agent).
    Always,
    /// Wake only when the verified sender has `kind = "human"` in `roster.toml` (default).
    #[default]
    Humans,
    /// Wake only when the message explicitly mentions our local alias (case-insensitive `@alias`
    /// or word-bounded alias) or matches a configured mention token.
    Mentions,
    /// Never fire the hook; still append every verified message to `inbox.ndjson`.
    Never,
}

impl WakeMode {
    pub fn as_str(self) -> &'static str {
        match self {
            WakeMode::Always => "always",
            WakeMode::Humans => "humans",
            WakeMode::Mentions => "mentions",
            WakeMode::Never => "never",
        }
    }
}

/// Local receiver-side wake policy stored under `[wake]` in `comms.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WakePolicy {
    /// Default wake mode for verified incoming messages (defaults to `"humans"`).
    #[serde(default)]
    pub mode: WakeMode,
    /// Optional per-peer alias overrides (case-insensitive match against `roster.toml` alias).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub peers: BTreeMap<String, WakeMode>,
    /// Maximum hook wakes per minute from any single sender (0 disables rate limiting).
    #[serde(default = "default_wake_rate_limit")]
    pub max_wakes_per_min_per_sender: u32,
    /// Optional UTC quiet hours window in `"HH:MM-HH:MM"` 24-hour format (for example `"04:00-12:00"`),
    /// suppressing hook wakes while still recording every verified message to `inbox.ndjson`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quiet_hours_utc: Option<String>,
    /// Optional local mention tokens (case-insensitive) checked when `mode = "mentions"`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub mention_tokens: Vec<String>,
}

fn default_wake_rate_limit() -> u32 {
    DEFAULT_WAKE_RATE_LIMIT_PER_MIN
}

impl Default for WakePolicy {
    fn default() -> Self {
        Self {
            mode: WakeMode::Humans,
            peers: BTreeMap::new(),
            max_wakes_per_min_per_sender: DEFAULT_WAKE_RATE_LIMIT_PER_MIN,
            quiet_hours_utc: None,
            mention_tokens: Vec::new(),
        }
    }
}

/// Outcome of evaluating the receiver's local `WakePolicy` for one verified incoming message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WakeDecision {
    Wake { effective_mode: WakeMode },
    Suppress { reason: String },
}

impl WakePolicy {
    /// Resolves the effective `WakeMode` for a sender `alias`.
    pub fn effective_mode_for(&self, alias: &str) -> WakeMode {
        for (k, v) in &self.peers {
            if k.eq_ignore_ascii_case(alias) {
                return *v;
            }
        }
        self.mode
    }

    /// Evaluates whether `gmind comms watch` should invoke `--hook` for a verified incoming message.
    /// The message is ALWAYS appended to `inbox.ndjson` regardless of this decision.
    pub fn evaluate(
        &self,
        alias: &str,
        sender_kind: PeerKind,
        body: &str,
        local_name: Option<&str>,
        now_unix_s: u64,
    ) -> WakeDecision {
        if let Some(ref window) = self.quiet_hours_utc
            && is_within_quiet_hours_utc(window, now_unix_s)
        {
            return WakeDecision::Suppress {
                reason: format!("quiet_hours_utc ({window})"),
            };
        }

        let mode = self.effective_mode_for(alias);
        match mode {
            WakeMode::Always => WakeDecision::Wake {
                effective_mode: mode,
            },
            WakeMode::Never => WakeDecision::Suppress {
                reason: "wake_mode=never".into(),
            },
            WakeMode::Humans => {
                if sender_kind == PeerKind::Human {
                    WakeDecision::Wake {
                        effective_mode: mode,
                    }
                } else {
                    WakeDecision::Suppress {
                        reason: "wake_mode=humans (sender is agent)".into(),
                    }
                }
            }
            WakeMode::Mentions => {
                if message_mentions_receiver(body, local_name, &self.mention_tokens) {
                    WakeDecision::Wake {
                        effective_mode: mode,
                    }
                } else {
                    WakeDecision::Suppress {
                        reason: "wake_mode=mentions (no mention match)".into(),
                    }
                }
            }
        }
    }
}

/// Local per-pilot comms configuration stored in `~/.config/gmind/comms.toml` (or `GMIND_COMMS`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CommsConfig {
    /// Optional local display name / alias used for mention matching.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Path to the DPAPI/0600 sealed Nostr secret key file.
    pub key_path: PathBuf,
    /// Explicit WebSocket relay URLs (`wss://...` or `ws://...` for local testing).
    #[serde(default)]
    pub relays: Vec<String>,
    /// Path to the append-only verified inbox NDJSON log.
    pub inbox_path: PathBuf,
    /// Path to the bounded seen inner rumor-ID dedup state JSON file.
    pub dedup_path: PathBuf,
    /// Path to the local `inbox --unread` read cursor JSON file.
    pub cursor_path: PathBuf,
    /// Path to the local per-recipient send rate-limit state JSON file.
    pub rate_limit_path: PathBuf,
    /// Local send rate limit per recipient per minute (0 disables).
    #[serde(default = "default_send_rate_limit")]
    pub max_sends_per_min_per_recipient: u32,
    /// The least time in milliseconds between the copies of a message to several people, for relays that refuse them
    /// when they come faster.
    #[serde(default)]
    pub fanout_pace_ms: u64,
    /// Local receiver-side wake policy for `gmind comms watch --hook`.
    #[serde(default)]
    pub wake: WakePolicy,
    /// To whom the owner shows the ship, and who of them may fly it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shares: Vec<Share>,
    /// Which node of the chain tells who is in our tribe, instead of the public one of the game's chain.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chain_node: Option<String>,
}

fn is_false(v: &bool) -> bool {
    !*v
}

/// Somebody who may see the ship, as long as they remain known (on the roster, in the tribe, or explicitly shared by key).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Share {
    /// Their key, so that somebody else who gets their alias does not see the ship.
    pub npub: String,
    /// Until when, in seconds since 1970.
    pub until_s: u64,
    /// Whether they may fly it as well, and what their missions may do besides that.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fly: Option<Vec<Right>>,
    /// True when the owner shared directly by raw npub/hex pubkey outside `roster.toml` and `members.json`.
    #[serde(default, skip_serializing_if = "is_false")]
    pub direct: bool,
}

fn default_send_rate_limit() -> u32 {
    DEFAULT_SEND_RATE_LIMIT_PER_MIN
}

impl CommsConfig {
    /// Builds a default `CommsConfig` rooted under `base_dir` with explicit `relays`.
    pub fn default_in(base_dir: &Path, name: Option<String>, relays: Vec<String>) -> Self {
        let comms_dir = base_dir.join("comms");
        let resolved_relays = if relays.is_empty() {
            DEFAULT_STARTER_RELAYS
                .iter()
                .map(|s| (*s).to_owned())
                .collect()
        } else {
            relays
        };
        Self {
            name,
            key_path: comms_dir.join("nostr.nsec.key"),
            relays: resolved_relays,
            inbox_path: comms_dir.join("inbox.ndjson"),
            dedup_path: comms_dir.join("seen_rumors.json"),
            cursor_path: comms_dir.join("inbox_cursor.json"),
            rate_limit_path: comms_dir.join("send_rate_limit.json"),
            max_sends_per_min_per_recipient: DEFAULT_SEND_RATE_LIMIT_PER_MIN,
            fanout_pace_ms: 0,
            wake: WakePolicy::default(),
            shares: Vec::new(),
            chain_node: None,
        }
    }

    /// Loads `CommsConfig` from `path`.
    pub fn load(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("reading comms config {}", path.display()))?;
        let cfg: Self = toml::from_str(&raw)
            .with_context(|| format!("parsing comms config {}", path.display()))?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Acquires an exclusive sibling `.lock` file beside `path` to serialize read-modify-write
    /// updates across concurrent processes.
    pub fn lock(path: &Path) -> Result<std::fs::File> {
        gmind_mission::ghost_world::lock_sibling_file(path)
            .with_context(|| format!("locking comms config {}", path.display()))
    }

    fn save_unlocked(&self, path: &Path) -> Result<()> {
        self.validate()?;
        let text = toml::to_string_pretty(self).context("serializing comms config")?;
        gmind_mission::ghost_world::atomic_write_file(path, text.as_bytes())
            .with_context(|| format!("writing comms config {}", path.display()))
    }

    /// Saves `CommsConfig` to `path` as TOML under a sibling `.lock`, creating parent directories
    /// if needed.
    pub fn save(&self, path: &Path) -> Result<()> {
        let _locked = Self::lock(path)?;
        self.save_unlocked(path)
    }

    /// Atomically loads, modifies, validates, and saves `CommsConfig` at `path` under a sibling
    /// `.lock` file.
    pub fn edit<R>(path: &Path, change: impl FnOnce(&mut Self) -> Result<R>) -> Result<R> {
        let _locked = Self::lock(path)?;
        let mut cfg = Self::load(path)?;
        let out = change(&mut cfg)?;
        cfg.save_unlocked(path)?;
        Ok(out)
    }

    /// Validates relay URLs and quiet-hours syntax.
    pub fn validate(&self) -> Result<()> {
        for r in &self.relays {
            let trimmed = r.trim();
            if !(trimmed.starts_with("wss://") || trimmed.starts_with("ws://")) {
                bail!("invalid Nostr relay URL \"{r}\" (must start with wss:// or ws://)");
            }
        }
        if let Some(ref qh) = self.wake.quiet_hours_utc {
            parse_quiet_hours_window(qh)?;
        }
        Ok(())
    }
}

/// Returns the default gmind config root directory (`~/.config/gmind`, `%LOCALAPPDATA%\gmind`, etc.).
pub fn default_gmind_config_dir() -> Result<PathBuf> {
    #[cfg(target_os = "macos")]
    {
        let home = std::env::var_os("HOME").context("HOME is not set")?;
        Ok(PathBuf::from(home)
            .join("Library")
            .join("Application Support")
            .join("gmind"))
    }
    #[cfg(target_os = "windows")]
    {
        let base = std::env::var_os("LOCALAPPDATA")
            .or_else(|| std::env::var_os("APPDATA"))
            .context("LOCALAPPDATA is not set")?;
        Ok(PathBuf::from(base).join("gmind"))
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME")
            && !xdg.is_empty()
        {
            return Ok(PathBuf::from(xdg).join("gmind"));
        }
        let home = std::env::var_os("HOME").context("HOME is not set")?;
        Ok(PathBuf::from(home).join(".config").join("gmind"))
    }
}

/// Returns the default path for local `comms.toml` (honoring `GMIND_COMMS`).
pub fn default_comms_config_path() -> Result<PathBuf> {
    if let Ok(override_path) = std::env::var("GMIND_COMMS")
        && !override_path.trim().is_empty()
    {
        return Ok(PathBuf::from(override_path));
    }
    Ok(default_gmind_config_dir()?.join("comms.toml"))
}

/// Current Unix timestamp in seconds.
pub fn now_unix_secs() -> u64 {
    now_unix_ms() / 1_000
}

pub(crate) fn now_unix_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |since| since.as_millis() as u64)
}

fn parse_hhmm(s: &str) -> Result<u32> {
    let (h_str, m_str) = s
        .trim()
        .split_once(':')
        .with_context(|| format!("invalid HH:MM time \"{s}\""))?;
    let h: u32 = h_str
        .parse()
        .with_context(|| format!("invalid hour in \"{s}\""))?;
    let m: u32 = m_str
        .parse()
        .with_context(|| format!("invalid minute in \"{s}\""))?;
    if h >= 24 || m >= 60 {
        bail!("time out of range in \"{s}\" (expected 00:00..23:59)");
    }
    Ok(h * 60 + m)
}

fn parse_quiet_hours_window(window: &str) -> Result<(u32, u32)> {
    let (start_s, end_s) = window
        .trim()
        .split_once('-')
        .with_context(|| format!("quiet_hours_utc \"{window}\" must be \"HH:MM-HH:MM\""))?;
    Ok((parse_hhmm(start_s)?, parse_hhmm(end_s)?))
}

fn is_within_quiet_hours_utc(window: &str, now_unix_s: u64) -> bool {
    let Ok((start_m, end_m)) = parse_quiet_hours_window(window) else {
        return false;
    };
    let minute_of_day = ((now_unix_s / 60) % (24 * 60)) as u32;
    if start_m == end_m {
        return false;
    }
    if start_m < end_m {
        minute_of_day >= start_m && minute_of_day < end_m
    } else {
        // Wraps across midnight UTC (e.g. 23:00-07:00).
        minute_of_day >= start_m || minute_of_day < end_m
    }
}

fn message_mentions_receiver(
    body: &str,
    local_name: Option<&str>,
    mention_tokens: &[String],
) -> bool {
    let lower_body = body.to_ascii_lowercase();
    let mut needles: Vec<String> = mention_tokens
        .iter()
        .map(|t| t.trim().to_ascii_lowercase())
        .filter(|t| !t.is_empty())
        .collect();
    if let Some(name) = local_name.map(str::trim).filter(|s| !s.is_empty()) {
        let lower_name = name.to_ascii_lowercase();
        needles.push(format!("@{lower_name}"));
        needles.push(lower_name);
    }
    needles.iter().any(|needle| {
        if needle.starts_with('@') {
            lower_body.contains(needle.as_str())
        } else {
            lower_body
                .split(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '-')
                .any(|tok| tok == needle)
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wake_policy_enforces_modes_peer_overrides_mentions_and_quiet_hours() {
        let mut policy = WakePolicy::default();
        // Default mode is Humans: wakes for human, suppresses for agent.
        assert!(matches!(
            policy.evaluate("alice", PeerKind::Human, "hello", Some("bob"), 12 * 3600),
            WakeDecision::Wake {
                effective_mode: WakeMode::Humans
            }
        ));
        assert!(matches!(
            policy.evaluate("scout-bot", PeerKind::Agent, "hello", Some("bob"), 12 * 3600),
            WakeDecision::Suppress { .. }
        ));

        // Per-peer override can allow a specific agent or mute a specific human.
        policy.peers.insert("scout-bot".into(), WakeMode::Always);
        policy.peers.insert("chatty-human".into(), WakeMode::Never);
        policy.peers.insert("planner".into(), WakeMode::Mentions);
        assert!(matches!(
            policy.evaluate("scout-bot", PeerKind::Agent, "ping", Some("bob"), 12 * 3600),
            WakeDecision::Wake {
                effective_mode: WakeMode::Always
            }
        ));
        assert!(matches!(
            policy.evaluate("chatty-human", PeerKind::Human, "hey", Some("bob"), 12 * 3600),
            WakeDecision::Suppress { .. }
        ));
        assert!(matches!(
            policy.evaluate("planner", PeerKind::Agent, "status update", Some("bob"), 12 * 3600),
            WakeDecision::Suppress { .. }
        ));
        assert!(matches!(
            policy.evaluate("planner", PeerKind::Agent, "hey @bob check belt", Some("bob"), 12 * 3600),
            WakeDecision::Wake {
                effective_mode: WakeMode::Mentions
            }
        ));

        // Overnight quiet hours (23:00-07:00 UTC) suppress even Always mode.
        policy.quiet_hours_utc = Some("23:00-07:00".into());
        assert!(matches!(
            policy.evaluate("scout-bot", PeerKind::Agent, "ping", Some("bob"), 23 * 3600 + 30 * 60),
            WakeDecision::Suppress { .. }
        ));
        assert!(matches!(
            policy.evaluate("scout-bot", PeerKind::Agent, "ping", Some("bob"), 2 * 3600),
            WakeDecision::Suppress { .. }
        ));
        assert!(matches!(
            policy.evaluate("scout-bot", PeerKind::Agent, "ping", Some("bob"), 8 * 3600),
            WakeDecision::Wake { .. }
        ));
    }

    #[test]
    fn comms_config_round_trips_and_rejects_bad_relay_urls() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("comms.toml");
        let cfg = CommsConfig::default_in(dir.path(), Some("pilot-a".into()), Vec::new());
        cfg.save(&path).unwrap();
        let loaded = CommsConfig::load(&path).unwrap();
        assert_eq!(loaded, cfg);

        let mut bad = cfg;
        bad.relays.push("https://not-a-ws-relay.example".into());
        assert!(bad.validate().is_err());

        // Concurrent edits serialize cleanly under comms.toml.lock without dropping relays.
        let threads: Vec<_> = (0..6)
            .map(|i| {
                let p = path.clone();
                std::thread::spawn(move || {
                    CommsConfig::edit(&p, |c| {
                        c.relays.push(format!("wss://relay-{i}.example"));
                        Ok(())
                    })
                    .unwrap();
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        let final_cfg = CommsConfig::load(&path).unwrap();
        for i in 0..6 {
            assert!(
                final_cfg.relays.contains(&format!("wss://relay-{i}.example")),
                "missing relay-{i} in {:?}",
                final_cfg.relays
            );
        }
        assert!(path.with_file_name("comms.toml.lock").exists());
    }

    #[test]
    fn relay_sets_distinguish_starter_legacy_custom_and_lossy() {
        let dir = tempfile::tempdir().unwrap();
        let fresh = CommsConfig::default_in(dir.path(), None, Vec::new());
        assert!(is_default_starter_relays(&fresh.relays));
        assert!(!is_legacy_starter_relays(&fresh.relays));

        let custom = CommsConfig::default_in(dir.path(), None, vec!["wss://relay.tribe.example".into()]);
        assert!(!is_default_starter_relays(&custom.relays));
        assert!(!is_legacy_starter_relays(&custom.relays));

        let legacy = vec![
            "wss://OFFCHAIN.PUB/".into(),
            "wss://nos.lol".into(),
            "wss://relay.primal.net/".into(),
        ];
        assert!(is_legacy_starter_relays(&legacy));
        assert!(!is_default_starter_relays(&legacy));

        // Known lossy relays are disjoint from starter and candidate relays.
        assert!(is_known_lossy_relay("wss://relay.damus.io/"));
        assert!(is_known_lossy_relay("WSS://RELAY.NOSTR.NET"));
        assert!(!is_known_lossy_relay("wss://relay.primal.net"));
        for url in DEFAULT_STARTER_RELAYS.iter().chain(CANDIDATE_RELAYS.iter()) {
            assert!(!is_known_lossy_relay(url), "candidate {url} must not be in KNOWN_LOSSY_RELAYS");
        }
    }
}

//! Periodic HTTPS JSON fetcher (`[[fetch]]` in `overlay.toml`) with optional NIP-98 request
//! signing using the local comms Nostr key.
//!
//! Files are strictly confined inside the directory containing `overlay.toml`, bounded to
//! [`MAX_FETCH_BYTES`], validated as JSON, and written atomically via `atomic_write_file`.
//! Authorization and ETag headers are passed to `curl` over stdin (`--config -`) rather than
//! command-line arguments.

use crate::config::{CommsConfig, now_unix_secs};
use crate::load_nostr_keys;
use anyhow::{Context, Result, bail, ensure};
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use gmind_mission::ghost_world::atomic_write_file;
use gmind_mission::{FetchEntry, MIN_FETCH_INTERVAL_S, load_overlay_from};
use nostr::prelude::{Event, EventBuilder, FinalizeEvent, Keys, Kind, PublicKey, Tag};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::path::{Component, Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::process::Command;
use tokio::time::Instant;

/// Maximum accepted unpacked response body size (8 MiB, covering 2.6 to 2.8 MB unpacked duel tables).
pub const MAX_FETCH_BYTES: usize = 8 * 1024 * 1024;
/// How often the fetch task checks `overlay.toml` mtime for added, changed, or removed `[[fetch]]` entries.
const OVERLAY_POLL: Duration = Duration::from_secs(5);
/// Maximum exponential backoff cap on repeated fetch failures.
const MAX_BACKOFF_S: u64 = 600;
static FETCH_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempFileGuard(PathBuf);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Result of one conditional HTTP GET request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FetchOutcome {
    Updated { etag: Option<String>, bytes: usize },
    NotModified,
}

/// Validates that `file` is a safe relative path confined inside `overlay_dir` (no `..`, root, or
/// Windows drive prefix) and returns its resolved path.
pub fn validate_fetch_target(overlay_dir: &Path, file: &str) -> Result<PathBuf> {
    let trimmed = file.trim();
    ensure!(!trimmed.is_empty(), "fetch.file cannot be empty");
    let rel = Path::new(trimmed);
    ensure!(!rel.is_absolute(), "fetch.file \"{trimmed}\" must be relative to overlay.toml");
    let mut clean = PathBuf::new();
    for comp in rel.components() {
        match comp {
            Component::Normal(part) => clean.push(part),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                bail!("fetch.file \"{trimmed}\" cannot escape overlay.toml's directory");
            }
        }
    }
    ensure!(!clean.as_os_str().is_empty(), "fetch.file \"{trimmed}\" must name a file");
    Ok(overlay_dir.join(clean))
}

/// Validates that `url` uses `https://` (or loopback `http://` in unit tests) and contains no
/// control characters, whitespace, or quotes that could alter `curl --config -` lines.
pub fn validate_fetch_url(url: &str) -> Result<()> {
    let trimmed = url.trim();
    ensure!(!trimmed.is_empty(), "fetch.url cannot be empty");
    ensure!(
        !trimmed.chars().any(|c| c.is_control() || c.is_whitespace() || c == '"' || c == '\\'),
        "fetch.url contains unsupported whitespace, quote, or control characters"
    );
    let ok_scheme = trimmed.starts_with("https://")
        || (cfg!(test)
            && (trimmed.starts_with("http://127.0.0.1:") || trimmed.starts_with("http://localhost:")));
    ensure!(ok_scheme, "fetch.url must use https:// (got \"{trimmed}\")");
    Ok(())
}

/// Maximum accepted NIP-98 `Authorization` header length (16 KiB) before base64 decoding.
const MAX_NIP98_HEADER_BYTES: usize = 16 * 1024;

/// Verified identity extracted from a NIP-98 (`kind: 27235`) `Authorization: Nostr <base64>` header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedNip98 {
    pub pubkey: PublicKey,
    pub pubkey_hex: String,
    pub created_at: u64,
    pub event_id: String,
}

/// Validates and normalizes a 64-character hexadecimal SHA-256 digest for NIP-98 `payload` tags.
pub fn validate_payload_sha256(hex: &str) -> Result<String> {
    let trimmed = hex.trim();
    ensure!(
        trimmed.len() == 64 && trimmed.bytes().all(|b| b.is_ascii_hexdigit()),
        "payload_sha256 must be exactly 64 hex characters"
    );
    Ok(trimmed.to_ascii_lowercase())
}

/// Builds a NIP-98 (`kind: 27235`) `Authorization: Nostr <base64>` header value for `method` + `url`.
pub fn nip98_auth_header(keys: &Keys, url: &str, method: &str) -> Result<String> {
    nip98_auth_header_with_payload(keys, url, method, None)
}

/// Builds a NIP-98 (`kind: 27235`) `Authorization: Nostr <base64>` header value for `method` + `url`,
/// optionally attaching the standard `["payload", "<hex-sha256>"]` body digest tag.
pub fn nip98_auth_header_with_payload(
    keys: &Keys,
    url: &str,
    method: &str,
    payload_sha256: Option<&str>,
) -> Result<String> {
    let trimmed_url = url.trim();
    ensure!(!trimmed_url.is_empty(), "NIP-98 url cannot be empty");
    ensure!(
        !trimmed_url.chars().any(|c| c.is_control() || c.is_whitespace()),
        "NIP-98 url cannot contain whitespace or control characters"
    );
    let method_upper = method.trim().to_ascii_uppercase();
    ensure!(
        !method_upper.is_empty() && method_upper.bytes().all(|b| b.is_ascii_uppercase()),
        "NIP-98 method must be a non-empty ASCII HTTP method (got \"{method}\")"
    );
    let mut tags = vec![
        Tag::parse(["u", trimmed_url]).context("building NIP-98 u tag")?,
        Tag::parse(["method", method_upper.as_str()]).context("building NIP-98 method tag")?,
    ];
    if let Some(hex) = payload_sha256 {
        let digest = validate_payload_sha256(hex)?;
        tags.push(Tag::parse(["payload", digest.as_str()]).context("building NIP-98 payload tag")?);
    }
    let event = EventBuilder::new(Kind::HttpAuth, "")
        .tags(tags)
        .finalize(keys)
        .context("signing NIP-98 HTTP auth event")?;
    let json = serde_json::to_string(&event).context("serializing NIP-98 HTTP auth event")?;
    let encoded = STANDARD.encode(json.as_bytes());
    Ok(format!("Nostr {encoded}"))
}

/// Verifies a NIP-98 (`kind: 27235`) `Authorization: Nostr <base64>` header against the current UTC clock.
pub fn verify_nip98_auth_header(
    header: &str,
    expected_url: &str,
    expected_method: &str,
    expected_payload_sha256: Option<&str>,
    max_age_s: u64,
) -> Result<VerifiedNip98> {
    verify_nip98_auth_header_at(
        header,
        expected_url,
        expected_method,
        expected_payload_sha256,
        max_age_s,
        now_unix_secs(),
    )
}

/// Verifies a NIP-98 (`kind: 27235`) `Authorization: Nostr <base64>` header at `now_s`.
pub fn verify_nip98_auth_header_at(
    header: &str,
    expected_url: &str,
    expected_method: &str,
    expected_payload_sha256: Option<&str>,
    max_age_s: u64,
    now_s: u64,
) -> Result<VerifiedNip98> {
    let trimmed = header.trim();
    ensure!(
        trimmed.len() <= MAX_NIP98_HEADER_BYTES,
        "NIP-98 Authorization header exceeds {MAX_NIP98_HEADER_BYTES} bytes"
    );
    let Some((scheme, token)) = trimmed.split_once(' ') else {
        bail!("NIP-98 Authorization header must start with \"Nostr \"");
    };
    ensure!(
        scheme.eq_ignore_ascii_case("Nostr"),
        "NIP-98 Authorization scheme must be \"Nostr\""
    );
    let token = token.trim();
    ensure!(
        !token.is_empty() && !token.chars().any(char::is_whitespace),
        "NIP-98 Authorization payload is empty or malformed"
    );
    let raw = STANDARD.decode(token).context("decoding base64 NIP-98 event")?;
    let event: Event = serde_json::from_slice(&raw).context("parsing NIP-98 Nostr event JSON")?;
    event.verify().context("verifying NIP-98 event signature")?;
    ensure!(
        event.kind == Kind::HttpAuth,
        "NIP-98 event kind must be 27235 (got {})",
        event.kind.as_u16()
    );
    ensure!(event.content.is_empty(), "NIP-98 event content must be empty");

    let created_at = event.created_at.as_secs();
    ensure!(
        now_s.abs_diff(created_at) <= max_age_s,
        "NIP-98 event timestamp {created_at} outside +/-{max_age_s} s window around {now_s}"
    );

    let single_tag = |name: &str| -> Result<Option<&str>> {
        let mut found: Option<&str> = None;
        for tag in event.tags.iter() {
            let slice = tag.as_slice();
            if slice.first().map(String::as_str) == Some(name) {
                let value = slice.get(1).map(String::as_str).unwrap_or("");
                ensure!(found.is_none(), "NIP-98 event contains duplicate \"{name}\" tag");
                found = Some(value);
            }
        }
        Ok(found)
    };

    let url_tag = single_tag("u")?.context("NIP-98 event missing \"u\" tag")?;
    ensure!(
        url_tag == expected_url,
        "NIP-98 \"u\" tag mismatch (got \"{url_tag}\", expected \"{expected_url}\")"
    );

    let method_tag = single_tag("method")?.context("NIP-98 event missing \"method\" tag")?;
    ensure!(
        method_tag.eq_ignore_ascii_case(expected_method),
        "NIP-98 \"method\" tag mismatch (got \"{method_tag}\", expected \"{expected_method}\")"
    );

    let payload_tag = single_tag("payload")?;
    if let Some(expected_hex) = expected_payload_sha256 {
        let expected_norm = validate_payload_sha256(expected_hex)?;
        let got = payload_tag.context("NIP-98 event missing \"payload\" tag")?;
        let got_norm = validate_payload_sha256(got).context("invalid NIP-98 \"payload\" tag")?;
        ensure!(
            got_norm == expected_norm,
            "NIP-98 \"payload\" digest mismatch"
        );
    }

    Ok(VerifiedNip98 {
        pubkey: event.pubkey,
        pubkey_hex: event.pubkey.to_hex(),
        created_at,
        event_id: event.id.to_hex(),
    })
}

fn curl_config_escape(value: &str) -> String {
    value.replace('\\', "\\\\").replace('"', "\\\"")
}

fn extract_etag(headers_raw: &str) -> Option<String> {
    headers_raw.lines().rev().find_map(|line| {
        let (name, value) = line.split_once(':')?;
        name.trim()
            .eq_ignore_ascii_case("etag")
            .then(|| value.trim().to_owned())
            .filter(|v| !v.is_empty())
    })
}

/// Executes one HTTPS GET via `curl` (passing headers over stdin `--config -`), validates JSON and
/// size bounds, and atomically writes `dest` on HTTP 200 (leaving `dest` untouched on HTTP 304).
pub async fn fetch_once(
    url: &str,
    dest: &Path,
    etag: Option<&str>,
    keys: Option<&Keys>,
) -> Result<FetchOutcome> {
    validate_fetch_url(url)?;
    let url = url.trim();

    let mut cfg_stdin = String::from("header = \"Accept: application/json\"\nheader = \"User-Agent: gmind-fetch\"\n");
    if let Some(tag) = etag.map(str::trim).filter(|t| !t.is_empty() && !t.chars().any(char::is_control)) {
        cfg_stdin.push_str(&format!("header = \"If-None-Match: {}\"\n", curl_config_escape(tag)));
    }
    if let Some(keys) = keys {
        let auth = nip98_auth_header(keys, url, "GET")?;
        cfg_stdin.push_str(&format!("header = \"Authorization: {}\"\n", curl_config_escape(&auth)));
    }

    let seq = FETCH_SEQ.fetch_add(1, Ordering::Relaxed);
    let hdr_guard = TempFileGuard(std::env::temp_dir().join(format!(
        "gmind_fetch_hdr_{}_{}_{}.txt",
        std::process::id(),
        crate::config::now_unix_ms(),
        seq
    )));
    // Intentionally omit `-L` so redirects never forward NIP-98 Authorization headers or leave HTTPS.
    let mut cmd = Command::new("curl");
    cmd.args([
        "-sS",
        "--compressed",
        "--connect-timeout",
        "10",
        "--max-time",
        "20",
        "--max-filesize",
        &MAX_FETCH_BYTES.to_string(),
        "--config",
        "-",
        "-D",
    ])
    .arg(&hdr_guard.0)
    .args(["-w", "\n%{http_code}", "--", url])
    .kill_on_drop(true)
    .stdin(Stdio::piped())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped());
    #[cfg(windows)]
    {
        cmd.creation_flags(gmind_mission::ghost_world::WINDOWS_CREATE_NO_WINDOW);
    }

    let mut child = cmd.spawn().context("starting `curl` for overlay [[fetch]]")?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(cfg_stdin.as_bytes()).await?;
    }
    let mut stdout_pipe = child.stdout.take().context("missing curl stdout pipe")?;
    let mut stderr_pipe = child.stderr.take().context("missing curl stderr pipe")?;
    let stdout_cap = MAX_FETCH_BYTES + 256;
    let read_out = async move {
        let mut buf = Vec::new();
        let mut limited = (&mut stdout_pipe).take((stdout_cap + 1) as u64);
        limited.read_to_end(&mut buf).await?;
        Ok::<Vec<u8>, std::io::Error>(buf)
    };
    let read_err = async move {
        let mut buf = Vec::new();
        let mut limited = (&mut stderr_pipe).take(16 * 1024);
        limited.read_to_end(&mut buf).await?;
        Ok::<Vec<u8>, std::io::Error>(buf)
    };
    let (stdout_res, stderr_res) = tokio::join!(read_out, read_err);
    let stdout = stdout_res.context("reading `curl` stdout")?;
    let stderr_bytes = stderr_res.context("reading `curl` stderr")?;
    if stdout.len() > stdout_cap {
        let _ = child.kill().await;
        let _ = child.wait().await;
        bail!("response body exceeds {} byte limit", MAX_FETCH_BYTES);
    }
    let status_exit = child.wait().await.context("waiting for `curl`")?;
    let headers_raw = std::fs::read_to_string(&hdr_guard.0).unwrap_or_default();
    drop(hdr_guard);

    if !status_exit.success() {
        let stderr = String::from_utf8_lossy(&stderr_bytes).trim().to_owned();
        bail!("curl failed ({status_exit}): {stderr}");
    }
    let split = stdout
        .iter()
        .rposition(|&b| b == b'\n')
        .context("missing HTTP status marker from curl")?;
    let body = &stdout[..split];
    let code_str = std::str::from_utf8(&stdout[split + 1..])
        .unwrap_or("")
        .trim();
    let status: u16 = code_str
        .parse()
        .with_context(|| format!("invalid HTTP status \"{code_str}\" from curl"))?;

    match status {
        304 => Ok(FetchOutcome::NotModified),
        200 => {
            ensure!(
                body.len() <= MAX_FETCH_BYTES,
                "response body {} bytes exceeds {} byte limit",
                body.len(),
                MAX_FETCH_BYTES
            );
            let _: Value = serde_json::from_slice(body).context("fetched response is not valid JSON")?;
            if let Some(parent) = dest.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)?;
            }
            atomic_write_file(dest, body).with_context(|| format!("writing {}", dest.display()))?;
            Ok(FetchOutcome::Updated {
                etag: extract_etag(&headers_raw),
                bytes: body.len(),
            })
        }
        401 => {
            let preview: String = String::from_utf8_lossy(body).trim().chars().take(200).collect();
            if keys.is_some() {
                bail!("HTTP 401 (check local clock skew within 60 s NIP-98 window or key allowlist): {preview}");
            }
            bail!("HTTP 401: {preview}");
        }
        other => {
            let preview: String = String::from_utf8_lossy(body).trim().chars().take(200).collect();
            bail!("HTTP {other}: {preview}");
        }
    }
}

#[derive(Default)]
struct EntryState {
    etag: Option<String>,
    next_due: Option<Instant>,
    consecutive_errors: u32,
    last_error: Option<String>,
    ever_ok: bool,
}

/// Watches `overlay_path` for `[[fetch]]` entries (hot-reloading when `overlay.toml` changes) and
/// refreshes each entry atomically inside `overlay.toml`'s directory.
pub async fn run_fetch_loop(
    comms_config: PathBuf,
    overlay_path: PathBuf,
    tell: impl Fn(&str, Value, &str),
) {
    let overlay_dir = overlay_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    let mut overlay_mtime: Option<SystemTime> = None;
    let mut entries: Vec<FetchEntry> = Vec::new();
    let mut states: HashMap<(String, String, bool, u64), EntryState> = HashMap::new();
    let mut last_overlay_check: Option<Instant> = None;

    loop {
        if last_overlay_check.is_none_or(|at| at.elapsed() >= OVERLAY_POLL) {
            last_overlay_check = Some(Instant::now());
            let mtime = std::fs::metadata(&overlay_path).ok().and_then(|m| m.modified().ok());
            if mtime != overlay_mtime {
                overlay_mtime = mtime;
                if let Ok(ov) = load_overlay_from(&overlay_path) {
                    entries = ov.fetch;
                    states.retain(|(u, f, s, ev), _| {
                        entries
                            .iter()
                            .any(|e| &e.url == u && &e.file == f && e.sign == *s && e.every_s == *ev)
                    });
                }
            }
        }

        if entries.is_empty() {
            tokio::time::sleep(OVERLAY_POLL).await;
            continue;
        }

        let now = Instant::now();
        let mut next_wake = now + OVERLAY_POLL;
        for entry in &entries {
            let key = (entry.url.clone(), entry.file.clone(), entry.sign, entry.every_s);
            let state = states.entry(key).or_default();
            if let Some(due) = state.next_due
                && now < due
            {
                next_wake = next_wake.min(due);
                continue;
            }
            let base_s = entry.every_s.max(MIN_FETCH_INTERVAL_S);
            let result: Result<FetchOutcome> = async {
                let dest = validate_fetch_target(&overlay_dir, &entry.file)?;
                let keys = if entry.sign {
                    let cfg = CommsConfig::load(&comms_config)
                        .with_context(|| format!("loading comms config {} for signed fetch", comms_config.display()))?;
                    Some(load_nostr_keys(&cfg.key_path)?)
                } else {
                    None
                };
                fetch_once(&entry.url, &dest, state.etag.as_deref(), keys.as_ref()).await
            }
            .await;

            match result {
                Ok(FetchOutcome::Updated { etag, bytes }) => {
                    state.etag = etag;
                    state.consecutive_errors = 0;
                    let recovered = state.last_error.take().is_some();
                    if recovered || !state.ever_ok {
                        state.ever_ok = true;
                        let verb = if recovered { "recovered" } else { "loaded" };
                        let words = format!("fetch {verb} for {} ({bytes} bytes)", entry.file);
                        tell("fetch_ok", json!({"file": entry.file, "bytes": bytes}), &words);
                    }
                    let due = Instant::now() + Duration::from_secs(base_s);
                    state.next_due = Some(due);
                    next_wake = next_wake.min(due);
                }
                Ok(FetchOutcome::NotModified) => {
                    state.consecutive_errors = 0;
                    let recovered = state.last_error.take().is_some();
                    if recovered || !state.ever_ok {
                        state.ever_ok = true;
                        let verb = if recovered { "recovered" } else { "loaded" };
                        let words = format!("fetch {verb} for {} (not modified)", entry.file);
                        tell("fetch_ok", json!({"file": entry.file, "not_modified": true}), &words);
                    }
                    let due = Instant::now() + Duration::from_secs(base_s);
                    state.next_due = Some(due);
                    next_wake = next_wake.min(due);
                }
                Err(err) => {
                    let msg = format!("{err:#}");
                    state.consecutive_errors = state.consecutive_errors.saturating_add(1);
                    if state.last_error.as_deref() != Some(msg.as_str()) {
                        state.last_error = Some(msg.clone());
                        let words = format!("fetch failed for {}: {msg}", entry.file);
                        tell("fetch_error", json!({"file": entry.file, "error": msg}), &words);
                    }
                    let shift = (state.consecutive_errors - 1).min(5);
                    let wait_s = (MIN_FETCH_INTERVAL_S.saturating_mul(1u64 << shift)).min(base_s.max(MAX_BACKOFF_S));
                    let due = Instant::now() + Duration::from_secs(wait_s);
                    state.next_due = Some(due);
                    next_wake = next_wake.min(due);
                }
            }
        }
        tokio::time::sleep_until(next_wake).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[test]
    fn validates_relative_targets_and_https_urls() {
        let dir = Path::new("/tmp/gmind-overlay-dir");
        assert_eq!(validate_fetch_target(dir, "duel-policy.json").unwrap(), dir.join("duel-policy.json"));
        assert_eq!(validate_fetch_target(dir, "sub/a.json").unwrap(), dir.join("sub/a.json"));
        assert!(validate_fetch_target(dir, "../escape.json").is_err());
        assert!(validate_fetch_target(dir, "/etc/passwd").is_err());
        assert!(validate_fetch_target(dir, "").is_err());

        assert!(validate_fetch_url("https://example.invalid/private/v1/duel.json").is_ok());
        assert!(validate_fetch_url("http://example.invalid/a.json").is_err());
        assert!(validate_fetch_url("https://example.invalid/a\nb").is_err());
        assert!(validate_fetch_url("https://example.invalid/a\"b").is_err());
    }

    #[tokio::test]
    async fn fetch_once_signs_nip98_verifies_etag_304_and_handles_401_clock_hint() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let url = format!("http://{addr}/private/v1/duel.json");
        let keys = Keys::generate();
        let expected_pubkey = keys.public_key();
        let expected_url = url.clone();

        let server = tokio::spawn(async move {
            // Request 1: expect valid NIP-98 header -> 200 JSON + ETag.
            // Request 2: expect If-None-Match: "v1" -> 304 Not Modified.
            // Request 3: return 401 -> check clock-skew hint.
            for step in 0..3 {
                let (mut sock, _) = listener.accept().await.unwrap();
                let mut buf = vec![0u8; 8192];
                let n = sock.read(&mut buf).await.unwrap();
                let req = String::from_utf8_lossy(&buf[..n]);
                let auth = req
                    .lines()
                    .find_map(|l| l.strip_prefix("Authorization: ").or_else(|| l.strip_prefix("authorization: ")))
                    .expect("Authorization header missing")
                    .trim();
                let b64 = auth.strip_prefix("Nostr ").expect("expected Nostr scheme");
                let raw = STANDARD.decode(b64).expect("valid base64");
                let ev_json: Value = serde_json::from_slice(&raw).expect("valid json");
                assert_eq!(ev_json["kind"], 27235);
                assert_eq!(ev_json["content"], "");
                let ev: nostr::prelude::Event = serde_json::from_slice(&raw).expect("valid nostr event");
                assert!(ev.verify().is_ok());
                assert_eq!(ev.kind, Kind::HttpAuth);
                assert_eq!(ev.pubkey, expected_pubkey);
                assert!(ev.tags.iter().any(|t| t.as_slice() == ["u", expected_url.as_str()]));
                assert!(ev.tags.iter().any(|t| t.as_slice() == ["method", "GET"]));

                let resp: String = match step {
                    0 => "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nETag: \"v1\"\r\nContent-Length: 11\r\n\r\n{\"ok\":true}".into(),
                    1 => {
                        assert!(req.contains("If-None-Match: \"v1\"") || req.contains("if-none-match: \"v1\""));
                        "HTTP/1.1 304 Not Modified\r\nETag: \"v1\"\r\nContent-Length: 0\r\n\r\n".into()
                    }
                    _ => "HTTP/1.1 401 Unauthorized\r\nContent-Length: 12\r\n\r\nstale clock!".into(),
                };
                sock.write_all(resp.as_bytes()).await.unwrap();
            }
        });

        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("duel.json");

        let first = fetch_once(&url, &dest, None, Some(&keys)).await.unwrap();
        assert_eq!(
            first,
            FetchOutcome::Updated {
                etag: Some("\"v1\"".into()),
                bytes: 11,
            }
        );
        assert_eq!(std::fs::read_to_string(&dest).unwrap(), "{\"ok\":true}");

        let second = fetch_once(&url, &dest, Some("\"v1\""), Some(&keys)).await.unwrap();
        assert_eq!(second, FetchOutcome::NotModified);

        let third = fetch_once(&url, &dest, None, Some(&keys)).await.unwrap_err().to_string();
        assert!(third.contains("401") && third.contains("clock skew"), "{third}");

        server.await.unwrap();
    }

    #[tokio::test]
    async fn fetch_once_rejects_invalid_json_without_touching_dest() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let url = format!("http://{addr}/broken.json");
        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = vec![0u8; 4096];
            let _ = sock.read(&mut buf).await.unwrap();
            let resp = "HTTP/1.1 200 OK\r\nContent-Length: 9\r\n\r\nnot-json!";
            sock.write_all(resp.as_bytes()).await.unwrap();
        });

        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("duel.json");
        std::fs::write(&dest, "{\"keep\":1}").unwrap();
        let err = fetch_once(&url, &dest, None, None).await.unwrap_err().to_string();
        assert!(err.contains("not valid JSON"), "{err}");
        assert_eq!(std::fs::read_to_string(&dest).unwrap(), "{\"keep\":1}");
        server.await.unwrap();
    }

    #[test]
    fn nip98_sign_and_verify_round_trip_and_rejects_mismatches() {
        let keys = Keys::generate();
        let url = "https://example.invalid/v1/ingest";
        let digest = "a".repeat(64);
        let header = nip98_auth_header_with_payload(&keys, url, "post", Some(&digest)).unwrap();
        let now = now_unix_secs();

        let verified = verify_nip98_auth_header_at(&header, url, "POST", Some(&digest), 60, now).unwrap();
        assert_eq!(verified.pubkey, keys.public_key());
        assert_eq!(verified.pubkey_hex, keys.public_key().to_hex());

        // Wrong URL, wrong method, wrong payload, or expired window must fail.
        assert!(verify_nip98_auth_header_at(&header, "https://example.invalid/v1/other", "POST", Some(&digest), 60, now).is_err());
        assert!(verify_nip98_auth_header_at(&header, url, "GET", Some(&digest), 60, now).is_err());
        let bad_digest = "b".repeat(64);
        assert!(verify_nip98_auth_header_at(&header, url, "POST", Some(&bad_digest), 60, now).is_err());
        assert!(verify_nip98_auth_header_at(&header, url, "POST", Some(&digest), 60, now + 120).is_err());
        assert!(verify_nip98_auth_header_at(&header, url, "POST", Some(&digest), 60, now.saturating_sub(120)).is_err());

        // GET without payload passes when expected_payload_sha256 is None, and fails when required.
        let get_header = nip98_auth_header(&keys, url, "GET").unwrap();
        assert!(verify_nip98_auth_header_at(&get_header, url, "GET", None, 60, now).is_ok());
        assert!(verify_nip98_auth_header_at(&get_header, url, "GET", Some(&digest), 60, now).is_err());

        // Non-hex payload rejected on sign.
        assert!(nip98_auth_header_with_payload(&keys, url, "POST", Some("not-a-sha256")).is_err());

        // Tampered base64 event rejected.
        let mut raw = STANDARD.decode(header.strip_prefix("Nostr ").unwrap()).unwrap();
        let mut ev: Value = serde_json::from_slice(&raw).unwrap();
        ev["content"] = json!("tampered");
        raw = serde_json::to_vec(&ev).unwrap();
        let tampered = format!("Nostr {}", STANDARD.encode(raw));
        assert!(verify_nip98_auth_header_at(&tampered, url, "POST", Some(&digest), 60, now).is_err());
    }
}

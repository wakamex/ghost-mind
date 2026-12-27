//! Opt-in release and rolling edge-build updater with strict SHA-256 verification.
//!
//! Both channels download from immutable GitHub Releases over HTTPS (`curl`, zero auth required)
//! and verify the downloaded archive against `SHA256SUMS`.
//!
//! - `UpdateChannel::Stable`: the latest release.
//! - `UpdateChannel::Edge`: the prerelease `edge-SHA` of the newest `main` commit that passed
//!   `release-eligibility.yml`, so that agents can pull emergency fixes minutes after push without
//!   a local Rust toolchain.
//! - Never auto-runs on startup; invoked strictly when the operator runs `gmind update`.

use gmind_mission::{
    AutoUpdateConfig, StagedAutoUpdate, SwapOptions, SwapReport, execute_daemon_swap, verify_staged_binary,
};
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Mutex, OnceLock};

/// Canonical GitHub repository hosting `gmind` releases and edge builds.
pub const DEFAULT_RELEASE_REPO: &str = "wakamex/ghost-mind";

/// What the tag of an edge build begins with; the commit's short SHA follows.
const EDGE_TAG: &str = "edge-";

/// Update channel selected by the operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UpdateChannel {
    Stable,
    Edge,
}

/// Metadata returned by `check_for_update`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpdateCheck {
    pub channel: UpdateChannel,
    pub repo: String,
    pub target: String,
    pub current_version: String,
    pub current_sha: String,
    pub available_version: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub available_sha: Option<String>,
    pub update_available: bool,
    pub asset_name: String,
    pub download_url: String,
    pub sums_url: String,
}

/// Structured result returned by `run_update`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UpdateResult {
    pub check: UpdateCheck,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verified_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub installed_to: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub swap_report: Option<SwapReport>,
}

/// Maps the current binary's target triple / OS+arch to the release archive target label.
pub fn release_target_for_current_host() -> &'static str {
    let t = gmind_mission::BUILD_TARGET;
    if t.contains("windows") {
        "x86_64-pc-windows-msvc"
    } else if t.contains("apple-darwin") {
        "aarch64-apple-darwin"
    } else if t.contains("linux") {
        "x86_64-unknown-linux-gnu"
    } else if cfg!(target_os = "windows") {
        "x86_64-pc-windows-msvc"
    } else if cfg!(target_os = "macos") {
        "aarch64-apple-darwin"
    } else {
        "x86_64-unknown-linux-gnu"
    }
}

/// Parses a `SHA256SUMS` file into `filename -> lowercase_hex`.
pub fn parse_sha256sums(raw: &str) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let Some(hash) = parts.next() else {
            continue;
        };
        let Some(name_raw) = parts.next() else {
            continue;
        };
        if hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit()) {
            let name = name_raw.trim_start_matches('*');
            let base = Path::new(name)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(name);
            out.insert(base.to_owned(), hash.to_ascii_lowercase());
        }
    }
    out
}

/// Computes the lowercase hex SHA-256 digest of a local file.
pub fn sha256_file_hex(path: &Path) -> Result<String> {
    let mut f = std::fs::File::open(path)
        .with_context(|| format!("opening {} for SHA-256 verification", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{b:02x}");
    }
    Ok(hex)
}

/// Verifies `archive_path` against `SHA256SUMS` text, failing closed if missing or mismatched.
pub fn verify_archive_checksum(archive_path: &Path, sums_text: &str) -> Result<String> {
    let file_name = archive_path
        .file_name()
        .and_then(|n| n.to_str())
        .context("archive path has no valid UTF-8 filename")?;
    let sums = parse_sha256sums(sums_text);
    let expected = sums.get(file_name).with_context(|| {
        format!("SHA256SUMS has no entry for {file_name} (refusing unverified archive)")
    })?;
    let actual = sha256_file_hex(archive_path)?;
    if actual != *expected {
        bail!("SHA-256 mismatch for {file_name}: expected {expected}, got {actual}");
    }
    Ok(actual)
}

/// The edge prerelease of the newest commit that carries both the matching platform archive for
/// `target` and `SHA256SUMS`. Edge releases are published as soon as the Windows job passes, so
/// Linux and macOS skip newer Windows-only releases until their platform archive is uploaded.
pub fn newest_edge_release_for_target<'a>(releases: &'a Value, target: &str) -> Result<&'a Value> {
    releases
        .as_array()
        .into_iter()
        .flatten()
        .filter(|release| {
            release["prerelease"] == true
                && release["tag_name"].as_str().is_some_and(|tag| tag.starts_with(EDGE_TAG))
                && select_release_assets(release, target).is_ok()
        })
        .max_by_key(|release| release["created_at"].as_str())
        .with_context(|| format!("no edge build with an archive for {target} is published"))
}

/// The edge prerelease of the newest commit. One whose checks took longer is published after that of a later commit, so
/// `created_at`, the time of the commit, decides.
#[cfg(test)]
pub fn newest_edge_release(releases: &Value) -> Result<&Value> {
    releases
        .as_array()
        .into_iter()
        .flatten()
        .filter(|release| {
            release["prerelease"] == true
                && release["tag_name"].as_str().is_some_and(|tag| tag.starts_with(EDGE_TAG))
        })
        .max_by_key(|release| release["created_at"].as_str())
        .context("no edge build is published")
}

/// Selects the matching platform archive and `SHA256SUMS` asset URLs from a GitHub release's JSON.
pub fn select_release_assets(
    release_json: &Value,
    target: &str,
) -> Result<(String, String, String, String)> {
    let tag = release_json["tag_name"]
        .as_str()
        .context("GitHub release JSON missing tag_name")?
        .to_owned();
    let assets = release_json["assets"]
        .as_array()
        .context("GitHub release JSON missing assets array")?;
    let mut archive: Option<(String, String)> = None;
    let mut sums_url: Option<String> = None;
    for a in assets {
        let Some(name) = a["name"].as_str() else {
            continue;
        };
        let Some(url) = a["browser_download_url"].as_str() else {
            continue;
        };
        if name == "SHA256SUMS" {
            sums_url = Some(url.to_owned());
        } else if name.contains(target) && (name.ends_with(".zip") || name.ends_with(".tar.gz")) {
            archive = Some((name.to_owned(), url.to_owned()));
        }
    }
    let (archive_name, archive_url) = archive.with_context(|| {
        format!("release {tag} has no binary archive matching target {target}")
    })?;
    let sums = sums_url.with_context(|| {
        format!("release {tag} is missing SHA256SUMS (refusing unverified download)")
    })?;
    Ok((tag, archive_name, archive_url, sums))
}

/// Compares a release tag (e.g. `v0.2.2`) against the running package version (e.g. `0.2.1+abc`).
pub fn stable_tag_is_newer(tag: &str, current_version: &str) -> bool {
    let parse_ver = |s: &str| -> Option<(u64, u64, u64)> {
        let core = s
            .trim()
            .trim_start_matches('v')
            .split(['+', '-'])
            .next()?;
        let mut parts = core.split('.');
        let maj = parts.next()?.parse().ok()?;
        let min = parts.next()?.parse().ok()?;
        let pat = parts.next()?.parse().ok()?;
        Some((maj, min, pat))
    };
    match (parse_ver(tag), parse_ver(current_version)) {
        (Some(avail), Some(cur)) => avail > cur,
        _ => tag.trim_start_matches('v') != current_version.split('+').next().unwrap_or(""),
    }
}

/// Extracts the `gmind` / `gmind.exe` binary from a verified `.zip` or `.tar.gz` archive into `out_dir`.
pub fn extract_binary_from_archive(archive_path: &Path, out_dir: &Path) -> Result<PathBuf> {
    std::fs::create_dir_all(out_dir)?;
    let name_lower = archive_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if name_lower.ends_with(".zip") {
        let f = std::fs::File::open(archive_path)?;
        let mut zip = zip::ZipArchive::new(f)
            .with_context(|| format!("opening zip archive {}", archive_path.display()))?;
        for idx in 0..zip.len() {
            let mut entry = zip.by_index(idx)?;
            if entry.is_dir() {
                continue;
            }
            let Some(enclosed) = entry.enclosed_name() else {
                bail!("zip archive contains unsafe path traversal entry");
            };
            let base = enclosed
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("");
            if base.eq_ignore_ascii_case("gmind.exe") || base == "gmind" {
                let dest = out_dir.join(base);
                let mut out = std::fs::File::create(&dest)?;
                std::io::copy(&mut entry, &mut out)?;
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    let _ =
                        std::fs::set_permissions(&dest, std::fs::Permissions::from_mode(0o755));
                }
                return Ok(dest);
            }
        }
        bail!(
            "no gmind executable found inside {}",
            archive_path.display()
        );
    }
    if name_lower.ends_with(".tar.gz") || name_lower.ends_with(".tgz") {
        let mut tar = Command::new("tar");
        tar.arg("-xzf").arg(archive_path).arg("-C").arg(out_dir);
        gmind_mission::ghost_world::hide_console_window(&mut tar);
        let status = tar
            .status()
            .context("running `tar` to extract release archive")?;
        if !status.success() {
            bail!("`tar -xzf` failed extracting {}", archive_path.display());
        }
        // Search up to 2 levels deep inside out_dir for the extracted `gmind` binary.
        let mut found: Option<PathBuf> = None;
        for entry in std::fs::read_dir(out_dir)? {
            let p = entry?.path();
            if p.is_file() && p.file_name().and_then(|n| n.to_str()) == Some("gmind") {
                found = Some(p);
                break;
            }
            if p.is_dir() {
                let cand = p.join("gmind");
                if cand.is_file() {
                    found = Some(cand);
                    break;
                }
            }
        }
        if let Some(bin) = found {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755));
            }
            return Ok(bin);
        }
        bail!("no gmind executable found after extracting {}", archive_path.display());
    }
    bail!(
        "unsupported archive format for {}",
        archive_path.display()
    );
}

fn curl_get_text(url: &str) -> Result<String> {
    let mut cmd = Command::new("curl");
    cmd.args([
        "-fsSL",
        "--connect-timeout",
        "10",
        "--max-time",
        "15",
        "-H",
        "Accept: application/vnd.github+json",
        "-H",
        "User-Agent: gmind-updater",
        url,
    ]);
    gmind_mission::ghost_world::hide_console_window(&mut cmd);
    let out = cmd
        .output()
        .context("invoking `curl` (ensure curl is installed on PATH)")?;
    if !out.status.success() {
        bail!(
            "HTTP fetch failed for {url}: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

fn curl_download_file(url: &str, dest: &Path) -> Result<()> {
    let mut cmd = Command::new("curl");
    cmd.args([
        "-fsSL",
        "--connect-timeout",
        "10",
        "--max-time",
        "60",
        "-H",
        "User-Agent: gmind-updater",
        "-o",
    ])
    .arg(dest)
    .arg(url);
    gmind_mission::ghost_world::hide_console_window(&mut cmd);
    let out = cmd
        .output()
        .context("invoking `curl` to download release asset")?;
    if !out.status.success() {
        bail!(
            "download failed for {url}: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    Ok(())
}

/// Cached ETags per GitHub releases API URL so repeated polling returns HTTP 304 without
/// consuming GitHub's unauthenticated 60 req/hr per-IP rate limit.
fn releases_etag_cache() -> &'static Mutex<HashMap<String, String>> {
    static CACHE: OnceLock<Mutex<HashMap<String, String>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn extract_etag_header(headers: &str) -> Option<String> {
    headers.lines().rev().find_map(|line| {
        let (name, val) = line.split_once(':')?;
        name.trim()
            .eq_ignore_ascii_case("etag")
            .then(|| val.trim().to_owned())
            .filter(|v| !v.is_empty())
    })
}

/// Conditional HTTP GET via `curl` sending `If-None-Match` when an ETag is cached.
/// Returns `Ok(None)` on HTTP 304 Not Modified (zero GitHub API quota cost).
fn curl_get_text_conditional(url: &str, etag: Option<&str>) -> Result<Option<(String, Option<String>)>> {
    let now_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64);
    let hdr_tmp = std::env::temp_dir().join(format!(
        "gmind_update_hdr_{}_{}.txt",
        std::process::id(),
        now_ms
    ));
    let mut cmd = Command::new("curl");
    cmd.args([
        "-sS",
        "-L",
        "--connect-timeout",
        "10",
        "--max-time",
        "15",
        "-H",
        "Accept: application/vnd.github+json",
        "-H",
        "User-Agent: gmind-updater",
    ]);
    if let Some(tag) = etag.map(str::trim).filter(|t| !t.is_empty()) {
        cmd.args(["-H", &format!("If-None-Match: {tag}")]);
    }
    cmd.arg("-D")
        .arg(&hdr_tmp)
        .args(["-w", "\n%{http_code}", "--", url]);
    gmind_mission::ghost_world::hide_console_window(&mut cmd);
    let out = cmd
        .output()
        .context("invoking `curl` (ensure curl is installed on PATH)")?;
    let headers = std::fs::read_to_string(&hdr_tmp).unwrap_or_default();
    let _ = std::fs::remove_file(&hdr_tmp);
    if !out.status.success() {
        bail!(
            "HTTP fetch failed for {url}: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    let stdout = out.stdout;
    let split = stdout
        .iter()
        .rposition(|&b| b == b'\n')
        .context("missing HTTP status marker from curl")?;
    let body = &stdout[..split];
    let code: u16 = std::str::from_utf8(&stdout[split + 1..])
        .unwrap_or("")
        .trim()
        .parse()
        .context("parsing HTTP status from curl")?;
    match code {
        304 => Ok(None),
        200 => Ok(Some((
            String::from_utf8_lossy(body).into_owned(),
            extract_etag_header(&headers),
        ))),
        other => bail!(
            "HTTP {other} for {url}: {}",
            String::from_utf8_lossy(body).trim().chars().take(200).collect::<String>()
        ),
    }
}

fn check_for_update_conditional(
    repo: &str,
    channel: UpdateChannel,
    use_etag: bool,
) -> Result<Option<UpdateCheck>> {
    let target = release_target_for_current_host().to_owned();
    let current_version = gmind_mission::BUILD_VERSION.to_owned();
    let current_sha = gmind_mission::GIT_SHA.to_owned();

    let newest = match channel {
        UpdateChannel::Stable => "releases/latest",
        UpdateChannel::Edge => "releases?per_page=50",
    };
    let url = format!("https://api.github.com/repos/{repo}/{newest}");
    let raw = if use_etag {
        let cached = releases_etag_cache()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&url)
            .cloned();
        match curl_get_text_conditional(&url, cached.as_deref())? {
            None => return Ok(None),
            Some((text, new_etag)) => {
                if let Some(etag) = new_etag {
                    releases_etag_cache()
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .insert(url, etag);
                }
                text
            }
        }
    } else {
        curl_get_text(&url)?
    };
    let answer: Value = serde_json::from_str(&raw).context("parsing GitHub release JSON")?;
    let release = match channel {
        UpdateChannel::Stable => &answer,
        UpdateChannel::Edge => newest_edge_release_for_target(&answer, &target)?,
    };
    let (tag, asset_name, download_url, sums_url) = select_release_assets(release, &target)?;
    let available_sha = tag.strip_prefix(EDGE_TAG).map(str::to_owned);
    let update_available = match &available_sha {
        Some(sha) => current_sha.trim_end_matches("-dirty") != sha,
        None => stable_tag_is_newer(&tag, &current_version),
    };
    Ok(Some(UpdateCheck {
        channel,
        repo: repo.to_owned(),
        target,
        current_version,
        current_sha,
        available_version: tag,
        available_sha,
        update_available,
        asset_name,
        download_url,
        sums_url,
    }))
}

/// Checks whether a newer `gmind` binary is available on the selected channel (`Stable` or `Edge`).
pub fn check_for_update(repo: &str, channel: UpdateChannel) -> Result<UpdateCheck> {
    check_for_update_conditional(repo, channel, false)?
        .context("unexpected 304 Not Modified without If-None-Match")
}

/// Downloads, SHA-256 verifies, extracts, and installs (or swaps into a running daemon) the
/// selected `gmind` release or edge build.
pub fn run_update(
    repo: &str,
    channel: UpdateChannel,
    check_only: bool,
    force: bool,
    out_path: Option<&Path>,
    swap_opts: Option<SwapOptions>,
) -> Result<UpdateResult> {
    let check = check_for_update(repo, channel)?;
    if check_only || (!check.update_available && !force && out_path.is_none()) {
        return Ok(UpdateResult {
            check,
            verified_sha256: None,
            installed_to: None,
            swap_report: None,
        });
    }

    let now_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64);
    let tmp_dir = std::env::temp_dir().join(format!(
        "gmind_update_{}_{}",
        std::process::id(),
        now_ms
    ));
    std::fs::create_dir_all(&tmp_dir)?;

    let result = (|| -> Result<UpdateResult> {
        let archive_path = tmp_dir.join(&check.asset_name);
        curl_download_file(&check.download_url, &archive_path)?;
        let sums_text = curl_get_text(&check.sums_url)?;
        let verified_sha = verify_archive_checksum(&archive_path, &sums_text)?;
        let extract_dir = tmp_dir.join("extracted");
        let binary = extract_binary_from_archive(&archive_path, &extract_dir)?;

        if let Some(dest) = out_path {
            if let Some(parent) = dest.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::copy(&binary, dest)
                .with_context(|| format!("writing verified binary to {}", dest.display()))?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = std::fs::set_permissions(dest, std::fs::Permissions::from_mode(0o755));
            }
            return Ok(UpdateResult {
                check,
                verified_sha256: Some(verified_sha),
                installed_to: Some(dest.to_path_buf()),
                swap_report: None,
            });
        }

        let mut opts = swap_opts.context("missing swap options for binary installation")?;
        opts.replace_with = Some(binary);
        let swap = execute_daemon_swap(&opts)?;
        let installed = swap.target_exe.clone();
        Ok(UpdateResult {
            check,
            verified_sha256: Some(verified_sha),
            installed_to: installed,
            swap_report: Some(swap),
        })
    })();

    let _ = std::fs::remove_dir_all(&tmp_dir);
    result
}

/// Checks GitHub for a newer release/edge build matching `cfg` (skipping any ID in `cfg.skipped`),
/// downloads and SHA-256 verifies it, extracts the binary, runs `--version`, and returns the
/// staged binary ready for a safe-moment daemon swap.
pub fn fetch_staged_auto_update(cfg: &AutoUpdateConfig) -> Result<Option<StagedAutoUpdate>> {
    let channel = if cfg.channel.eq_ignore_ascii_case("stable") {
        UpdateChannel::Stable
    } else {
        UpdateChannel::Edge
    };
    let Some(check) = check_for_update_conditional(&cfg.repo, channel, true)? else {
        return Ok(None);
    };
    let id = check
        .available_sha
        .clone()
        .unwrap_or_else(|| check.available_version.clone());
    if !check.update_available || cfg.skipped.iter().any(|skipped| skipped == &id) {
        return Ok(None);
    }

    let now_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64);
    let tmp_dir = std::env::temp_dir().join(format!(
        "gmind_autoupdate_{}_{}",
        std::process::id(),
        now_ms
    ));
    std::fs::create_dir_all(&tmp_dir)?;

    let staged = (|| -> Result<StagedAutoUpdate> {
        let archive_path = tmp_dir.join(&check.asset_name);
        curl_download_file(&check.download_url, &archive_path)?;
        let sums_text = curl_get_text(&check.sums_url)?;
        let _verified_sha = verify_archive_checksum(&archive_path, &sums_text)?;
        let extract_dir = tmp_dir.join("extracted");
        let binary = extract_binary_from_archive(&archive_path, &extract_dir)?;
        let _ver = verify_staged_binary(&binary, "gmind", None, None, 0)?;
        Ok(StagedAutoUpdate {
            id,
            version: check.available_version,
            staged_exe: binary,
            cleanup_dir: tmp_dir.clone(),
        })
    })();
    if staged.is_err() {
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }
    staged.map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::io::Write;

    #[test]
    fn parse_and_verify_sha256sums_fails_closed_on_mismatch() {
        let dir = std::env::temp_dir().join(format!("gmind_update_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let archive = dir.join("gmind-v0.2.2-x86_64-pc-windows-msvc.zip");
        std::fs::write(&archive, b"deterministic test archive bytes").unwrap();
        let actual = sha256_file_hex(&archive).unwrap();

        let sums = format!(
            "# comment\n{actual}  gmind-v0.2.2-x86_64-pc-windows-msvc.zip\n0000000000000000000000000000000000000000000000000000000000000000 *other.tar.gz\n"
        );
        assert_eq!(verify_archive_checksum(&archive, &sums).unwrap(), actual);

        let bad_sums = "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff  gmind-v0.2.2-x86_64-pc-windows-msvc.zip\n";
        assert!(verify_archive_checksum(&archive, bad_sums).is_err());
        assert!(verify_archive_checksum(&archive, "").is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn select_release_assets_and_version_comparison_work() {
        let rel = json!({
            "tag_name": "v0.2.2",
            "assets": [
                {"name": "gmind-v0.2.2-x86_64-unknown-linux-gnu.tar.gz", "browser_download_url": "https://example.invalid/linux.tar.gz"},
                {"name": "gmind-v0.2.2-x86_64-pc-windows-msvc.zip", "browser_download_url": "https://example.invalid/win.zip"},
                {"name": "SHA256SUMS", "browser_download_url": "https://example.invalid/SHA256SUMS"}
            ]
        });
        let (tag, name, url, sums) =
            select_release_assets(&rel, "x86_64-pc-windows-msvc").unwrap();
        assert_eq!(tag, "v0.2.2");
        assert_eq!(name, "gmind-v0.2.2-x86_64-pc-windows-msvc.zip");
        assert_eq!(url, "https://example.invalid/win.zip");
        assert_eq!(sums, "https://example.invalid/SHA256SUMS");

        assert!(stable_tag_is_newer("v0.2.2", "0.2.1+9e41fc3"));
        assert!(!stable_tag_is_newer("v0.2.1", "0.2.1+9e41fc3"));
        assert!(!stable_tag_is_newer("v0.2.0", "0.2.1+9e41fc3"));
    }

    #[test]
    fn the_edge_build_of_the_newest_commit_is_taken_whatever_was_published_last() {
        let release = |tag: &str, prerelease: bool, created: &str| json!({"tag_name": tag, "prerelease": prerelease, "created_at": created});
        let releases = json!([
            release("edge-aaaaaaa", true, "2026-12-24T22:00:00Z"),
            release("v0.6.0", false, "2026-12-24T23:59:00Z"),
            release("edge-bbbbbbb", true, "2026-12-24T23:00:00Z"),
            release("v0.7.0-rc1", true, "2026-12-24T23:58:00Z"),
        ]);
        assert_eq!(newest_edge_release(&releases).unwrap()["tag_name"], "edge-bbbbbbb");
        assert!(newest_edge_release(&json!([release("v0.6.0", false, "2026-12-24T23:59:00Z")])).is_err());
        assert!(newest_edge_release(&json!({"message": "Not Found"})).is_err());
    }

    #[test]
    fn edge_release_for_target_skips_windows_only_release_on_linux_and_macos() {
        let asset = |name: &str| json!({"name": name, "browser_download_url": format!("https://example.invalid/{name}")});
        let releases = json!([
            {
                "tag_name": "edge-2222222",
                "prerelease": true,
                "created_at": "2026-12-26T23:05:00Z",
                "assets": [
                    asset("gmind-edge-2222222-x86_64-pc-windows-msvc.zip"),
                    asset("SHA256SUMS")
                ]
            },
            {
                "tag_name": "edge-1111111",
                "prerelease": true,
                "created_at": "2026-12-26T22:50:00Z",
                "assets": [
                    asset("gmind-edge-1111111-x86_64-pc-windows-msvc.zip"),
                    asset("gmind-edge-1111111-x86_64-unknown-linux-gnu.tar.gz"),
                    asset("gmind-edge-1111111-aarch64-apple-darwin.tar.gz"),
                    asset("SHA256SUMS")
                ]
            }
        ]);
        assert_eq!(
            newest_edge_release_for_target(&releases, "x86_64-pc-windows-msvc").unwrap()["tag_name"],
            "edge-2222222"
        );
        assert_eq!(
            newest_edge_release_for_target(&releases, "x86_64-unknown-linux-gnu").unwrap()["tag_name"],
            "edge-1111111"
        );
        assert_eq!(
            newest_edge_release_for_target(&releases, "aarch64-apple-darwin").unwrap()["tag_name"],
            "edge-1111111"
        );
    }

    #[test]
    fn extract_binary_from_zip_extracts_executable_safely() {
        let dir = std::env::temp_dir().join(format!("gmind_zip_extract_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let zip_path = dir.join("gmind-edge-abc1234-x86_64-pc-windows-msvc.zip");
        let f = std::fs::File::create(&zip_path).unwrap();
        let mut zw = zip::ZipWriter::new(f);
        let opts = zip::write::SimpleFileOptions::default();
        zw.start_file("gmind-edge-abc1234/LICENSE", opts).unwrap();
        zw.write_all(b"MIT").unwrap();
        zw.start_file("gmind-edge-abc1234/gmind.exe", opts).unwrap();
        zw.write_all(b"MZ-fake-gmind-binary").unwrap();
        zw.finish().unwrap();

        let extracted = extract_binary_from_archive(&zip_path, &dir.join("out")).unwrap();
        assert_eq!(extracted.file_name().and_then(|n| n.to_str()), Some("gmind.exe"));
        assert_eq!(std::fs::read(&extracted).unwrap(), b"MZ-fake-gmind-binary");

        let _ = std::fs::remove_dir_all(&dir);
    }
}

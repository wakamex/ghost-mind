//! Opt-in release and rolling edge-build updater with strict SHA-256 verification.
//!
//! - `UpdateChannel::Stable`: checks and downloads from immutable GitHub Releases over HTTPS
//!   (`curl`, zero auth required) and verifies the downloaded archive against `SHA256SUMS`.
//! - `UpdateChannel::Edge`: checks and downloads the latest passing `release-eligibility.yml`
//!   `main` build artifact via GitHub CLI (`gh`) and verifies `SHA256SUMS`, allowing agents to
//!   pull emergency fixes minutes after push without a local Rust toolchain.
//! - Never auto-runs on startup; invoked strictly when the operator runs `gmind update`.

use crate::daemon::{SwapOptions, SwapReport, execute_daemon_swap};
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Canonical GitHub repository hosting `gmind` releases and CI artifacts.
pub const DEFAULT_RELEASE_REPO: &str = "wakamex/ghost-mind";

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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub asset_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub download_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sums_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<u64>,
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
    let t = crate::BUILD_TARGET;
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

/// Selects the matching platform archive and `SHA256SUMS` asset URLs from GitHub's latest release JSON.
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
        let status = Command::new("tar")
            .arg("-xzf")
            .arg(archive_path)
            .arg("-C")
            .arg(out_dir)
            .status()
            .context("running `tar` to extract release archive")?;
        if !status.success() {
            bail!("`tar -xzf` failed extracting {}", archive_path.display());
        }
        // Search up to 2 levels deep inside out_dir for the extracted `gmind` binary.
        for entry in std::fs::read_dir(out_dir)? {
            let p = entry?.path();
            if p.is_file() && p.file_name().and_then(|n| n.to_str()) == Some("gmind") {
                return Ok(p);
            }
            if p.is_dir() {
                let cand = p.join("gmind");
                if cand.is_file() {
                    return Ok(cand);
                }
            }
        }
        bail!("no gmind executable found after extracting {}", archive_path.display());
    }
    bail!(
        "unsupported archive format for {}",
        archive_path.display()
    );
}

fn curl_get_text(url: &str) -> Result<String> {
    let out = Command::new("curl")
        .args([
            "-fsSL",
            "-H",
            "Accept: application/vnd.github+json",
            "-H",
            "User-Agent: gmind-updater",
            url,
        ])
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
    let out = Command::new("curl")
        .args(["-fsSL", "-H", "User-Agent: gmind-updater", "-o"])
        .arg(dest)
        .arg(url)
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

/// Checks whether a newer `gmind` binary is available on the selected channel (`Stable` or `Edge`).
pub fn check_for_update(repo: &str, channel: UpdateChannel) -> Result<UpdateCheck> {
    let target = release_target_for_current_host().to_owned();
    let current_version = crate::BUILD_VERSION.to_owned();
    let current_sha = crate::GIT_SHA.to_owned();

    match channel {
        UpdateChannel::Stable => {
            let url = format!("https://api.github.com/repos/{repo}/releases/latest");
            let raw = curl_get_text(&url)?;
            let rel: Value =
                serde_json::from_str(&raw).context("parsing GitHub latest release JSON")?;
            let (tag, asset_name, download_url, sums_url) = select_release_assets(&rel, &target)?;
            let update_available = stable_tag_is_newer(&tag, &current_version);
            Ok(UpdateCheck {
                channel,
                repo: repo.to_owned(),
                target,
                current_version,
                current_sha,
                available_version: tag,
                available_sha: None,
                update_available,
                asset_name: Some(asset_name),
                download_url: Some(download_url),
                sums_url: Some(sums_url),
                run_id: None,
            })
        }
        UpdateChannel::Edge => {
            let out = Command::new("gh")
                .args([
                    "run",
                    "list",
                    "--repo",
                    repo,
                    "--workflow",
                    "release-eligibility.yml",
                    "--branch",
                    "main",
                    "--status",
                    "success",
                    "--limit",
                    "1",
                    "--json",
                    "databaseId,headSha,createdAt",
                ])
                .output()
                .context(
                    "invoking `gh` CLI for --edge builds (install GitHub CLI and run `gh auth login`, or use stable channel without --edge)",
                )?;
            if !out.status.success() {
                bail!(
                    "`gh run list` failed: {}",
                    String::from_utf8_lossy(&out.stderr).trim()
                );
            }
            let runs: Vec<Value> = serde_json::from_slice(&out.stdout)
                .context("parsing `gh run list` JSON output")?;
            let latest = runs
                .first()
                .context("no successful release-eligibility.yml run found on main")?;
            let run_id = latest["databaseId"]
                .as_u64()
                .context("missing databaseId in gh run list output")?;
            let full_sha = latest["headSha"]
                .as_str()
                .context("missing headSha in gh run list output")?;
            let short_sha: String = full_sha.chars().take(7).collect();
            let cur_clean = current_sha.trim_end_matches("-dirty");
            let update_available = cur_clean != short_sha;
            let artifact_name = format!("gmind-edge-{target}");
            Ok(UpdateCheck {
                channel,
                repo: repo.to_owned(),
                target,
                current_version,
                current_sha,
                available_version: format!("edge+{short_sha}"),
                available_sha: Some(short_sha),
                update_available,
                asset_name: Some(artifact_name),
                download_url: None,
                sums_url: None,
                run_id: Some(run_id),
            })
        }
    }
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

    let tmp_dir = std::env::temp_dir().join(format!(
        "gmind_update_{}_{}",
        std::process::id(),
        crate::daemon::now_ms()
    ));
    std::fs::create_dir_all(&tmp_dir)?;

    let result = (|| -> Result<UpdateResult> {
        let (archive_path, sums_text) = match channel {
            UpdateChannel::Stable => {
                let asset_name = check
                    .asset_name
                    .as_deref()
                    .context("missing asset name for stable release")?;
                let dl_url = check
                    .download_url
                    .as_deref()
                    .context("missing download URL for stable release")?;
                let sums_url = check
                    .sums_url
                    .as_deref()
                    .context("missing SHA256SUMS URL for stable release")?;
                let archive = tmp_dir.join(asset_name);
                curl_download_file(dl_url, &archive)?;
                let sums_raw = curl_get_text(sums_url)?;
                (archive, sums_raw)
            }
            UpdateChannel::Edge => {
                let run_id = check.run_id.context("missing run_id for edge build")?;
                let artifact = check
                    .asset_name
                    .as_deref()
                    .context("missing edge artifact name")?;
                let dl_dir = tmp_dir.join("artifact");
                std::fs::create_dir_all(&dl_dir)?;
                let out = Command::new("gh")
                    .args([
                        "run",
                        "download",
                        &run_id.to_string(),
                        "--repo",
                        repo,
                        "--name",
                        artifact,
                        "--dir",
                    ])
                    .arg(&dl_dir)
                    .output()
                    .context("invoking `gh run download` for edge build")?;
                if !out.status.success() {
                    bail!(
                        "`gh run download` failed for run {run_id} artifact {artifact}: {}",
                        String::from_utf8_lossy(&out.stderr).trim()
                    );
                }
                let sums_raw = std::fs::read_to_string(dl_dir.join("SHA256SUMS"))
                    .context("edge artifact missing SHA256SUMS")?;
                let mut found_archive = None;
                for entry in std::fs::read_dir(&dl_dir)? {
                    let p = entry?.path();
                    if let Some(n) = p.file_name().and_then(|n| n.to_str())
                        && (n.ends_with(".zip") || n.ends_with(".tar.gz"))
                    {
                        found_archive = Some(p);
                        break;
                    }
                }
                let archive = found_archive
                    .context("edge artifact contained no .zip or .tar.gz archive")?;
                (archive, sums_raw)
            }
        };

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

//! Private mission pack import, listing, and short-name resolution.
//!
//! Lets pilots and tribes keep private mission collections outside the public `ghost-mind`
//! repository as a `.zip` archive, a private git repository URL, or a local folder under
//! `GMIND_MISSIONS_DIR` (defaulting to the per-user gmind config directory's `missions/` folder).

use gmind_spec::lint::{LintOptions, lint_mission};
use gmind_spec::mission::{Mission, parse_mission_doc_str};
use gmind_spec::overlay::default_overlay_path;
use gmind_spec::signature::{
    TribeRoster, split_signed_mission_text, verify_signed_mission_text,
};
use anyhow::{Context, Result, bail};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::process::Command;

/// Maximum uncompressed bytes accepted from one `.zip` mission pack (32 MiB).
const MAX_ZIP_BYTES: u64 = 32 * 1024 * 1024;
/// Maximum file count accepted from one `.zip` mission pack.
const MAX_ZIP_FILES: usize = 512;

/// Summary of one discovered mission inside a mission pack or directory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PackMissionEntry {
    pub pack: String,
    pub short_name: String,
    pub path: PathBuf,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    pub step_count: usize,
    pub strict_errors: usize,
    pub signed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub signer: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub signature_valid: Option<bool>,
}

/// Summary returned by `import_pack`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PackImportReport {
    pub pack: String,
    pub destination: PathBuf,
    pub source_kind: String,
    pub files_imported: usize,
    pub missions: Vec<PackMissionEntry>,
    pub roster_found: bool,
    pub overlay_found: bool,
    pub stack_found: bool,
}

/// Returns the default per-user missions directory (`GMIND_MISSIONS_DIR` if set, otherwise
/// `<config-dir>/missions` alongside `overlay.toml`, `atlas.json`, and `roster.toml`).
pub fn default_missions_dir() -> Result<PathBuf> {
    if let Some(dir) = std::env::var_os("GMIND_MISSIONS_DIR").filter(|v| !v.is_empty()) {
        return Ok(PathBuf::from(dir));
    }
    let overlay = default_overlay_path()?;
    let base = overlay
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    Ok(base.join("missions"))
}

/// Returns true when `source` looks like a git repository URL rather than a local file or folder.
pub fn is_git_source(source: &str) -> bool {
    let trimmed = source.trim();
    if trimmed.starts_with("https://")
        || trimmed.starts_with("http://")
        || trimmed.starts_with("ssh://")
        || trimmed.starts_with("git://")
        || trimmed.starts_with("git@")
    {
        return true;
    }
    trimmed.ends_with(".git") && !Path::new(trimmed).is_file()
}

/// Derives and sanitizes a safe directory name for a pack from a `.zip`, git URL, or folder path.
pub fn derive_pack_name(source: &str) -> Result<String> {
    let trimmed = source.trim().trim_end_matches(['/', '\\']);
    let tail = trimmed
        .rsplit(['/', '\\', ':'])
        .next()
        .unwrap_or("")
        .trim();
    let stem = tail
        .strip_suffix(".git")
        .or_else(|| tail.strip_suffix(".zip"))
        .or_else(|| tail.strip_suffix(".ZIP"))
        .unwrap_or(tail);
    sanitize_pack_name(stem)
}

/// Validates and normalizes an explicit pack name so it can never escape `base_dir`.
pub fn sanitize_pack_name(raw: &str) -> Result<String> {
    let name: String = raw
        .trim()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c
            } else {
                '-'
            }
        })
        .collect();
    let name = name.trim_matches('.').to_owned();
    if name.is_empty() || name == "." || name == ".." || name.contains("..") {
        bail!("invalid mission pack name {raw:?}");
    }
    Ok(name)
}

fn is_allowed_pack_ext(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "py" | "json" | "toml"
    )
}

fn is_non_mission_json_name(path: &Path) -> bool {
    let Some(fname) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    let lower = fname.to_ascii_lowercase();
    lower == "atlas.json"
        || lower == "daemon_state.json"
        || lower == "daemon.control.json"
        || lower == "daemon.status.json"
        || lower == "mission_state.json"
        || lower == "package.json"
        || lower == "tsconfig.json"
        || lower.ends_with(".plan.json")
        || lower.ends_with(".key.json")
        || lower.ends_with(".schema.json")
}

/// Imports a private mission pack from a `.zip` archive, a git repository URL (via `git clone` /
/// `git pull --ff-only` using the user's own git credentials), or a local folder into
/// `base_dir/<pack>`.
pub fn import_pack(
    source: &str,
    name_override: Option<&str>,
    base_dir: &Path,
    roster: Option<&TribeRoster>,
) -> Result<PackImportReport> {
    let pack = match name_override {
        Some(n) => sanitize_pack_name(n)?,
        None => derive_pack_name(source)?,
    };
    std::fs::create_dir_all(base_dir)
        .with_context(|| format!("creating missions directory {}", base_dir.display()))?;
    let dest = base_dir.join(&pack);

    let (source_kind, files_imported) = if is_git_source(source) {
        let count = import_git_repo(source, &dest)?;
        ("git".to_owned(), count)
    } else {
        let src_path = Path::new(source);
        if !src_path.exists() {
            bail!("mission pack source not found: {}", src_path.display());
        }
        if src_path.is_file()
            && src_path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("zip"))
        {
            let count = import_zip_archive(src_path, &dest)?;
            ("zip".to_owned(), count)
        } else if src_path.is_dir() {
            let count = import_local_dir(src_path, &dest)?;
            ("dir".to_owned(), count)
        } else {
            bail!(
                "unsupported mission pack source {} (expected a .zip archive, local folder, or git URL)",
                src_path.display()
            );
        }
    };

    let missions = list_pack_missions_under(&dest, &pack, roster)?;
    let roster_found = find_named_file(&dest, "roster.toml");
    let overlay_found = find_named_file(&dest, "overlay.toml");
    let stack_found = find_named_file(&dest, "stack.toml");

    Ok(PackImportReport {
        pack,
        destination: dest,
        source_kind,
        files_imported,
        missions,
        roster_found,
        overlay_found,
        stack_found,
    })
}

fn import_git_repo(url: &str, dest: &Path) -> Result<usize> {
    if dest.join(".git").exists() {
        let out = Command::new("git")
            .args(["-C"])
            .arg(dest)
            .args(["pull", "--ff-only"])
            .output()
            .context("running `git pull --ff-only`")?;
        if !out.status.success() {
            bail!(
                "git pull failed for {}: {}",
                dest.display(),
                String::from_utf8_lossy(&out.stderr).trim()
            );
        }
    } else {
        if dest.exists() {
            bail!(
                "destination {} already exists and is not a git repository; pass --name to import under another pack name",
                dest.display()
            );
        }
        let out = Command::new("git")
            .args(["clone", "--depth", "1", url])
            .arg(dest)
            .output()
            .context("running `git clone` (ensure git is installed and credentials are configured)")?;
        if !out.status.success() {
            bail!(
                "git clone failed for {url}: {}",
                String::from_utf8_lossy(&out.stderr).trim()
            );
        }
    }
    Ok(count_pack_files(dest))
}

fn import_zip_archive(zip_path: &Path, dest: &Path) -> Result<usize> {
    let file = std::fs::File::open(zip_path)
        .with_context(|| format!("opening zip archive {}", zip_path.display()))?;
    let mut archive = zip::ZipArchive::new(file)
        .with_context(|| format!("reading zip archive {}", zip_path.display()))?;

    // Collect validated relative paths first so we reject zip-slip before writing anything and
    // detect a single common wrapper directory (such as GitHub's "repo-main/" prefix).
    let mut entries: Vec<(usize, PathBuf)> = Vec::new();
    let mut top_dirs: BTreeSet<String> = BTreeSet::new();
    let mut all_nested = true;
    for i in 0..archive.len() {
        let entry = archive.by_index(i)?;
        if entry.is_dir() {
            continue;
        }
        let Some(rel) = entry.enclosed_name() else {
            bail!(
                "refusing unsafe zip entry {:?} (path traversal or absolute path)",
                entry.name()
            );
        };
        if !is_allowed_pack_ext(&rel) {
            continue;
        }
        let mut comps = rel.components();
        if let (Some(Component::Normal(first)), Some(_)) = (comps.next(), comps.next()) {
            top_dirs.insert(first.to_string_lossy().into_owned());
        } else {
            all_nested = false;
        }
        entries.push((i, rel));
    }
    if entries.len() > MAX_ZIP_FILES {
        bail!(
            "zip archive contains {} mission/config files (limit {MAX_ZIP_FILES})",
            entries.len()
        );
    }

    let strip_prefix = if all_nested && top_dirs.len() == 1 {
        top_dirs.into_iter().next()
    } else {
        None
    };

    std::fs::create_dir_all(dest)?;
    let mut total_bytes = 0u64;
    let mut written = 0usize;
    for (idx, rel) in entries {
        let rel_clean = match strip_prefix.as_deref() {
            Some(prefix) => rel.strip_prefix(prefix).unwrap_or(&rel).to_path_buf(),
            None => rel,
        };
        if rel_clean.as_os_str().is_empty() {
            continue;
        }
        let entry = archive.by_index(idx)?;
        let mut buf = Vec::new();
        entry
            .take(MAX_ZIP_BYTES.saturating_sub(total_bytes).saturating_add(1))
            .read_to_end(&mut buf)?;
        total_bytes = total_bytes.saturating_add(buf.len() as u64);
        if total_bytes > MAX_ZIP_BYTES {
            bail!("zip archive exceeds {} MiB extraction limit", MAX_ZIP_BYTES / (1024 * 1024));
        }
        let target = dest.join(&rel_clean);
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&target, &buf)
            .with_context(|| format!("writing extracted file {}", target.display()))?;
        written += 1;
    }
    Ok(written)
}

fn import_local_dir(src: &Path, dest: &Path) -> Result<usize> {
    if src.canonicalize().ok() == dest.canonicalize().ok() {
        return Ok(count_pack_files(dest));
    }
    std::fs::create_dir_all(dest)?;
    copy_pack_dir_recursive(src, src, dest)
}

fn copy_pack_dir_recursive(root: &Path, cur: &Path, dest: &Path) -> Result<usize> {
    let mut count = 0usize;
    for entry in std::fs::read_dir(cur)
        .with_context(|| format!("reading directory {}", cur.display()))?
    {
        let entry = entry?;
        let path = entry.path();
        let fname = entry.file_name();
        let name_str = fname.to_string_lossy();
        if name_str.starts_with('.') || matches!(name_str.as_ref(), "target" | "node_modules") {
            continue;
        }
        if path.is_dir() {
            count += copy_pack_dir_recursive(root, &path, dest)?;
        } else if path.is_file() && is_allowed_pack_ext(&path) {
            let rel = path.strip_prefix(root).unwrap_or(&path);
            let target = dest.join(rel);
            if let Some(parent) = target.parent() {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::copy(&path, &target)
                .with_context(|| format!("copying {} to {}", path.display(), target.display()))?;
            count += 1;
        }
    }
    Ok(count)
}

fn count_pack_files(dir: &Path) -> usize {
    let mut files = Vec::new();
    collect_files_recursive(dir, &mut files);
    files.into_iter().filter(|p| is_allowed_pack_ext(p)).count()
}

fn find_named_file(dir: &Path, filename: &str) -> bool {
    let mut files = Vec::new();
    collect_files_recursive(dir, &mut files);
    files.iter().any(|p| {
        p.file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.eq_ignore_ascii_case(filename))
    })
}

fn collect_files_recursive(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<PathBuf> = rd.filter_map(Result::ok).map(|e| e.path()).collect();
    entries.sort();
    for path in entries {
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("");
        if name.starts_with('.') || matches!(name, "target" | "node_modules") {
            continue;
        }
        if path.is_dir() {
            collect_files_recursive(&path, out);
        } else if path.is_file() {
            out.push(path);
        }
    }
}

fn inspect_mission_content(
    pack: &str,
    short_name: String,
    path: PathBuf,
    raw: &str,
    roster: Option<&TribeRoster>,
) -> Option<PackMissionEntry> {
    let is_py = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("py"));
    let (body, sig_opt) = match split_signed_mission_text(raw) {
        Ok(parts) => parts,
        Err(_) => (raw, None),
    };
    if is_py {
        let strict_errors = usize::from(
            crate::script::check_script_syntax(body, &path.display().to_string()).is_err(),
        );
        let (signed, signer, signature_valid) = if let Some(sig) = sig_opt {
            let valid = roster.map(|r| verify_signed_mission_text(raw, r).is_ok());
            (true, sig.signer, valid)
        } else {
            (false, None, None)
        };
        return Some(PackMissionEntry {
            pack: pack.to_owned(),
            short_name,
            path,
            name: None,
            description: None,
            step_count: 0,
            strict_errors,
            signed,
            signer,
            signature_valid,
        });
    }
    let mission: Mission = match parse_mission_doc_str(body) {
        Ok(m) => m,
        Err(_) => return None,
    };

    let lint = lint_mission(&mission, LintOptions { strict: true });
    let (signed, signer, signature_valid) = if let Some(sig) = sig_opt {
        let valid = roster.map(|r| verify_signed_mission_text(raw, r).is_ok());
        (true, sig.signer, valid)
    } else {
        (false, None, None)
    };

    Some(PackMissionEntry {
        pack: pack.to_owned(),
        short_name,
        path,
        name: mission.name,
        description: mission.description,
        step_count: mission.steps.len(),
        strict_errors: lint.error_count(),
        signed,
        signer,
        signature_valid,
    })
}

fn list_pack_missions_under(
    pack_dir: &Path,
    pack_name: &str,
    roster: Option<&TribeRoster>,
) -> Result<Vec<PackMissionEntry>> {
    let mut files = Vec::new();
    collect_files_recursive(pack_dir, &mut files);
    let mut out = Vec::new();
    for path in files {
        let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
            continue;
        };
        let is_py = ext.eq_ignore_ascii_case("py");
        let is_json = ext.eq_ignore_ascii_case("json");
        if (!is_py && !is_json) || (is_json && is_non_mission_json_name(&path)) {
            continue;
        }
        let Ok(raw) = std::fs::read_to_string(&path) else {
            continue;
        };
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("mission");
        let short_name = format!("{pack_name}/{stem}");
        if let Some(entry) = inspect_mission_content(pack_name, short_name, path, &raw, roster) {
            out.push(entry);
        }
    }
    Ok(out)
}

/// Lists all `.gmind` and mission `.json` files inside `dir_or_zip` (which may be a missions root
/// directory containing one or more pack subdirectories, a single mission folder, or a `.zip`
/// archive read directly without extracting).
pub fn list_pack_missions(
    dir_or_zip: &Path,
    roster: Option<&TribeRoster>,
) -> Result<Vec<PackMissionEntry>> {
    if !dir_or_zip.exists() {
        return Ok(Vec::new());
    }
    if dir_or_zip.is_file()
        && dir_or_zip
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("zip"))
    {
        return list_zip_missions(dir_or_zip, roster);
    }

    let mut out = Vec::new();
    let rd = std::fs::read_dir(dir_or_zip)
        .with_context(|| format!("reading missions directory {}", dir_or_zip.display()))?;
    let mut children: Vec<PathBuf> = rd.filter_map(Result::ok).map(|e| e.path()).collect();
    children.sort();
    let root_pack = dir_or_zip
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("missions");

    for child in children {
        let fname = child.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if fname.starts_with('.') || matches!(fname, "target" | "node_modules") {
            continue;
        }
        if child.is_dir() {
            out.extend(list_pack_missions_under(&child, fname, roster)?);
        } else if child.is_file() {
            let ext = child.extension().and_then(|e| e.to_str()).unwrap_or("");
            if (ext.eq_ignore_ascii_case("py")
                || (ext.eq_ignore_ascii_case("json") && !is_non_mission_json_name(&child)))
                && let Ok(raw) = std::fs::read_to_string(&child)
            {
                let stem = child
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("mission");
                let short_name = format!("{root_pack}/{stem}");
                if let Some(entry) =
                    inspect_mission_content(root_pack, short_name, child, &raw, roster)
                {
                    out.push(entry);
                }
            }
        }
    }
    Ok(out)
}

fn list_zip_missions(zip_path: &Path, roster: Option<&TribeRoster>) -> Result<Vec<PackMissionEntry>> {
    let pack_name = derive_pack_name(&zip_path.display().to_string())?;
    let file = std::fs::File::open(zip_path)
        .with_context(|| format!("opening zip archive {}", zip_path.display()))?;
    let mut archive = zip::ZipArchive::new(file)
        .with_context(|| format!("reading zip archive {}", zip_path.display()))?;
    let mut out = Vec::new();
    for i in 0..archive.len() {
        let entry = archive.by_index(i)?;
        if entry.is_dir() {
            continue;
        }
        let Some(rel) = entry.enclosed_name() else {
            bail!(
                "refusing unsafe zip entry {:?} (path traversal or absolute path)",
                entry.name()
            );
        };
        let ext = rel.extension().and_then(|e| e.to_str()).unwrap_or("");
        let is_py = ext.eq_ignore_ascii_case("py");
        let is_json = ext.eq_ignore_ascii_case("json");
        if (!is_py && !is_json) || (is_json && is_non_mission_json_name(&rel)) {
            continue;
        }
        let mut raw = String::new();
        if entry.take(1024 * 1024).read_to_string(&mut raw).is_err() {
            continue;
        }
        let stem = rel
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("mission");
        let short_name = format!("{pack_name}/{stem}");
        let display_path = PathBuf::from(format!("{}:{}", zip_path.display(), rel.display()));
        if let Some(item) =
            inspect_mission_content(&pack_name, short_name, display_path, &raw, roster)
        {
            out.push(item);
        }
    }
    Ok(out)
}

/// Resolves a CLI mission argument: if `spec` already exists on disk (or is `"-"` for stdin),
/// returns it unchanged; otherwise searches `missions_dir` (defaulting to `default_missions_dir()`)
/// for a matching `<pack>/<stem>` or unique `<stem>` mission.
pub fn resolve_mission_path(spec: &str, missions_dir: Option<&Path>) -> Result<PathBuf> {
    if spec == "-" {
        return Ok(PathBuf::from(spec));
    }
    let direct = PathBuf::from(spec);
    if direct.exists() {
        return Ok(direct);
    }

    let root = match missions_dir {
        Some(d) => d.to_path_buf(),
        None => default_missions_dir()?,
    };
    if !root.exists() {
        bail!(
            "mission not found: {spec} (also checked missions dir {})",
            root.display()
        );
    }

    let entries = list_pack_missions(&root, None)?;
    let query = spec
        .trim()
        .replace('\\', "/")
        .strip_suffix(".py")
        .or_else(|| spec.trim().strip_suffix(".json"))
        .unwrap_or(spec.trim())
        .to_ascii_lowercase();

    let mut exact_matches: Vec<&PackMissionEntry> = entries
        .iter()
        .filter(|e| e.short_name.to_ascii_lowercase() == query)
        .collect();
    if exact_matches.len() == 1 {
        return Ok(exact_matches.remove(0).path.clone());
    }

    if !query.contains('/') {
        let mut by_stem: BTreeMap<String, Vec<&PackMissionEntry>> = BTreeMap::new();
        for e in &entries {
            if let Some((_, stem)) = e.short_name.split_once('/') {
                by_stem
                    .entry(stem.to_ascii_lowercase())
                    .or_default()
                    .push(e);
            }
        }
        if let Some(cands) = by_stem.get(&query) {
            if cands.len() == 1 {
                return Ok(cands[0].path.clone());
            }
            let names: Vec<&str> = cands.iter().map(|c| c.short_name.as_str()).collect();
            bail!(
                "ambiguous mission name \"{spec}\"; specify one of: {}",
                names.join(", ")
            );
        }
    }

    bail!(
        "mission not found: {spec} (not a local file and no match in {}; run `gmind pack list`)",
        root.display()
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use gmind_spec::signature::{OfficerKeypair, parse_officer_snippet};
    use std::io::Write;
    use zip::write::SimpleFileOptions;

    fn temp_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "gmind-pack-{label}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_zip(path: &Path, files: &[(&str, &str)]) {
        let f = std::fs::File::create(path).unwrap();
        let mut zw = zip::ZipWriter::new(f);
        let opts = SimpleFileOptions::default();
        for (name, body) in files {
            zw.start_file(*name, opts).unwrap();
            zw.write_all(body.as_bytes()).unwrap();
        }
        zw.finish().unwrap();
    }

    #[test]
    fn zip_pack_import_list_verify_and_short_name_resolution_round_trip() {
        let dir = temp_dir("zip");
        let zip_path = dir.join("tribe-ops.zip");
        let missions_root = dir.join("missions");

        let kp = OfficerKeypair::generate(Some("FleetLead".into())).unwrap();
        let officers = parse_officer_snippet(&kp.to_roster_toml_snippet("fc")).unwrap();
        let roster = TribeRoster {
            shut_out: Vec::new(),
            officers,
            peers: Vec::new(),
        };
        let mission_body = r#"{
  "format": 1,
  "name": "Quick Shade",
  "steps": [
    {"do": "flight", "to": "object", "target": {"category": "Asteroid"}, "shade": true},
    {"do": "wait", "seconds": 15, "reason": "hold_in_shade", "until": "timer_elapsed"}
  ]
}
"#;
        let signed_body = kp
            .sign_mission_text(mission_body, Some("FleetLead".into()))
            .unwrap();

        // GitHub-style single top-level wrapper folder + signed mission + stack.toml.
        write_zip(
            &zip_path,
            &[
                ("tribe-ops-main/missions/quick-shade.json", &signed_body),
                ("tribe-ops-main/stack.toml", "format = 1\nmissions = []\n"),
                ("tribe-ops-main/README.md", "ignored non-mission doc"),
            ],
        );

        // List directly inside .zip without extracting.
        let preview = list_pack_missions(&zip_path, Some(&roster)).unwrap();
        assert_eq!(preview.len(), 1);
        assert_eq!(preview[0].short_name, "tribe-ops/quick-shade");
        assert!(preview[0].signed);
        assert_eq!(preview[0].signature_valid, Some(true));
        assert_eq!(preview[0].strict_errors, 0);

        // Import into missions_root and resolve by both <pack>/<stem> and unique <stem>.
        let report = import_pack(
            zip_path.to_str().unwrap(),
            None,
            &missions_root,
            Some(&roster),
        )
        .unwrap();
        assert_eq!(report.pack, "tribe-ops");
        assert_eq!(report.source_kind, "zip");
        assert!(report.stack_found);
        assert_eq!(report.missions.len(), 1);
        assert!(
            report.destination.join("missions/quick-shade.json").exists(),
            "single wrapper dir should be stripped cleanly"
        );

        let by_full = resolve_mission_path("tribe-ops/quick-shade", Some(&missions_root)).unwrap();
        let by_short = resolve_mission_path("quick-shade", Some(&missions_root)).unwrap();
        assert_eq!(by_full, by_short);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn zip_pack_rejects_zip_slip_path_traversal() {
        let dir = temp_dir("zipslip");
        let zip_path = dir.join("evil.zip");
        write_zip(
            &zip_path,
            &[("../escape.gmind", "travel category:Asteroid shade\n")],
        );
        let err = import_pack(
            zip_path.to_str().unwrap(),
            None,
            &dir.join("missions"),
            None,
        )
        .unwrap_err();
        assert!(format!("{err:#}").contains("unsafe zip entry"), "{err:#}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn local_dir_import_and_ambiguous_short_name_error() {
        let dir = temp_dir("ambig");
        let src_a = dir.join("alpha");
        let src_b = dir.join("beta");
        std::fs::create_dir_all(&src_a).unwrap();
        std::fs::create_dir_all(&src_b).unwrap();
        let body = r#"{"format": 1, "steps": [{"do": "flight", "to": "object", "target": {"category": "Asteroid"}, "shade": true}]}"#;
        std::fs::write(src_a.join("patrol.json"), body).unwrap();
        std::fs::write(src_b.join("patrol.json"), body).unwrap();

        let root = dir.join("missions");
        import_pack(src_a.to_str().unwrap(), None, &root, None).unwrap();
        import_pack(src_b.to_str().unwrap(), None, &root, None).unwrap();

        let err = resolve_mission_path("patrol", Some(&root)).unwrap_err();
        assert!(format!("{err:#}").contains("ambiguous"), "{err:#}");
        let ok = resolve_mission_path("beta/patrol", Some(&root)).unwrap();
        assert!(ok.ends_with("patrol.json"));

        let _ = std::fs::remove_dir_all(&dir);
    }
}

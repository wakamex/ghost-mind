//! Change-aware gating for heavy evaluation suites (such as the 141 flown Leaps and future
//! pathfinding fuzz benchmarks).
//!
//! Compares the current git `HEAD` (plus any uncommitted working-tree changes) against the closest
//! ancestor commit on which the named eval last passed. Watched crates are computed dynamically
//! from the workspace's `Cargo.toml` path-dependency graph so adding a new dependency crate is
//! automatically tracked. Whenever git history, state, or workspace metadata cannot be determined
//! cleanly, the gate fails open and runs the eval.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::process::Command;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const MAX_PASSED_HISTORY: usize = 64;
const STATE_DIR_NAME: &str = "gmind-eval-state";

/// Declares the inputs that affect one heavy evaluation suite.
#[derive(Debug, Clone, Copy)]
pub struct EvalSpec<'a> {
    /// Stable identifier used for state filenames and log lines (for example `"flown_leaps"`).
    pub name: &'a str,
    /// Workspace crate names whose transitive path-dependency closure affects this eval.
    pub root_crates: &'a [&'a str],
    /// Additional repository-relative file or directory paths (trailing `/` denotes a directory
    /// prefix) watched directly, such as the eval test file itself, its data/baseline files, or
    /// harness source files outside `root_crates`.
    pub extra_paths: &'a [&'a str],
    /// Repository-relative file or directory prefixes excluded from `extra_paths` (for example
    /// unrelated test files inside a watched directory). Never excludes `Cargo.toml`, `Cargo.lock`,
    /// or crates in the `root_crates` closure.
    pub exclude_paths: &'a [&'a str],
    /// Environment variables whose presence forces the eval to run (in addition to
    /// `GMIND_FORCE_EVALS`).
    pub force_env_vars: &'a [&'a str],
}

/// Watched repository paths resolved for an [`EvalSpec`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WatchedInputs {
    /// Workspace-relative directory prefixes (ending with `/`) for all crates in the transitive
    /// dependency closure of `spec.root_crates`.
    pub crate_prefixes: BTreeSet<String>,
    /// Additional repository-relative file or directory paths (trailing `/` for prefixes).
    pub extra_paths: Vec<String>,
    /// Repository-relative paths excluded from `extra_paths`.
    pub exclude_paths: Vec<String>,
}

impl WatchedInputs {
    /// Returns true if a repository-relative path affects this eval.
    pub fn matches(&self, raw_path: &str) -> bool {
        let path = normalize_rel_path(raw_path);
        if path.is_empty() {
            return false;
        }
        if path == "Cargo.toml" || path == "Cargo.lock" {
            return true;
        }
        if self.crate_prefixes.iter().any(|prefix| path.starts_with(prefix)) {
            return true;
        }
        let in_extra = self.extra_paths.iter().any(|pat| path_matches_pattern(&path, pat));
        if !in_extra {
            return false;
        }
        !self
            .exclude_paths
            .iter()
            .any(|pat| path_matches_pattern(&path, pat))
    }
}

/// Decision reached by [`evaluate_gate`].
#[derive(Debug, Clone, PartialEq)]
pub enum EvalDecision {
    /// Skip running the eval because no watched input changed since `base_commit`.
    Skip {
        base_commit: String,
        commits_since: u64,
        unrelated_files: usize,
        saved_s: f64,
    },
    /// Run the eval for `reason`. `record_commit` is `Some(head_sha)` when the working tree is
    /// clean and passing should be recorded for future runs.
    Run {
        reason: String,
        record_commit: Option<String>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PassedRecord {
    commit: String,
    passed_at_unix_s: u64,
    duration_s: f64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct EvalState {
    eval: String,
    #[serde(default)]
    passed: Vec<PassedRecord>,
}

/// Default directory where eval pass records are persisted.
///
/// Honors `GMIND_EVAL_STATE_DIR` first, then `<CARGO_TARGET_DIR>/gmind-eval-state` (which persists
/// across builds when a builder reuses `CARGO_TARGET_DIR`), and finally
/// `<workspace_root>/target/gmind-eval-state`.
pub fn default_state_dir(workspace_root: &Path) -> PathBuf {
    if let Some(dir) = std::env::var_os("GMIND_EVAL_STATE_DIR").filter(|v| !v.is_empty()) {
        return PathBuf::from(dir);
    }
    if let Some(target) = std::env::var_os("CARGO_TARGET_DIR").filter(|v| !v.is_empty()) {
        return PathBuf::from(target).join(STATE_DIR_NAME);
    }
    workspace_root.join("target").join(STATE_DIR_NAME)
}

/// Resolves the transitive workspace path-dependency closure of `spec.root_crates` by parsing
/// the root `Cargo.toml` and each workspace member's `Cargo.toml`.
pub fn resolve_watched_inputs(
    workspace_root: &Path,
    spec: &EvalSpec<'_>,
) -> Result<WatchedInputs, String> {
    let root_toml_path = workspace_root.join("Cargo.toml");
    let root_text = std::fs::read_to_string(&root_toml_path)
        .map_err(|e| format!("cannot read {}: {e}", root_toml_path.display()))?;
    let root_val: toml::Value = toml::from_str(&root_text)
        .map_err(|e| format!("cannot parse {}: {e}", root_toml_path.display()))?;

    let members = root_val
        .get("workspace")
        .and_then(|w| w.get("members"))
        .and_then(|m| m.as_array())
        .ok_or_else(|| "workspace.members missing from root Cargo.toml".to_owned())?;

    let mut name_to_dir: BTreeMap<String, String> = BTreeMap::new();
    let mut dir_to_name: BTreeMap<String, String> = BTreeMap::new();
    let mut raw_deps: BTreeMap<String, Vec<PathBuf>> = BTreeMap::new();

    for member in members {
        let Some(member_rel) = member.as_str() else {
            return Err("non-string entry in workspace.members".to_owned());
        };
        let member_norm = normalize_rel_path(member_rel);
        let manifest_path = workspace_root.join(&member_norm).join("Cargo.toml");
        let text = std::fs::read_to_string(&manifest_path)
            .map_err(|e| format!("cannot read {}: {e}", manifest_path.display()))?;
        let val: toml::Value = toml::from_str(&text)
            .map_err(|e| format!("cannot parse {}: {e}", manifest_path.display()))?;
        let pkg_name = val
            .get("package")
            .and_then(|p| p.get("name"))
            .and_then(|n| n.as_str())
            .ok_or_else(|| format!("package.name missing in {}", manifest_path.display()))?
            .to_owned();

        let dep_paths = collect_path_dependencies(&val, Path::new(&member_norm));
        name_to_dir.insert(pkg_name.clone(), member_norm.clone());
        dir_to_name.insert(member_norm, pkg_name.clone());
        raw_deps.insert(pkg_name, dep_paths);
    }

    let mut visited: BTreeSet<String> = BTreeSet::new();
    let mut queue: VecDeque<String> = VecDeque::new();
    for &root_crate in spec.root_crates {
        if !name_to_dir.contains_key(root_crate) {
            return Err(format!("root crate `{root_crate}` not found in workspace"));
        }
        if visited.insert(root_crate.to_owned()) {
            queue.push_back(root_crate.to_owned());
        }
    }

    while let Some(crate_name) = queue.pop_front() {
        if let Some(deps) = raw_deps.get(&crate_name) {
            for dep_rel in deps {
                let dep_norm = normalize_rel_path(&dep_rel.to_string_lossy());
                if let Some(dep_name) = dir_to_name.get(&dep_norm)
                    && visited.insert(dep_name.clone())
                {
                    queue.push_back(dep_name.clone());
                }
            }
        }
    }

    let crate_prefixes = visited
        .into_iter()
        .filter_map(|name| name_to_dir.get(&name).map(|dir| ensure_dir_prefix(dir)))
        .collect();
    let extra_paths = spec
        .extra_paths
        .iter()
        .map(|p| normalize_pattern(p))
        .collect();
    let exclude_paths = spec
        .exclude_paths
        .iter()
        .map(|p| normalize_pattern(p))
        .collect();

    Ok(WatchedInputs {
        crate_prefixes,
        extra_paths,
        exclude_paths,
    })
}

/// Evaluates whether `spec` should skip or run against `workspace_root` using pass records in
/// `state_dir`. Always fails open (`EvalDecision::Run`) when anything cannot be determined.
pub fn evaluate_gate(
    spec: &EvalSpec<'_>,
    workspace_root: &Path,
    state_dir: &Path,
) -> EvalDecision {
    if let Some(var) = forced_env_var(spec) {
        let head = git_head_clean(workspace_root);
        return EvalDecision::Run {
            reason: format!("forced by env {var}"),
            record_commit: head,
        };
    }

    let watched = match resolve_watched_inputs(workspace_root, spec) {
        Ok(w) => w,
        Err(err) => {
            return EvalDecision::Run {
                reason: format!("cannot resolve watched inputs: {err}"),
                record_commit: None,
            };
        }
    };

    let Some(head_sha) = git_stdout(workspace_root, &["rev-parse", "--verify", "HEAD"])
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| is_hex_sha(s))
    else {
        return EvalDecision::Run {
            reason: "cannot determine git HEAD commit".to_owned(),
            record_commit: None,
        };
    };

    let Some(dirty_paths) = git_dirty_paths(workspace_root) else {
        return EvalDecision::Run {
            reason: "cannot inspect git working tree status".to_owned(),
            record_commit: None,
        };
    };
    let clean_tree = dirty_paths.is_empty();
    let record_commit = clean_tree.then(|| head_sha.clone());

    let state = match load_state(state_dir, spec.name) {
        Ok(Some(state)) if !state.passed.is_empty() => state,
        Ok(_) => {
            return EvalDecision::Run {
                reason: "no prior passing commit recorded".to_owned(),
                record_commit,
            };
        }
        Err(err) => {
            return EvalDecision::Run {
                reason: format!("cannot read eval state: {err}"),
                record_commit,
            };
        }
    };

    let Some((base, commits_since)) = find_closest_passed_ancestor(workspace_root, &head_sha, &state.passed) else {
        return EvalDecision::Run {
            reason: "no recorded passing commit is an ancestor of HEAD".to_owned(),
            record_commit,
        };
    };

    let Some(mut diff_paths) = git_diff_paths(workspace_root, &base.commit, &head_sha) else {
        return EvalDecision::Run {
            reason: format!(
                "cannot diff {}..{}",
                short_sha(&base.commit),
                short_sha(&head_sha)
            ),
            record_commit,
        };
    };

    let mut matched_watched: Vec<String> = Vec::new();
    for path in &dirty_paths {
        if watched.matches(path) {
            matched_watched.push(format!("{path} (dirty)"));
        }
    }
    for path in &diff_paths {
        if watched.matches(path) {
            matched_watched.push(path.clone());
        }
    }
    if !matched_watched.is_empty() {
        matched_watched.sort();
        matched_watched.dedup();
        let preview = if matched_watched.len() <= 3 {
            matched_watched.join(", ")
        } else {
            format!(
                "{}, +{} more",
                matched_watched[..3].join(", "),
                matched_watched.len() - 3
            )
        };
        return EvalDecision::Run {
            reason: format!(
                "watched input changed since {}: {preview}",
                short_sha(&base.commit)
            ),
            record_commit,
        };
    }

    diff_paths.extend(dirty_paths);
    diff_paths.sort();
    diff_paths.dedup();

    EvalDecision::Skip {
        base_commit: base.commit,
        commits_since,
        unrelated_files: diff_paths.len(),
        saved_s: base.duration_s,
    }
}

/// Persists a passing run for `eval_name` at `commit_sha` inside `state_dir`.
pub fn record_pass(
    state_dir: &Path,
    eval_name: &str,
    commit_sha: &str,
    duration_s: f64,
) -> Result<(), String> {
    if !is_hex_sha(commit_sha) {
        return Err(format!("invalid commit sha: {commit_sha}"));
    }
    std::fs::create_dir_all(state_dir)
        .map_err(|e| format!("cannot create {}: {e}", state_dir.display()))?;
    let mut state = load_state(state_dir, eval_name).ok().flatten().unwrap_or(EvalState {
        eval: eval_name.to_owned(),
        passed: Vec::new(),
    });
    state.eval = eval_name.to_owned();
    let now_s = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let sha_lower = commit_sha.to_ascii_lowercase();
    state.passed.retain(|r| r.commit != sha_lower);
    state.passed.push(PassedRecord {
        commit: sha_lower,
        passed_at_unix_s: now_s,
        duration_s: (duration_s.max(0.0) * 100.0).round() / 100.0,
    });
    if state.passed.len() > MAX_PASSED_HISTORY {
        let excess = state.passed.len() - MAX_PASSED_HISTORY;
        state.passed.drain(0..excess);
    }

    let path = state_file_path(state_dir, eval_name);
    let tmp = state_dir.join(format!(
        ".{eval_name}.{}.{}.tmp",
        std::process::id(),
        now_s
    ));
    let payload = serde_json::to_string_pretty(&state)
        .map_err(|e| format!("cannot serialize eval state: {e}"))?;
    std::fs::write(&tmp, payload)
        .map_err(|e| format!("cannot write {}: {e}", tmp.display()))?;
    if let Err(err) = std::fs::rename(&tmp, &path) {
        let _ = std::fs::remove_file(&path);
        std::fs::rename(&tmp, &path).map_err(|e2| {
            let _ = std::fs::remove_file(&tmp);
            format!(
                "cannot rename {} -> {}: {err}; retry failed: {e2}",
                tmp.display(),
                path.display()
            )
        })?;
    }
    Ok(())
}

/// Runs `eval_fn` if any watched input changed since the last recorded passing ancestor commit (or
/// whenever the gate cannot tell), records the pass duration on clean trees, or skips and prints
/// the time saved to both stderr (always visible under `cargo test`) and stdout.
pub fn run_or_skip(spec: &EvalSpec<'_>, workspace_root: &Path, eval_fn: impl FnOnce()) {
    let state_dir = default_state_dir(workspace_root);
    let _ = run_or_skip_in(spec, workspace_root, &state_dir, eval_fn);
}

/// Like [`run_or_skip`], using an explicit `state_dir` and returning the [`EvalDecision`] reached.
pub fn run_or_skip_in(
    spec: &EvalSpec<'_>,
    workspace_root: &Path,
    state_dir: &Path,
    eval_fn: impl FnOnce(),
) -> EvalDecision {
    let decision = evaluate_gate(spec, workspace_root, state_dir);
    match &decision {
        EvalDecision::Skip {
            base_commit,
            commits_since,
            unrelated_files,
            saved_s,
        } => {
            let msg = format!(
                "[eval:{}] SKIPPED (saved ~{saved_s:.1}s): no watched inputs changed since {} ({commits_since} commit(s), {unrelated_files} unrelated file(s))",
                spec.name,
                short_sha(base_commit),
            );
            emit_line(&msg);
        }
        EvalDecision::Run {
            reason,
            record_commit,
        } => {
            emit_line(&format!("[eval:{}] RUNNING: {reason}", spec.name));
            let t0 = Instant::now();
            eval_fn();
            let dur_s = t0.elapsed().as_secs_f64();
            if let Some(sha) = record_commit {
                match record_pass(state_dir, spec.name, sha, dur_s) {
                    Ok(()) => emit_line(&format!(
                        "[eval:{}] PASSED in {dur_s:.1}s (recorded {})",
                        spec.name,
                        short_sha(sha),
                    )),
                    Err(err) => emit_line(&format!(
                        "[eval:{}] PASSED in {dur_s:.1}s (state not saved: {err})",
                        spec.name,
                    )),
                }
            } else {
                emit_line(&format!(
                    "[eval:{}] PASSED in {dur_s:.1}s (working tree dirty or non-git; pass not recorded)",
                    spec.name,
                ));
            }
        }
    }
    decision
}

fn emit_line(line: &str) {
    println!("{line}");
    let _ = writeln!(std::io::stderr(), "{line}");
}

fn forced_env_var(spec: &EvalSpec<'_>) -> Option<String> {
    if is_truthy_env("GMIND_FORCE_EVALS") {
        return Some("GMIND_FORCE_EVALS".to_owned());
    }
    for &var in spec.force_env_vars {
        if is_truthy_env(var) {
            return Some(var.to_owned());
        }
    }
    None
}

fn is_truthy_env(var: &str) -> bool {
    std::env::var_os(var).is_some_and(|v| {
        let s = v.to_string_lossy();
        let trimmed = s.trim();
        !trimmed.is_empty() && trimmed != "0" && !trimmed.eq_ignore_ascii_case("false")
    })
}

fn git_head_clean(workspace_root: &Path) -> Option<String> {
    let head = git_stdout(workspace_root, &["rev-parse", "--verify", "HEAD"])?
        .trim()
        .to_ascii_lowercase();
    if !is_hex_sha(&head) {
        return None;
    }
    let dirty = git_dirty_paths(workspace_root)?;
    dirty.is_empty().then_some(head)
}

fn state_file_path(state_dir: &Path, eval_name: &str) -> PathBuf {
    state_dir.join(format!("{eval_name}.json"))
}

fn load_state(state_dir: &Path, eval_name: &str) -> Result<Option<EvalState>, String> {
    let path = state_file_path(state_dir, eval_name);
    if !path.is_file() {
        return Ok(None);
    }
    let text = std::fs::read_to_string(&path)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let state: EvalState = serde_json::from_str(&text)
        .map_err(|e| format!("cannot parse {}: {e}", path.display()))?;
    Ok(Some(state))
}

fn find_closest_passed_ancestor(
    workspace_root: &Path,
    head_sha: &str,
    records: &[PassedRecord],
) -> Option<(PassedRecord, u64)> {
    let mut best: Option<(PassedRecord, u64)> = None;
    for rec in records {
        if !is_hex_sha(&rec.commit) {
            continue;
        }
        if rec.commit == head_sha {
            let better = best
                .as_ref()
                .is_none_or(|(b, dist)| *dist > 0 || rec.passed_at_unix_s >= b.passed_at_unix_s);
            if better {
                best = Some((rec.clone(), 0));
            }
            continue;
        }
        if !git_is_ancestor(workspace_root, &rec.commit, head_sha) {
            continue;
        }
        let Some(count_str) = git_stdout(
            workspace_root,
            &["rev-list", "--count", &format!("{}..{head_sha}", rec.commit)],
        ) else {
            continue;
        };
        let Ok(dist) = count_str.trim().parse::<u64>() else {
            continue;
        };
        let better = best.as_ref().is_none_or(|(b, b_dist)| {
            dist < *b_dist || (dist == *b_dist && rec.passed_at_unix_s >= b.passed_at_unix_s)
        });
        if better {
            best = Some((rec.clone(), dist));
        }
    }
    best
}

fn git_is_ancestor(workspace_root: &Path, ancestor: &str, descendant: &str) -> bool {
    Command::new("git")
        .arg("-C")
        .arg(workspace_root)
        .args(["merge-base", "--is-ancestor", ancestor, descendant])
        .output()
        .is_ok_and(|out| out.status.success())
}

fn git_stdout(workspace_root: &Path, args: &[&str]) -> Option<String> {
    let out = Command::new("git")
        .arg("-C")
        .arg(workspace_root)
        .args(args)
        .output()
        .ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).into_owned())
}

fn git_diff_paths(workspace_root: &Path, base: &str, head: &str) -> Option<Vec<String>> {
    if base == head {
        return Some(Vec::new());
    }
    let out = Command::new("git")
        .arg("-C")
        .arg(workspace_root)
        .args(["diff", "--name-only", "--no-renames", "-z", base, head])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    Some(
        out.stdout
            .split(|&b| b == 0)
            .filter(|s| !s.is_empty())
            .map(|s| normalize_rel_path(&String::from_utf8_lossy(s)))
            .collect(),
    )
}

fn git_dirty_paths(workspace_root: &Path) -> Option<Vec<String>> {
    let out = Command::new("git")
        .arg("-C")
        .arg(workspace_root)
        .args(["status", "--porcelain", "-z", "--untracked-files=all"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let mut paths = Vec::new();
    let entries: Vec<&[u8]> = out.stdout.split(|&b| b == 0).collect();
    let mut i = 0;
    while i < entries.len() {
        let entry = entries[i];
        i += 1;
        if entry.len() < 4 {
            continue;
        }
        let x = entry[0] as char;
        let y = entry[1] as char;
        let path = normalize_rel_path(&String::from_utf8_lossy(&entry[3..]));
        if !path.is_empty() {
            paths.push(path);
        }
        // In `-z` porcelain output, renames/copies carry the original path in the next NUL field.
        if (x == 'R' || x == 'C' || y == 'R' || y == 'C') && i < entries.len() {
            let orig = normalize_rel_path(&String::from_utf8_lossy(entries[i]));
            i += 1;
            if !orig.is_empty() {
                paths.push(orig);
            }
        }
    }
    Some(paths)
}

fn collect_path_dependencies(manifest: &toml::Value, member_dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut scan_table = |tbl: &toml::map::Map<String, toml::Value>| {
        for dep_val in tbl.values() {
            if let Some(rel) = dep_val.get("path").and_then(|p| p.as_str()) {
                out.push(normalize_joined(member_dir, Path::new(rel)));
            }
        }
    };
    for key in ["dependencies", "dev-dependencies", "build-dependencies"] {
        if let Some(tbl) = manifest.get(key).and_then(|v| v.as_table()) {
            scan_table(tbl);
        }
    }
    if let Some(targets) = manifest.get("target").and_then(|v| v.as_table()) {
        for target_val in targets.values() {
            for key in ["dependencies", "dev-dependencies", "build-dependencies"] {
                if let Some(tbl) = target_val.get(key).and_then(|v| v.as_table()) {
                    scan_table(tbl);
                }
            }
        }
    }
    out
}

fn normalize_joined(base: &Path, rel: &Path) -> PathBuf {
    let mut parts: Vec<String> = Vec::new();
    for comp in base.join(rel).components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                parts.pop();
            }
            Component::Normal(s) => parts.push(s.to_string_lossy().into_owned()),
            Component::RootDir | Component::Prefix(_) => {}
        }
    }
    parts.into_iter().collect()
}

fn normalize_rel_path(raw: &str) -> String {
    let replaced = raw.replace('\\', "/");
    replaced
        .trim()
        .trim_start_matches("./")
        .trim_end_matches('/')
        .to_owned()
}

fn normalize_pattern(raw: &str) -> String {
    let replaced = raw.replace('\\', "/");
    let trimmed = replaced.trim().trim_start_matches("./");
    if trimmed.ends_with('/') {
        trimmed.to_owned()
    } else {
        trimmed.trim_end_matches('/').to_owned()
    }
}

fn ensure_dir_prefix(dir: &str) -> String {
    let norm = normalize_rel_path(dir);
    if norm.is_empty() {
        String::new()
    } else {
        format!("{norm}/")
    }
}

fn path_matches_pattern(path: &str, pattern: &str) -> bool {
    if pattern.ends_with('/') {
        path.starts_with(pattern) || path == pattern.trim_end_matches('/')
    } else {
        path == pattern
    }
}

fn is_hex_sha(s: &str) -> bool {
    s.len() == 40 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

fn short_sha(s: &str) -> &str {
    &s[..s.len().min(7)]
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    const TEST_EVAL: EvalSpec<'static> = EvalSpec {
        name: "flown_leaps",
        root_crates: &["gmind-nav", "gmind-testgame"],
        extra_paths: &[
            "crates/gmind-mission/Cargo.toml",
            "crates/gmind-mission/src/",
        ],
        exclude_paths: &["crates/gmind-mission/src/session/tests/script.rs"],
        force_env_vars: &["GMIND_TEST_FORCE_EVAL_VAR"],
    };

    fn temp_repo(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "gmind_eval_gate_{tag}_{}_{nanos}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn git(dir: &Path, args: &[&str]) -> String {
        let out = Command::new("git")
            .arg("-C")
            .arg(dir)
            .args(args)
            .env("GIT_AUTHOR_NAME", "test")
            .env("GIT_AUTHOR_EMAIL", "test@example.com")
            .env("GIT_COMMITTER_NAME", "test")
            .env("GIT_COMMITTER_EMAIL", "test@example.com")
            .output()
            .expect("git must run");
        assert!(
            out.status.success(),
            "git {args:?} failed: stdout={} stderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout).trim().to_owned()
    }

    fn write_file(root: &Path, rel: &str, content: &str) {
        let p = root.join(rel);
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(p, content).unwrap();
    }

    fn commit_file(root: &Path, rel: &str, content: &str, msg: &str) -> String {
        write_file(root, rel, content);
        git(root, &["add", rel]);
        git(root, &["commit", "-m", msg]);
        git(root, &["rev-parse", "HEAD"])
    }

    fn init_mini_workspace(tag: &str) -> (PathBuf, PathBuf, PathBuf, String) {
        let base = temp_repo(tag);
        let root = base.join("repo");
        let state = base.join("state");
        std::fs::create_dir_all(&root).unwrap();
        git(&root, &["init", "-b", "main"]);

        write_file(
            &root,
            "Cargo.toml",
            r#"[workspace]
members = [
    "crates/ghost-world",
    "crates/gmind-nav",
    "crates/gmind-testgame",
    "crates/gmind-comms",
    "crates/gmind-mission",
]
"#,
        );
        write_file(&root, "Cargo.lock", "# lock v1\n");
        write_file(&root, "docs/notes.md", "# docs\n");
        write_file(
            &root,
            "crates/ghost-world/Cargo.toml",
            "[package]\nname = \"ghost-world\"\nversion = \"0.1.0\"\n",
        );
        write_file(&root, "crates/ghost-world/src/lib.rs", "pub fn physics() {}\n");
        write_file(
            &root,
            "crates/gmind-nav/Cargo.toml",
            "[package]\nname = \"gmind-nav\"\nversion = \"0.1.0\"\n[dependencies]\nghost-world = { path = \"../ghost-world\" }\n",
        );
        write_file(&root, "crates/gmind-nav/src/lib.rs", "pub fn plan() {}\n");
        write_file(
            &root,
            "crates/gmind-testgame/Cargo.toml",
            "[package]\nname = \"gmind-testgame\"\nversion = \"0.1.0\"\n[dependencies]\nghost-world = { path = \"../ghost-world\" }\n",
        );
        write_file(&root, "crates/gmind-testgame/src/lib.rs", "pub fn sim() {}\n");
        write_file(
            &root,
            "crates/gmind-comms/Cargo.toml",
            "[package]\nname = \"gmind-comms\"\nversion = \"0.1.0\"\n",
        );
        write_file(&root, "crates/gmind-comms/src/lib.rs", "pub fn sync() {}\n");
        write_file(
            &root,
            "crates/gmind-mission/Cargo.toml",
            "[package]\nname = \"gmind-mission\"\nversion = \"0.1.0\"\n[dependencies]\ngmind-nav = { path = \"../gmind-nav\" }\n",
        );
        write_file(&root, "crates/gmind-mission/src/session.rs", "pub fn run() {}\n");
        write_file(
            &root,
            "crates/gmind-mission/src/session/tests/routes.rs",
            "// eval\n",
        );
        write_file(
            &root,
            "crates/gmind-mission/src/session/tests/flown_leaps.json",
            "[]\n",
        );
        write_file(
            &root,
            "crates/gmind-mission/src/session/tests/script.rs",
            "// unrelated test\n",
        );
        git(&root, &["add", "."]);
        git(&root, &["commit", "-m", "initial"]);
        let c1 = git(&root, &["rev-parse", "HEAD"]);
        (base, root, state, c1)
    }

    #[test]
    fn skips_unrelated_code_and_docs_and_reports_saved_time() {
        let (base, root, state, c1) = init_mini_workspace("skip_unrelated");
        // No prior pass -> must run.
        let d0 = evaluate_gate(&TEST_EVAL, &root, &state);
        assert!(matches!(d0, EvalDecision::Run { record_commit: Some(ref s), .. } if s == &c1));

        record_pass(&state, TEST_EVAL.name, &c1, 48.2).unwrap();

        // Touch docs, unrelated crate, and excluded test file -> must skip and report ~48.2s saved.
        commit_file(&root, "docs/notes.md", "# docs updated\n", "docs edit");
        commit_file(
            &root,
            "crates/gmind-comms/src/lib.rs",
            "pub fn sync() { let _ = 1; }\n",
            "comms edit",
        );
        commit_file(
            &root,
            "crates/gmind-mission/src/session/tests/script.rs",
            "// script test updated\n",
            "unrelated test edit",
        );

        let d1 = evaluate_gate(&TEST_EVAL, &root, &state);
        match d1 {
            EvalDecision::Skip {
                base_commit,
                commits_since,
                unrelated_files,
                saved_s,
            } => {
                assert_eq!(base_commit, c1);
                assert_eq!(commits_since, 3);
                assert_eq!(unrelated_files, 3);
                assert!((saved_s - 48.2).abs() < 1e-6);
            }
            other => panic!("expected Skip, got {other:?}"),
        }

        // Verify run_or_skip_in skips invoking the closure when unchanged and runs when watched input changes.
        let calls = AtomicUsize::new(0);
        let skipped = run_or_skip_in(&TEST_EVAL, &root, &state, || {
            calls.fetch_add(1, Ordering::Relaxed);
        });
        assert!(matches!(skipped, EvalDecision::Skip { .. }));
        assert_eq!(calls.load(Ordering::Relaxed), 0);

        commit_file(
            &root,
            "crates/gmind-nav/src/lib.rs",
            "pub fn plan() { let _ = 7; }\n",
            "planner change",
        );
        let ran = run_or_skip_in(&TEST_EVAL, &root, &state, || {
            calls.fetch_add(1, Ordering::Relaxed);
        });
        assert!(matches!(ran, EvalDecision::Run { .. }));
        assert_eq!(calls.load(Ordering::Relaxed), 1);

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn runs_on_planner_dep_testgame_eval_data_or_lock_change() {
        let cases = [
            ("planner", "crates/gmind-nav/src/lib.rs"),
            ("transitive_dep", "crates/ghost-world/src/lib.rs"),
            ("test_game", "crates/gmind-testgame/src/lib.rs"),
            ("eval_code", "crates/gmind-mission/src/session/tests/routes.rs"),
            ("eval_data", "crates/gmind-mission/src/session/tests/flown_leaps.json"),
            ("cargo_lock", "Cargo.lock"),
            ("root_cargo_toml", "Cargo.toml"),
        ];
        for (label, path) in cases {
            let (base, root, state, c1) = init_mini_workspace(&format!("trigger_{label}"));
            record_pass(&state, TEST_EVAL.name, &c1, 40.0).unwrap();
            let existing = std::fs::read_to_string(root.join(path)).unwrap_or_default();
            let updated = if path.ends_with(".toml") || path.ends_with(".lock") {
                format!("{existing}\n# changed {label}\n")
            } else if path.ends_with(".json") {
                "[{}]\n".to_owned()
            } else {
                format!("{existing}\n// changed {label}\n")
            };
            let c2 = commit_file(&root, path, &updated, &format!("touch {label}"));
            let decision = evaluate_gate(&TEST_EVAL, &root, &state);
            match decision {
                EvalDecision::Run {
                    reason,
                    record_commit,
                } => {
                    assert!(
                        reason.contains(path),
                        "case {label}: expected reason to mention {path}, got {reason}"
                    );
                    assert_eq!(record_commit.as_deref(), Some(c2.as_str()));
                }
                other => panic!("case {label} ({path}): expected Run, got {other:?}"),
            }
            let _ = std::fs::remove_dir_all(&base);
        }
    }

    #[test]
    fn compares_against_last_passed_commit_so_small_commits_cannot_slip_past() {
        let (base, root, state, c1) = init_mini_workspace("multi_commit");
        record_pass(&state, TEST_EVAL.name, &c1, 55.0).unwrap();

        // Commit 2 touches planner, eval is NOT run.
        commit_file(&root, "crates/gmind-nav/src/lib.rs", "pub fn plan() { let _ = 2; }\n", "planner");
        // Commits 3 & 4 touch only docs and unrelated comms crate.
        commit_file(&root, "docs/notes.md", "# docs v2\n", "docs");
        let c4 = commit_file(&root, "crates/gmind-comms/src/lib.rs", "pub fn sync() { let _ = 4; }\n", "comms");

        // At commit 4, comparison is against c1 (last passed), so commit 2's planner edit is caught.
        let d4 = evaluate_gate(&TEST_EVAL, &root, &state);
        assert!(
            matches!(&d4, EvalDecision::Run { reason, .. } if reason.contains("crates/gmind-nav/src/lib.rs")),
            "small planner commit must not slip past later unrelated commits: {d4:?}"
        );

        // Once c4 passes and is recorded, a subsequent docs-only commit 5 skips.
        record_pass(&state, TEST_EVAL.name, &c4, 52.5).unwrap();
        commit_file(&root, "docs/notes.md", "# docs v3\n", "docs again");
        let d5 = evaluate_gate(&TEST_EVAL, &root, &state);
        assert!(
            matches!(d5, EvalDecision::Skip { ref base_commit, commits_since: 1, .. } if base_commit == &c4),
            "expected Skip against c4, got {d5:?}"
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn runs_when_it_cannot_tell_and_handles_dirty_tree_and_branch_ancestry() {
        // 1. Non-git directory -> cannot tell -> runs.
        let non_git = temp_repo("non_git");
        let state_ng = non_git.join(".state");
        assert!(matches!(
            evaluate_gate(&TEST_EVAL, &non_git, &state_ng),
            EvalDecision::Run { record_commit: None, .. }
        ));
        let _ = std::fs::remove_dir_all(&non_git);

        // 2. Corrupt state JSON -> runs.
        let (base, root, state, c1) = init_mini_workspace("cannot_tell");
        std::fs::create_dir_all(&state).unwrap();
        std::fs::write(state_file_path(&state, TEST_EVAL.name), "{not valid json").unwrap();
        assert!(matches!(
            evaluate_gate(&TEST_EVAL, &root, &state),
            EvalDecision::Run { record_commit: Some(_), .. }
        ));

        // 3. Unknown / non-ancestor commit in state -> runs.
        let _ = std::fs::remove_file(state_file_path(&state, TEST_EVAL.name));
        record_pass(
            &state,
            TEST_EVAL.name,
            "1111111111111111111111111111111111111111",
            30.0,
        )
        .unwrap();
        assert!(matches!(
            evaluate_gate(&TEST_EVAL, &root, &state),
            EvalDecision::Run { .. }
        ));

        // 4. Multi-branch history: pass recorded on main (c1) AND on sibling branch (branch_a);
        //    on sibling branch_b (branched from c1 with only docs edits), finds ancestor c1 and skips!
        record_pass(&state, TEST_EVAL.name, &c1, 44.0).unwrap();
        git(&root, &["checkout", "-b", "branch-a"]);
        let ca = commit_file(&root, "crates/gmind-nav/src/lib.rs", "pub fn plan() { let _ = 9; }\n", "branch-a");
        record_pass(&state, TEST_EVAL.name, &ca, 46.0).unwrap();
        git(&root, &["checkout", "-b", "branch-b", &c1]);
        commit_file(&root, "docs/notes.md", "# branch b docs\n", "branch-b docs");
        let db = evaluate_gate(&TEST_EVAL, &root, &state);
        assert!(
            matches!(db, EvalDecision::Skip { ref base_commit, commits_since: 1, .. } if base_commit == &c1),
            "sibling branch should find shared ancestor c1 and skip: {db:?}"
        );

        // 5. Dirty uncommitted watched file -> runs and does NOT record HEAD.
        write_file(&root, "crates/ghost-world/src/lib.rs", "pub fn physics() { let _ = 99; }\n");
        let dirty_dec = evaluate_gate(&TEST_EVAL, &root, &state);
        assert!(
            matches!(dirty_dec, EvalDecision::Run { record_commit: None, ref reason } if reason.contains("dirty")),
            "dirty watched file must run without recording HEAD: {dirty_dec:?}"
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn real_gmind_workspace_resolves_flown_leaps_dependency_closure() {
        let workspace_root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .expect("gmind-testgame lives under crates/gmind-testgame");
        let spec = EvalSpec {
            name: "flown_leaps",
            root_crates: &["gmind-nav", "gmind-testgame"],
            extra_paths: &[
                "crates/gmind-mission/Cargo.toml",
                "crates/gmind-mission/src/",
            ],
            exclude_paths: &[
                "crates/gmind-mission/src/session/tests/arbiter.rs",
                "crates/gmind-mission/src/session/tests/escape.rs",
                "crates/gmind-mission/src/session/tests/fight.rs",
                "crates/gmind-mission/src/session/tests/machines.rs",
                "crates/gmind-mission/src/session/tests/rounds.rs",
                "crates/gmind-mission/src/session/tests/runs.rs",
                "crates/gmind-mission/src/session/tests/script.rs",
                "crates/gmind-mission/src/spec_tests/",
                "crates/gmind-mission/src/daemon/tests.rs",
                "crates/gmind-mission/src/wire_replay.rs",
            ],
            force_env_vars: &["GMIND_ACCEPT_ROUTES"],
        };
        let watched = resolve_watched_inputs(workspace_root, &spec).unwrap();
        for expected_crate in [
            "crates/ghost-world/",
            "crates/gmind-client/",
            "crates/gmind-spec/",
            "crates/gmind-nav/",
            "crates/gmind-testgame/",
        ] {
            assert!(
                watched.crate_prefixes.contains(expected_crate),
                "expected transitive crate {expected_crate} in {:?}",
                watched.crate_prefixes
            );
        }
        // Watched inputs match.
        for hit in [
            "Cargo.toml",
            "Cargo.lock",
            "crates/ghost-world/src/thermal.rs",
            "crates/gmind-nav/src/exec/nav.rs",
            "crates/gmind-testgame/src/leap_game.rs",
            "crates/gmind-mission/src/session.rs",
            "crates/gmind-mission/src/session/tests/routes.rs",
            "crates/gmind-mission/src/session/tests/flown_leaps.json",
            "crates/gmind-mission/src/session/tests/flown_leaps_baseline.json",
        ] {
            assert!(watched.matches(hit), "expected {hit} to trigger flown_leaps");
        }
        // Unrelated docs and crates do not match.
        for miss in [
            "README.md",
            "docs/architecture.md",
            "missions/home.py",
            "crates/gmind/src/main.rs",
            "crates/gmind-comms/src/copilot.rs",
            "crates/gmind-industry/src/exec/creche.rs",
            "crates/gmind-combat/src/exec/combat/drill.rs",
            "crates/gmind-script/src/script.rs",
            "crates/gmind-mission/src/session/tests/script.rs",
            "crates/gmind-mission/src/wire_replay.rs",
        ] {
            assert!(!watched.matches(miss), "expected {miss} to skip flown_leaps");
        }

        // Smoke-check run_or_skip_in skips invoking closure when recorded at HEAD on a clean tree.
        let calls = AtomicUsize::new(0);
        let tmp_state = temp_repo("real_ws_state");
        let head = git(workspace_root, &["rev-parse", "HEAD"]);
        record_pass(&tmp_state, "smoke_eval", &head, 12.3).unwrap();
        let smoke_spec = EvalSpec {
            name: "smoke_eval",
            root_crates: &["gmind-nav"],
            extra_paths: &[],
            exclude_paths: &[],
            force_env_vars: &[],
        };
        let dec = run_or_skip_in(&smoke_spec, workspace_root, &tmp_state, || {
            calls.fetch_add(1, Ordering::Relaxed);
        });
        if matches!(dec, EvalDecision::Skip { .. }) {
            assert_eq!(calls.load(Ordering::Relaxed), 0);
        }
        let _ = std::fs::remove_dir_all(&tmp_state);
    }
}

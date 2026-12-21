use std::path::Path;
use std::process::Command;

fn main() {
    let pkg_version = std::env::var("CARGO_PKG_VERSION").unwrap_or_else(|_| "0.0.0".to_owned());
    let target = std::env::var("TARGET").unwrap_or_else(|_| "unknown".to_owned());

    // Emit rerun directives pointing at .git/HEAD and its active ref so incremental builds
    // pick up new commits cleanly without re-running on unrelated file edits.
    if let Ok(out) = Command::new("git")
        .args(["rev-parse", "--git-dir"])
        .output()
        && out.status.success()
    {
        let git_dir = String::from_utf8_lossy(&out.stdout).trim().to_owned();
        let head_path = Path::new(&git_dir).join("HEAD");
        if head_path.exists() {
            println!("cargo:rerun-if-changed={}", head_path.display());
            if let Ok(head_text) = std::fs::read_to_string(&head_path)
                && let Some(ref_rel) = head_text.trim().strip_prefix("ref: ")
            {
                let ref_path = Path::new(&git_dir).join(ref_rel.trim());
                if ref_path.exists() {
                    println!("cargo:rerun-if-changed={}", ref_path.display());
                }
            }
        }
    } else {
        println!("cargo:rerun-if-changed=build.rs");
    }

    let git_sha = match Command::new("git")
        .args(["rev-parse", "--short=7", "HEAD"])
        .output()
    {
        Ok(out) if out.status.success() => {
            let sha = String::from_utf8_lossy(&out.stdout).trim().to_owned();
            if sha.is_empty() {
                "unknown".to_owned()
            } else {
                let dirty = Command::new("git")
                    .args(["status", "--porcelain", "--untracked-files=no"])
                    .output()
                    .ok()
                    .is_some_and(|s| s.status.success() && !s.stdout.is_empty());
                if dirty {
                    format!("{sha}-dirty")
                } else {
                    sha
                }
            }
        }
        _ => "unknown".to_owned(),
    };

    let build_version = if git_sha == "unknown" {
        pkg_version
    } else {
        format!("{pkg_version}+{git_sha}")
    };

    println!("cargo:rustc-env=GMIND_GIT_SHA={git_sha}");
    println!("cargo:rustc-env=GMIND_BUILD_VERSION={build_version}");
    println!("cargo:rustc-env=GMIND_TARGET={target}");
}

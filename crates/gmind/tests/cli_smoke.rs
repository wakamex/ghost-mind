use std::path::PathBuf;
use std::process::Command;

fn gmind_bin() -> &'static str {
    env!("CARGO_BIN_EXE_gmind")
}

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

#[test]
fn help_prints_subcommands() {
    let out = Command::new(gmind_bin()).arg("--help").output().unwrap();
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    for cmd in ["instances", "pair", "status", "catalog", "call", "lint", "run"] {
        assert!(stdout.contains(cmd), "missing subcommand {cmd} in --help");
    }
}

#[test]
fn lint_strict_accepts_bundled_missions() {
    let root = workspace_root();
    for file in [
        "missions/nearest-asteroid-shade.json",
        "missions/seek-shade.json",
    ] {
        let out = Command::new(gmind_bin())
            .args(["lint", "--strict"])
            .arg(root.join(file))
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "lint failed for {file}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

#[test]
fn lint_rejects_unknown_field_typo() {
    let dir = std::env::temp_dir();
    let bad = dir.join(format!("gmind-bad-{}.json", std::process::id()));
    std::fs::write(&bad, r#"[{"do": "wait", "secnds": 10}]"#).unwrap();
    let out = Command::new(gmind_bin())
        .args(["lint"])
        .arg(&bad)
        .output()
        .unwrap();
    let _ = std::fs::remove_file(&bad);
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("unknown field"), "unexpected stderr: {stderr}");
}

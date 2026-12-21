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
    for cmd in [
        "instances",
        "doctor",
        "pair",
        "status",
        "events",
        "steps",
        "catalog",
        "call",
        "lint",
        "fmt",
        "hash",
        "explain",
        "plan",
        "apply",
        "run",
    ] {
        assert!(stdout.contains(cmd), "missing subcommand {cmd} in --help");
    }
}

#[test]
fn plain_text_mission_fmt_hash_explain_and_lint() {
    let path = workspace_root().join("missions/nearest-asteroid-shade.gmind");
    let lint = Command::new(gmind_bin())
        .args(["lint", "--strict"])
        .arg(&path)
        .output()
        .unwrap();
    assert!(lint.status.success(), "{}", String::from_utf8_lossy(&lint.stderr));

    let hash = Command::new(gmind_bin())
        .args(["hash"])
        .arg(&path)
        .output()
        .unwrap();
    assert!(hash.status.success());
    assert!(String::from_utf8_lossy(&hash.stdout).len() >= 64);

    let explain = Command::new(gmind_bin())
        .args(["explain"])
        .arg(&path)
        .output()
        .unwrap();
    assert!(explain.status.success());
    let text = String::from_utf8_lossy(&explain.stdout);
    assert!(text.contains("Nearest Asteroid Shade"));
    assert!(text.contains("Scopes used: nav, observe"));

    let fmt = Command::new(gmind_bin())
        .args(["fmt"])
        .arg(&path)
        .output()
        .unwrap();
    assert!(fmt.status.success());
    assert!(String::from_utf8_lossy(&fmt.stdout).contains("allow scopes"));
}

#[test]
fn steps_and_doctor_run_offline() {
    let steps = Command::new(gmind_bin())
        .args(["steps", "--json"])
        .output()
        .unwrap();
    assert!(steps.status.success());
    let parsed: serde_json::Value = serde_json::from_slice(&steps.stdout).unwrap();
    assert!(parsed.as_array().is_some_and(|a| a.len() >= 15));

    let schema = Command::new(gmind_bin())
        .args(["steps", "--schema"])
        .output()
        .unwrap();
    assert!(schema.status.success());
    let schema_json: serde_json::Value = serde_json::from_slice(&schema.stdout).unwrap();
    assert_eq!(schema_json["type"], "array");
    assert!(schema_json["items"]["oneOf"].as_array().is_some_and(|a| a.len() >= 15));

    let doc = Command::new(gmind_bin())
        .args(["doctor", "--json"])
        .output()
        .unwrap();
    assert!(doc.status.success());
    let doc_json: serde_json::Value = serde_json::from_slice(&doc.stdout).unwrap();
    assert!(doc_json["checks"].as_array().is_some_and(|c| !c.is_empty()));
}

#[test]
fn lint_strict_accepts_bundled_missions() {
    let root = workspace_root();
    for file in [
        "missions/nearest-asteroid-shade.json",
        "missions/nearest-asteroid-shade.gmind",
        "missions/mine-and-shade.gmind",
        "missions/seek-shade.json",
        "missions/recharge-in-shade.json",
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

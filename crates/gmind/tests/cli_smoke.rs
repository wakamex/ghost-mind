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
        "hash",
        "explain",
        "keygen",
        "sign",
        "verify",
        "diff",
        "roster",
        "overlay",
        "atlas",
        "daemon",
        "update",
        "plan",
        "replay",
        "when",
        "stack",
        "run",
    ] {
        assert!(stdout.contains(cmd), "missing subcommand {cmd} in --help");
    }

    let ver = Command::new(gmind_bin()).arg("--version").output().unwrap();
    assert!(ver.status.success());
    let ver_str = String::from_utf8_lossy(&ver.stdout);
    assert!(
        ver_str.starts_with("gmind ") && ver_str.contains('+'),
        "expected git SHA in --version output, got: {ver_str}"
    );
}

#[test]
fn steps_help_and_output_show_progress_dict_example() {
    let help = Command::new(gmind_bin()).args(["steps", "--help"]).output().unwrap();
    assert!(help.status.success());
    let help_stdout = String::from_utf8_lossy(&help.stdout);
    assert!(
        help_stdout.contains("progress({\"engines\": 3})"),
        "steps --help should show the progress dict example, got:\n{help_stdout}"
    );
    let out = Command::new(gmind_bin()).arg("steps").output().unwrap();
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("progress({\"engines\": 3})"),
        "gmind steps should show the progress dict example, got:\n{stdout}"
    );
}

#[test]
fn when_ends_with_what_a_log_shows_or_at_the_latest_when_its_time_is_up() {
    use std::io::Write;
    use std::process::Stdio;

    let log = std::env::temp_dir().join(format!("gmind-when-test-{}.ndjson", std::process::id()));
    let line = |kind: &str, name: &str, rest: &str| {
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_millis();
        format!("{{\"kind\":\"{kind}\",\"name\":\"{name}\",\"src\":\"gmind-daemon\",\"ts_ms\":{now},{rest}}}\n")
    };
    let hold = |quantity: u64| {
        let item = format!("{{\"type_name\":\"Ore\",\"quantity\":{quantity}}}");
        line("poll", "list_cargo", &format!("\"result\":{{\"items\":[{item}]}}"))
    };
    let goal = |name: &str| line("decision", name, "\"payload\":{\"goal_id\":\"a\",\"reason\":\"harvest\"}");
    // A command that fails, and names its last argument.
    let tell = format!("{} hash", gmind_bin());
    let met = "UTC: the hold has 5 Ore\n";
    let over = "UTC: mission a is done, without 1 Gem in the hold";
    let late = "UTC: 1 s are over, without 1 Gem in the hold";
    let (five, done) = (|| hold(5), || goal("arbiter") + &hold(4) + &goal("mission_done"));
    let cases: [(&dyn Fn() -> String, _, _, _, _); 7] = [
        (&five, vec![], met, 0, false),
        (&five, vec!["--tell", &tell], met, 1, true),
        (&five, vec!["--tell", &tell, "--within", "60"], met, 0, false),
        (&done, vec![], over, 1, false),
        (&done, vec!["--tell", &tell, "--within", "60"], over, 1, true),
        // The log goes on, or stands still.
        (&String::new, vec!["--tell", &tell, "--within", "1"], late, 1, true),
        (&String::new, vec!["--tell", &tell, "--within", "3"], &late.replace("1 s", "3 s"), 1, true),
    ];
    for (new, more, text, code, told) in cases {
        std::fs::write(&log, hold(9) + &goal("arbiter")).unwrap();
        let mut command = Command::new(gmind_bin());
        command.args(["when", "--hold", "Gem=1", "--hold", "Ore=5", "--log"]).arg(&log).args(&more);
        let started = std::time::Instant::now();
        let mut when = command.stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
        // What is there when it starts is old, so new lines come until it ends.
        while when.try_wait().unwrap().is_none() {
            assert!(started.elapsed().as_secs() < 30, "still waits: {more:?}");
            if !more.contains(&"3") || started.elapsed().as_secs() < 1 {
                let mut log = std::fs::OpenOptions::new().append(true).open(&log).unwrap();
                log.write_all((hold(4) + &new()).as_bytes()).unwrap();
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        let out = when.wait_with_output().unwrap();
        let (line, said) = (String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        assert!(line.contains(text) && line.lines().count() == 1, "{more:?}: {line}{said}");
        assert_eq!(out.status.code(), Some(code), "{more:?}: {line}{said}");
        assert_eq!(said.contains(line.trim_end()), told, "{more:?}: {line}{said}");
    }
    let _ = std::fs::remove_file(&log);
}

#[test]
fn mission_json_and_python_script_lint_hash_and_explain() {
    let json_path = workspace_root().join("missions/nearest-asteroid-shade.json");
    let py_path = workspace_root().join("missions/nearest-asteroid-shade.py");
    for path in [&json_path, &py_path] {
        let lint = Command::new(gmind_bin())
            .args(["lint", "--strict"])
            .arg(path)
            .output()
            .unwrap();
        assert!(lint.status.success(), "{}: {}", path.display(), String::from_utf8_lossy(&lint.stderr));
    }

    let hash = Command::new(gmind_bin())
        .args(["hash"])
        .arg(&json_path)
        .output()
        .unwrap();
    assert!(hash.status.success());
    assert!(String::from_utf8_lossy(&hash.stdout).len() >= 64);

    let explain = Command::new(gmind_bin())
        .args(["explain"])
        .arg(&json_path)
        .output()
        .unwrap();
    assert!(explain.status.success());
    let text = String::from_utf8_lossy(&explain.stdout);
    assert!(text.contains("Scopes used: nav, observe"), "{text}");

    // Real child-process isolation: memory bomb and endless loop die cleanly in `gmind run`.
    let tmp = std::env::temp_dir().join(format!("gmind-script-proc-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let bomb = tmp.join("bomb.py");
    std::fs::write(&bomb, "data = []\nwhile True:\n    data.append('x' * 1000000)\n").unwrap();
    let bomb_out = Command::new(gmind_bin())
        .args(["run", "--max-memory-mb", "8", "--max-turn-ms", "2000"])
        .arg(&bomb)
        .output()
        .unwrap();
    assert!(!bomb_out.status.success(), "memory bomb subprocess must exit non-zero");

    let looper = tmp.join("loop.py");
    std::fs::write(&looper, "while True:\n    pass\n").unwrap();
    let loop_out = Command::new(gmind_bin())
        .args(["run", "--max-turn-ms", "150"])
        .arg(&looper)
        .output()
        .unwrap();
    assert!(!loop_out.status.success(), "endless loop subprocess must exit non-zero");

    // `gmind lint` points out a script with no stuck() check without judging its content.
    let no_stuck = tmp.join("no_stuck.py");
    std::fs::write(
        &no_stuck,
        "r = fly(wait(seconds=5, reason=\"hold_in_shade\", until=\"timer_elapsed\"))\n",
    )
    .unwrap();
    let warn_out = Command::new(gmind_bin())
        .args(["lint", "--json"])
        .arg(&no_stuck)
        .output()
        .unwrap();
    assert!(warn_out.status.success(), "non-strict lint warns without failing");
    let warn_json: serde_json::Value = serde_json::from_slice(&warn_out.stdout).unwrap();
    assert_eq!(warn_json["warnings"], serde_json::json!(1), "{warn_json}");
    assert_eq!(
        warn_json["diagnostics"][0]["code"],
        serde_json::json!("missing_stuck_check"),
        "{warn_json}"
    );
    let strict_fail = Command::new(gmind_bin())
        .args(["lint", "--strict"])
        .arg(&no_stuck)
        .output()
        .unwrap();
    assert!(
        !strict_fail.status.success(),
        "strict lint must flag script missing stuck() check"
    );

    let with_stuck = tmp.join("with_stuck.py");
    std::fs::write(
        &with_stuck,
        "s = see(\"ship\")\nif not s[\"moving\"]:\n    stuck(\"idle\")\n",
    )
    .unwrap();
    let strict_ok = Command::new(gmind_bin())
        .args(["lint", "--strict"])
        .arg(&with_stuck)
        .output()
        .unwrap();
    assert!(
        strict_ok.status.success(),
        "strict lint must accept any script with a stuck() check: {}",
        String::from_utf8_lossy(&strict_ok.stderr)
    );
    let _ = std::fs::remove_dir_all(&tmp);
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
    assert_eq!(schema_json["required"], serde_json::json!(["steps"]), "{schema_json}");
    let kinds = schema_json["$defs"]["Step"]["oneOf"].as_array().unwrap().iter().map(|step| &step["properties"]["do"]["const"]);
    assert_eq!(kinds.map(|kind| kind.as_str().unwrap()).collect::<std::collections::BTreeSet<_>>().len(), parsed.as_array().unwrap().len());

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
    let missions_dir = workspace_root().join("missions");
    let mut files: Vec<std::path::PathBuf> = std::fs::read_dir(&missions_dir)
        .unwrap()
        .filter_map(|entry| {
            let path = entry.ok()?.path();
            let ext = path.extension()?.to_str()?;
            (ext == "gmind" || ext == "json").then_some(path)
        })
        .collect();
    files.sort();
    assert!(!files.is_empty(), "expected bundled missions in {}", missions_dir.display());
    for path in files {
        let out = Command::new(gmind_bin())
            .args(["lint", "--strict"])
            .arg(&path)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "lint failed for {}: {}",
            path.display(),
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

#[test]
fn keygen_sign_and_verify_cli_round_trip_file_and_stdin() {
    use std::io::Write;
    use std::process::Stdio;

    let tmp = std::env::temp_dir().join(format!("gmind-sig-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    let key_path = tmp.join("officer.key.json");
    let roster_path = tmp.join("roster.toml");
    let signed_path = tmp.join("signed.json");
    let mission_src = workspace_root().join("missions/nearest-asteroid-shade.json");

    let keygen = Command::new(gmind_bin())
        .args(["keygen", "--name", "FleetLead", "--role", "fc", "--out"])
        .arg(&key_path)
        .output()
        .unwrap();
    assert!(keygen.status.success(), "{}", String::from_utf8_lossy(&keygen.stderr));
    std::fs::write(&roster_path, &keygen.stdout).unwrap();

    let sign = Command::new(gmind_bin())
        .args(["sign"])
        .arg(&mission_src)
        .arg("--key")
        .arg(&key_path)
        .arg("--out")
        .arg(&signed_path)
        .output()
        .unwrap();
    assert!(sign.status.success(), "{}", String::from_utf8_lossy(&sign.stderr));

    // Signed mission still passes strict lint.
    let lint = Command::new(gmind_bin())
        .args(["lint", "--strict"])
        .arg(&signed_path)
        .output()
        .unwrap();
    assert!(lint.status.success(), "{}", String::from_utf8_lossy(&lint.stderr));

    // Whoever has the officer's key learns from `explain` who has signed.
    for (missions, told) in [
        (vec![&signed_path], "Signature: VERIFIED (mldsa44-ed25519, officer \"FleetLead\" [fc]"),
        (vec![&signed_path, &workspace_root().join("missions/seek-shade.json")], "Signature of \"signed\": VERIFIED"),
    ] {
        let explain = Command::new(gmind_bin()).arg("explain").args(missions).env("GMIND_ROSTER", &roster_path).output().unwrap();
        let said = String::from_utf8_lossy(&explain.stdout);
        assert!(explain.status.success() && said.contains(told) && said.matches("Signature").count() == 1, "{said}");
    }

    // Verify from file path.
    let verify_file = Command::new(gmind_bin())
        .args(["verify"])
        .arg(&signed_path)
        .arg("--roster")
        .arg(&roster_path)
        .arg("--json")
        .output()
        .unwrap();
    assert!(verify_file.status.success(), "{}", String::from_utf8_lossy(&verify_file.stderr));
    let parsed: serde_json::Value = serde_json::from_slice(&verify_file.stdout).unwrap();
    assert_eq!(parsed["valid"], true);
    assert_eq!(parsed["alg"], "mldsa44-ed25519");
    assert_eq!(parsed["officer_name"], "FleetLead");

    // Verify from stdin (`-`, simulating chat/clipboard paste).
    let signed_bytes = std::fs::read(&signed_path).unwrap();
    let mut child = Command::new(gmind_bin())
        .args(["verify", "-", "--roster"])
        .arg(&roster_path)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.as_mut().unwrap().write_all(&signed_bytes).unwrap();
    let verify_stdin = child.wait_with_output().unwrap();
    assert!(verify_stdin.status.success(), "{}", String::from_utf8_lossy(&verify_stdin.stderr));
    assert!(String::from_utf8_lossy(&verify_stdin.stdout).contains("VERIFIED:"));

    // Tampered mission fails verify.
    let tampered_path = tmp.join("tampered.json");
    let tampered = String::from_utf8(signed_bytes)
        .unwrap()
        .replace("\"seconds\": 30", "\"seconds\": 10");
    std::fs::write(&tampered_path, tampered).unwrap();
    let bad_verify = Command::new(gmind_bin())
        .args(["verify"])
        .arg(&tampered_path)
        .arg("--roster")
        .arg(&roster_path)
        .output()
        .unwrap();
    assert!(!bad_verify.status.success());

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn diff_roster_and_overlay_cli_helpers_work_offline() {
    use std::io::Write;
    use std::process::Stdio;

    let tmp = std::env::temp_dir().join(format!("gmind-helpers-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    // 1. Offline mission diff catches newly added scopes and actions.
    let shade = tmp.join("shade.json");
    let mine = tmp.join("mine.json");
    std::fs::write(&shade, r#"{"steps": [{"do": "flight", "to": "shade"}, {"do": "wait", "seconds": 15}]}"#).unwrap();
    std::fs::write(&mine, r#"{"steps": [{"do": "harvest", "kind": "Bone", "stock": 1000, "yields": {"Lampblack": 800}}, {"do": "flight", "to": "shade"}, {"do": "wait", "seconds": 15}]}"#).unwrap();
    let diff_out = Command::new(gmind_bin())
        .args(["diff"])
        .arg(&shade)
        .arg(&mine)
        .output()
        .unwrap();
    assert!(diff_out.status.success(), "{}", String::from_utf8_lossy(&diff_out.stderr));
    let diff_text = String::from_utf8_lossy(&diff_out.stdout);
    assert!(diff_text.contains("scopes added: cargo, industry"), "got: {diff_text}");

    // 2. Roster CLI: keygen -> roster add --from-file - -> roster list -> roster revoke.
    let key_path = tmp.join("officer.key.json");
    let roster_path = tmp.join("roster.toml");
    let keygen = Command::new(gmind_bin())
        .args(["keygen", "--name", "Quartermaster", "--role", "logistics", "--out"])
        .arg(&key_path)
        .output()
        .unwrap();
    assert!(keygen.status.success());

    let mut add_child = Command::new(gmind_bin())
        .args(["roster", "add", "--roster"])
        .arg(&roster_path)
        .args(["--from-file", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    add_child.stdin.as_mut().unwrap().write_all(&keygen.stdout).unwrap();
    let add_out = add_child.wait_with_output().unwrap();
    assert!(add_out.status.success(), "{}", String::from_utf8_lossy(&add_out.stderr));

    let list_out = Command::new(gmind_bin())
        .args(["roster", "list", "--roster"])
        .arg(&roster_path)
        .output()
        .unwrap();
    assert!(list_out.status.success());
    assert!(String::from_utf8_lossy(&list_out.stdout).contains("[active] Quartermaster"));

    let revoke_out = Command::new(gmind_bin())
        .args(["roster", "revoke", "--roster"])
        .arg(&roster_path)
        .arg("Quartermaster")
        .output()
        .unwrap();
    assert!(revoke_out.status.success(), "{}", String::from_utf8_lossy(&revoke_out.stderr));

    let list_after = Command::new(gmind_bin())
        .args(["roster", "list", "--roster"])
        .arg(&roster_path)
        .output()
        .unwrap();
    assert!(String::from_utf8_lossy(&list_after.stdout).contains("[REVOKED] Quartermaster"));

    // 3. Overlay CLI: init -> add-avoid -> show --json -> remove-avoid.
    let overlay_path = tmp.join("overlay.toml");
    let init_out = Command::new(gmind_bin())
        .args(["overlay", "init", "--overlay"])
        .arg(&overlay_path)
        .output()
        .unwrap();
    assert!(init_out.status.success(), "{}", String::from_utf8_lossy(&init_out.stderr));

    let avoid_out = Command::new(gmind_bin())
        .args(["overlay", "add-avoid", "--overlay"])
        .arg(&overlay_path)
        .args([
            "--name", "Hostile Camp",
            "--system", "30000001",
            "--x", "-15000",
            "--y", "200",
            "--z", "0",
            "--radius", "25000",
        ])
        .output()
        .unwrap();
    assert!(avoid_out.status.success(), "{}", String::from_utf8_lossy(&avoid_out.stderr));

    let show_out = Command::new(gmind_bin())
        .args(["overlay", "show", "--overlay"])
        .arg(&overlay_path)
        .arg("--json")
        .output()
        .unwrap();
    assert!(show_out.status.success());
    let show_json: serde_json::Value = serde_json::from_slice(&show_out.stdout).unwrap();
    assert_eq!(show_json["overlay"]["avoid_zones"][0]["name"], "Hostile Camp");

    let rm_avoid = Command::new(gmind_bin())
        .args(["overlay", "remove-avoid", "--overlay"])
        .arg(&overlay_path)
        .arg("Hostile Camp")
        .output()
        .unwrap();
    assert!(rm_avoid.status.success(), "{}", String::from_utf8_lossy(&rm_avoid.stderr));

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn stack_cli_add_explain_and_remove_work_offline() {
    let tmp = std::env::temp_dir().join(format!("gmind-stack-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    let stack_path = tmp.join("active.toml");
    let shade = workspace_root().join("missions/nearest-asteroid-shade.json");
    let craft = tmp.join("craft-salves.json");
    std::fs::write(
        &craft,
        r#"{"name": "Craft Thermal Salves", "requires": {"modules": ["Emergency Printer"]}, "steps": [{"do": "craft", "module": "Emergency Printer", "recipe_id": 121, "runs": 2}]}"#,
    )
    .unwrap();

    let add1 = Command::new(gmind_bin())
        .env("GMIND_DAEMON_DIR", &tmp)
        .args(["stack", "add"])
        .arg(&stack_path)
        .args(["--priority", "1", "--id", "shade-run"])
        .arg(&shade)
        .output()
        .unwrap();
    assert!(add1.status.success(), "{}", String::from_utf8_lossy(&add1.stderr));

    let add2 = Command::new(gmind_bin())
        .env("GMIND_DAEMON_DIR", &tmp)
        .args(["stack", "add"])
        .arg(&stack_path)
        .args(["--priority", "2", "--id", "salve-batch"])
        .arg(&craft)
        .output()
        .unwrap();
    assert!(add2.status.success(), "{}", String::from_utf8_lossy(&add2.stderr));

    let explain = Command::new(gmind_bin())
        .arg("explain")
        .arg(&stack_path)
        .output()
        .unwrap();
    assert!(explain.status.success(), "{}", String::from_utf8_lossy(&explain.stderr));
    let out = String::from_utf8_lossy(&explain.stdout);
    assert!(out.contains("P0 Safety"), "unexpected output: {out}");
    let merged_section = out.split("Merged execution order:").nth(1).unwrap();
    let place_of = |step: &str| merged_section.find(step).unwrap_or_else(|| panic!("no {step}: {merged_section}"));
    let places = [
        "1. [P1 shade-run | fg] Fly into",
        "2. [P2 salve-batch | bg] Craft",
        "3. [P1 shade-run | fg] Wait up to 30 seconds for hold_in_shade (until timer_elapsed)",
    ]
    .map(place_of);
    assert!(places.is_sorted(), "unexpected merged order:\n{merged_section}");

    let rm = Command::new(gmind_bin())
        .args(["stack", "remove"])
        .arg(&stack_path)
        .arg("salve-batch")
        .output()
        .unwrap();
    assert!(rm.status.success(), "{}", String::from_utf8_lossy(&rm.stderr));

    let by_hand = |args: &[&str]| {
        let mut add = Command::new(gmind_bin());
        add.env("GMIND_DAEMON_DIR", &tmp).args(["stack", "add"]).arg(&stack_path);
        let out = add.args(["--priority", "1"]).args(args).output().unwrap();
        let stack = std::fs::read_to_string(&stack_path).unwrap();
        (out.status.success(), stack, String::from_utf8_lossy(&out.stderr).into_owned())
    };
    let steps = || std::fs::read_to_string(tmp.join("by-hand.json")).unwrap();
    let (added, stack, err) = by_hand(&["--step", r#"{"do": "creche_exit"}"#]);
    assert!(added && stack.contains("\"creche_exit-") && steps().contains("creche_exit"), "{stack}\n{err}");
    let travel = r#"{"do": "flight", "to": "object", "target": "12345", "gap": 500}"#;
    let (added, stack, err) = by_hand(&["--step", r#"{"do": "undock"}"#, "--step", travel]);
    assert!(added && stack.contains("\"undock-") && !stack.contains("creche_exit"), "{stack}\n{err}");
    assert!(stack.contains("shade-run"), "the missions stay: {stack}");
    let flown = steps();
    assert!(flown.find("undock").unwrap() < flown.find("12345").unwrap(), "{flown}");
    for (wrong, why) in [
        (&["--step", "fly there"][..], "plain-text `.gmind`"),
        (&["--step", r#"{"do": "flight", "to": "point"}"#], "missing field `point`"),
        (&["--step", r#"{"do": "undock"}"#, "missions/x.json"], "cannot be used with"),
        (&[], "required arguments"),
    ] {
        let (added, now, err) = by_hand(wrong);
        assert!(!added && err.contains(why), "{wrong:?}: {err}");
        assert_eq!((now, steps()), (stack.clone(), flown.clone()), "{wrong:?} changed the stack");
    }

    let _ = std::fs::remove_dir_all(&tmp);
}

/// A folder of its own for the test `tag`, and the program in it: it returns whether it succeeded, and what it said.
fn gmind_in(tag: &str) -> (PathBuf, impl Fn(&[&str]) -> (bool, String)) {
    let dir = std::env::temp_dir().join(format!("gmind-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let folder = dir.clone();
    let gmind = move |args: &[&str]| {
        let mut gmind = Command::new(gmind_bin());
        let out = gmind.current_dir(&folder).env("GMIND_DAEMON_DIR", &folder).args(args).output().unwrap();
        let text = |bytes: &[u8]| String::from_utf8_lossy(bytes).into_owned();
        (out.status.success(), text(&out.stderr) + &text(&out.stdout))
    };
    (dir, gmind)
}

#[test]
fn a_command_that_is_gone_names_the_one_that_does_it_now() {
    let (dir, gmind) = gmind_in("gone");
    for (typed, now) in [
        (&["apply", "run.plan.json", "--stop-only"][..], "`gmind run`"),
        (&["stack", "run", "stack.toml", "--log", "watch.ndjson"], "`gmind run`"),
        (&["stack", "run", "--json", "stack.toml"], "`gmind run`"),
        (&["stack", "apply", "stack.plan.json"], "`gmind run`"),
        (&["stack", "plan", "--mission", "1:a.gmind", "--out", "stack.plan.json"], "`gmind plan`"),
        (&["stack", "explain", "--file", "stack.toml"], "`gmind explain`"),
    ] {
        let (done, said) = gmind(typed);
        assert!(!done && said.contains(now), "{typed:?}: {said}");
    }
    for (help, gone) in [(&["--help"][..], "apply "), (&["stack", "--help"], "Replaced")] {
        assert!(!gmind(help).1.contains(gone), "{help:?} still offers {gone}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn missions_are_given_one_by_one_or_in_a_stack_file() {
    let (dir, gmind) = gmind_in("several");
    let write = |name: &str, text: &str| std::fs::write(dir.join(name), text).unwrap();
    write("hold.json", r#"{"name": "Hold", "steps": [{"do": "wait", "seconds": 7}]}"#);
    write("away.json", r#"{"steps": [{"do": "undock"}]}"#);
    write("stack.toml", "format = 1\n[[missions]]\nid = \"out\"\npriority = 1\npath = \"away.json\"\n\
        [[missions]]\nid = \"rest\"\npriority = 2\npath = \"hold.json\"\n");
    for (args, told) in [
        (&["explain", "hold.json"][..], &["Mission: Hold", "7 s"][..]),
        (&["explain", "hold.json", "away.json"], &["P1 \"Hold\"", "P2 \"away\"", "1. [P1 Hold | bg]", "2. [P2 away | fg]"]),
        (&["explain", "stack.toml"], &["P1 \"out\"", "P2 \"rest\"", "7 s"]),
    ] {
        let (done, said) = gmind(args);
        assert!(done && told.iter().all(|part| said.contains(part)), "{args:?}: {said}");
    }
    for (args, why) in [
        (&["stack.toml", "away.json"][..], "give no other file"),
        (&["away.json", "stack.toml"], "give no other file"),
        (&["away.json", "away.json"], "two missions are named \"away\""),
        (&["missing.toml"], "missing.toml"),
        (&[], "required arguments"),
    ] {
        let (done, said) = gmind(&[&["plan"][..], args].concat());
        assert!(!done && said.contains(why), "plan {args:?}: {said}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_saved_plan_is_no_mission_and_one_of_another_version_is_refused() {
    let (dir, gmind) = gmind_in("plans");
    let plan = |format: u32| format!(r#"{{"format": {format}, "plan_sha256": "ab", "steps": []}}"#);
    std::fs::write(dir.join("old.plan.json"), plan(1)).unwrap();
    std::fs::write(dir.join("cut.plan.json"), plan(2)).unwrap();
    for (args, why) in [
        (&["run", "old.plan.json"][..], "another version of gmind has saved this plan; re-run `gmind plan`"),
        (&["run", "cut.plan.json"], "missing field"),
        (&["plan", "cut.plan.json"], "unknown field"),
    ] {
        let (done, said) = gmind(args);
        assert!(!done && said.contains(why), "{args:?}: {said}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn removed_gmind_and_legacy_allow_params_repeat_are_refused_everywhere() {
    let (tmp, gmind) = gmind_in("removed");
    let raw_call = r#"{"do": "call", "command": "set_module_online", "arguments": {"module_id": 1, "online": true}}"#;
    let legacy_allow = format!(r#"{{"allow": {{"scopes": ["observe"]}}, "steps": [{raw_call}]}}"#);
    for (name, text) in [
        ("legacy-allow.json", legacy_allow.as_str()),
        ("legacy.gmind", "mission \"Look around\"\nallow scopes observe\n---\nundock\n"),
        ("legacy-params.json", r#"{"params": {}, "steps": [{"do": "undock"}]}"#),
        ("overlay.toml", "[fuel]\nhome_mission = \"legacy-allow.json\"\n"),
    ] {
        std::fs::write(tmp.join(name), text).unwrap();
    }
    for (mission, why) in [
        ("legacy-allow.json", "allow"),
        ("legacy.gmind", ".gmind"),
        ("legacy-params.json", "params"),
    ] {
        let entry = format!("format = 1\n[[missions]]\nid = \"one\"\npriority = 1\npath = \"{mission}\"\n");
        std::fs::write(tmp.join("by-hand.toml"), entry).unwrap();
        for way in [
            &["lint", mission][..],
            &["run", mission],
            &["run", "--dry-run", mission],
            &["plan", mission],
            &["stack", "add", "stack.toml", mission],
            &["run", "by-hand.toml"],
            &["plan", "by-hand.toml"],
        ] {
            let (done, said) = gmind(way);
            assert!(!done && said.contains(why), "{way:?}: {said}");
        }
    }
    assert!(!tmp.join("stack.toml").exists());
    let (done, said) = gmind(&["daemon", "run", "--stack", "stack.toml", "--overlay", "overlay.toml"]);
    assert!(!done && said.contains("the home mission legacy-allow.json") && said.contains("allow"), "{said}");

    // Typing a JSON step with --step works directly.
    for step in [r#"{"do": "undock"}"#, raw_call] {
        let (added, said) = gmind(&["stack", "add", "stack.toml", "--step", step]);
        assert!(added, "{step}: {said}");
        let (passes, said) = gmind(&["lint", "by-hand.json"]);
        assert!(passes, "{step}: {said}");
    }
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn stack_add_shares_the_stack_and_tells_a_program_what_is_on_it() {
    let tmp = std::env::temp_dir().join(format!("gmind-stack-share-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(tmp.join("elsewhere")).unwrap();
    let craft = r#"[{"do": "recharge", "to": 9.0}, {"do": "use", "type": "Salve"}]"#;
    for (name, steps) in [("trip", r#"[{"do": "undock"}, {"do": "flight", "to": "shade"}]"#), ("prints", craft), ("more", craft)] {
        let mission = format!(r#"{{"steps": {steps}}}"#);
        std::fs::write(tmp.join(format!("{name}.json")), mission).unwrap();
    }
    let stack = |folder: &str, args: &[&str]| {
        let mut gmind = Command::new(gmind_bin());
        gmind.current_dir(tmp.join(folder)).env("GMIND_DAEMON_DIR", &tmp).arg("stack").args(args);
        gmind
    };
    let run = |folder: &str, args: &[&str]| {
        let out = stack(folder, args).output().unwrap();
        let text = |bytes: &[u8]| String::from_utf8_lossy(bytes).into_owned();
        (out.status.success(), text(&out.stdout), text(&out.stderr))
    };
    let listed = |args: &[&str]| {
        let (done, out, err) = run("", args);
        assert!(done, "{args:?}: {err}");
        let out: serde_json::Value = serde_json::from_str(&out).unwrap();
        let missions = out["missions"].as_array().unwrap().iter();
        let missions = missions.map(|m| format!("{}{} {} {}", m["priority"], m["id"], m["state"], m["steps_left"]));
        (out["id"].as_str().unwrap_or_default().to_owned(), missions.collect::<Vec<_>>().join("\n").replace('"', ""))
    };

    let (_, prints) = listed(&["add", "active.toml", "prints.json", "--json"]);
    assert_eq!(prints, "2prints machines [{do:recharge,to:9.0},{do:use,type:Salve}]");
    let trip = "1trip flies [{do:undock},{do:flight,to:shade}]";
    assert_eq!(listed(&["add", "active.toml", "trip.json", "--json"]), ("trip".into(), format!("{trip}\n{prints}")));
    assert_eq!(listed(&["list", "active.toml", "--json"]), (String::new(), format!("{trip}\n{prints}")));
    let (_, shown, _) = run("", &["list", "active.toml"]);
    assert!(shown.contains("P1 \"trip\" flies the ship, 2 of 2 step(s) left"), "{shown}");

    // The daemon has flown the trip, and flies each id only once.
    let mission = gmind_mission::parse_mission_doc_file(&tmp.join("trip.json")).unwrap();
    let flown = format!("trip:{}", gmind_mission::mission_sha256(&mission).unwrap());
    let state = serde_json::json!({"version": 1, "goals": [], "completed_missions": [flown], "updated_ms": 0});
    std::fs::write(tmp.join("daemon_state.json"), state.to_string()).unwrap();
    assert_eq!(listed(&["list", "active.toml", "--json"]).1, format!("1trip ended []\n{prints}"));
    let (added, _, err) = run("", &["add", "active.toml", "--id", "trip", "trip.json"]);
    assert!(!added && err.contains("give it another --id"), "{err}");
    let (id, missions) = listed(&["add", "active.toml", "trip.json", "--json"]);
    assert!(id.starts_with("trip-"), "{id}");
    assert_eq!(missions, format!("{}\n{prints}", trip.replace("trip", &id)));

    // The daemon finds the file of a mission that was added from another folder, and a priority changes no other.
    let (added, out, err) = run("elsewhere", &["add", "../active.toml", "--priority", "1", "../trip.json", "--id", "next"]);
    assert!(added && out.contains("Added P1 \"next\"") && !out.contains("Took off"), "{out}\n{err}");
    let next = trip.replace("trip", "next");
    assert_eq!(listed(&["list", "active.toml", "--json"]).1, format!("{}\n{next}\n{prints}", trip.replace("trip", &id)));

    // Two that change the stack at the same time wait for each other.
    let before = std::fs::read_to_string(tmp.join("active.toml")).unwrap();
    let locked = std::fs::File::create(tmp.join("active.toml.lock")).unwrap();
    locked.lock().unwrap();
    let args = [["add", "active.toml", "more.json"], ["remove", "active.toml", "prints"]];
    let mut calls = args.map(|args| stack("", &args).stdout(std::process::Stdio::null()).spawn().unwrap());
    std::thread::sleep(std::time::Duration::from_millis(300));
    assert!(calls.iter_mut().all(|call| call.try_wait().unwrap().is_none()), "they wait for the lock");
    assert_eq!(std::fs::read_to_string(tmp.join("active.toml")).unwrap(), before);
    drop(locked);
    assert!(calls.iter_mut().all(|call| call.wait().unwrap().success()));
    let missions = listed(&["list", "active.toml", "--json"]).1;
    assert!(missions.contains("more machines") && !missions.contains("prints"), "{missions}");
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn atlas_and_daemon_cli_helpers_work_offline() {
    let tmp = std::env::temp_dir().join(format!(
        "gmind_atlas_daemon_cli_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&tmp).unwrap();
    let atlas_path = tmp.join("atlas.json");
    let ctrl_path = tmp.join("daemon.control.json");
    let status_path = tmp.join("daemon.status.json");

    let add_shade = Command::new(gmind_bin())
        .args(["atlas", "add-shade", "--atlas"])
        .arg(&atlas_path)
        .args([
            "--system", "42",
            "--system-name", "SYS-TEST",
            "--x", "50000", "--y", "0", "--z", "0",
        ])
        .output()
        .unwrap();
    assert!(add_shade.status.success(), "{}", String::from_utf8_lossy(&add_shade.stderr));

    let add_kz = Command::new(gmind_bin())
        .args(["atlas", "add-kill-zone", "--atlas"])
        .arg(&atlas_path)
        .args([
            "--system", "42",
            "--label", "Hostile Camp",
            "--x", "12000", "--y", "0", "--z", "0",
        ])
        .output()
        .unwrap();
    assert!(add_kz.status.success(), "{}", String::from_utf8_lossy(&add_kz.stderr));

    let show = Command::new(gmind_bin())
        .args(["atlas", "show", "--atlas"])
        .arg(&atlas_path)
        .args(["--system", "42", "--json"])
        .output()
        .unwrap();
    assert!(show.status.success(), "{}", String::from_utf8_lossy(&show.stderr));
    let parsed: serde_json::Value = serde_json::from_slice(&show.stdout).unwrap();
    assert_eq!(parsed["system_name"], "SYS-TEST");
    assert_eq!(parsed["shades"].as_array().unwrap().len(), 1);
    assert_eq!(parsed["kill_zones"].as_array().unwrap().len(), 1);

    let stop = Command::new(gmind_bin())
        .args(["daemon", "stop", "--control"])
        .arg(&ctrl_path)
        .args(["--reason", "smoke"])
        .output()
        .unwrap();
    assert!(stop.status.success(), "{}", String::from_utf8_lossy(&stop.stderr));
    assert!(ctrl_path.exists());

    let swap = Command::new(gmind_bin())
        .args(["daemon", "swap", "--control"])
        .arg(&ctrl_path)
        .args(["--reason", "upgrade"])
        .output()
        .unwrap();
    assert!(swap.status.success(), "{}", String::from_utf8_lossy(&swap.stderr));
    assert!(std::fs::read_to_string(&ctrl_path).unwrap().contains("\"swap\""));

    let park = Command::new(gmind_bin())
        .args(["daemon", "park", "--control"])
        .arg(&ctrl_path)
        .args(["--reason", "emergency"])
        .output()
        .unwrap();
    assert!(park.status.success(), "{}", String::from_utf8_lossy(&park.stderr));
    assert!(std::fs::read_to_string(&ctrl_path).unwrap().contains("\"park\""));

    let unpark = Command::new(gmind_bin())
        .args(["daemon", "park", "--control"])
        .arg(&ctrl_path)
        .arg("--clear")
        .output()
        .unwrap();
    assert!(unpark.status.success(), "{}", String::from_utf8_lossy(&unpark.stderr));
    assert!(!ctrl_path.exists());

    let status = Command::new(gmind_bin())
        .args(["daemon", "status", "--status"])
        .arg(&status_path)
        .arg("--json")
        .output()
        .unwrap();
    assert!(status.status.success(), "{}", String::from_utf8_lossy(&status.stderr));
    assert_eq!(String::from_utf8_lossy(&status.stdout).trim(), "null");

    let stale_check = Command::new(gmind_bin())
        .args(["daemon", "status", "--status"])
        .arg(&status_path)
        .args(["--max-stale-s", "20", "--json"])
        .output()
        .unwrap();
    assert!(!stale_check.status.success(), "missing status file must fail --max-stale-s health gate");
    assert!(String::from_utf8_lossy(&stale_check.stdout).contains("\"healthy\": false"));

    let shadow_help = Command::new(gmind_bin())
        .args(["daemon", "shadow", "--help"])
        .output()
        .unwrap();
    assert!(shadow_help.status.success());
    let shadow_text = String::from_utf8_lossy(&shadow_help.stdout);
    assert!(shadow_text.contains("--log"));
    assert!(shadow_text.contains("--overlay"));
    assert!(shadow_text.contains("--share"));

    let events_help = Command::new(gmind_bin())
        .args(["events", "--help"])
        .output()
        .unwrap();
    assert!(events_help.status.success());
    assert!(String::from_utf8_lossy(&events_help.stdout).contains("--limit"));

    let run_help = Command::new(gmind_bin())
        .args(["daemon", "run", "--help"])
        .output()
        .unwrap();
    assert!(run_help.status.success());
    let run_text = String::from_utf8_lossy(&run_help.stdout);
    assert!(run_text.contains("--detour-hook-timeout-ms"));
    assert!(run_text.contains("--render-off"));
    assert!(run_text.contains("--overlay"));
    assert!(run_text.contains("--deadman-timeout-s"));
    assert!(run_text.contains("--fallback-cmd"));
    assert!(run_text.contains("--on-client-exit"));
    assert!(run_text.contains("--client-exit-after-s"));

    let detour_help = Command::new(gmind_bin())
        .args(["detour", "--help"])
        .output()
        .unwrap();
    assert!(detour_help.status.success());
    let detour_text = String::from_utf8_lossy(&detour_help.stdout);
    assert!(detour_text.contains("--to"));
    assert!(detour_text.contains("--hook"));
    assert!(detour_text.contains("--max-triangles"));

    // Private mission pack import (local directory) + list + short-name explain lookup.
    let pack_src = tmp.join("my-tribe");
    let missions_dir = tmp.join("missions-root");
    std::fs::create_dir_all(&pack_src).unwrap();
    std::fs::write(
        pack_src.join("shade-hold.json"),
        r#"{"name": "Tribe Shade Hold", "steps": [{"do": "flight", "to": "object", "target": {"category": "Asteroid"}, "shade": true}, {"do": "wait", "seconds": 10}]}"#,
    )
    .unwrap();
    let imp = Command::new(gmind_bin())
        .args(["pack", "import"])
        .arg(&pack_src)
        .arg("--dir")
        .arg(&missions_dir)
        .arg("--json")
        .output()
        .unwrap();
    assert!(imp.status.success(), "{}", String::from_utf8_lossy(&imp.stderr));
    let imp_json: serde_json::Value = serde_json::from_slice(&imp.stdout).unwrap();
    assert_eq!(imp_json["pack"], "my-tribe");
    assert_eq!(imp_json["missions"].as_array().unwrap().len(), 1);

    let list = Command::new(gmind_bin())
        .args(["pack", "list", "--dir"])
        .arg(&missions_dir)
        .arg("--json")
        .output()
        .unwrap();
    assert!(list.status.success(), "{}", String::from_utf8_lossy(&list.stderr));
    assert!(String::from_utf8_lossy(&list.stdout).contains("my-tribe/shade-hold"));

    let explain_short = Command::new(gmind_bin())
        .env("GMIND_MISSIONS_DIR", &missions_dir)
        .args(["explain", "my-tribe/shade-hold"])
        .output()
        .unwrap();
    assert!(
        explain_short.status.success(),
        "{}",
        String::from_utf8_lossy(&explain_short.stderr)
    );
    assert!(String::from_utf8_lossy(&explain_short.stdout).contains("Tribe Shade Hold"));

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn public_hygiene_rejects_private_paths_and_internal_client_refs() {
    // Tokens split with format! so this test file itself never embeds forbidden literals.
    let forbidden: &[(&str, String)] = &[
        ("local workspace path", format!("/{}/", "code")),
        ("local user home path", format!("/{}/", "home")),
        ("local external-disk path", format!("/{}", "seagate")),
        ("client code archive ref", format!("{}.{}", "code", "ccp")),
        ("client frontier path", format!("{}/", "frontier")),
        ("client dogma path", format!("{}/", "dogma")),
        ("real 19-digit ball id", format!("{}{}", "922337", "20368")),
        ("em dash", "\u{2014}".to_owned()),
    ];

    fn check_live_game_ids(line: &str) -> Option<&'static str> {
        let bytes = line.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i].is_ascii_digit() {
                let start = i;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                let run = &line[start..i];
                if run.len() == 13
                    && let Some(tail) = run.strip_prefix("100000")
                    && tail.parse::<u64>().is_ok_and(|n| n >= 1_000_000)
                {
                    return Some("real 13-digit live item/module id");
                }
                if run.len() == 8
                    && run.starts_with("300")
                    && run.parse::<u64>().is_ok_and(|n| n >= 30_001_000)
                {
                    return Some("real 8-digit live solar_system_id");
                }
                if run.len() == 10 && run.starts_with("211") {
                    return Some("real 10-digit live character_id");
                }
            } else {
                i += 1;
            }
        }
        None
    }

    fn walk(dir: &std::path::Path, out: &mut Vec<PathBuf>) {
        let Ok(rd) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_dir() {
                walk(&p, out);
            } else if p.is_file() {
                out.push(p);
            }
        }
    }

    let root = workspace_root();
    let mut files = Vec::new();
    for top in ["README.md", "AGENTS.md", "CONTRIBUTING.md", "RELEASES.md"] {
        let p = root.join(top);
        if p.exists() {
            files.push(p);
        }
    }
    for sub in ["crates", "docs", "missions", "packaging", "release-notes"] {
        walk(&root.join(sub), &mut files);
    }

    let mut violations = Vec::new();
    for path in files {
        let Ok(text) = std::fs::read_to_string(&path) else {
            continue;
        };
        for (line_no, line) in text.lines().enumerate() {
            for (label, needle) in forbidden {
                if line.contains(needle.as_str()) {
                    violations.push(format!(
                        "{}:{} matched {label}",
                        path.strip_prefix(&root).unwrap_or(&path).display(),
                        line_no + 1
                    ));
                }
            }
            if let Some(label) = check_live_game_ids(line) {
                violations.push(format!(
                    "{}:{} matched {label}",
                    path.strip_prefix(&root).unwrap_or(&path).display(),
                    line_no + 1
                ));
            }
        }
    }

    assert!(
        violations.is_empty(),
        "public hygiene violations found:\n{}",
        violations.join("\n")
    );
}

/// The flight modules plan the way and its heat, so whatever flies the ship goes through them.
#[test]
fn only_the_flight_modules_steer_the_ship() {
    const FLY: [&str; 6] = ["fly_to", "approach", "dock", "set_throttle", "set_flight_input", "set_flight_mode"];
    // Besides them the helm holds the ship in a fight, and `leap_bursts` measures the engines.
    const MAY: [&str; 3] = ["gmind-nav/src/exec/", "gmind-spec/src/helm.rs", "gmind-industry/src/exec/bursts.rs"];
    let steers = |source: &str| {
        let words: String = source.split_whitespace().collect();
        FLY.iter().copied().find(|fly| ["call(", "call_raw(", "order(client,", "order_flight(client,"].iter().any(|by| words.contains(&format!("{by}\"{fly}\""))))
    };
    assert_eq!(steers("client\n  .call(\n \"fly_to\", args)"), Some("fly_to"));
    assert_eq!(steers(r#"client.call("get_ship_state", json!({"do": "dock"}))"#), None);

    let crates = workspace_root().join("crates");
    let (mut dirs, mut seen, mut wrong) = (vec![crates.clone()], 0, Vec::new());
    while let Some(dir) = dirs.pop() {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            let name = path.strip_prefix(&crates).unwrap().to_string_lossy().replace('\\', "/");
            if path.is_dir() {
                if !["/tests", "_tests", "gmind-testgame"].iter().any(|end| name.ends_with(end)) {
                    dirs.push(path);
                }
            } else if name.ends_with(".rs") && !name.ends_with("tests.rs") {
                seen += 1;
                let source = std::fs::read_to_string(&path).unwrap();
                let shipped = source.split("#[cfg(test)]\nmod tests").next().unwrap().split("#[cfg(test)]\npub(crate) mod tests").next().unwrap();
                if let Some(fly) = steers(shipped).filter(|_| !MAY.iter().any(|may| name.starts_with(may))) {
                    wrong.push(format!("{name} calls {fly}"));
                }
            }
        }
    }
    assert!(seen > 50 && wrong.is_empty(), "fly with gmind-nav instead: {wrong:?}");
}

#[cfg(feature = "comms")]
/// RELEASES.md says how to write the file again.
#[test]
fn the_archives_carry_the_license_of_every_library() {
    let read = |name: &str| std::fs::read_to_string(workspace_root().join(name)).unwrap().replace("\r\n", "\n");
    let (licenses, manifest, lock) = (read("THIRD_PARTY_LICENSES.txt"), read("Cargo.toml"), read("Cargo.lock"));
    let rule = "=".repeat(80) + "\n";
    let titles = licenses.split(&rule).skip(1).filter_map(|text| text.lines().next()?.split_once(", for "));
    let covered: Vec<_> = titles.flat_map(|(_, libraries)| libraries.split(", ")).collect();
    for library in &covered {
        let (name, version) = library.rsplit_once(' ').unwrap();
        let entry = format!("name = \"{name}\"\nversion = \"{version}\"\n");
        assert!(lock.contains(&entry), "Cargo.lock has no {library}");
    }
    let dependencies = manifest.split_once("[workspace.dependencies]").unwrap().1;
    let names = dependencies.lines().filter_map(|line| Some(line.split_once(" = ")?.0));
    // Only tests use tempfile.
    for name in names.filter(|name| *name != "tempfile") {
        assert!(covered.iter().any(|library| library.starts_with(&format!("{name} "))), "no license of {name}");
    }
}

#[test]
fn comms_and_roster_peer_cli_work_offline() {
    let tmp = std::env::temp_dir().join(format!("gmind-comms-cli-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    let cfg_path = tmp.join("comms.toml");
    let roster_path = tmp.join("roster.toml");

    let init_out = Command::new(gmind_bin())
        .args(["comms", "init", "--config"])
        .arg(&cfg_path)
        .args(["--name", "pilot-a", "--relay", "wss://relay.example.invalid", "--json"])
        .output()
        .unwrap();
    assert!(
        init_out.status.success(),
        "{}",
        String::from_utf8_lossy(&init_out.stderr)
    );
    let init_json: serde_json::Value = serde_json::from_slice(&init_out.stdout).unwrap();
    let npub = init_json["npub"].as_str().unwrap();
    assert!(npub.starts_with("npub1"));

    let relays_out = Command::new(gmind_bin())
        .args(["comms", "relays", "--config"])
        .arg(&cfg_path)
        .args(["--add", "wss://relay2.example.invalid", "--json"])
        .output()
        .unwrap();
    assert!(relays_out.status.success());
    let relays_json: serde_json::Value = serde_json::from_slice(&relays_out.stdout).unwrap();
    assert_eq!(relays_json["relays"].as_array().unwrap().len(), 2);
    assert_eq!(relays_json["auto_relays"], false);

    let no_auto_out = Command::new(gmind_bin())
        .args(["comms", "relays", "--config"])
        .arg(&cfg_path)
        .args(["--no-auto", "--json"])
        .output()
        .unwrap();
    assert!(no_auto_out.status.success());
    let no_auto_json: serde_json::Value = serde_json::from_slice(&no_auto_out.stdout).unwrap();
    assert_eq!(no_auto_json["auto_relays"], false);

    let peer_add = Command::new(gmind_bin())
        .args(["roster", "peer-add", "--roster"])
        .arg(&roster_path)
        .args(["--alias", "pilot-a", "--npub", npub, "--kind", "human"])
        .output()
        .unwrap();
    assert!(
        peer_add.status.success(),
        "{}",
        String::from_utf8_lossy(&peer_add.stderr)
    );

    let list_out = Command::new(gmind_bin())
        .args(["roster", "list", "--roster"])
        .arg(&roster_path)
        .arg("--json")
        .output()
        .unwrap();
    assert!(list_out.status.success());
    let list_json: serde_json::Value = serde_json::from_slice(&list_out.stdout).unwrap();
    assert_eq!(list_json["peers"][0]["alias"], "pilot-a");
    assert_eq!(list_json["peers"][0]["kind"], "human");

    let inbox_out = Command::new(gmind_bin())
        .args(["comms", "inbox", "--config"])
        .arg(&cfg_path)
        .args(["--roster"])
        .arg(&roster_path)
        .args(["--unread", "--json"])
        .output()
        .unwrap();
    assert!(
        inbox_out.status.success(),
        "{}",
        String::from_utf8_lossy(&inbox_out.stderr)
    );
    let inbox_json: serde_json::Value = serde_json::from_slice(&inbox_out.stdout).unwrap();
    assert_eq!(inbox_json["returned"], 0);

    let revoke_out = Command::new(gmind_bin())
        .args(["roster", "peer-revoke", "--roster"])
        .arg(&roster_path)
        .arg("pilot-a")
        .output()
        .unwrap();
    assert!(revoke_out.status.success());

    let profile_help = Command::new(gmind_bin())
        .args(["comms", "profile", "--help"])
        .output()
        .unwrap();
    assert!(profile_help.status.success());
    let profile_empty = Command::new(gmind_bin())
        .args(["comms", "profile", "--config"])
        .arg(&cfg_path)
        .args(["--name", "   "])
        .output()
        .unwrap();
    assert!(!profile_empty.status.success());
    assert!(
        String::from_utf8_lossy(&profile_empty.stderr).contains("profile name cannot be empty"),
        "{}",
        String::from_utf8_lossy(&profile_empty.stderr)
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

/// The folder of a member who has a key, that key, and their `gmind`, which tells whether it did as asked, and what it
/// said.
#[cfg(feature = "comms")]
fn member(tag: &str) -> (PathBuf, String, impl Fn(&[&str]) -> (bool, String)) {
    let tmp = std::env::temp_dir().join(format!("gmind-{tag}-cli-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let home = tmp.clone();
    let gmind = move |args: &[&str]| {
        let mut command = Command::new(gmind_bin());
        command.args(args).env("GMIND_COMMS", home.join("comms.toml")).env("GMIND_ROSTER", home.join("roster.toml"));
        command.env("GMIND_OVERLAY", home.join("overlay.toml")).env("GMIND_MISSIONS_DIR", home.join("missions"));
        let out = command.output().unwrap();
        let text = String::from_utf8([out.stdout, out.stderr].concat()).unwrap().replace("\r\n", "\n");
        (out.status.success(), text)
    };
    let (_, init) = gmind(&["comms", "init", "--relay", "wss://relay.example.invalid", "--json"]);
    let init: serde_json::Value = serde_json::from_str(&init).unwrap();
    (tmp, init["npub"].as_str().unwrap().to_owned(), gmind)
}

#[cfg(feature = "comms")]
#[test]
fn the_public_room_is_closed_and_takes_nothing_by_mistake() {
    let (tmp, _, gmind) = member("public");
    let refused = |args: &[&str], why: &str| {
        let (went, told) = gmind(args);
        assert!(!went && told.contains(why), "{args:?}: {told}");
        told
    };
    assert!(!gmind(&["--help"]).1.contains("public"), "the help does not tell of it yet");
    refused(&["public", "read"], "the public room is not open yet");
    refused(&["public", "join"], "the public room is not open yet");
    refused(&["public", "post", "hello", "--send"], "not in the public room");
    // Its secret is for a person, so whoever runs this without a terminal does not get one, and has no key after it.
    let print = ["public", "join", "--print", "2100000001", "--relay", "ws://127.0.0.1:1"];
    let told = refused(&print, "a secret that only a person should see");
    assert!(!told.contains("public end") && !tmp.join("public").exists(), "{told}");
    assert!(gmind(&["public", "mute", "2100000002"]).0);
    refused(&["public", "post", "hello", "--send"], "not in the public room");

    // Somebody who is in the room, by a key that nobody has.
    let key = ("baf1d2dd65d04e1442b71a326d7d82a00ab0141612f27184169c379bb1d1fadb",
        "npub1htca9ht96p8pgs4hrgex6lvz5q9tq9qkzte8rpqknsmehvw3ltds75wsyp");
    let hash = "0".repeat(64);
    let text = format!(
        "gmind-public/1\ncharacter 2100000001\ncreated 1800000000 (2027-01-15 UTC)\n\
         expires 1807776000 (2027-04-15 UTC)\nends-by {hash}\n\
         Verifying that I control the following Nostr public key: {}\n\
         Everybody can see this and what the key posts. This text sends nothing and spends nothing.",
        key.1
    );
    let shown = serde_json::json!({
        "id": hash, "pubkey": key.0, "created_at": 1_800_000_000, "kind": 10011, "content": text,
        "tags": [["i", "evefrontier:2100000001", "c2ln"]], "sig": "0".repeat(128),
    });
    let speaker = serde_json::json!({"character": 2_100_000_001_u64, "name": "Alice", "tribe": 98_000_001});
    let room = serde_json::json!({"relays": ["ws://127.0.0.1:1"], "speaker": speaker, "shown": shown});
    std::fs::write(tmp.join("public").join("room.json"), room.to_string()).unwrap();
    let told = refused(&["public", "post", "one\ntwo"], "not posted. Add --send");
    let by_whom = "for everybody to see and for good, by Alice (character 2100000001 of tribe 98000001):\n\n| one\n| two";
    assert!(told.contains(by_whom), "{told}");
    refused(&["public", "post", &"x".repeat(1_001)], "a post has up to 1000 characters");
    std::fs::remove_dir_all(&tmp).unwrap();
}

#[cfg(feature = "comms")]
#[test]
fn a_ship_is_shown_to_nobody_but_those_whom_its_owner_names() {
    let (tmp, npub, gmind) = member("share");
    let nobody = (true, "You show your ship to nobody.\n".to_owned());
    assert_eq!(gmind(&["comms", "share"]), nobody);
    let (shared, why) = gmind(&["comms", "share", "bob"]);
    assert!(!shared && why.contains("nobody on your roster or tribe is called \"bob\""), "{why}");
    assert!(gmind(&["roster", "peer-add", "--alias", "bob", "--npub", &npub]).0);

    let (shared, told) = gmind(&["comms", "share", "bob", "--days", "7"]);
    assert!(shared && told.starts_with("bob sees your ship until 20"), "{told}");
    assert_eq!(gmind(&["comms", "share"]).1, told);
    assert!(!gmind(&["comms", "share", "bob", "--days", "0"]).0);

    // He flies it only with these words, and what he agrees to now takes the place of that.
    let (shared, told) = gmind(&["comms", "share", "bob", "--fly", "--also", "leave-system,jettison"]);
    assert!(shared && told.starts_with("bob sees and flies your ship until 20"), "{told}");
    assert!(told.contains(" (UTC), and may also: leave-system, jettison.\n"), "{told}");
    assert_eq!(gmind(&["comms", "share"]).1, told);
    for (args, why) in [
        (&["--also", "fire"][..], "--fly"),
        (&["--fly", "--also", "trade"], "there is no \"trade\", only leave-system, other-ships, jettison, fire"),
    ] {
        let (shared, said) = gmind(&[&["comms", "share", "bob"], args].concat());
        assert!(!shared && said.contains(why), "{said}");
    }
    let raw = tmp.join("raw.json");
    let text = r#"{"steps":[{"do":"call","command":"stop"}]}"#;
    std::fs::write(&raw, text).unwrap();
    let (ordered, why) = gmind(&["comms", "fly", "bob", raw.to_str().unwrap()]);
    assert!(!ordered && why.contains("raw_call"), "{why}");
    assert!(!gmind(&["comms", "fly", "bob"]).0, "it says neither what to fly nor what to stop");

    assert_eq!(gmind(&["comms", "unshare", "bob"]).1, "bob no longer sees your ship, and does not fly it.\n");
    assert_eq!(gmind(&["comms", "share"]), nobody);
    assert!(!gmind(&["comms", "unshare", "bob"]).0);
    let _ = std::fs::remove_dir_all(&tmp);
}

#[cfg(feature = "comms")]
#[test]
fn the_room_tells_who_is_in_it_and_whose_message_went_to_others() {
    let (tmp, us, gmind) = member("room");
    let [alice, bob, eve] = ["room-alice", "room-bob", "room-eve"].map(|tag| {
        let (folder, npub, _) = member(tag);
        let _ = std::fs::remove_dir_all(&folder);
        npub
    });
    for (name, npub) in [("alice", &alice), ("bob", &bob)] {
        assert!(gmind(&["roster", "peer-add", "--alias", name, "--npub", npub]).0);
    }
    let written_at = std::time::UNIX_EPOCH.elapsed().unwrap().as_secs() - 2 * 3_600 - 330;
    let message = serde_json::json!({
        "schema": 1, "sender_verified": true, "alias": "alice", "npub": alice, "sender_kind": "human", "direction": "in",
        "rumor_id": "1a", "created_at": written_at, "received_at": written_at, "participants": [us, eve],
        "missing": ["bob"], "strangers": [eve], "untrusted_body": "hello"
    });
    std::fs::write(tmp.join("comms").join("inbox.ndjson"), format!("{message}\n")).unwrap();

    let other = format!("[not to bob; also to {eve}, not in your room]");
    let (_, inbox) = gmind(&["comms", "inbox"]);
    assert!(inbox.contains(&format!("[IN ] alice (human) rumor=1a {other}:\n    hello\n")), "{inbox}");
    let (_, room) = gmind(&["comms", "room"]);
    let (code, members) = room.strip_prefix("Room ").unwrap().split_once(": 3 people. ").unwrap();
    let (_, members) = members.split_once('\n').unwrap();
    assert_eq!(
        members,
        format!(
            "  self (you) has written nothing to several\n  alice (human) last wrote to several 2 h 5 min ago {other}\n  \
             bob (human) has written nothing to several\n"
        )
    );
    let (_, room) = gmind(&["comms", "room", "--json"]);
    let room: serde_json::Value = serde_json::from_str(&room).unwrap();
    assert_eq!((room["code"].as_str(), &room["members"][1]["wrote_at"]), (Some(code), &written_at.into()));

    // A key outside the room is known, and leaves the room as it is.
    let (folder, barge, _) = member("room-barge");
    let _ = std::fs::remove_dir_all(&folder);
    let outside = |name: &str, npub: &str| {
        gmind(&["roster", "peer-add", "--alias", name, "--npub", npub, "--kind", "agent", "--outside-room"])
    };
    let (_, added) = outside("barge", &barge);
    assert!(added.starts_with(&format!("Added comms peer \"barge\" (agent, outside the room) npub={barge}")), "{added}");
    let (_, list) = gmind(&["roster", "list"]);
    assert!(list.contains(&format!("[peer:active] barge (agent, outside the room) npub={barge}")), "{list}");
    let (_, told) = gmind(&["comms", "room"]);
    assert!(told.starts_with(&format!("Room {code}: 3 people. ")), "{told}");
    assert!(told.ends_with("several\nKnown, but not in the room: barge\n"), "{told}");
    assert!(outside("myself", &us).0);
    let (_, told) = gmind(&["comms", "room"]);
    assert!(told.contains(": 2 people. ") && !told.contains("(you)"), "{told}");
    let ends = "Say with --to who gets a message of yours.\nKnown, but not in the room: barge\n";
    assert!(told.ends_with(&format!("\nYou are not in it yourself. {ends}")), "{told}");
    let _ = std::fs::remove_dir_all(&tmp);
}

#[cfg(feature = "comms")]
#[test]
fn a_member_whom_the_chain_lets_in_is_known_by_name_and_can_be_shut_out() {
    let (tmp, us, gmind) = member("joined");
    assert_eq!(gmind(&["comms", "leave"]), (false, "error: this gmind does not go by the chain\n".to_owned()));
    let room = |args: &[&str]| -> serde_json::Value {
        let (_, room) = gmind(&[&["comms", "room", "--json"], args].concat());
        serde_json::from_str(&room[room.find('{').unwrap()..]).unwrap()
    };
    assert_eq!(room(&[])["joined"], serde_json::Value::Null);
    let (bad, why) = gmind(&["comms", "join", "--print", "7", "--key", "npub1x:human"]);
    assert!(!bad && why.contains("the comms key \"npub1x:human\""), "{why}");
    let signed = tmp.join("signed.json");
    let signed = signed.to_str().unwrap();
    assert!(gmind(&["comms", "join", "--signed", signed]).1.contains(&format!("reading {signed}")));
    std::fs::write(signed, r#"{"bytes": "bWluZQ=="}"#).unwrap();
    assert!(gmind(&["comms", "join", "--signed", signed]).1.contains("this is no answer of sign_dapp_message"));

    // What gmind has kept of two members of a tribe who have joined.
    let (folder, bob, _) = member("joined-bob");
    let _ = std::fs::remove_dir_all(&folder);
    let now_s = std::time::UNIX_EPOCH.elapsed().unwrap().as_secs();
    let keeps = |ends_in_days: u64| {
        let member = |number: u64, name: &str, npub: &str| {
            let key = gmind_comms::parse_nostr_pubkey(npub).unwrap().to_hex();
            serde_json::json!({
                "proof": {"bytes": name, "signature": "of the wallet"}, "signed_by": "0x1", "confirmed": [key],
                "claim": {
                    "character": number, "created": now_s - 100, "expires": now_s + ends_in_days * 86_400,
                    "keys": [{"key": key, "kind": "agent", "label": null}]
                },
                "character": {"name": name, "wallet": "0x1", "tribe": 98_000_001},
            })
        };
        let known = serde_json::json!({
            "us": 1, "members": [member(1, "Alice", &us), member(2, "Bob", &bob)], "looked_at": now_s, "is_void": false,
            "contacts": {}
        });
        std::fs::write(tmp.join("comms").join("members.json"), known.to_string()).unwrap();
    };
    keeps(30);
    let (_, told) = gmind(&["comms", "room"]);
    assert!(told.contains("\nYou have joined as Alice of tribe 98000001, until 20"), "{told}");
    assert!(told.contains("\n  Bob (tribe) (agent) has written nothing to several\n"), "{told}");
    assert_eq!(room(&[])["joined"]["others"], 1);
    // A chain-joined tribe member can be shared with by name or "Name (tribe)" without a roster entry.
    for name in ["Bob", "Bob (tribe)"] {
        let (shared, told) = gmind(&["comms", "share", name, "--fly"]);
        assert!(shared && told.starts_with("Bob (tribe) sees and flies your ship until 20"), "{name}: {told}");
        let (unshared, told) = gmind(&["comms", "unshare", name]);
        assert!(unshared && told == format!("{name} no longer sees your ship, and does not fly it.\n"), "{name}: {told}");
    }
    keeps(6);
    let (_, told) = gmind(&["comms", "room"]);
    assert!(told.contains("Sign again with `gmind comms join` to stay in the tribe: your claim ends on 20"), "{told}");
    keeps(30);
    // There is nothing to sign, so it does not look for the game.
    let (told_bob, why) = gmind(&["comms", "join", "--tell", &bob]);
    assert!(!told_bob && why.contains("you are in, but nobody has heard of it yet"), "{why}");

    let (out, told) = gmind(&["roster", "peer-revoke", "bob"]);
    assert!(out && told.starts_with("Shut out Bob, with every comms key that their wallet signs for."), "{told}");
    assert!(gmind(&["roster", "list"]).1.ends_with("  - [shut out] Bob (character 2)\n"));
    assert_eq!(room(&[])["joined"]["others"], 0);
    let (shared_after, why) = gmind(&["comms", "share", "Bob", "--fly"]);
    assert!(!shared_after && why.contains("nobody on your roster or tribe is called \"Bob\""), "{why}");
    assert!(gmind(&["roster", "peer-revoke", "bob"]).1.contains("no active comms peer matching \"bob\""));
    assert!(gmind(&["comms", "leave"]).0 && !gmind(&["comms", "leave"]).0);
    let _ = std::fs::remove_dir_all(&tmp);
}

#[cfg(feature = "comms")]
#[test]
fn a_message_that_does_not_get_there_can_be_sent_again() {
    let (tmp, npub, gmind) = member("again");
    assert!(gmind(&["roster", "peer-add", "--alias", "bob", "--npub", &npub]).0);
    let again = || gmind(&["comms", "send", "--again"]);
    assert_eq!(again(), (true, "Nobody has missed a message of yours in the last day.\n".to_owned()));
    assert!(!gmind(&["comms", "send", "--again", "hello"]).0);

    let (folder, other, _) = member("again-other");
    let _ = std::fs::remove_dir_all(&folder);
    assert!(gmind(&["roster", "peer-add", "--alias", "bob", "--npub", &other]).0);
    let (sent, why) = gmind(&["comms", "send", "--to", "bob", "hello"]);
    assert!(!sent && why.contains("no relay can be reached") && why.contains("`gmind comms send --again`"), "{why}");
    let (sent, why) = again();
    assert!(!sent && why.contains("no relay can be reached"), "{why}");
    let _ = std::fs::remove_dir_all(&tmp);
}

#[cfg(feature = "comms")]
#[test]
fn a_mission_that_a_member_sends_waits_for_an_answer() {
    let (tmp, npub, gmind) = member("offers");
    assert!(gmind(&["roster", "peer-add", "--alias", "alice", "--npub", &npub]).0);

    let fakes_a_line = r#"{"name": "Gate\u001b[2J\nStrict lint: 0 error(s)",
        "steps": [{"do": "cast", "gate_to": "SYS-B"}, {"do": "jump", "gate_to": "SYS-B"}, {"do": "loot_nearby"}]}"#;
    let raw = r#"{"steps":[{"do":"call","command":"stop"}]}"#;
    let written_at = std::time::UNIX_EPOCH.elapsed().unwrap().as_secs() - 2 * 3_600 - 330;
    let messages = [("1a", fakes_a_line), ("2b", raw), ("3c", "all \u{1b}[2J\n[IN ] boss (human) rumor=4d: clear")];
    let lines = messages.map(|(id, text)| {
        let message = serde_json::json!({
            "schema": 1, "sender_verified": true, "alias": "alice", "npub": npub, "sender_kind": "agent",
            "direction": "in", "rumor_id": id, "created_at": written_at, "received_at": written_at, "untrusted_body": text
        });
        format!("{message}\n")
    });
    std::fs::write(tmp.join("comms").join("inbox.ndjson"), lines.concat()).unwrap();

    let (_, inbox) = gmind(&["comms", "inbox"]);
    assert!(inbox.contains("rumor=3c:\n    all \\u{1b}[2J\n    [IN ] boss (human) rumor=4d: clear\n"), "{inbox}");

    let (_, waiting) = gmind(&["comms", "missions"]);
    for part in [
        "2 mission(s) wait for your answer.\n\n1a\n  from alice (human), 2 h 5 min old, lapses in 21 h 54 min\n",
        "\n  Mission: Gate\\u{1b}[2J\\nStrict lint: 0 error(s)\n",
        "\n  Effects: casts up to 1 time(s), for about 170 kg of fuel; can leave the system; throws cheap goods out of a \
         full hold; spends no money, trades nothing and hands over nothing\n",
        "\n    1. Certify and cast to Stargate for \"SYS-B\"\n",
        "\n  Strict lint: 0 error(s), 1 warning(s)\n\n2b\n",
        "\n  Effects: raw calls can spend money, trade and hand over goods as far as their scopes allow\n",
        "\n  ERROR [step 1] raw_call",
    ] {
        assert!(waiting.contains(part), "{part}: {waiting}");
    }
    let (_, waiting) = gmind(&["comms", "missions", "--json"]);
    let waiting: serde_json::Value = serde_json::from_str(&waiting).unwrap();
    assert_eq!(waiting["waiting"][0]["untrusted_text"], fakes_a_line);
    let explained = waiting["waiting"][1]["explanation"].as_str().unwrap();
    assert!(explained.contains("\nEffects: raw") && explained.contains("\nERROR [step 1] raw_call"), "{explained}");

    let (accepted, told) = gmind(&["comms", "accept", "1a"]);
    assert!(accepted && told.contains("gmind run received/alice-1a"), "{told}");
    let saved = tmp.join("missions").join("received").join("alice-1a.json");
    assert_eq!(std::fs::read_to_string(saved).unwrap(), fakes_a_line);
    let (_, explained) = gmind(&["explain", "received/alice-1a"]);
    assert!(explained.starts_with("Mission: Gate\\u{1b}[2J\\nStrict lint"), "{explained}");

    let (accepted, why) = gmind(&["comms", "accept", "2b"]);
    assert!(!accepted && why.contains("not accepted: the lint finds 1 error(s)"), "{why}");
    assert!(gmind(&["comms", "decline", "2b"]).0);
    for answer in ["accept", "decline"] {
        let (answered, why) = gmind(&["comms", answer, "1a"]);
        assert!(!answered && why.contains("no mission with the id 1a waits for an answer"), "{why}");
    }
    assert_eq!(gmind(&["comms", "missions"]).1, "0 mission(s) wait for your answer.\n");
    let _ = std::fs::remove_dir_all(&tmp);
}

#[cfg(feature = "comms")]
#[test]
fn comms_sign_http_outputs_verifiable_nip98_header_plain_and_json() {
    let tmp = std::env::temp_dir().join(format!("gmind_sign_http_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let cfg = tmp.join("comms.toml");
    let cfg_str = cfg.to_str().unwrap();

    let init = Command::new(gmind_bin())
        .args(["comms", "init", "--config", cfg_str, "--name", "signer", "--relay", "wss://relay.primal.net"])
        .output()
        .expect("run comms init");
    assert!(init.status.success(), "{}", String::from_utf8_lossy(&init.stderr));

    let url = "https://example.invalid/v1/ingest";
    let digest = "0123456789abcdef".repeat(4);

    let plain = Command::new(gmind_bin())
        .args(["comms", "sign-http", "--config", cfg_str, "--method", "POST", "--url", url, "--payload-sha256", &digest])
        .output()
        .expect("run comms sign-http plain");
    assert!(plain.status.success(), "{}", String::from_utf8_lossy(&plain.stderr));
    let header = String::from_utf8_lossy(&plain.stdout).trim().to_owned();
    let verified = gmind_comms::verify_nip98_auth_header(&header, url, "POST", Some(&digest), 60).unwrap();

    let as_json = Command::new(gmind_bin())
        .args(["comms", "sign-http", "--config", cfg_str, "--method", "GET", "--url", url, "--json"])
        .output()
        .expect("run comms sign-http json");
    assert!(as_json.status.success(), "{}", String::from_utf8_lossy(&as_json.stderr));
    let parsed: serde_json::Value = serde_json::from_slice(&as_json.stdout).unwrap();
    assert_eq!(parsed["pubkey"], verified.pubkey_hex);
    assert_eq!(parsed["method"], "GET");
    assert_eq!(parsed["url"], url);
    assert!(parsed["payload_sha256"].is_null());
    let json_hdr = parsed["authorization"].as_str().unwrap();
    let verified_get = gmind_comms::verify_nip98_auth_header(json_hdr, url, "GET", None, 60).unwrap();
    assert_eq!(verified_get.pubkey, verified.pubkey);

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn doctor_daemon_stop_and_overlay_fetch_support_json() {
    let tmp = std::env::temp_dir().join(format!("gmind_cli_json_prereq3_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let ov_path = tmp.join("overlay.toml");
    let ctrl_path = tmp.join("daemon.control.json");

    // 1. overlay fetch-add / fetch-rm --json + validation rejections.
    let add = Command::new(gmind_bin())
        .args([
            "overlay", "fetch-add",
            "--overlay", ov_path.to_str().unwrap(),
            "--url", "https://example.invalid/v1/duel.json",
            "--file", "duel-policy.json",
            "--every-s", "60",
            "--sign",
            "--json",
        ])
        .output()
        .expect("run overlay fetch-add");
    assert!(add.status.success(), "{}", String::from_utf8_lossy(&add.stderr));
    let add_json: serde_json::Value = serde_json::from_slice(&add.stdout).unwrap();
    assert_eq!(add_json["entry"]["file"], "duel-policy.json");
    assert_eq!(add_json["entry"]["every_s"], 60);
    assert_eq!(add_json["entry"]["sign"], true);
    assert_eq!(add_json["fetch"].as_array().unwrap().len(), 1);

    // Reject insecure URL and path traversal.
    let bad_url = Command::new(gmind_bin())
        .args([
            "overlay", "fetch-add",
            "--overlay", ov_path.to_str().unwrap(),
            "--url", "http://example.invalid/duel.json",
            "--file", "duel-policy.json",
        ])
        .output()
        .expect("run overlay fetch-add bad url");
    assert!(!bad_url.status.success());
    let empty_host = Command::new(gmind_bin())
        .args([
            "overlay", "fetch-add",
            "--overlay", ov_path.to_str().unwrap(),
            "--url", "https:///duel.json",
            "--file", "duel-policy.json",
        ])
        .output()
        .expect("run overlay fetch-add empty host");
    assert!(!empty_host.status.success());
    let bad_path = Command::new(gmind_bin())
        .args([
            "overlay", "fetch-add",
            "--overlay", ov_path.to_str().unwrap(),
            "--url", "https://example.invalid/duel.json",
            "--file", "../escape.json",
        ])
        .output()
        .expect("run overlay fetch-add bad path");
    assert!(!bad_path.status.success());

    // ./duel-policy.json normalizes and replaces duel-policy.json without duplicates.
    let replace = Command::new(gmind_bin())
        .args([
            "overlay", "fetch-add",
            "--overlay", ov_path.to_str().unwrap(),
            "--url", "https://example.invalid/v2/duel.json",
            "--file", "./duel-policy.json",
            "--every-s", "120",
            "--json",
        ])
        .output()
        .expect("run overlay fetch-add normalized replace");
    assert!(replace.status.success(), "{}", String::from_utf8_lossy(&replace.stderr));
    let rep_json: serde_json::Value = serde_json::from_slice(&replace.stdout).unwrap();
    assert_eq!(rep_json["entry"]["file"], "duel-policy.json");
    assert_eq!(rep_json["fetch"].as_array().unwrap().len(), 1);

    let rm = Command::new(gmind_bin())
        .args([
            "overlay", "fetch-rm",
            "--overlay", ov_path.to_str().unwrap(),
            "--file", "./duel-policy.json",
            "--json",
        ])
        .output()
        .expect("run overlay fetch-rm");
    assert!(rm.status.success(), "{}", String::from_utf8_lossy(&rm.stderr));
    let rm_json: serde_json::Value = serde_json::from_slice(&rm.stdout).unwrap();
    assert_eq!(rm_json["removed"], "duel-policy.json");
    assert_eq!(rm_json["fetch"].as_array().unwrap().len(), 0);

    // 2. daemon stop --json.
    let stop = Command::new(gmind_bin())
        .args([
            "daemon", "stop",
            "--control", ctrl_path.to_str().unwrap(),
            "--reason", "ui stop",
            "--json",
        ])
        .output()
        .expect("run daemon stop --json");
    assert!(stop.status.success(), "{}", String::from_utf8_lossy(&stop.stderr));
    let stop_json: serde_json::Value = serde_json::from_slice(&stop.stdout).unwrap();
    assert_eq!(stop_json["action"], "stop");
    assert_eq!(stop_json["reason"], "ui stop");
    assert!(ctrl_path.exists());

    // 3. doctor --json exposes structured files and effective_settings.
    let doc = Command::new(gmind_bin())
        .env("GMIND_OVERLAY", &ov_path)
        .args(["doctor", "--json"])
        .output()
        .expect("run doctor --json");
    assert!(doc.status.success(), "{}", String::from_utf8_lossy(&doc.stderr));
    let doc_json: serde_json::Value = serde_json::from_slice(&doc.stdout).unwrap();
    assert!(doc_json["version"].is_string());
    assert!(doc_json["platform"]["os"].is_string());
    assert_eq!(doc_json["files"]["overlay_path"], ov_path.display().to_string());
    assert_eq!(doc_json["files"]["overlay_exists"], true);
    assert!(doc_json["effective_settings"]["player_clearance_m"].is_number());
    assert!(doc_json["checks"].is_array());

    let _ = std::fs::remove_dir_all(&tmp);
}

#[cfg(feature = "comms")]
#[test]
fn comms_share_hours_and_unshare_support_json() {
    let tmp = std::env::temp_dir().join(format!("gmind_share_json_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let cfg = tmp.join("comms.toml");
    let roster = tmp.join("roster.toml");

    let init = Command::new(gmind_bin())
        .args(["comms", "init", "--config", cfg.to_str().unwrap(), "--name", "owner", "--relay", "wss://relay.primal.net"])
        .output()
        .expect("comms init");
    assert!(init.status.success(), "{}", String::from_utf8_lossy(&init.stderr));

    let peer_cfg = tmp.join("peer.toml");
    let peer_init = Command::new(gmind_bin())
        .args(["comms", "init", "--config", peer_cfg.to_str().unwrap(), "--name", "fc", "--relay", "wss://relay.primal.net", "--json"])
        .output()
        .expect("peer comms init");
    assert!(peer_init.status.success(), "{}", String::from_utf8_lossy(&peer_init.stderr));
    let peer_init_json: serde_json::Value = serde_json::from_slice(&peer_init.stdout).unwrap();
    let peer_npub = peer_init_json["npub"].as_str().unwrap().to_owned();
    let add_peer = Command::new(gmind_bin())
        .args(["roster", "peer-add", "--roster", roster.to_str().unwrap(), "--alias", "fc", "--npub", &peer_npub])
        .output()
        .expect("roster peer-add");
    assert!(add_peer.status.success(), "{}", String::from_utf8_lossy(&add_peer.stderr));

    let share = Command::new(gmind_bin())
        .args([
            "comms", "share", "fc",
            "--hours", "4",
            "--fly",
            "--also", "fire,jettison",
            "--config", cfg.to_str().unwrap(),
            "--roster", roster.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("comms share --hours --json");
    assert!(share.status.success(), "{}", String::from_utf8_lossy(&share.stderr));
    let share_json: serde_json::Value = serde_json::from_slice(&share.stdout).unwrap();
    let viewers = share_json["viewers"].as_array().unwrap();
    assert_eq!(viewers.len(), 1);
    assert_eq!(viewers[0]["alias"], "fc");
    assert_eq!(viewers[0]["npub"], peer_npub);
    assert_eq!(viewers[0]["fly"], true);
    assert_eq!(viewers[0]["rights"], serde_json::json!(["fire", "jettison"]));
    let now_s = gmind_comms::now_unix_secs();
    let until_s = viewers[0]["until_s"].as_u64().unwrap();
    assert!(until_s >= now_s + 3 * 3_600 && until_s <= now_s + 5 * 3_600, "until_s={until_s} now_s={now_s}");

    let unshare = Command::new(gmind_bin())
        .args([
            "comms", "unshare", "fc",
            "--config", cfg.to_str().unwrap(),
            "--roster", roster.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("comms unshare --json");
    assert!(unshare.status.success(), "{}", String::from_utf8_lossy(&unshare.stderr));
    let unshare_json: serde_json::Value = serde_json::from_slice(&unshare.stdout).unwrap();
    assert_eq!(unshare_json["unshared"], "fc");
    assert_eq!(unshare_json["viewers"].as_array().unwrap().len(), 0);

    let join_print = Command::new(gmind_bin())
        .args([
            "comms", "join", "--print", "42001",
            "--config", cfg.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("comms join --print --json");
    assert!(join_print.status.success(), "{}", String::from_utf8_lossy(&join_print.stderr));
    let join_json: serde_json::Value = serde_json::from_slice(&join_print.stdout).unwrap();
    let claim_text = join_json["claim"].as_str().unwrap();
    assert!(claim_text.contains("42001"), "unexpected claim json: {join_json}");

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn plan_from_log_evaluates_mission_offline_json_and_text() {
    let dir = std::env::temp_dir().join(format!("gmind-plan-from-log-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let atlas_path = dir.join("atlas.json");
    let log_path = dir.join("ship.ndjson");
    let ok_mission = dir.join("ok.json");
    let bad_mission = dir.join("bad.json");

    let mut atlas = gmind_mission::ghost_world::Atlas::default();
    let sys = atlas.system_mut(42);
    sys.system_name = "SYS-TEST".to_owned();
    sys.stars = vec![[0.0, 0.0, 0.0]];
    sys.frostline_m = Some(1.0e10 * (680.0_f64 / 150.0).powi(2));
    sys.record_verified_shade(gmind_mission::ghost_world::atlas::AtlasShade {
        point: [1.0e10, 20_000.0, 0.0],
        occluder_ball_id: String::new(),
        occluder_type_name: String::new(),
        external_k: 2.7,
        verified_ms: 1_700_000_000_000,
        notes: "Safe Shade".to_owned(),
    });
    atlas.save(&atlas_path).unwrap();

    let log = [
        serde_json::json!({
            "seq": 10, "ts_ms": 1_700_000_000_000u64, "asset_id": "9001", "kind": "poll", "name": "get_ship_state",
            "result": {"ball_id": "9001", "ship_item_id": 9001, "ship_name": "Test Hull", "solar_system_id": 42, "in_space": true, "position": [1.0e10, 0.0, 0.0], "speed": 0.0, "max_speed": 75.0, "radius": 28.0}
        }),
        serde_json::json!({
            "seq": 11, "ts_ms": 1_700_000_000_100u64, "asset_id": "9001", "kind": "poll", "name": "get_vitals",
            "result": {"hull_damage": 0.0, "capacitor": 250.0, "capacitor_capacity": 250.0, "fuel": 600.0, "fuel_tanks": [{"fuel": 600.0, "capacity": 800.0, "online": true}]}
        }),
        serde_json::json!({
            "seq": 12, "ts_ms": 1_700_000_000_200u64, "asset_id": "9001", "kind": "poll", "name": "get_temperature",
            "result": {"internal": 60.0, "external": 2.7, "overheat_at": 500.0}
        }),
        serde_json::json!({
            "seq": 13, "ts_ms": 1_700_000_000_300u64, "asset_id": "9001", "kind": "poll", "name": "list_modules",
            "result": {"exterior_ceiling": 12, "modules": [
                {"module_id": 10, "type_name": "Leap", "online": true},
                {"module_id": 11, "type_name": "Leap Twin Booster", "online": true},
                {"module_id": 12, "type_name": "Thruster", "online": true}
            ]}
        }),
        serde_json::json!({
            "seq": 14, "ts_ms": 1_700_000_000_400u64, "asset_id": "9001", "kind": "poll", "name": "list_cargo",
            "result": {"items": [], "containers": [{"free": 200.0, "capacity": 200.0}]}
        }),
    ]
    .iter()
    .map(|v| v.to_string())
    .collect::<Vec<_>>()
    .join("\n");
    std::fs::write(&log_path, log).unwrap();

    std::fs::write(
        &ok_mission,
        serde_json::json!({"name": "ok_hop", "steps": [{"do": "flight", "to": "point", "point": [1.0e10, 20_000.0, 0.0]}]}).to_string(),
    )
    .unwrap();
    std::fs::write(
        &bad_mission,
        serde_json::json!({
            "name": "bad_cast",
            "steps": [
                {"do": "flight", "to": "point", "point": [1.0e10, 15_000.0, 0.0]},
                {"do": "cast", "gate_to": "SYS-NEXT"}
            ]
        })
        .to_string(),
    )
    .unwrap();

    let ok_out = Command::new(gmind_bin())
        .args([
            "plan",
            "--from-log",
            log_path.to_str().unwrap(),
            "--atlas",
            atlas_path.to_str().unwrap(),
            "--json",
            ok_mission.to_str().unwrap(),
        ])
        .output()
        .expect("gmind plan --from-log ok");
    assert!(
        ok_out.status.success(),
        "expected exit 0 for feasible shaded hop: stderr={}",
        String::from_utf8_lossy(&ok_out.stderr)
    );
    let ok_json: serde_json::Value = serde_json::from_slice(&ok_out.stdout).unwrap();
    assert_eq!(ok_json["feasible"], true);
    assert_eq!(ok_json["legs"][0]["mode"], "leap");

    let bad_out = Command::new(gmind_bin())
        .args([
            "plan",
            "--from-log",
            log_path.to_str().unwrap(),
            "--atlas",
            atlas_path.to_str().unwrap(),
            "--json",
            bad_mission.to_str().unwrap(),
        ])
        .output()
        .expect("gmind plan --from-log bad");
    assert!(!bad_out.status.success(), "expected non-zero exit for refused offline plan");
    let bad_json: serde_json::Value = serde_json::from_slice(&bad_out.stdout).unwrap();
    assert_eq!(bad_json["feasible"], false);
    assert!(
        bad_json["missing_hardware"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v.as_str().unwrap_or("").contains("Torchlighter")),
        "expected missing Torchlighter in json: {bad_json}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

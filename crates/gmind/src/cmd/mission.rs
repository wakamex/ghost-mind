use crate::*;

pub(crate) fn cmd_pack(action: PackCommand) -> Result<()> {
    match action {
        PackCommand::Import {
            source,
            name,
            dir,
            roster,
            json: as_json,
        } => {
            let base_dir = match dir {
                Some(d) => d,
                None => default_missions_dir()?,
            };
            let loaded_roster = match roster {
                Some(p) => Some(load_roster_from(&p)?),
                None => load_default_roster().ok(),
            };
            let report = import_pack(
                &source,
                name.as_deref(),
                &base_dir,
                loaded_roster.as_ref(),
            )?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&report)?);
                return Ok(());
            }
            println!(
                "Imported pack \"{}\" ({}) into {} ({} file(s), {} mission(s))",
                report.pack,
                report.source_kind,
                report.destination.display(),
                report.files_imported,
                report.missions.len()
            );
            for m in &report.missions {
                let sig = match (m.signed, m.signature_valid) {
                    (false, _) => "unsigned",
                    (true, Some(true)) => "signed:VERIFIED",
                    (true, Some(false)) => "signed:UNVERIFIED",
                    (true, None) => "signed:no-roster",
                };
                println!(
                    "  {}  ({} step(s), strict_errors={}, {})",
                    m.short_name, m.step_count, m.strict_errors, sig
                );
            }
            if report.stack_found {
                println!("  note: pack includes a stack.toml");
            }
            if report.roster_found {
                println!("  note: pack includes a roster.toml");
            }
            if report.overlay_found {
                println!("  note: pack includes an overlay.toml (pass --overlay explicitly to use it)");
            }
            Ok(())
        }
        PackCommand::List {
            dir,
            roster,
            json: as_json,
        } => {
            let target = match dir {
                Some(d) => d,
                None => default_missions_dir()?,
            };
            let loaded_roster = match roster {
                Some(p) => Some(load_roster_from(&p)?),
                None => load_default_roster().ok(),
            };
            let entries = list_pack_missions(&target, loaded_roster.as_ref())?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&entries)?);
                return Ok(());
            }
            if entries.is_empty() {
                println!(
                    "No missions found in {} (import one with `gmind pack import <zip|dir|git-url>`).",
                    target.display()
                );
                return Ok(());
            }
            println!("Missions in {}:", target.display());
            for m in &entries {
                let title = m.name.as_deref().unwrap_or("");
                let sig = match (m.signed, m.signature_valid) {
                    (false, _) => "",
                    (true, Some(true)) => " [VERIFIED]",
                    (true, Some(false)) => " [UNVERIFIED]",
                    (true, None) => " [signed]",
                };
                if title.is_empty() {
                    println!(
                        "  {} ({} step(s), strict_errors={}){sig}",
                        m.short_name, m.step_count, m.strict_errors
                    );
                } else {
                    println!(
                        "  {} - {} ({} step(s), strict_errors={}){sig}",
                        m.short_name, title, m.step_count, m.strict_errors
                    );
                }
            }
            Ok(())
        }
    }
}

/// All that a lint has found, a line each.
pub(crate) fn findings(report: &LintReport) -> impl Iterator<Item = String> {
    let name = |severity| match severity {
        Severity::Error => "ERROR",
        Severity::Warning => "WARN",
    };
    report.diagnostics.iter().map(move |diag| format!("{} {diag}", name(diag.severity)))
}

pub(crate) fn cmd_lint(path: &Path, strict: bool, as_json: bool) -> Result<()> {
    let resolved = resolve_cli_mission(path)?;
    let path = resolved.as_path();
    if path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("py"))
    {
        let source = std::fs::read_to_string(path)
            .with_context(|| format!("reading script {}", path.display()))?;
        let linted = gmind_mission::lint_script(&source, &path.display().to_string());
        match linted {
            Ok(diagnostics) => {
                let errors = diagnostics
                    .iter()
                    .filter(|d| d.severity == Severity::Error)
                    .count();
                let warnings = diagnostics
                    .iter()
                    .filter(|d| d.severity == Severity::Warning)
                    .count();
                let ok = errors == 0 && (!strict || warnings == 0);
                if as_json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&json!({
                            "file": path.display().to_string(),
                            "ok": ok,
                            "kind": "python_script",
                            "errors": errors,
                            "warnings": warnings,
                            "diagnostics": diagnostics,
                        }))?
                    );
                } else {
                    println!(
                        "{}: python script syntax ok, {} error(s), {} warning(s)",
                        path.display(),
                        errors,
                        warnings
                    );
                    for diag in &diagnostics {
                        let sev = match diag.severity {
                            Severity::Error => "ERROR",
                            Severity::Warning => "WARN",
                        };
                        println!("  {sev} {diag}");
                    }
                }
                if !ok {
                    bail!(
                        "script lint failed for {} ({} error(s), {} warning(s))",
                        path.display(),
                        errors,
                        warnings
                    );
                }
                return Ok(());
            }
            Err(err) => {
                if as_json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&json!({
                            "file": path.display().to_string(),
                            "ok": false,
                            "kind": "python_script",
                            "diagnostics": [{
                                "severity": "error",
                                "code": "syntax_error",
                                "message": format!("{err:#}"),
                            }],
                        }))?
                    );
                    std::process::exit(1);
                }
                return Err(err);
            }
        }
    }
    let report = match parse_mission_doc_file(path) {
        Ok(mission) => lint_mission(&mission, LintOptions { strict }),
        Err(err) => {
            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "file": path.display().to_string(),
                        "ok": false,
                        "diagnostics": [{
                            "severity": "error",
                            "code": "parse_error",
                            "message": format!("{err:#}"),
                        }],
                    }))?
                );
                std::process::exit(1);
            }
            return Err(err);
        }
    };

    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "file": path.display().to_string(),
                "ok": !report.has_errors(),
                "steps": report.steps.len(),
                "errors": report.error_count(),
                "warnings": report.warning_count(),
                "diagnostics": report.diagnostics,
            }))?
        );
    } else {
        findings(&report).for_each(|finding| println!("{finding}"));
        println!(
            "{}: {} step(s), {} error(s), {} warning(s)",
            path.display(),
            report.steps.len(),
            report.error_count(),
            report.warning_count()
        );
    }

    if report.has_errors() {
        bail!("mission lint failed with {} error(s)", report.error_count());
    }
    Ok(())
}

pub(crate) fn cmd_hash(path: &Path) -> Result<()> {
    let path = resolve_cli_mission(path)?;
    let mission = parse_mission_doc_file(&path)?;
    println!("{}  {}", mission_sha256(&mission)?, path.display());
    Ok(())
}

/// Whose signature the text of a mission carries and whether it holds, if it carries one.
pub(crate) fn signature_state(raw: &str, roster: &TribeRoster) -> Option<String> {
    let (_, sig) = split_signed_mission_text(raw).ok()?;
    let sig = sig?;
    Some(match verify_signed_mission_text(raw, roster) {
        Ok(v) => format!("VERIFIED ({}, officer \"{}\" [{}], kid {})", v.alg, v.officer_name, v.officer_role, v.kid),
        Err(err) => format!("PRESENT BUT UNVERIFIED ({}, kid {}, reason: {err:#})", sig.alg, sig.kid),
    })
}

pub(crate) fn cmd_explain(missions: &MissionArgs) -> Result<()> {
    let (loaded, _) = missions.load()?;
    let overlay = load_default_overlay()?;
    if let [only] = &loaded[..] {
        println!("{}", explain_mission(&only.mission, &overlay)?);
    } else {
        print!("{}", explain_stack(&loaded, &overlay.routine_scopes)?);
    }
    let roster = load_default_roster().unwrap_or_default();
    for sm in &loaded {
        let file = sm.source.as_deref().context("the mission stands in no file")?;
        let raw = std::fs::read_to_string(file).with_context(|| format!("reading mission file {file}"))?;
        let whose = if loaded.len() == 1 { String::new() } else { format!(" of \"{}\"", sm.id) };
        if let Some(state) = signature_state(&raw, &roster) {
            println!("Signature{whose}: {state}");
        }
    }
    Ok(())
}

pub(crate) fn cmd_keygen(name: &str, role: &str, out: &Path) -> Result<()> {
    let kp = OfficerKeypair::generate(Some(name.to_owned()))?;
    kp.save_to_file(out)?;
    eprintln!(
        "Saved private {} keypair (kid {}) to {}",
        kp.alg,
        kp.kid,
        out.display()
    );
    eprintln!(
        "Keep {} private. Share this public roster entry with your tribe (for {}):",
        out.display(),
        default_roster_path()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|_| "roster.toml".into())
    );
    print!("{}", kp.to_roster_toml_snippet(role));
    Ok(())
}

pub(crate) fn cmd_sign(
    mission_path: &Path,
    key_path: &Path,
    signer: Option<String>,
    out_path: Option<&Path>,
) -> Result<()> {
    let mission_path = resolve_cli_mission(mission_path)?;
    let mission_path = mission_path.as_path();
    let raw = std::fs::read_to_string(mission_path)
        .with_context(|| format!("reading mission file {}", mission_path.display()))?;
    let mission = parse_mission_doc_file(mission_path)?;
    let lint = lint_mission(&mission, LintOptions { strict: true });
    lint.refuse_errors().context("refusing to sign a mission that fails the strict lint")?;
    let kp = OfficerKeypair::load_from_file(key_path)?;
    let signed = kp.sign_mission_text(&raw, signer)?;
    if let Some(dest) = out_path {
        std::fs::write(dest, &signed)
            .with_context(|| format!("writing signed mission {}", dest.display()))?;
        println!(
            "Signed {} -> {} ({}, kid {})",
            mission_path.display(),
            dest.display(),
            kp.alg,
            kp.kid
        );
    } else {
        print!("{signed}");
    }
    Ok(())
}

pub(crate) fn cmd_verify(
    mission_path: &Path,
    roster_path: Option<&Path>,
    as_json: bool,
) -> Result<()> {
    let raw = if mission_path == Path::new("-") {
        let mut buf = String::new();
        std::io::stdin()
            .read_to_string(&mut buf)
            .context("reading signed mission from stdin")?;
        buf
    } else {
        let resolved = resolve_cli_mission(mission_path)?;
        std::fs::read_to_string(&resolved)
            .with_context(|| format!("reading signed mission {}", resolved.display()))?
    };

    let roster = match roster_path {
        Some(p) => load_roster_from(p)?,
        None => {
            let p = default_roster_path()?;
            if !p.exists() {
                bail!(
                    "tribe roster not found at {} (pass --roster FILE or set GMIND_ROSTER)",
                    p.display()
                );
            }
            load_roster_from(&p)?
        }
    };

    let res = verify_signed_mission_text(&raw, &roster)?;
    if as_json {
        println!("{}", serde_json::to_string_pretty(&res)?);
        return Ok(());
    }
    println!(
        "VERIFIED: {} (officer \"{}\" [{}], alg {}, kid {}, sha256 {})",
        res.mission_name.as_deref().unwrap_or("<unnamed>"),
        res.officer_name,
        res.officer_role,
        res.alg,
        res.kid,
        res.mission_sha256
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn cmd_plan(
    program: &str,
    character: Option<&str>,
    pid: Option<u64>,
    missions: &MissionArgs,
    from_log: Option<&Path>,
    atlas_path: Option<&Path>,
    diff_against: Option<&Path>,
    out_path: Option<&Path>,
    as_json: bool,
) -> Result<()> {
    let mut options = default_options()?;
    if let Some(path) = atlas_path {
        options.atlas = Some(ghost_world::Atlas::load(path)?);
    }
    let (loaded, _) = missions.load()?;
    // What is wrong with a mission is told even when the game does not run.
    vet(&loaded, true, &options)?;
    if let Some(log_path) = from_log {
        if diff_against.is_some() || out_path.is_some() {
            bail!("--diff and --out require a live plan and cannot be combined with --from-log");
        }
        let report = gmind_mission::plan_from_log(log_path, &loaded, &options).await?;
        if as_json {
            println!("{}", serde_json::to_string_pretty(&report)?);
        } else {
            print!("{}", gmind_mission::format_offline_plan_report(&report));
        }
        if !report.feasible {
            if !report.issues.is_empty() {
                bail!(
                    "offline plan refused ({} issue(s)): {}",
                    report.issues.len(),
                    report.issues.join("; ")
                );
            }
            let mut reasons = Vec::new();
            reasons.extend(report.missing_telemetry.iter().cloned());
            reasons.extend(report.unresolved_steps.iter().cloned());
            bail!("offline plan incomplete: {}", reasons.join("; "));
        }
        return Ok(());
    }
    let baseline = |path: &Path| {
        let saved = saved_plan(path)?;
        saved.with_context(|| format!("{} holds no plan of `gmind plan --out`", path.display()))
    };
    let baseline = diff_against.map(baseline).transpose()?;
    let (inst, mut client) = connect_authenticated(program, character, pid).await?;
    options.limits.self_character_id = inst.character_id;
    options.tell = (!as_json).then_some(|line| eprintln!("{line}"));
    let plan = build_plan(&mut client, &loaded, &options).await?;
    let diff = baseline.map(|old| diff_plans(&old, &plan));

    if let Some(dest) = out_path {
        std::fs::write(dest, serde_json::to_string_pretty(&plan)?)
            .with_context(|| format!("writing plan file {}", dest.display()))?;
    }

    if as_json {
        if let Some(diff) = diff {
            println!("{}", serde_json::to_string_pretty(&json!({"plan": plan, "diff": diff}))?);
        } else {
            println!("{}", serde_json::to_string_pretty(&plan)?);
        }
        return Ok(());
    }

    let ids: Vec<_> = plan.missions.iter().map(|mission| &mission.id[..]).collect();
    println!("PLAN OK: {} (plan sha256 {})", ids.join(", "), &plan.plan_sha256[..12]);
    println!("  Needed scopes: {}", plan.scopes.join(", "));
    println!("  Needed actions: {}", plan.actions.join(", "));
    for conflict in &plan.conflicts {
        println!("  {}", conflict.resolution);
    }
    for step in &plan.steps {
        let whose = match ids.len() {
            1 => String::new(),
            _ => format!("P{} {} ({}) ", step.priority, step.mission_id, step.lane),
        };
        println!("  [{}] {whose}{} -> {}", step.index, step.step.kind(), step.detail);
    }
    if let Some(diff) = diff {
        print!("{}", format_plan_diff(&diff));
    }
    if let Some(dest) = out_path {
        println!("Saved plan to {}. `gmind run {}` flies it.", dest.display(), dest.display());
    }
    Ok(())
}

/// The plan that `gmind plan --out` has saved to `file`. None when it holds something else.
pub(crate) fn saved_plan(file: &Path) -> Result<Option<ExecutionPlan>> {
    // Text from a pipe can be had only once, and is for whoever reads the mission.
    if !file.is_file() {
        return Ok(None);
    }
    let text = std::fs::read_to_string(file).with_context(|| format!("reading {}", file.display()))?;
    ExecutionPlan::parse(&text).with_context(|| format!("reading the plan in {}", file.display()))
}

pub(crate) fn cmd_diff(
    old_path: &Path,
    new_path: &Path,
    as_json: bool,
) -> Result<()> {
    let old_path = resolve_cli_mission(old_path)?;
    let new_path = resolve_cli_mission(new_path)?;
    let old_m = parse_mission_doc_file(&old_path)?;
    let new_m = parse_mission_doc_file(&new_path)?;
    let diff = diff_missions(&old_m, &new_m)?;
    if as_json {
        println!("{}", serde_json::to_string_pretty(&diff)?);
        return Ok(());
    }
    print!("{}", format_mission_diff(&diff));
    Ok(())
}

pub(crate) fn cmd_roster(action: RosterCommand) -> Result<()> {
    match action {
        RosterCommand::List {
            roster: roster_path,
            json: as_json,
        } => {
            let path = match roster_path {
                Some(p) => p,
                None => default_roster_path()?,
            };
            let roster = if path.exists() {
                load_roster_from(&path)?
            } else {
                TribeRoster::default()
            };
            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "path": path.display().to_string(),
                        "officers": roster.officers,
                        "peers": roster.peers,
                        "shut_out": roster.shut_out,
                    }))?
                );
                return Ok(());
            }
            println!(
                "Roster: {} ({} officer(s), {} comms peer(s))",
                path.display(),
                roster.officers.len(),
                roster.peers.len()
            );
            for o in &roster.officers {
                let state = if o.revoked { "REVOKED" } else { "active" };
                println!(
                    "  - [{state}] {} ({}) alg={} kid={}",
                    o.name, o.role, o.alg, o.kid
                );
            }
            for p in &roster.peers {
                let state = if p.revoked { "REVOKED" } else { "active" };
                let room = if p.outside_room { ", outside the room" } else { "" };
                println!(
                    "  - [peer:{state}] {} ({}{room}) npub={}",
                    p.alias,
                    p.kind.as_str(),
                    p.npub
                );
            }
            for out in &roster.shut_out {
                println!("  - [shut out] {} (character {})", out.name, out.character);
            }
            Ok(())
        }
        RosterCommand::Add {
            roster: roster_path,
            from_file,
            name,
            role,
            alg,
            kid,
            public_key,
        } => {
            let path = match roster_path {
                Some(p) => p,
                None => default_roster_path()?,
            };
            let mut roster = if path.exists() {
                load_roster_from(&path)?
            } else {
                TribeRoster::default()
            };

            let incoming = if let Some(src_path) = from_file {
                let raw = if src_path == Path::new("-") {
                    let mut buf = String::new();
                    std::io::stdin()
                        .read_to_string(&mut buf)
                        .context("reading officer snippet from stdin")?;
                    buf
                } else {
                    std::fs::read_to_string(&src_path)
                        .with_context(|| format!("reading snippet {}", src_path.display()))?
                };
                parse_officer_snippet(&raw)?
            } else {
                let name = name.context("pass --from-file SNIPPET or --name + --public-key")?;
                let pk = public_key.context("pass --public-key BASE64URL or --from-file SNIPPET")?;
                vec![build_officer_entry(name, role, alg, kid, pk)?]
            };

            let count = incoming.len();
            for entry in incoming {
                roster
                    .officers
                    .retain(|o| !o.kid.eq_ignore_ascii_case(&entry.kid));
                println!(
                    "Added officer \"{}\" ({}) alg={} kid={}",
                    entry.name, entry.role, entry.alg, entry.kid
                );
                roster.officers.push(entry);
            }
            save_roster_to(&path, &roster)?;
            println!("Saved {count} officer(s) to {}", path.display());
            Ok(())
        }
        RosterCommand::Revoke {
            roster: roster_path,
            target,
        } => {
            let path = match roster_path {
                Some(p) => p,
                None => default_roster_path()?,
            };
            let mut roster = load_roster_from(&path)?;
            let mut matched = 0usize;
            for o in &mut roster.officers {
                if o.kid.eq_ignore_ascii_case(&target) || o.name.eq_ignore_ascii_case(&target) {
                    o.revoked = true;
                    println!("Revoked officer \"{}\" (kid {})", o.name, o.kid);
                    matched += 1;
                }
            }
            if matched == 0 {
                bail!("no officer matching \"{target}\" found in {}", path.display());
            }
            save_roster_to(&path, &roster)?;
            Ok(())
        }
        RosterCommand::PeerAdd {
            roster: roster_path,
            alias,
            npub,
            kind,
            outside_room,
        } => {
            let path = match roster_path {
                Some(p) => p,
                None => default_roster_path()?,
            };
            let peer_kind = parse_peer_kind(&kind)?;
            #[cfg(feature = "comms")]
            let normalized_npub = {
                let pk = gmind_comms::parse_nostr_pubkey(&npub)?;
                nostr_to_npub_or_raw(&pk, &npub)
            };
            #[cfg(not(feature = "comms"))]
            let normalized_npub = npub.trim().to_owned();

            let mut roster = if path.exists() {
                load_roster_from(&path)?
            } else {
                TribeRoster::default()
            };
            roster.upsert_peer(PeerEntry {
                alias: alias.trim().to_owned(),
                npub: normalized_npub.clone(),
                kind: peer_kind,
                revoked: false,
                outside_room,
            });
            save_roster_to(&path, &roster)?;
            let room = if outside_room { ", outside the room" } else { "" };
            println!(
                "Added comms peer \"{}\" ({}{room}) npub={} to {}",
                alias.trim(),
                peer_kind.as_str(),
                normalized_npub,
                path.display()
            );
            Ok(())
        }
        RosterCommand::PeerRevoke {
            roster: roster_path,
            target,
        } => {
            let path = match roster_path {
                Some(p) => p,
                None => default_roster_path()?,
            };
            let mut roster = if path.exists() { load_roster_from(&path)? } else { TribeRoster::default() };
            let matched = roster.revoke_peer(&target);
            if matched > 0 {
                save_roster_to(&path, &roster)?;
                println!("Revoked {matched} comms peer(s) matching \"{target}\"");
                return Ok(());
            }
            #[cfg(feature = "comms")]
            if let Some(name) = gmind_comms::shut_out(&gmind_comms::default_comms_config_path()?, &path, &target)? {
                println!("Shut out {name}, with every comms key that their wallet signs for. To let them in again, take \
                          their [[shut_out]] entry out of {}.", path.display());
                return Ok(());
            }
            bail!("no active comms peer matching \"{target}\" found in {}", path.display());
        }
    }
}

pub(crate) fn parse_peer_kind(raw: &str) -> Result<PeerKind> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "human" => Ok(PeerKind::Human),
        "agent" => Ok(PeerKind::Agent),
        other => bail!("invalid peer kind \"{other}\" (expected \"human\" or \"agent\")"),
    }
}

pub(crate) fn parse_script_args(raw: &[String]) -> Result<Value> {
    if raw.is_empty() {
        return Ok(json!({}));
    }
    if raw.len() == 1 {
        let one = raw[0].trim();
        if let Some(path) = one.strip_prefix('@') {
            let text = std::fs::read_to_string(path)
                .with_context(|| format!("reading script args file {path}"))?;
            let val: Value = serde_json::from_str(&text)
                .with_context(|| format!("parsing script args JSON from {path}"))?;
            ensure!(val.is_object(), "script args file {path} must contain a JSON object");
            return Ok(val);
        }
        if one.starts_with('{') {
            let val: Value = serde_json::from_str(one).context("parsing script JSON args")?;
            ensure!(val.is_object(), "script JSON args must be an object");
            return Ok(val);
        }
    }
    let mut map = serde_json::Map::new();
    for item in raw {
        let Some((k, v)) = item.split_once('=') else {
            bail!("invalid script argument `{item}` (expected KEY=VALUE, a JSON object, or @file.json)");
        };
        let key = k.trim();
        ensure!(!key.is_empty(), "empty key in script argument `{item}`");
        let parsed = serde_json::from_str::<Value>(v.trim())
            .unwrap_or_else(|_| Value::String(v.to_owned()));
        map.insert(key.to_owned(), parsed);
    }
    Ok(Value::Object(map))
}

pub(crate) fn parse_allow_rights(raw: &[String]) -> Result<Vec<gmind_mission::Right>> {
    use gmind_mission::Right;
    let mut rights: Vec<Right> = Right::ALL
        .iter()
        .copied()
        .filter(|r| *r != Right::AttackPlayer)
        .collect();
    for token in raw {
        let norm = token.trim().to_ascii_lowercase().replace('_', "-");
        let right = Right::ALL
            .iter()
            .copied()
            .find(|r| r.as_str() == norm)
            .with_context(|| {
                let valid = Right::ALL.iter().map(|r| r.as_str()).collect::<Vec<_>>().join(", ");
                format!("unknown --allow right `{token}`; valid rights: {valid}")
            })?;
        if !rights.contains(&right) {
            rights.push(right);
        }
    }
    Ok(rights)
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn cmd_run_script(
    script: &Path,
    raw_args: &[String],
    ship: Option<&str>,
    next: bool,
    replace: bool,
    allow: &[String],
    status: Option<PathBuf>,
    comms_config: Option<PathBuf>,
    roster: Option<PathBuf>,
    max_memory_mb: Option<usize>,
    max_turn_ms: Option<u64>,
    as_json: bool,
) -> Result<()> {
    use gmind_mission::{
        ClaimMode, DEFAULT_MAX_MEMORY_BYTES, DEFAULT_MAX_TURN_DURATION, LocalDaemonTransport,
        ScriptIpcPaths, ScriptRunConfig, load_script_or_json, run_script,
    };

    let resolved = resolve_cli_mission(script)?;
    let (source, wrapped_args) = load_script_or_json(&resolved)?;
    let cli_args = parse_script_args(raw_args)?;
    let args = if wrapped_args.as_object().is_some_and(|m| !m.is_empty()) {
        ensure!(
            raw_args.is_empty(),
            "JSON step lists do not accept extra script arguments; use a Python script for args"
        );
        wrapped_args
    } else {
        cli_args
    };
    let allow_rights = parse_allow_rights(allow)?;
    let mode = if replace {
        ClaimMode::Replace
    } else if next {
        ClaimMode::Next
    } else {
        ClaimMode::Normal
    };

    let atlas = default_atlas_path()
        .ok()
        .and_then(|p| ghost_world::Atlas::load(&p).ok());

    let config = ScriptRunConfig {
        filename: script.display().to_string(),
        args,
        atlas,
        max_memory_bytes: Some(
            max_memory_mb
                .map(|mb| mb.saturating_mul(1024 * 1024))
                .unwrap_or(DEFAULT_MAX_MEMORY_BYTES),
        ),
        max_turn_duration: max_turn_ms
            .map(Duration::from_millis)
            .unwrap_or(DEFAULT_MAX_TURN_DURATION),
        ..Default::default()
    };

    // Arm monty-alloc hard ceiling only inside this separate `gmind run` process.
    let _ = monty_alloc::set_hard_limit(monty_types::memory_limit_with_headroom(
        config.max_memory_bytes,
        false,
    ));

    let report = if let Some(ship_name) = ship {
        #[cfg(feature = "comms")]
        {
            let cfg_path = match comms_config {
                Some(p) => p,
                None => gmind_comms::default_comms_config_path()?,
            };
            let roster_path = match roster {
                Some(p) => p,
                None => default_roster_path()?,
            };
            let mut transport = gmind_comms::CommsScriptTransport::new(
                cfg_path,
                roster_path,
                ship_name,
                config.script_id.clone(),
                mode,
                allow_rights,
            );
            run_script(&source, &config, &mut transport).await?
        }
        #[cfg(not(feature = "comms"))]
        {
            let _ = (ship_name, comms_config, roster);
            bail!("--ship requires gmind built with the `comms` feature");
        }
    } else {
        let status_file = daemon_status_file(status)?;
        let ipc = ScriptIpcPaths::from_status_file(&status_file);
        let mut transport =
            LocalDaemonTransport::new(ipc, config.script_id.clone(), mode, allow_rights);
        run_script(&source, &config, &mut transport).await?
    };

    if as_json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else if let Some(stuck) = &report.stuck_reason {
        eprintln!("script {} stuck: {stuck}", report.script_id);
    } else if let Some(evicted) = &report.evicted_reason {
        eprintln!("script {} stopped: {evicted}", report.script_id);
    } else if let Some(err) = &report.error {
        eprintln!("script {} error: {err}", report.script_id);
    } else {
        println!(
            "script {} completed ({} order(s))",
            report.script_id, report.orders_sent
        );
    }

    if let Some(stuck) = report.stuck_reason {
        bail!("stuck: {stuck}");
    }
    if let Some(evicted) = report.evicted_reason {
        bail!("{evicted}");
    }
    if let Some(err) = report.error {
        bail!("{err}");
    }
    Ok(())
}

pub(crate) async fn cmd_run(
    program: &str,
    character: Option<&str>,
    pid: Option<u64>,
    missions: &MissionArgs,
    options: RunOptions,
    log_path: Option<&Path>,
    as_json: bool,
) -> Result<()> {
    let connect = async || {
        let token_dir = || default_token_dir().map_or("<unknown>".into(), |dir| dir.display().to_string());
        let connected = connect_authenticated(program, character, pid).await;
        connected.with_context(|| format!("connecting to game client (token dir: {})", token_dir()))
    };
    let plan = match &missions.files[..] {
        [file] => saved_plan(file)?,
        _ => None,
    };
    let report = if let Some(plan) = plan {
        let flight = async |client: &mut _, options: &RunOptions| apply_plan(client, &plan, options).await;
        fly(connect().await?, options, log_path, flight).await?
    } else {
        let (loaded, stack_file) = missions.load()?;
        // What is wrong with a mission is told even when the game does not run.
        vet(&loaded, false, &options)?;
        let flight = async |client: &mut _, options: &RunOptions| {
            run_missions(client, &loaded, stack_file, options).await
        };
        fly(connect().await?, options, log_path, flight).await?
    };
    if as_json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        print_run(&missions.files, &report);
    }
    let failed: Vec<_> = report.failed.iter().map(ToString::to_string).collect();
    ensure!(failed.is_empty(), "{}", failed.join("\n"));
    Ok(())
}

/// Writes the mission that flies these steps beside a stack file. Returns its full path, and the kind of its
/// first step.
fn write_steps_by_hand(stack_file: &Path, texts: &[String]) -> Result<(PathBuf, &'static str)> {
    let mut steps = Vec::new();
    for text in texts {
        let is_json = text.trim_start().starts_with('{');
        let mission = if is_json { format!("[{text}]") } else { text.clone() };
        steps.extend(parse_mission_doc_str(&mission).with_context(|| format!("step `{text}`"))?.steps);
    }
    let kind = steps.first().context("--step holds no step")?.step.kind();
    // Whoever types a step means what it does, so nobody has to declare it.
    let mission = Mission::declaring(steps);
    lint_mission(&mission, LintOptions { strict: false }).refuse_errors()?;
    let path = std::path::absolute(stack_file)?.with_file_name("by-hand.json");
    std::fs::write(&path, serde_json::to_string_pretty(&mission)?)
        .with_context(|| format!("writing {}", path.display()))?;
    Ok((path, kind))
}

pub(crate) fn cmd_stack(action: StackCommand) -> Result<()> {
    match action {
        StackCommand::Explain(_) => {
            bail!("`gmind stack explain` is now `gmind explain`, which takes a stack.toml or several mission files")
        }
        StackCommand::Plan(_) => {
            bail!("`gmind stack plan` is now `gmind plan`, which takes a stack.toml or several mission files")
        }
        StackCommand::Apply(_) => bail!("`gmind stack apply` is now `gmind run`, which flies a saved plan too"),
        StackCommand::Run(_) => bail!("`gmind stack run` is now `gmind run`, which takes a stack.toml too"),
        StackCommand::Add { file, priority, next, id, steps, status, json: as_json, mission } => {
            if priority == Some(0) {
                bail!("priority 0 is reserved for safety; use 1 or higher");
            }
            let _locked = lock_stack_file(&file)?;
            let (path, id) = match mission {
                Some(mission) => (resolve_cli_mission(&mission)?, id),
                None => {
                    let (path, kind) = write_steps_by_hand(&file, &steps)?;
                    // The daemon flies each id only once.
                    (path, id.or_else(|| Some(format!("{kind}-{}", now_unix_ms() / 1_000))))
                }
            };
            let saved = SavedWork::load(&daemon_status_file(status)?)?;
            // Steps by hand take the place of the last ones, which were in the same file.
            let new = NewMission { path, id, priority, params: BTreeMap::new(), renews_file: !steps.is_empty(), queue_next: next };
            let (id, gone) = add_to_stack(&file, &saved, new)?;
            let stack = load_stack_file(&file)?;
            if as_json {
                let missions = stack.missions.iter().map(|entry| saved.progress(&file, entry));
                let missions = missions.collect::<Result<Vec<_>>>()?;
                println!("{}", serde_json::to_string_pretty(&json!({"id": id, "missions": missions}))?);
                return Ok(());
            }
            for entry in &stack.missions {
                if entry.id == id {
                    println!("Added P{} \"{id}\" ({}) to {}", entry.priority, entry.path, file.display());
                }
            }
            for gone in gone {
                println!("Took off \"{gone}\"");
            }
            Ok(())
        }
        StackCommand::List { file, status, json: as_json } => {
            let saved = SavedWork::load(&daemon_status_file(status)?)?;
            let stack = load_stack_file(&file)?;
            let missions = stack.missions.iter().map(|entry| saved.progress(&file, entry));
            let missions = missions.collect::<Result<Vec<_>>>()?;
            if as_json {
                let mut out = json!({"missions": missions});
                if let Some(live) = saved.daemon_live() {
                    out["daemon_live"] = json!(live);
                }
                println!("{}", serde_json::to_string_pretty(&out)?);
                return Ok(());
            }
            for mission in &missions {
                let due_min = mission.due_ms.unwrap_or(0).saturating_sub(now_unix_ms()) / 60_000;
                if mission.state == StackedState::Failed {
                    match &mission.error {
                        Some(why) => println!("P{} \"{}\" failed: {why}", mission.priority, mission.id),
                        None => println!("P{} \"{}\" failed", mission.priority, mission.id),
                    }
                    continue;
                }
                let now = match mission.state {
                    StackedState::Flies => "flies the ship".to_owned(),
                    StackedState::Queued => "is queued (no live daemon)".to_owned(),
                    StackedState::Rests => format!("flies its next round in {due_min} min"),
                    StackedState::Machines => "works the printers and refineries".to_owned(),
                    StackedState::Ended => "is over".to_owned(),
                    StackedState::Failed => unreachable!(),
                };
                let (left, steps) = (mission.steps_left.len(), mission.steps);
                println!("P{} \"{}\" {now}, {left} of {steps} step(s) left", mission.priority, mission.id);
            }
            Ok(())
        }
        StackCommand::Remove { file, id } => {
            if take_off_stack(&file, |entry| entry.id == id)?.is_empty() {
                bail!("no mission with id \"{id}\" found in {}", file.display());
            }
            println!("Removed \"{id}\" from {}", file.display());
            Ok(())
        }
    }
}

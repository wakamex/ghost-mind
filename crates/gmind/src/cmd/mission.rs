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

pub(crate) fn cmd_lint(path: &Path, params_raw: &[String], strict: bool, as_json: bool) -> Result<()> {
    let resolved = resolve_cli_mission(path)?;
    let path = resolved.as_path();
    let params = parse_cli_params(params_raw)?;
    let report = match parse_mission_doc_file(path, &params) {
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

pub(crate) fn cmd_fmt(path: &Path) -> Result<()> {
    let path = resolve_cli_mission(path)?;
    let mission = parse_mission_doc_file(&path, &BTreeMap::new())?;
    print!("{}", format_mission_text(&mission)?);
    Ok(())
}

pub(crate) fn cmd_hash(path: &Path, params_raw: &[String]) -> Result<()> {
    let path = resolve_cli_mission(path)?;
    let params = parse_cli_params(params_raw)?;
    let mission = parse_mission_doc_file(&path, &params)?;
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
    let mission = parse_mission_doc_file(mission_path, &BTreeMap::new())?;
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

pub(crate) async fn cmd_plan(
    program: &str,
    character: Option<&str>,
    pid: Option<u64>,
    missions: &MissionArgs,
    diff_against: Option<&Path>,
    out_path: Option<&Path>,
    as_json: bool,
) -> Result<()> {
    let mut options = default_options()?;
    let (loaded, _) = missions.load()?;
    // What is wrong with a mission is told even when the game does not run.
    vet(&loaded, true, &options)?;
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
    println!("  Needed scopes: {}", plan.allow.scopes.join(", "));
    println!("  Needed actions: {}", plan.allow.actions.join(", "));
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
fn saved_plan(file: &Path) -> Result<Option<ExecutionPlan>> {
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
    params_raw: &[String],
    as_json: bool,
) -> Result<()> {
    let old_path = resolve_cli_mission(old_path)?;
    let new_path = resolve_cli_mission(new_path)?;
    let params = parse_cli_params(params_raw)?;
    let old_m = parse_mission_doc_file(&old_path, &params)?;
    let new_m = parse_mission_doc_file(&new_path, &params)?;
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
        ensure!(missions.params.is_empty(), "a plan has its parameters already, so give no --param");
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
        StackCommand::Add { file, priority, next, id, params, steps, status, json: as_json, mission } => {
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
            let params = parse_cli_params(&params)?;
            let saved = SavedWork::load(&daemon_status_file(status)?)?;
            // Steps by hand take the place of the last ones, which were in the same file.
            let new = NewMission { path, id, priority, params, renews_file: !steps.is_empty(), queue_next: next };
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
                println!("{}", serde_json::to_string_pretty(&json!({"missions": missions}))?);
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

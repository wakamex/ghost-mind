use crate::*;

pub(crate) fn cmd_instances(show_all: bool, as_json: bool) -> Result<()> {
    let dir = registry_dir()?;
    let scanned = scan_registry()?;
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0);

    let visible: Vec<_> = scanned
        .iter()
        .filter(|e| show_all || e.status == InstanceStatus::Live)
        .collect();
    let skipped = scanned.len().saturating_sub(visible.len());

    if as_json {
        let rows: Vec<Value> = visible
            .iter()
            .map(|entry| {
                let inst = &entry.instance;
                let status = match entry.status {
                    InstanceStatus::Live => "live".to_owned(),
                    InstanceStatus::DeadProcess => "dead_process".to_owned(),
                    InstanceStatus::StaleHeartbeat { age_s } => {
                        format!("stale_heartbeat ({age_s:.1}s)")
                    }
                };
                json!({
                    "instance_id": inst.instance_id,
                    "pid": inst.pid,
                    "status": status,
                    "character_name": inst.character_name,
                    "character_id": inst.character_id,
                    "solar_system_id": inst.solar_system_id,
                    "ship_item_id": inst.ship_item_id,
                    "endpoint": inst.endpoint.to_string(),
                    "heartbeat_age_s": inst.heartbeat.map(|hb| ((now - hb).max(0.0) * 10.0).round() / 10.0),
                })
            })
            .collect();
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "registry_dir": dir.display().to_string(),
                "instances": rows,
                "skipped_stale_or_dead": skipped,
            }))?
        );
        return Ok(());
    }

    println!("Registry: {}", dir.display());
    if visible.is_empty() {
        println!("No running EVE Frontier clients found.");
        if skipped > 0 {
            println!(
                "({skipped} stale or dead registry entry/entries hidden; pass --all to inspect.)"
            );
        }
        println!("Start the game and enable Settings -> GHOST PROTOCOL -> Allow external programs.");
        return Ok(());
    }
    for entry in &visible {
        let inst = &entry.instance;
        let character = inst.character_name.as_deref().unwrap_or("<no character>");
        let age = inst
            .heartbeat
            .map(|hb| format!("{:.1}s ago", (now - hb).max(0.0)))
            .unwrap_or_else(|| "unknown".into());
        let state = match entry.status {
            InstanceStatus::Live => "live".to_owned(),
            InstanceStatus::DeadProcess => "DEAD PID".to_owned(),
            InstanceStatus::StaleHeartbeat { age_s } => format!("STALE ({age_s:.0}s)"),
        };
        println!(
            "- [{state}] {character} (pid {}, heartbeat {age}, endpoint {})",
            inst.pid, inst.endpoint
        );
    }
    if skipped > 0 {
        println!("({skipped} stale or dead entry/entries skipped; pass --all to inspect.)");
    }
    Ok(())
}

pub(crate) async fn cmd_doctor(
    program: &str,
    character: Option<&str>,
    pid: Option<u64>,
    probe_live: bool,
    as_json: bool,
) -> Result<()> {
    let mut checks: Vec<Value> = Vec::new();
    let mut probe_report: Option<gmind_mission::LiveWireProbeReport> = None;
    let mut loaded_token: Option<gmind_client::TokenRecord> = None;
    let mut record_check = |name: &str, status: &str, detail: String| {
        if !as_json {
            println!("[{status:<4}] {name}: {detail}");
        }
        checks.push(json!({"check": name, "status": status, "detail": detail}));
    };

    record_check("version", "PASS", gmind_mission::BUILD_VERSION.to_owned());

    record_check(
        "platform",
        "PASS",
        format!("{} / {}", std::env::consts::OS, std::env::consts::ARCH),
    );

    let root = match app_root() {
        Ok(p) => {
            let exists = p.exists();
            record_check(
                "app_root",
                if exists { "PASS" } else { "WARN" },
                format!(
                    "{} ({})",
                    p.display(),
                    if exists { "exists" } else { "not created yet by EVE Frontier" }
                ),
            );
            Some(p)
        }
        Err(err) => {
            record_check("app_root", "FAIL", format!("{err:#}"));
            None
        }
    };

    let reg_dir = root.as_ref().map(|r| r.join("registry"));
    let mut live_instances: Vec<Instance> = Vec::new();
    if let Some(ref dir) = reg_dir {
        if !dir.exists() {
            record_check(
                "registry",
                "WARN",
                format!(
                    "{} missing; start EVE Frontier and enable Settings -> GHOST PROTOCOL -> Allow external programs",
                    dir.display()
                ),
            );
        } else {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                if let Ok(meta) = std::fs::symlink_metadata(dir) {
                    if meta.file_type().is_symlink() {
                        record_check(
                            "registry_perms",
                            "FAIL",
                            format!("{} is a symlink (game refuses symlinked registry dirs)", dir.display()),
                        );
                    } else {
                        let mode = meta.permissions().mode() & 0o777;
                        if (mode & 0o077) != 0 {
                            record_check(
                                "registry_perms",
                                "WARN",
                                format!("{} mode is {mode:04o} (expected 0700)", dir.display()),
                            );
                        } else {
                            record_check(
                                "registry_perms",
                                "PASS",
                                format!("{} mode {mode:04o}", dir.display()),
                            );
                        }
                    }
                }
            }

            match scan_registry() {
                Ok(entries) => {
                    let mut stale_or_dead = 0usize;
                    for e in entries {
                        if e.status == InstanceStatus::Live {
                            live_instances.push(e.instance);
                        } else {
                            stale_or_dead += 1;
                        }
                    }
                    if live_instances.is_empty() {
                        record_check(
                            "instances",
                            "WARN",
                            format!(
                                "0 live game clients ({stale_or_dead} stale/dead entry/entries); run `gmind instances --all`"
                            ),
                        );
                    } else {
                        record_check(
                            "instances",
                            "PASS",
                            format!(
                                "{} live game client(s), {stale_or_dead} stale/dead",
                                live_instances.len()
                            ),
                        );
                    }
                }
                Err(err) => record_check("instances", "FAIL", format!("{err:#}")),
            }
        }
    }

    if let Ok(tdir) = default_token_dir() {
        record_check(
            "token_dir",
            "PASS",
            format!(
                "{} ({})",
                tdir.display(),
                if tdir.exists() { "exists" } else { "will be created on `gmind pair`" }
            ),
        );
    }

    if let Ok(selected) = select_instance(&live_instances, character, pid) {
        if let Endpoint::UnixSocket(ref sock) = selected.endpoint {
            if sock.exists() {
                record_check("endpoint", "PASS", format!("socket {} exists", sock.display()));
            } else {
                record_check(
                    "endpoint",
                    "FAIL",
                    format!("socket {} is missing on disk", sock.display()),
                );
            }
        } else {
            record_check("endpoint", "PASS", format!("pipe {}", selected.endpoint));
        }

        match Client::connect(selected).await {
            Ok(mut client) => {
                record_check("handshake", "PASS", "protocol 1 handshake succeeded".into());
                match client.ping().await {
                    Ok(pong) => record_check("ping", "PASS", format!("reply: {pong}")),
                    Err(err) => record_check("ping", "FAIL", format!("{err:#}")),
                }
                let want_char = character.or(selected.character_name.as_deref());
                match load_token(program, want_char) {
                    Ok(token_rec) => {
                        loaded_token = Some(token_rec.clone());
                        record_check(
                            "token",
                            "PASS",
                            format!(
                                "loaded token for \"{}\" / \"{}\" (scopes: {})",
                                token_rec.program,
                                token_rec.character,
                                token_rec.scopes.join(", ")
                            ),
                        );
                        client.login_record(&token_rec);
                        match client.call("get_temperature", json!({})).await {
                            Ok(temp) => {
                                record_check(
                                    "auth_read",
                                    "PASS",
                                    format!(
                                        "authenticated get_temperature ok (external {:.1} K)",
                                        temp["external"].as_f64().unwrap_or(0.0)
                                    ),
                                );
                                if probe_live {
                                    let rep = probe_live_wire_schema(&mut client).await;
                                    for c in &rep.checks {
                                        record_check(
                                            &format!("wire/{}", c.endpoint),
                                            &c.status,
                                            c.detail.clone(),
                                        );
                                    }
                                    probe_report = Some(rep);
                                }
                            }
                            Err(err) => record_check(
                                "auth_read",
                                "FAIL",
                                format!("authenticated call failed: {err:#} (re-run `gmind pair`)"),
                            ),
                        }
                    }
                    Err(err) => record_check("token", "WARN", format!("{err:#}")),
                }
            }
            Err(err) => record_check("handshake", "FAIL", format!("{err:#}")),
        }
    }

    if as_json {
        let overlay_path = default_overlay_path().ok();
        let atlas_path = default_atlas_path().ok();
        let roster_path = default_roster_path().ok();
        let daemon_dir = default_daemon_dir().ok();
        let token_dir = default_token_dir().ok();
        #[cfg(feature = "comms")]
        let comms_config_path = gmind_comms::default_comms_config_path().ok();

        let (effective_settings, overlay_error) = match overlay_path.as_deref() {
            Some(path) => match load_overlay_from(path) {
                Ok(ov) => {
                    let eff = ov.tighten_limits(SafetyLimits::default());
                    (
                        Some(json!({
                            "player_clearance_m": eff.player_clearance_m,
                            "keep_distance": eff.keep_distance,
                            "cast_clearance_m": eff.cast_clearance_m,
                            "weapon_reach_m": eff.weapon_reach_m,
                            "leave_on_sight_above": eff.leave_on_sight_above,
                            "max_shell_injuries": eff.max_shell_injuries,
                            "when_attacked": ov.when_attacked.as_str(),
                            "shield_at_rest": ov.shield_at_rest,
                            "duel_policy_path": ov.duel_policy_path,
                            "fetch_count": ov.fetch.len(),
                        })),
                        None,
                    )
                }
                Err(err) => (None, Some(format!("{err:#}"))),
            },
            None => (None, None),
        };

        #[allow(unused_mut)]
        let mut files = json!({
            "app_root": root.as_ref().map(|p| p.display().to_string()),
            "app_root_exists": root.as_ref().is_some_and(|p| p.exists()),
            "registry_dir": reg_dir.as_ref().map(|p| p.display().to_string()),
            "registry_exists": reg_dir.as_ref().is_some_and(|p| p.exists()),
            "token_dir": token_dir.as_ref().map(|p| p.display().to_string()),
            "token_dir_exists": token_dir.as_ref().is_some_and(|p| p.exists()),
            "overlay_path": overlay_path.as_ref().map(|p| p.display().to_string()),
            "overlay_exists": overlay_path.as_ref().is_some_and(|p| p.exists()),
            "atlas_path": atlas_path.as_ref().map(|p| p.display().to_string()),
            "atlas_exists": atlas_path.as_ref().is_some_and(|p| p.exists()),
            "roster_path": roster_path.as_ref().map(|p| p.display().to_string()),
            "roster_exists": roster_path.as_ref().is_some_and(|p| p.exists()),
            "daemon_dir": daemon_dir.as_ref().map(|p| p.display().to_string()),
        });
        #[cfg(feature = "comms")]
        {
            files["comms_config_path"] =
                json!(comms_config_path.as_ref().map(|p| p.display().to_string()));
            files["comms_config_exists"] =
                json!(comms_config_path.as_ref().is_some_and(|p| p.exists()));
        }

        let token_rec = loaded_token.or_else(|| load_token(program, character).ok());
        let token_json = token_rec.as_ref().map(|rec| {
            json!({
                "program": rec.program,
                "character": rec.character,
                "scopes": rec.scopes,
            })
        });
        let mut payload = json!({
            "version": gmind_mission::BUILD_VERSION,
            "platform": {
                "os": std::env::consts::OS,
                "arch": std::env::consts::ARCH,
            },
            "files": files,
            "token": token_json,
            "effective_settings": effective_settings,
            "checks": checks,
        });
        if let Some(err) = overlay_error {
            payload["overlay_error"] = json!(err);
        }
        if let Some(ref rep) = probe_report {
            payload["wire_probe"] = serde_json::to_value(rep)?;
        }
        println!("{}", serde_json::to_string_pretty(&payload)?);
    }
    if probe_live {
        match probe_report {
            Some(ref rep) if !rep.ok => {
                bail!(
                    "live wire-schema probe detected {} failure(s) and {} warning(s)",
                    rep.fail_count,
                    rep.warn_count
                );
            }
            None => {
                bail!("--probe-live requested but no authenticated live game client was reachable");
            }
            Some(_) => {}
        }
    }
    Ok(())
}

pub(crate) async fn cmd_events(
    program: &str,
    character: Option<&str>,
    pid: Option<u64>,
    filter: Option<&str>,
    limit: usize,
    as_json: bool,
) -> Result<()> {
    let (_inst, client) = connect_authenticated(program, character, pid).await?;
    let wanted = filter.map(|raw| {
        raw.split(',')
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
    });
    let (accepted, mut rx) = client.into_events(wanted).await?;
    if !as_json {
        eprintln!(
            "Subscribed to {} event stream(s): {}",
            accepted.len(),
            if accepted.is_empty() {
                "<default>".to_owned()
            } else {
                accepted.join(", ")
            }
        );
    }
    let mut seen = 0usize;
    while let Some(event) = rx.recv().await {
        if as_json {
            println!("{event}");
        } else {
            let name = event["params"]["event"]
                .as_str()
                .or_else(|| event["method"].as_str())
                .unwrap_or("event");
            println!("{name}: {}", event["params"]);
        }
        seen += 1;
        if limit > 0 && seen >= limit {
            break;
        }
    }
    Ok(())
}

pub(crate) fn cmd_steps(executable_only: bool, schema: bool, as_json: bool) -> Result<()> {
    if schema {
        println!("{}", serde_json::to_string_pretty(&mission_json_schema())?);
        return Ok(());
    }
    let rows: Vec<_> = STEP_DOCS
        .iter()
        .filter(|d| !executable_only || d.executable)
        .collect();
    if as_json {
        println!("{}", serde_json::to_string_pretty(&rows)?);
        return Ok(());
    }
    for row in rows {
        let mode = if row.executable { "run+lint" } else { "lint    " };
        println!("{:<18} [{}]  fields: {}", row.kind, mode, row.fields);
        println!("                           {}", row.summary);
    }
    println!("\nScripts report progress with progress({{\"engines\": 3}}) (a dict of name -> number).");
    Ok(())
}

pub(crate) async fn cmd_pair(
    program: &str,
    character: Option<&str>,
    pid: Option<u64>,
    scopes_arg: Option<&str>,
    as_json: bool,
) -> Result<()> {
    let list = instances()?;
    let inst = select_instance(&list, character, pid)?;
    let target_character = character
        .map(str::to_owned)
        .or_else(|| inst.character_name.clone())
        .context("no character is currently in session in that game client; log into a character first")?;

    let owned_scopes: Vec<String> = match scopes_arg {
        Some(raw) => raw
            .split(',')
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .collect(),
        None => DEFAULT_SCOPES.iter().map(|s| (*s).to_owned()).collect(),
    };
    let scope_refs: Vec<&str> = owned_scopes.iter().map(String::as_str).collect();

    if as_json {
        eprintln!(
            "Requesting pairing for program \"{program}\" on character \"{target_character}\" with scopes [{}]...",
            scope_refs.join(", ")
        );
        eprintln!("Accept the pairing prompt inside EVE Frontier (it expires in 60 seconds).");
    } else {
        println!(
            "Requesting pairing for program \"{program}\" on character \"{target_character}\" with scopes [{}]...",
            scope_refs.join(", ")
        );
        println!("Accept the pairing prompt inside EVE Frontier (it expires in 60 seconds).");
    }

    let mut client = Client::connect(inst).await?;
    let record = client
        .pair(program, &target_character, &scope_refs)
        .await
        .context("pairing failed")?;
    let saved_path = save_token(&record)?;

    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "program": record.program,
                "character": record.character,
                "scopes": record.scopes,
                "token_path": saved_path.display().to_string(),
            }))?
        );
        return Ok(());
    }

    println!(
        "Paired \"{}\" with character \"{}\" (scopes: {}).",
        record.program,
        record.character,
        record.scopes.join(", ")
    );
    println!("Token saved privately to {}", saved_path.display());
    Ok(())
}

pub(crate) async fn cmd_status(
    program: &str,
    character: Option<&str>,
    pid: Option<u64>,
    shields_path: Option<&Path>,
    as_json: bool,
) -> Result<()> {
    let (inst, mut client) = connect_authenticated(program, character, pid).await?;
    let mut base = SafetyLimits {
        self_character_id: inst.character_id,
        ..SafetyLimits::default()
    };
    if let Some(path) = shields_path {
        base.shield_feed = Some(Arc::new(ShieldFeed::new(path.to_path_buf())));
    }
    let limits = load_default_overlay()?.tighten_limits(base);
    let snap = read_safety_snapshot(&mut client, &limits).await?;
    let modules = client
        .call("list_modules", json!({}))
        .await
        .unwrap_or_else(|_| json!({"modules": []}));
    let verdict = evaluate_preflight(&snap, &limits);
    let shown_to = shown_to();

    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "character": inst.character_name,
                "snapshot": snap,
                "preflight_safe": verdict.is_safe(),
                "preflight_reasons": verdict.reasons(),
                "warnings": snap.warnings(),
                "modules": modules["modules"],
                "shown_to": shown_to,
            }))?
        );
        return Ok(());
    }

    let shade_label = if snap.is_shaded(limits.sunlit_k) {
        "shaded"
    } else {
        "sunlit"
    };
    println!(
        "Character: {}",
        inst.character_name.as_deref().unwrap_or("<unknown>")
    );
    println!(
        "Ship: {} ({}), in_space={}, speed={:.1} m/s",
        snap.ship_name, snap.ship_type, snap.in_space, snap.speed
    );
    println!(
        "Temperature: external {:.1} K ({shade_label}), internal {:.1} K / overheat {:.1} K",
        snap.external_k, snap.internal_k, snap.overheat_at_k
    );
    println!(
        "Shell: {:.1} / {:.1} injuries",
        snap.shell_points, snap.shell_points_cap
    );
    println!(
        "Vitals: hull {:.0} (damage {:.0}), capacitor {:.1}/{:.1} MJ, fuel {}",
        snap.hull_hp,
        snap.hull_damage,
        snap.capacitor,
        snap.capacitor_capacity,
        snap.fuel.map_or("unknown".into(), |kg| format!("{kg:.1}"))
    );
    println!(
        "Threats: {} player(s) within {:.0} km, {} aggressor(s)",
        snap.nearby_players.len(),
        limits.player_clearance_m / 1000.0,
        snap.aggressors.len()
    );
    let format_contact = |ship: &NearbyShipSummary| {
        let shield = ship
            .target_shield
            .as_ref()
            .map(|r| format!(" [shield: {}]", r.summary()))
            .unwrap_or_default();
        if !ship.ship_name.is_empty() && ship.ship_name != ship.label() {
            format!("{} ({}) at {:.1} km{shield}", ship.label(), ship.ship_name, ship.distance_m / 1000.0)
        } else {
            format!("{} at {:.1} km{shield}", ship.label(), ship.distance_m / 1000.0)
        }
    };
    if !snap.all_players.is_empty() {
        let ships: Vec<String> = snap.all_players.iter().map(format_contact).collect();
        println!("Players: {}", ships.join(", "));
    }
    if !snap.friends.is_empty() {
        let ships: Vec<String> = snap.friends.iter().map(format_contact).collect();
        println!("Friends: {}", ships.join(", "));
    }
    if !snap.npcs.is_empty() {
        let ships: Vec<String> = snap
            .npcs
            .iter()
            .map(|ship| format!("{} at {:.1} km", ship.label(), ship.distance_m / 1000.0))
            .collect();
        println!("NPC ships: {}", ships.join(", "));
    }
    if let Some(danger) = &snap.danger
        && !danger.attackers.is_empty()
    {
        println!("Risk (estimate): {}", danger.reason());
    }

    if let Some(arr) = modules["modules"].as_array()
        && !arr.is_empty()
    {
        let names: Vec<String> = arr
            .iter()
            .filter_map(|m| {
                let ty = m["type_name"].as_str()?;
                let state = if m["online"].as_bool().unwrap_or(false) {
                    "online"
                } else {
                    "offline"
                };
                Some(format!("{ty} ({state})"))
            })
            .collect();
        println!("Modules: {}", names.join(", "));
    }

    if !shown_to.is_empty() {
        println!("Shown to: {}", shown_to.join(", "));
    }
    for warning in snap.warnings() {
        println!("Warning: {warning}.");
    }
    match verdict {
        SafetyVerdict::Safe => println!("Preflight: SAFE"),
        SafetyVerdict::Refuse(reasons) => {
            println!("Preflight: REFUSED ({})", reasons.join("; "));
        }
    }
    Ok(())
}

pub(crate) async fn cmd_catalog(
    program: &str,
    character: Option<&str>,
    pid: Option<u64>,
    filter: Option<&str>,
    as_json: bool,
) -> Result<()> {
    let (_inst, mut client) = connect_authenticated(program, character, pid).await?;
    let catalog = client.catalog().await?;
    if as_json {
        println!("{}", serde_json::to_string_pretty(&catalog)?);
        return Ok(());
    }
    let needle = filter.map(|f| f.to_ascii_lowercase());
    let mut count = 0usize;
    for cmd in catalog["commands"].as_array().into_iter().flatten() {
        let name = cmd["name"].as_str().unwrap_or("");
        let scope = cmd["scope"].as_str().unwrap_or("");
        if let Some(ref f) = needle
            && !name.to_ascii_lowercase().contains(f)
            && !scope.to_ascii_lowercase().contains(f)
        {
            continue;
        }
        println!("{name:<28} [{scope}]");
        count += 1;
    }
    println!("{count} command(s) listed.");
    Ok(())
}

fn is_control_lease_error(err: &anyhow::Error) -> bool {
    let text = format!("{err:#}");
    text.contains("control_busy") || text.contains("control_required")
}

async fn lookup_control_writer(client: &mut gmind_client::Client) -> Option<Value> {
    let status = client.control_status().await.ok()?;
    let writer = status.get("writer")?.clone();
    (!writer.is_null()).then_some(writer)
}

fn local_daemon_event_hint(character: Option<&str>) -> Option<String> {
    let path = crate::cmd::daemon_status_file(None).ok()?;
    if gmind_mission::daemon_status_lock_held(&path) == Some(false) {
        return None;
    }
    let status = gmind_mission::read_daemon_status(&path).ok()??;
    if let (Some(want), Some(have)) = (character, status.character_name.as_deref())
        && !want.eq_ignore_ascii_case(have)
    {
        return None;
    }
    status
        .last_event
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
}

fn format_control_writer_hint_with_event(writer: &Value, daemon_event: Option<&str>) -> String {
    let controller = writer["controller_id"]
        .as_str()
        .filter(|s| !s.is_empty());
    let holder = controller
        .map(|s| format!("\"{s}\""))
        .unwrap_or_else(|| "another writer".to_owned());
    let daemon_note = daemon_event
        .filter(|_| controller == Some(gmind_mission::DAEMON_CONTROLLER_ID))
        .map(|e| format!("daemon: {e}"));
    let left_note = writer["seconds_left"]
        .as_f64()
        .filter(|s| s.is_finite() && *s > 0.0)
        .map(|left| format!("{left:.0}s left"));
    match (left_note, daemon_note) {
        (Some(left), Some(note)) => format!("writer lease is held by {holder} ({left}; {note})"),
        (Some(left), None) => format!("writer lease is held by {holder} ({left})"),
        (None, Some(note)) => format!("writer lease is held by {holder} ({note})"),
        (None, None) => format!("writer lease is held by {holder}"),
    }
}

fn format_control_writer_hint(writer: &Value, character: Option<&str>) -> String {
    let daemon_event = (writer["controller_id"].as_str() == Some(gmind_mission::DAEMON_CONTROLLER_ID))
        .then(|| local_daemon_event_hint(character))
        .flatten();
    format_control_writer_hint_with_event(writer, daemon_event.as_deref())
}

pub(crate) async fn cmd_call(
    program: &str,
    character: Option<&str>,
    pid: Option<u64>,
    command: &str,
    arguments_raw: &str,
    claim: bool,
) -> Result<()> {
    let stdin_buf;
    let raw = if arguments_raw == "-" {
        use std::io::Read as _;
        let mut s = String::new();
        std::io::stdin()
            .read_to_string(&mut s)
            .context("reading command arguments JSON from stdin")?;
        stdin_buf = s;
        stdin_buf.as_str()
    } else {
        arguments_raw
    };
    let arguments: Value =
        serde_json::from_str(raw).context("parsing command arguments as JSON")?;
    let (_inst, mut client) = connect_authenticated(program, character, pid).await?;
    if claim
        && let Err(err) = client.claim("gmind-cli", 60).await
    {
        if is_control_lease_error(&err)
            && let Some(writer) = lookup_control_writer(&mut client).await
        {
            return Err(err.context(format_control_writer_hint(&writer, character)));
        }
        return Err(err);
    }
    let outcome = if goes_beside_flight(command) {
        client.call_beside_flight(command, arguments).await
    } else {
        client.call(command, arguments).await
    };
    let writer_hint = match &outcome {
        Err(err) if is_control_lease_error(err) => lookup_control_writer(&mut client).await,
        _ => None,
    };
    if claim {
        let _ = client.release().await;
    }
    let result = match outcome {
        Ok(res) => res,
        Err(err) => {
            if let Some(writer) = writer_hint {
                return Err(err.context(format_control_writer_hint(&writer, character)));
            }
            return Err(err);
        }
    };
    println!("{}", serde_json::to_string_pretty(&result)?);
    Ok(())
}

/// Resident JSON-line RPC server (`gmind call --serve`): keeps one authenticated Ghost Protocol
/// connection open and serves one JSON object per line on stdin (`{"command":"...","args":{}}`),
/// writing one compact JSON reply per line on stdout until EOF.
pub(crate) async fn cmd_call_serve(
    program: &str,
    character: Option<&str>,
    pid: Option<u64>,
    session_claim: bool,
) -> Result<()> {
    use std::io::Write as _;
    use std::time::Instant;
    use tokio::io::{AsyncBufReadExt as _, BufReader};

    let (_inst, mut client) = connect_authenticated(program, character, pid).await?;
    let mut last_renew = Instant::now();
    if session_claim {
        client.claim("gmind-cli", 60).await?;
        last_renew = Instant::now();
    }

    let mut lines = BufReader::new(tokio::io::stdin()).lines();
    let mut stdout = std::io::stdout();
    let mut need_reconnect = false;

    while let Some(line) = lines.next_line().await.context("reading request from stdin")? {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(err) => {
                writeln!(
                    stdout,
                    "{}",
                    json!({"ok": false, "error": format!("invalid JSON request: {err}")})
                )?;
                stdout.flush()?;
                continue;
            }
        };
        let req_id = req.get("id").cloned();
        let Some(command) = req["command"].as_str().map(str::trim).filter(|s| !s.is_empty()) else {
            let mut reply = json!({"ok": false, "error": "request missing non-empty \"command\""});
            if let Some(id) = req_id {
                reply["id"] = id;
            }
            writeln!(stdout, "{reply}")?;
            stdout.flush()?;
            continue;
        };
        let arguments = req
            .get("args")
            .or_else(|| req.get("arguments"))
            .cloned()
            .unwrap_or_else(|| json!({}));
        let per_call_claim = !session_claim && req["claim"].as_bool().unwrap_or(false);

        if need_reconnect {
            match connect_authenticated(program, character, pid).await {
                Ok((_inst, fresh)) => {
                    client = fresh;
                    need_reconnect = false;
                    if session_claim {
                        let _ = client.claim("gmind-cli", 60).await;
                        last_renew = Instant::now();
                    }
                }
                Err(err) => {
                    let mut reply = json!({"ok": false, "error": format!("reconnect failed: {err:#}")});
                    if let Some(id) = req_id {
                        reply["id"] = id;
                    }
                    writeln!(stdout, "{reply}")?;
                    stdout.flush()?;
                    continue;
                }
            }
        }

        if session_claim && last_renew.elapsed() >= Duration::from_secs(25) {
            if client.renew(60).await.is_err() {
                let _ = client.try_claim("gmind-cli", 60).await;
            }
            last_renew = Instant::now();
        }
        if per_call_claim
            && let Err(err) = client.claim("gmind-cli", 60).await
        {
            let writer_hint = if is_control_lease_error(&err) {
                lookup_control_writer(&mut client).await
            } else {
                None
            };
            let code = err.downcast_ref::<gmind_client::GameError>().map(|e| e.code);
            let msg = match &writer_hint {
                Some(writer) => format!("{}: {err:#}", format_control_writer_hint(writer, character)),
                None => format!("{err:#}"),
            };
            let mut reply = json!({"ok": false, "error": msg});
            if let Some(c) = code {
                reply["code"] = json!(c);
            }
            if let Some(writer) = writer_hint {
                reply["writer"] = writer;
            }
            if let Some(id) = req_id {
                reply["id"] = id;
            }
            writeln!(stdout, "{reply}")?;
            stdout.flush()?;
            continue;
        }

        let mut outcome = if goes_beside_flight(command) {
            client.call_beside_flight(command, arguments.clone()).await
        } else {
            client.call(command, arguments.clone()).await
        };

        // Ghost Protocol closes idle connections after ~30 s. On a transport drop (not a GameError),
        // transparently reconnect and retry once for read-only observe calls; for mutating calls,
        // mark reconnect for the next request without retrying the mutation twice.
        if let Err(ref err) = outcome
            && err.downcast_ref::<gmind_client::GameError>().is_none()
        {
            let is_observe = gmind_client::scope_of(command) == Some("observe");
            if is_observe {
                if let Ok((_inst, fresh)) = connect_authenticated(program, character, pid).await {
                    client = fresh;
                    if session_claim {
                        let _ = client.claim("gmind-cli", 60).await;
                        last_renew = Instant::now();
                    }
                    outcome = if goes_beside_flight(command) {
                        client.call_beside_flight(command, arguments).await
                    } else {
                        client.call(command, arguments).await
                    };
                } else {
                    need_reconnect = true;
                }
            } else {
                need_reconnect = true;
            }
        }

        let writer_hint = match &outcome {
            Err(err) if is_control_lease_error(err) => lookup_control_writer(&mut client).await,
            _ => None,
        };
        if per_call_claim {
            let _ = client.release().await;
        }

        let mut reply = match outcome {
            Ok(result) => json!({"ok": true, "result": result}),
            Err(err) => {
                let code = err.downcast_ref::<gmind_client::GameError>().map(|e| e.code);
                let msg = match &writer_hint {
                    Some(writer) => format!("{}: {err:#}", format_control_writer_hint(writer, character)),
                    None => format!("{err:#}"),
                };
                let mut obj = json!({"ok": false, "error": msg});
                if let Some(c) = code {
                    obj["code"] = json!(c);
                }
                if let Some(writer) = writer_hint {
                    obj["writer"] = writer;
                }
                obj
            }
        };
        if let Some(id) = req_id {
            reply["id"] = id;
        }
        writeln!(stdout, "{reply}")?;
        stdout.flush()?;
    }

    if session_claim {
        let _ = client.release().await;
    }
    Ok(())
}

pub(crate) fn parse_point_arg(raw: &str) -> Result<[f64; 3]> {
    let trimmed = raw.trim();
    if trimmed.starts_with('[') {
        let arr: Vec<f64> = serde_json::from_str(trimmed)
            .with_context(|| format!("parsing 3D point JSON {trimmed:?}"))?;
        if arr.len() != 3 || !arr.iter().all(|v| v.is_finite()) {
            bail!("3D point must contain exactly 3 finite numbers: {trimmed:?}");
        }
        return Ok([arr[0], arr[1], arr[2]]);
    }
    let parts: Vec<&str> = if trimmed.contains(',') {
        trimmed.split(',').map(str::trim).filter(|s| !s.is_empty()).collect()
    } else {
        trimmed.split_whitespace().collect()
    };
    if parts.len() != 3 {
        bail!("3D point must be \"x,y,z\" or \"[x,y,z]\", got {trimmed:?}");
    }
    let mut out = [0.0f64; 3];
    for (i, part) in parts.iter().enumerate() {
        let val: f64 = part
            .parse()
            .with_context(|| format!("parsing coordinate {i} ({part:?}) in {trimmed:?}"))?;
        if !val.is_finite() {
            bail!("coordinate {i} must be finite in {trimmed:?}");
        }
        out[i] = val;
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn cmd_detour(
    program: &str,
    character: Option<&str>,
    pid: Option<u64>,
    to_raw: &str,
    from_raw: Option<&str>,
    hook_spec: &str,
    max_triangles: u64,
    timeout_ms: u64,
) -> Result<()> {
    let to = parse_point_arg(to_raw)?;
    let explicit_from = from_raw.map(parse_point_arg).transpose()?;
    let hook = gmind_mission::WaypointDetourHook::parse_spec(hook_spec)?
        .with_timeout(Duration::from_millis(timeout_ms));
    let (_inst, mut client) = connect_authenticated(program, character, pid).await?;
    let (ship, surroundings) =
        gmind_mission::collect_surroundings_readonly(&mut client, max_triangles).await?;
    let from = match explicit_from {
        Some(p) => p,
        None => ghost_world::shapes::parse_vec3(&ship["position"])
            .context("ship position unavailable from get_ship_state")?,
    };
    let solar_system_id = ship["solar_system_id"].as_u64().unwrap_or(0);
    let ship_radius_m = ship["radius"].as_f64().unwrap_or(30.0);
    let own_ball_id = ship["ball_id"]
        .as_str()
        .map(str::to_owned)
        .or_else(|| ship["ball_id"].as_u64().map(|n| n.to_string()));
    let balls = gmind_mission::collect_nearby_floating_balls_readonly(
        &mut client,
        from,
        to,
        own_ball_id.as_deref(),
        surroundings.as_ref().map(|s| s.objects.as_slice()),
    )
    .await;
    let balls_count = balls.len();
    let large_objects = surroundings.as_ref().map_or(0, |s| s.samples.len());
    let query = gmind_mission::DetourQuery {
        solar_system_id,
        from,
        to,
        ship_radius_m,
        surroundings,
        saved_site: false,
        balls,
    };
    let started = std::time::Instant::now();
    let reply = hook.query(&query).await?;
    let elapsed_ms = started.elapsed().as_millis() as u64;
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "reply": reply,
            "elapsed_ms": elapsed_ms,
            "solar_system_id": solar_system_id,
            "from": from,
            "to": to,
            "ship_radius_m": ship_radius_m,
            "large_objects": large_objects,
            "balls": balls_count,
        }))?
    );
    Ok(())
}

#[cfg(test)]
mod detour_arg_tests {
    use super::{format_control_writer_hint_with_event, parse_point_arg};
    use serde_json::json;

    #[test]
    fn parse_point_arg_accepts_csv_json_and_whitespace() {
        assert_eq!(parse_point_arg("-1.5, 2.0, 3000").unwrap(), [-1.5, 2.0, 3000.0]);
        assert_eq!(parse_point_arg("[-10, 20, -30.5]").unwrap(), [-10.0, 20.0, -30.5]);
        assert_eq!(parse_point_arg("1 2 3").unwrap(), [1.0, 2.0, 3.0]);
        assert!(parse_point_arg("1,2").is_err());
    }

    #[test]
    fn control_writer_hint_includes_daemon_last_event_only_for_gmind_daemon() {
        let daemon_writer = json!({"controller_id": "gmind-daemon", "seconds_left": 29.0});
        assert_eq!(
            format_control_writer_hint_with_event(&daemon_writer, Some("auto_respawn_wait")),
            "writer lease is held by \"gmind-daemon\" (29s left; daemon: auto_respawn_wait)"
        );
        let cli_writer = json!({"controller_id": "gmind-cli", "seconds_left": 12.0});
        assert_eq!(
            format_control_writer_hint_with_event(&cli_writer, Some("auto_respawn_wait")),
            "writer lease is held by \"gmind-cli\" (12s left)"
        );
    }
}

use crate::*;

pub(crate) fn cmd_overlay(action: OverlayCommand) -> Result<()> {
    match action {
        OverlayCommand::Init {
            overlay: overlay_path,
            force,
        } => {
            let path = match overlay_path {
                Some(p) => p,
                None => default_overlay_path()?,
            };
            let _locked = lock_overlay_file(&path)?;
            if path.exists() && !force {
                bail!(
                    "overlay file already exists at {} (pass --force to overwrite)",
                    path.display()
                );
            }
            ghost_world::atomic_write_file(&path, starter_overlay_toml().as_bytes())
                .with_context(|| format!("writing starter overlay {}", path.display()))?;
            println!("Created starter local overlay at {}", path.display());
            Ok(())
        }
        OverlayCommand::Show {
            overlay: overlay_path,
            json: as_json,
        } => {
            let path = match overlay_path {
                Some(p) => p,
                None => default_overlay_path()?,
            };
            let exists = path.exists();
            let overlay = load_overlay_from(&path)?;
            let effective = overlay.tighten_limits(SafetyLimits::default());
            let sha = overlay.sha256()?;
            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "path": path.display().to_string(),
                        "exists": exists,
                        "sha256": sha,
                        "effective_limits": {
                            "player_clearance_m": effective.player_clearance_m,
                            "keep_distance": effective.keep_distance,
                            "cast_clearance_m": effective.cast_clearance_m,
                            "weapon_reach_m": effective.weapon_reach_m,
                            "leave_on_sight_above": effective.leave_on_sight_above,
                            "max_shell_injuries": effective.max_shell_injuries,
                            "overheat_margin_k": effective.overheat_margin_k,
                        },
                        "overlay": overlay,
                    }))?
                );
                return Ok(());
            }
            println!(
                "Overlay: {} ({}, sha256 {})",
                path.display(),
                if exists { "loaded" } else { "default/empty" },
                &sha[..12]
            );
            println!(
                "Effective tightened limits: player_clearance={:.0} m ({}), cast_clearance={:.0} m, \
                 weapon_reach={:.0} m, leave_on_sight_above={}, max_shell={:.1}, overheat_margin={:.1} K",
                effective.player_clearance_m,
                if effective.keep_distance { "at all times" } else { "while the Leap is not ready" },
                effective.cast_clearance_m,
                effective.weapon_reach_m,
                effective.leave_on_sight_above,
                effective.max_shell_injuries,
                effective.overheat_margin_k
            );
            if !overlay.keep.is_empty() {
                println!("Keeps in a full hold: {}", overlay.keep);
            }
            println!("Avoid systems: {:?}", overlay.avoid_systems);
            println!("Avoid pilots: {:?}", overlay.avoid_pilots);
            println!("Avoid zones: {}", overlay.avoid_zones.len());
            for z in &overlay.avoid_zones {
                println!(
                    "  - \"{}\" sys={:?} pos=[{:.0}, {:.0}, {:.0}] radius={:.0} m",
                    z.name, z.solar_system_id, z.position[0], z.position[1], z.position[2], z.radius_m
                );
            }
            Ok(())
        }
        OverlayCommand::AddAvoid {
            overlay: overlay_path,
            name,
            system,
            x,
            y,
            z,
            radius,
        } => {
            if !radius.is_finite() || radius <= 0.0 {
                bail!("avoid zone radius must be positive");
            }
            let path = match overlay_path {
                Some(p) => p,
                None => default_overlay_path()?,
            };
            edit_overlay_at(&path, |overlay| {
                overlay
                    .avoid_zones
                    .retain(|zone| !zone.name.eq_ignore_ascii_case(&name));
                overlay.avoid_zones.push(AvoidZone {
                    name: name.clone(),
                    solar_system_id: system,
                    position: [x, y, z],
                    radius_m: radius,
                });
                Ok(())
            })?;
            println!(
                "Saved avoid zone \"{name}\" ([{x:.0}, {y:.0}, {z:.0}], r={radius:.0} m) to {}",
                path.display()
            );
            Ok(())
        }
        OverlayCommand::RemoveAvoid {
            overlay: overlay_path,
            name,
        } => {
            let path = match overlay_path {
                Some(p) => p,
                None => default_overlay_path()?,
            };
            edit_overlay_at(&path, |overlay| {
                let before = overlay.avoid_zones.len();
                overlay
                    .avoid_zones
                    .retain(|zone| !zone.name.eq_ignore_ascii_case(&name));
                if overlay.avoid_zones.len() == before {
                    bail!("no avoid zone named \"{name}\" found in {}", path.display());
                }
                Ok(())
            })?;
            println!("Removed avoid zone \"{name}\" from {}", path.display());
            Ok(())
        }
        OverlayCommand::FetchAdd {
            overlay: overlay_path,
            url,
            file,
            every_s,
            sign,
            json: as_json,
        } => {
            let normalized_file = gmind_mission::FetchEntry::normalize_file(&file)?;
            let entry = gmind_mission::FetchEntry {
                url: url.trim().to_owned(),
                file: normalized_file,
                every_s,
                sign,
            };
            entry.validate()?;
            let path = match overlay_path {
                Some(p) => p,
                None => default_overlay_path()?,
            };
            let fetch = edit_overlay_at(&path, |overlay| {
                overlay.fetch.retain(|existing| {
                    gmind_mission::FetchEntry::normalize_file(&existing.file)
                        .map(|n| n != entry.file)
                        .unwrap_or_else(|_| existing.file.trim() != entry.file)
                });
                overlay.fetch.push(entry.clone());
                Ok(overlay.fetch.clone())
            })?;
            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "overlay_path": path.display().to_string(),
                        "entry": entry,
                        "fetch": fetch,
                    }))?
                );
                return Ok(());
            }
            println!(
                "Saved [[fetch]] \"{}\" <- {} (every {} s, sign={}) to {}",
                entry.file,
                entry.url,
                entry.every_s,
                entry.sign,
                path.display()
            );
            Ok(())
        }
        OverlayCommand::FetchRm {
            overlay: overlay_path,
            file,
            json: as_json,
        } => {
            let want = gmind_mission::FetchEntry::normalize_file(&file)?;
            let path = match overlay_path {
                Some(p) => p,
                None => default_overlay_path()?,
            };
            let fetch = edit_overlay_at(&path, |overlay| {
                let before = overlay.fetch.len();
                overlay.fetch.retain(|existing| {
                    gmind_mission::FetchEntry::normalize_file(&existing.file)
                        .map(|n| n != want)
                        .unwrap_or_else(|_| existing.file.trim() != want)
                });
                if overlay.fetch.len() == before {
                    bail!("no [[fetch]] entry for \"{want}\" found in {}", path.display());
                }
                Ok(overlay.fetch.clone())
            })?;
            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "overlay_path": path.display().to_string(),
                        "removed": want,
                        "fetch": fetch,
                    }))?
                );
                return Ok(());
            }
            println!("Removed [[fetch]] \"{want}\" from {}", path.display());
            Ok(())
        }
    }
}

pub(crate) fn parse_hold(spec: &str) -> Result<(String, f64)> {
    let (item, amount) = spec.rsplit_once('=').context("expected ITEM=AMOUNT, such as Pyroxenite=60")?;
    Ok((item.trim().to_owned(), amount.trim().parse().context("the amount is not a number")?))
}

pub(crate) fn cmd_when(log: &Path, when: When, within_s: Option<u64>, tell: Option<&str>) -> Result<()> {
    let came_true = follow_log(log, when, within_s.map(std::time::Duration::from_secs), |news| {
        println!("{}", news.text);
        let as_expected = within_s.is_some() && news.end == Some(true);
        let tell = tell.filter(|_| !as_expected);
        let Some((command, args)) = tell.and_then(|tell| tell.split_once(' ').or(Some((tell, "")))) else {
            return Ok(());
        };
        let status = std::process::Command::new(command)
            .args(args.split_whitespace())
            .arg(&news.text)
            .stdout(std::process::Stdio::null())
            .status()
            .with_context(|| format!("running {command}"))?;
        anyhow::ensure!(status.success(), "{command} ended with {status}");
        Ok(())
    })?;
    if !came_true {
        std::process::exit(1);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn cmd_replay(
    logs: &[PathBuf],
    wire: bool,
    catalog: Option<&Path>,
    overlay: Option<&Path>,
    duel_policy: Option<&Path>,
    self_character_id: Option<u64>,
    src: Option<&str>,
    limit: Option<usize>,
    thermal: bool,
    checkpoint: Option<&Path>,
    full: bool,
    show_stats: bool,
    audit_json: bool,
    ghostd_only: bool,
    out: Option<&Path>,
    zero_diff: bool,
    as_json: bool,
) -> Result<()> {
    if wire {
        let cat_schema = match catalog {
            Some(p) => Some(CatalogSchema::from_file(p)?),
            None => None,
        };
        let ov = match overlay {
            Some(p) => load_overlay_from(p)?,
            None => gmind_mission::LocalOverlay::default(),
        };
        let loaded_policy = match duel_policy {
            Some(p) => Some(Arc::new(gmind_mission::DuelPolicy::load(p)?)),
            None => ov
                .duel_policy_path
                .as_deref()
                .map(|raw| gmind_mission::resolve_overlay_relative(raw, overlay))
                .filter(|p| p.exists())
                .map(|p| gmind_mission::DuelPolicy::load(&p))
                .transpose()?
                .map(Arc::new),
        };
        let when_attacked = ov.when_attacked;
        let cfg = WireReplayConfig {
            catalog: cat_schema,
            overlay: ov,
            self_character_id,
            src_filter: src.map(str::to_owned),
            max_records: limit,
            duel_policy: loaded_policy,
            when_attacked,
        };
        let report = replay_wire_logs(logs, &cfg)?;
        let body = serde_json::to_string_pretty(&report)?;
        if let Some(dest) = out {
            std::fs::write(dest, &body)
                .with_context(|| format!("writing wire replay report {}", dest.display()))?;
        }
        if as_json {
            println!("{body}");
        } else {
            println!(
                "Wire replay: {} file(s), {} lines ({} matched), {} ticks, catalog={} cmds, self_char={:?}",
                report.files_scanned,
                report.lines_read,
                report.records_matched,
                report.ticks_evaluated,
                report.catalog_commands_loaded,
                report.detected_self_character_id,
            );
            println!(
                "Envelope: invalid_json={} envelope_issues={} seq_regressions={}",
                report.invalid_json_lines, report.envelope_issues, report.seq_regressions
            );
            println!(
                "Findings: decoder_anomalies={} emitted_catalog_violations={} behavioral_findings={} recorded_catalog_violations={} rpc_errors={}",
                report.decoder_anomalies.len(),
                report.emitted_catalog_violations.len(),
                report.behavioral_findings.len(),
                report.recorded_catalog_violations.len(),
                report.rpc_errors.len(),
            );
            if !report.escape_ticks_by_contact.is_empty() {
                println!("Escape ticks by contact: {:?}", report.escape_ticks_by_contact);
                println!("Escape commands proposed: {:?}", report.escape_commands_proposed);
            }
            let visits = &report.player_visits;
            if !visits.is_empty() {
                let left = visits.iter().filter(|v| v.leaves).count();
                println!("Visits by other players: {}, the ship leaves in {left}", visits.len());
            }
            for v in visits {
                let start_s = v.start_ts_ms / 1_000;
                let who = Some(v.worst.who()).filter(|who| !who.is_empty());
                let would_lose = v.loss.map(|loss| format!(", would win a fight {:.0}% of the time", 100.0 * loss));
                println!(
                    "  {} {:02}:{:02}:{:02} UTC {:>5.1} min {:>4.0}% {} {}{}{}",
                    v.file,
                    start_s / 3_600 % 24,
                    start_s / 60 % 60,
                    start_s % 60,
                    v.end_ts_ms.abs_diff(v.start_ts_ms) as f64 / 60_000.0,
                    100.0 * v.worst.death_chance,
                    match (v.leaves, v.leap_assumed) {
                        _ if v.stranded => "cannot",
                        (true, false) => "LEAVE ",
                        (true, true) => "LEAVE*",
                        (false, false) => "stay  ",
                        (false, true) => "stay* ",
                    },
                    who.as_deref().unwrap_or("nobody in time"),
                    would_lose.unwrap_or_default(),
                    v.attacked_by.as_ref().map(|by| format!(", attacked by \"{by}\"")).unwrap_or_default(),
                );
                if let Some(aside_m) = v.aside_m {
                    println!("      goes {:.0} km aside, out of everyone's reach", aside_m / 1_000.0);
                }
                if let Some(ref danger) = v.beside_rock {
                    let what = if danger.must_leave() { "leaves its rock out" } else { "goes on cutting its rock" };
                    let who = Some(danger.who()).filter(|who| !who.is_empty());
                    println!(
                        "      {what}: at best {:.0}% with {}",
                        100.0 * danger.death_chance,
                        who.as_deref().unwrap_or("nobody in time"),
                    );
                }
            }
            if visits.iter().any(|v| v.leaves && v.aside_m.is_none()) {
                println!(
                    "  Without a place to go aside to, it leaves the area by cast: it is attacked, its charge is too \
                     low to get out of reach, or the log does not tell where they are"
                );
            }
            if visits.iter().any(|v| v.leap_assumed && !v.stranded) {
                println!(
                    "  (*) the log shows no Leap ready then: a daemon goes by distance, and this is for a ready one"
                );
            }
            if let Some(ref fv) = report.fight_validation {
                println!(
                    "Fight validation: hits={} (laser={}) attackers={:?} first_hit_ts={:?} first_response_latency_ms={:?} verdict={:?} action={:?}",
                    fv.combat_hits_taken,
                    fv.cutting_laser_hits_taken,
                    fv.attackers_seen,
                    fv.first_combat_hit_ts_ms,
                    fv.first_response_latency_ms,
                    fv.final_gate_verdict,
                    fv.final_duel_action,
                );
                if let Some(ref resp) = fv.first_response_action {
                    println!("  First response: {resp}");
                }
                if !fv.actions_proposed.is_empty() {
                    println!("  Actions proposed: {:?}", fv.actions_proposed);
                }
                for pt in &fv.lens_posterior_progression {
                    println!(
                        "  Lens hit #{}: attacker={} dmg={:.0} mode={} base_hit={:?} best={} ({:.0}%, p_upg={:.0}%) gate={:?} verdict={:?}",
                        pt.hit_index,
                        pt.attacker,
                        pt.damage,
                        pt.mode,
                        pt.fitted_base_hit.map(|r| (r * 10.0).round() / 10.0),
                        pt.best_lens,
                        pt.best_prob * 100.0,
                        pt.p_upgraded * 100.0,
                        pt.gate_pass,
                        pt.verdict,
                    );
                }
            }
            for (label, map) in [
                ("Decoder anomalies", &report.decoder_anomalies),
                ("Emitted catalog violations", &report.emitted_catalog_violations),
                ("Behavioral findings", &report.behavioral_findings),
                ("Recorded catalog violations", &report.recorded_catalog_violations),
                ("Recorded RPC errors", &report.rpc_errors),
            ] {
                if !map.is_empty() {
                    println!("\n{label}:");
                    for (k, b) in map {
                        let sample = b
                            .samples
                            .first()
                            .map(|s| format!(" [seq={:?} {}:{} {}]", s.seq, s.file, s.line, s.detail))
                            .unwrap_or_default();
                        println!("  - {k}: count={} (seq {:?}..{:?}){sample}", b.count, b.first_seq, b.last_seq);
                    }
                }
            }
        }
        if zero_diff && report.has_findings() {
            bail!(
                "wire replay failed: {} decoder anomalies, {} emitted catalog violations, {} behavioral findings",
                report.decoder_anomalies.len(),
                report.emitted_catalog_violations.len(),
                report.behavioral_findings.len(),
            );
        }
        return Ok(());
    }
    let use_bundle = checkpoint.is_some() || audit_json || show_stats;
    if use_bundle {
        let bundle = ghost_world::decision_replay::update_replay_checkpoint(
            logs,
            checkpoint,
            None,
            ghostd_only,
            full,
        )?;
        let rendered_json = if audit_json {
            Some(serde_json::to_string_pretty(&bundle)?)
        } else if as_json && thermal {
            Some(serde_json::to_string_pretty(&bundle.thermal)?)
        } else if as_json {
            Some(serde_json::to_string_pretty(&bundle.replay)?)
        } else {
            None
        };
        if let Some(dest) = out {
            let body = rendered_json
                .clone()
                .unwrap_or(serde_json::to_string_pretty(&bundle)?);
            std::fs::write(dest, body)
                .with_context(|| format!("writing replay output {}", dest.display()))?;
        }
        if let Some(body) = rendered_json {
            println!("{body}");
        } else if thermal {
            let r = &bundle.thermal;
            println!(
                "Thermal audit: {} file(s), {} temp records, {} shell records, {} heating samples, {} cooling samples",
                r.files_scanned,
                r.temp_records,
                r.shell_records,
                r.heating_samples,
                r.cooling_samples
            );
        } else {
            let s = &bundle.replay;
            println!(
                "Replay: {} file(s), {} snapshot(s) ({} exact, {} loosening, {} tightening, {} detail_changed, {} parse_errors)",
                s.files_scanned,
                s.total_snapshots,
                s.exact,
                s.loosening,
                s.tightening,
                s.detail_changed,
                s.parse_errors
            );
        }
        if show_stats && !audit_json && !as_json {
            println!(
                "Scan stats: checkpoint={} skipped={} scanned={} bytes={}",
                bundle.stats.used_checkpoint,
                bundle.stats.files_skipped,
                bundle.stats.files_scanned,
                bundle.stats.bytes_ingested
            );
        }
        if zero_diff
            && (bundle.replay.loosening > 0
                || bundle.replay.tightening > 0
                || bundle.replay.detail_changed > 0
                || bundle.replay.parse_errors > 0)
        {
            bail!(
                "zero-diff replay failed: {} loosening, {} tightening, {} detail_changed, {} parse_errors",
                bundle.replay.loosening,
                bundle.replay.tightening,
                bundle.replay.detail_changed,
                bundle.replay.parse_errors
            );
        }
        return Ok(());
    }

    if thermal {
        let cal = ghost_world::safety_filter::SafetyCalibration::default();
        let report = ghost_world::decision_replay::audit_thermal_logs(logs, &cal, ghostd_only)?;
        let body = serde_json::to_string_pretty(&report)?;
        if let Some(dest) = out {
            std::fs::write(dest, &body)
                .with_context(|| format!("writing thermal audit {}", dest.display()))?;
        }
        if as_json {
            println!("{body}");
        } else {
            println!(
                "Thermal audit: {} file(s), {} temp records, {} shell records, {} heating samples, {} cooling samples",
                report.files_scanned,
                report.temp_records,
                report.shell_records,
                report.heating_samples,
                report.cooling_samples
            );
        }
        return Ok(());
    }
    let summary = ghost_world::decision_replay::replay_log_files(logs, None)?;
    let body = serde_json::to_string_pretty(&summary)?;
    if let Some(dest) = out {
        std::fs::write(dest, &body)
            .with_context(|| format!("writing replay summary {}", dest.display()))?;
    }
    if as_json {
        println!("{body}");
    } else {
        println!(
            "Replay: {} file(s), {} snapshot(s) ({} exact, {} loosening, {} tightening, {} detail_changed, {} parse_errors)",
            summary.files_scanned,
            summary.total_snapshots,
            summary.exact,
            summary.loosening,
            summary.tightening,
            summary.detail_changed,
            summary.parse_errors
        );
    }
    if zero_diff
        && (summary.loosening > 0
            || summary.tightening > 0
            || summary.detail_changed > 0
            || summary.parse_errors > 0)
    {
        bail!(
            "zero-diff replay failed: {} loosening, {} tightening, {} detail_changed, {} parse_errors",
            summary.loosening,
            summary.tightening,
            summary.detail_changed,
            summary.parse_errors
        );
    }
    Ok(())
}

pub(crate) fn cmd_atlas(action: AtlasCommand) -> Result<()> {
    match action {
        AtlasCommand::Show {
            atlas: atlas_path,
            system,
            json: as_json,
        } => {
            let path = match atlas_path {
                Some(p) => p,
                None => default_atlas_path()?,
            };
            let atlas = ghost_world::Atlas::load(&path)?;
            if as_json {
                if let Some(sid) = system {
                    println!("{}", serde_json::to_string_pretty(&atlas.system(sid))?);
                } else {
                    println!("{}", serde_json::to_string_pretty(&atlas)?);
                }
                return Ok(());
            }
            println!(
                "Atlas: {} ({} system(s))",
                path.display(),
                atlas.systems.len()
            );
            for (sid, sys) in &atlas.systems {
                if let Some(filter) = system
                    && *sid != filter
                {
                    continue;
                }
                println!(
                    "  System {} \"{}\": {} star(s), {} shade(s) ({} safe), {} kill zone(s), {} hazard zone(s), \
                     {} wreck field(s)",
                    sid,
                    sys.system_name,
                    sys.stars.len(),
                    sys.shades.len(),
                    sys.safe_shades().len(),
                    sys.kill_zones.len(),
                    sys.hazard_zones.len(),
                    sys.wreck_fields.len()
                );
            }
            Ok(())
        }
        AtlasCommand::AddShade {
            atlas: atlas_path,
            system,
            system_name,
            x,
            y,
            z,
            external_k,
            notes,
        } => {
            let path = match atlas_path {
                Some(p) => p,
                None => default_atlas_path()?,
            };
            let mut atlas = ghost_world::Atlas::load(&path)?;
            let sys = atlas.system_mut(system);
            if let Some(name) = system_name {
                sys.system_name = name;
            }
            sys.record_verified_shade(ghost_world::AtlasShade {
                point: [x, y, z],
                occluder_ball_id: String::new(),
                occluder_type_name: "manual".into(),
                external_k,
                verified_ms: now_unix_ms(),
                notes,
            });
            atlas.save(&path)?;
            println!(
                "Saved shade [{x:.0}, {y:.0}, {z:.0}] ({external_k:.1} K) for system {system} to {}",
                path.display()
            );
            Ok(())
        }
        AtlasCommand::AddKillZone {
            atlas: atlas_path,
            system,
            label,
            x,
            y,
            z,
            radius,
        } => {
            let path = match atlas_path {
                Some(p) => p,
                None => default_atlas_path()?,
            };
            let mut atlas = ghost_world::Atlas::load(&path)?;
            atlas
                .system_mut(system)
                .record_kill_zone(ghost_world::AtlasZone {
                    label: label.clone(),
                    position: [x, y, z],
                    radius_m: radius,
                    recorded_ms: now_unix_ms(),
                    notes: String::new(),
                });
            atlas.save(&path)?;
            println!(
                "Saved kill zone \"{label}\" ([{x:.0}, {y:.0}, {z:.0}], r={radius:.0} m) for system {system} to {}",
                path.display()
            );
            Ok(())
        }
        AtlasCommand::AddHazard {
            atlas: atlas_path,
            system,
            label,
            x,
            y,
            z,
            radius,
        } => {
            let path = match atlas_path {
                Some(p) => p,
                None => default_atlas_path()?,
            };
            let mut atlas = ghost_world::Atlas::load(&path)?;
            atlas
                .system_mut(system)
                .record_hazard_zone(ghost_world::AtlasZone {
                    label: label.clone(),
                    position: [x, y, z],
                    radius_m: radius,
                    recorded_ms: now_unix_ms(),
                    notes: String::new(),
                });
            atlas.save(&path)?;
            println!(
                "Saved hazard zone \"{label}\" ([{x:.0}, {y:.0}, {z:.0}], r={radius:.0} m) for system {system} to {}",
                path.display()
            );
            Ok(())
        }
        AtlasCommand::ClearSystem {
            atlas: atlas_path,
            system,
        } => {
            let path = match atlas_path {
                Some(p) => p,
                None => default_atlas_path()?,
            };
            let mut atlas = ghost_world::Atlas::load(&path)?;
            if atlas.systems.remove(&system).is_none() {
                bail!("no entries for system {system} in {}", path.display());
            }
            atlas.save(&path)?;
            println!("Cleared system {system} from {}", path.display());
            Ok(())
        }
    }
}

fn parse_vec3_csv(raw: &str) -> Result<ghost_world::shapes::Vec3> {
    let parts: Vec<f64> = raw
        .split(',')
        .map(|s| s.trim().parse::<f64>())
        .collect::<std::result::Result<Vec<_>, _>>()
        .with_context(|| format!("expected X,Y,Z coordinates, got \"{raw}\""))?;
    if parts.len() != 3 || parts.iter().any(|v| !v.is_finite()) {
        bail!("expected three finite X,Y,Z coordinates, got \"{raw}\"");
    }
    Ok([parts[0], parts[1], parts[2]])
}

fn load_exclude_centers(path: &std::path::Path, system: u64) -> Result<Vec<ghost_world::shapes::Vec3>> {
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let val: serde_json::Value =
        serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
    let mut out = Vec::new();
    let push_pt = |out: &mut Vec<ghost_world::shapes::Vec3>, v: &serde_json::Value| {
        if let Some(arr) = v.as_array()
            && arr.len() == 3
            && let (Some(x), Some(y), Some(z)) = (arr[0].as_f64(), arr[1].as_f64(), arr[2].as_f64())
        {
            out.push([x, y, z]);
        }
    };
    if let Some(arr) = val.as_array() {
        for item in arr {
            push_pt(&mut out, item);
            if let Some(pos) = item.get("position").or_else(|| item.get("point")).or_else(|| item.get("centroid")) {
                push_pt(&mut out, pos);
            }
        }
    } else if let Some(sys) = val.get("systems").and_then(|s| s.get(system.to_string()))
        && let Some(fields) = sys.get("wreck_fields").and_then(|f| f.as_array())
    {
        for field in fields {
            if let Some(places) = field.get("places").and_then(|p| p.as_array()) {
                for p in places {
                    push_pt(&mut out, p);
                }
            }
        }
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn cmd_wreck_round(
    system: u64,
    atlas_path: Option<std::path::PathBuf>,
    table_path: Option<std::path::PathBuf>,
    without: Option<std::path::PathBuf>,
    start: Option<String>,
    return_to: Option<String>,
    avoid_near: Vec<String>,
    room_m3: f64,
    drop: Vec<String>,
    fuel_floor_kg: f64,
    cast_over_m: f64,
    out: Option<std::path::PathBuf>,
    as_json: bool,
) -> Result<()> {
    let atlas_file = match atlas_path {
        Some(p) => p,
        None => default_atlas_path()?,
    };
    let atlas = ghost_world::Atlas::load(&atlas_file)?;
    let table_file = table_path.unwrap_or_else(|| gmind_mission::wreck_table_beside(&atlas_file));
    let mut fields = atlas
        .systems
        .get(&system)
        .map(|s| s.wreck_fields.clone())
        .unwrap_or_default();
    if table_file.exists() {
        let table_atlas = ghost_world::Atlas::load(&table_file)?;
        if let Some(tsys) = table_atlas.systems.get(&system) {
            for tf in &tsys.wreck_fields {
                if !fields.iter().any(|f| tf.places.iter().any(|&p| f.is_at(p))) {
                    fields.push(tf.clone());
                }
            }
        }
    }
    if fields.is_empty() {
        bail!("no known wreck fields for system {system} in {} or {}", atlas_file.display(), table_file.display());
    }
    if let Some(without_path) = without {
        let excluded = load_exclude_centers(&without_path, system)?;
        fields = gmind_mission::filter_wreck_fields(&fields, &excluded, gmind_mission::DEFAULT_AVOID_RADIUS_M);
    }

    let mut avoid_points: Vec<ghost_world::shapes::Vec3> = avoid_near
        .iter()
        .map(|s| parse_vec3_csv(s))
        .collect::<Result<_>>()?;
    let mut sun_positions = Vec::new();
    if let Some(sys) = atlas.systems.get(&system) {
        avoid_points.extend(sys.kill_zones.iter().map(|kz| kz.position));
        sun_positions.extend(sys.stars.iter().copied());
    }

    let start_pos = match start {
        Some(s) => parse_vec3_csv(&s)?,
        None => fields.first().and_then(|f| f.places.first().copied()).unwrap_or([0.0; 3]),
    };
    let return_pt = return_to.as_deref().map(parse_vec3_csv).transpose()?;

    let drop_goods = gmind_mission::DropGoods::try_from(drop)?;
    let opts = gmind_mission::WreckRoundPlanOptions {
        start_pos,
        avoid_points,
        room_m3,
        return_to: return_pt,
        drop: drop_goods,
        cast_over_m,
        fuel_floor_kg,
        sun_positions,
        ..gmind_mission::WreckRoundPlanOptions::default()
    };
    let plan = gmind_mission::plan_wreck_tour(&fields, &opts);
    if plan.steps.is_empty() {
        bail!("no safe wreck fields left for system {system} after applying avoid filters");
    }

    let mission_json = serde_json::to_string_pretty(&plan.steps)?;
    if let Some(out_path) = &out {
        std::fs::write(out_path, format!("{mission_json}\n"))
            .with_context(|| format!("writing {}", out_path.display()))?;
    }
    if as_json {
        println!("{}", serde_json::to_string_pretty(&plan)?);
    } else {
        let total_beacons: usize = plan.stops.iter().map(|s| s.beacon_count).sum();
        println!(
            "Wreck round for system {system}: {} stop(s), {total_beacons} place(s), {} cast hop(s) (~{:.0} kg D-Fuel)",
            plan.stops.len(),
            plan.total_hops,
            plan.estimated_fuel_kg
        );
        for (i, stop) in plan.stops.iter().enumerate() {
            println!(
                "  stop {}: {} place(s) in {} lookout(s), transit {} hop(s), centroid [{:.0}, {:.0}, {:.0}]",
                i + 1,
                stop.beacon_count,
                stop.lookouts.len(),
                stop.transit_hops,
                stop.centroid[0],
                stop.centroid[1],
                stop.centroid[2]
            );
        }
        if let Some(out_path) = &out {
            println!("Wrote mission steps to {}", out_path.display());
        } else {
            println!("{mission_json}");
        }
    }
    Ok(())
}

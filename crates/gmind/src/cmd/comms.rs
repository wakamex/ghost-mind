use crate::*;

#[cfg(feature = "comms")]
pub(crate) fn nostr_to_npub_or_raw(pk: &gmind_comms::PublicKey, fallback: &str) -> String {
    gmind_comms::pubkey_to_npub(pk).unwrap_or_else(|_| fallback.trim().to_owned())
}

#[cfg(feature = "comms")]
fn parse_duration_secs(raw: &str) -> Result<u64> {
    let s = raw.trim().to_ascii_lowercase();
    if let Some(v) = s.strip_suffix('s') {
        return v.parse::<u64>().context("invalid --since seconds");
    }
    if let Some(v) = s.strip_suffix('m') {
        return Ok(v.parse::<u64>().context("invalid --since minutes")? * 60);
    }
    if let Some(v) = s.strip_suffix('h') {
        return Ok(v.parse::<u64>().context("invalid --since hours")? * 3600);
    }
    if let Some(v) = s.strip_suffix('d') {
        return Ok(v.parse::<u64>().context("invalid --since days")? * 86_400);
    }
    s.parse::<u64>()
        .with_context(|| format!("invalid --since duration \"{raw}\" (use e.g. 30m, 2h, 1d, or seconds)"))
}

#[cfg(feature = "comms")]
const RELAYS_NOT_PUBLISHED: &str = "Not published: others write to you by your last published list, and not at all without \
                                    one. Publish this one with `gmind comms relays --publish`.";

/// The comms.toml and the roster.toml that a command works with.
#[cfg(feature = "comms")]
pub(crate) fn comms_files(config: Option<PathBuf>, roster: Option<PathBuf>) -> Result<(PathBuf, PathBuf)> {
    let config = config.map_or_else(gmind_comms::default_comms_config_path, Ok)?;
    Ok((config, roster.map_or_else(default_roster_path, Ok)?))
}

#[cfg(feature = "comms")]
fn tell_not_synced(not_synced: &BTreeMap<impl std::fmt::Display, String>, tribe_not_told: Option<&str>) {
    for (relay, why) in not_synced {
        println!("{relay} did not tell all it has ({why}). The next sync asks it for the rest.");
    }
    if let Some(why) = tribe_not_told {
        println!("Whether somebody new is in the tribe is open ({why}). The next sync tries again.");
    }
}

/// Says when we soon drop out of the tribe for the others, or have already.
#[cfg(feature = "comms")]
fn tell_to_sign_again(config: &Path, roster: &Path) -> Result<()> {
    if let Some(why) = gmind_comms::joined(config, roster)?.and_then(|joined| joined.sign_again) {
        eprintln!("Sign again with `gmind comms join` to stay in the tribe: {why}.");
    }
    Ok(())
}

/// The game client with this character or process, and the name and the number of the character in it.
#[cfg(feature = "comms")]
pub(crate) fn character_in_game(character: Option<&str>, pid: Option<u64>) -> Result<(Instance, String, u64)> {
    let list = instances()?;
    let inst = select_instance(&list, character, pid)?;
    let (Some(name), Some(number)) = (&inst.character_name, inst.character_id) else {
        bail!("no character is in session in that game client; log into yours first");
    };
    Ok((inst.clone(), name.clone(), number))
}

/// Has the wallet of this character in the game sign a text. The game asks the player first.
#[cfg(feature = "comms")]
pub(crate) async fn sign_text(inst: &Instance, name: &str, text: &str) -> Result<gmind_comms::Proof> {
    sign_text_inner(inst, name, text, false).await
}

#[cfg(feature = "comms")]
async fn sign_text_inner(inst: &Instance, name: &str, text: &str, to_stderr: bool) -> Result<gmind_comms::Proof> {
    let say = |line: &str| {
        if to_stderr {
            eprintln!("{line}");
        } else {
            println!("{line}");
        }
    };
    say(&format!("The wallet of {name} signs this text:\n\n{text}\n"));
    say("The game has no permission for signing a text alone. So its prompt lets the program \"gmind-join\" use \
         your wallet for everything: spend, trade and sign transactions. gmind signs this one text with it and \
         then forgets its key to it. Allow it only now that you have run this yourself, since any program could \
         ask under this name.");
    say("Accept the pairing prompt inside EVE Frontier (it expires in 60 seconds).");
    let mut client = Client::connect(inst).await?;
    let record = client.pair("gmind-join", name, &["wallet"]).await.context("pairing failed")?;
    client.login_record(&record);
    let answer = client.call("sign_dapp_message", json!({"message": text})).await;
    say("The game lists \"gmind-join\" with this permission until you revoke it (Settings, GHOST PROTOCOL). What \
         the wallet has signed holds without it.");
    let answer = answer.context("the wallet has not signed. While a daemon flies the ship, the game takes this from no \
                                 other program, so stop the daemon for a moment")?;
    serde_json::from_value(answer).context("the game has answered without a signature")
}

/// A text that is signed already, from a file with the answer of `sign_dapp_message` (`-` for stdin).
#[cfg(feature = "comms")]
pub(crate) fn read_signed(file: &Path) -> Result<gmind_comms::Proof> {
    let raw = if file == Path::new("-") {
        std::io::read_to_string(std::io::stdin()).context("reading the signed text from stdin")?
    } else {
        std::fs::read_to_string(file).with_context(|| format!("reading {}", file.display()))?
    };
    serde_json::from_str(&raw).context("this is no answer of sign_dapp_message")
}

/// All that there is to know about a mission that somebody has sent, for whoever answers it.
#[cfg(feature = "comms")]
fn explain_offer(offer: &gmind_comms::Offer, overlay: &LocalOverlay, officers: &TribeRoster) -> Result<String> {
    let mut lines = vec![explain_mission(&offer.mission, overlay)?];
    lines.extend(signature_state(&offer.untrusted_text, officers).map(|state| format!("Signature: {state}")));
    let report = lint_mission(&offer.mission, LintOptions { strict: true });
    lines.extend(findings(&report).map(|finding| printable(&finding)));
    lines.push(format!("Strict lint: {} error(s), {} warning(s)", report.error_count(), report.warning_count()));
    Ok(lines.join("\n"))
}

/// How a message to several people did not go to our room, for the end of a line about it.
#[cfg(feature = "comms")]
fn other_room(missing: &[String], strangers: &[String]) -> String {
    let missing = (!missing.is_empty()).then(|| format!("not to {}", missing.join(", ")));
    let strangers = (!strangers.is_empty()).then(|| format!("also to {}, not in your room", strangers.join(", ")));
    let parts: Vec<String> = missing.into_iter().chain(strangers).collect();
    if parts.is_empty() { String::new() } else { printable(&format!(" [{}]", parts.join("; "))) }
}

#[cfg(feature = "comms")]
fn span(s: u64) -> String {
    format!("{} h {} min", s / 3_600, s % 3_600 / 60)
}

#[cfg(feature = "comms")]
pub(crate) async fn cmd_comms(action: CommsCommand) -> Result<()> {
    match action {
        CommsCommand::Init {
            config,
            name,
            relays,
            kind,
            publish_relays,
            force_new_key,
            json: as_json,
        } => {
            let cfg_path = match config {
                Some(p) => p,
                None => gmind_comms::default_comms_config_path()?,
            };
            let peer_kind = parse_peer_kind(&kind)?;
            let rep = gmind_comms::init_comms(
                &cfg_path,
                name,
                relays,
                peer_kind,
                publish_relays,
                force_new_key,
            )
            .await?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&rep)?);
                return Ok(());
            }
            println!("Comms config: {}", rep.config_path.display());
            println!("Sealed key:   {}", rep.key_path.display());
            println!("npub:         {}", rep.npub);
            println!("Relays:       {}", rep.relays.join(", "));
            if rep.published_relay_list {
                println!("Published NIP-17 kind 10050 DM inbox relay list.");
            } else {
                println!("{RELAYS_NOT_PUBLISHED}");
            }
            println!("\nShare this [[peers]] snippet for tribe roster.toml:");
            println!("{}", rep.roster_peer_snippet);
            Ok(())
        }
        CommsCommand::Relays {
            config,
            add,
            remove,
            publish,
            check,
            auto,
            no_auto,
            audit,
            roster,
            json: as_json,
        } => {
            if audit {
                if !add.is_empty() || !remove.is_empty() || publish || auto || no_auto {
                    bail!("--audit is read-only and cannot be combined with --add, --remove, --publish, --auto, or --no-auto");
                }
                let (cfg_path, roster_path) = comms_files(config, roster)?;
                let report = gmind_comms::audit_roster_relays(&cfg_path, &roster_path).await?;
                if as_json {
                    println!("{}", serde_json::to_string_pretty(&report)?);
                    return Ok(());
                }
                println!("Relay audit (policy: {}):", report.policy_source);
                println!("  Recommended: {}", if report.recommended.is_empty() { "none".into() } else { report.recommended.join(", ") });
                if !report.overlap.is_empty() {
                    println!("  Overlap:     {}", report.overlap.join(", "));
                }
                println!(
                    "  Summary:     {}/{} peers healthy (missing: {}, too few: {}, lossy-only: {}, no shared policy: {})",
                    report.summary.ok_peers,
                    report.summary.total_peers,
                    report.summary.missing_list_peers,
                    report.summary.too_few_peers,
                    report.summary.lossy_only_peers,
                    report.summary.no_shared_policy_peers,
                );
                for peer in &report.peers {
                    let status = if peer.ok { "ok".to_owned() } else { format!("WARN [{}]", peer.issues.join(", ")) };
                    println!(
                        "  - {} ({}): {} (healthy: {}, lossy: {}, shared: {})",
                        peer.alias,
                        peer.npub,
                        status,
                        peer.healthy_relays.len(),
                        peer.lossy_relays.len(),
                        peer.shared_with_policy.len()
                    );
                }
                return Ok(());
            }
            let cfg_path = match config {
                Some(p) => p,
                None => gmind_comms::default_comms_config_path()?,
            };
            let auto_opt = if auto {
                Some(true)
            } else if no_auto {
                Some(false)
            } else {
                None
            };
            let run_check = check || auto;
            let (mut relays, mut published, auto_active) =
                gmind_comms::update_relays(&cfg_path, &add, &remove, publish && !run_check, auto_opt).await?;
            let maintenance = if run_check {
                let rep = gmind_comms::maintain_relays(&cfg_path, true, false).await?;
                relays = rep.relays.clone();
                published |= rep.published_relay_list;
                if publish && !published {
                    let (final_relays, did_publish, _) =
                        gmind_comms::update_relays(&cfg_path, &[], &remove, true, auto_opt).await?;
                    relays = final_relays;
                    published = did_publish;
                }
                Some(rep)
            } else {
                None
            };
            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "config_path": cfg_path.display().to_string(),
                        "relays": relays,
                        "auto_relays": auto_active,
                        "published_relay_list": published,
                        "maintenance": maintenance,
                    }))?
                );
                return Ok(());
            }
            println!("Relays ({}):", cfg_path.display());
            for r in &relays {
                println!("  - {r}");
            }
            println!("Auto-relays:  {}", if auto_active { "on" } else { "off (manual)" });
            if let Some(ref rep) = maintenance {
                for probe in &rep.probes {
                    if probe.ok {
                        let ms = probe.latency_ms.map_or(String::new(), |m| format!(" ({m} ms)"));
                        println!("  check {}{ms}: ok", probe.url);
                    } else {
                        let mut tags = Vec::new();
                        if probe.rate_limited {
                            tags.push("rate_limited");
                        }
                        if probe.banned {
                            tags.push("banned");
                        }
                        if probe.payment_required {
                            tags.push("payment_required");
                        }
                        let tag_str = if tags.is_empty() {
                            String::new()
                        } else {
                            format!(" [{}]", tags.join(","))
                        };
                        let why = probe.error.as_deref().unwrap_or("failed");
                        println!("  check {}{tag_str}: FAIL ({why})", probe.url);
                    }
                }
                if rep.changed {
                    println!(
                        "Updated relays (added: {}, removed: {}).",
                        if rep.added.is_empty() { "none".into() } else { rep.added.join(", ") },
                        if rep.removed.is_empty() { "none".into() } else { rep.removed.join(", ") },
                    );
                }
                if let Some(ref note) = rep.note {
                    println!("{note}");
                }
            }
            if published {
                println!("Published NIP-17 kind 10050 DM inbox relay list.");
            } else if maintenance.is_none() || !add.is_empty() || !remove.is_empty() {
                println!("{RELAYS_NOT_PUBLISHED}");
            }
            Ok(())
        }
        CommsCommand::Profile {
            config,
            name,
            json: as_json,
        } => {
            let cfg_path = match config {
                Some(p) => p,
                None => gmind_comms::default_comms_config_path()?,
            };
            let rep = gmind_comms::publish_profile(&cfg_path, &name).await?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&rep)?);
                return Ok(());
            }
            println!("Published kind 0 profile \"{}\" for {} (event {}).", rep.name, rep.npub, rep.event_id);
            println!("  {}", rep.delivery);
            Ok(())
        }
        CommsCommand::Send {
            config,
            roster,
            to,
            tribe,
            again,
            thread,
            subject,
            file,
            message,
            json: as_json,
        } => {
            let (cfg_path, roster_path) = comms_files(config, roster)?;
            tell_to_sign_again(&cfg_path, &roster_path)?;
            let print = |sent: &gmind_comms::SendReport| {
                println!("Sent rumor {}", sent.rumor_id);
                sent.deliveries.iter().for_each(|delivery| println!("  {delivery}"));
            };
            if again {
                let sent = gmind_comms::send_again(&cfg_path, &roster_path).await?;
                if as_json {
                    println!("{}", serde_json::to_string_pretty(&sent)?);
                } else if sent.is_empty() {
                    println!("Nobody has missed a message of yours in the last day.");
                } else {
                    sent.iter().for_each(print);
                }
                return Ok(());
            }
            let body = if let Some(src_path) = file {
                if src_path == Path::new("-") {
                    let mut buf = String::new();
                    std::io::stdin()
                        .read_to_string(&mut buf)
                        .context("reading message body from stdin")?;
                    buf
                } else {
                    std::fs::read_to_string(&src_path)
                        .with_context(|| format!("reading message file {}", src_path.display()))?
                }
            } else if let Some(msg) = message {
                msg
            } else {
                bail!("provide a MESSAGE argument or --file PATH (use `-` for stdin)");
            };
            let rep = gmind_comms::send_message(
                &cfg_path,
                &roster_path,
                to.as_deref(),
                tribe,
                &body,
                thread.as_deref(),
                subject.as_deref(),
            )
            .await?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&rep)?);
                return Ok(());
            }
            print(&rep);
            Ok(())
        }
        CommsCommand::Inbox {
            config,
            roster,
            sync,
            unread,
            since,
            from,
            limit,
            json: as_json,
        } => {
            let (cfg_path, roster_path) = comms_files(config, roster)?;
            tell_to_sign_again(&cfg_path, &roster_path)?;
            let since_secs = match since {
                Some(ref raw) => Some(parse_duration_secs(raw)?),
                None => None,
            };
            let rep = gmind_comms::read_inbox(
                &cfg_path,
                &roster_path,
                &gmind_comms::InboxQueryOptions {
                    sync_first: sync,
                    unread_only: unread,
                    since_secs,
                    from_alias: from,
                    limit,
                },
            )
            .await?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&rep)?);
                return Ok(());
            }
            println!(
                "Inbox: {} message(s) (synced {}, total {})",
                rep.returned, rep.synced_new, rep.total_lines
            );
            tell_not_synced(&rep.not_synced, rep.tribe_not_told.as_deref());
            for rec in &rep.records {
                let dir = match rec.direction {
                    gmind_comms::MessageDirection::In => "IN ",
                    gmind_comms::MessageDirection::Out => "OUT",
                };
                let subj = rec
                    .subject
                    .as_deref()
                    .map(|s| format!(" [subject: {}]", printable(s)))
                    .unwrap_or_default();
                println!(
                    "[{dir}] {} ({}) rumor={}{subj}{}:",
                    rec.alias,
                    rec.sender_kind.as_str(),
                    &rec.rumor_id[..rec.rumor_id.len().min(12)],
                    other_room(&rec.missing, &rec.strangers)
                );
                for line in rec.untrusted_body.lines() {
                    println!("    {}", printable(line));
                }
            }
            Ok(())
        }
        CommsCommand::Join { keys, tell, character, pid, print, signed, config, roster, json: as_json } => {
            let (cfg_path, roster_path) = comms_files(config, roster)?;
            if let Some(number) = print {
                let claim_text = gmind_comms::new_claim(&cfg_path, number, keys)?.to_string();
                if as_json {
                    println!("{}", serde_json::to_string_pretty(&json!({"claim": claim_text}))?);
                } else {
                    println!("{claim_text}");
                }
                return Ok(());
            }
            let before = gmind_comms::joined(&cfg_path, &roster_path)?.filter(|before| {
                let is_asked_for = |name: &String| name.eq_ignore_ascii_case(&before.name);
                before.sign_again.is_none() && character.as_ref().is_none_or(is_asked_for)
            });
            let still_does = match &before {
                Some(before) => before.claims_just(&gmind_comms::new_claim(&cfg_path, before.character, keys.clone())?),
                None => false,
            };
            let mut claim_path: Option<PathBuf> = None;
            let proof = match signed {
                Some(file) => {
                    if file != Path::new("-") {
                        claim_path = Some(file.clone());
                    }
                    Some(read_signed(&file)?)
                }
                None if still_does => None,
                None => {
                    let (inst, name, number) = character_in_game(character.as_deref(), pid)?;
                    let text = gmind_comms::new_claim(&cfg_path, number, keys)?.to_string();
                    let proof = sign_text_inner(&inst, &name, &text, as_json).await?;
                    let kept = gmind_comms::keep_proof(&cfg_path, &proof)?;
                    if !as_json {
                        println!("Signed. {} holds the claim. A gmind on another machine whose key it names joins with this \
                                  file, by `gmind comms join --signed FILE`.\n", kept.display());
                    }
                    claim_path = Some(kept);
                    Some(proof)
                }
            };
            let joined = gmind_comms::join(&cfg_path, &roster_path, proof, &tell).await?;
            if claim_path.is_none()
                && let Ok(cfg) = gmind_comms::CommsConfig::load(&cfg_path)
            {
                let default_claim = cfg.inbox_path.with_file_name("signed-claim.json");
                if default_claim.is_file() {
                    claim_path = Some(default_claim);
                }
            }
            if as_json {
                let mut out = serde_json::to_value(&joined)?;
                out["character_id"] = json!(joined.character);
                out["tribe_id"] = json!(joined.tribe);
                out["claim_path"] = json!(claim_path.as_ref().map(|p| p.display().to_string()));
                println!("{}", serde_json::to_string_pretty(&out)?);
                return Ok(());
            }
            println!(
                "You are {} of tribe {} until {} (UTC), and know {} other(s) who have joined.",
                printable(&joined.name), joined.tribe, joined.until, joined.others
            );
            if joined.others == 0 && tell.is_empty() {
                println!("Whoever joins next has to name you, or you them, by `gmind comms join --tell NPUB`. You are:");
                println!("{}", joined.npub);
            }
            Ok(())
        }
        CommsCommand::Leave { config } => {
            let (cfg_path, _) = comms_files(config, None)?;
            gmind_comms::leave(&cfg_path)?;
            println!("Your messages go by your roster alone again. The others count you in until your claim ends.");
            Ok(())
        }
        CommsCommand::Room { config, roster, json: as_json } => {
            let (cfg_path, roster_path) = comms_files(config, roster)?;
            tell_to_sign_again(&cfg_path, &roster_path)?;
            let room = gmind_comms::our_room(&cfg_path, &roster_path)?;
            let joined = gmind_comms::joined(&cfg_path, &roster_path)?;
            if as_json {
                let mut told = serde_json::to_value(&room)?;
                told["joined"] = serde_json::to_value(&joined)?;
                println!("{}", serde_json::to_string_pretty(&told)?);
                return Ok(());
            }
            let (count, now_s) = (room.members.len(), gmind_comms::now_unix_secs());
            println!("Room {}: {count} people. Whoever has the same people in theirs has the same code.", room.code);
            if let Some(gmind_comms::Joined { name, tribe, until, .. }) = &joined {
                println!("You have joined as {} of tribe {tribe}, until {until} (UTC).", printable(name));
            }
            for member in &room.members {
                let who = member.kind.map_or("you", |kind| kind.as_str());
                let wrote = match member.wrote_at {
                    Some(at) => format!("last wrote to several {} ago", span(now_s.saturating_sub(at))),
                    None => "has written nothing to several".into(),
                };
                let other = other_room(&member.missing, &member.strangers);
                println!("  {} ({who}) {wrote}{other}", printable(&member.alias));
            }
            let (we, known): (Vec<_>, Vec<_>) = room.outside.iter().partition(|member| member.kind.is_none());
            if !we.is_empty() {
                println!("You are not in it yourself. Say with --to who gets a message of yours.");
            }
            if !known.is_empty() {
                let names: Vec<String> = known.iter().map(|member| printable(&member.alias)).collect();
                println!("Known, but not in the room: {}", names.join(", "));
            }
            Ok(())
        }
        CommsCommand::Missions { config, roster, sync, json: as_json } => {
            let (cfg_path, roster_path) = comms_files(config, roster)?;
            let (mut not_synced, mut tribe_not_told) = (BTreeMap::new(), None);
            if sync {
                let synced = gmind_comms::sync_inbox(&cfg_path, &roster_path).await?;
                (not_synced, tribe_not_told) = (synced.not_synced, synced.tribe_not_told);
            }
            let offers = gmind_comms::waiting_offers(&cfg_path, &roster_path)?;
            let (overlay, officers) = (load_default_overlay()?, load_roster_from(&roster_path).unwrap_or_default());
            let explain = |offer| explain_offer(offer, &overlay, &officers);
            if as_json {
                let mut waiting = Vec::new();
                for offer in &offers {
                    let mut told = serde_json::to_value(offer)?;
                    told["explanation"] = explain(offer)?.into();
                    waiting.push(told);
                }
                let told = json!({"waiting": waiting, "not_synced": not_synced, "tribe_not_told": tribe_not_told});
                println!("{}", serde_json::to_string_pretty(&told)?);
                return Ok(());
            }
            tell_not_synced(&not_synced, tribe_not_told.as_deref());
            println!("{} mission(s) wait for your answer.", offers.len());
            let now_s = gmind_comms::now_unix_secs();
            for offer in &offers {
                let (age, left) = (now_s.saturating_sub(offer.written_at), offer.lapses_at.saturating_sub(now_s));
                println!("\n{}", offer.id);
                let kind = offer.sender_kind.as_str();
                println!("  from {} ({kind}), {} old, lapses in {}", offer.from, span(age), span(left));
                explain(offer)?.lines().for_each(|line| println!("  {line}"));
            }
            if !offers.is_empty() {
                println!("\nAnswer with `gmind comms accept ID` or `gmind comms decline ID`. Neither flies it.");
            }
            Ok(())
        }
        CommsCommand::Accept { id, config, roster, json: as_json } => {
            let (cfg_path, roster_path) = comms_files(config, roster)?;
            let path = gmind_comms::accept_offer(&cfg_path, &roster_path, &id, &default_missions_dir()?)?;
            let name = path.file_stem().unwrap_or_default().to_string_lossy().into_owned();
            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "id": id,
                        "saved_path": path.display().to_string(),
                        "mission_name": name,
                    }))?
                );
                return Ok(());
            }
            println!("Saved as {}. Nothing flies it yet.", path.display());
            println!("Preview: gmind plan received/{name}");
            println!("Fly:     gmind run received/{name}, or gmind stack add STACK received/{name} --id {name}");
            Ok(())
        }
        CommsCommand::Decline { id, config, roster, json: as_json } => {
            let (cfg_path, roster_path) = comms_files(config, roster)?;
            gmind_comms::decline_offer(&cfg_path, &roster_path, &id)?;
            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "id": id,
                        "declined": true,
                    }))?
                );
                return Ok(());
            }
            println!("Declined. Its sender is not told.");
            Ok(())
        }
        CommsCommand::Share { name, days, hours, fly, also, config, roster, json: as_json } => {
            let (cfg_path, roster_path) = comms_files(config, roster)?;
            if let Some(name) = name {
                let duration_s = match (hours, days) {
                    (Some(h), _) => h.saturating_mul(3_600),
                    (None, Some(d)) => d.saturating_mul(86_400),
                    (None, None) => 30 * 86_400,
                };
                gmind_comms::share_ship_for(&cfg_path, &roster_path, &name, duration_s, fly.then_some(also))?;
            }
            let viewers = gmind_comms::ship_viewers(&cfg_path, &roster_path)?;
            if as_json {
                let rows = viewers_json(&viewers)?;
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "config_path": cfg_path.display().to_string(),
                        "viewers": rows,
                    }))?
                );
                return Ok(());
            }
            if viewers.is_empty() {
                println!("You show your ship to nobody.");
                return Ok(());
            }
            for viewer in &viewers {
                let flies = if viewer.fly.is_some() { " and flies" } else { "" };
                let also: Vec<&str> = viewer.fly.iter().flatten().map(|right| right.as_str()).collect();
                let also = if also.is_empty() { String::new() } else { format!(", and may also: {}", also.join(", ")) };
                println!("{} sees{flies} your ship until {} (UTC){also}.", viewer.alias, viewer.until_utc());
            }
            println!("They do while `gmind daemon run --log FILE` runs. End it with `gmind comms unshare NAME`.");
            Ok(())
        }
        CommsCommand::Fly {
            name,
            mission,
            step,
            stop,
            wait,
            next,
            wait_timeout_s,
            config,
            roster,
            json: as_json,
        } => {
            let (cfg_path, roster_path) = comms_files(config, roster)?;
            let wait_dur = wait.then(|| Duration::from_secs(wait_timeout_s.max(1)));
            if !as_json {
                eprintln!("The answer comes with the next report of the ship, within a minute.");
            }
            let (answer, outcome) = if let Some(raw_step) = step {
                let step_text = if raw_step.trim() == "-" {
                    std::io::read_to_string(std::io::stdin()).context("reading step JSON from stdin")?
                } else {
                    raw_step
                };
                gmind_comms::order_step(&cfg_path, &roster_path, &name, &step_text, wait_dur).await?
            } else {
                let order = match mission {
                    Some(path) => {
                        let text = std::fs::read_to_string(&path)
                            .with_context(|| format!("reading mission file {}", path.display()))?;
                        if next {
                            gmind_comms::Order::FlyNext(text)
                        } else {
                            gmind_comms::Order::Fly(text)
                        }
                    }
                    None => gmind_comms::Order::Stop(stop.flatten()),
                };
                gmind_comms::order_ship_waiting(&cfg_path, &roster_path, &name, order, wait_dur).await?
            };
            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "ship": name,
                        "answer": answer,
                        "outcome": outcome,
                    }))?
                );
                if answer.refused.is_some() {
                    bail!("{answer}");
                }
                if let Some(ref res) = outcome
                    && !res.completed
                {
                    bail!("{}", res.error.as_deref().unwrap_or("remote step failed"));
                }
                return Ok(());
            }
            if answer.refused.is_some() {
                bail!("{answer}");
            }
            println!("{name}'s ship: {answer}");
            if let Some(res) = outcome {
                if res.completed {
                    println!("{name}'s ship completed \"{}\".", res.goal_id);
                } else {
                    bail!(
                        "{name}'s ship failed \"{}\": {}",
                        res.goal_id,
                        res.error.as_deref().unwrap_or("failed")
                    );
                }
            }
            Ok(())
        }
        CommsCommand::Shields { to, file, watch, config, roster } => {
            let (cfg_path, roster_path) = comms_files(config, roster)?;
            match file {
                None => gmind_comms::stream_shields_stdin(&cfg_path, &roster_path, &to).await,
                Some(path) if path == Path::new("-") => {
                    gmind_comms::stream_shields_stdin(&cfg_path, &roster_path, &to).await
                }
                Some(path) if watch => {
                    gmind_comms::watch_shields_file(&cfg_path, &roster_path, &to, &path).await
                }
                Some(path) => {
                    let text = std::fs::read_to_string(&path)
                        .with_context(|| format!("reading shield readings file {}", path.display()))?;
                    gmind_comms::send_shields(&cfg_path, &roster_path, &to, text.trim()).await
                }
            }
        }
        CommsCommand::SignHttp {
            method,
            url,
            payload_sha256,
            config,
            json: as_json,
        } => {
            let trimmed_url = url.trim();
            anyhow::ensure!(
                trimmed_url.starts_with("https://") || trimmed_url.starts_with("http://"),
                "sign-http --url must start with https:// or http://"
            );
            let cfg_path = match config {
                Some(path) => path,
                None => gmind_comms::default_comms_config_path()?,
            };
            let cfg = gmind_comms::CommsConfig::load(&cfg_path)?;
            let keys = gmind_comms::load_nostr_keys(&cfg.key_path)?;
            let method_upper = method.trim().to_ascii_uppercase();
            let norm_payload = payload_sha256
                .as_deref()
                .map(gmind_comms::validate_payload_sha256)
                .transpose()?;
            let authorization = gmind_comms::nip98_auth_header_with_payload(
                &keys,
                trimmed_url,
                &method_upper,
                norm_payload.as_deref(),
            )?;
            if as_json {
                let pubkey = keys.public_key();
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "authorization": authorization,
                        "pubkey": pubkey.to_hex(),
                        "npub": gmind_comms::pubkey_to_npub(&pubkey)?,
                        "method": method_upper,
                        "url": trimmed_url,
                        "payload_sha256": norm_payload,
                    }))?
                );
            } else {
                println!("{authorization}");
            }
            Ok(())
        }
        CommsCommand::Unshare { name, config, roster, json: as_json } => {
            let (cfg_path, roster_path) = comms_files(config, roster)?;
            gmind_comms::unshare_ship(&cfg_path, &roster_path, &name)?;
            if as_json {
                let viewers = gmind_comms::ship_viewers(&cfg_path, &roster_path)?;
                let rows = viewers_json(&viewers)?;
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "unshared": name,
                        "config_path": cfg_path.display().to_string(),
                        "viewers": rows,
                    }))?
                );
                return Ok(());
            }
            println!("{name} no longer sees your ship, and does not fly it.");
            Ok(())
        }
        CommsCommand::Watch {
            config,
            roster,
            out,
            hook,
            hook_timeout_s,
            wake_on_backfill,
        } => {
            let (cfg_path, roster_path) = comms_files(config, roster)?;
            gmind_comms::watch_inbox(gmind_comms::WatchOptions {
                roster_path,
                config_path: cfg_path,
                inbox_override: out,
                hook_cmd: hook,
                hook_timeout: std::time::Duration::from_secs(hook_timeout_s.max(1)),
                wake_on_backfill,
                max_duration: None,
            })
            .await
        }
    }
}

fn viewers_json(viewers: &[gmind_comms::Viewer]) -> Result<Vec<Value>> {
    let mut rows = Vec::with_capacity(viewers.len());
    for viewer in viewers {
        let rights: Vec<&str> = viewer
            .fly
            .iter()
            .flatten()
            .map(|right| right.as_str())
            .collect();
        rows.push(json!({
            "alias": viewer.alias,
            "npub": viewer.npub()?,
            "until_s": viewer.until_s,
            "until_utc": viewer.until_utc(),
            "fly": viewer.fly.is_some(),
            "rights": rights,
        }));
    }
    Ok(rows)
}

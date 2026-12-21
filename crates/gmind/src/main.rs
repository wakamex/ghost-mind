//! CLI toolkit for playing EVE Frontier through Ghost Protocol.

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use gmind_client::{
    Client, DEFAULT_SCOPES, Endpoint, Instance, InstanceStatus, app_root, default_token_dir,
    instances, load_token, registry_dir, save_token, scan_registry, select_instance,
};
use gmind_mission::{
    ExecutionPlan, LintOptions, OfficerKeypair, RunOptions, STEP_DOCS, SafetyLimits, SafetyVerdict,
    Severity, StackFile, StackFileEntry, StackedMission, StackedPlan, StepLane, apply_plan,
    apply_stack_plan, build_plan, build_stack_plan, default_roster_path, evaluate_preflight,
    explain_mission, explain_stack, format_mission_text, lint_mission, load_default_overlay,
    load_default_roster, load_roster_from, load_stack_file, load_stacked_missions_from_file,
    mission_json_schema, mission_sha256, parse_cli_mission_spec, parse_mission_doc_file,
    read_safety_snapshot, run_mission, save_stack_file, split_signed_mission_text,
    verify_signed_mission_text,
};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Parser)]
#[command(
    name = "gmind",
    version,
    about = "Cross-platform Rust toolkit for EVE Frontier Ghost Protocol"
)]
struct Cli {
    /// Program name used when pairing and loading tokens.
    #[arg(long, default_value = "gmind", global = true)]
    program: String,

    /// Character name to target when multiple game clients are running.
    #[arg(long, global = true)]
    character: Option<String>,

    /// Process ID to target when multiple game clients are running.
    #[arg(long, global = true)]
    pid: Option<u64>,

    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// List running EVE Frontier clients found in the Ghost Protocol registry.
    Instances {
        /// Include stale or dead registry entries with the reason each was skipped.
        #[arg(long)]
        all: bool,
        /// Output raw JSON instead of a human-readable summary.
        #[arg(long)]
        json: bool,
    },

    /// Diagnose Ghost Protocol registry, socket/pipe connectivity, handshake, and token setup.
    Doctor {
        /// Output structured JSON diagnostics.
        #[arg(long)]
        json: bool,
    },

    /// Pair this program with a running EVE Frontier client and save the token privately.
    Pair {
        /// Comma-separated scopes to request (default: observe,nav,cargo,ship).
        #[arg(long)]
        scopes: Option<String>,
    },

    /// Show read-only ship state, temperature, shell status, vitals, threats, and fitted modules.
    Status {
        /// Output JSON instead of a human-readable summary.
        #[arg(long)]
        json: bool,
    },

    /// Stream live Ghost Protocol events from the running game client.
    Events {
        /// Comma-separated event names to subscribe to (omit for all allowed events).
        #[arg(long)]
        filter: Option<String>,
        /// Stop after receiving this many events (0 for unlimited).
        #[arg(long, default_value_t = 0)]
        limit: usize,
        /// Print compact raw JSON lines (one event per line).
        #[arg(long)]
        json: bool,
    },

    /// List supported typed mission step kinds and their fields.
    Steps {
        /// Show only steps currently executed by `gmind run`.
        #[arg(long)]
        executable_only: bool,
        /// Emit a JSON Schema (Draft 2020-12) for mission files.
        #[arg(long)]
        schema: bool,
        /// Output JSON instead of a human-readable table.
        #[arg(long)]
        json: bool,
    },

    /// List available Ghost Protocol commands from the running client's catalog.
    Catalog {
        /// Optional substring filter on command name or scope.
        #[arg(long)]
        filter: Option<String>,
        /// Output raw catalog JSON.
        #[arg(long)]
        json: bool,
    },

    /// Run one Ghost Protocol catalog command.
    Call {
        /// Catalog command name, such as get_temperature or list_nearby.
        command: String,
        /// Optional JSON object of arguments (defaults to {}).
        #[arg(default_value = "{}")]
        arguments: String,
        /// Claim a writer lease before calling and release it afterward (needed for mutating calls).
        #[arg(long)]
        claim: bool,
    },

    /// Parse and lint a mission file (.gmind plain text or .json) offline.
    Lint {
        /// Path to the mission file (.gmind or .json).
        mission: PathBuf,
        /// Parameter bindings as KEY=VALUE (repeatable).
        #[arg(long = "param", value_name = "KEY=VALUE")]
        params: Vec<String>,
        /// Promote portability warnings (hardcoded IDs, raw call, risk overrides) to errors.
        #[arg(long)]
        strict: bool,
        /// Output diagnostics as JSON.
        #[arg(long)]
        json: bool,
    },

    /// Normalize and format a mission file into canonical ASCII plain-text `.gmind` format.
    Fmt {
        /// Path to the mission file (.gmind or .json).
        mission: PathBuf,
    },

    /// Print the canonical SHA-256 hash of a mission file.
    Hash {
        /// Path to the mission file (.gmind or .json).
        mission: PathBuf,
        /// Parameter bindings as KEY=VALUE (repeatable).
        #[arg(long = "param", value_name = "KEY=VALUE")]
        params: Vec<String>,
    },

    /// Print a plain-English explanation and permission summary of a mission offline.
    Explain {
        /// Path to the mission file (.gmind or .json).
        mission: PathBuf,
        /// Parameter bindings as KEY=VALUE (repeatable).
        #[arg(long = "param", value_name = "KEY=VALUE")]
        params: Vec<String>,
    },

    /// Generate a post-quantum hybrid officer keypair (ML-DSA-44 + Ed25519) for mission signing.
    Keygen {
        /// Officer handle to record in the key file and roster TOML snippet.
        #[arg(long, default_value = "officer")]
        name: String,
        /// Officer role label for the printed roster TOML snippet (for example fc or logistics).
        #[arg(long, default_value = "officer")]
        role: String,
        /// Path to write the private key JSON (created with mode 0600 on Unix).
        #[arg(long)]
        out: PathBuf,
    },

    /// Sign a plain-text .gmind mission file offline with an mldsa44-ed25519 officer keypair.
    Sign {
        /// Path to the mission file (.gmind).
        mission: PathBuf,
        /// Path to the officer private key JSON created by `gmind keygen`.
        #[arg(long)]
        key: PathBuf,
        /// Optional signer label override for the signature block.
        #[arg(long)]
        signer: Option<String>,
        /// Write the signed mission text to this file (omit to write to stdout).
        #[arg(long)]
        out: Option<PathBuf>,
    },

    /// Verify a signed mission file (or `-` for stdin/chat paste) offline against a tribe roster.
    Verify {
        /// Path to the signed mission file (.gmind or .txt), or `-` to read from stdin.
        mission: PathBuf,
        /// Path to the local tribe roster TOML (defaults to GMIND_ROSTER or config roster.toml).
        #[arg(long)]
        roster: Option<PathBuf>,
        /// Output verification result as JSON.
        #[arg(long)]
        json: bool,
    },

    /// Resolve a mission read-only against live space and local overlay, saving a hashed plan.
    Plan {
        /// Path to the mission file (.gmind or .json).
        mission: PathBuf,
        /// Parameter bindings as KEY=VALUE (repeatable).
        #[arg(long = "param", value_name = "KEY=VALUE")]
        params: Vec<String>,
        /// Write the concrete hashed plan JSON to this file for `gmind apply`.
        #[arg(long)]
        out: Option<PathBuf>,
        /// Output the plan JSON to stdout.
        #[arg(long)]
        json: bool,
    },

    /// Execute a saved plan file produced by `gmind plan` after checking hash and state drift.
    Apply {
        /// Path to the saved plan JSON file from `gmind plan --out`.
        plan: PathBuf,
        /// Stop in place on in-flight safety aborts instead of executing ghost-world shade escape.
        #[arg(long)]
        stop_only: bool,
        /// Output the run report as JSON.
        #[arg(long)]
        json: bool,
    },

    /// Stack multiple prioritized missions (P1 beats P2; P0 safety always first) so background
    /// crafts/recharges interleave with foreground travel and harvest steps.
    Stack {
        #[command(subcommand)]
        action: StackCommand,
    },

    /// Lint, preflight-check, and fly (or dry-run) a mission file (.gmind or .json).
    Run {
        /// Path to the mission file (.gmind or .json).
        mission: PathBuf,
        /// Parameter bindings as KEY=VALUE (repeatable).
        #[arg(long = "param", value_name = "KEY=VALUE")]
        params: Vec<String>,
        /// Resolve targets and run safety preflight without claiming a lease or moving the ship.
        #[arg(long)]
        dry_run: bool,
        /// Allow untyped `{"do": "call", ...}` steps in the mission.
        #[arg(long)]
        allow_raw_call: bool,
        /// Stop in place on in-flight safety aborts instead of executing ghost-world shade escape.
        #[arg(long)]
        stop_only: bool,
        /// Output the run report as JSON.
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand)]
enum StackCommand {
    /// Preview the merged priority schedule and resource conflicts offline.
    Explain {
        /// Optional TOML stack manifest file (stack.toml).
        #[arg(long)]
        file: Option<PathBuf>,
        /// Repeatable inline mission specs as PRIORITY:PATH (for example 1:missions/nearest-asteroid-shade.gmind).
        #[arg(long = "mission", value_name = "PRIORITY:PATH")]
        missions: Vec<String>,
    },

    /// Resolve a stacked schedule read-only against live space and local overlay, saving a hashed plan.
    Plan {
        /// Optional TOML stack manifest file (stack.toml).
        #[arg(long)]
        file: Option<PathBuf>,
        /// Repeatable inline mission specs as PRIORITY:PATH.
        #[arg(long = "mission", value_name = "PRIORITY:PATH")]
        missions: Vec<String>,
        /// Write the concrete hashed stacked plan JSON to this file for `gmind stack apply`.
        #[arg(long)]
        out: Option<PathBuf>,
        /// Output the stacked plan JSON to stdout.
        #[arg(long)]
        json: bool,
    },

    /// Execute a saved stacked plan file after checking hash, local overlay, and ship drift.
    Apply {
        /// Path to the saved stacked plan JSON file from `gmind stack plan --out`.
        plan: PathBuf,
        /// Stop in place on in-flight safety aborts instead of executing ghost-world shade escape.
        #[arg(long)]
        stop_only: bool,
        /// Output the run report as JSON.
        #[arg(long)]
        json: bool,
    },

    /// Add (or update) a prioritized mission entry inside a TOML stack manifest file.
    Add {
        /// Path to the stack manifest file (created if missing).
        file: PathBuf,
        /// Explicit priority (1 is highest; 0 is reserved for safety).
        #[arg(long)]
        priority: u32,
        /// Optional short mission identifier (defaults to file stem).
        #[arg(long)]
        id: Option<String>,
        /// Parameter bindings as KEY=VALUE (repeatable).
        #[arg(long = "param", value_name = "KEY=VALUE")]
        params: Vec<String>,
        /// Path to the mission file to add to the stack.
        mission: PathBuf,
    },

    /// Remove a mission by id from a TOML stack manifest file.
    Remove {
        /// Path to the stack manifest file.
        file: PathBuf,
        /// Mission identifier to remove.
        id: String,
    },
}

#[tokio::main]
async fn main() {
    if let Err(err) = run().await {
        eprintln!("error: {err:#}");
        std::process::exit(1);
    }
}

async fn run() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Instances { all, json: as_json } => cmd_instances(all, as_json),
        Command::Doctor { json: as_json } => {
            cmd_doctor(&cli.program, cli.character.as_deref(), cli.pid, as_json).await
        }
        Command::Pair { scopes } => {
            cmd_pair(&cli.program, cli.character.as_deref(), cli.pid, scopes.as_deref()).await
        }
        Command::Status { json: as_json } => {
            cmd_status(&cli.program, cli.character.as_deref(), cli.pid, as_json).await
        }
        Command::Events {
            filter,
            limit,
            json: as_json,
        } => {
            cmd_events(
                &cli.program,
                cli.character.as_deref(),
                cli.pid,
                filter.as_deref(),
                limit,
                as_json,
            )
            .await
        }
        Command::Steps {
            executable_only,
            schema,
            json: as_json,
        } => cmd_steps(executable_only, schema, as_json),
        Command::Catalog {
            filter,
            json: as_json,
        } => {
            cmd_catalog(
                &cli.program,
                cli.character.as_deref(),
                cli.pid,
                filter.as_deref(),
                as_json,
            )
            .await
        }
        Command::Call {
            command,
            arguments,
            claim,
        } => {
            cmd_call(
                &cli.program,
                cli.character.as_deref(),
                cli.pid,
                &command,
                &arguments,
                claim,
            )
            .await
        }
        Command::Lint {
            mission,
            params,
            strict,
            json: as_json,
        } => cmd_lint(&mission, &params, strict, as_json),
        Command::Fmt { mission } => cmd_fmt(&mission),
        Command::Hash { mission, params } => cmd_hash(&mission, &params),
        Command::Explain { mission, params } => cmd_explain(&mission, &params),
        Command::Keygen { name, role, out } => cmd_keygen(&name, &role, &out),
        Command::Sign {
            mission,
            key,
            signer,
            out,
        } => cmd_sign(&mission, &key, signer, out.as_deref()),
        Command::Verify {
            mission,
            roster,
            json: as_json,
        } => cmd_verify(&mission, roster.as_deref(), as_json),
        Command::Plan {
            mission,
            params,
            out,
            json: as_json,
        } => {
            cmd_plan(
                &cli.program,
                cli.character.as_deref(),
                cli.pid,
                &mission,
                &params,
                out.as_deref(),
                as_json,
            )
            .await
        }
        Command::Apply {
            plan,
            stop_only,
            json: as_json,
        } => {
            cmd_apply(
                &cli.program,
                cli.character.as_deref(),
                cli.pid,
                &plan,
                stop_only,
                as_json,
            )
            .await
        }
        Command::Stack { action } => {
            cmd_stack(&cli.program, cli.character.as_deref(), cli.pid, action).await
        }
        Command::Run {
            mission,
            params,
            dry_run,
            allow_raw_call,
            stop_only,
            json: as_json,
        } => {
            cmd_run(
                &cli.program,
                cli.character.as_deref(),
                cli.pid,
                &mission,
                &params,
                dry_run,
                allow_raw_call,
                stop_only,
                as_json,
            )
            .await
        }
    }
}

fn cmd_instances(show_all: bool, as_json: bool) -> Result<()> {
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

async fn cmd_doctor(
    program: &str,
    character: Option<&str>,
    pid: Option<u64>,
    as_json: bool,
) -> Result<()> {
    let mut checks: Vec<Value> = Vec::new();
    let mut record_check = |name: &str, status: &str, detail: String| {
        if !as_json {
            println!("[{status:<4}] {name}: {detail}");
        }
        checks.push(json!({"check": name, "status": status, "detail": detail}));
    };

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
                            Ok(temp) => record_check(
                                "auth_read",
                                "PASS",
                                format!(
                                    "authenticated get_temperature ok (external {:.1} K)",
                                    temp["external"].as_f64().unwrap_or(0.0)
                                ),
                            ),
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
        println!("{}", serde_json::to_string_pretty(&json!({"checks": checks}))?);
    }
    Ok(())
}

async fn cmd_events(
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

fn cmd_steps(executable_only: bool, schema: bool, as_json: bool) -> Result<()> {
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
    Ok(())
}

async fn cmd_pair(
    program: &str,
    character: Option<&str>,
    pid: Option<u64>,
    scopes_arg: Option<&str>,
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

    println!(
        "Requesting pairing for program \"{program}\" on character \"{target_character}\" with scopes [{}]...",
        scope_refs.join(", ")
    );
    println!("Accept the pairing prompt inside EVE Frontier (it expires in 60 seconds).");

    let mut client = Client::connect(inst).await?;
    let record = client
        .pair(program, &target_character, &scope_refs)
        .await
        .context("pairing failed")?;
    let saved_path = save_token(&record)?;

    println!(
        "Paired \"{}\" with character \"{}\" (scopes: {}).",
        record.program,
        record.character,
        record.scopes.join(", ")
    );
    println!("Token saved privately to {}", saved_path.display());
    Ok(())
}

async fn connect_authenticated(
    program: &str,
    character: Option<&str>,
    pid: Option<u64>,
) -> Result<(Instance, Client)> {
    let list = instances()?;
    let inst = select_instance(&list, character, pid)?.clone();
    let want_char = character.or(inst.character_name.as_deref());
    let record = load_token(program, want_char)?;
    let mut client = Client::connect(&inst).await?;
    client.login_record(&record);
    Ok((inst, client))
}

async fn cmd_status(
    program: &str,
    character: Option<&str>,
    pid: Option<u64>,
    as_json: bool,
) -> Result<()> {
    let (inst, mut client) = connect_authenticated(program, character, pid).await?;
    let limits = SafetyLimits::default();
    let snap = read_safety_snapshot(&mut client, &limits).await?;
    let modules = client
        .call("list_modules", json!({}))
        .await
        .unwrap_or_else(|_| json!({"modules": []}));
    let verdict = evaluate_preflight(&snap, &limits);

    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "character": inst.character_name,
                "snapshot": snap,
                "preflight_safe": verdict.is_safe(),
                "preflight_reasons": verdict.reasons(),
                "modules": modules["modules"],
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
        "Vitals: hull {:.0} (damage {:.0}), capacitor {:.1}/{:.1} MJ, fuel {:.1}",
        snap.hull_hp, snap.hull_damage, snap.capacitor, snap.capacitor_capacity, snap.fuel
    );
    println!(
        "Threats: {} player(s) within {:.0} km, {} aggressor(s)",
        snap.nearby_players.len(),
        limits.player_clearance_m / 1000.0,
        snap.aggressors.len()
    );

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

    match verdict {
        SafetyVerdict::Safe => println!("Preflight: SAFE"),
        SafetyVerdict::Refuse(reasons) => {
            println!("Preflight: REFUSED ({})", reasons.join("; "));
        }
    }
    Ok(())
}

async fn cmd_catalog(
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

async fn cmd_call(
    program: &str,
    character: Option<&str>,
    pid: Option<u64>,
    command: &str,
    arguments_raw: &str,
    claim: bool,
) -> Result<()> {
    let arguments: Value =
        serde_json::from_str(arguments_raw).context("parsing command arguments as JSON")?;
    let (_inst, mut client) = connect_authenticated(program, character, pid).await?;
    if claim {
        client.claim("gmind-cli", 60).await?;
    }
    let outcome = client.call(command, arguments).await;
    if claim {
        let _ = client.release().await;
    }
    let result = outcome?;
    println!("{}", serde_json::to_string_pretty(&result)?);
    Ok(())
}

fn parse_cli_params(raw: &[String]) -> Result<BTreeMap<String, String>> {
    let mut map = BTreeMap::new();
    for item in raw {
        let (k, v) = item
            .split_once('=')
            .with_context(|| format!("invalid --param \"{item}\"; expected KEY=VALUE"))?;
        map.insert(k.trim().to_owned(), v.trim().to_owned());
    }
    Ok(map)
}

fn cmd_lint(path: &Path, params_raw: &[String], strict: bool, as_json: bool) -> Result<()> {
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
        for diag in &report.diagnostics {
            let sev = match diag.severity {
                Severity::Error => "ERROR",
                Severity::Warning => "WARN",
            };
            let loc = diag
                .step
                .map(|i| format!("step {i}"))
                .unwrap_or_else(|| "mission".into());
            println!("{sev} [{loc}] {}: {}", diag.code, diag.message);
        }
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

fn cmd_fmt(path: &Path) -> Result<()> {
    let mission = parse_mission_doc_file(path, &BTreeMap::new())?;
    print!("{}", format_mission_text(&mission)?);
    Ok(())
}

fn cmd_hash(path: &Path, params_raw: &[String]) -> Result<()> {
    let params = parse_cli_params(params_raw)?;
    let mission = parse_mission_doc_file(path, &params)?;
    println!("{}  {}", mission_sha256(&mission)?, path.display());
    Ok(())
}

fn cmd_explain(path: &Path, params_raw: &[String]) -> Result<()> {
    let params = parse_cli_params(params_raw)?;
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("reading mission file {}", path.display()))?;
    let mission = parse_mission_doc_file(path, &params)?;
    let overlay = load_default_overlay()?;
    println!("{}", explain_mission(&mission, &overlay.routine_scopes)?);
    if let Ok((_, Some(sig))) = split_signed_mission_text(&raw) {
        let roster = load_default_roster().unwrap_or_default();
        match verify_signed_mission_text(&raw, &roster) {
            Ok(v) => println!(
                "Signature: VERIFIED ({}, officer \"{}\" [{}], kid {})",
                v.alg, v.officer_name, v.officer_role, v.kid
            ),
            Err(err) => println!(
                "Signature: PRESENT BUT UNVERIFIED ({}, kid {}, reason: {err:#})",
                sig.alg, sig.kid
            ),
        }
    }
    Ok(())
}

fn cmd_keygen(name: &str, role: &str, out: &Path) -> Result<()> {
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

fn cmd_sign(
    mission_path: &Path,
    key_path: &Path,
    signer: Option<String>,
    out_path: Option<&Path>,
) -> Result<()> {
    let raw = std::fs::read_to_string(mission_path)
        .with_context(|| format!("reading mission file {}", mission_path.display()))?;
    let mission = parse_mission_doc_file(mission_path, &BTreeMap::new())?;
    let lint = lint_mission(&mission, LintOptions { strict: true });
    if lint.has_errors() {
        for d in &lint.diagnostics {
            if d.severity == Severity::Error {
                eprintln!("lint error ({}): {}", d.code, d.message);
            }
        }
        bail!(
            "refusing to sign mission that failed strict lint ({} error(s))",
            lint.error_count()
        );
    }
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

fn cmd_verify(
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
        std::fs::read_to_string(mission_path)
            .with_context(|| format!("reading signed mission {}", mission_path.display()))?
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
async fn cmd_plan(
    program: &str,
    character: Option<&str>,
    pid: Option<u64>,
    path: &Path,
    params_raw: &[String],
    out_path: Option<&Path>,
    as_json: bool,
) -> Result<()> {
    let params = parse_cli_params(params_raw)?;
    let mission = parse_mission_doc_file(path, &params)?;
    let lint = lint_mission(&mission, LintOptions { strict: true });
    if lint.has_errors() {
        for d in &lint.diagnostics {
            if d.severity == Severity::Error {
                eprintln!("lint error ({}): {}", d.code, d.message);
            }
        }
        bail!("mission failed strict lint with {} error(s)", lint.error_count());
    }
    let overlay = load_default_overlay()?;
    let (_inst, mut client) = connect_authenticated(program, character, pid).await?;
    let plan = build_plan(&mut client, &mission, &overlay, &RunOptions::default()).await?;

    if let Some(dest) = out_path {
        std::fs::write(dest, serde_json::to_string_pretty(&plan)?)
            .with_context(|| format!("writing plan file {}", dest.display()))?;
    }

    if as_json {
        println!("{}", serde_json::to_string_pretty(&plan)?);
        return Ok(());
    }

    println!(
        "PLAN OK: {} (plan sha256 {})",
        plan.mission_name.as_deref().unwrap_or("<unnamed>"),
        &plan.plan_sha256[..12]
    );
    println!("  Allowed scopes: {}", plan.allowed_scopes.join(", "));
    println!("  Allowed actions: {}", plan.allowed_actions.join(", "));
    for step in &plan.steps {
        println!("  [{}] {} -> {}", step.index, step.original_kind, step.detail);
    }
    if let Some(dest) = out_path {
        println!("Saved plan to {}. Run `gmind apply {}` to execute.", dest.display(), dest.display());
    }
    Ok(())
}

async fn cmd_apply(
    program: &str,
    character: Option<&str>,
    pid: Option<u64>,
    plan_path: &Path,
    stop_only: bool,
    as_json: bool,
) -> Result<()> {
    let raw = std::fs::read_to_string(plan_path)
        .with_context(|| format!("reading plan file {}", plan_path.display()))?;
    let plan: ExecutionPlan = serde_json::from_str(&raw)
        .with_context(|| format!("parsing plan file {}", plan_path.display()))?;
    let overlay = load_default_overlay()?;
    let (_inst, mut client) = connect_authenticated(program, character, pid).await?;
    client
        .claim("gmind-cli", 120)
        .await
        .context("claiming Ghost Protocol writer lease")?;

    let opts = RunOptions {
        auto_escape: !stop_only,
        ..RunOptions::default()
    };
    let result = apply_plan(&mut client, &plan, &overlay, &opts).await;
    let _ = client.release().await;

    let report = result?;
    if as_json {
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }
    println!("APPLIED: {}", plan_path.display());
    for step in &report.steps {
        println!("  [{}] {} -> {} {}", step.index, step.step, step.status, step.detail);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn cmd_run(
    program: &str,
    character: Option<&str>,
    pid: Option<u64>,
    path: &Path,
    params_raw: &[String],
    dry_run: bool,
    allow_raw_call: bool,
    stop_only: bool,
    as_json: bool,
) -> Result<()> {
    let params = parse_cli_params(params_raw)?;
    let mission = parse_mission_doc_file(path, &params)?;
    let lint = lint_mission(&mission, LintOptions { strict: false });
    if lint.has_errors() {
        for d in &lint.diagnostics {
            if d.severity == Severity::Error {
                eprintln!("lint error ({}): {}", d.code, d.message);
            }
        }
        bail!("mission failed lint with {} error(s)", lint.error_count());
    }
    let overlay = load_default_overlay()?;

    let (_inst, mut client) = connect_authenticated(program, character, pid)
        .await
        .with_context(|| {
            format!(
                "connecting to game client (token dir: {})",
                default_token_dir()
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|_| "<unknown>".into())
            )
        })?;

    if !dry_run {
        client
            .claim("gmind-cli", 120)
            .await
            .context("claiming Ghost Protocol writer lease")?;
    }

    let options = RunOptions {
        dry_run,
        allow_raw_call,
        auto_escape: !stop_only,
        avoid_zones: overlay.avoid_zones.clone(),
        limits: overlay.tighten_limits(SafetyLimits::default()),
        ..RunOptions::default()
    };
    let result = run_mission(&mut client, &lint.steps, &options).await;

    if !dry_run {
        let _ = client.release().await;
    }

    let report = result?;
    if as_json {
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }

    let mode = if report.dry_run { "DRY RUN" } else { "COMPLETED" };
    println!("{mode}: {}", path.display());
    for step in &report.steps {
        println!("  [{}] {} -> {} {}", step.index, step.step, step.status, step.detail);
    }
    Ok(())
}

fn load_stack_inputs(
    file: Option<&Path>,
    inline_specs: &[String],
) -> Result<Vec<StackedMission>> {
    let mut missions = Vec::new();
    if let Some(f) = file {
        missions.extend(load_stacked_missions_from_file(f)?);
    }
    let empty = BTreeMap::new();
    for spec in inline_specs {
        missions.push(parse_cli_mission_spec(spec, &empty)?);
    }
    if missions.is_empty() {
        bail!("provide at least one mission via --file stack.toml or --mission PRIORITY:PATH");
    }
    Ok(missions)
}

async fn cmd_stack(
    program: &str,
    character: Option<&str>,
    pid: Option<u64>,
    action: StackCommand,
) -> Result<()> {
    match action {
        StackCommand::Explain { file, missions } => {
            let loaded = load_stack_inputs(file.as_deref(), &missions)?;
            let overlay = load_default_overlay()?;
            print!("{}", explain_stack(&loaded, &overlay.routine_scopes)?);
            Ok(())
        }
        StackCommand::Plan {
            file,
            missions,
            out,
            json: as_json,
        } => {
            let loaded = load_stack_inputs(file.as_deref(), &missions)?;
            let overlay = load_default_overlay()?;
            let (_inst, mut client) = connect_authenticated(program, character, pid).await?;
            let plan = build_stack_plan(&mut client, &loaded, &overlay, &RunOptions::default()).await?;

            if let Some(ref dest) = out {
                std::fs::write(dest, serde_json::to_string_pretty(&plan)?)
                    .with_context(|| format!("writing stacked plan {}", dest.display()))?;
            }
            if as_json {
                println!("{}", serde_json::to_string_pretty(&plan)?);
                return Ok(());
            }
            println!(
                "STACK PLAN OK: {} mission(s), {} merged op(s) (plan sha256 {})",
                plan.missions.len(),
                plan.steps.len(),
                &plan.plan_sha256[..12]
            );
            for m in &plan.missions {
                println!("  P{} \"{}\" ({} step(s))", m.priority, m.id, m.step_count);
            }
            if !plan.conflicts.is_empty() {
                println!("Conflicts resolved by priority:");
                for c in &plan.conflicts {
                    println!("  - {}", c.resolution);
                }
            }
            println!("Merged order:");
            for step in &plan.steps {
                let lane = match step.lane {
                    StepLane::Foreground => "fg",
                    StepLane::Background => "bg",
                };
                println!(
                    "  [{}] P{} {} ({lane}) {} -> {}",
                    step.index,
                    step.priority,
                    step.mission_id,
                    step.action.label(),
                    step.detail
                );
            }
            if let Some(dest) = out {
                println!(
                    "Saved stacked plan to {}. Run `gmind stack apply {}` to execute.",
                    dest.display(),
                    dest.display()
                );
            }
            Ok(())
        }
        StackCommand::Apply {
            plan: plan_path,
            stop_only,
            json: as_json,
        } => {
            let raw = std::fs::read_to_string(&plan_path)
                .with_context(|| format!("reading stacked plan {}", plan_path.display()))?;
            let plan: StackedPlan = serde_json::from_str(&raw)
                .with_context(|| format!("parsing stacked plan {}", plan_path.display()))?;
            let overlay = load_default_overlay()?;
            let (_inst, mut client) = connect_authenticated(program, character, pid).await?;
            client
                .claim("gmind-cli", 120)
                .await
                .context("claiming Ghost Protocol writer lease")?;

            let opts = RunOptions {
                auto_escape: !stop_only,
                ..RunOptions::default()
            };
            let result = apply_stack_plan(&mut client, &plan, &overlay, &opts).await;
            let _ = client.release().await;

            let report = result?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&report)?);
                return Ok(());
            }
            println!("STACK APPLIED: {}", plan_path.display());
            for step in &report.steps {
                println!("  [{}] {} -> {} {}", step.index, step.step, step.status, step.detail);
            }
            Ok(())
        }
        StackCommand::Add {
            file,
            priority,
            id,
            params,
            mission,
        } => {
            if priority == 0 {
                bail!("priority 0 is reserved for safety; use 1 or higher");
            }
            let parsed_params = parse_cli_params(&params)?;
            let loaded = parse_mission_doc_file(&mission, &parsed_params)?;
            let entry_id = id
                .or(loaded.name)
                .or_else(|| {
                    mission
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .map(str::to_owned)
                })
                .unwrap_or_else(|| format!("mission-p{priority}"));
            let mut stack = if file.exists() {
                load_stack_file(&file)?
            } else {
                StackFile::default()
            };
            stack.missions.retain(|m| m.id != entry_id);
            stack.missions.push(StackFileEntry {
                id: entry_id.clone(),
                priority,
                path: mission.display().to_string(),
                params: parsed_params,
            });
            stack.missions.sort_by_key(|m| m.priority);
            save_stack_file(&file, &stack)?;
            println!(
                "Added P{priority} \"{entry_id}\" ({}) to {}",
                mission.display(),
                file.display()
            );
            Ok(())
        }
        StackCommand::Remove { file, id } => {
            let mut stack = load_stack_file(&file)?;
            let before = stack.missions.len();
            stack.missions.retain(|m| m.id != id);
            if stack.missions.len() == before {
                bail!("no mission with id \"{id}\" found in {}", file.display());
            }
            save_stack_file(&file, &stack)?;
            println!("Removed \"{id}\" from {}", file.display());
            Ok(())
        }
    }
}

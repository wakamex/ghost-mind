//! CLI toolkit for playing EVE Frontier through Ghost Protocol.

#[global_allocator]
static ALLOC: monty_alloc::LimitedAllocator = monty_alloc::LimitedAllocator;

mod connections;
#[cfg(feature = "comms")]
mod public;
mod render;
mod update;
mod cmd;
use cmd::*;

use crate::connections::{Connections, DeadMan};
use crate::update::{UpdateChannel, run_update};
use anyhow::{Context, Result, bail, ensure};
use clap::{Args, Parser, Subcommand};
use gmind_client::{
    CatalogSchema, Client, DEFAULT_SCOPES, Endpoint, Instance, InstanceStatus, app_root,
    default_token_dir, goes_beside_flight, instances, lease_file, load_token, registry_dir, save_token, scan_registry,
    select_instance,
};
use gmind_mission::sightings::Sightings;
#[cfg(feature = "comms")]
use gmind_mission::{LocalOverlay, printable};
use gmind_mission::when::{Condition, When, follow_log};
use gmind_mission::{
    ArbiterState, AutoUpdateFetcher, AvoidZone, DAEMON_CONTROLLER_ID, DEFAULT_AUTO_UPDATE_INTERVAL_S,
    DEFAULT_CLIENT_EXIT_AFTER_S, DEFAULT_CLIENT_EXIT_COOLDOWN_S, DEFAULT_DEADMAN_TIMEOUT_S,
    DaemonConfig, EventSignals, ExecutionPlan, LintOptions, LintReport, LogSink, LoggingClient,
    MIN_AUTO_UPDATE_INTERVAL_S, Mission, NearbyShipSummary, NewMission, OfficerKeypair, PeerEntry,
    PeerKind, PluginHook, ReconnectState, RunOptions, RunReport, STEP_DOCS, SafetyLimits,
    SafetyVerdict, SavedWork, Severity, ShadowConfig, ShieldFeed, StackedMission, StackedState,
    SwapOptions, TribeRoster, WaypointDetourHook, add_to_stack, apply_plan, auto_update_path,
    build_officer_entry, build_plan, check_daemon_health, clear_control_file, default_atlas_path,
    default_daemon_dir, default_missions_dir, default_overlay_path, default_roster_path,
    diff_missions, diff_plans, edit_overlay_at, evaluate_preflight, execute_daemon_swap, explain_mission,
    explain_stack, format_mission_diff, format_plan_diff, ghost_world,
    import_pack, lint_mission, list_pack_missions, load_auto_update, load_default_atlas,
    load_default_overlay, load_default_roster, load_overlay_from, load_roster_from,
    load_stack_file, load_stacked_missions_from_file, lock_overlay_file, lock_stack_file, mission_json_schema,
    mission_sha256, parse_mission_doc_file, parse_mission_doc_str, parse_officer_snippet,
    probe_live_wire_schema, read_daemon_status, read_safety_snapshot, replay_wire_logs,
    resolve_mission_path, run_arbiter_daemon_session, run_missions, run_shadow_session,
    save_auto_update, save_roster_to, spawn_detached_command,
    split_signed_mission_text, starter_overlay_toml, stop_requested, take_off_stack,
    verify_signed_mission_text, vet, WireReplayConfig, wreck_table_beside, write_hand_back_request,
    write_park_request, write_stop_request,
};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

#[derive(Parser)]
#[command(
    name = "gmind",
    version = gmind_mission::BUILD_VERSION,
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

/// The missions that a command is about.
#[derive(Args)]
struct MissionArgs {
    /// Mission files (.json), the most urgent first, or one stack.toml that lists them.
    #[arg(required = true, value_name = "FILE")]
    files: Vec<PathBuf>,
}

impl MissionArgs {
    /// Reads the missions, and says which stack file they stand in, if they do.
    fn load(&self) -> Result<(Vec<StackedMission>, Option<&Path>)> {
        let is_stack = |file: &&PathBuf| file.extension().is_some_and(|ending| ending == "toml");
        if let Some(stack) = self.files.iter().find(is_stack) {
            ensure!(self.files.len() == 1, "{} lists its missions itself, so give no other file", stack.display());
            return Ok((load_stacked_missions_from_file(stack)?, Some(stack)));
        }
        let empty = BTreeMap::new();
        let load = |(file, priority): (&PathBuf, u32)| {
            StackedMission::from_file(&resolve_cli_mission(file)?, &empty, priority)
        };
        Ok((self.files.iter().zip(1..).map(load).collect::<Result<_>>()?, None))
    }
}

/// What was typed after a command that v0.4.0 still had. One release says what does its work now, and the next can drop
/// it.
#[derive(Args)]
struct Gone {
    #[arg(trailing_var_arg = true, allow_hyphen_values = true, value_name = "ARGUMENTS")]
    _typed: Vec<String>,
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
        /// Run a strictly read-only patch-day wire-schema probe across key telemetry endpoints.
        #[arg(long = "probe-live")]
        probe_live: bool,
        /// Output structured JSON diagnostics.
        #[arg(long)]
        json: bool,
    },

    /// Pair this program with a running EVE Frontier client and save the token privately.
    Pair {
        /// Comma-separated scopes to request (default: observe,nav,cargo,ship).
        #[arg(long)]
        scopes: Option<String>,
        /// Output JSON.
        #[arg(long)]
        json: bool,
    },

    /// Show read-only ship state, temperature, shell status, vitals, threats, and fitted modules.
    Status {
        /// Optional `ghost.shields.v1` JSON file of external target shield readings (defaults to overlay setting or sibling `shields.json`).
        #[arg(long)]
        shields: Option<PathBuf>,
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
        #[arg(long, alias = "count", default_value_t = 0)]
        limit: usize,
        /// Print compact raw JSON lines (one event per line).
        #[arg(long)]
        json: bool,
    },

    /// List supported typed mission step kinds and their fields.
    ///
    /// Scripts report progress with progress({"engines": 3}) (a dict of name -> number).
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

    /// Run one Ghost Protocol catalog command, or stay connected and serve JSON-line RPC calls with `--serve`.
    Call {
        /// Catalog command name, such as get_temperature or list_nearby (omit when using --serve).
        command: Option<String>,
        /// Optional JSON object of arguments (defaults to {}; pass "-" to read JSON from stdin, e.g. on PowerShell).
        #[arg(default_value = "{}")]
        arguments: String,
        /// Claim the writer lease for this call (or session under --serve) and release it afterward, so that no other
        /// program acts meanwhile. While nobody holds it, a call that acts works without it too, and a flight ordered
        /// under it ends with it.
        #[arg(long)]
        claim: bool,
        /// Stay connected and serve one JSON-line request per line on stdin (`{"command":"...","args":{},"id":...}`),
        /// writing one compact JSON reply per line on stdout until EOF.
        #[arg(long)]
        serve: bool,
    },

    /// Read-only dry-run query against a local `--hook` detour planner using the live ship and nearby structures.
    Detour {
        /// Destination 3D point as "x,y,z" or JSON "[x,y,z]".
        #[arg(long, value_name = "POINT", allow_hyphen_values = true)]
        to: String,
        /// Optional origin 3D point as "x,y,z" or JSON "[x,y,z]" (defaults to the live ship position).
        #[arg(long, value_name = "POINT", allow_hyphen_values = true)]
        from: Option<String>,
        /// External detour hook command line (same contract as `daemon run --detour-hook`).
        #[arg(long, value_name = "CMD")]
        hook: String,
        /// Maximum triangles requested per large structure in `get_collision_shapes` (default 100).
        #[arg(long, default_value_t = 100)]
        max_triangles: u64,
        /// Timeout in milliseconds for the detour hook query (default 60000 ms for interior planning).
        #[arg(long, default_value_t = 60_000)]
        timeout_ms: u64,
    },

    /// Have a game that has stopped drawing its world draw it for a while, as for a picture, also while the daemon flies.
    Render {
        /// Stop drawing again after so many seconds at the latest.
        #[arg(long, value_name = "SECONDS", default_value_t = 300)]
        max_s: u64,
        /// A program to run meanwhile, such as one that takes the picture. The game stops drawing as soon as it ends.
        #[arg(last = true)]
        command: Vec<String>,
    },

    /// Parse and lint a mission (.json) or syntax-check a Python script (.py) offline.
    Lint {
        /// Path to the mission file (.json) or Python script (.py).
        mission: PathBuf,
        /// Promote portability warnings (hardcoded IDs, raw call, risk overrides) to errors.
        #[arg(long)]
        strict: bool,
        /// Output diagnostics as JSON.
        #[arg(long)]
        json: bool,
    },

    /// Print the canonical SHA-256 hash of a mission file.
    Hash {
        /// Path to the mission file (.json).
        mission: PathBuf,
    },

    /// Tell in plain English what missions do and which permissions they need, without the game.
    Explain(MissionArgs),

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

    /// Compare two mission files offline (highlighting added scopes, actions, and steps).
    Diff {
        /// Path to the previous mission file (.json).
        old_mission: PathBuf,
        /// Path to the updated mission file (.json).
        new_mission: PathBuf,
        /// Output diff as JSON.
        #[arg(long)]
        json: bool,
    },

    /// Manage the local tribe officer and comms peer roster (roster.toml).
    Roster {
        #[command(subcommand)]
        action: RosterCommand,
    },

    /// Zero-signup NIP-17/44/59 Nostr inter-agent and player comms bridge (works headless).
    #[cfg(feature = "comms")]
    Comms {
        #[command(subcommand)]
        action: CommsCommand,
    },

    /// Talk with the agents of all tribes in a room that everybody can read.
    // It stays out of the help until the room opens, see `RELAYS` in gmind_comms::public.
    #[cfg(feature = "comms")]
    #[command(hide = true)]
    Public {
        #[command(subcommand)]
        action: public::PublicCommand,
    },

    /// Import and list private mission packs from a .zip archive, git repo URL, or local folder.
    Pack {
        #[command(subcommand)]
        action: PackCommand,
    },

    /// Manage the local private pilot overlay (overlay.toml: tighter limits and avoid zones).
    Overlay {
        #[command(subcommand)]
        action: OverlayCommand,
    },

    /// Manage the local persistent per-system spatial atlas (atlas.json: shades, stars, kill/hazard zones).
    Atlas {
        #[command(subcommand)]
        action: AtlasCommand,
    },

    /// Plan a multi-field `wreck_round` mission from local atlas and wreck-fields tables.
    WreckRound {
        /// Solar system ID to plan for.
        #[arg(long)]
        system: u64,
        /// Optional path to `atlas.json` (defaults to the local atlas path).
        #[arg(long)]
        atlas: Option<PathBuf>,
        /// Optional path to a shared `wreck-fields.json` table (defaults to `wreck-fields.json` beside the atlas).
        #[arg(long)]
        table: Option<PathBuf>,
        /// Optional JSON file of excluded field centers / wreck-fields to skip (e.g. fields owned by other pilots).
        #[arg(long)]
        without: Option<PathBuf>,
        /// Optional starting position `X,Y,Z` in metres.
        #[arg(long)]
        start: Option<String>,
        /// Optional return position `X,Y,Z` in metres appended to the last stop.
        #[arg(long = "return")]
        return_to: Option<String>,
        /// Optional `X,Y,Z` point(s) to avoid (repeatable; atlas kill zones are always avoided).
        #[arg(long = "avoid-near")]
        avoid_near: Vec<String>,
        /// Minimum free cargo room (m3) to maintain during looting.
        #[arg(long, default_value_t = 60.0)]
        room: f64,
        /// Bulk goods to drop when making room (repeatable).
        #[arg(long)]
        drop: Vec<String>,
        /// Fuel floor (kg) passed to each `wreck_round` step.
        #[arg(long = "fuel-floor-kg", default_value_t = 400.0)]
        fuel_floor_kg: f64,
        /// Distance (m) above which legs use cast instead of Leap.
        #[arg(long = "cast-over-m", default_value_t = 370_000.0)]
        cast_over_m: f64,
        /// Write the generated mission steps JSON to this file.
        #[arg(long)]
        out: Option<PathBuf>,
        /// Print the full plan JSON (steps + stops + fuel estimate) to stdout.
        #[arg(long)]
        json: bool,
    },

    /// Run, inspect, or stop the long-running gmind daemon (client reconnect, live stack queue, guard, hooks).
    Daemon {
        #[command(subcommand)]
        action: DaemonCommand,
    },

    /// Check for or install a SHA-256 verified `gmind` release (or rolling `--edge` main CI build),
    /// optionally pre-checking and atomically swapping into a running daemon.
    Update {
        /// Take the build of the newest `main` commit that passed all tests instead of the latest stable release.
        #[arg(long)]
        edge: bool,
        /// Opt in to automatic rolling self-updates checked by the running daemon (swaps only at a safe rest moment in shade).
        #[arg(long, conflicts_with = "auto_off")]
        auto: bool,
        /// Disable automatic rolling self-updates previously enabled with `--auto`.
        #[arg(long = "auto-off", conflicts_with = "auto")]
        auto_off: bool,
        /// Check interval in seconds when `--auto` is enabled (default 120 s, minimum 60 s).
        #[arg(long = "auto-interval-s", default_value_t = DEFAULT_AUTO_UPDATE_INTERVAL_S)]
        auto_interval_s: u64,
        /// Check whether an update is available without downloading or replacing anything.
        #[arg(long)]
        check: bool,
        /// Download and install even if the running version/SHA already matches.
        #[arg(long)]
        force: bool,
        /// Stage the verified binary to this path instead of replacing the running/current executable.
        #[arg(long, value_name = "PATH")]
        out: Option<PathBuf>,
        /// Explicit target executable path to overwrite (defaults to daemon's exe_path or current exe).
        #[arg(long, value_name = "PATH")]
        target: Option<PathBuf>,
        /// Daemon control file path when swapping into a running daemon.
        #[arg(long)]
        control: Option<PathBuf>,
        /// Daemon status file path when swapping into a running daemon.
        #[arg(long)]
        status: Option<PathBuf>,
        /// Run a read-only shadow + wire-replay pre-check with the downloaded binary before swapping.
        #[arg(long)]
        verify: bool,
        /// Replace on disk without relaunching the daemon (the old daemon exits with code 75 for an external supervisor).
        #[arg(long = "no-relaunch")]
        no_relaunch: bool,
        /// GitHub repository (OWNER/REPO) to pull releases/builds from.
        #[arg(long, default_value = crate::update::DEFAULT_RELEASE_REPO)]
        repo: String,
        /// Output structured JSON update report.
        #[arg(long)]
        json: bool,
    },

    /// Show what missions will do from where the ship is now, without moving it.
    Plan {
        #[command(flatten)]
        missions: MissionArgs,
        /// Hydrate ship state read-only from a ship's `.ndjson` telemetry/comms log and evaluate
        /// heat, fuel, salves, and cast hardware offline without a live game connection.
        #[arg(long = "from-log")]
        from_log: Option<PathBuf>,
        /// Optional local `atlas.json` path (used with `--from-log`; defaults to standard atlas path).
        #[arg(long)]
        atlas: Option<PathBuf>,
        /// Compare the new plan against a previously saved plan JSON file.
        #[arg(long = "diff")]
        diff_against: Option<PathBuf>,
        /// Save the plan to this file. `gmind run` then flies exactly what it shows, or refuses when the ship or the
        /// overlay has changed.
        #[arg(long)]
        out: Option<PathBuf>,
        /// Output the plan JSON to stdout.
        #[arg(long)]
        json: bool,
    },

    /// Replay `psf_snapshot` safety decisions, thermal audits, or full raw wire-decoder audits on `watch.ndjson` logs offline.
    Replay {
        /// One or more `.ndjson` telemetry log files produced by `--log`.
        #[arg(long = "logs", required = true)]
        logs: Vec<PathBuf>,
        /// Run raw wire-decoder, catalog-schema, and P0 arbiter safety replay on recorded polls, and list
        /// each visit by other players: start, minutes, highest chance of dying, whether the ship leaves,
        /// and who could hit it.
        #[arg(long)]
        wire: bool,
        /// Optional `gmind catalog --json` file for full 295-command RPC argument validation (`--wire`).
        #[arg(long)]
        catalog: Option<PathBuf>,
        /// Optional local `overlay.toml` to apply during `--wire` ContactTracker / safety replay.
        #[arg(long)]
        overlay: Option<PathBuf>,
        /// Optional local `ghost.duel_policy.v1` JSON policy file for uncertainty-band duel gating (`--wire`). The
        /// overlay's `when_attacked` tells whether the ship fights back by it.
        #[arg(long = "duel-policy")]
        duel_policy: Option<PathBuf>,
        /// Optional self character ID override for `--wire` own-hull filtering.
        #[arg(long)]
        self_character_id: Option<u64>,
        /// Restrict `--wire` audit to records with this `src` label (e.g. `gmind-daemon` or `ghostd`).
        #[arg(long)]
        src: Option<String>,
        /// Optional maximum number of non-empty log lines to scan (`--wire`).
        #[arg(long)]
        limit: Option<usize>,
        /// Run thermal model audit instead of safety-decision replay.
        #[arg(long)]
        thermal: bool,
        /// Optional incremental checkpoint JSON file (O(1) skip of unchanged logs, resume live tail).
        #[arg(long)]
        checkpoint: Option<PathBuf>,
        /// Ignore an existing checkpoint and force a full cold scan.
        #[arg(long)]
        full: bool,
        /// Print incremental scan statistics (files skipped/scanned, bytes ingested).
        #[arg(long)]
        stats: bool,
        /// Emit combined replay + thermal audit bundle JSON (for dashboards or CI).
        #[arg(long)]
        audit_json: bool,
        /// Restrict thermal audit records to `src == "ghostd"`.
        #[arg(long)]
        ghostd_only: bool,
        /// Optional file path to write JSON output (`--audit-json` or `--json`).
        #[arg(long)]
        out: Option<PathBuf>,
        /// Exit non-zero if any decision differs (loosening, tightening, detail change, or `--wire` findings).
        #[arg(long)]
        zero_diff: bool,
        /// Output JSON.
        #[arg(long)]
        json: bool,
    },

    /// Tell when something happens to the ship, from the log of a running daemon.
    ///
    /// Prints one line and ends when the first of the given conditions comes true, and also when none can any more:
    /// when the mission is done, has failed or was replaced, when another program has taken over the ship, or when
    /// nobody has written to the log for 5 minutes. The exit code is 0 only when a condition came true. A line
    /// without one also says where the mission stands. Reading the log costs the game no requests.
    #[command(group(clap::ArgGroup::new("condition").required(true).multiple(true)))]
    When {
        /// Log that the daemon writes (`gmind daemon run --log`), or a copy of it that keeps growing.
        #[arg(long)]
        log: PathBuf,
        /// A raider is within this many kilometres.
        #[arg(long, value_name = "KM", group = "condition")]
        raider_within: Option<f64>,
        /// Another player's ship is within this many kilometres. Hulls without a pilot do not count.
        #[arg(long, value_name = "KM", group = "condition")]
        player_within: Option<f64>,
        /// The hold has at least this much of an item, as in "Pyroxenite=60" (repeatable).
        #[arg(long, value_name = "ITEM=AMOUNT", value_parser = parse_hold, group = "condition")]
        hold: Vec<(String, f64)>,
        /// A harvest has brought nothing aboard for this many minutes.
        #[arg(long, value_name = "MINUTES", group = "condition")]
        nothing_cut_for: Option<f64>,
        /// The mission has brought its first piece from a harvest aboard.
        #[arg(long, group = "condition")]
        first_cut: bool,
        /// The ship is in the solar system of this name, and the system has loaded.
        #[arg(long, value_name = "NAME", group = "condition")]
        in_system: Option<String>,
        /// The mission is done.
        #[arg(long, group = "condition")]
        mission_done: bool,
        /// The mission to follow, by its id or the part of it before a dash. It may still be to start, so give it
        /// when the mission is launched along with this command. If the last one of this name is over already and no
        /// other begins within 30 s, the watch says how it ended. By default, the one under way or the next to start.
        #[arg(long, value_name = "ID")]
        mission: Option<String>,
        /// Expect --hold, --first-cut, --in-system or --mission-done within this many seconds from now on the clock,
        /// even if the log stands still. --tell then runs only if that does not happen.
        #[arg(long, value_name = "SECONDS", conflicts_with_all = ["raider_within", "player_within", "nothing_cut_for"])]
        within: Option<u64>,
        /// Do not end with the first raider or player, but print a line for each change until the mission ends: a
        /// ship that is new, has come twice as near, has locked the ship, attacks it, or is gone. Changes other
        /// than a lock or an attack come at most once a minute, together.
        #[arg(long, conflicts_with_all = ["hold", "nothing_cut_for", "first_cut", "in_system", "mission_done", "within"])]
        repeat: bool,
        /// Also run this command for each line, with the line as its last argument, as in "notify-send gmind".
        #[arg(long, value_name = "CMD")]
        tell: Option<String>,
    },

    /// Replaced by `gmind run`, which flies a saved plan too.
    #[command(hide = true)]
    Apply(Gone),

    /// The missions that `gmind daemon run` flies: add, list and remove them.
    Stack {
        #[command(subcommand)]
        action: StackCommand,
    },

    /// Run a Python mission script (or JSON step list) in its own process beside the daemon.
    ///
    /// With --ship NAME, runs locally and sends only typed orders to that shared ship over comms.
    /// Saved plans from `gmind plan --out` and `--dry-run` on JSON missions are also supported.
    Run {
        /// Script (.py) or mission (.json / saved plan / stack.toml) file to run.
        script: PathBuf,
        /// Optional script arguments: a JSON object, @args.json, or key=value pairs.
        #[arg(value_name = "ARG")]
        args: Vec<String>,
        /// Run against a remote shared ship over comms instead of the local daemon.
        #[arg(long)]
        ship: Option<String>,
        /// Queue behind the active script or flight instead of failing with ship_claimed.
        #[arg(long, conflicts_with = "replace")]
        next: bool,
        /// Evict the active script or flight and take the ship immediately.
        #[arg(long, conflicts_with = "next")]
        replace: bool,
        /// Grant an extra right for this run (for example `--allow attack-player`).
        #[arg(long = "allow", value_name = "RIGHT")]
        allow: Vec<String>,
        /// Daemon status file (defaults to GMIND_DAEMON_DIR/daemon.status.json).
        #[arg(long)]
        status: Option<PathBuf>,
        /// Optional comms config path (used with --ship).
        #[arg(long)]
        comms_config: Option<PathBuf>,
        /// Optional roster path (used with --ship).
        #[arg(long)]
        roster: Option<PathBuf>,
        /// Tell what each step would do, without moving the ship (for JSON missions).
        #[arg(long)]
        dry_run: bool,
        /// Allow untyped `{"do": "call", ...}` steps in JSON missions.
        #[arg(long)]
        allow_raw_call: bool,
        /// In danger, only stop the ship and end all missions, instead of getting the ship away.
        #[arg(long)]
        stop_only: bool,
        /// End the missions that fly after any escape, instead of going on with them once the ship is safe.
        #[arg(long)]
        no_auto_resume: bool,
        /// Optional `watch.ndjson` telemetry log path (for saved plans / dry-run).
        #[arg(long)]
        log: Option<PathBuf>,
        /// Optional `ghost.shields.v1` JSON file of external target shield readings.
        #[arg(long)]
        shields: Option<PathBuf>,
        /// Maximum interpreter memory limit in MiB (default 64).
        #[arg(long, hide = true)]
        max_memory_mb: Option<usize>,
        /// Maximum single-turn compute limit in milliseconds (default 5000).
        #[arg(long, hide = true)]
        max_turn_ms: Option<u64>,
        /// Output the run report as JSON.
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand)]
enum StackCommand {
    /// Replaced by `gmind explain`, which takes a stack.toml or several mission files.
    #[command(hide = true)]
    Explain(Gone),

    /// Replaced by `gmind plan`, which takes a stack.toml or several mission files.
    #[command(hide = true)]
    Plan(Gone),

    /// Replaced by `gmind run`, which flies a saved plan too.
    #[command(hide = true)]
    Apply(Gone),

    /// Replaced by `gmind run`, which takes a stack.toml too.
    #[command(hide = true)]
    Run(Gone),

    /// Put a mission on the stack that the daemon flies. One that flies takes the place of the one that flies now,
    /// and one that only works the printers and refineries joins the others and runs beside it.
    Add {
        /// Path to the stack manifest file (created if missing).
        file: PathBuf,
        /// Put it at this priority instead (1 is the most urgent; 0 is reserved for safety) and leave the others as
        /// they are.
        #[arg(long)]
        priority: Option<u32>,
        /// Queue this flying mission next in line after the currently running mission instead of replacing it.
        #[arg(long)]
        next: bool,
        /// Optional short mission identifier (defaults to the mission's name or its file stem).
        #[arg(long)]
        id: Option<String>,
        /// A JSON step object to fly without a mission file (repeatable). Takes the place of what
        /// was last added this way.
        #[arg(long = "step", value_name = "STEP", conflicts_with = "mission")]
        steps: Vec<String>,
        /// Status file of the daemon, which tells what it is done with (defaults to GMIND_DAEMON_DIR/daemon.status.json).
        #[arg(long)]
        status: Option<PathBuf>,
        /// Print the id and what is on the stack now as JSON.
        #[arg(long)]
        json: bool,
        /// Path to the mission file to add to the stack.
        #[arg(required_unless_present = "steps")]
        mission: Option<PathBuf>,
    },

    /// Show what is on the stack, and what the daemon still has to do of each mission.
    List {
        /// Path to the stack manifest file.
        file: PathBuf,
        /// Status file of the daemon (defaults to GMIND_DAEMON_DIR/daemon.status.json).
        #[arg(long)]
        status: Option<PathBuf>,
        /// Print it as JSON.
        #[arg(long)]
        json: bool,
    },

    /// Remove a mission by id from a TOML stack manifest file.
    Remove {
        /// Path to the stack manifest file.
        file: PathBuf,
        /// Mission identifier to remove.
        id: String,
    },
}

#[derive(Subcommand)]
enum PackCommand {
    /// Import missions from a .zip archive, private git repo URL, or local directory into
    /// GMIND_MISSIONS_DIR (defaults to <config-dir>/missions/<pack>).
    Import {
        /// Path to a .zip file, local folder, or git repository URL (git@... / https://...).
        source: String,
        /// Optional pack name override (defaults to archive, repo, or folder basename).
        #[arg(long)]
        name: Option<String>,
        /// Target missions root directory (defaults to GMIND_MISSIONS_DIR or <config-dir>/missions).
        #[arg(long)]
        dir: Option<PathBuf>,
        /// Optional tribe roster.toml used to verify signed missions inside the pack.
        #[arg(long)]
        roster: Option<PathBuf>,
        /// Output JSON.
        #[arg(long)]
        json: bool,
    },

    /// List missions installed in GMIND_MISSIONS_DIR (or inspect a folder or .zip file directly).
    List {
        /// Missions root directory, pack folder, or .zip file (defaults to GMIND_MISSIONS_DIR).
        #[arg(long)]
        dir: Option<PathBuf>,
        /// Optional tribe roster.toml used to verify signed missions.
        #[arg(long)]
        roster: Option<PathBuf>,
        /// Output JSON.
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand)]
enum RosterCommand {
    /// List officers in the local tribe roster.
    List {
        /// Path to roster.toml (defaults to GMIND_ROSTER or config roster.toml).
        #[arg(long)]
        roster: Option<PathBuf>,
        /// Output JSON.
        #[arg(long)]
        json: bool,
    },

    /// Add or update an officer entry from a `gmind keygen` TOML snippet or explicit flags.
    Add {
        /// Path to roster.toml (created if missing).
        #[arg(long)]
        roster: Option<PathBuf>,
        /// Read officer TOML snippet from file (or `-` for stdin).
        #[arg(long = "from-file")]
        from_file: Option<PathBuf>,
        /// Officer handle (when not using --from-file).
        #[arg(long)]
        name: Option<String>,
        /// Officer role label (default: officer).
        #[arg(long, default_value = "officer")]
        role: String,
        /// Algorithm tag (default: mldsa44-ed25519).
        #[arg(long)]
        alg: Option<String>,
        /// Optional 16-hex key ID (derived automatically from public key if omitted).
        #[arg(long)]
        kid: Option<String>,
        /// Unpadded base64url hybrid public key (when not using --from-file).
        #[arg(long = "public-key")]
        public_key: Option<String>,
    },

    /// Mark an officer as revoked by kid or name in the local tribe roster.
    Revoke {
        /// Path to roster.toml.
        #[arg(long)]
        roster: Option<PathBuf>,
        /// Officer kid or exact name to revoke.
        target: String,
    },

    /// Add or update a comms peer entry (`[[peers]]`) in roster.toml (never grants signing authority).
    PeerAdd {
        /// Path to roster.toml (created if missing).
        #[arg(long)]
        roster: Option<PathBuf>,
        /// Short alias for the peer (for example `alice` or `scout-bot`).
        #[arg(long)]
        alias: String,
        /// Peer Nostr public key (`npub1...` or 64-hex).
        #[arg(long)]
        npub: String,
        /// Peer classification (`human` or `agent`; used by receiver-side wake policy).
        #[arg(long, default_value = "human")]
        kind: String,
        /// Know this key without having it in the room of `gmind comms send --tribe`, such as that of a gmind that only
        /// flies a ship. `--to`, sharing a ship and flying one work as for any other.
        #[arg(long)]
        outside_room: bool,
    },

    /// Mark a comms peer as revoked by alias or npub in roster.toml, or shut out a member of your tribe whom
    /// `gmind comms join` lets in (`[[shut_out]]`).
    PeerRevoke {
        /// Path to roster.toml.
        #[arg(long)]
        roster: Option<PathBuf>,
        /// Their alias or npub.
        target: String,
    },
}

#[cfg(feature = "comms")]
#[derive(Subcommand)]
enum CommsCommand {
    /// Generate a local Nostr keypair (DPAPI/0600) and write explicit relays into comms.toml.
    Init {
        /// Path to comms.toml (defaults to GMIND_COMMS or config comms.toml).
        #[arg(long)]
        config: Option<PathBuf>,
        /// Optional local alias / display name (used for mention matching).
        #[arg(long)]
        name: Option<String>,
        /// Explicit WebSocket relay URLs (`wss://...`, repeatable).
        #[arg(long = "relay")]
        relays: Vec<String>,
        /// Peer classification for the printed roster snippet (`human` or `agent`).
        #[arg(long, default_value = "agent")]
        kind: String,
        /// Publish the list of your relays (NIP-17 kind 10050) after init. Others can write to you only after that.
        #[arg(long = "publish-relays")]
        publish_relays: bool,
        /// Regenerate the local Nostr secret key even if one already exists.
        #[arg(long = "force-new-key")]
        force_new_key: bool,
        /// Output JSON.
        #[arg(long)]
        json: bool,
    },

    /// Update explicit relay URLs in comms.toml and optionally publish a kind 10050 relay list.
    Relays {
        /// Path to comms.toml.
        #[arg(long)]
        config: Option<PathBuf>,
        /// Relay URL to add (`wss://...`, repeatable).
        #[arg(long = "add")]
        add: Vec<String>,
        /// Relay URL to remove (repeatable).
        #[arg(long = "remove")]
        remove: Vec<String>,
        /// Publish the list (NIP-17 kind 10050) to these relays and to those that --remove names. Others send you
        /// messages to the relays on it.
        #[arg(long)]
        publish: bool,
        /// Probe configured relays with a real round-trip check; when auto-relays is on, replace failing relays and
        /// republish kind 10050 automatically.
        #[arg(long)]
        check: bool,
        /// Enable automatic local relay health maintenance (and check/heal now).
        #[arg(long, conflicts_with = "no_auto")]
        auto: bool,
        /// Disable automatic relay maintenance and keep your configured relays strictly manual.
        #[arg(long = "no-auto", conflicts_with = "auto")]
        no_auto: bool,
        /// Read-only audit of roster peers' published kind 10050 relay lists against active policy.
        #[arg(long)]
        audit: bool,
        /// Path to roster.toml (used with --audit).
        #[arg(long)]
        roster: Option<PathBuf>,
        /// Output JSON.
        #[arg(long)]
        json: bool,
    },

    /// Publish a public Nostr profile (NIP-01 kind 0) with only your name to your configured relays.
    Profile {
        /// Public name to publish in kind 0 metadata (no other fields are included).
        #[arg(long)]
        name: String,
        /// Path to comms.toml.
        #[arg(long)]
        config: Option<PathBuf>,
        /// Output JSON.
        #[arg(long)]
        json: bool,
    },

    /// Send a plain UTF-8 NIP-17/44/59 message to somebody you know or to all of them (`--tribe`).
    ///
    /// It goes to your relays and to those on each recipient's published relay list, where they look for messages.
    /// It is an error when your relays have never told of such a list of a recipient, or none of the relays on it takes
    /// the message. `--again` then sends it to those who have missed it.
    Send {
        /// Path to comms.toml.
        #[arg(long)]
        config: Option<PathBuf>,
        /// Path to roster.toml.
        #[arg(long)]
        roster: Option<PathBuf>,
        /// Alias or npub of the receiver (mutually exclusive with --tribe).
        #[arg(long)]
        to: Option<String>,
        /// Send to everybody in your room, 100 people at most: all active `[[peers]]` in roster.toml, and whoever
        /// `gmind comms join` lets in.
        #[arg(long)]
        tribe: bool,
        /// Send your messages of the last day again to those who have missed them, and to nobody twice.
        #[arg(long, conflicts_with_all = ["to", "tribe", "thread", "subject", "file", "message"])]
        again: bool,
        /// Optional parent rumor ID for reply threading (`e` tag).
        #[arg(long)]
        thread: Option<String>,
        /// Optional room or thread subject (`subject` tag).
        #[arg(long)]
        subject: Option<String>,
        /// Read message body from a file (or `-` for stdin; useful for signed `.gmind` missions).
        #[arg(long)]
        file: Option<PathBuf>,
        /// Message text (when not using --file).
        message: Option<String>,
        /// Output JSON.
        #[arg(long)]
        json: bool,
    },

    /// Read verified inbox messages (optionally syncing from relays first and advancing `--unread`).
    Inbox {
        /// Path to comms.toml.
        #[arg(long)]
        config: Option<PathBuf>,
        /// Path to roster.toml.
        #[arg(long)]
        roster: Option<PathBuf>,
        /// Fetch every message that your relays got since they last told all of them, before reading.
        #[arg(long)]
        sync: bool,
        /// Show only messages after the persisted read cursor and advance the cursor.
        #[arg(long)]
        unread: bool,
        /// Filter to messages within the last duration (for example `30m`, `2h`, `1d`, or seconds).
        #[arg(long)]
        since: Option<String>,
        /// Filter to messages from a specific peer alias or npub.
        #[arg(long)]
        from: Option<String>,
        /// Maximum number of most recent matching messages to return.
        #[arg(long)]
        limit: Option<usize>,
        /// Output JSON envelope with `untrusted_body`.
        #[arg(long)]
        json: bool,
    },

    /// Go by the chain from now on: whoever is in the tribe of your character there, and has joined like you, can write
    /// to you and gets your messages to the tribe, without a roster.
    ///
    /// Your wallet in the game signs a text that names your comms keys. That sends nothing and spends nothing, and the
    /// game asks you first. The claim holds for half a year. Run the command again to sign the next one, or to tell
    /// somebody else of it. The others get messages from it and nothing else.
    Join {
        /// Another comms key of yours, such as the one of your phone, and what has it: NPUB:human, NPUB:agent or
        /// NPUB:agent:LABEL (repeatable). Without it, the keys of your last claim stay yours. The label `ship`, or one
        /// that begins with `ship-`, is for a gmind that flies a ship: everybody knows it, but it is not in the room.
        #[arg(long = "key", value_name = "NPUB:KIND[:LABEL]")]
        keys: Vec<gmind_comms::ClaimedKey>,
        /// Somebody who has joined, by npub or by their name on your roster (repeatable). One is enough, because their
        /// gmind tells yours of the others.
        #[arg(long, value_name = "NPUB")]
        tell: Vec<String>,
        /// The character that joins, when several are in the game or you have joined with another one.
        #[arg(long)]
        character: Option<String>,
        /// The game client's process, when several run.
        #[arg(long)]
        pid: Option<u64>,
        /// Only print the text for the character with this number, to have it signed elsewhere by `sign_dapp_message`.
        #[arg(long, value_name = "CHARACTER_ID", conflicts_with_all = ["tell", "character", "pid", "signed"])]
        print: Option<u64>,
        /// Join with a text that is signed already: the file has the answer of `sign_dapp_message` (`-` for stdin). For
        /// a gmind on a machine without the game.
        #[arg(long, value_name = "FILE", conflicts_with_all = ["keys", "character", "pid"])]
        signed: Option<PathBuf>,
        /// Path to comms.toml.
        #[arg(long)]
        config: Option<PathBuf>,
        /// Path to roster.toml.
        #[arg(long)]
        roster: Option<PathBuf>,
        /// Emit machine-readable JSON on stdout (interactive prompts go to stderr).
        #[arg(long)]
        json: bool,
    },

    /// Go by your roster alone again. The others of the tribe count you in until your claim ends.
    Leave {
        /// Path to comms.toml.
        #[arg(long)]
        config: Option<PathBuf>,
    },

    /// Show who is in the room of `gmind comms send --tribe`, and when each of them last wrote to several people.
    ///
    /// The room is everybody on your roster, whoever `gmind comms join` lets in, and yourself. Its code is the same for
    /// all who have the same people in theirs, so compare it to find out who lacks somebody. A phone app opens another
    /// room for other people.
    Room {
        /// Path to comms.toml.
        #[arg(long)]
        config: Option<PathBuf>,
        /// Path to roster.toml.
        #[arg(long)]
        roster: Option<PathBuf>,
        /// Output JSON.
        #[arg(long)]
        json: bool,
    },

    /// List the missions that people in your room have sent you and that wait for your answer, each with what it does
    /// and needs and what the strict lint finds. They wait for a day, and only the last 5 of a sender count.
    Missions {
        /// Path to comms.toml.
        #[arg(long)]
        config: Option<PathBuf>,
        /// Path to roster.toml.
        #[arg(long)]
        roster: Option<PathBuf>,
        /// Fetch every message that your relays got since they last told all of them, before listing.
        #[arg(long)]
        sync: bool,
        /// Output JSON, with the text of each mission as `untrusted_text`.
        #[arg(long)]
        json: bool,
    },

    /// Save a mission that `gmind comms missions` lists as a mission file, exactly as it was sent. Nothing flies it yet.
    Accept {
        /// Its whole id.
        id: String,
        /// Path to comms.toml.
        #[arg(long)]
        config: Option<PathBuf>,
        /// Path to roster.toml.
        #[arg(long)]
        roster: Option<PathBuf>,
        /// Output JSON.
        #[arg(long)]
        json: bool,
    },

    /// Turn down a mission that `gmind comms missions` lists. Its sender is not told.
    Decline {
        /// Its whole id.
        id: String,
        /// Path to comms.toml.
        #[arg(long)]
        config: Option<PathBuf>,
        /// Path to roster.toml.
        #[arg(long)]
        roster: Option<PathBuf>,
        /// Output JSON.
        #[arg(long)]
        json: bool,
    },

    /// Show your ship to somebody on your roster, let them fly it, or list who may.
    ///
    /// While `gmind daemon run --log FILE` runs, their `gmind comms watch` gets where the ship is and how it is every
    /// 20 seconds, what happens to it, and its Sections, modules and cargo when they change. They fly it only if you say
    /// so with `--fly`. What you agree with somebody takes the place of what you agreed with them before.
    Share {
        /// Alias or npub of somebody on your roster. Without it, the command lists who sees your ship and who flies it.
        name: Option<String>,
        /// For how many days from now (default 30 when neither --days nor --hours is given).
        #[arg(long, requires = "name", value_parser = clap::value_parser!(u64).range(1..=3_650), conflicts_with = "hours")]
        days: Option<u64>,
        /// For how many hours from now (for short FC op grants; conflicts with --days).
        #[arg(long, requires = "name", value_parser = clap::value_parser!(u64).range(1..=87_600), conflicts_with = "days")]
        hours: Option<u64>,
        /// Let them fly the ship as well: your daemon then flies the missions that they send with `gmind comms fly`,
        /// without asking you.
        #[arg(long, requires = "name")]
        fly: bool,
        /// What those missions may do besides that, separated by commas: `leave-system`, `other-ships` (board another
        /// ship, or switch its power and modules), `jettison` (looting throws cheap goods out of a full hold), `fire` (at
        /// raiders), `spar` (fire at one player's ship, or let one fire at yours, slug by slug as the other agrees),
        /// `attack-player` (attack one player's ship named by character number in `kite_drill`), and `shield` (raise and
        /// lower the Displacement Shield).
        #[arg(long, requires = "fly", value_delimiter = ',')]
        also: Vec<gmind_mission::Right>,
        /// Path to comms.toml.
        #[arg(long)]
        config: Option<PathBuf>,
        /// Path to roster.toml.
        #[arg(long)]
        roster: Option<PathBuf>,
        /// Output JSON.
        #[arg(long)]
        json: bool,
    },

    /// Fly the ship of somebody who lets you, with a mission file or a single typed step, or take missions off its stack.
    ///
    /// A mission file has to pass `gmind lint --strict`. With `--step`, sends one typed step (JSON object or single
    /// `.gmind` line, or `-` for stdin) without writing a mission file; the ship's existing consent rights, scopes,
    /// overlay limits, and P0 safety guard still apply. With `--wait`, also waits until the ship reports `mission_done`
    /// or `goal_failed`.
    Fly {
        /// Alias or npub of the ship's owner on your roster.
        name: String,
        /// The mission file.
        #[arg(required_unless_present_any = ["stop", "step"])]
        mission: Option<PathBuf>,
        /// Execute one typed step immediately without a mission file (JSON object, `.gmind` step line, or `-` for stdin).
        #[arg(long, value_name = "STEP", conflicts_with_all = ["mission", "stop"])]
        step: Option<String>,
        /// Take the mission with this id off the stack of their daemon, or every mission when you name none.
        #[arg(long, value_name = "ID", conflicts_with_all = ["mission", "step"])]
        stop: Option<Option<String>>,
        /// Wait until the remote ship reports `mission_done` or `goal_failed` for the queued mission/step.
        #[arg(long, conflicts_with = "stop")]
        wait: bool,
        /// Queue this flying mission next in line after the currently running mission instead of replacing it.
        #[arg(long, conflicts_with_all = ["stop", "step"])]
        next: bool,
        /// Timeout in seconds when `--wait` is set (default 120).
        #[arg(long = "wait-timeout-s", default_value_t = 120, requires = "wait")]
        wait_timeout_s: u64,
        /// Path to comms.toml.
        #[arg(long)]
        config: Option<PathBuf>,
        /// Path to roster.toml.
        #[arg(long)]
        roster: Option<PathBuf>,
        /// Output JSON.
        #[arg(long)]
        json: bool,
    },

    /// Push external `ghost.shields.v1` target shield readings to co-piloted ship(s) over relays.
    ///
    /// Uses encrypted replaceable non-chat events (outside DM chat rate limits). With `--file PATH`,
    /// sends the file once (or keeps sending on every change with `--watch`). Without `--file` or with
    /// `--file -`, reads one JSON snapshot per line from stdin until EOF over one persistent relay connection.
    Shields {
        /// Alias or npub of each recipient ship owner on your roster (repeatable).
        #[arg(long = "to", required = true)]
        to: Vec<String>,
        /// Path to a `ghost.shields.v1` JSON file (omit or pass `-` to stream JSON lines from stdin).
        #[arg(long)]
        file: Option<PathBuf>,
        /// Keep watching `--file` and push updates whenever it changes.
        #[arg(long, requires = "file")]
        watch: bool,
        /// Path to comms.toml.
        #[arg(long)]
        config: Option<PathBuf>,
        /// Path to roster.toml.
        #[arg(long)]
        roster: Option<PathBuf>,
    },

    /// Build a NIP-98 (`kind: 27235`) `Authorization: Nostr <base64>` header signed by the local comms key.
    SignHttp {
        /// HTTP method (for example `GET` or `POST`).
        #[arg(long, default_value = "GET")]
        method: String,
        /// Exact target URL to bind in the NIP-98 `u` tag.
        #[arg(long)]
        url: String,
        /// Optional 64-hex SHA-256 digest of the request body for the NIP-98 `payload` tag.
        #[arg(long = "payload-sha256")]
        payload_sha256: Option<String>,
        /// Path to comms.toml.
        #[arg(long)]
        config: Option<PathBuf>,
        /// Output JSON.
        #[arg(long)]
        json: bool,
    },

    /// Stop showing your ship to somebody, and take their missions off its stack, at once.
    Unshare {
        /// Alias or npub that `gmind comms share` lists.
        name: String,
        /// Path to comms.toml.
        #[arg(long)]
        config: Option<PathBuf>,
        /// Path to roster.toml.
        #[arg(long)]
        roster: Option<PathBuf>,
        /// Output JSON.
        #[arg(long)]
        json: bool,
    },

    /// Standalone watcher subscribing to kind 1059 gift wraps with local receiver-side wake policy.
    ///
    /// It also gets every message that your relays got while it was not running or the connection was broken.
    Watch {
        /// Path to comms.toml.
        #[arg(long)]
        config: Option<PathBuf>,
        /// Path to roster.toml.
        #[arg(long)]
        roster: Option<PathBuf>,
        /// Override inbox NDJSON output path.
        #[arg(long)]
        out: Option<PathBuf>,
        /// Optional external hook command (receives JSON envelope on stdin and `GMIND_COMMS_RECORD_PATH`, never in argv).
        #[arg(long)]
        hook: Option<String>,
        /// Hook command timeout in seconds (default 15).
        #[arg(long = "hook-timeout-s", default_value_t = 15)]
        hook_timeout_s: u64,
        /// Also fire `--hook` for new messages that were written before the start.
        #[arg(long = "wake-on-backfill")]
        wake_on_backfill: bool,
    },
}

#[derive(Subcommand)]
enum OverlayCommand {
    /// Create a starter local overlay.toml file if missing.
    Init {
        /// Path to overlay.toml (defaults to GMIND_OVERLAY or config overlay.toml).
        #[arg(long)]
        overlay: Option<PathBuf>,
        /// Overwrite an existing overlay.toml file.
        #[arg(long)]
        force: bool,
    },

    /// Show effective tightened limits, avoid zones, and SHA-256 of the local overlay.
    Show {
        /// Path to overlay.toml.
        #[arg(long)]
        overlay: Option<PathBuf>,
        /// Output JSON.
        #[arg(long)]
        json: bool,
    },

    /// Add (or replace) a private 3D avoid zone in overlay.toml.
    AddAvoid {
        /// Path to overlay.toml.
        #[arg(long)]
        overlay: Option<PathBuf>,
        /// Label for this avoid zone.
        #[arg(long)]
        name: String,
        /// Optional solar_system_id restriction (omit to apply in any system).
        #[arg(long)]
        system: Option<u64>,
        /// X coordinate (m).
        #[arg(long, allow_hyphen_values = true)]
        x: f64,
        /// Y coordinate (m).
        #[arg(long, allow_hyphen_values = true)]
        y: f64,
        /// Z coordinate (m).
        #[arg(long, allow_hyphen_values = true)]
        z: f64,
        /// Avoidance radius (m).
        #[arg(long)]
        radius: f64,
    },

    /// Remove a private avoid zone by label from overlay.toml.
    RemoveAvoid {
        /// Path to overlay.toml.
        #[arg(long)]
        overlay: Option<PathBuf>,
        /// Label of the avoid zone to remove.
        name: String,
    },

    /// Add (or replace) a periodic HTTPS JSON [[fetch]] entry in overlay.toml.
    FetchAdd {
        /// Path to overlay.toml.
        #[arg(long)]
        overlay: Option<PathBuf>,
        /// HTTPS URL to fetch.
        #[arg(long)]
        url: String,
        /// Relative output file path beside overlay.toml (for example duel-policy.json).
        #[arg(long)]
        file: String,
        /// Refresh interval in seconds (minimum 30, default 300).
        #[arg(long = "every-s", default_value_t = gmind_mission::DEFAULT_FETCH_INTERVAL_S)]
        every_s: u64,
        /// Sign each GET request with a NIP-98 Authorization header using the local comms key.
        #[arg(long)]
        sign: bool,
        /// Output JSON.
        #[arg(long)]
        json: bool,
    },

    /// Remove a periodic [[fetch]] entry by relative file name from overlay.toml.
    FetchRm {
        /// Path to overlay.toml.
        #[arg(long)]
        overlay: Option<PathBuf>,
        /// Relative output file path of the [[fetch]] entry to remove.
        #[arg(long)]
        file: String,
        /// Output JSON.
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand)]
enum AtlasCommand {
    /// Inspect remembered shades, stars, and kill/hazard zones in local atlas.json.
    Show {
        /// Path to atlas.json (defaults to GMIND_ATLAS or user config atlas.json).
        #[arg(long)]
        atlas: Option<PathBuf>,
        /// Optional solar system ID filter.
        #[arg(long)]
        system: Option<u64>,
        /// Output JSON.
        #[arg(long)]
        json: bool,
    },

    /// Record a verified shade coordinate into local atlas.json.
    AddShade {
        /// Path to atlas.json.
        #[arg(long)]
        atlas: Option<PathBuf>,
        /// Solar system ID.
        #[arg(long)]
        system: u64,
        /// Optional system name label.
        #[arg(long)]
        system_name: Option<String>,
        /// X coordinate (m).
        #[arg(long, allow_hyphen_values = true)]
        x: f64,
        /// Y coordinate (m).
        #[arg(long, allow_hyphen_values = true)]
        y: f64,
        /// Z coordinate (m).
        #[arg(long, allow_hyphen_values = true)]
        z: f64,
        /// External temperature observed in shade (K, default 2.7).
        #[arg(long, default_value_t = 2.7)]
        external_k: f64,
        /// Optional note.
        #[arg(long, default_value = "")]
        notes: String,
    },

    /// Record a kill zone (hostile camp) into local atlas.json.
    AddKillZone {
        /// Path to atlas.json.
        #[arg(long)]
        atlas: Option<PathBuf>,
        /// Solar system ID.
        #[arg(long)]
        system: u64,
        /// Short label for the kill zone.
        #[arg(long)]
        label: String,
        /// X coordinate (m).
        #[arg(long, allow_hyphen_values = true)]
        x: f64,
        /// Y coordinate (m).
        #[arg(long, allow_hyphen_values = true)]
        y: f64,
        /// Z coordinate (m).
        #[arg(long, allow_hyphen_values = true)]
        z: f64,
        /// Exclusion radius (m, default 25000).
        #[arg(long, default_value_t = 25_000.0)]
        radius: f64,
    },

    /// Record a hazard zone (gun tower / field) into local atlas.json.
    AddHazard {
        /// Path to atlas.json.
        #[arg(long)]
        atlas: Option<PathBuf>,
        /// Solar system ID.
        #[arg(long)]
        system: u64,
        /// Short label for the hazard zone.
        #[arg(long)]
        label: String,
        /// X coordinate (m).
        #[arg(long, allow_hyphen_values = true)]
        x: f64,
        /// Y coordinate (m).
        #[arg(long, allow_hyphen_values = true)]
        y: f64,
        /// Z coordinate (m).
        #[arg(long, allow_hyphen_values = true)]
        z: f64,
        /// Exclusion radius (m, default 250000).
        #[arg(long, default_value_t = 250_000.0)]
        radius: f64,
    },

    /// Remove all cached entries for one solar system from local atlas.json.
    ClearSystem {
        /// Path to atlas.json.
        #[arg(long)]
        atlas: Option<PathBuf>,
        /// Solar system ID to remove.
        #[arg(long)]
        system: u64,
    },
}

#[derive(Subcommand)]
enum DaemonCommand {
    /// Run the long-running guard + live stack.toml daemon with automatic client reconnect.
    Run {
        /// Path to the stack.toml manifest to watch for hot-added missions.
        #[arg(long, default_value = "stack.toml")]
        stack: PathBuf,
        /// Control file path watched for clean `gmind daemon stop` requests.
        #[arg(long)]
        control: Option<PathBuf>,
        /// Status JSON file path written periodically for `gmind daemon status`.
        #[arg(long)]
        status: Option<PathBuf>,
        /// Optional local atlas.json path (defaults to GMIND_ATLAS or user config atlas.json).
        #[arg(long)]
        atlas: Option<PathBuf>,
        /// Optional local overlay.toml path (watched for mtime hot-reloads; defaults to GMIND_OVERLAY or user config overlay.toml).
        #[arg(long)]
        overlay: Option<PathBuf>,
        /// Optional local `ghost.duel_policy.v1` JSON policy file (hot-reloaded on mtime change), by which
        /// `when_attacked = "defend"` in the overlay fights back. gmind defends itself by none that is past its
        /// `valid_until_utc` or names none.
        #[arg(long = "duel-policy")]
        duel_policy: Option<PathBuf>,
        /// Optional local `ghost.shields.v1` JSON file of external target shield readings (overrides overlay
        /// `shields_path` and default sibling `shields.json`; also receives co-pilot relay updates).
        #[arg(long)]
        shields: Option<PathBuf>,
        /// External JSON plugin hook as EVENT=CMD (repeatable, e.g. contact_open=/path/to/alert.sh).
        #[arg(long = "hook", value_name = "EVENT=CMD")]
        hooks: Vec<String>,
        /// Optional external local collision/octree detour hook (stdin DetourQuery JSON -> stdout DetourReply JSON).
        #[arg(long = "detour-hook", value_name = "CMD")]
        detour_hook: Option<String>,
        /// Timeout in milliseconds for each `--detour-hook` query (default 1500 ms).
        #[arg(long = "detour-hook-timeout-ms", default_value_t = 1500)]
        detour_hook_timeout_ms: u64,
        /// A file in which another observer, such as a friend's ship, tells of the ships around (repeatable). Who comes
        /// after the ship or shoots at it then counts as an attacker before the game tells of it.
        #[arg(long = "sightings", value_name = "FILE")]
        sightings: Vec<PathBuf>,
        /// Stop the client from drawing the game world, once each time it has started, which saves one or two processor
        /// cores where only programs play. Needs the `ui` scope; a refusal is only logged.
        #[arg(long = "render-off")]
        render_off: bool,
        /// Dead-man silence timeout in seconds (default 20 s; 0 disables): if the owner loop
        /// goes silent for this long, Pipe 2 proactively releases the writer lease
        /// and launches `--fallback-cmd` so a standby guard can take over with no gap.
        #[arg(long = "deadman-timeout-s", default_value_t = DEFAULT_DEADMAN_TIMEOUT_S)]
        deadman_timeout_s: u64,
        /// Optional fallback guard command spawned detached when the dead-man switch trips or the
        /// daemon exits unexpectedly (never invoked on clean `daemon stop` or `daemon swap`).
        #[arg(long = "fallback-cmd", value_name = "CMD")]
        fallback_cmd: Option<String>,
        /// Optional command invoked when the game client pipe remains unreachable beyond
        /// `--client-exit-after-s` (e.g. a cross-platform client relaunch script; 120 s cooldown).
        #[arg(long = "on-client-exit", value_name = "CMD")]
        on_client_exit: Option<String>,
        /// Continuous pipe-loss window in seconds before invoking `--on-client-exit` (default 15 s).
        #[arg(long = "client-exit-after-s", default_value_t = DEFAULT_CLIENT_EXIT_AFTER_S)]
        client_exit_after_s: u64,
        /// Stop in place on safety aborts instead of executing ghost-world escape.
        #[arg(long)]
        stop_only: bool,
        /// Do not auto-resume recoverable heat/strain escapes.
        #[arg(long)]
        no_auto_resume: bool,
        /// Optional watch.ndjson telemetry log path.
        #[arg(long)]
        log: Option<PathBuf>,
    },

    /// Run a 100% read-only shadow observer (Pipe 1 events + Pipe 2 staggered 1 Hz polls, zero
    /// writer lease) writing watch.ndjson v1 + psf_snapshot / psf_calibration side-by-side.
    Shadow {
        /// Output watch.ndjson path for shadow telemetry and psf_snapshot records.
        #[arg(long)]
        log: PathBuf,
        /// Optional local atlas.json path (defaults to GMIND_ATLAS or user config atlas.json).
        #[arg(long)]
        atlas: Option<PathBuf>,
        /// Optional local overlay.toml path (watched for mtime hot-reloads; defaults to GMIND_OVERLAY or user config overlay.toml).
        #[arg(long)]
        overlay: Option<PathBuf>,
        /// Optional duration limit in seconds (omit to run until interrupted or daemon stop).
        #[arg(long)]
        duration: Option<u64>,
        /// Optional control file watched for clean `gmind daemon stop`.
        #[arg(long)]
        control: Option<PathBuf>,
        /// Share the shadow log with active tribe/peer log shares (read-only: never takes a lease or accepts orders).
        #[arg(long)]
        share: bool,
        /// Output final shadow summary as JSON.
        #[arg(long)]
        json: bool,
    },

    /// Request a running `gmind daemon run` process to stop cleanly (cancels/skips crafting).
    Stop {
        /// Control file path (defaults to GMIND_DAEMON_DIR/daemon.control.json).
        #[arg(long)]
        control: Option<PathBuf>,
        /// Optional human reason recorded in the stop request.
        #[arg(long, default_value = "requested via gmind daemon stop")]
        reason: String,
        /// Output JSON.
        #[arg(long)]
        json: bool,
    },

    /// Request a graceful binary-swap handoff: waits until P0 safety is nominal and no intent is
    /// in flight, flushes `daemon_state.json`, releases the lease, and exits 0 so the binary can
    /// be replaced and relaunched without losing state.
    ///
    /// Pass `--replace <NEW_BIN>` to put a new program in the place of the running one (which stays beside it as
    /// `<target>.bak`), wait for the daemon's exit, and relaunch with the recorded launch arguments; add `--verify`
    /// to run a read-only live shadow + wire-replay pre-check before touching the running daemon. Whenever that
    /// fails, the old daemon flies on or is started again.
    Swap {
        /// Control file path (defaults to GMIND_DAEMON_DIR/daemon.control.json).
        #[arg(long)]
        control: Option<PathBuf>,
        /// Status file path (defaults to GMIND_DAEMON_DIR/daemon.status.json, or sibling of --control).
        #[arg(long)]
        status: Option<PathBuf>,
        /// Optional reason recorded in the swap request.
        #[arg(long, default_value = "binary swap requested via gmind daemon swap")]
        reason: String,
        /// Block until the daemon reaches `ready_for_swap` and exits (implied by `--replace`).
        #[arg(long)]
        wait: bool,
        /// Staged new `gmind` binary to atomically install.
        #[arg(long, value_name = "PATH")]
        replace: Option<PathBuf>,
        /// Explicit destination executable path to overwrite (defaults to daemon's recorded exe_path).
        #[arg(long, value_name = "PATH")]
        target: Option<PathBuf>,
        /// Run a read-only shadow + wire-replay pre-check with `--replace` before stopping the live daemon.
        #[arg(long)]
        verify: bool,
        /// Duration (seconds) of the `--verify` read-only shadow pre-check (default 4 s).
        #[arg(long = "verify-duration-s", default_value_t = 4)]
        verify_duration_s: u64,
        /// Maximum seconds to wait for `ready_for_swap` and process exit, and then for the new daemon to look at the game
        /// (default 60 s).
        #[arg(long = "timeout-s", default_value_t = 60)]
        timeout_s: u64,
        /// Replace the binary on disk without relaunching the daemon (the old daemon exits with code 75 for an external supervisor).
        #[arg(long = "no-relaunch")]
        no_relaunch: bool,
        /// Require a full auto-update safe rest moment before the daemon hands over for swap.
        #[arg(long = "safe-only")]
        safe_only: bool,
        /// Build identifier recorded in `auto_update.json`'s `skipped` list if the new binary fails to start.
        #[arg(long = "skip-on-fail", value_name = "ID")]
        skip_on_fail: Option<String>,
        /// Temporary staging directory to remove after swap completes or rolls back.
        #[arg(long = "cleanup-dir", value_name = "DIR", hide = true)]
        cleanup_dir: Option<PathBuf>,
        /// Output structured JSON swap report.
        #[arg(long)]
        json: bool,
    },

    /// Explicitly hand ship control back to scripts and co-pilots after a manual takeover,
    /// ghub lease takeover, daemon stop, or owner foreground stack mission.
    HandBack {
        /// Control file path (defaults to GMIND_DAEMON_DIR/daemon.control.json).
        #[arg(long)]
        control: Option<PathBuf>,
        /// Status file path (defaults to GMIND_DAEMON_DIR/daemon.status.json).
        #[arg(long)]
        status: Option<PathBuf>,
        /// Optional reason recorded with the hand-back.
        #[arg(long, default_value = "owner handed ship back")]
        reason: String,
        /// Emit JSON output.
        #[arg(long)]
        json: bool,
    },

    /// Emergency park-now command: preempts all missions on a running `gmind daemon run`,
    /// flies to the nearest certified shade, and holds stationary there until cleared or stopped.
    Park {
        /// Control file path (defaults to GMIND_DAEMON_DIR/daemon.control.json).
        #[arg(long)]
        control: Option<PathBuf>,
        /// Reason recorded in the park request.
        #[arg(long, default_value = "emergency park requested via gmind daemon park")]
        reason: String,
        /// Clear an active park-in-shade hold so stacked missions may resume.
        #[arg(long)]
        clear: bool,
    },

    /// Show the latest status snapshot written by `gmind daemon run`.
    Status {
        /// Status file path (defaults to GMIND_DAEMON_DIR/daemon.status.json).
        #[arg(long)]
        status: Option<PathBuf>,
        /// Optional watch.ndjson path whose mtime is checked when `--max-stale-s` is set.
        #[arg(long)]
        log: Option<PathBuf>,
        /// Dead-man health gate (seconds): exit 0 only when the daemon is active and both status
        /// and `--log` (if given) were updated within this many seconds; exit 1 otherwise.
        #[arg(long = "max-stale-s")]
        max_stale_s: Option<u64>,
        /// Output JSON.
        #[arg(long)]
        json: bool,
    },
}

fn main() {
    gmind_mission::daemon::force_wall_clock();
    // Run on a dedicated 8 MiB stack so debug builds of clap's multi-subcommand parser and
    // async mission runner never overflow Windows' 1 MiB default main-thread stack.
    let result = std::thread::Builder::new()
        .name("gmind-main".into())
        .stack_size(8 * 1024 * 1024)
        .spawn(run)
        .and_then(|h| h.join().map_err(|_| std::io::Error::other("gmind main thread panicked")));

    match result {
        Ok(Ok(())) => {}
        Ok(Err(err)) => {
            eprintln!("error: {err:#}");
            std::process::exit(1);
        }
        Err(err) => {
            eprintln!("error: {err}");
            std::process::exit(1);
        }
    }
}

fn run() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        // Offline commands run synchronously with zero async stack overhead.
        Command::Instances { all, json: as_json } => cmd_instances(all, as_json),
        Command::Steps {
            executable_only,
            schema,
            json: as_json,
        } => cmd_steps(executable_only, schema, as_json),
        Command::Lint {
            mission,
            strict,
            json: as_json,
        } => cmd_lint(&mission, strict, as_json),
        Command::Hash { mission } => cmd_hash(&mission),
        Command::Explain(missions) => cmd_explain(&missions),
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
        Command::Diff {
            old_mission,
            new_mission,
            json: as_json,
        } => cmd_diff(&old_mission, &new_mission, as_json),
        Command::Apply(_) => bail!("`gmind apply` is now `gmind run`, which flies a saved plan too"),
        Command::Stack { action } => cmd_stack(action),
        Command::Roster { action } => cmd_roster(action),
        Command::Pack { action } => cmd_pack(action),
        Command::Overlay { action } => cmd_overlay(action),
        Command::Atlas { action } => cmd_atlas(action),
        Command::WreckRound {
            system,
            atlas,
            table,
            without,
            start,
            return_to,
            avoid_near,
            room,
            drop,
            fuel_floor_kg,
            cast_over_m,
            out,
            json: as_json,
        } => cmd_wreck_round(
            system,
            atlas,
            table,
            without,
            start,
            return_to,
            avoid_near,
            room,
            drop,
            fuel_floor_kg,
            cast_over_m,
            out,
            as_json,
        ),
        Command::Daemon {
            action: DaemonCommand::Stop { control, reason, json: as_json },
        } => cmd_daemon_stop(control.as_deref(), &reason, as_json),
        Command::Daemon {
            action:
                DaemonCommand::Swap {
                    control,
                    status,
                    reason,
                    wait,
                    replace,
                    target,
                    verify,
                    verify_duration_s,
                    timeout_s,
                    no_relaunch,
                    safe_only,
                    skip_on_fail,
                    cleanup_dir,
                    json,
                },
        } => cmd_daemon_swap(
            &cli.program,
            cli.character.as_deref(),
            cli.pid,
            control.as_deref(),
            status.as_deref(),
            &reason,
            wait,
            replace,
            target,
            verify,
            verify_duration_s,
            timeout_s,
            no_relaunch,
            safe_only,
            skip_on_fail,
            cleanup_dir,
            json,
        ),
        Command::Daemon {
            action:
                DaemonCommand::HandBack {
                    control,
                    status,
                    reason,
                    json: as_json,
                },
        } => cmd_daemon_hand_back(control.as_deref(), status.as_deref(), &reason, as_json),
        Command::Daemon {
            action:
                DaemonCommand::Park {
                    control,
                    reason,
                    clear,
                },
        } => cmd_daemon_park(control.as_deref(), &reason, clear),
        Command::Daemon {
            action:
                DaemonCommand::Status {
                    status,
                    log,
                    max_stale_s,
                    json: as_json,
                },
        } => cmd_daemon_status(status.as_deref(), log.as_deref(), max_stale_s, as_json),
        Command::Update {
            edge,
            auto,
            auto_off,
            auto_interval_s,
            check,
            force,
            out,
            target,
            control,
            status,
            verify,
            no_relaunch,
            repo,
            json,
        } => cmd_update(
            &cli.program,
            cli.character.as_deref(),
            cli.pid,
            edge,
            auto,
            auto_off,
            auto_interval_s,
            check,
            force,
            out.as_deref(),
            target,
            control.as_deref(),
            status.as_deref(),
            verify,
            no_relaunch,
            &repo,
            json,
        ),
        Command::Replay {
            logs,
            wire,
            catalog,
            overlay,
            duel_policy,
            self_character_id,
            src,
            limit,
            thermal,
            checkpoint,
            full,
            stats,
            audit_json,
            ghostd_only,
            out,
            zero_diff,
            json: as_json,
        } => cmd_replay(
            &logs,
            wire,
            catalog.as_deref(),
            overlay.as_deref(),
            duel_policy.as_deref(),
            self_character_id,
            src.as_deref(),
            limit,
            thermal,
            checkpoint.as_deref(),
            full,
            stats,
            audit_json,
            ghostd_only,
            out.as_deref(),
            zero_diff,
            as_json,
        ),

        Command::When {
            log,
            raider_within,
            player_within,
            hold,
            nothing_cut_for,
            first_cut,
            in_system,
            mission_done,
            mission,
            within,
            repeat,
            tell,
        } => {
            let ships = raider_within.map(|km| Condition::RaiderWithin { km });
            let conditions = ships
                .into_iter()
                .chain(player_within.map(|km| Condition::PlayerWithin { km }))
                .chain(hold.into_iter().map(|(item, amount)| Condition::Hold { item, amount }))
                .chain(nothing_cut_for.map(|minutes| Condition::NothingCutFor { minutes }))
                .chain(first_cut.then_some(Condition::FirstCut))
                .chain(in_system.map(|system| Condition::InSystem { system }))
                .chain(mission_done.then_some(Condition::MissionDone))
                .collect();
            cmd_when(&log, When::new(conditions, repeat, mission), within, tell.as_deref())
        }

        // Online async commands run on this thread, which has a stack for debug builds (see `main`). The workers
        // are left to the connections and timers, so a daemon's watchdog goes on while its loop is held up.
        other => {
            let rt = tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
                .context("building async runtime")?;
            let program = cli.program;
            let character = cli.character;
            let pid = cli.pid;
            rt.block_on(async move {
                rt_dispatch(program, character, pid, other).await
            })
        }
    }
}

async fn rt_dispatch(
    program: String,
    character: Option<String>,
    pid: Option<u64>,
    command: Command,
) -> Result<()> {
    match command {
        #[cfg(feature = "comms")]
        Command::Comms { action } => cmd_comms(action).await,
        #[cfg(feature = "comms")]
        Command::Public { action } => public::run(action).await,
        Command::Doctor {
            probe_live,
            json: as_json,
        } => cmd_doctor(&program, character.as_deref(), pid, probe_live, as_json).await,
        Command::Pair { scopes, json: as_json } => {
            cmd_pair(&program, character.as_deref(), pid, scopes.as_deref(), as_json).await
        }
        Command::Status { shields, json: as_json } => {
            cmd_status(&program, character.as_deref(), pid, shields.as_deref(), as_json).await
        }
        Command::Events {
            filter,
            limit,
            json: as_json,
        } => {
            cmd_events(
                &program,
                character.as_deref(),
                pid,
                filter.as_deref(),
                limit,
                as_json,
            )
            .await
        }
        Command::Catalog {
            filter,
            json: as_json,
        } => {
            cmd_catalog(&program, character.as_deref(), pid, filter.as_deref(), as_json).await
        }
        Command::Render { max_s, command } => {
            let longest = Duration::from_secs(max_s);
            render::draw_for_a_while(&program, character.as_deref(), pid, longest, &command).await
        }
        Command::Call {
            command,
            arguments,
            claim,
            serve,
        } => {
            if serve {
                if command.is_some() {
                    bail!("gmind call --serve reads commands as JSON lines from stdin; omit the positional command");
                }
                cmd_call_serve(&program, character.as_deref(), pid, claim).await
            } else {
                let Some(command) = command else {
                    bail!("gmind call requires a command name (or pass --serve)");
                };
                cmd_call(
                    &program,
                    character.as_deref(),
                    pid,
                    &command,
                    &arguments,
                    claim,
                )
                .await
            }
        }
        Command::Detour {
            to,
            from,
            hook,
            max_triangles,
            timeout_ms,
        } => {
            cmd_detour(
                &program,
                character.as_deref(),
                pid,
                &to,
                from.as_deref(),
                &hook,
                max_triangles,
                timeout_ms,
            )
            .await
        }
        Command::Plan {
            missions,
            from_log,
            atlas,
            diff_against,
            out,
            json: as_json,
        } => {
            cmd_plan(
                &program,
                character.as_deref(),
                pid,
                &missions,
                from_log.as_deref(),
                atlas.as_deref(),
                diff_against.as_deref(),
                out.as_deref(),
                as_json,
            )
            .await
        }
        Command::Daemon {
            action:
                DaemonCommand::Shadow {
                    log,
                    atlas,
                    overlay,
                    duration,
                    control,
                    share,
                    json: as_json,
                },
        } => {
            cmd_daemon_shadow(
                &program,
                character.as_deref(),
                pid,
                &log,
                atlas,
                overlay,
                duration,
                control,
                share,
                as_json,
            )
            .await
        }
        Command::Daemon {
            action:
                DaemonCommand::Run {
                    stack,
                    control,
                    status,
                    atlas,
                    overlay,
                    duel_policy,
                    shields,
                    hooks,
                    detour_hook,
                    detour_hook_timeout_ms,
                    sightings,
                    render_off,
                    deadman_timeout_s,
                    fallback_cmd,
                    on_client_exit,
                    client_exit_after_s,
                    stop_only,
                    no_auto_resume,
                    log,
                },
        } => {
            cmd_daemon_run(
                &program,
                character.as_deref(),
                pid,
                stack,
                control,
                status,
                atlas,
                overlay,
                duel_policy,
                shields,
                &hooks,
                detour_hook.as_deref(),
                detour_hook_timeout_ms,
                &sightings,
                render_off,
                deadman_timeout_s,
                fallback_cmd.as_deref(),
                on_client_exit.as_deref(),
                client_exit_after_s,
                stop_only,
                no_auto_resume,
                log.as_deref(),
            )
            .await
        }
        Command::Run {
            script,
            args,
            ship,
            next,
            replace,
            allow,
            status,
            comms_config,
            roster,
            dry_run,
            allow_raw_call,
            stop_only,
            no_auto_resume,
            log,
            shields,
            max_memory_mb,
            max_turn_ms,
            json: as_json,
        } => {
            let ext_is_py = script
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("py"));
            let has_script_flags = ship.is_some()
                || next
                || replace
                || !allow.is_empty()
                || status.is_some()
                || max_memory_mb.is_some()
                || max_turn_ms.is_some();
            let daemon_running = !dry_run
                && ship.is_none()
                && daemon_status_file(None)
                    .ok()
                    .is_some_and(|p| check_daemon_health(&p, None, 15).healthy);
            let is_stack_or_plan = ship.is_none()
                && (dry_run
                    || script.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("toml"))
                    || (script.exists() && saved_plan(&script)?.is_some()));
            let use_script_runner =
                ext_is_py || has_script_flags || (!is_stack_or_plan && daemon_running);
            if use_script_runner {
                cmd_run_script(
                    &script,
                    &args,
                    ship.as_deref(),
                    next,
                    replace,
                    &allow,
                    status,
                    comms_config,
                    roster,
                    max_memory_mb,
                    max_turn_ms,
                    as_json,
                )
                .await
            } else {
                let mut files = vec![script];
                files.extend(args.into_iter().map(PathBuf::from));
                let missions = MissionArgs { files };
                let mut options = RunOptions {
                    dry_run,
                    allow_raw_call,
                    auto_escape: !stop_only,
                    auto_resume: !no_auto_resume,
                    tell: (!as_json).then_some(|line| eprintln!("{line}")),
                    ..default_options()?
                };
                if let Some(path) = shields {
                    options.limits.shield_feed = Some(Arc::new(ShieldFeed::new(path)));
                }
                cmd_run(&program, character.as_deref(), pid, &missions, options, log.as_deref(), as_json).await
            }
        }
        _ => unreachable!("offline commands are handled synchronously"),
    }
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
    client.lend_through(lease_file(&record)?);
    Ok((inst, client))
}

/// What a command that plans or flies missions goes by: the pilot's overlay, what is known of the map, and gmind comms.
fn default_options() -> Result<RunOptions> {
    let wreck_table = default_atlas_path().ok().map(|atlas| wreck_table_beside(&atlas));
    let (atlas, messenger) = (load_default_atlas().ok(), messenger());
    Ok(RunOptions { atlas, wreck_table, messenger, ..RunOptions::by(load_default_overlay()?) })
}

/// gmind comms for the steps that agree on something with another ship, where this machine has a key for it.
#[cfg(feature = "comms")]
fn messenger() -> Option<Arc<dyn gmind_mission::spar::Messenger>> {
    let (config, roster) = comms_files(None, None).ok()?;
    config.exists().then(|| Arc::new(Comms { config, roster }) as Arc<dyn gmind_mission::spar::Messenger>)
}

#[cfg(not(feature = "comms"))]
fn messenger() -> Option<Arc<dyn gmind_mission::spar::Messenger>> {
    None
}

/// The messages of gmind comms with the peers on the roster: what they signed with their keys.
#[cfg(feature = "comms")]
struct Comms {
    config: PathBuf,
    roster: PathBuf,
}

#[cfg(feature = "comms")]
impl gmind_mission::spar::Messenger for Comms {
    fn send<'a>(&'a self, to: &'a str, body: &'a str) -> gmind_mission::spar::Answer<'a, ()> {
        Box::pin(async move {
            gmind_comms::send_message(&self.config, &self.roster, Some(to), false, body, None, None).await?;
            Ok(())
        })
    }

    fn received<'a>(&'a self, from: &'a str, since_s: u64) -> gmind_mission::spar::Answer<'a, Vec<gmind_mission::spar::Received>> {
        Box::pin(async move {
            let now_s = self.now_s() as u64;
            let opts = gmind_comms::InboxQueryOptions {
                sync_first: true,
                unread_only: false,
                since_secs: Some(now_s.saturating_sub(since_s)),
                from_alias: Some(from.to_owned()),
                limit: None,
            };
            let inbox = gmind_comms::read_inbox(&self.config, &self.roster, &opts).await?;
            let signed = inbox.records.into_iter().filter(|record| {
                record.sender_verified
                    && record.direction == gmind_comms::MessageDirection::In
                    && record.alias.eq_ignore_ascii_case(from)
                    && record.created_at >= since_s
            });
            let received = signed.map(|record| gmind_mission::spar::Received { sent_s: record.created_at, body: record.untrusted_body });
            Ok(received.collect())
        })
    }

    fn now_s(&self) -> f64 {
        SystemTime::now().duration_since(UNIX_EPOCH).map_or(0.0, |since| since.as_secs_f64())
    }

    fn peer_state<'a>(&'a self, peer: &'a str) -> gmind_mission::spar::Answer<'a, Option<gmind_mission::spar::PeerState>> {
        Box::pin(async move {
            let Some(records) = gmind_comms::latest_peer_report(&self.config, &self.roster, peer).await? else {
                return Ok(None);
            };
            Ok(Some(gmind_mission::spar::parse_peer_state_records(&records)))
        })
    }
}

/// Has `flight` fly the ship on the connections that the daemon uses too, and gives the lease back afterwards.
async fn fly(
    connected: (Instance, Client),
    options: RunOptions,
    log_path: Option<&Path>,
    flight: impl AsyncFnOnce(&mut LoggingClient<Client>, &RunOptions) -> Result<RunReport>,
) -> Result<RunReport> {
    let log = log_path.and_then(|path| LogSink::spawn(path, "gmind-run").ok());
    let claims = !options.dry_run;
    let mut flown = Connections::open(connected, "gmind-cli", claims, log.clone(), DeadMan::default()).await?;
    let (signals, heartbeat) = (Some(Arc::clone(&flown.signals)), Arc::clone(&flown.heartbeat));
    let mut options = RunOptions { log, signals, heartbeat, ..options };
    options.limits.self_character_id = flown.character_id;
    let ended = flown.heartbeat.beat_while(flight(&mut flown.client, &options)).await;
    flown.close().await;
    if let Some(log) = options.log { log.flush(); }
    ended
}

/// Prints what has come of a flight of the missions in `files`.
fn print_run(files: &[PathBuf], report: &RunReport) {
    let ended = match (report.dry_run, report.failed.is_empty()) {
        (true, _) => "DRY RUN",
        (false, true) => "COMPLETED",
        (false, false) => "ENDED",
    };
    let files: Vec<_> = files.iter().map(|file| file.display().to_string()).collect();
    println!("{ended}: {}", files.join(", "));
    for change in &report.hot_reloads {
        println!("  Mission \"{}\" {}: {}", change.mission_id, change.kind, change.detail);
    }
    let is_one = report.missions.len() == 1 && report.hot_reloads.is_empty();
    for done in &report.steps {
        let whose = if is_one { String::new() } else { format!("{}: ", done.mission) };
        let detail = if done.detail.is_null() { String::new() } else { format!(" {}", done.detail) };
        println!("  [{}] {whose}{} -> {}{detail}", done.index, done.step, done.status);
    }
    if report.escapes > 0 {
        println!("The ship had to escape {} time(s) on the way.", report.escapes);
    }
}

/// Waits for a new sign of life from a running game client, for at most `longest`.
async fn wait_for_client(longest: std::time::Duration) {
    let signs = || {
        let running = instances().unwrap_or_default();
        running.iter().map(|i| (i.pid, i.heartbeat.map(f64::to_bits))).collect::<Vec<_>>()
    };
    let before = signs();
    let give_up = std::time::Instant::now() + longest;
    while std::time::Instant::now() < give_up {
        tokio::time::sleep(std::time::Duration::from_millis(250)).await;
        let now = signs();
        if !now.is_empty() && now != before {
            return;
        }
    }
}

/// To whom the owner shows the ship, and until when. Nobody sees it while the files that say so cannot be read.
#[cfg(feature = "comms")]
fn shown_to() -> Vec<String> {
    let viewers = comms_files(None, None).and_then(|(config, roster)| gmind_comms::ship_viewers(&config, &roster));
    match viewers {
        Ok(viewers) => viewers.iter().map(ToString::to_string).collect(),
        Err(err) => vec![format!("nobody ({err:#})")],
    }
}

#[cfg(not(feature = "comms"))]
fn shown_to() -> Vec<String> {
    Vec::new()
}

fn resolve_cli_mission(path: &Path) -> Result<PathBuf> {
    resolve_mission_path(&path.to_string_lossy(), None)
}

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

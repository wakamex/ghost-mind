# gmind

gmind is a cross-platform [Rust](https://www.rust-lang.org/) toolkit for playing EVE Frontier through Ghost Protocol, the game client's local [JSON-RPC 2.0](https://www.jsonrpc.org/specification) automation interface. It connects directly to the game over a Unix domain socket on macOS and Linux or a named pipe on Windows, pairs without extra companion tools, validates missions offline with a strict typed parser, and flies safe starter missions with preflight and in-flight threat checks.

## Workspace layout

- `crates/ghost-world`: shared world geometry, shadow solver, thermal model, Leap kinematics, safety certifier (`safety_filter`), local persistent spatial atlas (`atlas`), and incremental decision-snapshot replay (`decision_replay`).
- `crates/gmind-client`: registry discovery, Unix domain socket transport (4-byte big-endian length-prefixed JSON frames) and Windows message-mode named pipe transport, pairing, private token storage, `Client`, the `GhostClient` async trait, and an offline `MockClient` for tests.
- `crates/gmind-mission`: typed `Mission` and `Step` parser (bare JSON arrays, `format: 1` JSON envelopes, and strict ASCII plain-text `.gmind` files with enforced top-of-file permission blocks), target and module resolution by type or category, static linter, local private overlay (`overlay.toml`), two-phase `plan` / `apply`, priority mission stacking (`stack`), modular `exec/` executors (`nav`, `harvest`, `dock`, `combat`, `wreck`) under a continuous `ghost-world` guard loop, and long-running daemon mode (`daemon`) with reconnect backoff and external JSON plugin hooks.
- `crates/gmind`: the `gmind` command-line interface (CLI) binary.
- `missions/`: portable starter missions written without hardcoded object or module identifiers.
- `docs/tribe-mission-plan.md`: architecture plan for tribe-scale plain-text mission sharing.

## Prerequisites

- [Rust](https://www.rust-lang.org/) and Cargo (Edition 2024; tested with Rust 1.98+).
- An EVE Frontier client running under the same operating system user account as `gmind`. On macOS and Linux the game checks peer credentials on the Unix socket and silently drops connections from any other user.

## 1. Enable Ghost Protocol in EVE Frontier

1. Launch EVE Frontier and log into your character.
2. Open Settings, go to the GHOST PROTOCOL section, and accept the Ghost Protocol terms when prompted (the same controls are also available in the in-game GHOST PROTOCOL window under Access).
3. Check "Allow external programs".

Once enabled, the game client writes a registry JSON file every 2 seconds into its per-user registry directory:

- macOS: `~/Library/Application Support/frontier-client-api/registry`
- Linux: `~/.local/share/frontier-client-api/registry`
- Windows: `%LOCALAPPDATA%\frontier-client-api\registry`

On macOS and Linux the game reads `$HOME` only and does not consult `XDG_DATA_HOME`. Entries whose process is gone or whose heartbeat is older than 30 seconds are ignored as stale.

## 2. Install or build from source

Install with [Homebrew](https://brew.sh/) on macOS (`arm64`) or Linux (`x86_64`), or [Scoop](https://scoop.sh/) on Windows (`x86_64`):

```bash
brew install wakamex/tap/gmind
```

```powershell
scoop bucket add wakamex https://github.com/wakamex/scoop-bucket
scoop install wakamex/gmind
```

Prebuilt binaries for Linux (`x86_64`), macOS (`arm64`), and Windows (`x86_64`) are also published on GitHub Releases. Verify any downloaded archive before running it:

```bash
gh attestation verify gmind-vX.Y.Z-aarch64-apple-darwin.tar.gz \
  --repo wakamex/ghost-mind \
  --signer-workflow wakamex/release-actions/.github/workflows/binary-release.yml
gh release verify-asset vX.Y.Z gmind-vX.Y.Z-aarch64-apple-darwin.tar.gz --repo wakamex/ghost-mind
```

Or build directly from source:

```bash
cargo build --release
```

Run the binary via `cargo run --bin gmind -- ...` or copy `target/release/gmind` onto your `PATH`.

## 3. Verify the running client

Confirm that `gmind` sees your running EVE Frontier instance and can complete a handshake:

```bash
gmind instances
gmind doctor
```

You should see your character name, process ID (PID), heartbeat age, and the Unix socket path (or Windows named pipe). Pass `gmind instances --all` to inspect stale or dead registry entries if no live client appears, and run `gmind doctor` to check directory permissions, handshake, ping, and token setup step by step.

## 4. Pair with your character

Request a pairing token from the running game client:

```bash
gmind pair
```

EVE Frontier displays an in-game approval popup that expires after 60 seconds. Click Allow in the game. By default `gmind pair` requests the scopes `observe,nav,cargo,ship` (pass `--scopes observe,nav` for a narrower read-plus-navigation grant).

Token storage:

- macOS: mode-0600 JSON file inside mode-0700 `~/Library/Application Support/gmind/tokens`
- Linux: mode-0600 JSON file inside mode-0700 `$XDG_CONFIG_HOME/gmind/tokens` (or `~/.config/gmind/tokens`)
- Windows: sealed with [Data Protection API (DPAPI)](https://learn.microsoft.com/en-us/windows/win32/seccng/cng-dpapi) inside `%LOCALAPPDATA%\gmind\tokens` (with read fallback to `%LOCALAPPDATA%\frontier-client-api\tokens`)

Set `GMIND_TOKEN_DIR` to override the token directory. Tokens are never printed by `gmind`.

## 5. Check ship telemetry (read-only)

Read ship state, thermal status, shell injuries, vitals, nearby threats, and fitted modules without claiming a writer lease:

```bash
gmind status
```

You can also inspect the game's command catalog, run a single read-only command, or stream live Ghost Protocol events:

```bash
gmind catalog --filter temperature
gmind call get_temperature
gmind events --limit 10
```

## 6. Lint, explain, and plan a safe mission

Missions can be written as bare JSON arrays of `{"do": ...}` steps, `format: 1` JSON envelopes, or strict ASCII plain-text `.gmind` files with a top-of-file `allow` permission/scope block and bounded parameters (`missions/nearest-asteroid-shade.gmind`):

```text
mission "Nearest Asteroid Shade"
description "Fly into the anti-sun shadow behind the nearest asteroid and hold"
format 1
allow scopes observe, nav
allow actions travel, wait
param wait_s: seconds = 30 [5..180]
---
travel category:Asteroid shade
wait $wait_s
```

Check, explain, hash, or format a mission offline before connecting to the game, list every supported step kind, or export a JSON Schema for editor validation:

```bash
gmind lint --strict missions/nearest-asteroid-shade.gmind
gmind explain missions/nearest-asteroid-shade.gmind
gmind hash missions/nearest-asteroid-shade.gmind
gmind fmt missions/nearest-asteroid-shade.gmind
gmind steps
gmind steps --schema > gmind-mission.schema.json
```

`lint` refuses unknown step kinds, unknown fields, non-ASCII or Unicode bidirectional override characters, and any step whose required scopes or action exceed the top `allow` block. With `--strict`, it also rejects hardcoded ball or module IDs, raw `call` steps, and risk-override fields.

To fill in a `harvest` step, look up which asteroids carry the ore you want, and what it refines into, on the [chemistry page](https://ghost.waka.mx/chemistry/) or in [chemistry.json](https://ghost.waka.mx/chemistry.json), which holds the same data for scripts and agents. Name the asteroid type in the step, and let `yields` say how much one unit of each ore counts toward `stock`: `yields="Lampblack:863,Inkstone:49"` counts the kg of Carbon they refine into. A cut lasts `cut_s` seconds on rock: when the beam has bored through, it moves across the asteroid until it hits rock again, and later cuts start at that point. After each cut the ship takes the loose pieces of the ores that `yields` names aboard one after the other, the biggest first, because the game reels in one at a time, and counts only what the hold has gained. It leaves every other ore, so list a by-product you want as well, with worth 0 if it should not count toward `stock`. The step leaves an asteroid only when no aim at it hits, when a whole cut brought nothing you asked for, when the ship finds no way to it, or when other players are too close to it. The game lists only what the ship has a clear line to, so when the asteroids it wants are no longer listed, the ship flies back to where it last saw them; one that is not listed from there either is gone. It ends early when no hold has room for another unit, and gives the reason as `hold_full`.

Optionally sign and verify tribe missions offline with post-quantum hybrid `mldsa44-ed25519` keys (finalized [FIPS 204](https://csrc.nist.gov/pubs/fips/204/final) ML-DSA-44 + [RFC 8032](https://www.rfc-editor.org/rfc/rfc8032) Ed25519, both halves required to verify, against a local `roster.toml` with no online certificate authority):

```bash
gmind keygen --name FleetLead --role fc --out ~/.config/gmind/officer.key.json | gmind roster add --from-file -
gmind roster list
gmind sign missions/nearest-asteroid-shade.gmind --key ~/.config/gmind/officer.key.json --out shade.signed.gmind
gmind verify shade.signed.gmind
gmind verify - < message.txt
gmind diff old.gmind new.gmind
```

Signatures prove authorship only; they never bypass strict lint, the top `allow` block, your local `overlay.toml`, or `ghost-world` safety checks.

Manage your private local overlay (`~/.config/gmind/overlay.toml` on Linux, `~/Library/Application Support/gmind/overlay.toml` on macOS, `%LOCALAPPDATA%\gmind\overlay.toml` on Windows) without hand-editing TOML, then preview (or diff) what a mission will do against live space telemetry without claiming a writer lease or moving the ship:

```bash
gmind overlay init
gmind overlay show
gmind overlay add-avoid --name "Hostile Camp" --x 12000 --y 0 --z 0 --radius 25000
gmind plan missions/nearest-asteroid-shade.gmind --param wait_s=20 --out run.plan.json
gmind plan missions/nearest-asteroid-shade.gmind --param wait_s=45 --diff run.plan.json
```

You can also run a quick one-step preview with `gmind run --dry-run missions/nearest-asteroid-shade.json`.

## 7. Import private mission packs (`.zip`, private git repo, or folder)

Keep private tribe missions, personal routes, and overlays outside the public `ghost-mind` repository by importing a pack into your per-user missions directory (`~/.config/gmind/missions` on Linux, `~/Library/Application Support/gmind/missions` on macOS, `%LOCALAPPDATA%\gmind\missions` on Windows; override with `GMIND_MISSIONS_DIR`):

```bash
gmind pack import tribe-missions.zip
gmind pack import git@github.com:your-org/private-missions.git
gmind pack import /path/to/local-missions
gmind pack list
gmind pack list --dir tribe-missions.zip
```

`gmind pack import` rejects zip-slip path traversal, strips a single wrapper folder (such as GitHub's "Download ZIP" root directory), updates an already-imported git pack with `git pull --ff-only` using your existing git/SSH credentials, and prints strict lint plus officer signature status for every mission. Once imported, you can reference missions by short name (`<pack>/<mission>` or unique `<mission>`) in `explain`, `lint`, `plan`, `run`, `verify`, and `stack add`:

```bash
gmind explain tribe-missions/my-mission
gmind plan tribe-missions/my-mission --out run.plan.json
gmind apply run.plan.json
```

## 8. Fly the starter mission

When `gmind status` reports `Preflight: SAFE` and `gmind plan` shows the expected target asteroid and shade point, apply the exact saved plan (or run directly):

```bash
gmind apply run.plan.json
```

`gmind plan` and `gmind apply` enforce pre-apply checks: they verify the plan's SHA-256 hash, confirm your ship state and local overlay have not drifted, reject missions that end sunlit with no certified shade or dock cover, reject cargo-collecting missions that exceed available hold capacity, and reject missions requiring more Thermal Salves than currently aboard. On `apply`, `gmind` claims the character's writer lease, executes the previewed steps under continuous threat and heat monitoring, and releases the writer lease on exit.

## 9. Stack prioritized missions (background craft beside foreground flight)

Run multiple missions together with explicit priorities (`P1` beats `P2`; `P0` safety always preempts everything) without splicing files or restarting a mission to queue a craft batch:

```bash
gmind stack explain \
  --mission 1:missions/nearest-asteroid-shade.gmind \
  --mission 2:missions/craft-salves.gmind
gmind stack plan \
  --mission 1:missions/nearest-asteroid-shade.gmind \
  --mission 2:missions/craft-salves.gmind \
  --out stack.plan.json
gmind stack apply stack.plan.json
```

You can also keep a persistent `stack.toml` manifest with `gmind stack add stack.toml --priority 2 missions/craft-salves.gmind` and `gmind stack remove stack.toml <id>`, or run `gmind stack run stack.toml` to watch `stack.toml` live between steps so hot-added background missions join without restarting or dropping the writer lease. To fly one step by hand while the daemon runs, give `stack add` the step instead of a file, as in `gmind stack add stack.toml --priority 1 --step creche_exit`: a line of a plain-text mission or a JSON step object, and more than one `--step` for a sequence. The daemon flies it as soon as the step under way is done and before every mission with a larger number, and `gmind daemon status` shows how it ended. What is added this way next takes its place. Background `craft` jobs start asynchronously before foreground travel or harvest steps and collect ready output automatically; when two missions contend for the writer lease, hull, printer/refinery machine, capacitor, or material, the higher priority wins and the conflict resolution is shown in `stack explain` and `stack plan`.

## 10. Long-running daemon, shadow observer, emergency controls, and plugin hooks

For unattended flights, `gmind daemon run` runs a single-owner tick-driven arbiter controller with automatic client reconnect, live `stack.toml` and `overlay.toml` hot-reload, idle fuel and power protection, and level-triggered state persistence (`daemon_state.json`):

```bash
gmind daemon run --stack stack.toml --overlay overlay.toml --log watch.ndjson
gmind daemon status --log watch.ndjson --max-stale-s 20
gmind daemon park --reason "emergency hide"
gmind daemon park --clear
gmind daemon swap --wait --replace /path/to/new-gmind --verify
gmind daemon stop --reason "done for tonight"
gmind update --check
gmind update --edge --verify
gmind doctor --probe-live
```

Daemon architecture:

- Pipe 1 (read-only subscribed event stream) forwards game events (`game_message` combat hits, `attacked_by`, `locked_by`, `hull_low`, `fuel_low`, `industry_job_ready`, `object_added`, `object_removed`, `dock_changed`) into lock-free signals and wakes the owner loop in under 1 ms on urgent events (with a 1-second tick backstop).
- Pipe 2 (dead-man lease watchdog) renews the 30-second writer lease, if the daemon holds it, every 4 seconds (`MissedTickBehavior::Delay`) only while the owner loop's heartbeat is fresh (< 10 seconds old). The owner loop beats it in every step, whenever an answer of the game, an event or the end of a wait wakes it, so only a loop that hangs goes silent. A call that the game holds does not silence it: the log names it every 2 seconds for as long as it is open (`slow_answer`), and each has a time limit, the game's own for the command (10 seconds for most, 40 for a jump) and 5 seconds more. Without an answer by then the session ends, and the daemon connects again. If the owner loop or `watch.ndjson` goes silent past `--deadman-timeout-s` (default 20 s), Pipe 2 proactively releases the writer lease and spawns `--fallback-cmd CMD` detached so a standby guard can take over immediately. After a client freeze and re-claim (`control_required`), the owner loop forces one observe-only tick before issuing any mutating command. A session that has lost the lease ends, and the next one claims it again when it has to act.
- Pipe 3 (single-owner arbiter loop) executes every tick in strict order: Observe (4 core reads every second, the temperature when it can have changed, and staggered secondary reads, about 5 to 6 requests a second in all, per-system cached static occluders/suns/modules, and batched 3D player positions skipping unpiloted and own-character parked hulls) -> P0 Safety Shield (non-blocking `EscapeMode` re-evaluated every tick against `ghost-world::safety_filter::chain`) -> P1 Emergency Park (`gmind daemon park`), Manual Stop (`gmind daemon stop`), and Fuel/Power Watch (auto-refuels from cargo fuel below 150 kg, restores `set_ship_power` when unpowered, and emits `decision/fuel_low` below 500 kg bay plus cargo reserve) -> P2..PN prioritized goals arbitrated per resource slot (`HullMotion`, `MinerOrWeapon`, `CastSlot`, `Printer(key)`, `CargoTransfer`, `ShipSystem`) so foreground flight and background printer crafts run concurrently.
- Work by hand beside the daemon: the daemon holds the writer lease only while something is under way, that is a mission, an escape, or a flight that one of them began. At rest, and during a mission that only crafts or waits, other programs can act on the ship by single calls, such as `gmind call board_ship '{"ball_id": "..."}'`, or you in the game's window, while the daemon goes on reading, logging and watching for danger, also after you board another ship. When it has to act, for instance to flee, it claims the lease first and other programs are refused with `control_busy`. If another program holds the lease at that moment, the daemon asks again every second, and the log names the holder (`lease`). The game ends a flight together with the lease it was ordered under, so order flights without `--claim`.
- In danger, a ship that cannot move, as while its Displacement Shield is up, stays where it is, because the game refuses every flight. The log says so (`held_still`), and the lease stays free for you.
- `gmind daemon park` preempts and clears all active missions, flies or casts to the nearest certified shade, and holds stationary in shade (`parked_in_shade`) across reconnects until cleared (`gmind daemon park --clear`) or stopped.
- `gmind daemon swap` waits until P0 safety is nominal and no non-idempotent intent is in flight, flushes `daemon_state.json` and `atlas.json`, releases the writer lease, and exits with code 0 so the binary can be replaced (including on Windows) and relaunched cleanly. Passing `--replace PATH` (optionally with `--verify` for a read-only pre-swap shadow and wire-replay check) waits for exit, saves `<target>.bak` for rollback, replaces the binary atomically, and relaunches with the launch arguments recorded in `daemon.status.json`.
- `gmind update` checks for or downloads a SHA-256 verified binary from the latest GitHub Release (or `--edge` for the latest passing `main` CI artifact via `gh`) and hands it straight to `daemon swap --replace`.
- `gmind doctor --probe-live` runs a strictly read-only patch-day wire-schema probe across the core telemetry endpoints and flags missing required fields or newly added vitals keys before flying any mission.
- `gmind daemon status --log watch.ndjson --max-stale-s 20` acts as a host-watcher health gate, exiting 0 only while the daemon is active and both status and log are fresh, and exiting 1 when stopped or stale.
- `--render-off` stops the client from drawing the game world, once after each connection, because a client that starts again draws again. That saves one or two processor cores on a computer where only programs play. The pairing needs the `ui` scope (`gmind pair --scopes`); a refusal is only logged.
- `--on-client-exit CMD` (with `--client-exit-after-s`, default 15 s, 120 s cooldown) invokes a configurable relaunch command when the game client pipe remains lost beyond the short reconnect window.

To test configuration, overlays, and safety parity side-by-side without claiming a writer lease or moving the ship, run read-only shadow mode:

```bash
gmind daemon shadow --log shadow-watch.ndjson --overlay overlay.toml --duration 120
gmind replay --logs shadow-watch.ndjson --zero-diff
```

`gmind replay --wire --overlay overlay.toml --logs watch.ndjson` runs the decoders, the safety chain and the rule about other players over an old log. It lists each visit by other players: when it began, how long it lasted, the highest chance of dying, whether the ship leaves, and who could have hit it. For a ship that leaves, it also tells how far aside it goes and whether it could go on cutting its rock from a safer side, as far as the log tells where everyone was.

To be told of something instead of looking for it, `gmind when` follows the log. It asks the game for nothing, works on any machine with a copy of the log that grows, and goes on when the daemon or the game client hangs or restarts:

```bash
gmind when --log watch.ndjson --raider-within 45 --hold "Pyroxenite=60" --nothing-cut-for 3
gmind when --log watch.ndjson --mission mine --first-cut --within 240 --tell "notify-send gmind"
gmind when --log watch.ndjson --player-within 100 --repeat --tell "notify-send gmind"
```

- It prints one line and ends when the first of its conditions comes true: `--raider-within KM`, `--player-within KM`, `--hold ITEM=AMOUNT` (repeatable), `--nothing-cut-for MINUTES` in a harvest, `--first-cut`, `--in-system NAME` once the system has loaded, or `--mission-done`. Only what the daemon writes after the start counts.
- It also ends when nothing more can come of it: the mission is done, has failed or was replaced, another program has taken over the ship, or nobody has written to the log for 5 minutes. The line then says what is missing and by how much, the last step of the mission and how long ago it began, the system that the ship is in and for how long the game has given it no position there, as while a system loads, and how old the newest line of the log is. The exit code is 0 only when a condition came true.
- `--within SECONDS` is for what you expect: a hold, a first cut, a system or the end of the mission. When that time is up on the clock, the command ends in the same way, even if the log stands still. `--tell` then runs only if the expected has not happened.
- `--mission ID` names the mission, by its id or the part of it before a dash. Give it when you launch the mission along with this command, because the one before it may still be flying. If the last one of that name was over before the start and no other has begun 30 seconds later, the command says when and how that one ended, and ends too. Without a name, the mission is the one under way at the start, or else the next to begin.
- With `--repeat` it goes on until the mission ends and prints a line for each change in raiders or other players that calls for a decision: one that is new, has come twice as near, has locked the ship, attacks it, or has been gone for a minute. A lock or an attack is told at once, anything else at most once a minute, together. A neighbour that stays parked is told of once.
- `--tell CMD` also runs a command for each line, with the line as its last argument.

Private pilot intel, tiered threat rules, and custom routing stay outside the repository via local configuration and external hooks:

- `overlay.toml` supports `preferred_ship_name` (optional startup hull rename), `avoid_zones`, `avoid_pilots`, `avoid_systems`, and `[[pilot_profiles]]` entries (`name`, `tier` = `hunter | opportunist | armed_unknown | neutral`, `cast_ability` = `casts | non_caster | unknown`, optional `parked_radius_m`), hot-reloaded on mtime changes when passed via `--overlay FILE`. No step flies, casts or goes looting to a place inside an avoid zone, and a `wreck_round` with a lookout in one does not start; escapes and the way home go wherever they have to. Listed pilots are treated by their tier only while distance decides about other players, as described under Safety checks.
- `[creches."TYPE"]` in `overlay.toml` tells the `creche_exit` step where to fly inside a structure of that type name: `hull` names three boxes of its collision hull that lie far apart (`number` in the `boxes` that `get_collision_shapes` lists, and `centre`), `way_in` lists the points to fly by until one of the Keeper's Assemblies is in sight, and `way_out` the points from there by the Fueling Docks to the outside, all in one frame of your choice. The ship flies straight from each point to the next, so nothing may stand between them. gmind finds the three boxes in the copy around the ship and carries the points over. Without an entry the step goes by what the tutorial marks.
- `gmind-weapons.json` beside `overlay.toml` says what other players shoot with, and is read again when it changes: `{"pilots": {"Example Pilot": {"Cutting Laser": 2, "Long Gun": 1}}, "lens": {"Example Pilot": [0.9, 0.04, 0.03, 0.02, 0.01]}, "leap_mps": {"Example Pilot": 2078}, "laser_hit_s": [0.39, 0.45, 0.52], "weapons": {"Long Gun": {"range_m": 40000, "speed_mps": 5000, "damage_by_s": [300, 300, 300, 600]}}, "unknown": [[0.8, 1], [0.15, 2], [0.05, 4]]}`. `pilots` gives, by exact name, how many of each weapon fire as one, `lens` the odds of the five laser lenses from weakest to strongest, `leap_mps` the top speed of their Leap (0 without one), `laser_hit_s` the least, usual and most seconds between the hits of a Cutting Laser, which depend on how it was crafted, `weapons` the range, shot speed and damage by second of anything other than a Cutting Laser, and `unknown` the odds of one or more linked lasers on a ship that is not listed. A running daemon that cannot read a new version keeps the last good one and logs `overlay_refused`.
- `--hook EVENT=CMD` passes daemon lifecycle and safety events (`contact_open`, `guard_escape`, `park`, `fuel_low`, `deadman`, `client_exit`, `stack_complete`, `reconnect`, `swap`, `stop`, or `*`) as JSON on stdin to external alarm or notification scripts.
- `--detour-hook CMD` lets a local collision or octree router answer `DetourQuery` JSON on stdin (`{"solar_system_id", "from", "to", "ship_radius_m"}`) with `DetourReply` JSON on stdout (`{"kind": "clear"}`, `{"kind": "leap_via", "point": [x,y,z]}`, `{"kind": "rock_path", "waypoints": [...]}`, or `{"kind": "shut"}`), enforced with a configurable `--detour-hook-timeout-ms` limit (default 1500 ms) so a hung helper never stalls the controller. When a `route` step has a large structure around it, the query also holds `surroundings`: `objects` as `list_collision_objects` lists them, and `samples` with the reply to `get_collision_shapes` (`max_triangles` 100) for each large one, in metres from the ship at rest in `from`. The hook then has 60 s to plan a way through the inside, and the ship flies straight from one point of a `rock_path` to the next, turning within 18 m of each. A step that is told `shut` ends with an error, and after `clear` the game steers.

## Safety checks and current limits

gmind uses the shared `ghost-world` safety certifier, thermal model, exact collision-hull shadow solver (`get_collision_shapes` + `ghost_world::shadow`, with analytic sphere fallback), and decision replay crate. `cast`, `jump`, and `harvest` steps are certified through `ghost-world::safety_filter` before acting (checking thermal/salve margin for casts and beam-corridor clearances for mining). A module that the generator cannot feed trips the main breaker as it comes online, which takes the Leap and everything else down, so gmind compares the module's Powergrid Usage with what the generator has left before it fits one or brings one online. A hot hull lowers what the generator gives: `install`, `install_exterior`, and `set_module_online` wait as long as cooling brings more power, and otherwise fail with the numbers. During execution, the guard loop evaluates `ghost-world::safety_filter::chain` continuously: if a contact opens, it restores ship power if disabled (`set_ship_power`), cancels active casts/docking (`cast_abort` / `cancel_docking`), wraps Thermal Salve or Psyche Inoculation as needed, and runs the highest-ranked `ghost-world` backup plan (300 Gm cold open-space cast or `cast_away` when extreme heat or lack of Leap-reachable shade makes casting safer, or Leap-assisted `Shade` / `AwayThenShade` flight), unless `--stop-only` is passed. Recoverable heat, strain, or corruption escapes cool in shade until the safety chain closes and automatically resume the interrupted step (disable with `--no-auto-resume`), and so does stepping aside from other players, as described below; hull damage and hostile attacks make the ship escape and drop the mission. Long flights and wait loops renew held writer leases every 45 seconds. Pass `--log watch.ndjson` to `run`, `apply`, `stack apply`, or `stack run` to record replayable telemetry and `psf_snapshot` decisions, and verify them offline with `gmind replay --logs watch.ndjson --zero-diff`. Your optional local overlay (`overlay.toml`, never touched by mission import) can add tighter clearance/shell limits, forbidden solar systems, hostile pilot names, and avoid zones; it can only tighten safety, never loosen it.

- Other players are a reason to leave when the ship might not get away in time if they all attacked at once. No distance is a limit of its own: those whose weapon reaches the ship open fire at once, and the others Leap toward it at their own speed and fire from the edge of their reach. The ship notices a hit after 1 s or an approach after 2.5 s and starts its Leap 3.6 to 15.8 s after the order, as in 21 measured starts. gmind counts every hit as landing and leaves when the chance of dying before the ship is out of their reach is above 10%. A pilot missing from `gmind-weapons.json` counts as flying with two plain Leap Boosters and firing Cutting Lasers, which reach 12 km, and one such ship in six as firing two or four at once. With 2,100 hull points and two Twin Boosters, a ship stays beside one unknown player and leaves two. It leaves at any distance when someone attacks or locks it. After a landing the game holds the ship for 7 s on average, whether it leaves or stays, so that time does not count. `gmind status` prints the numbers, and the log gets them as a `group_fire` decision when the verdict changes.
- A ship that has to leave other players goes aside by Leap, 54 to 288 km, to a place where none of them could hit it, and goes on with its mission from there. It leaves the area by cast, which ends the mission, when someone attacks or locks it, or when it has too little charge to get out of their reach.
- The same chance of dying decides where the ship works. `harvest`, `take_nearby`, `loot_nearby` and `wreck_round` go to a side of their object where the players around are no reason to leave. When there is none, they leave the object out and say why. `travel` refuses a place that the ship would have to leave, and the daemon does not send it to shade beside such players.
- A `harvest` does not start with a raider within 45 km, and leaves by cast for one that comes this near before the first cut: raiders make for a ship that has just landed, and are there before it has any ore. The mission ends with the raider's name and distance. Once the laser has begun to cut, the ship leaves only for a raider that attacks or locks it.
- Distance decides instead while the Leap cannot get the ship away: it is offline or has no booster or fuel, the ship is docked or docking, or the capacitor holds less than 40 MJ. A player within 25 km is then a reason to leave, except parked ships a step accepts with `parked_ok`. In `overlay.toml`, `parked_ok = false` or a `min_player_clearance_m` above 25,000 makes distance decide at all times.
- Preflight refuses to start if the ship is not in space, the players around it are a reason to leave, any ship is targeting or attacking you, or shell injuries exceed 30.
- In-flight monitoring cancels any active mining beam or cast plot if the players around the ship become a reason to leave, anything targets or attacks you, hull damage increases, or internal temperature comes within 50 K of overheat while sunlit, then steps aside from players who do not attack, or runs the `ghost-world` guard escape. It resumes the step after stepping aside and after cooling down from heat or strain, unless `--no-auto-resume` or `--stop-only` is passed.
- A Leap pushes the ship along its nose, so long travel and escapes first turn the ship toward the target, then hold one Leap and let it go in time to coast the rest. Right before a Leap starts, the ship looks along its nose as far as the leg goes, at most 50 km. When something is in the way, it turns to the free direction nearest to the one it wanted and Leaps there, or the game flies it around. Travel refuses a point more than 2,000 km away, which needs a cast first, and fails the step when it ends short of its target, as when the game finds no way around something. Every step that goes to a far object Leaps most of the way. A `travel` with `shade` goes to the shaded side of its object, and when the object is in the way, the Leap passes it at 1 km. A `wreck_round` casts to any lookout, wreck or `return_to` farther than `cast_over_m` (370 km by default).
- A cast takes about 160 kg of fuel at any distance, so a `cast` to a point less than 12 km away is flown instead. A cast that our own Locus (a module that catches casts landing near it) catches has arrived: the game sets the ship down about 5 km in front of the ship that carries the Locus, however exact the aim was. Someone else's Locus may be a trap, so a cast that one catches ends the mission with `caught by a Locus that is not ours`. The game does not say whose it was, and gmind goes by the nearest ship.
- A `laid_cast` lays three Cast Torches from the hold round the ship and casts from them, to another star (`system`) or to a `point`. It takes no fuel and reaches much farther than a fitted cast, but comes down about four times as far off its aim as the game quotes. So the step refuses, before it lays anything, when the ship would come down inside the target system with a chance of less than 95%, or when there would be no way back: no route of Stargates that the game knows, no three more Torches that would hit this system as surely, and the target is not the home system. For a system the pilot has not been to, the mission has to give the size in light seconds (`size_ls`), because until then the star map shows only a guess, which was 2 and 14 times too large for two systems. Once the pilot has been there, the number on the map counts. The Torches take every ship that lies completely inside their ring, and leave one that reaches out of it. A ship within 500 m therefore has to be named in `along`, and when a named one did not come along, the mission ends and says so. A hull merged to the ship is part of it and needs no name. When something is in the line of the cast, such as the Stargate the ship has just come through, the ship flies 50 km aside first, twice at most. The step refuses when the line is blocked from there too, and does not fly aside when a hull is named in `along`, because that would stay behind. The capacitor is empty after the lay, so the ship cannot Leap away for a while. When a cast to another star misses it, the step fails at once, and the daemon tries it again from where the ship came down, with three more Torches.
- A `laid_cast` to a `point` may also go into the Caustics, the empty space beyond a system's edge. A system ends 2.5 times as far from its star as its outermost Stargate, and a ship that comes down beyond that is in a place of its own with a number for a name, which no Stargate leads to or from. So the step refuses such a point, and one so near the edge that the ship might come down beyond it, unless three more Torches are aboard for the cast back. From out there, as from any system without Stargates, a `laid_cast` goes to every system that it hits surely enough. In case the star map has no answers there, give the `system` of that cast as a number, with its `size_ls`.
- A `wreck_round` scans at each lookout and loots what it found there, nearest first, before it goes on to the next. A scan may show a wreck for only 3 s, so the round looks the moment something comes into view and goes by the place it saw. A cast takes about the same fuel at any distance, so a wreck farther than `cast_over_m` waits until the last lookout has been scanned, and then the most valuable goes first. It also loots dead raiders within 40 km. It visits each wreck once, and leaves what it threw out to make room where it is. A Leap to a wreck ends within loot reach, aimed to pass 1 km beside it, when `--detour-hook` reports the way clear; otherwise it ends about 4 km out and the ship flies the rest.
- A `jump` goes to a gate more than 12 km away by Leap. When `--detour-hook` reports the way clear, the Leap passes 2 km beside the gate's ball, whose size the game tells, and the ship jumps while it still coasts, about 7 s after the Leap. Otherwise the Leap ends about 4 km out and the ship flies the rest, which takes about a minute.
- `gmind` does not fight; it escapes to shade and returns control to you.
- `gmind run` refuses risk-override fields and refuses raw `call` steps unless `--allow-raw-call` is passed explicitly.
- Pass `--scopes observe,nav,cargo,ship,industry` to `gmind pair` if you plan to run `harvest` or `craft` missions.
- The macOS Unix socket transport follows the client's documented 4-byte big-endian framing and registry layout, tested locally against a framed Unix socket test server; verify `gmind instances` and `gmind status` first against a live macOS client before flying.

## Development checks

```bash
cargo build --workspace --all-targets
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo run --bin gmind -- lint --strict missions/nearest-asteroid-shade.json
cargo run --bin gmind -- lint --strict missions/nearest-asteroid-shade.gmind
cargo run --bin gmind -- lint --strict missions/mine-and-shade.gmind
cargo run --bin gmind -- lint --strict missions/craft-salves.gmind
cargo run --bin gmind -- lint --strict missions/seek-shade.json
cargo run --bin gmind -- lint --strict missions/recharge-in-shade.json
```

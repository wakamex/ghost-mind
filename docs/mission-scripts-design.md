# Embedded Python mission scripts in gmind: design, tradeoffs, and rejected paths

## 1. The answer

gmind keeps safety, flight control, and single-action steps compiled in Rust, and moves mission flow, branching, retries, and waiting into embedded Python scripts executed by Monty 1.7.0 inside a separate child process of the same binary.

The boundary follows one rule: something stays compiled if it must run when no script is alive, must react within a step, enforces the ship owner's limits, or completes one physical action with the game. Everything else is script.

| Layer | Where it lives | What it owns |
|---|---|---|
| Guard, helm, escapes, heat, shield, emergency refuel, single steps | Compiled in the daemon | Survival, sub-second reactions, owner limits, physical game actions |
| Preflight checks of fuel, materials, hold room, avoid zones, and rights | Compiled in the daemon | Checked on every `fly(...)` order before step 1 |
| Sequence between steps, retries, loops, field choice, waiting | Embedded Python script (`gmind run`) | Decisions across orders via `fly`, `see`, `sleep`, and `args` |
| Shared flights to another player's ship | Script on caller, typed JSON steps over comms | Zero remote code execution on the pilot's PC |

Measurements below are labelled as measured where counted from logs, benchmarks, or code, and judgement where they reflect an architectural call.

## 2. Why the old mission format broke

Before this switch, a gmind mission was a flat list of 52 typed step kinds written in either JavaScript Object Notation (JSON) or a custom plain-text syntax (`.gmind`), surrounded by a hand-authored `allow` capability block, typed `params`, `requires`, and saved plan files. Around those sat roughly 13,900 lines of format, parsing, linting, planning, packing, and stack code (`mission.rs` alone was 4,301 lines).

Measured usage over 9 days of live operations and 1,048 mission files showed two opposing pressures pulling that design apart:

- Logic had begun creeping into the declarative format. Mission-level `repeat` with stop conditions, `wreck_round` repeat timing, `go_home.if_below_kg`, and 38 options on `kite_drill` were turning a data format into an ad-hoc Domain-Specific Language (DSL).
- Meanwhile, callers were already writing Python around the outside. Across 2,508 mission commands in 9 days, 1,004 (40%) generated mission JSON with Python inline, 1,033 (41%) inspected the outcome in the same command, and 323 (13%) wrapped launches in shell loops or conditionals.
- The old format's friction showed up directly in refusals and opaque failures. Nine days produced 116 unknown-field or unknown-step refusals, 34 refusals from hand-written `allow` blocks omitting a capability that gmind could already derive from the steps, and 17 missing-field refusals. Worse, 366 of 446 recorded mission failure codes collapsed into the same catch-all `execution_error`, leaving callers unable to branch reliably on why a step failed.
- Most of the format surface went unused. Out of 1,048 mission files, only 2 used `params`, 0 used mission-level `repeat`, and 0 commands used `if_below_kg`.

An earlier design stopped at stripping the JSON format and keeping ordinary CPython outside gmind on a control host. That approach was discarded because it rested on a setup-specific premise: that every user runs a separate Linux server with Python installed. gmind is a public standalone tool distributed as a single executable for Windows, macOS, and Linux. If a pilot downloads one binary, the scripting layer has to ship inside that binary with nothing else to install.

## 3. How the chosen design works

### One binary, two processes

`gmind run SCRIPT [--ship NAME] [--next | --replace] [--allow attack-player] [ARGS]` runs the Python script through the `monty` 1.7.0 crate in its own Operating System (OS) process beside `gmind daemon run`, never inside the daemon process.

Measured before implementation: `monty` 1.7.0 compiles on Rust 1.98 in 1 minute 50 seconds from scratch, adds 217 crates and roughly 13.8 MB stripped (on top of gmind's ~40 MB binary), executes a full multi-step script in 1 to 2 ms including parsing, and crosses the host-call boundary in about 3 microseconds. Endless loops stop at the compute-time budget between host calls, recursion stops at depth 1,000, and scripts have no filesystem, network, or module access beyond what gmind hands them.

One critical detail surfaced during implementation: Monty's `ResourceLimits::max_memory` setting is silently unenforced unless the binary installs and arms `monty-alloc` as its `#[global_allocator]`. Installing `monty_alloc::LimitedAllocator` in `gmind` and arming it exclusively inside `gmind run` (never inside `gmind daemon run`) enforces a real hard memory ceiling across Windows, macOS, and Linux while ensuring a memory bomb, stack overflow, or allocator abort in a script can never take down the daemon guarding the ship.

### Four script primitives and typed outcomes

A script receives four names plus step constructors derived directly from gmind's canonical `STEP_DOCS` table:

- `fly(*steps)`: submits one or more typed steps to the daemon. The daemon checks the whole step list before step 1 (lint, avoid zones, requirements, rights, and fuel advisories) and executes it even if the script process dies mid-flight. `fly` returns a `Trip` with `state` (`done`, `failed`, or `refused`), `done`, `reason` (drawn from a single tested list of machine-comparable codes in `REASON_CODES`, including `nothing_to_harvest`, `hold_full`, `missing_materials`, `low_fuel`, `in_danger`, `ship_claimed`, `claim_lost`, `owner_stopped`, and `outcome_unknown`), `text`, `step`, and `detail`. Unknown step names or fields are refused with the valid options.
- `see(what)`: read-only query of `ship`, `hold`, `surroundings`, `machines`, `sections`, or `recipes`. `flight_step: true` in the answer for `ship`, and in the `start` record of the log, says that the ship takes the `flight` step. `recipes` queries `list_industry` and `list_recipes` on the ship's fitted facilities and returns `{"recipes": [...]}` with `facilities`, `inputs_per_run`, and `outputs_per_run` normalized. `sections` answers from the last list right after a detach, and right after a merge or a delivery it fails until the game has listed the new hull, which takes up to a minute.
- `sleep(seconds)`: pauses execution without consuming compute budget while keeping the ship claim alive.
- `args`: caller-supplied arguments, keeping pilot-specific coordinates and rules out of reusable scripts.

```python
trip = None
for field in args["fields"]:
    trip = fly(cast(point=field), harvest(kind="Spar"), flight(to="home"))
    if trip.reason != "nothing_to_harvest":
        break
if trip and not trip.done:
    home = fly(flight(to="home"))
    raise RuntimeError(f"{trip.reason}; way home: {home.state}")
```

`harvest` fails explicitly with `nothing_to_harvest` when a cut brings zero wanted stock aboard, and a flight home ends immediately as `done` when the ship is already at home, so the pattern above neither loops blindly nor strands the ship.

### Exclusive ship claims, heartbeats, and background machines

From its first hull-moving `fly(...)` call until exit, a script holds an exclusive claim on the ship, and the ship rests under guard between orders.

- Contention: a second script is refused with `ship_claimed` by default, waits its turn with `--next`, or evicts the current holder with `--replace`.
- Background work: orders composed entirely of machine-only steps (`craft`, `finish_orders`, `load_charge`) without combat overrides acquire no ship claim and run concurrently on their own machine slots beside flight.
- Owner authority: stacking a local mission in `stack.toml` or stopping the daemon immediately evicts any script claim with `owner_stopped`; the evicted script is terminated and never flies over the owner's orders.
- Sleep and lapse: the runner process sends periodic heartbeats to the daemon while Python sleeps or computes, so an hour-long `sleep` keeps the ship without tripping any limit. Only a dead process or a severed link falls silent. After 5 minutes of silence with no active order under way, the claim lapses. If the script returns after a lapse and nobody else flew the ship, it reclaims cleanly; if another holder flew meanwhile, it exits with `claim_lost`.
- Repeating `wreck_round`: a single `wreck_round(repeat=True)` call places the repeating round on the daemon stack and returns immediately; the round runs only while no script holds the ship, and while a round is actively flying another script must use `--next` or `--replace`.

### Order IDs and restart survival without snapshots

Every `fly(...)` call carries a unique `order_id`. Before running step 1, the daemon persists the order and active claim to `daemon_state.json`, and persists every terminal `OrderOutcome` there across restarts.

Because `gmind run` lives in a separate process from `gmind daemon run`, killing or live-swapping the daemon binary during an order or between two orders does not kill the script. The restarted daemon finishes the persisted order at its current step, and the surviving script re-polls the same `order_id` and receives the exact stored outcome. For irreversible cost-incurring actions, the daemon persists a write-ahead `in_flight` marker before dispatching the call: if the daemon dies right after `start_job` is accepted, the restarted daemon detects the live job on the printer and adopts it rather than starting a second job; if it dies mid-way through a non-idempotent step such as `can_put` or `laid_cast`, the restarted daemon ends the order with `outcome_unknown` instead of acting twice.

One implementation detail proved important under live timing: Inter-Process Communication (IPC) polling must not wake the daemon's 1-second game observation loop early, or high-frequency polls trip the game client's rate limit. `Poll` requests therefore inspect persisted `daemon_state.json` directly while a multi-minute flight or harvest step is executing, avoiding both rate-limit spikes and IPC timeouts.

### Remote flights over comms remain data

When running against another player's ship (`gmind run SCRIPT --ship NAME`), Monty executes strictly on the caller's machine. Each `fly`, `see`, `heartbeat`, and `release` travels over `gmind-comms` as a typed `Order::Script` message carrying plain JSON step data. On the receiving PC, the owner's daemon applies strict lint, clamps `allow_rights` strictly to the owner's `[[shares]]` grants, and enforces local `overlay.toml` limits. A dropped comms link behaves identically to a daemon restart: the ship finishes the in-flight order and rests under guard while the caller reconnects and polls the same `order_id`.

### Deletions made in the same cut

To avoid maintaining two mission models side by side, the cut deleted `.gmind` plain-text syntax and `gmind fmt`, `params` and `--param`, mission-level `repeat`, `go_home.if_below_kg`, and hand-authored `allow` blocks. Legacy files containing `allow`, `params`, `repeat`, or `.gmind` syntax are refused at load time with an explicit migration error rather than silently stripped. Capabilities are derived directly from the steps and checked against `--allow attack-player` locally or owner grants over comms. Bundled missions were converted to `.py` scripts and clean `.json` step lists.

## 4. Tradeoffs accepted

- Larger binary and dependency tree: embedding Monty 1.7.0 adds ~217 crates and ~13.8 MB stripped to gmind. We accepted this cost so every user on Windows, macOS, and Linux gets one self-contained download with zero external Python setup.
- Per-order preflight instead of whole-script preflight: every `fly(...)` call is checked in full before step 1 (fuel advisory, materials, hold room, avoid zones, requirements, rights), and nothing a script does can weaken the guard or owner limits. What is no longer promised is a static total of fuel or cargo across a branching script before line 1 runs, or a guarantee that a script terminates cleanly.
- Two-process IPC and persisted state: keeping the interpreter out of the daemon adds file-based local IPC, `Order::Script` over comms, `order_id` outcome retention, write-ahead `in_flight` markers, and claim epochs. This is more moving parts than an in-process call, accepted to isolate the ship guard from interpreter crashes and to let scripts survive daemon binary swaps.
- Monty 1.7.0 Python subset limits: scripts get standard Python control flow, functions, dicts, lists, and f-strings, but not CPython's standard library, external packages, or 1.8-beta features such as `@property`. That restriction is also part of the sandbox.
- Hard break on legacy mission files: refusing old `.gmind` files and `allow` blocks forces existing operators to clean old files and stacks once during the switch. Keeping backwards compatibility would have kept 3,000+ lines of parser and permission boilerplate alive indefinitely.

## 5. What was decided against and why

| Alternative considered | Why it was rejected |
|---|---|
| Extending the declarative JSON/DSL format with conditionals and bounded repeat blocks | Grows an ad-hoc language inside Rust (`mission.rs` was already 4,301 lines), still cannot give whole-mission static totals once branching exists, and leaves inline Python generation and field typos unsolved. |
| Keeping plain CPython outside gmind | Fits a single Linux control server well, but breaks gmind's standing as a single-binary tool for pilots on Windows, macOS, and Linux who do not have Python or a shared host. |
| Running Monty in-process inside `gmind daemon run` | Monty does not guarantee safety against stack overflows or allocator aborts in-process, and arming `monty-alloc` globally inside the daemon would let a runaway script abort the process holding the game lease and guarding the ship. |
| Monty execution snapshots and deterministic replay across daemon restarts | Snapshots are not guaranteed to survive minor Monty releases, edited scripts cannot resume an old snapshot, and replay requires recording every clock, random, and `see` result. Letting the child process outlive the daemon and re-poll by `order_id` achieves crash and upgrade survival with no replay engine at all. |
| Restarting finite scripts from line 1 after a daemon restart (or `--restart`) | Breaks "never flies twice": a one-shot print, jettison, or section-detach script restarted from line 1 would execute a second time under new order IDs. |
| Letting `sleep()` or `wait()` yield the ship claim to other scripts | Another script could move the ship to another system, burn its fuel, or board a different hull before the sleeping script resumes with stale assumptions. Heartbeating during `sleep` holds the ship safely while a 5-minute silence timeout still recovers from dead callers. |
| Sending Python scripts over `comms` to execute on another pilot's PC | Turns a flying grant into remote code execution on another person's computer. Running Monty on the caller's machine and sending typed JSON steps keeps shared missions strictly data on the wire. |
| Splitting `wreck_round`, `kite_drill`, and `harvest` or deleting `requires`, signatures, packs, and saved plans on day 1 | Splitting 12,000+ lines of live combat, looting, and harvesting code in the same cut risks regressions without a trial; `requires` is still used in 401 files; `wreck_round.repeat` relies on local wreck-exchange timing that survives link drops. Those stay separate follow-up cuts. |

## 6. What would make us change course

This architecture should be revised or Monty replaced if any of the following happen in live use:

- Process containment fails on any target OS: a runaway script escapes the memory, recursion, or CPU ceiling on Windows, macOS, or Linux, or leaves orphan processes that wedge a ship claim.
- Monty security or stability degrades: a sandbox escape appears without mounted capabilities and goes unpatched, or minor Monty upgrades repeatedly break working pilot scripts.
- Operational metrics worsen instead of improving: schema/permission refusals do not drop from the pre-switch baseline (167 in 9 days), failure rates rise above the pre-switch baseline (34%), or multi-order scripts begin stranding ships between `fly` calls.

Because the boundary between interpreter and daemon is a narrow, typed message protocol (`ScriptRequest`, `ScriptResponse`, `OrderOutcome`, and `REASON_CODES`), dropping Monty later would replace only the runner process. The daemon, ship claims, persisted outcomes, and remote comms contract would stay intact.

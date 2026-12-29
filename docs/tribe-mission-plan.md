# Mission script and control-layer architecture

This document records the architecture of ghost-mind's mission layer after switching from plain-text `.gmind` templates to embedded Python scripts running beside the daemon.

## Design principles

1. Keep one compiled Rust safety certifier and daemon guard as the single safety authority. No script or JSON step list can widen survival limits, bypass the local `overlay.toml`, or touch the game client directly.
2. Separate the script interpreter from the daemon process. `gmind run SCRIPT` runs Python via [monty](https://github.com/pydantic/monty) in its own OS process beside `gmind daemon run` on Windows, macOS, and Linux, with memory, recursion, and turn-duration limits. If a script loops, recurses, or runs out of memory, the daemon guard never pauses and finishes any active order safely.
3. Keep remote execution strictly typed and data-only. With `gmind run SCRIPT --ship NAME`, the Python script runs locally on the caller's machine; only typed step lists, status queries, heartbeats, and polls cross comms, checked on the ship owner's machine against strict lint and `[[shares]]` grants. No remote code ever runs on another pilot's PC.
4. Keep every flight idempotent and comparable. Every `fly(...)` call carries a unique `order_id`, is stored in `daemon_state.json` before its first step, never flies twice across daemon restarts or swaps, and returns a structured outcome (`state` in `"done"`, `"failed"`, `"refused"`, plus a comparable `reason` code from one tested list).
5. Separate shared mission logic from the pilot's private local overlay. Local avoid zones, personal limits, home coordinates, and fuel policy stay in `overlay.toml`.

## Host API exposed to scripts

A script run with `gmind run SCRIPT [--ship NAME] [--next | --replace] [--allow attack-player] [ARGS...]` has four host bindings plus one typed builder function per step kind in `gmind steps`:

- `fly(*steps, requires=..., when_attacked=..., max_death_chance=..., avoid_zones=...)`: validates every step and field, checks rights (`--allow attack-player` or owner comms grants), avoid zones, and `requires`, stores the order under a unique `order_id`, waits for completion, and returns a `Trip` (`state`, `done`, `reason`, `text`, `step`, `order_id`).
- `see(what)`: returns structured read-only snapshots from the daemon for `"ship"`, `"hold"`, `"surroundings"`, or `"machines"`.
- `sleep(seconds)`: sleeps while sending periodic heartbeats so long waits keep the ship claim alive and never trip turn-duration limits.
- `args`: dictionary parsed from caller arguments (JSON object, `@file.json`, or `key=value` pairs).

Unknown step names or unknown fields fail immediately with the list of valid step kinds or fields.

## Claims, contention, and background work

- From its first hull-moving `fly(...)` until it exits, a script holds an exclusive claim on the ship.
- A second script wanting the ship is refused with `ship_claimed` by default, queued with `--next`, or evicts the holder with `--replace`.
- Machine-only work (`craft`, `finish_orders`, `refine`, and other background steps) needs no claim and runs beside an active flight.
- Owner takeover (`gmind daemon stop` or adding a foreground mission to `stack.toml`) evicts the script with `owner_stopped`.
- A claim lapses after 5 minutes of silence with no active order; a returning script reclaims the ship if nobody else flew in the meantime, or ends with `claim_lost` if someone did.
- A repeating `wreck_round(repeat=True, ...)` returns immediately from `fly(...)` and only flies while no script holds the ship; while a round is actively flying, a new script without `--next` or `--replace` is refused with `ship_claimed`.

## Kept and removed formats

- Kept: Python scripts (`.py`), bare JSON step lists (`[...]`), and `format: 1` JSON mission objects (`{"steps": [...], "requires": {...}}`) wrapped automatically by `gmind run` with the same lint, `requires`, and avoid-zone checks.
- Removed: plain-text `.gmind` format and `gmind fmt`, mission `params` and `--param`, mission-level `repeat`, `go_home` `if_below_kg`, and written `allow` blocks. Legacy mission files still containing `.gmind` text or `allow`, `params`, or `repeat` fields are refused at load time with an explicit migration error.

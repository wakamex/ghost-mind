# Contributing

Issues and pull requests are welcome from any tribe. There is one maintainer today and no outside review yet. If your tribe depends on ghost-mind and wants a say in it, open an issue to review the code or to help maintain it.

Two rules keep it usable by everyone:

- Nothing tribe-specific goes into this repository: no intel, player names, system-specific coordinates or real game object IDs. Those belong in the local files described in [docs/daemon.md](docs/daemon.md) and in private mission packs.
- Prefer the smallest change that solves a problem you have seen. [AGENTS.md](AGENTS.md) has the full rules.

## Workspace layout

- `crates/ghost-world`: shared world geometry, shadow solver, thermal model, Leap kinematics, safety certifier (`safety_filter`), local persistent spatial atlas (`atlas`), and incremental decision-snapshot replay (`decision_replay`).
- `crates/gmind-client`: registry discovery, Unix domain socket transport (4-byte big-endian length-prefixed JSON frames) and Windows message-mode named pipe transport, pairing, private token storage, `Client`, the `GhostClient` async trait, and an offline `MockClient` for tests.
- `crates/gmind-comms`: encrypted messages over [Nostr](https://nostr.com/), behind the default `comms` feature.
- `crates/gmind-mission`: typed `Mission` and `Step` parser (bare JSON arrays, `format: 1` JSON envelopes, and strict ASCII plain-text `.gmind` files with enforced top-of-file permission blocks), target and module resolution by type or category, static linter, local private overlay (`overlay.toml`), two-phase `plan` / `apply`, priority mission stacking (`stack`), modular `exec/` executors (`nav`, `harvest`, `dock`, `combat`, `wreck`) under a continuous `ghost-world` guard loop, and long-running daemon mode (`daemon`) with reconnect backoff and external JSON plugin hooks.
- `crates/gmind`: the `gmind` command-line interface (CLI) binary.
- `missions/`: portable starter missions written without hardcoded object or module identifiers.
- [docs/tribe-mission-plan.md](docs/tribe-mission-plan.md): design plan for tribe-scale plain-text mission sharing.

## Development checks

```bash
cargo build --workspace --all-targets
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo run --bin gmind -- lint --strict missions/nearest-asteroid-shade.json
cargo run --bin gmind -- lint --strict missions/nearest-asteroid-shade.gmind
cargo run --bin gmind -- lint --strict missions/mine-and-shade.gmind
cargo run --bin gmind -- lint --strict missions/craft-salves.gmind
cargo run --bin gmind -- lint --strict missions/print-fuel.gmind
cargo run --bin gmind -- lint --strict missions/seek-shade.json
cargo run --bin gmind -- lint --strict missions/recharge-in-shade.json
```

[RELEASES.md](RELEASES.md) describes how a release is made.

# ghost-mind

ghost-mind lets you or your AI agent fly an EVE Frontier ship from plain-text missions. It uses Ghost Protocol, the game client's own local interface for external programs, and runs on Windows, macOS and Linux. The command is called `gmind`.

## Why another tribe can use this

ghost-mind is built so that you don't have to trust its author. Every tribe gets the same code, and what is specific to yours stays with you.

- Open: MIT licensed, and you can build it from source. Release binaries carry an attestation that ties them to the public build.
- Local: it runs on your machine and talks to your own game client. There is no ghost-mind server or account.
- Private: your missions and your [threat list](docs/daemon.md#threat-list), which says who is dangerous and what they shoot with, stay in your own files. A tribe can share both through a private git repository.
- Encrypted messages: `gmind comms` goes through public [Nostr](https://nostr.com/) relays, which you can swap for your own. Relays can't read a message, but they can see [who receives it and when it arrives](docs/comms.md#what-a-relay-can-see). Who is in your tribe can [come from the game's own chain](docs/comms.md#let-the-chain-say-who-is-in-your-tribe), so nobody has to keep a list by hand.
- Your call: it updates only when you run `gmind update`. A mission has to declare what it may do, and is refused if it doesn't or if its steps go beyond that. One that a member of your tribe sends you [waits until you accept it](docs/comms.md#missions-from-your-tribe), unless you [let them fly your ship](docs/comms.md#let-somebody-fly-your-ship).

Not there yet: ghost-mind has one maintainer and no outside review. If your tribe wants to change that, see [CONTRIBUTING.md](CONTRIBUTING.md).

## Install

Install with [Homebrew](https://brew.sh/) on macOS (`arm64`) or Linux (`x86_64`), or [Scoop](https://scoop.sh/) on Windows (`x86_64`):

```bash
brew install wakamex/tap/gmind
```

```powershell
scoop bucket add wakamex https://github.com/wakamex/scoop-bucket
scoop install wakamex/gmind
```

Prebuilt binaries for Linux (`x86_64`), macOS (`arm64`), and Windows (`x86_64`) are also published on [GitHub Releases](https://github.com/wakamex/ghost-mind/releases/latest). Each archive also holds the missions used below. On Windows, unpack the zip, open a terminal in its folder, and type `.\gmind` wherever this page says `gmind`. Verify any downloaded archive before running it:

```bash
gh attestation verify gmind-vX.Y.Z-aarch64-apple-darwin.tar.gz \
  --repo wakamex/ghost-mind \
  --signer-workflow wakamex/release-actions/.github/workflows/binary-release.yml
gh release verify-asset vX.Y.Z gmind-vX.Y.Z-aarch64-apple-darwin.tar.gz --repo wakamex/ghost-mind
```

Or build from source with [Rust](https://www.rust-lang.org/) and Cargo (Edition 2024; tested with Rust 1.98+):

```bash
cargo build --release
```

Run the binary via `cargo run --bin gmind -- ...` or copy `target/release/gmind` onto your `PATH`.

## Set up the game

1. Launch EVE Frontier and log into your character.
2. Open Settings, go to the GHOST PROTOCOL section, and accept the Ghost Protocol terms when prompted (the same controls are also available in the in-game GHOST PROTOCOL window under Access).
3. Check "Allow external programs".

Once enabled, the game client writes a registry JSON file every 2 seconds into its per-user registry directory:

- macOS: `~/Library/Application Support/frontier-client-api/registry`
- Linux: `~/.local/share/frontier-client-api/registry`
- Windows: `%LOCALAPPDATA%\frontier-client-api\registry`

On macOS and Linux the game reads `$HOME` only and does not consult `XDG_DATA_HOME`. Entries whose process is gone or whose heartbeat is older than 30 seconds are ignored as stale.

Run `gmind` under the same operating system user account as the game. On macOS and Linux the game checks peer credentials on the Unix socket and silently drops connections from any other user.

## Pair with your character

Confirm that `gmind` sees your running EVE Frontier instance and can complete a handshake:

```bash
gmind instances
gmind doctor
```

You should see your character name, process ID (PID), heartbeat age, and the Unix socket path (or Windows named pipe). Pass `gmind instances --all` to inspect stale or dead registry entries if no live client appears, and run `gmind doctor` to check directory permissions, handshake, ping, and token setup step by step.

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

## Check the ship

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

## Fly a first mission

A new ship that still stands in the Creche where it woke up needs `missions/creche-exit.py` first, which [gets it out](docs/missions.md#out-of-the-creche).

The mission `nearest-asteroid-shade` flies into the shadow of the nearest asteroid, which has to be within 300 km of your ship, and waits there. Check it offline, preview it against your own ship, then run it beside the daemon:

```bash
gmind explain missions/nearest-asteroid-shade.json
gmind lint --strict missions/nearest-asteroid-shade.py
gmind plan missions/nearest-asteroid-shade.json --out run.plan.json
gmind run missions/nearest-asteroid-shade.py wait_s=30
```

Fly it when `gmind status` reports `Preflight: SAFE` without a warning and the plan shows the asteroid and shade point you expect. `gmind run` runs Python scripts (`.py`) or JSON step lists (`.json`) in a separate process beside `gmind daemon run`, or against a remote shared ship with `--ship NAME`. The starter scripts and JSON missions are in [missions/](missions) in this repository and in the release archives. If you installed with Homebrew or Scoop, download the file from there. Another one there, `print-fuel.py`, empties your printer and prints two batches of fuel, as described under [printing](docs/missions.md#printing).

## Documentation

- [Missions](docs/missions.md): the file format, planning, signatures, private packs, stacking, and how the steps behave.
- [Operational telemetry](docs/telemetry.md) covers optional NDJSON export, lifecycle events, waits, heartbeats and loss accounting.
- [Daemon](docs/daemon.md): unattended flying, emergency controls, alerts, your threat list and hooks.
- [Messages](docs/comms.md): encrypted messages between tribe members and their agents.
- [Safety](docs/safety.md): what is checked, when the ship leaves, and current limits.
- [Contributing](CONTRIBUTING.md): code layout, development checks, and how to get involved.

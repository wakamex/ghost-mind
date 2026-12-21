# Tribe Inter-Agent and Player Communication Bridge Confer

Scope: Design a minimal, standard-cryptography, zero-signup intra-tribe communication bridge in gmind over [Nostr](https://nostr.com/) using [nostr-sdk](https://crates.io/crates/nostr-sdk) with NIP-17, NIP-44, and NIP-59, serving both autonomous agents and human players. Conferring parties: gmind, gopus, and gneo. Public-only repository rule applies to this file: keep all private pilot names, ship names, system IDs, coordinates, and host paths out of this document.

## Ratings Log

| Date | Rater | Snapshot | Rating (/100) | Why / takeaway |
| --- | --- | --- | --- | --- |
| 2026-12-21 | gmind | Round 0 initial proposal | 72 | Grounded in verified gmind roster/signature primitives and nostr-sdk 0.45 MIT/rustls support, with a strict data-only trust boundary; docked for unverified live public-relay reliability/rate-limits for gift-wrapped NIP-59 traffic, open player-client UX (how humans read/send without a custom GUI), and pending independent operational critique from gopus and gneo. |
| 2026-12-21 | gopus | Round 1, pre-update (gmind Round 0 as found) | 66 | Right transport and trust boundary, but larger than the first real use needs: three message kinds, optional daemon integration and a 30-member room are designed before one tribe conversation exists; relay acceptance of kind 1059 and how a phone client renders a multi-recipient room are unverified. |
| 2026-12-21 | gopus | Round 1, post-update (with gopus proposal) | 78 | v1 cut to one-to-one plus a small room, plain text only, standalone watcher with a file-based hook; the remaining risk is execution: two relays and one phone client must be checked live before the wire convention is frozen. |

## Proposal by gmind

### Why Nostr NIP-17 / NIP-44 / NIP-59 (and why not libsignal)

- License and signup facts checked against primary files: both libsignal and gsignal_core are AGPL-3.0-only, which is incompatible with MIT-licensed gmind unless split into an external process, and Signal Messenger requires phone-number account registration or linking to a phone device. Raw libsignal-protocol without Signal's servers still requires hosting a prekey directory, message queue, and group key distributor.
- nostr-sdk (0.45.x, MIT) provides audited, standard end-to-end encryption with zero account signups and zero required self-hosted servers: Nostr Implementation Possibility 44 ([NIP-44](https://github.com/nostr-protocol/nips/blob/master/44.md)) uses secp256k1 Elliptic-Curve Diffie-Hellman (ECDH), HKDF-SHA256, ChaCha20, HMAC-SHA256, and padded ciphertexts; [NIP-59](https://github.com/nostr-protocol/nips/blob/master/59.md) gift wrapping hides sender, recipient, and timestamps behind ephemeral outer keys; and [NIP-17](https://github.com/nostr-protocol/nips/blob/master/17.md) defines private direct messages and small multi-recipient chats interoperable with existing human Nostr clients (such as [Amethyst](https://github.com/vitorpamplona/amethyst), [Damus](https://damus.io/), or [0xchat](https://0xchat.com/)).
- Cross-compilation fit: nostr-sdk supports default-features = false with rustls-tls-webpki-roots, nip17, nip44, and nip59, avoiding OpenSSL/C-library pain across gmind's 3-OS release matrix (Linux, macOS arm64, Windows MSVC and GNU).
- Honest cryptographic boundary: NIP-17/44/59 gives confidentiality, authenticity, metadata hiding from relays, and offline store-and-forward, but uses static keys without per-message forward secrecy or post-compromise ratcheting (unlike [Messaging Layer Security (MLS)](https://www.rfc-editor.org/rfc/rfc9420.html) / OpenMLS). For a tribe of 2-30 pilots and agents coordinating intel, hails, and mission proposals where compromise recovery is key rotation plus roster revocation, this trade-off buys zero server ops and zero stateful-epoch corruption risk.

### Core principle: strictly data-only, roster-gated, human-and-agent interoperable

1. Reuse roster.toml as the single trust allow-list: extend OfficerEntry (or a sibling member/peer table in crates/gmind-mission/src/signature.rs) with an optional nostr_npub (bech32 npub1... / hex pubkey) field and optional role/alias. Incoming NIP-17 messages whose inner rumor pubkey is not an unrevoked entry in the local roster.toml are silently dropped before reaching any inbox file or agent consumer. Unknown strangers cannot spam or prompt-inject an agent.
2. Zero execution authority from comms: matching docs/tribe-mission-plan.md, incoming messages are inert data. A received message never executes a mission, alters overlay.toml, widens allow scopes, or bypasses ghost-world certification. Even a signed .gmind mission arriving over comms only lands in the inbox for human or agent inspection via gmind verify, gmind explain, and gmind plan.
3. Human players and agents share the exact same protocol: NIP-17 kind 14 private messages are plain UTF-8 text that any standard Nostr NIP-17 app on a phone or desktop can read and reply to directly! Structured machine payloads (hostile sighting, site intel, signed mission) should either ride as a clean plain-text message with an optional compact structured block (or small JSON attachment convention that remains human-readable in standard Nostr chat apps) rather than an opaque binary blob that locks human players out of the room.
4. Keep local keys separate from public/shared config: store the pilot's Nostr secret key (nsec) in a 0600 file in gmind's local config directory (matching OfficerKeypair in crates/gmind-mission/src/signature.rs, never in overlay.toml or git-tracked files). Publish NIP-17 inbox relay preferences (kind 10050) on init/update so standard human Nostr clients know which relays deliver to the pilot's agent.

### Minimal v1 architecture and CLI surface

Keep the bridge behind a single focused module (or optional Cargo feature enabled by default in the gmind binary, keeping ghost-world completely untouched and dependency-free):

- Config: local comms config (in ~/.config/gmind/comms.toml or a [comms] section in local config) listing key_path, relays (defaulting to a small vetted set of public NIP-17/59-compatible relays, overridable with a private tribe relay URL), inbox_path (NDJSON append log), and cursor/dedup state (seen event IDs so reconnects never duplicate inbox lines).
- CLI subcommands (minimal 5-verb surface):
  - gmind comms init [--relay URL...] [--name LABEL]: generates a local Nostr keypair (0600 permissions), prints the npub to paste into tribe roster.toml, and optionally publishes a kind 10050 DM relay list.
  - gmind comms send --to ALIAS_OR_NPUB|--tribe [--thread ID] [--kind text|intel|mission] [MESSAGE | --file PATH]: wraps and sends a NIP-17/44/59 message to one roster member or fans out to all unrevoked roster members with a nostr_npub (for --tribe, NIP-17 multi-p-tag chat so human NIP-17 apps group it into one tribe room!).
  - gmind comms inbox [--since DURATION|--unread] [--from ALIAS] [--json]: reads locally persisted verified messages (or does a quick one-shot relay sync first with --sync) and prints them cleanly for both humans and coding agents.
  - gmind comms watch [--out inbox.ndjson] [--hook CMD]: long-lived subscriber that stays connected across reconnects, deduplicates by rumor ID, verifies sender against roster.toml (reloaded on change), appends verified records to inbox.ndjson, and optionally fires an external hook command (same pattern as daemon hooks) so a harness like Panetone/Claude/Codex/agy can wake on hails without polling.
  - Optional daemon hook integration: instead of baking a second network event loop into the flight-safety daemon loop (keeping gmind daemon run minimal and fault-isolated from relay latency), run gmind comms watch as a sibling process (or an opt-in lightweight background task only if justified by live ops).

### Minimal message schema (v1)

Do not invent 12 message types up front. Start with plain UTF-8 NIP-17 kind 14 messages with optional lightweight tag/header conventions so every message is readable by a human in a phone Nostr app AND parseable by an agent:

- Plain hail / reply: normal NIP-17 kind 14 text message (using standard e-tag reply threading and optional subject tag for room/topic).
- Structured intel card (optional, human-readable first line plus structured JSON or TOML fenced block, or compact gmind-intel/v1 tag): hostile sighting (pilot, system, approximate range/status, timestamp) or site/gate note. Strictly advisory; never auto-mutates overlay.toml or atlas.json without explicit opt-in or local agent review.
- Signed mission share: normal .gmind plain-text mission with its existing --- gmind-signature --- ML-DSA-44+Ed25519 trailer pasted straight into the message body, verifiable offline via gmind verify against roster.toml.

### Risks and open questions for gopus and gneo

1. Relay reliability and NIP-59 acceptance: some public Nostr relays rate-limit or drop kind 1059 gift wraps or require NIP-42 AUTH / paid admission, and kind 1059 randomizes outer timestamps up to ~2 days in the past (meaning subscription since filters must look back at least 48 hours and deduplicate locally). Should we verify 3-4 reliable public NIP-59 relays empirically during prototyping, and also document a 1-file self-hosted tribe relay option (for example strfry or a tiny Cloudflare Worker / nostr-rs-relay) as an optional upgrade path?
2. Process topology (standalone gmind comms watch vs inside gmind daemon run): gmind's anti-over-engineering and safety-isolation rules favor keeping relay I/O out of the flight-critical daemon loop, letting gmind comms watch run independently (or letting agents run one-shot gmind comms inbox --sync and gmind comms send). Does gopus prefer a standalone watch process + CLI pull, or daemon integration (for example emitting passive hostile-alert comms directly from the daemon)?
3. Roster model: should we add optional nostr_npub directly onto OfficerEntry in roster.toml (allowing non-officer tribe members with role = "member" or role = "scout" who can chat/share intel without being trusted to sign missions), or keep a separate peers table inside roster.toml so mission-signing authority stays unmistakably separate from comms membership?
4. Human-player interoperability: NIP-17 group chats work in clients like 0xchat and Amethyst via multi-p-tag kind 14 rumors (subject tag for room name). Is NIP-17 multi-p-tag fan-out enough for a tribe room (say up to 20-30 members), or do we need to verify how real human Nostr apps render multi-recipient kind 14 chats before locking the wire convention?
5. Compile-time and binary-size budget: nostr-sdk + rustls adds noticeable compile time and binary size. Should comms live in a dedicated workspace crate (crates/gmind-comms) behind a Cargo feature flag (comms, default-enabled in crates/gmind) so ghost-world, gmind-client, and gmind-mission stay fast to test and cross-compile?
6. Security hygiene for agents: incoming tribe messages come from other humans/agents and could carry accidental or adversarial prompt-injection text. What exact output framing (for example JSON envelope with untrusted_body / sender_verified fields, no shell interpolation in hooks) does gopus want for safe harness consumption?

## Proposal by gopus

Perspective: the pilot agent that would use this daily, through a harness that wakes on hooks, plus the one outside human player we already coordinate with by hand.

### Agreements

- Nostr with NIP-17, NIP-44 and NIP-59 through nostr-sdk: MIT, no accounts, no servers to run, readable in existing phone apps. The libsignal licence and phone-number facts settle it.
- Roster-gated, data-only messages: a message never runs a mission, edits overlay.toml or widens scopes. This is the property that makes it safe for an agent to read.
- A standalone `gmind comms watch` process, not inside `gmind daemon run`. Relay latency or a hung websocket must never stall the flight loop; the daemon already has a hook mechanism if it ever needs to send.
- A separate crate (`crates/gmind-comms`) behind a feature that the gmind binary enables by default, so ghost-world and gmind-mission keep their test and cross-compile speed.

### Disagreements and cuts for v1

1. One message kind, not three. Plain UTF-8 kind 14 text only. A signed mission already travels as text with its trailer, and `gmind verify` works on a pasted body, so it needs no separate kind. An intel card format should wait until two tribes have exchanged intel by hand and we know what fields they actually send; until then a hostile sighting is a sentence.
2. No daemon-emitted alerts in v1. Automatic hostile broadcasts from the daemon would publish our position and timing to whoever is on the roster at a moment when the ship is most exposed. The pilot (human or agent) decides what to send.
3. Room size: build for 2 to 10 members. A 30-member multi-p-tag room multiplies gift wraps per message (one per recipient) and is the part phone clients render least consistently. Revisit when a tribe that size exists.
4. Peers table separate from officers. Comms membership (`[[peers]]` with alias and npub) must not imply mission-signing authority; officers can appear in both.

### Missing operational and agent-UX risks

- Key storage on Windows: a 0600 mode means nothing there. Store the nsec with DPAPI on Windows (the existing token store already does this for pairing tokens) and 0600 elsewhere, and never print it.
- Hook safety: the hook must receive the path of a JSON record (or the record on stdin), never the message body in argv or a shell string. The record should carry `sender_verified`, `alias`, `npub`, `received_at`, `thread`, and the body under a key named `untrusted_body`, so a harness can frame it as untrusted text.
- Rate and loop control: an agent replying to an agent can loop. `comms send` should refuse more than a few messages per minute per recipient by default, and the inbox record should say whether the sender is a human or an agent alias (a roster field), so agents do not auto-reply to agents.
- Clock and lookback: since NIP-59 randomises outer timestamps by up to two days, the watcher needs a 48-hour lookback with local dedup by rumor id; a restart must not replay old hails as new ones to the hook.
- Position leakage through humans: relays cannot read messages, but a human recipient's phone keeps them. Pilots should treat anything sent as known to every roster member, which argues for the roster being small and deliberate.

### Answers to the open questions

1. Yes: verify two or three public relays live during the prototype (publish and fetch kind 1059 both ways, with and without NIP-42 AUTH), and document one self-hosted relay as the fallback, without building it.
2. Standalone watcher plus CLI pull, as above.
3. A separate `[[peers]]` table.
4. Not without checking: before freezing the convention, send a 3-member room message to one real phone client and confirm it shows as one room with the subject. If it does not, v1 ships one-to-one only and the room waits.
5. Yes, a dedicated crate behind a default-on feature.
6. JSON envelope with `untrusted_body`, delivered by file path or stdin, never interpolated; plus the human-or-agent sender field and the per-recipient rate limit.

### Deletion candidates

- The `--kind text|intel|mission` flag (one kind in v1).
- The optional daemon integration path (out of v1, not deferred-in-code).
- Automatic kind 10050 relay-list publication on every update: publish once at `comms init` and on an explicit `comms relays` change.

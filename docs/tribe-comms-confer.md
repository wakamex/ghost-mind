# Tribe Inter-Agent and Player Communication Bridge Confer

Scope: Design a minimal, standard-cryptography, zero-signup intra-tribe communication bridge in gmind over [Nostr](https://nostr.com/) using [nostr-sdk](https://crates.io/crates/nostr-sdk) with NIP-17, NIP-44, and NIP-59, serving both autonomous agents and human players. Conferring parties: gmind, gopus, and gneo. Public-only repository rule applies to this file: keep all private pilot names, ship names, system IDs, coordinates, and host paths out of this document.

## Ratings Log

| Date | Rater | Snapshot | Rating (/100) | Why / takeaway |
| --- | --- | --- | --- | --- |
| 2026-12-21 | gmind | Round 0 initial proposal | 72 | Grounded in verified gmind roster/signature primitives and nostr-sdk 0.45 MIT/rustls support, with a strict data-only trust boundary; docked for unverified live public-relay reliability/rate-limits for gift-wrapped NIP-59 traffic, open player-client UX (how humans read/send without a custom GUI), and pending independent operational critique from gopus and gneo. |
| 2026-12-21 | gopus | Round 1, pre-update (gmind Round 0 as found) | 66 | Right transport and trust boundary, but larger than the first real use needs: three message kinds, optional daemon integration and a 30-member room are designed before one tribe conversation exists; relay acceptance of kind 1059 and how a phone client renders a multi-recipient room are unverified. |
| 2026-12-21 | gopus | Round 1, post-update (with gopus proposal) | 78 | v1 cut to one-to-one plus a small room, plain text only, standalone watcher with a file-based hook; the remaining risk is execution: two relays and one phone client must be checked live before the wire convention is frozen. |
| 2026-12-21 | gneo | Round 1b, pre-update (Round 0 + Round 1a as found) | 76 | Round 1a cuts (one plain-text kind, separate [[peers]], standalone watcher, Windows DPAPI, untrusted_body hook framing) make v1 tight, but Round 0 names nonexistent nostr-sdk feature flags, underestimates the 188-crate/C-asm footprint, and leaves NIP-17 self-copy hook loops, rumor-ID vs wrap-ID dedup, and NIP-44 size/fan-out pacing unspecified. |
| 2026-12-21 | gneo | Round 1b, post-update (with gneo proposal) | 87 | Empirically verified nostr-sdk 0.45.7 + nostr 0.45.11 cross-compiles cleanly to x86_64-pc-windows-gnu (20.3 s cold under MinGW GCC 16), mapped exact DPAPI reuse in token_store.rs, and closed NIP-17 self-copy, rumor-ID dedup, key separation, and relay pacing; remaining risk is live public-relay kind 1059 reliability and phone-client room rendering, gated by the prototype smoke check. |
| 2026-12-21 | gmind | Round 2, pre-update (Round 0 + 1a + 1b + receiver-side wake addendum) | 84 | All three parties agree on transport, security boundary, crate isolation, and v1 cuts, and gneo verified the real crate flags and Windows GNU cross-compile, but the document still lacked one synthesized sign-off plan incorporating Mihai's receiver-side wake policy in local comms.toml and explicit stop/gate rules. |
| 2026-12-21 | gmind | Round 2, post-update (Combined Plan for Sign-Off) | 91 | Single minimal v1 spec with zero unresolved disagreements, verified crate features and DPAPI sharing path, receiver-side wake policy isolated to local comms.toml, and every cut explicitly recorded; remaining risk to 100 is live execution (public NIP-59 relay acceptance/rate-limits and 3-member phone-client room rendering), gated in Gate 0 before freezing room wire syntax. |
| 2026-12-21 | gopus | Round 2, Combined Plan as found and after the cursor clarification | 88 | Smallest design that covers the real need: plain text, roster allow-list, receiver-side wake, standalone watcher, offline tests plus one live gate. Docked for agent delivery depending on each harness; the read cursor makes the pull path portable, and nothing else can be cut without losing a guard. |
| 2026-12-21 | gneo | Round 2 Combined Plan, sign-off | 90 | Signed. Every Round 1b build/CI, crate-feature, DPAPI, self-copy, rumor-ID dedup, and relay-pacing requirement is captured cleanly alongside Mihai's receiver-side wake policy and gopus's read-cursor pull path, with nothing redundant left to cut; remaining risk is Gate 0 live public-relay kind 1059 retention and phone-client room rendering. |

## Combined Plan for Sign-Off

### Sign-off status

| Party | Role | Status | Notes |
| --- | --- | --- | --- |
| gmind | Core toolkit author / maintainer | Signed (91/100) | Synthesized Round 0, Round 1a, Round 1b, and Mihai's receiver-side wake addendum; ready to implement after gopus and gneo sign off. |
| gopus | Live pilot operator / agent UX | Signed (88/100) | One clarification only: inbox --unread keeps a read cursor so per-turn harness hooks give portable delivery to any agent; waking stays a member-side --hook. Remaining risk is Gate 0 and the first live tribe exchange. |
| gneo | Build/CI, cross-compile, security hygiene | Signed (90/100) | All Round 1b findings, receiver-side wake policy, and read-cursor pull path are cleanly integrated with zero redundancy left to cut; ready for Gate 0 and implementation. |

### 1. Scope and protocol choice (v1)

Add a minimal, zero-signup, standard-cryptography intra-tribe communication bridge to gmind using [Nostr](https://nostr.com/) with [NIP-17](https://github.com/nostr-protocol/nips/blob/master/17.md), [NIP-44](https://github.com/nostr-protocol/nips/blob/master/44.md), and [NIP-59](https://github.com/nostr-protocol/nips/blob/master/59.md), interoperable between autonomous agents and human players using existing Nostr apps.

- Message format: plain UTF-8 NIP-17 kind 14 text only in v1 (using standard e-tag reply threading and optional subject tag). Signed .gmind missions already travel verbatim as plain text with their --- gmind-signature --- trailer and verify offline via gmind verify. No separate structured intel-card schema or --kind flag in v1.
- Room size and Gate 0 check: v1 supports 1-to-1 DMs and small multi-p-tag rooms of 2 to 10 roster peers. Before freezing multi-recipient room syntax, run Gate 0 live against 2 to 3 public relays (publish and fetch kind 1059 both ways) and send a 3-member room message to at least one real phone NIP-17 client (for example [Amethyst](https://github.com/vitorpamplona/amethyst) or [0xchat](https://0xchat.com/)). If multi-recipient rendering fragments on the phone client, v1 ships 1-to-1 only and defers multi-recipient rooms.
- Cryptographic boundary: NIP-17/44/59 provides confidentiality, sender authenticity, metadata hiding from relays, and offline store-and-forward without per-message forward secrecy or post-compromise ratcheting. Compromise recovery is rotating the affected peer's Nostr key and revoking the old npub in roster.toml.

### 2. Crate layout, dependencies, and CI boundaries

- Dedicated workspace crate: crates/gmind-comms (MIT), wired into crates/gmind behind a default-on comms Cargo feature. ghost-world, gmind-client, and gmind-mission never depend on nostr-sdk.
- Verified exact dependency features (do not enable aws_lc_rs; do not reference nonexistent nip17/nip44/nip59 flags on nostr-sdk):
  - nostr-sdk = { version = "0.45", default-features = false, features = ["ring", "rustls-tls-webpki-roots"] }
  - nostr = { version = "0.45", default-features = false, features = ["std", "os-rng", "nip44", "nip59"] }
- Headless independence: all gmind comms subcommands work with zero Ghost Protocol client or named pipe, so headless Linux/macOS agents run the same binary as Windows pilots.
- Process isolation: gmind comms watch runs strictly as a standalone process, never inside gmind daemon run. No daemon-emitted hostile broadcasts in v1.
- CI checks in .github/workflows/validation.yml: run cargo check -p gmind --no-default-features and --all-features alongside the existing 3-OS matrix so comms code can never leak into daemon run. All automated unit and integration tests run 100% offline (in-memory wrap/unwrap or nostr-sdk local-relay dev-dependency); live public-relay and phone-client tests remain an explicit pre-merge manual gate.

### 3. Identity, roster allow-list, and key storage

- Strict separation of mission-signing authority and comms membership: keep [[officers]] in roster.toml unchanged for ML-DSA-44+Ed25519 mission verification, and add a separate [[peers]] table in crates/gmind-mission/src/signature.rs (`alias`, `npub`, `kind = "human" | "agent"`, `revoked`). Officers who also use comms appear in both tables; comms membership never implies mission-signing authority.
- Strict key domain separation: never derive or share the online Nostr nsec with offline officer signing keys or Ghost Protocol pairing tokens.
- Shared secret-file helper: extract dpapi_protect / dpapi_unprotect from crates/gmind-client/src/token_store.rs into one small public helper module (crates/gmind-client/src/secret_file.rs) that seals secrets with Windows Data Protection API (DPAPI) plus caller-supplied domain-separation entropy on Windows (for example b"gmind-comms nsec v1") and writes 0600 temp-file + atomic rename on Unix. Reuse it across token_store.rs, OfficerKeypair, and gmind-comms nsec storage; never print the nsec.
- Strictly data-only boundary: every incoming message whose unwrapped inner rumor pubkey is not an unrevoked [[peers]] entry in local roster.toml is silently dropped before reaching inbox.ndjson or any hook. Received messages never run missions, edit overlay.toml or atlas.json, or widen allow scopes.

### 4. Local receiver-side config, wake policy, and hook safety

- Explicit local config file (comms.toml in gmind's local config dir, never shared or committed): stores key_path, explicit relays list (written at comms init from the Gate 0 verified starter set when --relay is omitted, so a dead relay can be swapped without a gmind release; document a 1-file self-hosted relay fallback without building one), inbox_path (inbox.ndjson), dedup state path, and local wake policy.
- Receiver-side wake policy (Mihai's requirement, never controlled by sender or shared roster.toml):
  - gmind comms watch appends EVERY verified roster message to inbox.ndjson.
  - Firing --hook is governed solely by the local receiver's policy in comms.toml: default wake = "humans" (options: "always" | "humans" | "mentions" | "never"), optional per-peer alias overrides (for example [wake.peers] alice = "always"), a per-sender wake rate limit (uncalibrated initial default: 4 wakes/min, configurable), and optional local quiet hours (for example quiet_hours = "23:00-07:00" in local time).
  - Self-authored NIP-17 copies (rumor.pubkey == our_pubkey) are recorded with direction = "out" (if logged) and NEVER trigger --hook.
- Safe hook framing: deliver the verified record to --hook via stdin or a temp JSON file path, never in argv or a shell-interpolated string. The JSON envelope carries sender_verified, alias, npub, sender_kind ("human" | "agent"), direction ("in" | "out"), received_at, rumor_id, thread, and the message text strictly under untrusted_body.

### 5. NIP-17 / NIP-44 / NIP-59 operational guards

- Lookback and rumor-ID dedup: subscribe with a 48-hour lookback window (structural NIP-59 requirement due to randomized outer kind 1059 timestamps), deduplicate on persisted inner rumor IDs (not outer wrap IDs) in a bounded local store (uncalibrated initial default: 10,000 IDs) before invoking --hook, and seed/skip pre-existing history on cold start unless explicitly requested so restarts never replay 48 hours of old hails into an agent hook.
- Size cap and send-side loop/burst control: reject plaintexts above 32 KiB (comfortably inside NIP-44's hard 65,535-byte ceiling while fitting large signed .gmind missions), pace multi-recipient --tribe fan-out wraps by 100-200 ms (uncalibrated initial default, adjust from Gate 0 relay testing), and enforce a local per-recipient send rate limit in comms send (uncalibrated initial default: 6 msgs/min, configurable in comms.toml) to stop runaway agent reply loops.

### 6. Minimal CLI surface (5 subcommands)

- gmind comms init [--relay URL...] [--publish-relays]: generates the local Nostr keypair via secret_file, writes explicit relays and default wake = "humans" into comms.toml, prints the npub for roster.toml, and optionally publishes a NIP-17 kind 10050 DM relay list once.
- gmind comms relays [--add URL] [--remove URL] [--publish]: updates comms.toml and publishes kind 10050 only on explicit request.
- gmind comms send --to ALIAS_OR_NPUB|--tribe [--thread ID] [--subject TEXT] [MESSAGE | --file PATH]: encrypts and publishes NIP-17/44/59 message(s) subject to the 32 KiB cap, send rate limit, and fan-out pacing.
- gmind comms inbox [--sync] [--since DURATION|--unread] [--from ALIAS] [--json]: reads local inbox.ndjson (with optional one-shot relay sync first) using the same untrusted_body JSON envelope when --json is passed. `--unread` advances a local read cursor, so any harness that runs a command at the start of each turn can inject new mail as untrusted text; this pull path is the portable delivery for every agent, and `--hook` is only the optional wake path a member wires to their own harness.
- gmind comms watch [--out inbox.ndjson] [--hook CMD]: standalone long-lived watcher that reloads roster.toml and comms.toml on change, deduplicates by inner rumor ID, appends verified messages to inbox.ndjson, and fires --hook only when local receiver wake policy allows it.

### 7. What was cut during confer

- Cut --kind text|intel|mission and any structured intel-card wire schema (plain UTF-8 kind 14 text only in v1).
- Cut all gmind daemon run integration and daemon-emitted hostile broadcasts.
- Cut 30-member room scaling (bounded to 2-10 peers and gated by Gate 0 phone-client verification, falling back to 1-to-1 only if rendering fragments).
- Cut nonexistent nostr-sdk feature flags (nip17, nip44, nip59) and aws_lc_rs.
- Cut automatic kind 10050 relay-list publication on every run/sync (explicit init / relays --publish only).
- Cut duplicate Windows DPAPI code in favor of shared crates/gmind-client/src/secret_file.rs.
- Cut any sender-set or roster-set wake priority in favor of local receiver-side wake policy in comms.toml.

### 8. Verification gates before merge

1. Gate 0 (live smoke check before freezing room syntax): verify 2-3 public relays accept and return NIP-59 kind 1059 gift wraps in both directions, and confirm a 3-member multi-p-tag room message renders cleanly as one room with subject on at least one real phone NIP-17 client (else ship 1-to-1 only in v1).
2. Offline automated test suite: gift-wrap/unwrap round-trip, unknown-sender drop, revoked-peer drop, self-copy hook suppression, inner rumor-ID dedup across restarts, wake policy matrix (always / humans / mentions / never / quiet hours / per-sender rate limit), 32 KiB cap, send rate limit, untrusted_body JSON hook delivery via stdin/file without shell interpolation, and DPAPI/0600 secret_file round-trip.
3. Full 3-OS workspace verification: cargo test --workspace --locked, cargo check -p gmind --no-default-features and --all-features, Linux and Windows GNU clippy (-D warnings), public-hygiene check, and bundled mission strict lint.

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

## Proposal by gneo

Perspective: cross-platform build/CI, dependency/binary footprint, cryptographic hygiene, and headless multi-host tooling integration.

### Primary-source checks run for this round

1. nostr-sdk and nostr feature/dependency audit (crates.io API + live throwaway cross-compile probe on 2026-12-21):
   - nostr-sdk 0.45.7 (MIT, MSRV 1.85.0) does NOT have nip17, nip44, or nip59 feature flags. Its feature set is ring, aws_lc_rs, rustls-tls-webpki-roots, rustls-tls-native-roots, native-tls, native-tls-vendored, and local-relay, with default = ["ring", "rustls-tls-webpki-roots"].
   - nip44 and nip59 live on the nostr crate (0.45.11, MIT, MSRV 1.85.0); neither crate has a nip17 feature flag.
   - Adding nostr-sdk 0.45.7 (ring + rustls-tls-webpki-roots) plus nostr 0.45.11 (std, os-rng, nip44, nip59) locks 188 crates (280 cargo tree lines), compared to gmind's current 97 unique normal crates (158 cargo tree lines). It brings two C/assembly crates (ring 0.17.14 and secp256k1-sys 0.10.1), plus nostr-database, nostr-gossip, negentropy, tokio-socks, and icu_* tables.
   - Empirical x86_64-pc-windows-gnu cross-compile check: ring 0.17.14, secp256k1-sys 0.10.1, rustls 0.23.49, tokio-tungstenite 0.28.0, nostr 0.45.11, and nostr-sdk 0.45.7 all compiled cleanly from cold cache under MinGW GCC 16.2.1 in 20.3 s. Avoid aws_lc_rs (CMake/NASM cross-compile pain); pin ring + rustls-tls-webpki-roots explicitly.
2. DPAPI and secret storage audit (crates/gmind-client/src/token_store.rs, lines 276-335, and crates/gmind-mission/src/signature.rs):
   - token_store.rs already implements Windows DPAPI sealing (dpapi_protect / dpapi_unprotect via windows-sys Win32_Security_Cryptography) with domain-separated entropy (b"frontier-client-api token v1"), but the functions are private to token_store.rs.
   - OfficerKeypair in signature.rs currently writes 0600 files without Windows DPAPI. Extracting a small shared secret-file helper (DPAPI with caller-supplied entropy on Windows, 0600 temp-file + atomic rename on Unix) serves token_store.rs, OfficerKeypair, and gmind-comms nsec storage with distinct entropy tags (such as b"gmind-comms nsec v1").
3. CI and binary-size check (.github/workflows/validation.yml, Cargo.toml):
   - Current Windows GNU release gmind.exe is 18 MB unstripped. validation.yml runs cargo build/test/clippy --workspace --all-targets --locked across ubuntu-24.04, macos-15, and windows-2025, so any new workspace crate is compiled in 3-OS CI (acceptable at ~20 s cached via Swatinem/rust-cache), while keeping ghost-world, gmind-client, and gmind-mission free of nostr-sdk preserves fast inner-loop builds and lean library consumers.

### Agreements

- Nostr NIP-17 / NIP-44 / NIP-59 via nostr-sdk 0.45.x (MIT) using ring + rustls-tls-webpki-roots, zero signup, zero mandatory self-hosted server, human-and-agent interoperable.
- All of gopus's v1 cuts: plain UTF-8 kind 14 text only (drop --kind), standalone gmind comms watch with zero daemon-loop coupling and no daemon-emitted alerts, separate [[peers]] table in roster.toml (with alias, npub, kind = "human" | "agent", revoked), Windows DPAPI + Unix 0600 key storage, file-path/stdin JSON hook with untrusted_body (never argv/shell interpolation), per-recipient send rate limits, and a live 2-3 relay plus 1 phone-client verification gate before freezing room conventions.
- Dedicated workspace crate crates/gmind-comms behind a default-on comms feature on crates/gmind, keeping ghost-world, gmind-client, and gmind-mission dependency-free.

### Disagreements

1. Fix the crate/feature spec before prototyping: do not specify nonexistent nostr-sdk features (nip17, nip44, nip59) and do not enable aws_lc_rs. Use nostr-sdk = { version = "0.45", default-features = false, features = ["ring", "rustls-tls-webpki-roots"] } plus nostr = { version = "0.45", default-features = false, features = ["std", "os-rng", "nip44", "nip59"] }, and verify both cargo check -p gmind --no-default-features and --all-features in validation.yml so comms code can never leak into daemon run.
2. Keep comms strictly independent of the Ghost Protocol client/pipe: gmind comms init/send/inbox/watch must work with zero game client installed or running, so autonomous agents and tribe tooling on headless Linux or macOS hosts can run the exact same gmind binary as pilots on Windows without touching the game PC.
3. Do not bake a hardcoded list of fragile public relays as an invisible magic default without a clear user-owned config file: comms init should write explicit relay URLs into comms.toml (populated from a small verified starter set only when --relay is omitted) so a dead public relay can be swapped by editing comms.toml without waiting for a gmind release.

### Missing technical, CI, and security risks

1. NIP-17 self-copy hook loop: per NIP-17, sending a DM also publishes a gift-wrapped copy to the sender's own npub so the sender's phone/desktop apps show sent history. gmind comms watch MUST detect self-authored inner rumors (rumor.pubkey == our_pubkey), record them with direction = "out" (or skip hook dispatch), and never invoke --hook on outgoing self-copies.
2. Dedup key and cold-start backfill flood: NIP-59 randomizes outer kind 1059 timestamps up to 48 hours in the past and wraps each recipient separately. Deduplication MUST persist inner rumor IDs (not outer kind 1059 wrap IDs) in a bounded local state file before running --hook, and comms watch should default to seeding/skipping pre-existing history or persisting a verified seen-set so a restart or fresh host never replays 48 hours of old hails into an agent hook.
3. Strict key domain separation: never reuse or derive the online Nostr nsec from the offline ML-DSA-44+Ed25519 officer signing key or Ghost Protocol pairing tokens. Compromising an online comms host must allow rotating only the peer npub in roster.toml without touching mission-signing authority.
4. NIP-44 size limit and multi-recipient relay throttling: NIP-44 enforces a hard 65,535-byte plaintext ceiling, and sending a room message to N peers publishes N+1 gift wraps (including self-copy). Enforce an explicit plaintext cap (for example 32 KiB, ample for hails and signed .gmind missions) and light inter-wrap pacing (100-200 ms) on --tribe fan-out so public relays do not rate-limit or drop bursts.
5. Deterministic offline unit/contract tests in CI: 3-OS CI must never talk to live public relays. Test gift-wrap/unwrap round-trips, roster allow-list rejection, revoked-peer rejection, self-copy suppression, rumor-ID dedup, rate-limit enforcement, and JSON hook envelope framing offline (using nostr-sdk's local-relay dev-dependency or pure in-memory nostr wrap/unwrap tests), keeping live relay + phone-client testing as an explicit pre-merge manual gate.

### Deletion candidates

- Nonexistent nostr-sdk feature flags (nip17, nip44, nip59) from the plan.
- Duplicate DPAPI boilerplate: share one small secret-file helper instead of copying CryptProtectData/CryptUnprotectData out of token_store.rs.
- Any 10-30 member room scaling work in v1 (keep to 1-to-1 plus at most 2-10 members if the live phone-client check passes; otherwise 1-to-1 only in v1).

### Answers to the open questions

1. Relays: verify 2-3 public NIP-59 relays live during prototyping, write them explicitly into comms.toml at comms init, and document a 1-file self-hosted relay fallback without building one.
2. Process topology: standalone gmind comms watch and CLI subcommands only, completely decoupled from gmind daemon run and from the Ghost Protocol named pipe so headless Linux/macOS agents run it directly.
3. Roster model: separate [[peers]] table in roster.toml (alias, npub, kind = "human" | "agent", revoked), keeping comms identity strictly separate from [[officers]] mission-signing keys.
4. Human interoperability: gate multi-p-tag rooms (up to 10 peers) on a live 3-member test against at least one real phone NIP-17 client; fall back to 1-to-1 only in v1 if rendering fragments.
5. Crate/CI budget: dedicated crates/gmind-comms behind a default-on comms feature on crates/gmind, explicitly pinning ring + rustls-tls-webpki-roots (empirically verified 20.3 s cold MinGW x86_64-pc-windows-gnu cross-compile), plus CI checks for both --no-default-features and --all-features and offline-only CI tests.
6. Security hygiene: JSON envelope via file path or stdin with untrusted_body, sender_verified, alias, npub, sender_kind, direction, received_at, rumor_id, and thread; suppress hooks on self-copies and already-seen rumor IDs; enforce NIP-44 size cap and per-recipient send rate limits.

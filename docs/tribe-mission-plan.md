# Tribe-scale plain-text mission sharing plan

This plan reworks ghost-mind's mission design around a tribe of pilots sharing plain-text missions in an adversarial MMO, where pilots fly different ships and fits, paste missions in chat, and must assume some shared missions could be authored by spies or compromised accounts.

## Design principles

1. Keep one compiled Rust safety certifier as the single safety authority. Nothing pasted from chat or loaded from a file may widen survival limits.
2. Shared missions are declarative data only, never executable code. Scripting languages (such as [Starlark](https://github.com/facebook/starlark-rust) or [WebAssembly](https://wasmtime.dev/)) may be used locally by an individual pilot if ever needed, never in pasted tribe missions.
3. Remove dangerous verbs by construction instead of relying on warnings. Community experience with [WeakAuras](https://github.com/WeakAuras/WeakAuras2) (where warnings did not prevent gold-stealing auras until mail, trade, and auction paths were blocked in code) and user-attention studies (Felt et al., 2012, finding 17% paid attention to permission screens and 3% answered comprehension questions) show that warning banners do not stop social-engineered losses.
4. Preview against the pilot's own ship and intel, then run exactly that preview. Copying [Terraform](https://developer.hashicorp.com/terraform)'s saved-plan model prevents silent replanning between review and execution.
5. Separate shared mission intent from the pilot's private local overlay. In an adversarial game where deception and infiltration are normal play, even a signed tribe mission must be checked against the pilot's local avoid lists, kill zones, and personal limits.

## What stays from the single-pilot foundation

The single-pilot foundation remains the base layer and is not replaced by a policy or scripting language:

- Compiled Rust safety certifier (`ghost-world` once thermal calibration and decision replay settle) with offline decision-log replay separating loosening flips (reject to allow) from tightening flips.
- Step-boundary binary swap and resume keyed on step index plus mission hash so operational updates do not restart missions from scratch.
- Typed Rust `Step` enum refusing unknown step kinds and unknown fields, replacing ad hoc linters.
- Target and module resolution by type or category (such as `category:Asteroid`, `Emergency Printer`, or `Leap`) instead of hardcoded object or module IDs.
- No runtime rules file, no hot reload, and no embedded policy language ([Cedar](https://www.cedarpolicy.com/) or [Common Expression Language (CEL)](https://cel.dev/)).

## Plain-text mission format

A mission can be written either as a versioned JSON envelope (`{"format": 1, ...}`) or in a compact plain-text format designed to paste directly into chat and audit by eye in seconds. Both compile into the exact same typed `Mission` (`Vec<MissionStep>` plus header, permissions, params, and requirements). A bare JSON list of steps is still parsed, so that `gmind lint` can say what its header has to declare, but nothing flies it.

Example plain-text mission:

```text
mission "Asteroid Shade Refuel"
format 1
allow scopes observe, nav, ship
allow actions travel, shade, refuel, wait
param wait_s: seconds = 30 [5..120]
---
travel category:Asteroid shade
refuel
wait $wait_s
```

Input hardening rules for the plain-text parser:

- Printable ASCII plus newline and tab only. Reject non-ASCII, control characters, and Unicode bidirectional override characters (Trojan Source, Boucher and Anderson 2023) so text rendered in chat parses identically to how it displays.
- Canonical formatting and hashing (`gmind fmt` and `gmind hash`) over the normalized AST so whitespace edits in chat cannot disguise changes and pilots can compare hashes cleanly.
- Reject unknown directives, unknown step verbs, unknown fields, and out-of-range parameter values at parse time.

## Top-of-file permission and scope block

Every plain-text (and `format: 1` JSON) mission begins with a short, machine-enforced permission block (`allow scopes ...` and optionally `allow actions ...`), modelled on [WebAssembly Interface Types (WIT)](https://component-model.bytecodealliance.org/design/wit.html) imports and [Deno](https://docs.deno.com/runtime/fundamentals/security/) least-privilege grants:

- Static soundness (no lying headers): the parser derives the exact scopes and action classes required by every step in the body and rejects the mission if any step exceeds what the top block declares, or if there is no such block. A spy cannot declare read-only `allow scopes observe` at the top and hide a `dock` or `uninstall` step lower down.
- Runtime least privilege: even if the pilot's paired Ghost Protocol token holds broader scopes (for example `observe, nav, cargo, ship, industry`), `gmind` caps execution of that mission to the intersection of the mission's declared permission block, the pilot's local overlay, and the shared-mission stripped-verb ceiling.
- Diff-only highlighting: because permission walls are skipped by most readers (Felt et al., 2012), `gmind explain` and `gmind plan` highlight any declared scope or action above the pilot's routine baseline (for example flagging `cargo`, `dock`, or `ship` module changes while keeping `observe` and `nav` quiet), and warn on unused permissions so headers stay tight.

## Shared-mission safety profile (stripped verbs)

Any mission loaded in shared or untrusted mode (the default for pasted or imported missions) is restricted at parse and lint time:

- Forbidden verbs: raw `call` (eliminating arbitrary RPCs such as jettison, ship boarding, self-destruct, wallet, or trade actions).
- Forbidden overrides: all risk-widening fields (`accept_risk`, `parked_ok`).
- Forbidden literals: hardcoded `ball_id`, `module_id`, `target_id`, and raw 3D coordinates (unless explicitly unlocked under a higher local/officer tier and still checked against local intel).
- Mandatory safe ending check: warn or refuse missions that leave the ship outside shade or undocked.

## Heterogeneous fleets: parameters, requirements, and patterns

Modelled on [Factorio 2.0 parameterised blueprints](https://factorio.com/blog/post/fff-392), [QGroundControl](https://docs.qgroundcontrol.com/) survey plans, and robotic mission patterns (Menghi et al., 2019):

- Named, typed, bounded parameters (`param name: type = default [min..max]`) prompted or passed via `--param name=value` when planning a run. No general expression or scripting evaluator; only simple typed substitution and bounded derived values if needed.
- Requirements header (`require module "Emergency Printer"`, `require salves >= 5`) validated against the pilot's live ship and cargo before step 1, separate from the `allow` permission/scope ceiling.
- Intent over coordinates: missions name object categories, types, landmarks, or patterns (`shade`, `gate_to`, `nearest_occluder`), and each pilot's machine computes concrete flight legs for their own ship's radius, speed, thermal profile, and starting location.

## Local private overlay (never shared)

Each pilot keeps a separate local overlay file (for example `~/.config/gmind/overlay.toml`) that mission import never reads, writes, or overwrites:

- Personal tighter limits (higher player clearance, lower shell injury ceiling, stricter overheat margin).
- Private intel and avoid zones (hostile pilots, kill-zone coordinates, forbidden systems or sites) fed in from personal or private tribe intel tools.
- Local bookmark aliases (for example mapping a private alias like `home_shade` locally without ever putting private coordinates in a shared mission).

The overlay can only tighten the compiled certifier; it can never loosen survival bounds, except that the pilots it calls friends are no danger until they attack.

## Two-phase execution: plan, then run the plan

Copying Terraform's saved-plan workflow, running a shared mission separates resolution from execution:

1. `gmind plan MISSION [--param k=v] --out run.plan.json` connects read-only, checks all `require` entries against the pilot's ship, resolves every target, module, and shade point against live space and the pilot's local overlay, runs preflight certification, and writes a concrete hashed plan file.
2. `gmind plan` prints a concise human summary focused on what matters: resolved targets, distances, expected thermal exposure, any warnings, and anything that differs from the pilot's defaults.
3. `gmind run run.plan.json` verifies the plan hash, checks that ship state and local intel have not materially drifted since planning (refusing and asking to re-plan if they did), claims the writer lease, executes the exact previewed steps under continuous safety monitoring, and releases the lease on exit.

`gmind explain MISSION` provides an offline plain-English walkthrough of any mission file before even connecting to the game.

## Trust tiers (optional, no certificate authority)

Trust tiers are kept flat and optional with no public-key infrastructure or certificate authority:

- Tier 0 (peer paste, default): declarative safe core only (no raw `call`, no risk overrides, no raw coordinates, no hardcoded IDs). Works immediately with zero key setup.
- Tier 1 (optional officer-signed missions): post-quantum hybrid `mldsa44-ed25519` signatures (finalized FIPS 204 ML-DSA-44 concatenated with RFC 8032 Ed25519, both halves required to verify, unpadded base64url wrapped at 64 columns in a `--- gmind-signature ---` trailer block, matched by 16-hex SHA-256 `kid`) verified offline against a local `roster.toml` (`gmind keygen`, `gmind sign`, `gmind verify` accepting files or stdin for Discord `.txt` attachments and chat pastes). Signatures prove authorship only; a compromised officer or spy still cannot bypass strict lint, the top `allow` block, the pilot's local intel overlay, or the compiled `ghost-world` certifier.

## Build order

1. Keep `gmind-client`, `gmind-mission`, and live macOS/Linux/Windows smoke testing rock-solid (done on CI across all three platforms; first live macOS test next).
2. Add `Mission` (`format: 1` envelope with `name`, `allow`, `params`, `requires`, `steps`) alongside bare JSON arrays in `gmind-mission`, plus strict ASCII plain-text parser, `gmind fmt`, `gmind hash`, and `gmind explain` (landed).
3. Add local overlay loading (`~/.config/gmind/overlay.toml`: tighter limits, avoid zones, local aliases) and enforce the stripped-verb shared-mission profile by default on imported missions (landed).
4. Implement two-phase `gmind plan --out FILE` and `gmind run FILE` with state-drift detection before execution (landed).
5. Move `ghost-world` into the public workspace and wire `cast`, `jump`, `harvest`, `craft`, and live backup escapes through `ghost-world::safety_filter` (landed).
6. Add optional post-quantum hybrid `mldsa44-ed25519` officer signing (`gmind keygen`, `gmind sign`, `gmind verify`) against a local `roster.toml` (landed).

## What stays out until triggered

| Cut or deferred | Trigger to revisit |
|---|---|
| Embedded scripting in shared missions (Starlark, Lua, Rhai, Wasmtime) | A proven tribe mission pattern that declarative steps plus typed parameters cannot express, and only inside a fuel-metered sandbox |
| Policy DSL (Cedar, CEL) | Recurring runtime boolean predicates that neither `ghost-world` physics nor the local overlay can express |
| Compact PQ signatures (`fndsa512-ed25519`) | Finalization of NIST FIPS 206 so inline signed missions fit under Discord's 2,000-character free-tier cap without `.txt` attachment fallback |
| Central mission registry or auto-updater | Active tribe mission library needing provenance and compromise handling modelled on The Update Framework (TUF) |

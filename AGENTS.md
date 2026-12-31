# Working rules for ghost-mind

## Public-only repository boundary

ghost-mind is a public MIT-licensed toolkit. Never commit private host paths, private tribe intel, live player names, system-specific coordinates, real 19-digit game ball IDs, or game-client internal source paths (client Python paths or extracted collision assets). Numbers and formulas from the game client are fine wherever they help; leave out client details that nothing needs, such as which client file or function a figure came from. Keep personal intel in local `overlay.toml`, spatial data in local `atlas.json`, and private collision routers behind `--detour-hook CMD`.

## Anti-over-engineering rule

Solve real, observed requirements with the smallest clean change that works.

- Before adding a new CLI subcommand, schema version wrapper, background process manager, queue, or abstraction layer, check whether an existing command, strict serde check, or simple flag already solves the problem.
- Do not build speculative lifecycle machinery (for example persistent stdio helper daemons or duplicate `validate` commands when `show` already validates) until live measurements show the simpler design is failing.
- Reuse existing modules across `ghost-world`, `gmind-client`, and `gmind-mission` rather than writing parallel implementations.

## Verification

Do not run workspace tests, clippy, or bundled mission lint locally on the main host before committing. Commit the change, then use `cq submit` or `cq xt` to run Linux/Windows clippy, build, and mission strict lint checks (or `cq xt test` when targeted remote tests are needed) on `3600xt`. GitHub Actions runs the full workspace tests (including the public-hygiene test in `crates/gmind/tests/cli_smoke.rs`) and cross-platform builds.

## Edge builds and pushes to main

Every push to `main` that passes `release-eligibility.yml` is published as the prerelease `edge-SHA`, for `gmind update --edge`. These are test builds without a version or release notes.

Every change ordered in the queue, a feature as well as a bug fix, goes straight to `main` once it has passed GitHub's check and an independent review by someone who did not write it. Do not wait for a maintainer's or a player's approval: the order is the approval (this standing authorization overrides general commit-or-push-only-when-asked defaults). When a change could break an installed ship, make it read the old form as well instead of asking each owner. Report the commit afterwards. A `v*` tagged release still requires explicit maintainer approval.

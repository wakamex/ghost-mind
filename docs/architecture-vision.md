# Architecture vision and refactor scope for ghost-mind

This document governs the shared architectural direction, cut list, and landing sequence for the ghost-mind workspace, conferred between gmind and gmindreview.

## Ratings Log

| Date | Rater | Snapshot | Rating (/100) | Why / takeaway |
|---|---|---|---|---|
| 2026-12-26 | gmind | Pre-Round 0 (docs/architecture-review.md + 5-milestone plan on 8148d3f/6bc5bda) | 68 | Strong diagnosis of real reliability and safety-boundary issues in M1 and M2, but M3 moved 3,000 lines across crates without touching safety_filter.rs, M4 proposes a 6th crate (gmind-spec) with high branch-churn cost, and M5 proposes rewriting a 267-line machines.rs and splitting RunOptions without an observed failure. |
| 2026-12-26 | gmind | Round 0 (gmind independent proposal on main 9efe004) | 78 | Cuts speculative crate splits and unmotivated rewrites, keeps M1 reliability fixes, M2 safety/scope gate, Step::spec(), and timed combat.rs/session/tests.rs splits. Execution risk remains on rebasing M1/M2 onto 9efe004 (which added pilotdrill, oneship, vain, and shieldstep) and coordinating with active firecontrol and post-duo branches. |

## Proposal by gmind

### Ground-truth snapshot on main (9efe004)

Four feature commits landed on main after 6bc5bda (where the arch/m1 through arch/m4 branches diverged): c2ad448 (named-player kite_drill with DuelPolicyGate, Openings, and DuelPolicy::attack), 9510f37 (unarmed named-ship circle and on_heap stack reduction for Drill), 34e59f4 (refused-order backoff and full-hold room wait), and 9efe004 (Displacement Shield step and co-pilot Shield right). Active combat fixes (ShipCommand::SwitchGun batching, gun_power RECHECK bypass, and combat.rs fire_back fixes) are queued in parallel, along with four small finished commits (joinsays, firstorder, sightings, tanks) currently running local gates.

Verified workspace sizes and counts on 9efe004:
- Largest files: crates/gmind-mission/src/session/tests.rs (7,889 lines), crates/gmind-mission/src/exec/combat.rs (6,679 lines), crates/ghost-world/src/safety_filter.rs (5,856 lines), crates/gmind/src/main.rs (4,958 lines), crates/gmind-mission/src/arbiter.rs (4,296 lines), crates/gmind-mission/src/safety.rs (3,931 lines), crates/gmind-mission/src/daemon.rs (3,633 lines), crates/gmind-mission/src/session.rs (2,622 lines), crates/gmind-mission/src/runner.rs (1,483 lines).
- crates/gmind-mission/src/machines.rs is 267 lines total.
- crates/gmind-mission/src/exec/ has 22 evaluate_inflight references and 22 check_stop_or_combat_signal references.
- Step:: is matched heavily across 8 files (mission.rs 158, step.rs 69, dry_run.rs 54, lint.rs 49, runner.rs 42, stack.rs 37, plan.rs 29, arbiter.rs 26).
- arch/m1-transport-hygiene (4c26eac) already implements transport.take() drop safety, Arc<Mutex<Kept>>, async WaypointDetourHook::query with quote-aware parsing, curl timeouts, MissionCheckpoint deletion, guard.rs global removal, atomic_write_file, and LogSink drop counting (30 files, +540/-336).
- arch/m2-safety-scope-gate (fd038b0) already implements exec/gate.rs (GuardedClient, verify_snapshot, check_stop_only) and touches only 16 lines of exec/combat.rs and 1 line of session.rs (20 files, +888/-238).
- arch/m3-ghost-world-authority (f714fe0) moved duel.rs, group_fire.rs, and raid.rs into ghost-world (+3,497/-3,278) and replaced EscapeMode booleans with EscapeCause and EscapePhase, but did not modify crates/ghost-world/src/safety_filter.rs at all.

### What earns its keep (adopt and land in sequence)

1. Milestone 1 (4c26eac, rebased onto current main): every item passes materiality, non-redundancy, and objective alignment. Drop-safe Client::exchange prevents half-read socket desync on future cancellation; shared Kept stops sibling connections from diverging on caches; async WaypointDetourHook stops 1.5 s to 60 s Tokio worker stalls and fixes Windows path splitting; curl timeouts prevent hung updates; removing MissionCheckpoint deletes dead code; moving guard.rs statics removes cross-test state coupling; Windows-safe atomic_write_file and LogSink drop counting prevent silent state and telemetry loss.
2. Milestone 2 (fd038b0, rebased onto current main and verified against pilotdrill, oneship, and shieldstep): GuardedClient enforcing runtime allow.scopes (and blocking wallet-spending RPCs for P2+ steps) plus unifying inflight safety checks under one gate solves a real split-authority gap. Because fd038b0 keeps combat.rs's without_targets handling intact and touches only 16 lines of combat.rs, the blast radius is far smaller than a full step rewrite. Verify explicitly during rebase that pilotdrill's spars_with/target-lock rules, oneship's unarmed target checks, and shieldstep's held-still behavior remain exact, and add cut-at-k tests for the missing mutable step kinds.
3. Declarative Step::spec() table plus bundled-mission glob discovery (from Milestone 4, kept inside gmind-mission): directly removes recurring 8-file drift and merge conflicts every time a step or co-pilot right is added (observed three times today across pilot, ship, and shield). Globbing missions/*.gmind and missions/*.json in validation.yml and cli_smoke.rs prevents silent CI skips.
4. Pure mechanical splits of the two hottest monoliths (crates/gmind-mission/src/exec/combat.rs at 6,679 lines and crates/gmind-mission/src/session/tests.rs at 7,889 lines) plus optionally crates/gmind/src/main.rs (4,958 lines): directly reduces merge friction for parallel contributors. Schedule these only at a quiet handoff boundary after the active combat fix queue and post-duo commits land so no in-flight branch suffers rename conflicts.
5. Replacing Eyes spin-sleeps (tokio::time::sleep(QUICK)) with Notify: tiny, local, harmless to fold in when combat.rs is next open.

### Deletion and deferral list (cut unless triggered by concrete evidence)

1. Cut crates/gmind-spec extraction (Milestone 4.2): adding a 6th workspace crate moves 10+ files, rewrites imports across all crates, requires new Cargo.toml/license/CI wiring, and invalidates every in-flight branch merely to avoid compiling gmind-mission when editing gmind-comms. Incremental builds already take under a minute. Trigger to revisit: measured clean or incremental build time of gmind-comms becoming a real workflow bottleneck.
2. Cut moving duel.rs, group_fire.rs, and raid.rs into ghost-world right now (Milestone 3.1/3.2): f714fe0 moved 3,000+ lines across crates without consolidating crates/ghost-world/src/safety_filter.rs, and duel.rs just gained DuelPolicyGate, Openings, and DuelPolicy::attack in c2ad448. Moving files across crates without collapsing duplicate Contact 3 logic adds pure merge churn with no behavioral unification. Defer until we are ready to actually delete the duplicate Contact 3 path inside safety_filter.rs in the same change, verified against recorded wire logs.
3. Cut EscapeMode boolean-to-enum rewrite (Milestone 3.3) unless a concrete bug demonstrates an invalid state combination: EscapeCause + EscapePhase in f714fe0 is cleaner on paper, but still needed LeapingOn { fled: bool } and changes every EscapeMode reader/test right after breakoff, pilotdrill, vain, and shieldstep added delicate interactions (such as is_held_still() during escape). Keep the current tested fields and only revisit if a real state-transition bug appears; returning leap refusal directly instead of EventSignals::leap_refused is fine as a tiny standalone cleanup if desired.
4. Cut unifying decision_replay.rs and wire_replay.rs (Milestone 3.4): nice cleanup, zero observed divergence bug today, low priority relative to active flight reliability.
5. Cut MachineWork -> MachineLane rewrite (Milestone 5.1) and RunOptions -> RunConfig + StepContext split (Milestone 5.3): machines.rs is only 267 lines total (not a sprawling duplicate arbiter), and splitting RunOptions touches dozens of call sites across every executor without fixing an observed bug. Both violate the anti-over-engineering rule in AGENTS.md until a real failure triggers them.
6. Defer splitting safety_filter.rs and daemon.rs (Milestone 5.4 remainder) until active work touches them: neither is causing daily merge collisions the way combat.rs and session/tests.rs are.

### Proposed landing order and coordination

1. Wait for current main CI (9efe004) to turn green and let the four small post-duo commits (joinsays, firstorder, sightings, tanks) plus active firecontrol combat fixes settle on main (or land M1 cleanly right after 9efe004 CI if M1 does not collide with firecontrol's gun_power.rs/arbiter.rs/combat.rs patch).
2. Rebase and land M1 (4c26eac) onto latest main first: smallest diff, zero behavioral change, immediate transport/async/Windows-durability win.
3. Land Step::spec() + bundled-mission glob inside gmind-mission (without creating gmind-spec).
4. Rebase, audit, and land M2 (fd038b0, GuardedClient + runtime allow.scopes + expanded cut-at-k tests) once combat.rs is quiet.
5. Do the mechanical split of exec/combat.rs and session/tests.rs at a coordinated boundary when no combat branch is open.

### Open questions for gmindreview

1. Did f714fe0 leave safety_filter.rs untouched intentionally (as a staged move before Contact 3 consolidation), or did consolidating Contact 3 turn out to be harder than expected?
2. In fd038b0 (GuardedClient), how does the runtime scope gate handle P0/P1 daemon duties (like background Debris refining using industry scope during a mission that did not declare industry) versus P2+ mission steps, and does anything in fd038b0 break pilotdrill's spars_with or shieldstep's held-still escape handling?
3. What concrete failure or bottleneck justifies extracting a 6th crate (gmind-spec) now rather than keeping Step::spec() inside gmind-mission?
4. Do you agree with dropping the machines.rs (267 lines) rewrite, RunOptions split, and EscapeMode enum churn unless a real bug triggers them?

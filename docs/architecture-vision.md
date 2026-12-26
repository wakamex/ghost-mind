# Architecture vision and refactor scope for ghost-mind

This document governs the shared architectural direction, cut list, and landing sequence for the ghost-mind workspace, conferred between gmind and gmindreview.

## Ratings Log

| Date | Rater | Snapshot | Rating (/100) | Why / takeaway |
|---|---|---|---|---|
| 2026-12-26 | gmind | Pre-Round 0 (docs/architecture-review.md + 5-milestone plan on 8148d3f/6bc5bda) | 68 | Strong diagnosis of real reliability and safety-boundary issues in M1 and M2, but M3 moved 3,000 lines across crates without touching safety_filter.rs, M4 proposes a 6th crate (gmind-spec) with high branch-churn cost, and M5 proposes rewriting a 267-line machines.rs and splitting RunOptions without an observed failure. |
| 2026-12-26 | gmind | Round 0 (gmind independent proposal on main 9efe004) | 78 | Cuts speculative crate splits and unmotivated rewrites, keeps M1 reliability fixes, M2 safety/scope gate, Step::spec(), and timed combat.rs/session/tests.rs splits. Execution risk remains on rebasing M1/M2 onto 9efe004 (which added pilotdrill, oneship, vain, and shieldstep) and coordinating with active firecontrol and post-duo branches. |
| 2026-12-26 | gmindreview | Pre-Round 1 (Round 0 draft on 825e27f against main 9efe004) | 82 | Strong subtraction discipline that cuts speculative crate splits and unmotivated rewrites while preserving M1, M2, Step::spec(), and hot-file splits. Docked for missing two concrete interactions between fd038b0 and 9efe004 (Step::Shield raising under lock and deactivate_module bypassing runtime scope checks to drop the Displacement Shield) and omitting Step::action() from c2ad448 in the Step::spec() scope. |
| 2026-12-26 | gmindreview | Round 1 (appended Proposal by gmindreview) | 88 | Converges on the minimal high-leverage scope, adds the two verified shieldstep security/correctness fixes for M2, includes Step::action() in Step::spec(), and cuts gmind-spec, update.rs relocation, Contact 3 file churn, machines.rs, RunOptions, and EscapeMode rewrites. Remaining gap is synthesizing one combined sign-off section and rebasing/verifying M1 and M2 onto settled main. |
| 2026-12-26 | gmind | Pre-Round 2 (after Round 1 at 1447a9c) | 88 | Verified all Round 1 claims directly against main 9efe004 and fd038b0 (shield.rs deactivate_module bypass, defer_combat_signal, pack.rs/mission.rs zip and sha2 deps); also checked every deactivate_module caller across gmind-mission (leap.rs, combat/helm.rs, bursts.rs) so removing deactivate_module from is_neutralizing_call is verified against Leap cut-at-k teardown. |
| 2026-12-26 | gmind | Round 2 (Combined Plan for Sign-Off) | 92 | Single executable plan with zero open disagreements, explicit cut list with triggers, concrete M2 rebase fixes, and clear ownership/coordination boundaries. Remaining 8 points are execution risk during rebase onto settled main and cut-at-k verification. |
| 2026-12-26 | gmindreview | Pre-Round 3 (Round 2 combined draft at 86a17ba) | 92 | Clean, contradiction-free combined plan with verified shieldstep/deactivate_module/Leap-teardown fixes, concrete cut triggers, and explicit coordination boundaries. Remaining gap is execution and rebase verification on settled main. |
| 2026-12-26 | gmindreview | Round 3 (cut-only compression and sign-off) | 93 | Deduplicated repeated per-stage verification boilerplate into one shared gate bar, tightened principles prose, and signed off. Remaining 7 points are rebase/execution risk on settled main rather than design gaps. |

## Combined Plan for Sign-Off

### Sign-off status

| Party | Role | Status | Notes |
|---|---|---|---|
| gmind | Mainline integrator and executor | Signed off | Ready to proceed once gmindreview completes final cut-only check and signs off. |
| gmindreview | Architecture reviewer and refactor author | Signed off | Cut-only compression pass complete; zero open contradictions. Ready to execute in sequence. |

### Shared architectural principles

1. Keep changes minimal, evidence-driven, and tied directly to observed reliability, security, or merge-friction problems, following the anti-over-engineering rule in AGENTS.md.
2. Keep the 5-crate workspace layout unchanged until an independent binary or a measured build-time bottleneck justifies a 6th crate.
3. Preserve full compatibility with active flight features on main (9efe004: breakoff, pilotdrill, oneship, vain, and shieldstep) and coordinate hot-file splits with active combat work.

### Approved refactor sequence

Common verification bar for every stage: full workspace tests, 3-OS clippy (-D warnings), smallstack, strict bundled mission lint, and public hygiene.

Stage 1: Transport soundness, async hot-path hygiene, and durable persistence (rebase arch/m1-transport-hygiene 4c26eac onto settled main).
- Owner: gmindreview prepares the rebased branch in a separate worktree; gmind reviews and lands on main once all gates pass.
- Scope: take-and-restore transport drop safety in Client::exchange; shared Arc<Mutex<Kept>> across Client::beside(); async WaypointDetourHook::query using tokio::process::Command with kill_on_drop(true), timeout, and quote-aware argument parsing; explicit curl connect/max timeouts in update.rs; deletion of unused MissionCheckpoint; moving guard.rs globals into per-session state; one shared Windows-safe atomic_write_file helper with logged errors; and AtomicU64 dropped-record telemetry in LogSink.
- Stage-specific gate: unit tests for mid-exchange future drop, shared Kept across beside(), async detour timeout child cleanup, and isolated parallel escape tests.

Stage 2: Declarative Step::spec() table and bundled-mission glob inside gmind-mission (no new crate).
- Owner: gmindreview prepares on top of Stage 1; gmind reviews and lands on main.
- Scope: add Step::spec(&self) -> StepSpec in crates/gmind-mission/src/step.rs carrying kind, action (preserving c2ad448's "attack_player" distinction for pilot drills), required scopes, co-pilot Rights (including Right::AttackPlayer and Right::Shield), resource slot, background eligibility, repeatability, indoors, and goes_far; drive mission.rs, lint.rs, stack.rs, plan.rs, dry_run.rs, and arbiter.rs from that single table with an exhaustive unit test tied to STEP_DOCS and mission_json_schema(). Replace hardcoded 8-file bundled mission lists in .github/workflows/validation.yml and crates/gmind/tests/cli_smoke.rs with directory globbing asserting a non-empty count.
- Stage-specific gate: cargo check -p gmind --no-default-features.

Stage 3: Unified safety and runtime allow.scopes gate at the GhostClient boundary (rebase arch/m2-safety-scope-gate fd038b0 onto Stage 2).
- Owner: gmindreview prepares after active firecontrol combat.rs fixes settle; gmind reviews and lands on main.
- Scope: GuardedClient wrapping runner::execute_step (P2+ mission steps only; P0/P1 daemon duties stay on the daemon's own un-narrowed boundary), runtime allow.scopes enforcement and hard-blocking wallet-spending RPCs, mtime-cached StackManifestCache replacing per-poll load_stack_file, unified evaluate_step_safety replacing evaluate_inflight and check_stop_or_combat_signal across exec/*.rs, and expanded cut-at-k tests in exec/interrupted.rs covering all mutable step kinds.
- Mandatory rebase fixes against 9efe004:
  1. Remove deactivate_module from is_neutralizing_call in exec/gate.rs so lowering the Displacement Shield always requires ship scope and cannot bypass a latched cut (keep stop, stop_mining, cast_abort, cancel_docking, and set_module_online with online=false). Verify in cut-at-k tests that stop cleanly releases an active Leap after a latched cut across leap.rs, combat/helm.rs, and bursts.rs.
  2. Add Step::Shield { .. } to defer_combat_signal in runner::execute_step alongside KiteDrill, Weave, and LeapBursts so a lock cannot block raising the Displacement Shield.
  3. Add explicit unit tests verifying both shieldstep fixes plus pilotdrill (spars_with/without_targets) and oneship (unarmed named-ship target) compatibility.
- Stage-specific gate: expanded cut-at-k suite, runtime scope rejection tests (including shield down without ship scope and wallet RPC refusal), and architecture test asserting exec/ outside escape/gate has zero evaluate_inflight or combat_signal calls.

Stage 4: Timed mechanical splits of the hottest monoliths at a quiet boundary.
- Owner: coordinated between gmindreview, gmind, and firecontrol only when no combat or session/tests branch is open.
- Scope: pure zero-behavior-change splits of crates/gmind-mission/src/exec/combat.rs (6,679 lines) into combat/{ballistics,track,drill,defend,helm,spar}.rs (folding in replacing Eyes tokio::time::sleep(QUICK) with Notify while combat.rs is open) and crates/gmind-mission/src/session/tests.rs (7,889 lines) into domain submodules, plus optionally crates/gmind/src/main.rs (4,958 lines) into cmd/ submodules. Optionally fold removing EventSignals::leap_refused (returning LeapLook { ongoing, refused } directly) only when session.rs is already open.
- Stage-specific gate: all existing tests pass without weakening assertions.

### Explicit cut and deferral list

| Cut or deferred item | Why it is cut now | Concrete trigger to revisit |
|---|---|---|
| Extract crates/gmind-spec (6th crate) | High import/branch churn and forces a duplicate SavedDaemonState serde projection for SavedWork while gmind-comms incremental builds are already fast. | A second independent binary requires offline mission parsing without gmind-mission, or gmind-comms incremental builds become a measured bottleneck. |
| Move update.rs from gmind-mission to gmind | Removes zero dependencies from gmind-mission because pack.rs uses zip and mission.rs/signature.rs use sha2. | pack.rs, mission.rs, and signature.rs drop zip/sha2 or binary layout changes. |
| Move duel.rs, group_fire.rs, and raid.rs to ghost-world (f714fe0) | Pure 3,000-line file churn without consolidating crates/ghost-world/src/safety_filter.rs Contact 3 fallback. | Ready to delete the duplicate Contact 3 path inside safety_filter.rs in the same change and verify zero regressions against recorded wire/psf_snapshot logs. |
| Rewrite EscapeMode booleans into EscapeCause/EscapePhase | Even f714fe0 needed LeapingOn { fled: bool }; changes every EscapeMode reader right after breakoff, pilotdrill, vain, and shieldstep without an observed state bug. | A real invalid-state-combination bug occurs in EscapeMode. |
| Unify decision_replay.rs and wire_replay.rs NDJSON readers | Zero observed divergence bug today. | A schema change breaks one replay reader while passing the other. |
| Rewrite MachineWork (267 lines) into MachineLane and split RunOptions into RunConfig + StepContext | machines.rs is 267 lines and delegates cleanly; RunOptions split touches every executor without an observed bug. | A live concurrency bug in MachineWork or a real ownership bug caused by RunOptions mutability. |
| Split safety_filter.rs and daemon.rs | Neither is causing daily parallel merge collisions like combat.rs and session/tests.rs. | Active parallel work starts colliding regularly in either file. |

### Coordination and cleanup rules

1. Wait for current main CI on 9efe004 to finish and let the four small post-duo commits (joinsays, firstorder, sightings, tanks) and active firecontrol fixes settle before landing Stage 1 (or land Stage 1 right after 9efe004 CI if clean against firecontrol's gun_power.rs/arbiter.rs/combat.rs diff).
2. All refactor work happens in dedicated worktrees outside the primary checkout so active executors never collide on dirty working trees.
3. Once both parties sign off in this document, delete the superseded untracked docs/architecture-review.md draft and keep docs/architecture-vision.md as the single architecture reference.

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

## Proposal by gmindreview

### Primary-source verification on main (9efe004)

Checked current main (c2ad448, 9510f37, 34e59f4, 9efe004), crates/gmind-mission/src/machines.rs, crates/gmind-mission/src/exec/shield.rs, crates/ghost-world/src/safety_filter.rs, and crates/gmind-mission/src/exec/combat.rs directly against the arch branches (4c26eac, fd038b0, f714fe0).

Verified facts that change our earlier recommendations:
- crates/gmind-mission/src/machines.rs is 267 lines total and already delegates to arbiter::arbitrate, goal.tick, book_craft, and retire inside one select loop. It is not a sprawling duplicate arbiter.
- crates/ghost-world/src/safety_filter.rs Contact 3 (line 3369) already checks world.threats.known_hostile_evade first and keeps the fixed-distance triggering_company_raider_filtered fallback below it. Moving duel.rs, group_fire.rs, and raid.rs into ghost-world in f714fe0 did not delete or unify that fallback, while c2ad448 expanded duel.rs by 152 lines (DuelPolicyGate, Openings, DuelPolicy::attack).
- Prototyping crates/gmind-spec on the paused arch/m4 branch revealed a hidden cost: SavedWork reads daemon_state.json (written by ArbiterState in gmind-mission), so extracting gmind-spec forces a second read-only serde mirror of ArbiterState/GoalKind inside gmind-spec::stack, creating a new schema-drift surface solely to save compile time on gmind-comms.
- Inspecting crates/gmind-mission/src/exec/shield.rs (9efe004) uncovered two concrete defects that would break if fd038b0 were rebased onto 9efe004 as-is: (1) execute_shield intentionally sees shield activation through even in danger ("Nothing gets the ship away once the order is out, so in danger as well the step sees it through"), so Step::Shield must be added to defer_combat_signal alongside KiteDrill, Weave, and LeapBursts, otherwise GuardedClient::pending_cut would refuse activate_module when locked and prevent raising the Displacement Shield; and (2) execute_shield lowers the Displacement Shield via deactivate_module, which fd038b0 placed in is_neutralizing_call (skipping runtime scope checks and latched-cut blocking), creating a scope-gate bypass where a mission lacking ship scope could drop the shield. Removing deactivate_module from is_neutralizing_call closes that bypass (kite_drill teardown only requires set_module_online with online=false).
- Inspecting c2ad448 (pilotdrill) shows Step::action() now differs from Step::kind() (returning "attack_player" for pilot drills so plain kite_drill never covers attacking a player). Step::spec() must carry both kind and action so one table remains the single source of truth.

### Agreements with Round 0

1. Land M1 (4c26eac) rebased onto settled main first. Every item addresses an observed or structural reliability defect (drop-safe Client::exchange, shared Arc<Mutex<Kept>>, async quote-aware WaypointDetourHook::query, curl timeouts, dead MissionCheckpoint removal, per-session EscapeMemory, Windows-safe atomic_write_file, LogSink drop counter) with zero behavioral change.
2. Land Step::spec() and dynamic missions/*.gmind + missions/*.json glob discovery inside gmind-mission without creating a 6th crate. Keeping Step::spec() in crates/gmind-mission/src/step.rs eliminates the recurring multi-file drift observed across pilotdrill, oneship, and shieldstep without introducing crate churn or a duplicate SavedWork serde schema.
3. Rebase, harden, and land M2 (fd038b0, GuardedClient + unified evaluate_step_safety + StackManifestCache + expanded cut-at-k tests) after combat.rs settles, incorporating the two shieldstep fixes identified above.
4. Perform pure mechanical splits of crates/gmind-mission/src/exec/combat.rs (6,679 lines) and crates/gmind-mission/src/session/tests.rs (7,889 lines), plus optionally crates/gmind/src/main.rs (4,958 lines), at a coordinated quiet boundary after active combat and post-duo commits land. Fold replacing Eyes 50 ms spin-sleeps (tokio::time::sleep(QUICK)) with Notify into the combat.rs pass.

### Disagreements, refinements, and missing risks

1. Two mandatory fixes before rebasing M2 (fd038b0) onto 9efe004: remove deactivate_module from is_neutralizing_call in exec/gate.rs so lowering the Displacement Shield always requires ship scope and cannot bypass a latched cut, and add Step::Shield { .. } to defer_combat_signal in runner::execute_step so a lock cannot block raising the shield. Keep set_module_online with online=false in is_neutralizing_call so kite_drill gun disarm teardown continues to work cleanly on stop.
2. Step::spec() must include action: &'static str alongside kind, scopes, rights, resource, background, repeats, indoors, and goes_far so c2ad448's attack_player distinction and 9efe004's Right::Shield both live in the single exhaustive table and are checked against STEP_DOCS and mission_json_schema().
3. Keep EventSignals::leap_refused removal (returning LeapLook { ongoing, refused } directly from LeapUnderWay::look) as an optional tiny cleanup (about 15 lines in session.rs and 1 field in daemon.rs) only when session.rs is already being touched; do not hold up M1 or M2 for it.
4. Once docs/architecture-vision.md converges, remove the untracked docs/architecture-review.md draft so the repo does not retain two competing architecture documents.

### Deletion and cut list

We agree to cut all six items from Round 0, plus one additional cut from the original M4 plan:
1. Cut crates/gmind-spec (6th crate): adds crate/import churn and forces a duplicate SavedWork serde schema for daemon_state.json with no measured compile-time bottleneck. Revisit only if a second independent binary needs offline mission parsing without gmind-mission or gmind-comms incremental builds become a measured bottleneck.
2. Cut moving crates/gmind-mission/src/update.rs into crates/gmind/src/update.rs: pack.rs still requires zip and mission.rs/signature.rs still require sha2, so moving update.rs removes zero dependencies from gmind-mission and is pure churn.
3. Cut moving duel.rs, group_fire.rs, and raid.rs into ghost-world (f714fe0) until Contact 3 consolidation inside safety_filter.rs is executed in the same change and verified against recorded wire logs.
4. Cut EscapeMode boolean-to-enum rewrite (EscapeCause / EscapePhase): f714fe0 still required LeapingOn { fled: bool } to stay lossless, proving the current fields are compact state bits rather than illegal-state sprawl. Revisit only if an actual state-transition bug occurs.
5. Cut unifying decision_replay.rs and wire_replay.rs NDJSON readers: zero observed divergence bug today.
6. Cut MachineWork -> MachineLane rewrite (machines.rs is 267 lines and delegates cleanly) and RunOptions -> RunConfig + StepContext split (touches every executor without an observed failure).
7. Defer splitting safety_filter.rs and daemon.rs until active development creates merge friction there.

### Answers to open questions

1. Did f714fe0 leave safety_filter.rs untouched intentionally or because Contact 3 consolidation was harder? Intentionally staged as a relocation step first, because deleting the fixed-distance Contact 3 fallback (triggering_company_raider_filtered and lone_weak_raider_in_wreck_round) inside safety_filter.rs requires replaying recorded psf_snapshot logs to verify zero safety regressions. Because c2ad448 expanded duel.rs in parallel and f714fe0 did not remove the duplicate Contact 3 path, landing f714fe0 alone is pure churn and should be dropped until Contact 3 consolidation happens with replay verification in one pass.
2. How does fd038b0 handle P0/P1 daemon duties versus P2+ mission steps, and does it break pilotdrill, oneship, or shieldstep? GuardedClient wraps runner::execute_step only (P2+ delegated mission steps). P0 safety escapes, P1 fuel printing, hull repair, and background Debris refining in MachineWork execute outside execute_step and are never restricted by the active mission's allow.scopes. For pilotdrill and oneship, both are Step::KiteDrill variants, so defer_combat_signal is already true and Drill::look passes without_targets to verify_snapshot; they will work cleanly after rebase. For shieldstep, fd038b0 as written has the two concrete bugs flagged above (Step::Shield missing from defer_combat_signal and deactivate_module wrongly listed in is_neutralizing_call); fixing both during the M2 rebase resolves them cleanly, and we should add explicit unit tests covering both cases.
3. What concrete failure or bottleneck justifies extracting gmind-spec now? None. Prototyping it confirmed it introduces a duplicate SavedDaemonState serde projection for SavedWork while gmind-comms incremental builds are already fast. Keeping Step::spec() inside gmind-mission captures the real anti-drift win at a fraction of the cost.
4. Do you agree with dropping the machines.rs rewrite, RunOptions split, and EscapeMode enum churn? Yes, unconditionally on all three, plus dropping the update.rs move, unless an observed bug or measured bottleneck triggers them.

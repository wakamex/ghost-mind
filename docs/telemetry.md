# Operational telemetry

Use `gmind daemon run --stack stack.toml --log watch.ndjson` to produce local UTF-8 newline-delimited JSON. Omit `--log` to disable it. A one-shot flight that takes `--log` uses the same session and arbiter. Shadow mode records observations without piloting. A collector can follow the file, checkpoint, spool and deliver records independently. Ghost Mind has no telemetry endpoint, remote acknowledgement, scoring rules or delivery credentials. Keep these files private. They include game data, arguments and error details.

## Wire contract

Each line is a JSON object. Validate new lines with the [JSON Schema](telemetry.schema.json). Existing `v: 1`, `src`, `kind`, `name`, `seq`, `ts_ms`, poll, decision, event and replay payloads remain readable. New records add `schema_version: 2`. Operational records have `kind: "operation"`, an event `name` and a `payload` object. Consumers must ignore unknown names and fields and parse by key, independent of JSON key order. Missing or null means unavailable. A future incompatible change requires a new schema version. Older logs lack these IDs and may number records after dequeue. Do not infer loss-free coverage from their sequences.

| Field | Meaning |
| --- | --- |
| `producer_id` | Set `GMIND_PRODUCER_ID` to a stable, unique opaque identifier for a pilot installation. The fallback hashes host, source label and absolute log path. Moving the log, changing host or changing mode may change the fallback. |
| `boot_id`, `stream_id` | Process nonce and instance of the local sink. Opening another sink in the same process creates a distinct stream. |
| `session_id` | Connection epoch, replaced when the pilot reconnects. Startup records use the initial epoch. |
| `asset_id` | Latest known persistent ship item ID as a decimal string. Unknown until observed. A transient ball ID is never substituted. |
| `seq` | Unsigned source sequence starting at 1, shared across clones, reconnects and rotations of one sink. Allocated before queue admission, including rejected observations. |
| `ts_us`, `ts_ms` | Observer Unix time in microseconds and its millisecond floor. Use integer arithmetic. Notification time is captured after decoding, before the event queue. Poll time is captured at return to the caller, shared by all results in a batch. `took_ms` measures elapsed request time, including client retries. |
| `game_time` | Original game clock in seconds when present, independent of local observation time. The two clocks can disagree. |
| `mission`, `mission_execution_id`, `assignment_id` | Stack or runner label, opaque execution ID and external assignment correlation. Execution ID is independent of the template digest and persists with the active goal in daemon state. |
| `step_id`, `step_index`, `action_id` | Step identity within an execution, zero-based cursor and unique arbiter order attempt. Calls made while executing an order share its action ID. A repeatable round stays on one logical step. Concurrent orders have separate IDs. |

For external assignment correlation set `assignment_id` on a stack entry. It defaults to the entry ID. Assign a new stack ID to dispatch the same completed mission again. Editing correlation metadata does not restart work or modify the mission hash. Existing state and stacks without these optional fields load unchanged.

```toml
format = 1
[[missions]]
id = "supply-run-17"
assignment_id = "dispatch-83"
priority = 1
path = "missions/print-fuel.gmind"
```

## Reading transitions

Group by execution, then step and action where supplied. Keep simultaneous missions, jobs and wait intervals separate.

| Events | Definition |
| --- | --- |
| `mission_accepted`, `mission_queued` | A validated goal joined the live session. The acceptance payload includes priority, template digest, step count and starting cursor. Rejected files do not produce executions. |
| `mission_started` | The first step was entered. Ship contention can leave a goal queued. |
| `mission_paused`, `mission_resumed`, `mission_preempted_by_safety` | Two distinct records share the `mission_paused` name. Under `kind: "operation"`, an interruption such as `thermal_recovery` or `safety_intervention` suspends a running mission while a surviving goal may continue. Under `kind: "decision"`, a coordinator switch pause emits `mission_paused` with `reason: "paused"`, `order_id`, 0-based resume `step`, and `detail` (`to_job`, `stopped_at`, `safe_action`) once the ship is secured (or securing times out). Coordinators watching for switch completion should filter by `kind == "decision"`, `reason == "paused"`, and `order_id`. |
| `mission_blocked`, `mission_unblocked` | A missing prerequisite or competing order prevents progress, then releases the hold. |
| `mission_restored`, `mission_restarted` | A persisted goal is loaded with its prior ID, or old state lacked one and receives a new ID. Restore reasserts the cursor. Upsert a repeated step ID. |
| `mission_completed`, `mission_failed`, `mission_cancelled` | Terminal success, abandonment after failure, or removal/operator cancellation. Stopping a daemon with saved work suspends that work. |
| `step_entered`, `progress_changed` | The arbiter reached a step. `step`, `resource_slot` and `expected` describe the executor, claim and completion condition. `progress` is an executor checkpoint or a typed measurement such as capacitor MJ or batches. Several steps may finish in one tick. |
| `step_waiting`, `step_blocked`, `step_resumed` | A step is waiting, cannot proceed or has resumed. A wait can lead directly to a terminal event. |
| `step_completed`, `step_failed`, `step_timed_out`, `step_cancelled` | The arbiter advanced the step, gave up, exhausted a timeout or cancelled it. Completion `basis` says what was proved. |
| `action_started`, `action_succeeded`, `action_failed`, `action_cancelled`, `action_retry_scheduled` | An order claimed a slot, the executor returned, failed, was dropped, or scheduled another attempt. Each retry creates a new action. Failure codes include `timeout`, `cooldown`, `missing_resources`, `insufficient_cargo_space`, `invalid_params` and fallback `execution_error`. Keep the accompanying detail for diagnostics. |
| `command_accepted`, `command_failed` | Reply to a non-observe catalog command, with its command name, response wait ID and structured RPC failure when available. An accepted job can continue producing for hours. Follow the industry observations, collection and step completion. A raw call step explicitly ends at response. Never infer arrival, damage or delivery from a command alone. |
| `activity_changed`, `resource_contended`, `resource_resumed` | Snapshot of observed active slots, a competing claim and its release. Slots include hull motion, miner or weapon, cast, keyed printers, cargo transfer, ship system and repair unit. A combat contact is evidence of contact only. Pending cargo and other calls can overlap motion, repairs and production. |
| `connected`, `disconnected`, `reconnected`, `ship_changed`, `lease_changed`, `controller_handover` | Game connection, ship identity and local writer ownership changes. The first ship observation has no previous ID. A handover reports local control acquired or relinquished, without guessing who controls a released ship. |

## Waits

Pair `wait_entered` and `wait_exited` by `payload.wait_id` for nested command, game and executor waits. For goal waits use execution and step, for controller or connection waits use `payload.scope` and session. A reason change closes the previous interval. Terminal records close outstanding work. Treat open waits across loss or shutdown as incomplete. Available context includes `expected_duration_ms`, absolute `until_ms`, `timeout_ms`, `requires`, `until`, event names, resource slot and competing owner. An event timeout can be one poll of a longer wait.

| Stable reason | Observation |
| --- | --- |
| `planned_rest` | A timed mission wait |
| `no_assignment` | No active goal |
| `command_response` | Outstanding command or order |
| `game_event` | Waiting on named game notifications |
| `cooldown` | Recharge, laser readiness or cast cooldown |
| `production_completion` | Machine job pending |
| `missing_resources` | Requirements or fuel unavailable |
| `insufficient_cargo_space` | Inadequate room |
| `another_asset` | Another ship must clear the beam |
| `writer_lease` | Waiting to claim writer control |
| `navigation_progress` | Motion or Leap still under way |
| `thermal_recovery` | Cooling or seeking shade |
| `safety_intervention` | Guard action or safety constraint |
| `manual_operator_hold` | Operator park or controlled suspension |
| `scheduler_delay` | Waiting for a turn, next round, loaded session or fresh reading |
| `disconnection` | Connection lost |
| `retrying_action` | Retry after unsuccessful work |
| `unknown` | No more specific observed cause |

## Heartbeat and loss

A sampler emits `heartbeat` about once per second without calling the game. The common envelope supplies schema, producer, boot, session, stream and asset. The following fields are in the payload.

- `pid`, `version`, `connected`, `lease`, `controller_status`, `controller_age_ms`, `last_observation_us` and `last_action_us`. The latter timestamps refer to successful game observations and successful commands or orders. A connection can stay open while observations stop.
- `state.mode`, `state.tick`, `state.speed_mps`, `state.missions[]` with identity, step, compact progress and wait reason, `state.active_slots[]`, `state.waiting_reason` and `in_flight[]` for overlapping actions and waits. Cached state may lag an ongoing step. Lifecycle events carry the detailed history.
- `writer_status`, `writer_last_success_ms`, `queue_depth`, cumulative `dropped`, `critical_dropped` (a subset), `write_errors` and `skipped_looks` for rejected passive reads. A fresh writer only proves local writes. Collector freshness checks should evaluate both heartbeat arrival and the ages of controller polls and game observations. Controller status reflects owner polls, becoming stale after 10 seconds, unknown before a poll and offline without a connection. Writer status becomes stale after 3 seconds. The dead-man lease guard uses its independent owner heartbeat.

The bounded 4,096-record FIFO reserves the last 128 places for critical records including lifecycle and safety transitions. A full or closed queue never waits for space. A later `meta/telemetry_dropped` reports rejected records since the preceding report. Disk errors count independently. A stalled disk can also delay heartbeat delivery. Optional map, scan, overview and skill reads run independently. A gate transition is recorded immediately. Map detail can follow in a separate `decision/gate_info` record when available. The immediate jump result can leave security and status null. Mining deltas use the hold checks before and after a cut. Cast distance uses the latest available positions or the planned distance. All records including critical ones can be lost. No collector or network acknowledgement participates in flight.

Deduplicate on `(producer_id, boot_id, stream_id, seq)` and order within the stream by `seq`. Concurrent producers can publish out of sequence, so allow late rows before finalizing a gap. Wall clocks can move backwards. Preserve incomplete intervals on gaps and reconcile with the next heartbeat. A truncated tail or crash can hide the last losses. Follow UTC daily rotation to `watch-YYYY-MM-DD.ndjson`, drain the old file and reopen the active path. The repeated `meta/start` keeps its identity. Read complete lines only. Replay tools continue to consume v1 decisions and polls, and older collectors should skip unfamiliar record kinds.

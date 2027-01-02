//! Jumping through a gate: the way to it, by a cast when it is far, and the jump as soon as the ship is near enough.


pub use gmind_spec::run_options::{casts_to_gate, most_casts};

use crate::exec::ExecContext;
use crate::exec::cast::{CAST_UNREACHABLE, execute_cast};
use crate::exec::flight::{break_cloak, fly_object_guarded, is_cloak_refusal, wait_for_flight_unsuppressed};
use crate::exec::nav::{leaps_to_gate, travel_to_gate};
use crate::exec::pace::{Patience, SOON};
use crate::resolve::{reach_told, resolve_stargate, resolve_target};
use crate::runner::{RunOptions, on_heap};
use crate::safety::{certify_jump_live_to, ensure_certified, read_safety_snapshot};
use crate::step::Target;
use anyhow::{Context, Result, bail};
use gmind_client::GhostClient;
use serde_json::{Value, json};
use std::time::Duration;
use tokio::time::Instant;

/// Maximum Stargate surface distance (m) accepted by `jump`.
const JUMP_RANGE_M: f64 = 2_500.0;

/// Target distance (m) we close to before calling `jump` (50 m margin inside 2,500 m).
const JUMP_APPROACH_TARGET_M: f64 = 2_450.0;

/// Guided `fly_to` gap (m) used during normal Stargate approach.
const JUMP_APPROACH_GAP_M: f64 = 1_500.0;

/// Tighter guided `fly_to` gap (m) used if `jump` still reports out-of-range.
const JUMP_RETRY_APPROACH_GAP_M: f64 = 1_000.0;

/// How long to wait for the system behind a gate to load. The game's reference says to try again in a minute.
const SYSTEM_LOADS: Duration = Duration::from_secs(180);

/// How far the ship flies to a gate. It casts to one that is farther away, which ends 60 km from the gate.
pub const JUMP_MAX_APPROACH_DIST_M: f64 = 500_000.0;

/// Maximum sublight approach cycles when `fly_to` terminates early while still closing.
const MAX_JUMP_APPROACH_ATTEMPTS: usize = 12;

fn is_jump_out_of_range_error(msg: &str) -> bool {
    let lower = msg.to_ascii_lowercase();
    lower.contains("within 2500")
        || lower.contains("get within")
        || lower.contains("too_far")
        || lower.contains("out_of_range")
        || lower.contains("out of range")
}

fn is_cargo_overloaded_error(msg: &str) -> bool {
    let lower = msg.to_ascii_lowercase();
    lower.contains("shipcargooverloaded") || lower.contains("cargo overloaded")
}

/// Moves whole or split stacks out of any overloaded cargo container (`free < 0`, e.g. an Ore Hold
/// at 353.0 / 352.9 m3 that blocks stargate jumps with `ShipCargoOverloaded2`) into other
/// accepting containers with free room. Returns the number of `move_to_container` transfers made.
pub async fn rebalance_overloaded_holds(
    client: &mut impl GhostClient,
    options: &RunOptions,
) -> Result<usize> {
    const MAX_REBALANCE_MOVES: usize = 12;
    let Ok(cargo) = client.call("list_cargo", json!({})).await else {
        return Ok(0);
    };
    let Some(raw_containers) = cargo["containers"].as_array() else {
        return Ok(0);
    };
    let Some(raw_items) = cargo["items"].as_array() else {
        return Ok(0);
    };

    struct Hold {
        id: u64,
        free: f64,
        raw: Value,
    }
    let mut holds: Vec<Hold> = raw_containers
        .iter()
        .filter_map(|c| {
            let id = c["container_id"]
                .as_u64()
                .or_else(|| c["container_id"].as_str()?.parse().ok())
                .filter(|&id| id != 0)?;
            let free = c["free"].as_f64().filter(|f| f.is_finite())?;
            Some(Hold {
                id,
                free,
                raw: c.clone(),
            })
        })
        .collect();

    if !holds.iter().any(|h| h.free < -1e-4) {
        return Ok(0);
    }

    struct Stack {
        id: u64,
        container_id: u64,
        type_name: String,
        qty: f64,
        vol: f64,
    }
    let mut stacks: Vec<Stack> = raw_items
        .iter()
        .filter_map(|it| {
            let id = it["item_id"]
                .as_u64()
                .or_else(|| it["item_id"].as_str()?.parse().ok())?;
            let container_id = it["container_id"]
                .as_u64()
                .or_else(|| it["container_id"].as_str()?.parse().ok())?;
            let type_name = it["type_name"].as_str()?.to_owned();
            let qty = it["quantity"].as_f64().filter(|q| q.is_finite() && *q > 0.0)?;
            let vol = it["volume"]
                .as_f64()
                .or_else(|| it["volume_m3"].as_f64())
                .filter(|v| v.is_finite() && *v > 1e-6)?;
            Some(Stack {
                id,
                container_id,
                type_name,
                qty,
                vol,
            })
        })
        .collect();

    let mut moves = 0usize;
    let mut any_pending = false;
    let mut cleared_ids: Vec<u64> = Vec::new();
    let overloaded_indices: Vec<usize> = holds
        .iter()
        .enumerate()
        .filter(|(_, h)| h.free < -1e-4)
        .map(|(i, _)| i)
        .collect();

    for src_idx in overloaded_indices {
        let src_id = holds[src_idx].id;
        while holds[src_idx].free < -1e-4 && moves < MAX_REBALANCE_MOVES {
            let need = (-holds[src_idx].free) + 1e-3;
            // 1. Prefer the smallest whole stack >= need that fits in an accepting destination.
            let mut whole_choice: Option<(usize, usize)> = None;
            let mut whole_score: Option<(bool, f64)> = None;
            for (si, st) in stacks.iter().enumerate() {
                if st.container_id != src_id {
                    continue;
                }
                let covers = st.vol + 1e-6 >= need;
                for (di, dest) in holds.iter().enumerate() {
                    if di == src_idx
                        || dest.free < st.vol - 1e-6
                        || !crate::exec::can::container_accepts_item(&dest.raw, &st.type_name)
                    {
                        continue;
                    }
                    let score = (covers, if covers { st.vol } else { -st.vol });
                    if whole_score.is_none_or(|best| {
                        (score.0 && !best.0) || (score.0 == best.0 && score.1 < best.1)
                    }) {
                        whole_score = Some(score);
                        whole_choice = Some((si, di));
                    }
                }
            }
            if let Some((si, di)) = whole_choice {
                let item_id = stacks[si].id;
                let vol = stacks[si].vol;
                let dest_id = holds[di].id;
                match client
                    .call(
                        "move_to_container",
                        json!({"item_id": item_id, "container_id": dest_id}),
                    )
                    .await
                {
                    Ok(reply) => {
                        any_pending |= reply["pending"] == true;
                        holds[src_idx].free += vol;
                        holds[di].free -= vol;
                        stacks[si].container_id = dest_id;
                        moves += 1;
                    }
                    Err(_) => {
                        stacks.remove(si);
                    }
                }
                continue;
            }

            // 2. Otherwise split a divisible stack (quantity > 1) to move just enough excess out.
            let mut split_choice: Option<(usize, usize, f64, f64)> = None;
            for (si, st) in stacks.iter().enumerate() {
                if st.container_id != src_id || st.qty <= 1.0 {
                    continue;
                }
                let unit_vol = st.vol / st.qty;
                if unit_vol <= 0.0 {
                    continue;
                }
                for (di, dest) in holds.iter().enumerate() {
                    if di == src_idx
                        || dest.free < unit_vol
                        || !crate::exec::can::container_accepts_item(&dest.raw, &st.type_name)
                    {
                        continue;
                    }
                    let want_m3 = need.min(dest.free);
                    let move_qty = if st.qty.fract().abs() < 1e-6 {
                        let fit_units = (dest.free / unit_vol).floor();
                        let need_units = (want_m3 / unit_vol).ceil();
                        need_units.min(fit_units)
                    } else {
                        (want_m3 / unit_vol).min((dest.free / unit_vol) * 0.995)
                    };
                    if move_qty > 0.0 && move_qty < st.qty {
                        split_choice = Some((si, di, move_qty, move_qty * unit_vol));
                        break;
                    }
                }
                if split_choice.is_some() {
                    break;
                }
            }
            let Some((si, di, move_qty, moved_vol)) = split_choice else {
                break;
            };
            let item_id = stacks[si].id;
            let dest_id = holds[di].id;
            match client
                .call(
                    "move_to_container",
                    json!({"item_id": item_id, "container_id": dest_id, "quantity": move_qty}),
                )
                .await
            {
                Ok(reply) => {
                    any_pending |= reply["pending"] == true;
                    holds[src_idx].free += moved_vol;
                    holds[di].free -= moved_vol;
                    stacks[si].qty -= move_qty;
                    stacks[si].vol = (stacks[si].vol - moved_vol).max(0.0);
                    moves += 1;
                }
                Err(_) => {
                    stacks.remove(si);
                }
            }
        }
        if holds[src_idx].free >= -1e-4 {
            cleared_ids.push(src_id);
        }
    }

    if moves > 0 {
        if any_pending {
            let step = options.poll_interval.min(Duration::from_millis(250));
            for _ in 0..6 {
                let _ = client.wait_event(&[], step).await;
                let Ok(fresh) = client.call("list_cargo", json!({})).await else {
                    break;
                };
                let still_overloaded = fresh["containers"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .any(|c| c["free"].as_f64().is_some_and(|f| f < -1e-4));
                if !still_overloaded {
                    break;
                }
            }
        }
        options.log_decision(
            "jump_cargo_rebalanced",
            json!({
                "moves": moves,
                "containers_cleared": cleared_ids,
            }),
        );
    }
    Ok(moves)
}

/// A gate, as the game tells of it from where the ship is.
pub struct Gate {
    pub label: String,
    pub ball_id: Option<String>,
    /// What a cast to it is ordered with.
    pub target_id: Option<u64>,
    /// The answer to `get_direction`.
    way: Option<Value>,
    /// 0 when the game does not tell it. The jump then shows whether the gate is near enough.
    pub distance_m: f64,
}

impl Gate {
    pub async fn find(
        client: &mut impl GhostClient,
        gate_to: Option<&str>,
        target: Option<&Target>,
    ) -> Result<Self> {
        let (label, ball_id, target_id, listed_m) = if let Some(system) = gate_to {
            let gate = resolve_stargate(client, system).await?;
            (format!("gate_to:{system}"), gate.ball_id, gate.target_id, gate.distance_m)
        } else if let Some(target) = target {
            let found = resolve_target(client, target).await?;
            (target.describe(), Some(found.ball_id), None, found.distance_m)
        } else {
            bail!("jump requires gate_to or target");
        };
        let Some(ball_id) = ball_id else {
            // Only the list of cast targets has it.
            return Ok(Self { label, ball_id, target_id, way: None, distance_m: f64::INFINITY });
        };
        let way = client.call("get_direction", json!({"ball_id": ball_id})).await.ok();
        let told_m = way.as_ref().and_then(|way| way["distance"].as_f64());
        let distance_m = told_m.or(Some(listed_m).filter(|m| m.is_finite())).unwrap_or(0.0);
        Ok(Self { label, ball_id: Some(ball_id), target_id, way, distance_m })
    }

    pub fn is_far(&self) -> bool {
        self.distance_m > JUMP_MAX_APPROACH_DIST_M
    }

    /// Whether the ship has to cast to it, which it can only do to a gate given as `gate_to`.
    pub fn takes_cast(&self) -> Result<bool> {
        if self.is_far() && self.target_id.is_none() {
            bail!(self.too_far());
        }
        Ok(self.is_far())
    }

    fn too_far(&self) -> String {
        format!(
            "Stargate {} is {:.1} km away (> {:.0} km max jump approach; cast closer first)",
            self.label,
            self.distance_m / 1_000.0,
            JUMP_MAX_APPROACH_DIST_M / 1_000.0
        )
    }
}



/// Orders a jump, and orders it again while the server still loads the system on the other side. The game holds
/// such an order for 5 to 8 s before it refuses it, in which nothing is read, so the ship and what is around it are
/// looked at before the next one.
async fn order_jump(client: &mut impl GhostClient, ball_id: &str, ctx: &mut ExecContext<'_>) -> Result<Value> {
    const DOING: &str = "waiting for the system behind the gate to load";
    let gives_up = Instant::now() + SYSTEM_LOADS;
    let mut broke_cloak = false;
    let mut rebalanced = false;
    loop {
        let ordered = Instant::now();
        let reply = client.call("jump", json!({"ball_id": ball_id})).await;
        if let Err(ref err) = reply
            && !rebalanced
            && is_cargo_overloaded_error(&format!("{err:#}"))
        {
            rebalanced = true;
            if rebalance_overloaded_holds(client, ctx.options).await.unwrap_or(0) > 0 {
                continue;
            }
        }
        if let Err(ref err) = reply
            && !broke_cloak
            && is_cloak_refusal(
                client,
                Some(&format!("{err:#}")),
                ordered.elapsed().min(Duration::from_secs(12)),
            )
            .is_some()
        {
            broke_cloak = true;
            if break_cloak(client, ctx, "jump refused while cloaked").await? {
                continue;
            }
        }
        let is_loading = reply.as_ref().is_err_and(|err| err.to_string().contains("JumpFailed_Loading"));
        if !is_loading || Instant::now() >= gives_up {
            return reply;
        }
        let pause = ctx.options.poll_interval.saturating_sub(ordered.elapsed());
        ctx.watch(client, &[], pause, DOING).await?;
        ctx.look(client, DOING).await?;
    }
}

pub async fn execute_jump(
    client: &mut impl GhostClient,
    gate_to: Option<&str>,
    target: Option<&Target>,
    baseline_hull_damage: f64,
    options: &RunOptions,
) -> Result<Value> {
    let mut cast = Value::Null;
    let (snap, gate) = loop {
        let snap = read_safety_snapshot(client, &options.limits).await?;
        if let Some(g) = gate_to
            && crate::resolve::is_current_solar_system(
                client,
                g,
                Some(snap.solar_system_id),
                options.atlas.as_ref(),
            )
            .await
        {
            bail!("gate_to \"{g}\" is the current solar system");
        }
        ensure_certified(
            "jump",
            certify_jump_live_to(
                client,
                &snap,
                &options.overlay.avoid_zones,
                options.atlas.as_ref(),
                gate_to,
                options.is_fleeing,
            )
            .await,
        )?;
        let gate = Gate::find(client, gate_to, target).await?;
        if !gate.takes_cast()? {
            break (snap, gate);
        }
        // Another cast would take the same fuel again and end no nearer.
        if !cast.is_null() {
            bail!("{CAST_UNREACHABLE}: after a cast, {}", gate.too_far());
        }
        // A way through several gates takes more fuel than the tank holds.
        cast = on_heap(|| execute_cast(client, gate_to, None, None, true, baseline_hull_damage, options)).await?;
    };
    let start_system = snap.solar_system_id;
    let Gate { label, ball_id, way: dir_reply, distance_m: mut dist, .. } = gate;
    let ball_id = ball_id.with_context(|| format!("Stargate {label} not visible on local overview"))?;

    // Stargate approaches on which a Leap pays (e.g. landing up to 500 km off-gate after a site cast) go by Leap first,
    // instead of crawling sublight for minutes and timing out `max_flight_polls`.
    let mut exec_ctx = ExecContext::new(baseline_hull_damage, options);
    let gap_m = JUMP_APPROACH_TARGET_M - 50.0;
    if dist > JUMP_APPROACH_TARGET_M
        && let Some((here, way)) = snap.position.zip(dir_reply.as_ref())
        && let Some(ball) = reach_told(way, here)
        && on_heap(|| leaps_to_gate(client, &ball, here, gap_m, &mut exec_ctx)).await?
    {
        wait_for_flight_unsuppressed(client, options).await;
        travel_to_gate(client, &ball, &ball_id, gap_m, &mut exec_ctx).await?;
        dist = client
            .call("get_direction", json!({"ball_id": ball_id}))
            .await
            .ok()
            .and_then(|d| d["distance"].as_f64())
            .unwrap_or(0.0);
    }

    // Close within JUMP_APPROACH_TARGET_M (2,450 m) with a progress-checked loop so transient
    // early `fly_to` terminations (such as post-cast suppression or "pilot took control" while
    // the ship is still closing) continue approaching instead of firing an out-of-range `jump`.
    if dist > JUMP_APPROACH_TARGET_M {
        let mut no_progress_streak = 0u32;
        for _ in 0..MAX_JUMP_APPROACH_ATTEMPTS {
            fly_object_guarded(
                client,
                &ball_id,
                JUMP_APPROACH_GAP_M,
                baseline_hull_damage,
                options,
            )
            .await?;
            let Some(new_dist) = client
                .call("get_direction", json!({"ball_id": ball_id}))
                .await
                .ok()
                .and_then(|d| d["distance"].as_f64())
            else {
                dist = 0.0;
                break;
            };
            if new_dist <= JUMP_APPROACH_TARGET_M {
                dist = new_dist;
                break;
            }
            if new_dist < dist - 10.0 {
                no_progress_streak = 0;
            } else {
                no_progress_streak += 1;
            }
            dist = new_dist;
            if no_progress_streak >= 2 {
                break;
            }
        }
        if dist > JUMP_RANGE_M {
            bail!(
                "could not close within {:.0} m jump range of {label} (stopped at {dist:.0} m)",
                JUMP_RANGE_M
            );
        }
    }

    let pre = read_safety_snapshot(client, &options.limits).await?;
    ensure_certified(
        "jump",
        certify_jump_live_to(
            client,
            &pre,
            &options.overlay.avoid_zones,
            options.atlas.as_ref(),
            gate_to.or(Some(label.as_str())),
            options.is_fleeing,
        )
        .await,
    )?;
    let mut ctx = ExecContext::new(baseline_hull_damage, options);
    let _ = rebalance_overloaded_holds(client, options).await;
    let jump_reply = match Box::pin(order_jump(client, &ball_id, &mut ctx)).await {
        Ok(rep) => rep,
        Err(err) if is_jump_out_of_range_error(&err.to_string()) => {
            fly_object_guarded(
                client,
                &ball_id,
                JUMP_RETRY_APPROACH_GAP_M,
                baseline_hull_damage,
                options,
            )
            .await?;
            let retry_pre = read_safety_snapshot(client, &options.limits).await?;
            ensure_certified(
                "jump",
                certify_jump_live_to(
                    client,
                    &retry_pre,
                    &options.overlay.avoid_zones,
                    options.atlas.as_ref(),
                    gate_to.or(Some(label.as_str())),
                    options.is_fleeing,
                )
                .await,
            )?;
            Box::pin(order_jump(client, &ball_id, &mut ctx)).await?
        }
        Err(err) => return Err(err),
    };
    let gate_type = jump_reply["gate"].as_str().map(str::to_owned);

    let poll = options.poll_interval;
    let mut patience = Patience::new(options.max_flight_polls.min(30), poll);
    while patience.wait(client, &["jumped"], poll).await {
        if let Ok(mut state) = client.call("get_ship_state", json!({})).await {
            let new_sys = state["solar_system_id"].as_u64().unwrap_or(start_system);
            if new_sys != 0 && new_sys != start_system {
                // The game names the new system first, while the ship still has its old id and place.
                // Then it gives neither, and then the ship is there, with a new id.
                let mut loading = Patience::new(6, poll);
                while (state["position"].is_null() || state["ball_id"].as_str() == snap.ship_ball_id.as_deref())
                    && loading.wait(client, &[], SOON.min(poll)).await
                {
                    if let Ok(now) = client.call("get_ship_state", json!({})).await {
                        state = now;
                    }
                }
                if let Some(sink) = &options.log {
                    sink.look(crate::telemetry::Look::Gate(json!({
                        "source":"executor", "gate":label, "gate_type":gate_type,
                        "origin_system_id":start_system, "dest_system_id":new_sys,
                    })));
                }
                if let Some(signals) = &options.signals {
                    signals.note_cloaked();
                }
                return Ok(json!({
                    "gate": label,
                    "gate_type": gate_type,
                    "cast": cast,
                    "from_system": start_system,
                    "to_system": new_sys,
                    "dest_security": null,
                    "dest_status": null,
                }));
            }
        }
    }
    if let Some(signals) = &options.signals {
        signals.note_cloaked();
    }
    Ok(json!({"gate": label, "gate_type": gate_type, "cast": cast, "jumped": true}))
}


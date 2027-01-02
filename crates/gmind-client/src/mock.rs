//! Offline scripted `GhostClient` implementation for deterministic unit and mission tests.

use crate::catalog::CatalogSchema;
use crate::traits::{GameError, GhostClient, KeptGuard};
use anyhow::{Result, anyhow};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::time::Duration;

/// One recorded call made against `MockClient`.
#[derive(Debug, Clone, PartialEq)]
pub struct MockCallRecord {
    pub command: String,
    pub arguments: Value,
}

/// Scripted offline `GhostClient` that serves queued per-command replies or sticky defaults and
/// records every call for assertions.
#[derive(Debug, Default)]
pub struct MockClient {
    holds_lease: bool,
    strict_lease_check: bool,
    catalog: Option<Arc<CatalogSchema>>,
    queued: HashMap<String, VecDeque<std::result::Result<Value, GameError>>>,
    defaults: HashMap<String, Value>,
    of_balls: HashMap<(String, String), Value>,
    history: Vec<MockCallRecord>,
    wait_calls: Vec<Duration>,
    waits: HashMap<String, VecDeque<Option<Value>>>,
}

impl MockClient {
    pub fn new() -> Self {
        Self {
            holds_lease: true,
            strict_lease_check: false,
            catalog: None,
            queued: HashMap::new(),
            defaults: HashMap::new(),
            of_balls: HashMap::new(),
            history: Vec::new(),
            wait_calls: Vec::new(),
            waits: HashMap::new(),
        }
    }

    pub fn with_catalog(&mut self, catalog: Arc<CatalogSchema>) -> &mut Self {
        self.catalog = Some(catalog);
        self
    }

    pub fn set_holds_lease(&mut self, held: bool) -> &mut Self {
        self.holds_lease = held;
        self
    }

    pub fn set_strict_lease_check(&mut self, strict: bool) -> &mut Self {
        self.strict_lease_check = strict;
        self
    }

    pub fn push_reply(&mut self, command: impl Into<String>, reply: Value) -> &mut Self {
        self.queued
            .entry(command.into())
            .or_default()
            .push_back(Ok(reply));
        self
    }

    pub fn push_error(&mut self, command: impl Into<String>, err: GameError) -> &mut Self {
        self.queued
            .entry(command.into())
            .or_default()
            .push_back(Err(err));
        self
    }

    pub fn set_default(&mut self, command: impl Into<String>, reply: Value) -> &mut Self {
        self.defaults.insert(command.into(), reply);
        self
    }

    /// What `command` answers about the object `ball_id`, however often and in whatever order it is asked.
    pub fn set_of_ball(&mut self, command: &str, ball_id: &str, reply: Value) -> &mut Self {
        self.of_balls.insert((command.to_owned(), ball_id.to_owned()), reply);
        self
    }

    pub fn history(&self) -> &[MockCallRecord] {
        &self.history
    }

    /// Scripts whether the next wait for `event` ends with it. Other waits run out.
    pub fn push_wait(&mut self, event: impl Into<String>, arrives: bool) -> &mut Self {
        self.waits.entry(event.into()).or_default().push_back(arrives.then(|| json!({})));
        self
    }

    /// Scripts that the next wait for `event` ends with it, and what it tells.
    pub fn push_event(&mut self, event: impl Into<String>, payload: Value) -> &mut Self {
        self.waits.entry(event.into()).or_default().push_back(Some(payload));
        self
    }

    pub fn wait_calls(&self) -> &[Duration] {
        &self.wait_calls
    }

    /// What it answers to a call, at once.
    pub fn answer(&mut self, command: &str, arguments: Value) -> Result<Value> {
        self.history.push(MockCallRecord {
            command: command.to_owned(),
            arguments: arguments.clone(),
        });
        if self.strict_lease_check && !self.holds_lease && !is_read_command(command) {
            return Err(anyhow!(GameError::new(
                -32004,
                "control_required",
                format!("mutating command {command} requires a writer lease"),
            )));
        }
        if let Some(ref catalog) = self.catalog
            && let Err(msg) = catalog.validate_call(command, &arguments)
        {
            return Err(anyhow!(GameError::new(-32602, "invalid_params", msg)));
        }
        if let Err(err) = validate_command_arguments(command, &arguments) {
            return Err(anyhow!(err));
        }
        if let Some(queue) = self.queued.get_mut(command)
            && let Some(item) = queue.pop_front()
        {
            return item.map_err(|e| anyhow!(e));
        }
        if let Some(ball_id) = arguments["ball_id"].as_str()
            && let Some(reply) = self.of_balls.get(&(command.to_owned(), ball_id.to_owned()))
        {
            return Ok(reply.clone());
        }
        if let Some(default) = self.defaults.get(command) {
            return Ok(default.clone());
        }
        Err(anyhow!(GameError::new(
            -32601,
            "no_mock_reply",
            format!("MockClient has no reply configured for {command}"),
        )))
    }
}

fn is_read_command(command: &str) -> bool {
    command.starts_with("get_")
        || command.starts_with("list_")
        || matches!(command, "show_info" | "preview_recipe" | "directional_scan")
}

/// Validates Ghost Protocol JSON-RPC argument names for core commands so offline unit tests fail
/// immediately with `-32602 invalid_params` if code sends unknown or missing parameters.
pub fn validate_command_arguments(
    command: &str,
    arguments: &Value,
) -> std::result::Result<(), GameError> {
    let check = |required: &[&str], allowed: &[&str]| -> std::result::Result<(), GameError> {
        let Some(obj) = arguments.as_object() else {
            return Err(GameError::new(
                -32602,
                "invalid_params",
                format!("{command}: arguments must be a JSON object"),
            ));
        };
        for &req in required {
            if !obj.contains_key(req) || obj[req].is_null() {
                return Err(GameError::new(
                    -32602,
                    "invalid_params",
                    format!("{command}: Invalid argument '{req}': missing"),
                ));
            }
        }
        for key in obj.keys() {
            if !allowed.contains(&key.as_str()) {
                return Err(GameError::new(
                    -32602,
                    "invalid_params",
                    format!("{command}: Invalid argument '{key}': unknown"),
                ));
            }
        }
        Ok(())
    };

    match command {
        "activate_module" | "deactivate_module" | "stop_mining" | "list_charges" => {
            check(&["module_id"], &["module_id"])
        }
        "answer_prompt" => check(&["prompt_id", "option"], &["prompt_id", "option"]),
        "cancel_docking"
        | "cast_abort"
        | "cast_commit"
        | "clear_route"
        | "get_cast_status"
        | "get_character_sheet"
        | "get_dock_status"
        | "get_flight_input"
        | "get_route"
        | "get_shell_status"
        | "get_ship_state"
        | "get_temperature"
        | "get_vitals"
        | "list_abilities"
        | "list_industry"
        | "list_modules"
        | "list_prompts"
        | "list_signatures"
        | "stop"
        | "undock" => check(&[], &[]),
        "get_map_info" => check(&[], &["system", "item_id"]),
        "add_waypoint" => check(&["system"], &["system"]),
        "list_known_systems" => check(&[], &["query", "max_jumps", "reachable_only", "limit"]),
        "list_cargo" => check(&[], &["name"]),
        "cast_plot" => {
            check(
                &["target_id"],
                &["target_id", "x", "y", "z", "distance", "align"],
            )?;
            if arguments["target_id"].as_u64() == Some(0)
                && arguments["distance"].as_f64().unwrap_or(0.0) <= 0.0
            {
                return Err(GameError::new(
                    -32000,
                    "refused",
                    "cast_plot: target_id 0 requires positive distance (RefuseNeedsDistance)",
                ));
            }
            Ok(())
        }
        "charge_torches" => check(&[], &["lantern_ids"]),
        "deploy_cast" => check(&[], &["target_id", "lantern_ids", "x", "y", "z", "distance"]),
        "collect_output" => {
            check(&["module_id"], &["module_id", "destination_id"])?;
            if let Some(dest) = arguments.get("destination_id")
                && dest.as_u64() == Some(0)
            {
                return Err(GameError::new(
                    -32000,
                    "unknown_destination",
                    "collect_output: destination_id 0 is not a valid container (omit to collect into cargo)",
                ));
            }
            Ok(())
        }
        "dock" => check(&["ball_id"], &["ball_id", "ship_port", "target_port"]),
        "fly_to" => check(
            &["ball_id"],
            &["ball_id", "x", "y", "z", "distance", "go_around"],
        ),
        "get_beam_state" => check(&["module_id"], &["module_id", "failures_since"]),
        "get_cast_quote" => check(
            &[],
            &["target_id", "x", "y", "z", "distance", "lanterns"],
        ),
        "list_collision_objects" => check(&[], &["reach"]),
        "get_collision_shapes" => check(
            &[],
            &["ball_id", "max_triangles", "reach", "skip_triangles"],
        ),
        "get_direction"
        | "initiate_static_cast"
        | "jump"
        | "lock_target"
        | "select_target"
        | "unlock_target"
        | "loot"
        | "take"
        | "board_ship"
        | "get_assembly_panel" => check(&["ball_id"], &["ball_id"]),
        "set_assembly_power" => check(&["ball_id"], &["ball_id", "on"]),
        "set_assembly_module_online" => {
            check(&["ball_id", "module_id"], &["ball_id", "module_id", "online"])
        }
        "jettison" => {
            check(&[], &["item_id", "item_ids"])?;
            if let Some(arr) = arguments.get("item_ids").and_then(|v| v.as_array())
                && arr.len() > 200
            {
                return Err(GameError::new(
                    -32602,
                    "invalid_params",
                    format!(
                        "Invalid argument 'item_ids': max_items (got {}, max 200)",
                        arr.len()
                    ),
                ));
            }
            Ok(())
        }
        "list_cast_targets" => check(&[], &["offset"]),
        "list_container" => {
            check(&["ball_id"], &["ball_id"])?;
            if arguments.get("ball_id").and_then(|v| v.as_u64()).is_none() {
                return Err(GameError::new(
                    -32602,
                    "invalid_params",
                    "Invalid argument 'ball_id': expected integer",
                ));
            }
            Ok(())
        }
        "list_landmarks" => check(&[], &["kind"]),
        "list_nearby" => check(
            &[],
            &[
                "category_ids",
                "distance",
                "group_ids",
                "mine",
                "skip_category_ids",
                "skip_group_ids",
            ],
        ),
        "list_overview" => check(
            &[],
            &[
                "ball_id",
                "ball_ids",
                "limit",
                "lootable_only",
                "offset",
                "query",
                "ships_first",
            ],
        ),
        "list_ships" => check(&[], &["distance"]),
        "refuel" => {
            check(&[], &["amount", "item_id", "type_id"])?;
            if let Some(amt) = arguments.get("amount")
                && amt.as_u64() == Some(0)
            {
                return Err(GameError::new(
                    -32000,
                    "bad_quantity",
                    "refuel: amount 0 is invalid (omit amount to fill a fuel bay)",
                ));
            }
            let has_item = arguments.get("item_id").is_some_and(|v| {
                v.as_u64().is_some_and(|n| n > 0)
                    || v.as_str().is_some_and(|s| !s.is_empty() && s != "0")
            });
            let has_type = arguments
                .get("type_id")
                .is_some_and(|v| v.as_u64().is_some_and(|n| n > 0));
            if !has_item && !has_type {
                return Err(GameError::new(
                    -32602,
                    "invalid_params",
                    "Invalid argument 'item_id': name the fuel: item_id of a stack, or type_id",
                ));
            }
            Ok(())
        }
        "rename_ship" => check(&["name"], &["name"]),
        "set_ship_power" => check(&["on"], &["on"]),
        "start_job" => check(
            &["module_id", "recipe_id"],
            &["module_id", "recipe_id", "runs", "item_ids"],
        ),
        "start_mining" => check(
            &["module_id", "ball_id"],
            &["module_id", "ball_id", "x", "y", "z"],
        ),
        "use_item" => check(&["item_id"], &["item_id"]),
        _ => Ok(()),
    }
}

impl GhostClient for MockClient {
    type Beside = Self;

    async fn call(&mut self, command: &str, arguments: Value) -> Result<Value> {
        self.answer(command, arguments)
    }

    /// Its replies are for one connection.
    async fn beside(&self) -> Result<Self> {
        Err(anyhow!("a scripted client has one connection"))
    }

    fn kept(&mut self) -> Option<KeptGuard<'_>> {
        None
    }

    fn since_landing(&self) -> Option<Duration> {
        None
    }

    fn recent_events(&self, _name: &str, _within: Duration) -> Option<Vec<Value>> {
        None
    }

    fn set_harmless(&self, _ships: HashSet<String>) {}

    fn is_in_front(&self) -> Option<bool> {
        None
    }

    fn holds_lease(&self) -> bool {
        self.holds_lease
    }

    async fn try_claim(&mut self, _controller_id: &str, _ttl_seconds: u32) -> Result<Value> {
        if let Some(queue) = self.queued.get_mut("try_claim")
            && let Some(item) = queue.pop_front()
        {
            let reply = item.map_err(|e| anyhow!(e))?;
            self.holds_lease = true;
            return Ok(reply);
        }
        self.holds_lease = true;
        Ok(json!({"ok": true}))
    }

    async fn release(&mut self) -> Result<()> {
        self.holds_lease = false;
        Ok(())
    }

    async fn wait_event(&mut self, names: &[&str], timeout: Duration) -> Result<Option<Value>> {
        self.wait_calls.push(timeout);
        let arrived = names.iter().find_map(|&name| Some((name, self.waits.get_mut(name)?.pop_front()??)));
        Ok(arrived.map(|(name, payload)| json!({"event": name, "payload": payload})))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn mock_rejects_invalid_ghost_protocol_arguments() {
        let mut client = MockClient::new();
        for cmd in [
            "start_job",
            "collect_output",
            "get_beam_state",
            "start_mining",
            "set_ship_power",
            "activate_module",
            "cast_plot",
            "refuel",
            "list_container",
            "jettison",
        ] {
            client.set_default(cmd, json!({"ok": true}));
        }

        // Unknown / invalid parameters observed live must fail immediately with -32602 / unknown_destination.
        assert!(
            client
                .call(
                    "start_job",
                    json!({"module_id": 1, "recipe_id": 121, "runs": 2, "input_source_id": 0}),
                )
                .await
                .is_err()
        );
        assert!(
            client
                .call("collect_output", json!({"module_id": 1, "destination_id": 0}))
                .await
                .is_err()
        );
        assert!(client.call("get_beam_state", json!({})).await.is_err());
        assert!(
            client
                .call("start_mining", json!({"module_id": 1, "target_id": "rock-1"}))
                .await
                .is_err()
        );
        assert!(
            client
                .call("set_ship_power", json!({"powered": true}))
                .await
                .is_err()
        );
        assert!(
            client
                .call("activate_module", json!({"module_id": 1, "target_ball_id": "r"}))
                .await
                .is_err()
        );
        assert!(
            client
                .call("cast_plot", json!({"x": 1.0, "y": 2.0, "z": 3.0}))
                .await
                .is_err()
        );
        assert!(client.call("refuel", json!({})).await.is_err());
        assert!(client.call("refuel", json!({"amount": 0})).await.is_err());

        // Valid live Ghost Protocol payloads pass cleanly.
        assert!(
            client
                .call("start_job", json!({"module_id": 1, "recipe_id": 121, "runs": 2}))
                .await
                .is_ok()
        );
        assert!(
            client
                .call("collect_output", json!({"module_id": 1}))
                .await
                .is_ok()
        );
        assert!(
            client
                .call("get_beam_state", json!({"module_id": 1}))
                .await
                .is_ok()
        );
        assert!(
            client
                .call("start_mining", json!({"module_id": 1, "ball_id": "rock-1"}))
                .await
                .is_ok()
        );
        assert!(
            client
                .call("set_ship_power", json!({"on": true}))
                .await
                .is_ok()
        );
        assert!(
            client
                .call("activate_module", json!({"module_id": 1}))
                .await
                .is_ok()
        );
        assert!(
            client
                .call("cast_plot", json!({"target_id": 0, "x": 1.0, "y": 2.0, "z": 3.0, "align": true}))
                .await
                .is_err(),
            "hop cast_plot with target_id 0 must require positive distance (RefuseNeedsDistance)"
        );
        assert!(
            client
                .call("cast_plot", json!({"target_id": 0, "x": 1.0, "y": 2.0, "z": 3.0, "distance": 5000.0, "align": true}))
                .await
                .is_ok()
        );
        assert!(client.call("refuel", json!({"item_id": 1001})).await.is_ok());
        assert!(client.call("refuel", json!({"type_id": 98667})).await.is_ok());
        assert!(
            client.call("list_container", json!({"ball_id": "900001"})).await.is_err(),
            "list_container must reject string ball_id"
        );
        assert!(client.call("list_container", json!({"ball_id": 900_001})).await.is_ok());
        assert!(
            client
                .call("jettison", json!({"item_ids": (1..=201u64).collect::<Vec<_>>()}))
                .await
                .is_err(),
            "jettison must reject >200 item_ids"
        );
        assert!(
            client
                .call("jettison", json!({"item_ids": (1..=200u64).collect::<Vec<_>>()}))
                .await
                .is_ok()
        );
    }
}

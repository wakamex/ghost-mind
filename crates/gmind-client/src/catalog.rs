//! Live Ghost Protocol catalog JSON schema loader and RPC argument validator.
//!
//! Loads a `gmind catalog --json` snapshot (all commands and their JSON Schema `input_schema`) and
//! validates outgoing JSON-RPC command names, required arguments, unknown keys, primitive types,
//! enums, and numeric/array bounds offline without connecting to a game client.

use anyhow::{Context, Result};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::time::Duration;

/// How long to wait for the answer to `asked`, a command or another method. The game's catalog gives most
/// commands 10 s (`max_duration_s`), and its prompt for a pairing stays open for 60 s. The answer that it ran
/// out of time takes a moment more.
pub(crate) fn time_limit(asked: &str) -> Duration {
    let seconds = match asked {
        "lock_target" => 12,
        "load_turret" => 15,
        "activate_shell" | "add_contact" | "apply_to_tribe" | "berth" | "block_contact" | "board_berthed_ship"
        | "build_structure" | "buy_from_trader" | "crown_shell" | "delete_crown" | "delete_memory"
        | "delete_raiment" | "dismantle_structure" | "edit_contact" | "edit_tribe_details" | "edit_tribe_title"
        | "eject_berthed_ship" | "fit_crown" | "fit_raiment" | "give_money" | "give_shares"
        | "launch_berthed_ship" | "manage_contact_labels" | "publish_location" | "remove_contact"
        | "sell_to_trader" | "send_tribe_invitation" | "set_tribe_contact" | "set_tribe_member"
        | "sign_dapp_message" | "store_shell_in_nest" | "uncrown_shell" | "undock_berth" => 20,
        "board_ship" | "put_in_storage" | "sell_feral_data" | "set_structure_online" | "take_from_storage" => 25,
        "activate_trade_protocol" | "answer_tribe_application" | "ascend" | "build_move_call" | "create_crown"
        | "create_tribe" | "edit_structure_details" | "expel_tribe_member" | "find_services"
        | "get_chain_account" | "get_structure_chain" | "jettison" | "link_gate" | "quit_tribe"
        | "set_gate_destination" | "unlink_gate" => 30,
        "jump" | "jump_drive" | "preview_dapp_transaction" | "read_dapp_page" | "refuel_at_dock" => 40,
        "jump_gate" => 55,
        "buy_lenses" | "exchange_currency" | "pair" | "set_structure_extension" | "sign_dapp_transaction" => 60,
        "publish_move_package" | "self_destruct" => 90,
        "ask_player" | "create_ghost" => 120,
        _ => 10,
    };
    Duration::from_secs(seconds + 5)
}

/// Parsed command entry from a Ghost Protocol `catalog --json` document.
#[derive(Debug, Clone)]
pub struct CatalogCommand {
    pub name: String,
    pub scope: String,
    pub group: String,
    pub effect: String,
    pub input_schema: Value,
}

/// Authoritative Ghost Protocol command & event catalog loaded from `gmind catalog --json`.
#[derive(Debug, Clone, Default)]
pub struct CatalogSchema {
    pub commands: BTreeMap<String, CatalogCommand>,
    pub events: BTreeSet<String>,
}

impl CatalogSchema {
    /// Loads a `catalog --json` file from disk.
    pub fn from_file(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("reading catalog JSON {}", path.display()))?;
        let val: Value = serde_json::from_str(&raw)
            .with_context(|| format!("parsing catalog JSON {}", path.display()))?;
        Self::from_value(&val)
    }

    /// Parses a `catalog --json` JSON value (either raw `{commands, events}` or wrapped under
    /// `{result: {commands, events}}`).
    pub fn from_value(root: &Value) -> Result<Self> {
        let body = if root.get("commands").is_some() {
            root
        } else if let Some(res) = root.get("result") {
            res
        } else {
            anyhow::bail!("catalog JSON missing top-level 'commands' array");
        };

        let mut schema = Self::default();
        if let Some(cmds) = body["commands"].as_array() {
            for cmd in cmds {
                let Some(name) = cmd["name"].as_str() else {
                    continue;
                };
                schema.commands.insert(
                    name.to_owned(),
                    CatalogCommand {
                        name: name.to_owned(),
                        scope: cmd["scope"].as_str().unwrap_or("").to_owned(),
                        group: cmd["group"].as_str().unwrap_or("").to_owned(),
                        effect: cmd["effect"].as_str().unwrap_or("").to_owned(),
                        input_schema: cmd["input_schema"].clone(),
                    },
                );
            }
        }
        if let Some(evts) = body["events"].as_array() {
            for ev in evts {
                if let Some(name) = ev.as_str().or_else(|| ev["name"].as_str()) {
                    schema.events.insert(name.to_owned());
                }
            }
        }
        if schema.commands.is_empty() {
            anyhow::bail!("catalog JSON contained 0 commands");
        }
        Ok(schema)
    }

    /// Validates one Ghost Protocol RPC call (`command`, `arguments`) against the loaded catalog
    /// `input_schema` plus runtime-enforced Ghost Protocol invariants.
    pub fn validate_call(&self, command: &str, arguments: &Value) -> std::result::Result<(), String> {
        let Some(cmd) = self.commands.get(command) else {
            return Err(format!("unknown catalog command '{command}'"));
        };
        let Some(args_obj) = arguments.as_object() else {
            return Err(format!("{command}: arguments must be a JSON object"));
        };

        let input = &cmd.input_schema;
        let props = input["properties"].as_object();
        let allow_extra = input["additionalProperties"].as_bool().unwrap_or(true);

        if let Some(required) = input["required"].as_array() {
            for req in required {
                if let Some(req_key) = req.as_str()
                    && (!args_obj.contains_key(req_key) || args_obj[req_key].is_null())
                {
                    return Err(format!("{command}: missing required argument '{req_key}'"));
                }
            }
        }

        for (key, val) in args_obj {
            let prop_schema = props.and_then(|p| p.get(key));
            if prop_schema.is_none() {
                // Most Ghost Protocol schemas set additionalProperties: false; even when omitted,
                // unknown keys are rejected by the server with -32602.
                if !allow_extra || props.is_some() {
                    return Err(format!("{command}: unknown argument '{key}'"));
                }
                continue;
            }
            if val.is_null() {
                continue;
            }
            if let Some(ps) = prop_schema {
                validate_property(command, key, val, ps)?;
            }
        }

        // Runtime-enforced invariants beyond static JSON Schema.
        match command {
            "cast_plot" => {
                let tid_zero = match args_obj.get("target_id") {
                    None => true,
                    Some(v) => v.as_u64() == Some(0) || v.as_str() == Some("0"),
                };
                if tid_zero {
                    let dist = args_obj
                        .get("distance")
                        .and_then(Value::as_f64)
                        .unwrap_or(0.0);
                    if dist <= 0.0 {
                        return Err(
                            "cast_plot: target_id 0 hop requires distance > 0 (RefuseNeedsDistance)"
                                .into(),
                        );
                    }
                }
            }
            "collect_output" => {
                if let Some(dest) = args_obj.get("destination_id")
                    && (dest.as_u64() == Some(0) || dest.as_str() == Some("0"))
                {
                    return Err(
                        "collect_output: omit destination_id for ship cargo (0 fails unknown_destination)"
                            .into(),
                    );
                }
            }
            "refuel" => {
                let has_item = args_obj
                    .get("item_id")
                    .is_some_and(|v| !v.is_null() && v.as_u64() != Some(0));
                let has_type = args_obj
                    .get("type_id")
                    .is_some_and(|v| !v.is_null() && v.as_u64() != Some(0));
                if !has_item && !has_type {
                    return Err("refuel: must name fuel via item_id or type_id".into());
                }
            }
            _ => {}
        }

        Ok(())
    }
}

fn is_decimal_integer_str(s: &str) -> bool {
    let trimmed = s.strip_prefix('-').unwrap_or(s);
    !trimmed.is_empty() && trimmed.bytes().all(|b| b.is_ascii_digit())
}

fn validate_property(
    command: &str,
    key: &str,
    val: &Value,
    schema: &Value,
) -> std::result::Result<(), String> {
    let expected_type = schema["type"].as_str();
    match expected_type {
        Some("integer") => {
            // Ghost Protocol explicitly accepts decimal strings for integer IDs (> 2^53).
            let ok = val.is_i64()
                || val.is_u64()
                || val.as_str().is_some_and(is_decimal_integer_str);
            if !ok {
                return Err(format!(
                    "{command}.{key}: expected integer (or decimal string), got {val}"
                ));
            }
            if let Some(n) = val
                .as_f64()
                .or_else(|| val.as_str().and_then(|s| s.parse::<f64>().ok()))
            {
                if let Some(min) = schema["minimum"].as_f64()
                    && n < min
                {
                    return Err(format!("{command}.{key}: {n} < minimum {min}"));
                }
                if let Some(max) = schema["maximum"].as_f64()
                    && n > max
                {
                    return Err(format!("{command}.{key}: {n} > maximum {max}"));
                }
            }
        }
        Some("number") => {
            let Some(n) = val.as_f64() else {
                return Err(format!("{command}.{key}: expected number, got {val}"));
            };
            if !n.is_finite() {
                return Err(format!("{command}.{key}: number must be finite"));
            }
            if let Some(min) = schema["minimum"].as_f64()
                && n < min
            {
                return Err(format!("{command}.{key}: {n} < minimum {min}"));
            }
            if let Some(max) = schema["maximum"].as_f64()
                && n > max
            {
                return Err(format!("{command}.{key}: {n} > maximum {max}"));
            }
        }
        Some("boolean") if !val.is_boolean() => {
            return Err(format!("{command}.{key}: expected boolean, got {val}"));
        }
        Some("string") => {
            let Some(s) = val.as_str() else {
                return Err(format!("{command}.{key}: expected string, got {val}"));
            };
            if let Some(max_len) = schema["maxLength"].as_u64()
                && s.chars().count() as u64 > max_len
            {
                return Err(format!(
                    "{command}.{key}: string length {} > maxLength {max_len}",
                    s.chars().count()
                ));
            }
        }
        Some("array") => {
            let Some(arr) = val.as_array() else {
                return Err(format!("{command}.{key}: expected array, got {val}"));
            };
            if let Some(min_items) = schema["minItems"].as_u64()
                && (arr.len() as u64) < min_items
            {
                return Err(format!(
                    "{command}.{key}: array length {} < minItems {min_items}",
                    arr.len()
                ));
            }
            if let Some(max_items) = schema["maxItems"].as_u64()
                && (arr.len() as u64) > max_items
            {
                return Err(format!(
                    "{command}.{key}: array length {} > maxItems {max_items}",
                    arr.len()
                ));
            }
            if let Some(item_schema) = schema.get("items") {
                for (idx, item) in arr.iter().enumerate() {
                    validate_property(command, &format!("{key}[{idx}]"), item, item_schema)?;
                }
            }
        }
        Some("object") if !val.is_object() => {
            return Err(format!("{command}.{key}: expected object, got {val}"));
        }
        _ => {}
    }

    if let Some(allowed) = schema["enum"].as_array()
        && !allowed.contains(val)
    {
        return Err(format!(
            "{command}.{key}: value {val} not in allowed enum {allowed:?}"
        ));
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_jump_may_take_longer_than_a_read() {
        let seconds = ["get_vitals", "jump"].map(|asked| time_limit(asked).as_secs());
        assert_eq!(seconds, [15, 45]);
    }

    #[test]
    fn catalog_schema_validates_commands_types_and_invariants() {
        let raw = json!({
            "commands": [
                {
                    "name": "start_job",
                    "scope": "industry",
                    "group": "industry",
                    "effect": "act",
                    "input_schema": {
                        "type": "object",
                        "additionalProperties": false,
                        "required": ["module_id", "recipe_id"],
                        "properties": {
                            "module_id": {"type": "integer"},
                            "recipe_id": {"type": "integer"},
                            "runs": {"type": "integer", "minimum": 1}
                        }
                    }
                },
                {
                    "name": "cast_plot",
                    "scope": "nav",
                    "group": "nav",
                    "effect": "act",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "target_id": {"type": "integer"},
                            "distance": {"type": "number", "minimum": 0.0},
                            "align": {"type": "boolean"}
                        }
                    }
                }
            ],
            "events": ["cast_arrived", {"name": "attacked_by"}]
        });

        let schema = CatalogSchema::from_value(&raw).unwrap();
        assert_eq!(schema.commands.len(), 2);
        assert!(schema.events.contains("cast_arrived"));
        assert!(schema.events.contains("attacked_by"));

        assert!(
            schema
                .validate_call("start_job", &json!({"module_id": "10001", "recipe_id": 121, "runs": 2}))
                .is_ok()
        );
        assert!(
            schema
                .validate_call("start_job", &json!({"module_id": 1, "recipe_id": 121, "runs": 0}))
                .is_err()
        );
        assert!(
            schema
                .validate_call("start_job", &json!({"module_id": 1, "recipe_id": 121, "bad": true}))
                .is_err()
        );
        assert!(schema.validate_call("no_such_cmd", &json!({})).is_err());
        assert!(
            schema
                .validate_call("cast_plot", &json!({"target_id": 0, "align": true}))
                .is_err()
        );
        assert!(
            schema
                .validate_call("cast_plot", &json!({"target_id": 0, "distance": 5000.0, "align": true}))
                .is_ok()
        );
    }
}

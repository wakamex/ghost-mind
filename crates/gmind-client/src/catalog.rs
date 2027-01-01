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
pub fn time_limit(asked: &str) -> Duration {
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
        // (the more stacks the hold has, the longer the server takes: up to 31 s with many hundred)
        "collect_output" | "jump_gate" | "refuel" | "start_job" => 55,
        // (worked out anew for the whole hull after each change of it, which stops the game for over 15 s when
        // the ship has many Sections; asked again after giving up, it has to finish that first)
        "list_exterior_spots" => 55,
        "buy_lenses" | "exchange_currency" | "pair" | "set_structure_extension" | "sign_dapp_transaction" => 60,
        "publish_move_package" | "self_destruct" => 90,
        "ask_player" | "create_ghost" => 120,
        _ => 10,
    };
    Duration::from_secs(seconds + 5)
}

/// The same on a connection [beside](crate::GhostClient::beside) the one that flies the ship, where nothing else waits
/// for the answer. After a change of the hull the game works its Sections out anew, for 5 to 15 s and more, and until
/// then is silent on the connection that asked for them.
pub fn time_limit_beside(command: &str) -> Duration {
    if command == "list_sections" { Duration::from_secs(60) } else { time_limit(command) }
}

/// Commands that need the player's wallet and nothing of the ship, so they may go out beside a flight. They sign or pay
/// without asking the player, so no mission may use them.
pub const WALLET_COMMANDS: [&str; 3] = ["exchange_currency", "sign_dapp_message", "sign_dapp_transaction"];

/// Whether a command needs nothing of the ship and so may go out [beside a flight](crate::Client::call_beside_flight).
pub fn goes_beside_flight(command: &str) -> bool {
    WALLET_COMMANDS.contains(&command) || command == "set_render_off"
}

/// The commands of the game by the scope that a pairing needs for them, as its `available_commands` names it.
const COMMANDS_OF: [(&str, &str); 13] = [
    (
        "observe",
        "answer_prompt audit_tribe_member available_commands build_move_call check_placement \
         dismiss_keeper_message find_character find_services get_assembly_panel get_beam_end get_beam_state \
         get_berth get_build_plan get_cast_quote get_cast_status get_chain_account get_character_sheet \
         get_collision_shapes get_deposit get_direction get_dock_services get_dock_status get_fleet \
         get_fleet_structure get_flight_input get_gate get_guidance get_jump_drive_range get_keeper_message \
         get_map_info get_merge_preview get_node_fuel get_relay get_render_off get_respawn_state \
         get_rock_analysis get_room_ammo get_route get_shell_status get_ship_state get_ship_stats \
         get_structure_chain get_structure_details get_system_map get_temperature get_trader get_transponder_mode \
         get_tribe get_turret get_view get_vitals get_wallet get_wallet_overview list_abilities list_beacons \
         list_build_options list_cargo list_cast_targets list_characters list_charges list_collision_objects \
         list_contacts list_container list_deliver_ports list_dock_hold list_dock_ports list_exterior_spots \
         list_fit_spots list_fleet_adverts list_fleet_broadcasts list_fleet_moves list_game_messages \
         list_ghost_starts list_hardpoints list_industry list_keys list_kill_reports list_known_systems \
         list_landmarks list_markers list_module_links list_modules list_my_structures list_nearby list_nest \
         list_notifications list_objectives list_overview list_prompts list_recipes list_sections list_ships \
         list_signatures list_sites list_storage list_targets list_tribe_applications list_tribe_members \
         list_tribe_pending_expulsions list_tribe_titles list_visible_structures list_wallet_transactions \
         look_around preview_recipe read_dapp_page restart_tutorial show_info skip_objective skip_tutorial",
    ),
    (
        "nav",
        "add_waypoint approach berth board_berthed_ship cancel_docking cast_commit cast_plot charge_torches \
         clear_route deploy_cast dock eject_berthed_ship fly_to initiate_static_cast jump jump_drive jump_gate \
         launch_berthed_ship remove_waypoint set_flight_input set_flight_mode set_route set_throttle stop undock \
         undock_berth warp_to warp_to_beacon warp_to_structure",
    ),
    (
        "ship",
        "abort_self_destruct activate_module board_ship cast_abort clear_spent_charges deactivate_module \
         deliver_section deploy detach_section directional_scan install_exterior_module install_module \
         jettison_section link_modules load_charge load_turret_from_rack merge_section move_module ready_module \
         refuel refuel_at_dock rename_ship self_destruct set_assembly_module_online set_assembly_power \
         set_module_online set_room_ammo set_root_section set_ship_power set_transponder_mode swap_worn_charges \
         uninstall_module unlink_modules unload_charge use_item",
    ),
    (
        "cargo",
        "activate_trade_protocol jettison loot move_to_container put_in_storage repackage_item sell_feral_data \
         sell_to_trader split_stack stack_all store_shell_in_nest take take_from_container take_from_dock \
         take_from_storage take_shell_from_nest",
    ),
    (
        "industry",
        "aim_mining assign_builder collect_output construct_planned_section jettison_industry_items pause_job \
         plan_section remove_planned_section resume_job select_industry_module start_job start_mining stop_job \
         stop_mining",
    ),
    ("combat", "aim_weapon cancel_lock fire_weapon lock_target select_target stop_weapon unlock_target"),
    (
        "build",
        "build_structure cancel_construction deposit_items dismantle_structure launch_item load_turret \
         publish_location rename_structure set_gate_destination set_structure_transponder",
    ),
    (
        "fleet",
        "advertise_fleet answer_fleet_join_request apply_to_fleet clear_watchlist create_fleet create_squad \
         create_wing delete_squad delete_wing fleet_broadcast invite_to_fleet kick_fleet_member leave_fleet \
         list_fleet_join_requests make_fleet_leader move_fleet_member regroup_fleet remove_fleet_advert \
         rename_squad rename_wing respond_fleet_invite set_auto_join_squad set_takes_fleet_warp tag_target \
         warp_fleet_to warp_to_member watch_squad",
    ),
    (
        "character",
        "activate_shell ascend awaken_shell create_crown create_ghost crown_shell delete_crown delete_memory \
         delete_raiment enter_game fit_crown fit_raiment rename_shell respawn_at sedate_shell sever_connection \
         uncrown_shell",
    ),
    (
        "social",
        "add_contact answer_tribe_application apply_to_tribe block_contact create_tribe edit_contact \
         edit_tribe_details edit_tribe_title expel_tribe_member manage_contact_labels quit_tribe remove_contact \
         send_tribe_invitation set_tribe_contact set_tribe_member",
    ),
    (
        "wallet",
        "buy_from_trader buy_lenses deposit_fuel edit_structure_details exchange_currency give_money give_shares \
         link_gate list_shares preview_dapp_transaction publish_move_package set_structure_extension \
         set_structure_online sign_dapp_message sign_dapp_transaction unlink_gate",
    ),
    ("player", "ask_player notify_player"),
    ("ui", "clear_lines draw_line open_view press_key set_render_off"),
];

/// The scope that a pairing needs for `command`. `None` for one that the game had not when this was written.
pub fn scope_of(command: &str) -> Option<&'static str> {
    let has_it = |(_, commands): &&(&str, &str)| commands.split(' ').any(|known| known == command);
    COMMANDS_OF.iter().find(has_it).map(|(scope, _)| *scope)
}

/// Parsed command entry from a Ghost Protocol `catalog --json` document.
#[derive(Debug, Clone)]
pub struct CatalogCommand {
    pub name: String,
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
    fn each_command_has_the_scope_that_the_game_asks_for() {
        for (command, scope) in [
            ("get_vitals", "observe"), ("fly_to", "nav"), ("refuel", "ship"), ("jettison", "cargo"),
            ("start_job", "industry"), ("fire_weapon", "combat"), ("sell_everything", ""),
        ] {
            assert_eq!(scope_of(command).unwrap_or_default(), scope, "{command}");
        }
        let mut commands: Vec<_> = COMMANDS_OF.iter().flat_map(|(_, commands)| commands.split_whitespace()).collect();
        commands.sort_unstable();
        assert!(commands.windows(2).all(|pair| pair[0] != pair[1]), "one is listed twice: {commands:?}");
    }

    #[test]
    fn what_the_server_takes_long_for_may_take_longer_than_a_read() {
        let asked = ["get_vitals", "jump", "collect_output", "refuel", "start_job", "list_exterior_spots"];
        assert_eq!(asked.map(|asked| time_limit(asked).as_secs()), [15, 45, 60, 60, 60, 60]);
        // Only where nothing of the ship waits for it.
        assert_eq!([time_limit, time_limit_beside].map(|limit| limit("list_sections").as_secs()), [15, 60]);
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

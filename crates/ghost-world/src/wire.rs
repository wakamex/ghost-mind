//! Shared Ghost Protocol wire-response parsers for fitted modules and ship abilities.
//!
//! Live Ghost Protocol returns `list_abilities` as `{"modules": [...], "ship_powered": ...}` and
//! `list_modules` as `{"modules": [{"module_id": ..., "type_name": ..., "online": ...}, ...]}`.
//! Centralizing these parsers in `ghost-world` prevents drift between `gmind-mission` and other
//! tools consuming the same telemetry.

use serde_json::Value;

/// Item type ID of the CHISTA module.
pub const CHISTA_TYPE_ID: u64 = 99_274;

/// Returns the `module_id`s of fitted online CHISTA modules (type 99274) in a `list_modules`
/// response, or `None` when the payload does not contain a `modules` list.
pub fn online_chista_module_ids(modules_val: &Value) -> Option<Vec<Value>> {
    let root = modules_val.get("result").unwrap_or(modules_val);
    let arr = root.get("modules").and_then(Value::as_array)?;
    let ids = arr
        .iter()
        .filter(|m| {
            m["online"].as_bool() == Some(true)
                && m["type_id"]
                    .as_u64()
                    .or_else(|| m["type_id"].as_str().and_then(|s| s.parse().ok()))
                    .map_or_else(
                        || {
                            m["type_name"]
                                .as_str()
                                .or_else(|| m["name"].as_str())
                                .is_some_and(|n| n.eq_ignore_ascii_case("chista"))
                        },
                        |tid| tid == CHISTA_TYPE_ID,
                    )
        })
        .filter_map(|m| m.get("module_id").filter(|v| !v.is_null()).cloned())
        .collect();
    Some(ids)
}

/// Extracted capability and module ID summary from a `list_modules` response.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FittedModulesSummary {
    pub leap_module_id: Option<Value>,
    pub laser_module_id: Option<Value>,
    /// Longest-range online combat weapon module (`Railgun`, `Stuttergun`, or `Needle`).
    pub weapon_module_id: Option<Value>,
    pub weapon_range_m: f64,
    pub has_online_leap: bool,
    pub online_leap_engines: usize,
    pub online_leap_ids: Vec<u64>,
    pub online_boosters: usize,
    pub online_booster_ids: Vec<u64>,
    pub estimated_leap_speed_mps: f64,
    pub has_casting_gear: bool,
    /// Whether nothing fitted, online or not, could get the ship away from others: no Leap, and not both
    /// parts of the cast gear.
    pub stranded: bool,
}

pub fn is_leap_engine_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower == "leap" || (lower.contains("leap") && !lower.contains("booster"))
}

pub fn is_leap_booster_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.contains("leap") && lower.contains("booster")
}

/// True when a Leap `activate_module` refusal cannot clear on its own by retrying until the
/// ship's fit or module state changes (such as `LeapNeedsBooster` / `no_booster`, an offline
/// module or carrier, or a HUD slot stuck offline).
pub fn is_permanent_leap_refusal(error: &str) -> bool {
    let lower = error.to_ascii_lowercase();
    lower.contains("leapneedsbooster")
        || lower.contains("no_booster")
        || lower.contains("no booster")
        || lower.contains("without an online booster")
        || lower.contains("moduleoffline")
        || lower.contains("is offline")
        || lower.contains("not online")
        || lower.contains("module not found")
        || lower.contains("not coming online by itself")
}

fn is_mining_beam_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower == "cutting laser"
        || lower.contains("mining laser")
        || lower.contains("crude matter extractor")
}

/// Maximum effective firing reach (m) for known combat weapon families (`Railgun`, `Stuttergun`, `Needle`).
pub fn combat_weapon_range_m(name: &str) -> Option<f64> {
    let lower = name.to_ascii_lowercase();
    if lower.contains("railgun") {
        Some(45_000.0)
    } else if lower.contains("stuttergun") {
        Some(35_000.0)
    } else if lower.contains("needle") {
        Some(30_000.0)
    } else {
        None
    }
}

/// The fitted weapon with the longest range in a `list_modules` response, online or not. Of two, the first.
pub fn longest_weapon(modules_val: &Value) -> Option<&Value> {
    weapons(modules_val).into_iter().next()
}

/// The fitted weapons in a `list_modules` response, online or not, those with the longest range first and otherwise in
/// the order of the list.
pub fn weapons(modules_val: &Value) -> Vec<&Value> {
    let root = modules_val.get("result").unwrap_or(modules_val);
    let modules = root["modules"].as_array().into_iter().flatten();
    let mut weapons: Vec<_> = modules
        .filter_map(|module| {
            let name = module["type_name"].as_str().or_else(|| module["name"].as_str())?;
            Some((module, combat_weapon_range_m(name)?))
        })
        .collect();
    weapons.sort_by(|a, b| b.1.total_cmp(&a.1));
    weapons.into_iter().map(|(module, _)| module).collect()
}

/// Parses a `list_modules` response into fitted Leap, booster, mining beam, and casting gear state.
/// `list_abilities` names the same modules, so its response works too.
pub fn parse_fitted_modules(modules_val: &Value) -> FittedModulesSummary {
    let root = modules_val.get("result").unwrap_or(modules_val);
    let Some(arr) = root.get("modules").and_then(Value::as_array) else {
        return FittedModulesSummary::default();
    };

    let mut summary = FittedModulesSummary::default();
    let mut twin_boosters = 0usize;
    let mut plain_boosters = 0usize;
    let mut has_torchlighter = false;
    let mut has_cast_torch = false;
    let fitted = |is: fn(&str) -> bool| {
        let mut names = arr.iter().filter_map(|m| m["type_name"].as_str().or_else(|| m["name"].as_str()));
        names.any(is)
    };
    let cast_gear = fitted(|name| name.eq_ignore_ascii_case("Torchlighter"))
        && fitted(|name| name.eq_ignore_ascii_case("Cast Torch"));
    let has_leap_pair = fitted(is_leap_engine_name) && fitted(is_leap_booster_name);
    summary.stranded = !arr.is_empty() && !cast_gear && !has_leap_pair;

    let mut online_leap_engine = false;
    let mut exact_leap_id = false;
    for m in arr {
        let ty = m["type_name"].as_str().or_else(|| m["name"].as_str()).unwrap_or("");
        let online = m["online"].as_bool().unwrap_or(true);
        let mid = m.get("module_id").filter(|v| !v.is_null()).cloned();

        if online && is_leap_engine_name(ty) {
            online_leap_engine = true;
            summary.online_leap_engines += 1;
            if let Some(mid_u64) = m["module_id"].as_u64() {
                summary.online_leap_ids.push(mid_u64);
            }
            let exact = ty.eq_ignore_ascii_case("Leap");
            if mid.is_some() && (summary.leap_module_id.is_none() || (!exact_leap_id && exact)) {
                summary.leap_module_id = mid.clone();
                exact_leap_id = exact;
            }
        }
        if online && is_mining_beam_name(ty) && summary.laser_module_id.is_none() {
            summary.laser_module_id = mid.clone();
        }
        if online
            && let Some(range_m) = combat_weapon_range_m(ty)
            && range_m > summary.weapon_range_m
        {
            summary.weapon_module_id = mid.clone();
            summary.weapon_range_m = range_m;
        }
        if online && ty.eq_ignore_ascii_case("Leap Twin Booster") {
            twin_boosters += 1;
            if let Some(mid_u64) = m["module_id"].as_u64() {
                summary.online_booster_ids.push(mid_u64);
            }
        } else if online && is_leap_booster_name(ty) {
            plain_boosters += 1;
            if let Some(mid_u64) = m["module_id"].as_u64() {
                summary.online_booster_ids.push(mid_u64);
            }
        }
        if online && ty.eq_ignore_ascii_case("Torchlighter") {
            has_torchlighter = true;
        }
        if online && ty.eq_ignore_ascii_case("Cast Torch") {
            has_cast_torch = true;
        }
    }

    summary.online_boosters = twin_boosters + plain_boosters;
    // A Leap engine without at least one online Leap Booster cannot activate (`LeapNeedsBooster`),
    // so it does not count as an online usable Leap for planning or escape decisions.
    summary.has_online_leap = online_leap_engine && summary.online_boosters > 0;
    if !summary.has_online_leap {
        summary.leap_module_id = None;
    }
    summary.estimated_leap_speed_mps = if twin_boosters >= 2 {
        6_500.0
    } else if twin_boosters == 1 {
        4_000.0
    } else if plain_boosters >= 1 {
        (1_000.0 * plain_boosters as f64).min(6_000.0)
    } else {
        0.0
    };
    summary.has_casting_gear = has_torchlighter && has_cast_torch;
    summary
}

/// The weapon that fight-back fires.
#[derive(Debug, Clone, PartialEq)]
pub struct FightWeapon {
    pub module_id: Value,
    pub range_m: f64,
    /// Whether the pilot aims it: `fire_weapon` fires it in a direction, where `activate_module` fires it at the
    /// locked target.
    pub aimed: bool,
}

/// The online weapon with the longest range, from `list_modules` and `list_abilities` responses, if
/// `activate_module` or `fire_weapon` fires it.
pub fn fight_weapon(modules_val: &Value, abilities_val: &Value) -> Option<FightWeapon> {
    let fitted = parse_fitted_modules(modules_val);
    let id = fitted.weapon_module_id?;
    let root = abilities_val.get("result").unwrap_or(abilities_val);
    let slots = root["modules"].as_array().into_iter().flatten().filter(|slot| slot["module_id"] == id);
    let abilities = slots.filter_map(|slot| slot["abilities"].as_array()).flatten();
    let effects = abilities.filter(|ability| ability["ability"] == "activate_effect");
    let mut commands = effects.filter_map(|ability| ability["commands"].as_array()).flatten();
    let command = commands.find(|command| *command == "activate_module" || *command == "fire_weapon")?;
    Some(FightWeapon { module_id: id, range_m: fitted.weapon_range_m, aimed: command == "fire_weapon" })
}

/// Extracted power and Leap summary from a `list_abilities` response.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AbilitiesSummary {
    pub ship_powered: Option<bool>,
    pub has_online_leap: Option<bool>,
    /// Whether the game would start the Leap now, or it is running. The game refuses it while the ship's
    /// power is off, the Leap is offline, or it has no booster or no fuel.
    pub leap_usable: bool,
    /// True when `list_abilities` explicitly reports `activate_effect` unusable with `reason: "no_booster"`.
    pub leap_no_booster: bool,
    pub leap_module_id: Option<Value>,
}

/// How far the farthest corner of a Section's collision shape lies from its origin (m), by the number of its type.
const SECTION_REACH_M: [(u64, f64); 8] = [
    (97_301, 23.52),
    (97_302, 26.65),
    (97_303, 17.54),
    (97_304, 8.62),
    (98_357, 11.72),
    (98_693, 8.03),
    (99_225, 8.03),
    (99_408, 14.86),
];

/// The radius that [a ship's turn rate](crate::safety_filter::max_angular_speed) goes by, from a `list_sections` reply.
/// It is the reach of the ship's root, the Section that it is steered from. A root of another type than these counts as
/// the slowest of them, because a ship that turns sooner than planned is no worse off.
pub fn parse_root_turn_radius(sections_val: &Value) -> Option<f64> {
    let sections = sections_val.get("result").unwrap_or(sections_val)["sections"].as_array()?;
    let root = sections.iter().find(|section| section["root"] == true)?;
    let reach_m = SECTION_REACH_M.iter().find(|(type_id, _)| root["type_id"] == *type_id).map(|(_, reach_m)| *reach_m);
    Some(reach_m.unwrap_or_else(slowest_turn_radius))
}

/// That of the slowest root, for a ship whose root is not known.
pub fn slowest_turn_radius() -> f64 {
    SECTION_REACH_M.iter().map(|(_, reach_m)| *reach_m).fold(0.0, f64::max)
}

/// Parses a `list_abilities` response, supporting both the real live `{"modules": [...]}` layout
/// and legacy `{"abilities": [...]}` mock fixtures.
pub fn parse_abilities(abilities_val: &Value) -> AbilitiesSummary {
    let root = abilities_val.get("result").unwrap_or(abilities_val);
    let mut summary = AbilitiesSummary {
        ship_powered: root.get("ship_powered").and_then(Value::as_bool),
        has_online_leap: None,
        leap_usable: false,
        leap_no_booster: false,
        leap_module_id: None,
    };
    let Some(arr) = root
        .get("modules")
        .and_then(Value::as_array)
        .or_else(|| root.get("abilities").and_then(Value::as_array))
    else {
        return summary;
    };

    let mut found_leap = false;
    let mut exact_leap_id = false;
    for entry in arr {
        let name = entry["name"]
            .as_str()
            .or_else(|| entry["type_name"].as_str())
            .unwrap_or("");
        if !is_leap_engine_name(name) {
            continue;
        }
        let online = entry["online"]
            .as_bool()
            .or_else(|| entry["available"].as_bool())
            .unwrap_or(true);
        if online {
            let abilities = entry["abilities"].as_array();
            let no_booster = abilities.into_iter().flatten().any(|a| {
                a["ability"] == "activate_effect"
                    && a["usable"] == false
                    && a["reason"] == "no_booster"
            });
            if no_booster {
                summary.leap_no_booster = true;
                continue;
            }
            found_leap = true;
            summary.leap_usable |= abilities.into_iter().flatten().any(|a| {
                a["ability"] == "activate_effect" && (a["usable"] == true || a["reason"] == "active")
            });
            let mid = entry.get("module_id").filter(|v| !v.is_null()).cloned();
            let exact = name.eq_ignore_ascii_case("Leap");
            if mid.is_some() && (summary.leap_module_id.is_none() || (!exact_leap_id && exact)) {
                summary.leap_module_id = mid;
                exact_leap_id = exact;
            }
        }
    }
    if found_leap {
        summary.leap_no_booster = false;
    }
    summary.has_online_leap = Some(found_leap);
    summary
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_weapon_fires_by_activation_or_aimed() {
        let modules = json!({"modules": [{"module_id": 4, "type_name": "Railgun", "online": true}]});
        let abilities = |id, command| {
            json!({"ship_powered": true, "modules": [
                {"module_id": 1, "abilities": [{"ability": "activate_effect", "commands": ["activate_module"]}]},
                {"module_id": id, "abilities": [
                    {"ability": "offline", "commands": ["set_module_online"]},
                    {"ability": "activate_effect", "commands": [command]}
                ]}
            ]})
        };
        let found = |id, command| fight_weapon(&modules, &abilities(id, command)).map(|w| (w.module_id, w.aimed));
        assert_eq!(found(4, "activate_module"), Some((json!(4), false)));
        assert_eq!(found(4, "fire_weapon"), Some((json!(4), true)));
        assert_eq!((found(4, "mine"), found(5, "activate_module")), (None, None));
    }

    #[test]
    fn parses_real_live_list_modules_and_list_abilities_shapes() {
        let mods = json!({
            "modules": [
                {"module_id": 1001, "type_name": "Fuel Bay", "online": true},
                {"module_id": 1002, "type_name": "Leap", "online": true},
                {"module_id": 1003, "type_name": "Leap Booster", "online": true},
                {"module_id": 1004, "type_name": "Leap Booster", "online": true},
                {"module_id": 1005, "type_name": "Torchlighter", "online": true},
                {"module_id": 1006, "type_name": "Cast Torch", "online": true},
                {"module_id": 1007, "type_name": "Cutting Laser", "online": true}
            ]
        });
        let parsed = parse_fitted_modules(&mods);
        assert_eq!(parsed.leap_module_id, Some(json!(1002)));
        assert_eq!(parsed.laser_module_id, Some(json!(1007)));
        assert!(parsed.has_online_leap);
        assert_eq!(parsed.online_boosters, 2);
        assert!(parsed.has_casting_gear);

        let abilities = json!({
            "ship_powered": true,
            "modules": [
                {"module_id": 1001, "name": "Fuel Bay", "online": true, "abilities": []},
                {"module_id": 1002, "name": "Leap", "online": true, "abilities": [{"ability": "activate"}]}
            ]
        });
        let ab = parse_abilities(&abilities);
        assert_eq!(ab.ship_powered, Some(true));
        assert_eq!(ab.has_online_leap, Some(true));
        assert_eq!(ab.leap_module_id, Some(json!(1002)));
    }

    #[test]
    fn a_ship_turns_by_the_section_that_it_is_steered_from() {
        let with_root = |type_id: u64| {
            json!({"section_count": 3, "sections": [
                {"section_id": 1, "root": false, "type_id": 98_830},
                {"section_id": 2, "root": true, "type_id": type_id},
                {"section_id": 3, "root": false, "type_id": 97_304}
            ]})
        };
        for (type_id, radius_m) in [(99_225, 8.03), (98_693, 8.03), (98_357, 11.72), (97_302, 26.65)] {
            assert_eq!(parse_root_turn_radius(&with_root(type_id)), Some(radius_m), "{type_id}");
        }
        assert_eq!(parse_root_turn_radius(&json!({"result": with_root(97_304)})), Some(8.62));
        assert_eq!(parse_root_turn_radius(&with_root(99_401)), Some(26.65), "one whose reach is not known");
        let rootless = json!({"sections": [{"section_id": 1, "root": false, "type_id": 99_225}]});
        assert_eq!([&rootless, &json!({})].map(parse_root_turn_radius), [None, None]);
    }

    #[test]
    fn the_leap_is_usable_while_the_game_would_start_it_or_it_runs() {
        for (online, usable, reason, expected) in [
            (true, true, None, true),
            (true, false, Some("active"), true),
            (true, false, Some("no_booster"), false),
            (true, false, Some("no_fuel"), false),
            (false, false, Some("offline"), false),
            (false, false, Some("ship_powered_off"), false),
        ] {
            let abilities = json!({"ship_powered": true, "modules": [
                {"module_id": 1002, "name": "Leap", "online": online, "abilities": [
                    {"ability": "offline", "usable": true},
                    {"ability": "activate_effect", "usable": usable, "reason": reason}
                ]},
                {"module_id": 1003, "name": "Leap Twin Booster", "online": true, "abilities": []},
                {"module_id": 1004, "name": "Leap Twin Booster", "online": true, "abilities": []}
            ]});
            assert_eq!(parse_abilities(&abilities).leap_usable, expected, "{reason:?}");
            assert_eq!(parse_fitted_modules(&abilities).estimated_leap_speed_mps, 6_500.0);
        }
    }

    #[test]
    fn offline_cast_gear_or_leap_booster_only_does_not_fake_ready_capability() {
        let mods = json!({
            "modules": [
                {"module_id": 1003, "type_name": "Leap Booster", "online": true},
                {"module_id": 1005, "type_name": "Torchlighter", "online": true},
                {"module_id": 1006, "type_name": "Cast Torch", "online": false}
            ]
        });
        let parsed = parse_fitted_modules(&mods);
        assert!(!parsed.has_online_leap);
        assert!(parsed.leap_module_id.is_none());
        assert!(!parsed.has_casting_gear);
    }

    #[test]
    fn leap_without_online_booster_does_not_count_as_usable_leap() {
        let leap_only = json!({
            "modules": [
                {"module_id": 1002, "type_name": "Leap", "online": true},
                {"module_id": 1003, "type_name": "Thruster", "online": true}
            ]
        });
        let parsed = parse_fitted_modules(&leap_only);
        assert!(!parsed.has_online_leap);
        assert!(parsed.leap_module_id.is_none());
        assert!(parsed.stranded);

        let leap_offline_booster = json!({
            "modules": [
                {"module_id": 1002, "type_name": "Leap", "online": true},
                {"module_id": 1003, "type_name": "Leap Booster", "online": false}
            ]
        });
        let parsed_off = parse_fitted_modules(&leap_offline_booster);
        assert!(!parsed_off.has_online_leap);
        assert!(parsed_off.leap_module_id.is_none());
        assert!(!parsed_off.stranded);

        let abilities_no_booster = json!({
            "ship_powered": true,
            "modules": [{
                "module_id": 1002,
                "name": "Leap",
                "online": true,
                "abilities": [
                    {"ability": "activate_effect", "usable": false, "reason": "no_booster"}
                ]
            }]
        });
        let ab = parse_abilities(&abilities_no_booster);
        assert!(ab.leap_no_booster);
        assert!(!ab.leap_usable);
        assert_eq!(ab.has_online_leap, Some(false));
        assert!(ab.leap_module_id.is_none());
    }

    #[test]
    fn a_ship_is_stranded_without_a_leap_and_without_both_parts_of_the_cast_gear() {
        for (names, stranded) in [
            (vec!["Thruster", "Leap Booster"], true),
            (vec!["Thruster", "Torchlighter"], true),
            (vec!["Torchlighter", "Cast Torch"], false),
            (vec!["Leap"], true),
            (vec!["Leap", "Leap Booster"], false),
            (vec!["Leap", "Leap Twin Booster"], false),
            (vec![], false),
        ] {
            // What is offline can come online, and `list_abilities` calls the type `name`.
            for key in ["type_name", "name"] {
                let modules = names.iter().map(|name| json!({key: name, "online": false}));
                let reply = json!({"modules": modules.collect::<Vec<_>>()});
                assert_eq!(parse_fitted_modules(&reply).stranded, stranded, "{names:?}");
            }
        }
    }

    #[test]
    fn single_online_plain_leap_booster_reports_nonzero_speed() {
        let reply = json!({
            "modules": [
                {"module_id": 1001, "type_name": "Leap", "online": true},
                {"module_id": 1002, "type_name": "Leap Booster", "online": true}
            ]
        });
        let parsed = parse_fitted_modules(&reply);
        assert!(parsed.has_online_leap);
        assert_eq!(parsed.online_boosters, 1);
        assert!(parsed.estimated_leap_speed_mps >= 1_000.0, "{parsed:?}");
    }

    #[test]
    fn multiple_online_leaps_keep_the_first_online_leap() {
        let mods = json!({
            "modules": [
                {"module_id": 1000, "type_name": "Leap", "online": false},
                {"module_id": 1001, "type_name": "Leap", "online": true},
                {"module_id": 1002, "type_name": "Leap", "online": true},
                {"module_id": 1003, "type_name": "Leap", "online": true},
                {"module_id": 2001, "type_name": "Leap Booster", "online": true}
            ]
        });
        let parsed = parse_fitted_modules(&mods);
        assert_eq!(parsed.leap_module_id, Some(json!(1001)));
        assert_eq!(parsed.online_leap_ids, vec![1001, 1002, 1003]);

        let abilities = json!({
            "ship_powered": true,
            "modules": [
                {"module_id": 1000, "name": "Leap", "online": false, "abilities": []},
                {"module_id": 1001, "name": "Leap", "online": true, "abilities": [
                    {"ability": "activate_effect", "usable": true}
                ]},
                {"module_id": 1002, "name": "Leap", "online": true, "abilities": [
                    {"ability": "activate_effect", "usable": true}
                ]},
                {"module_id": 1003, "name": "Leap", "online": true, "abilities": [
                    {"ability": "activate_effect", "usable": true}
                ]}
            ]
        });
        let ab = parse_abilities(&abilities);
        assert_eq!(ab.leap_module_id, Some(json!(1001)));
        assert!(ab.leap_usable);
    }

    #[test]
    fn online_chista_module_ids_matches_only_online_type_99274() {
        let with_online = json!({
            "modules": [
                {"module_id": 1001, "type_id": 99_274, "type_name": "CHISTA", "online": true},
                {"module_id": 1002, "type_id": 99_274, "type_name": "CHISTA", "online": false},
                {"module_id": 1003, "type_id": 99_274, "type_name": "CHISTA"},
                {"module_id": 1004, "type_id": 12_345, "type_name": "CHISTA", "online": true},
                {"module_id": 1005, "type_id": 99_274, "online": true}
            ]
        });
        assert_eq!(online_chista_module_ids(&with_online), Some(vec![json!(1001), json!(1005)]));

        let wrapped = json!({
            "result": {
                "modules": [
                    {"module_id": "2001", "type_id": "99274", "online": true}
                ]
            }
        });
        assert_eq!(online_chista_module_ids(&wrapped), Some(vec![json!("2001")]));

        let offline_only = json!({
            "modules": [
                {"module_id": 1002, "type_id": 99_274, "type_name": "CHISTA", "online": false}
            ]
        });
        assert_eq!(online_chista_module_ids(&offline_only), Some(Vec::new()));
        assert_eq!(online_chista_module_ids(&json!({})), None);
    }
}

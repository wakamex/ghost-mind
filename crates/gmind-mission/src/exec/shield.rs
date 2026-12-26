//! The Displacement Shield. It holds the ship still from when it goes up until it has dropped.

use serde_json::Value;

/// Whether the shield of the ship is up or goes up, by the answer to `list_abilities` or `list_modules`.
pub(crate) fn is_up(modules: &Value) -> bool {
    modules["modules"].as_array().into_iter().flatten().any(|module| {
        let name = module["type_name"].as_str().or(module["name"].as_str());
        module["active"] == true && name.is_some_and(|name| name.ends_with("Displacement Shield"))
    })
}

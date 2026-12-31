//! In-memory simulated Ghost Protocol game servers for workspace tests.

#![allow(clippy::disallowed_methods)]

pub mod creche_game;
pub mod eval_gate;
pub mod gun_game;
pub mod hunter_game;
pub mod leap_game;
pub mod sunlight;
pub mod walls;

pub use creche_game::CrecheGame;
pub use gun_game::{Gun, Npc};
pub use hunter_game::GameHunter;
pub use leap_game::LeapGame;
pub use sunlight::Sunlight;
pub use walls::{WallWorld, plan_wall_detour, plan_wall_path};

use gmind_client::MockClient;
use serde_json::json;

    pub fn seed_safe_space(client: &mut MockClient) {
        client.set_default(
            "get_ship_state",
            json!({
                "in_space": true,
                "ball_id": "self-1",
                "ship_name": "Starter",
                "type_name": "Reflex",
                "solar_system_id": 1,
                "position": [10_000.0, 0.0, 0.0],
                "speed": 0.0
            }),
        );
        client.set_default(
            "get_temperature",
            json!({"external": 520.0, "internal": 180.0, "overheat_at": 500.0}),
        );
        client.set_default(
            "get_shell_status",
            json!({"shell_points": 2.0, "shell_points_cap": 100.0}),
        );
        client.set_default(
            "get_vitals",
            json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 200.0, "capacitor_capacity": 200.0, "fuel": 400.0}),
        );
        client.set_default("list_ships", json!({"ships": []}));
        client.set_default(
            "list_nearby",
            json!({
                "objects": [
                    {"ball_id": "ast-1", "category_name": "Asteroid", "type_name": "Silicate", "distance": 1_500.0}
                ]
            }),
        );
        client.set_default(
            "get_direction",
            json!({"direction": [1.0, 0.0, 0.0], "centre_distance": 1_700.0, "distance": 1_500.0}),
        );
        client.set_default(
            "list_landmarks",
            json!({"landmarks": [{"kind": "Sun", "position": [0.0, 0.0, 0.0]}]}),
        );
        client.set_default("fly_to", json!({"ok": true}));
        client.set_default("stop", json!({"ok": true}));
        client.set_default("get_flight_input", json!({"guided": {"flight": null}}));
    }

    pub fn stock_up(client: &mut MockClient, recipe_id: u64) -> serde_json::Value {
        let stack = |item_id: u64, material: &str, kg: f64| json!({"item_id": item_id, "type_name": material, "quantity": kg});
        let (iron, copper) = ([stack(10, "Nickel-iron", 9_000.0), stack(11, "Nickel-iron", 7_000.0)], stack(12, "Copper", 10_000.0));
        let (platinoids, feldspar) = (stack(13, "Platinoids", 90_000.0), stack(20, "Feldspar", 100_000.0));
        let metal = json!([copper, iron[0], iron[1], platinoids]);
        let recipe = json!({"recipe_id": recipe_id, "name": "Plate", "inputs_per_run": [
            {"name": "Metal", "per_run": 1_360.0, "per_run_m3": 0.17, "stacks": metal},
            {"name": "Filler", "per_run": 150.0, "stacks": [platinoids, iron[0], iron[1], copper, feldspar]},
        ]});
        client.set_default("list_recipes", json!({"recipes": [recipe]}));
        client.set_default("list_cargo", json!({"items": [
            {"type_name": "Nickel-iron", "quantity": 9_000.0, "volume": 1.125},
            {"type_name": "Copper", "quantity": 8_960.0, "volume": 1.0},
            {"type_name": "Copper", "quantity": 1_040.0, "volume": 0.116},
        ]}));
        client.set_default("start_job", json!({"started": true}));
        json!([10, 11, 20])
    }

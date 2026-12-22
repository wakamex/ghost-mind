//! Fits modules from the hold onto the ship.

use crate::runner::find_cargo_item;
use anyhow::Result;
use gmind_client::GhostClient;
use serde_json::{Value, json};

/// The modules on the ship.
pub(crate) async fn modules(client: &mut impl GhostClient) -> Result<Vec<Value>> {
    let listed = client.call("list_modules", json!({})).await?;
    Ok(listed["modules"].as_array().cloned().unwrap_or_default())
}

/// Fits an item of the hold into the first place for it inside the ship. `None` when there is none.
pub(crate) async fn fit_inside(client: &mut impl GhostClient, item_id: &Value) -> Result<Option<Value>> {
    let spots = client.call("list_fit_spots", json!({"item_id": item_id})).await?;
    let Some(spot) = spots["spots"].get(0) else {
        return Ok(None);
    };
    let order = json!({
        "item_id": item_id,
        "section_id": spot["section_id"],
        "level": spot["level"],
        "rotation": spot["rotation"],
        "x": spot["x"],
        "y": spot["y"],
    });
    client.call("install_module", order).await.map(Some)
}

/// Fits an item of the hold onto the outside of the ship, as near to a module that is online as it goes,
/// and on a side that faces `facing` when one is given. Returns the place and the game's reply, or `None`
/// when there is no such place.
pub(crate) async fn fit_outside(
    client: &mut impl GhostClient,
    item_id: &Value,
    facing: Option<&str>,
) -> Result<Option<(Value, Value)>> {
    let place = |at: &Value| {
        Some((at["section_id"].as_u64()?, at["level"].as_i64()?, at["x"].as_i64()?, at["y"].as_i64()?))
    };
    let fitted = modules(client).await.unwrap_or_default();
    let online = fitted.iter().filter(|m| m["online"] == true);
    let online: Vec<_> = online.filter_map(|m| place(&m["placement"])).collect();

    let mut spots: Vec<Value> = Vec::new();
    for offset in (0..600).step_by(60) {
        let order = json!({"item_id": item_id, "offset": offset});
        let page = client.call("list_exterior_spots", order).await?;
        let listed = page["spots"].as_array().cloned().unwrap_or_default();
        let last = listed.len() < 60;
        spots.extend(listed.into_iter().filter(|s| facing.is_none_or(|f| s["facing"] == f)));
        if last {
            break;
        }
    }
    let way_to_power = |spot: &Value| {
        let (section, level, x, y) = place(spot)?;
        let near = online.iter().filter(|at| at.0 == section);
        near.map(|at| (at.1 - level).abs() * 100 + (at.2 - x).abs() + (at.3 - y).abs()).min()
    };
    let nearest = spots.into_iter().min_by_key(|spot| way_to_power(spot).unwrap_or(i64::MAX));
    let Some(spot) = nearest else {
        return Ok(None);
    };
    let order = json!({
        "item_id": item_id,
        "section_id": spot["section_id"],
        "facing": spot["facing"],
        "level": spot["level"],
        "quarter_turns": spot["quarter_turns"],
        "x": spot["x"],
        "y": spot["y"],
    });
    let reply = client.call("install_exterior_module", order).await?;
    Ok(Some((spot, reply)))
}

/// Fits the first thing that a collected job made. What does not fit stays in the hold.
pub(crate) async fn fit_collected(client: &mut impl GhostClient, collected: &Value) {
    if let Some(made) = collected["items"][0]["type_name"].as_str()
        && let Ok(Some(item_id)) = find_cargo_item(client, made).await
    {
        let _ = fit_inside(client, &item_id).await;
    }
}

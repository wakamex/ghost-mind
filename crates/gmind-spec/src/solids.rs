//! The whole shapes of the solid things around, and the shade they give.
//!
//! The game gives out the shape of one object in pages, two a second. That takes some ten seconds for the largest
//! structures and one page for most others, so each shape is read once and [kept](gmind_client::Kept::solids).

use crate::resolve::{norm, parse_vec3, sub};
use anyhow::{Context, Result, bail};
use ghost_world::shadow::ShadowScene;
use ghost_world::shapes::{ConvexFace, Hull, Vec3, parse_collision_shapes_world, parse_id_string};
use gmind_client::{GhostClient, SolidKey, SolidPart};
use serde_json::{Value, json};
use std::sync::Arc;

/// The most that the game lists around a ship, counted from the edge of each object.
pub const REACH_M: f64 = 20_000.0;
/// The most triangles that the game puts in a page.
const PAGE_TRIANGLES: u64 = 15_000;
/// Smaller things hide no ship for longer than it takes to pass them.
const SMALLEST_M: f64 = 60.0;
/// How many pages one look may cost. What is left over gives no shade until the next look.
const PAGES: usize = 40;
/// The game sorts the pieces by their distance to the ship, so a ship that moves gets some twice and misses others.
const STANDS_WITHIN_M: f64 = 1.0;

/// The shape of an object, as far as it was read.
pub(crate) enum Shape {
    Whole(Arc<Hull>),
    /// All that is within `known_m` of the ship. Beyond that there may be walls that nobody knows of.
    Near { hull: Hull, known_m: f64 },
}

/// The shade around a ship, for `suns` with their frostlines. `None` when nothing solid is near. A shape that cannot be
/// read whole gives no shade. New shapes are read only when the caller has the time for it (`may_read`) and the ship is at
/// rest. Otherwise those kept from before are all there is.
pub async fn shadow_scene(
    client: &mut impl GhostClient,
    suns: &[(Vec3, f64)],
    may_read: bool,
) -> Result<Option<ShadowScene>> {
    if !may_read && client.kept().is_none_or(|kept| kept.solids.is_empty()) {
        return Ok(None);
    }
    let Place { system, here, speed_mps } = place(client).await?;
    let mut pages = if may_read && speed_mps <= STANDS_WITHIN_M { PAGES } else { 0 };
    let listed = client.call("list_collision_objects", json!({"reach": REACH_M})).await?;
    let mut hulls: Vec<Hull> = Vec::new();
    for object in listed["objects"].as_array().into_iter().flatten().filter(|object| gives_shade(object)) {
        let Some(ball_id) = parse_id_string(&object["ball_id"]) else { continue };
        let radius_m = object["radius"].as_f64().unwrap_or(0.0);
        if let Some(hull) = kept_whole(client, &solid_key(system, &ball_id, radius_m)) {
            hulls.push((*hull).clone());
        } else if pages > 0
            && let Ok(Shape::Whole(hull)) = shape(client, &ball_id, radius_m, &mut pages).await
        {
            hulls.push((*hull).clone());
        }
    }
    Ok((!hulls.is_empty()).then(|| ShadowScene::build(here, suns, &hulls)))
}

fn solid_key(system: u64, ball_id: &str, radius_m: f64) -> SolidKey {
    SolidKey { system, ball_id: ball_id.to_owned(), radius_m: radius_m.round() as u64 }
}

fn kept_whole(client: &mut impl GhostClient, key: &SolidKey) -> Option<Arc<Hull>> {
    client.kept().and_then(|kept| kept.solids.get(key).cloned())
}

/// The shape of an object, kept from before or read with as many pages as are left in `pages`. A shape begun is read on
/// by the next call from the same place.
pub(crate) async fn shape(
    client: &mut impl GhostClient,
    ball_id: &str,
    radius_m: f64,
    pages: &mut usize,
) -> Result<Shape> {
    let Place { system, here, speed_mps } = place(client).await?;
    let key = solid_key(system, ball_id, radius_m);
    if let Some(hull) = kept_whole(client, &key) {
        return Ok(Shape::Whole(hull));
    }
    let begun = client.kept().and_then(|mut kept| kept.solid_parts.remove(&key));
    let mut part = begun
        .filter(|begun| norm(sub(begun.from, here)) <= STANDS_WITHIN_M)
        .unwrap_or_else(|| SolidPart { from: here, skip: 0, hull: Hull::default() });
    let (mut is_whole, mut read) = (false, 0);
    while !is_whole && *pages > 0 {
        *pages -= 1;
        let args = json!({
            "ball_id": ball_id, "reach": REACH_M, "max_triangles": PAGE_TRIANGLES, "skip_triangles": part.skip,
        });
        let page = match client.call("get_collision_shapes", args).await {
            Ok(page) => page,
            Err(refused) => {
                // The next call goes on from here, if the ship was at rest for all of what came.
                if part.skip > 0 && (read == 0 || is_still_at(client, here).await) {
                    keep_part(client, key, part);
                }
                return Err(refused);
            }
        };
        read += 1;
        let hull = parse_collision_shapes_world(&page, here)?.into_iter().next().context("the game has no shape of it")?;
        // The boxes and spheres come with the first page only.
        if part.skip == 0 {
            part.hull = hull;
        } else {
            part.hull.faces.extend(hull.faces);
        }
        is_whole = page["truncated"] != true;
        let next = page["next_skip_triangles"].as_u64().unwrap_or(0);
        if !is_whole && next <= part.skip {
            bail!("the pages of {ball_id} do not go on after {} triangles", part.skip);
        }
        part.skip = next;
    }
    if read > 1 && !is_still_at(client, here).await {
        bail!("the ship moved while the shape of {ball_id} came");
    }
    if is_whole {
        let hull = Arc::new(part.hull);
        // What came to a ship in flight is off by the way it made meanwhile.
        if speed_mps <= STANDS_WITHIN_M
            && let Some(mut kept) = client.kept()
        {
            kept.solids.retain(|other, _| other.system == system);
            kept.solids.insert(key, hull.clone());
        }
        return Ok(Shape::Whole(hull));
    }
    // The nearest pieces come first.
    let nearest_m = |face: &ConvexFace| face.corners.iter().map(|&p| norm(sub(p, here))).fold(f64::INFINITY, f64::min);
    let near = Shape::Near { hull: part.hull.clone(), known_m: part.hull.faces.last().map_or(0.0, nearest_m) };
    if part.skip > 0 {
        keep_part(client, key, part);
    }
    Ok(near)
}

async fn is_still_at(client: &mut impl GhostClient, here: Vec3) -> bool {
    place(client).await.is_ok_and(|now| norm(sub(now.here, here)) <= STANDS_WITHIN_M)
}

fn keep_part(client: &mut impl GhostClient, key: SolidKey, part: SolidPart) {
    if let Some(mut kept) = client.kept() {
        kept.solid_parts.retain(|other, _| other.system == key.system);
        kept.solid_parts.insert(key, part);
    }
}

/// Whether more of an object's shape is to come.
pub(crate) fn is_begun(client: &mut impl GhostClient, ball_id: &str) -> bool {
    client.kept().is_some_and(|kept| kept.solid_parts.keys().any(|key| key.ball_id == ball_id))
}

struct Place {
    system: u64,
    here: Vec3,
    speed_mps: f64,
}

async fn place(client: &mut impl GhostClient) -> Result<Place> {
    let ship = client.call("get_ship_state", json!({})).await?;
    let here = parse_vec3(&ship["position"]).context("the game tells no place of the ship")?;
    let speed_mps = ship["speed"].as_f64().unwrap_or(0.0);
    Ok(Place { system: ship["solar_system_id"].as_u64().unwrap_or(0), here, speed_mps })
}

/// Whether an entry of `list_collision_objects` is solid, stays where it is and is large enough to hide a ship.
/// Scenery is left out: ships stood in sunlight inside it.
fn gives_shade(object: &Value) -> bool {
    let type_name = object["type_name"].as_str().unwrap_or_default();
    let parts: u64 = ["spheres", "boxes", "pieces"].iter().filter_map(|kind| object[kind].as_u64()).sum();
    let named = Hull { type_name: type_name.to_owned(), ..Hull::default() };
    parts > 0
        && object["radius"].as_f64().is_some_and(|radius_m| radius_m >= SMALLEST_M)
        && !type_name.eq_ignore_ascii_case("Dungeon Decor")
        && !named.is_trigger_volume()
        && !named.is_movable_entity()
}

#[cfg(test)]
mod tests {
    use super::*;
    use gmind_client::{GameError, Kept, KeptGuard, MockClient};
    use std::collections::HashSet;
    use std::time::Duration;

    /// The mock client with a memory, as the real one has.
    struct Keeping(MockClient, Kept);

    impl GhostClient for Keeping {
        async fn call(&mut self, command: &str, arguments: Value) -> Result<Value> {
            self.0.call(command, arguments).await
        }
        type Beside = MockClient;
        async fn beside(&self) -> Result<MockClient> {
            self.0.beside().await
        }
        fn holds_lease(&self) -> bool {
            self.0.holds_lease()
        }
        async fn try_claim(&mut self, controller_id: &str, ttl_seconds: u32) -> Result<Value> {
            self.0.try_claim(controller_id, ttl_seconds).await
        }
        async fn release(&mut self) -> Result<()> {
            self.0.release().await
        }
        async fn wait_event(&mut self, names: &[&str], timeout: Duration) -> Result<Option<Value>> {
            self.0.wait_event(names, timeout).await
        }
        fn kept(&mut self) -> Option<KeptGuard<'_>> {
            Some(KeptGuard::Borrowed(&mut self.1))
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
    }

    /// A wall of 2 km by 2 km across the light, `x` metres from the ship, as one piece from `y` to `y + 1000`.
    fn piece(x: i64, y: i64) -> Value {
        let corners: Vec<_> = [x, x + 10]
            .into_iter()
            .flat_map(|x| [[x, y, -1_000], [x, y, 1_000], [x, y + 1_000, -1_000], [x, y + 1_000, 1_000]])
            .collect();
        json!(corners)
    }

    fn page(faces: Vec<Value>, next: Option<u64>) -> Value {
        json!({
            "objects": [{"ball_id": "7", "type_name": "Creche 01", "spheres": [], "boxes": [], "faces": faces}],
            "truncated": next.is_some(), "next_skip_triangles": next.unwrap_or(0),
        })
    }

    fn game(objects: Value) -> MockClient {
        let mut game = MockClient::new();
        game.set_default("get_ship_state", json!({"position": [1.0e10, 0.0, 0.0], "solar_system_id": 5}));
        game.set_default("list_collision_objects", json!({"objects": objects}));
        game
    }

    fn shapes_asked(game: &MockClient) -> Vec<&Value> {
        game.history().iter().filter(|call| call.command == "get_collision_shapes").map(|call| &call.arguments).collect()
    }

    fn creche() -> Value {
        json!({"ball_id": "7", "type_name": "Creche 01", "radius": 47_673, "gap": 0, "spheres": 0, "boxes": 0, "pieces": 2})
    }

    const SUN: [(Vec3, f64); 1] = [([0.0; 3], 4.0e10)];

    #[tokio::test]
    async fn the_shade_of_a_structure_is_put_together_from_all_its_pages() {
        let mut game = game(json!([creche()]));
        game.push_reply("get_collision_shapes", page(vec![piece(500, -1_000)], Some(6)));
        game.push_reply("get_collision_shapes", page(vec![piece(500, 0)], None));
        let scene = shadow_scene(&mut game, &SUN, true).await.unwrap().unwrap();
        for y in [-500.0, 500.0] {
            assert!(scene.is_point_shaded([1.0e10 + 2_000.0, y, 0.0]), "behind the piece at {y}");
        }
        assert!(!scene.is_point_shaded([1.0e10, 0.0, 0.0]), "the ship stands before the wall");
        assert!((scene.external_temp_k([1.0e10, 0.0, 0.0]) - 300.0).abs() < 0.1);
        let asked: Vec<_> = shapes_asked(&game).iter().map(|args| args["skip_triangles"].clone()).collect();
        assert_eq!(asked, [json!(0), json!(6)]);
    }

    #[tokio::test]
    async fn a_shape_that_came_while_the_ship_moved_gives_no_shade() {
        let mut game = game(json!([creche()]));
        for _ in 0..2 {
            game.push_reply("get_ship_state", json!({"position": [1.0e10, 0.0, 0.0], "solar_system_id": 5}));
        }
        game.push_reply("get_ship_state", json!({"position": [1.0e10 + 40.0, 0.0, 0.0], "solar_system_id": 5}));
        game.push_reply("get_collision_shapes", page(vec![piece(500, -1_000)], Some(6)));
        game.push_reply("get_collision_shapes", page(vec![piece(500, 0)], None));
        assert!(shadow_scene(&mut game, &SUN, true).await.unwrap().is_none());
    }

    #[tokio::test]
    async fn a_ship_in_flight_is_told_the_shape_of_a_rock_and_keeps_none_of_it() {
        let mut mock = game(json!([]));
        mock.set_default("get_ship_state", json!({"position": [1.0e10, 0.0, 0.0], "speed": 80.0}));
        mock.set_default("get_collision_shapes", page(vec![piece(500, -500)], None));
        let mut game = Keeping(mock, Kept::default());
        assert!(matches!(shape(&mut game, "7", 300.0, &mut 1).await, Ok(Shape::Whole(_))));
        assert!(game.1.solids.is_empty());
    }

    #[tokio::test]
    async fn ships_scenery_and_small_things_are_not_asked_for() {
        let of = |type_name: &str, radius: u64| json!({"ball_id": "9", "type_name": type_name, "radius": radius, "pieces": 3});
        let objects = json!([of("Assembly", 90), of("Dungeon Decor", 276_077), of("Salvageable Debris", 40)]);
        let mut game = game(objects);
        assert!(shadow_scene(&mut game, &SUN, true).await.unwrap().is_none());
        assert!(shapes_asked(&game).is_empty());
    }

    #[tokio::test]
    async fn who_reads_a_page_at_a_time_knows_the_near_part_first_and_then_keeps_the_whole() {
        let mut mock = game(json!([creche()]));
        mock.push_reply("get_collision_shapes", page(vec![piece(500, -500)], Some(6)));
        mock.push_reply("get_collision_shapes", page(vec![piece(9_000, 0)], None));
        let mut game = Keeping(mock, Kept::default());
        let Ok(Shape::Near { hull, known_m }) = shape(&mut game, "7", 47_673.0, &mut 1).await else {
            panic!("the first page is not all");
        };
        assert_eq!(hull.faces.len(), 1);
        assert!((1_000.0..1_300.0).contains(&known_m), "to the nearest corner of its last piece: {known_m}");
        assert!(is_begun(&mut game, "7"));
        for _ in 0..2 {
            let Ok(Shape::Whole(hull)) = shape(&mut game, "7", 47_673.0, &mut 1).await else {
                panic!("the second page is the last");
            };
            assert_eq!(hull.faces.len(), 2);
        }
        assert!(!is_begun(&mut game, "7"));
        assert_eq!(shapes_asked(&game.0).len(), 2, "what is whole is not asked for again");
    }

    #[tokio::test]
    async fn the_boxes_of_the_first_page_stay_when_the_later_ones_bring_none() {
        let mut game = game(json!([creche()]));
        let mut first = page(vec![piece(500, -1_000)], Some(6));
        first["objects"][0]["boxes"] = json!([[[505, 3_500, 0], [5, 0, 0], [0, 500, 0], [0, 0, 1_000]]]);
        first["objects"][0]["spheres"] = json!([[505, 6_000, 0, 400]]);
        game.push_reply("get_collision_shapes", first);
        game.push_reply("get_collision_shapes", page(vec![piece(500, 0)], Some(12)));
        game.push_reply("get_collision_shapes", page(vec![piece(500, 1_000)], None));
        let scene = shadow_scene(&mut game, &SUN, true).await.unwrap().unwrap();
        for (y, by) in [(-500.0, "first piece"), (500.0, "second"), (1_500.0, "third"), (3_500.0, "box"), (6_000.0, "sphere")] {
            assert!(scene.is_point_shaded([1.0e10 + 2_000.0, y, 0.0]), "behind the {by}");
        }
        assert!(!scene.is_point_shaded([1.0e10 + 2_000.0, 2_500.0, 0.0]));
    }

    #[tokio::test]
    async fn without_time_to_read_only_the_shapes_kept_from_before_give_shade() {
        let mut mock = game(json!([creche()]));
        mock.push_reply("get_collision_shapes", page(vec![piece(500, -1_000)], None));
        let mut game = Keeping(mock, Kept::default());
        assert!(shadow_scene(&mut game, &SUN, false).await.unwrap().is_none());
        assert!(game.0.history().is_empty(), "with nothing kept there is nothing to ask");
        assert!(shadow_scene(&mut game, &SUN, true).await.unwrap().is_some());
        let scene = shadow_scene(&mut game, &SUN, false).await.unwrap().unwrap();
        assert!(scene.is_point_shaded([1.0e10 + 2_000.0, -500.0, 0.0]));
        assert_eq!(shapes_asked(&game.0).len(), 1);
    }

    #[tokio::test]
    async fn a_refused_page_costs_nothing_of_what_came_before() {
        let refused = || GameError::new(-32000, "game_error", "the game is away for a moment");
        let mut mock = game(json!([creche()]));
        mock.push_reply("get_collision_shapes", page(vec![piece(500, -1_000)], Some(6)));
        mock.push_reply("get_collision_shapes", page(vec![piece(500, 0)], Some(12)));
        mock.push_error("get_collision_shapes", refused());
        mock.push_error("get_collision_shapes", refused());
        mock.push_reply("get_collision_shapes", page(vec![piece(500, 1_000)], None));
        let mut game = Keeping(mock, Kept::default());
        assert!(shape(&mut game, "7", 47_673.0, &mut 5).await.is_err());
        assert!(is_begun(&mut game, "7"));
        assert!(shape(&mut game, "7", 47_673.0, &mut 5).await.is_err());
        assert!(is_begun(&mut game, "7"));
        let Ok(Shape::Whole(hull)) = shape(&mut game, "7", 47_673.0, &mut 5).await else {
            panic!("the last page came");
        };
        assert_eq!(hull.faces.len(), 3);
        let asked: Vec<_> = shapes_asked(&game.0).iter().map(|args| args["skip_triangles"].clone()).collect();
        assert_eq!(asked, [json!(0), json!(6), json!(12), json!(12), json!(12)]);
    }

    #[tokio::test]
    async fn two_shapes_are_read_side_by_side() {
        let mut mock = game(json!([creche()]));
        for next in [Some(6), Some(6), None, None] {
            mock.push_reply("get_collision_shapes", page(vec![piece(500, 0)], next));
        }
        let mut game = Keeping(mock, Kept::default());
        for id in ["7", "8"] {
            assert!(matches!(shape(&mut game, id, 47_673.0, &mut 1).await, Ok(Shape::Near { .. })));
        }
        for id in ["7", "8"] {
            let Ok(Shape::Whole(hull)) = shape(&mut game, id, 47_673.0, &mut 1).await else {
                panic!("the second page of {id} is the last");
            };
            assert_eq!(hull.faces.len(), 2);
        }
    }

    #[tokio::test]
    async fn a_shape_begun_elsewhere_is_read_from_the_start() {
        let mut mock = game(json!([creche()]));
        mock.set_default("get_collision_shapes", page(vec![piece(500, -500)], Some(6)));
        let mut game = Keeping(mock, Kept::default());
        shape(&mut game, "7", 47_673.0, &mut 1).await.unwrap();
        game.0.set_default("get_ship_state", json!({"position": [1.0e10 + 900.0, 0.0, 0.0], "solar_system_id": 5}));
        shape(&mut game, "7", 47_673.0, &mut 1).await.unwrap();
        assert!(shapes_asked(&game.0).iter().all(|args| args["skip_triangles"] == 0));
    }

    #[tokio::test]
    async fn no_shade_is_looked_for_beyond_what_is_known_of_a_structure() {
        // Behind the wall it is dark from 2 km beside the ship on. The page ends with a sliver 1.2 km away.
        let wall = |x: i64| json!([[x, 5_000, 0], [100, 0, 0], [0, 3_000, 0], [0, 0, 3_000]]);
        for (next, is_found) in [(Some(6), false), (None, true)] {
            let mut game = game(json!([creche()]));
            let mut told = page(vec![json!([[1_200, 0, 0], [1_204, 0, 0], [1_200, 4, 0], [1_200, 0, 4]])], next);
            told["objects"][0]["boxes"] = json!([wall(-5_000)]);
            game.set_default("get_collision_shapes", told);
            game.set_default(
                "get_direction",
                json!({"distance": 0.0, "centre_distance": 4_000.0, "direction": [1.0, 0.0, 0.0]}),
            );
            let here = [1.0e10, 0.0, 0.0];
            let shades = crate::resolve::shades_behind(&mut game, "7", 47_673.0, here, &[[0.0; 3]], 100.0).await;
            assert_eq!(shades.is_some_and(|shades| !shades.is_empty()), is_found);
        }
    }
}

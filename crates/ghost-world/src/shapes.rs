//! Geometry types parsed from Ghost Protocol's `get_collision_shapes` replies.
//!
//! `get_collision_shapes` returns shapes in ship-relative metres along world axes.
//! `parse_collision_shapes_relative` keeps them ship-relative; `parse_collision_shapes_world`
//! translates them by the ship's world position into world metres.

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// A 3D point or vector in metres along world axes.
pub type Vec3 = [f64; 3];

#[inline]
pub fn add(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
pub fn sub(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub fn scale(a: Vec3, s: f64) -> Vec3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
pub fn dot(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub fn norm_sq(a: Vec3) -> f64 {
    dot(a, a)
}

#[inline]
pub fn norm(a: Vec3) -> f64 {
    norm_sq(a).sqrt()
}

#[inline]
pub fn normalize(a: Vec3) -> Option<Vec3> {
    let n = norm(a);
    if n > 1e-12 { Some(scale(a, 1.0 / n)) } else { None }
}

/// Collision sphere `[x, y, z, radius]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Sphere {
    pub center: Vec3,
    pub radius: f64,
}

/// Oriented bounding box defined by its centre and three half-axis vectors.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OrientedBox {
    pub center: Vec3,
    pub axes: [Vec3; 3],
}

impl OrientedBox {
    /// Half-extent of the box projected onto a unit direction vector.
    #[inline]
    pub fn extent_along(&self, unit_dir: Vec3) -> f64 {
        dot(self.axes[0], unit_dir).abs()
            + dot(self.axes[1], unit_dir).abs()
            + dot(self.axes[2], unit_dir).abs()
    }

    /// All 8 corners of the box.
    pub fn corners(&self) -> [Vec3; 8] {
        let [a0, a1, a2] = self.axes;
        let c = self.center;
        let mut out = [[0.0; 3]; 8];
        for (i, slot) in out.iter_mut().enumerate() {
            let s0 = if i & 1 != 0 { 1.0 } else { -1.0 };
            let s1 = if i & 2 != 0 { 1.0 } else { -1.0 };
            let s2 = if i & 4 != 0 { 1.0 } else { -1.0 };
            *slot = [
                c[0] + s0 * a0[0] + s1 * a1[0] + s2 * a2[0],
                c[1] + s0 * a0[1] + s1 * a1[1] + s2 * a2[1],
                c[2] + s0 * a0[2] + s1 * a1[2] + s2 * a2[2],
            ];
        }
        out
    }

    /// Index pairs connecting the 12 edges of `corners()`.
    pub const EDGES: [(usize, usize); 12] = [
        (0, 1),
        (2, 3),
        (4, 5),
        (6, 7),
        (0, 2),
        (1, 3),
        (4, 6),
        (5, 7),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ];

    /// Conservative bounding-sphere radius around `center`.
    #[inline]
    pub fn bounding_radius(&self) -> f64 {
        norm(self.axes[0]) + norm(self.axes[1]) + norm(self.axes[2])
    }
}

/// One convex mesh piece given by its corner points (its solid is the convex hull of `corners`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConvexFace {
    pub corners: Vec<Vec3>,
}

/// Tactical semantic category for a collision hull or overview object.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HullClass {
    Hostile,
    Dock,
    Wreck,
    Ship,
    Asteroid,
    Structure,
    Decor,
    Trigger,
}

impl HullClass {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Hostile => "hostile",
            Self::Dock => "dock",
            Self::Wreck => "wreck",
            Self::Ship => "ship",
            Self::Asteroid => "asteroid",
            Self::Structure => "structure",
            Self::Decor => "decor",
            Self::Trigger => "trigger",
        }
    }
}

/// Classifies an in-game object by its type/group name and active combat threat flag.
pub fn classify_object_name(type_name: &str, group_name: &str, is_hostile: bool) -> HullClass {
    if is_hostile {
        return HullClass::Hostile;
    }
    let t = type_name.to_ascii_lowercase();
    let g = group_name.to_ascii_lowercase();
    let any = |kws: &[&str]| kws.iter().any(|kw| t.contains(kw) || g.contains(kw));

    if any(&["fog override", "audio object", "guide path", "locator beacon"]) {
        HullClass::Trigger
    } else if any(&["dungeon decor"]) {
        HullClass::Decor
    } else if any(&[
        "caird", "luthier", "ostler", "raider", "sentinel", "quarrier", "silphid", "drone",
    ]) {
        HullClass::Hostile
    } else if any(&["dock", "slingshot", "stargate", "station", "fueling"]) {
        HullClass::Dock
    } else if any(&[
        "abandoned",
        "wreck",
        "hauler",
        "debris",
        "salvage",
        "container",
        "locker",
        "cache",
        "insulated tank",
        "corpse",
        "ruin",
    ]) {
        HullClass::Wreck
    } else if any(&[
        "assembly",
        "shuttle",
        "corvette",
        "frigate",
        "cruiser",
        "destroyer",
        "battlecruiser",
        "battleship",
        "capsule",
    ]) {
        HullClass::Ship
    } else if any(&["asteroid", "bloom", "ingot", "greenstone", "regolith", "ore"]) {
        HullClass::Asteroid
    } else {
        HullClass::Structure
    }
}

/// All collision primitives belonging to one game object (`ball_id`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Hull {
    pub ball_id: String,
    pub type_name: String,
    pub spheres: Vec<Sphere>,
    pub boxes: Vec<OrientedBox>,
    pub faces: Vec<ConvexFace>,
}

impl Hull {
    /// Returns true for non-solid trigger volumes, 1 m marker spheres (fog overrides, audio
    /// emitters, guide beacons), and giant hollow set-dressing hulls (`Dungeon Decor`) that do
    /// not provide reliable physical shade or flight cover.
    pub fn is_trigger_volume(&self) -> bool {
        let lower = self.type_name.to_ascii_lowercase();
        [
            "fog override",
            "audio object",
            "guide path",
            "locator beacon",
            "dungeon decor",
        ]
        .iter()
        .any(|kw| lower.contains(kw))
    }

    /// Returns true for moving ships or NPC drones (such as Quarrier drones) that cannot provide
    /// reliable static shade.
    pub fn is_movable_entity(&self) -> bool {
        let lower = self.type_name.to_ascii_lowercase();
        [
            "drone",
            "quarrier",
            "silphid",
            "caird",
            "luthier",
            "ostler",
            "raider",
            "sentinel",
            "assembly",
            "shuttle",
            "corvette",
            "frigate",
            "cruiser",
            "destroyer",
            "battlecruiser",
            "battleship",
            "capsule",
        ]
        .iter()
        .any(|kw| lower.contains(kw))
    }

    /// Returns true if this hull is a static solid object suitable for solar shadow occlusion.
    pub fn is_static_occluder(&self) -> bool {
        !self.is_trigger_volume() && !self.is_movable_entity() && !self.is_empty()
    }

    pub fn is_empty(&self) -> bool {
        self.spheres.is_empty() && self.boxes.is_empty() && self.faces.is_empty()
    }

    /// Tactical semantic class for rendering and filtering.
    pub fn semantic_class(&self, hostile_ball_ids: &[String]) -> HullClass {
        let is_hostile = hostile_ball_ids.iter().any(|id| id == &self.ball_id);
        classify_object_name(&self.type_name, "", is_hostile)
    }

    /// Approximate centroid across the hull's boxes, spheres, and convex face vertices.
    pub fn centroid(&self) -> Option<Vec3> {
        let mut sum = [0.0; 3];
        let mut count = 0usize;
        for b in &self.boxes {
            sum = add(sum, b.center);
            count += 1;
        }
        for s in &self.spheres {
            sum = add(sum, s.center);
            count += 1;
        }
        for f in &self.faces {
            for &pt in &f.corners {
                sum = add(sum, pt);
                count += 1;
            }
        }
        if count == 0 {
            None
        } else {
            Some(scale(sum, 1.0 / count as f64))
        }
    }

    /// Returns a copy of this hull translated by `offset`.
    pub fn translated(&self, offset: Vec3) -> Self {
        Self {
            ball_id: self.ball_id.clone(),
            type_name: self.type_name.clone(),
            spheres: self
                .spheres
                .iter()
                .map(|s| Sphere { center: add(s.center, offset), radius: s.radius })
                .collect(),
            boxes: self
                .boxes
                .iter()
                .map(|b| OrientedBox { center: add(b.center, offset), axes: b.axes })
                .collect(),
            faces: self
                .faces
                .iter()
                .map(|f| ConvexFace {
                    corners: f.corners.iter().map(|&p| add(p, offset)).collect(),
                })
                .collect(),
        }
    }
}

/// Parses a `ball_id` JSON field that may arrive as either a decimal string (> 2^53) or an integer.
pub fn parse_id_string(v: &Value) -> Option<String> {
    if let Some(s) = v.as_str() {
        Some(s.to_owned())
    } else if let Some(u) = v.as_u64() {
        Some(u.to_string())
    } else {
        v.as_i64().map(|i| i.to_string())
    }
}

/// Parses a 3-element JSON array into `Vec3`.
pub fn parse_vec3(v: &Value) -> Option<Vec3> {
    let arr = v.as_array()?;
    if arr.len() < 3 {
        return None;
    }
    Some([arr[0].as_f64()?, arr[1].as_f64()?, arr[2].as_f64()?])
}

/// Parses a `get_collision_shapes` result into hulls in ship-relative metres.
pub fn parse_collision_shapes_relative(value: &Value) -> Result<Vec<Hull>> {
    let objects = value
        .get("objects")
        .and_then(Value::as_array)
        .context("get_collision_shapes payload missing `objects` array")?;
    let mut hulls = Vec::with_capacity(objects.len());
    for obj in objects {
        let ball_id = obj
            .get("ball_id")
            .and_then(parse_id_string)
            .context("collision object missing `ball_id`")?;
        let type_name = obj
            .get("type_name")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();

        let mut spheres = Vec::new();
        if let Some(arr) = obj.get("spheres").and_then(Value::as_array) {
            for item in arr {
                let s = item.as_array().context("sphere entry is not an array")?;
                if s.len() < 4 {
                    bail!("sphere entry needs 4 numbers [x, y, z, r]");
                }
                spheres.push(Sphere {
                    center: [
                        s[0].as_f64().context("sphere x")?,
                        s[1].as_f64().context("sphere y")?,
                        s[2].as_f64().context("sphere z")?,
                    ],
                    radius: s[3].as_f64().context("sphere radius")?,
                });
            }
        }

        let mut boxes = Vec::new();
        if let Some(arr) = obj.get("boxes").and_then(Value::as_array) {
            for item in arr {
                let b = item.as_array().context("box entry is not an array")?;
                if b.len() < 4 {
                    bail!("box entry needs [center, axis0, axis1, axis2]");
                }
                boxes.push(OrientedBox {
                    center: parse_vec3(&b[0]).context("box center")?,
                    axes: [
                        parse_vec3(&b[1]).context("box axis 0")?,
                        parse_vec3(&b[2]).context("box axis 1")?,
                        parse_vec3(&b[3]).context("box axis 2")?,
                    ],
                });
            }
        }

        let mut faces = Vec::new();
        if let Some(arr) = obj.get("faces").and_then(Value::as_array) {
            for item in arr {
                let pts = item.as_array().context("face entry is not an array")?;
                let mut corners = Vec::with_capacity(pts.len());
                for pt in pts {
                    corners.push(parse_vec3(pt).context("face corner")?);
                }
                if corners.len() >= 3 {
                    faces.push(ConvexFace { corners });
                }
            }
        }

        hulls.push(Hull { ball_id, type_name, spheres, boxes, faces });
    }
    Ok(hulls)
}

/// Parses a `get_collision_shapes` result and translates every primitive into world metres using
/// `ship_world` (from `get_ship_state`).
pub fn parse_collision_shapes_world(value: &Value, ship_world: Vec3) -> Result<Vec<Hull>> {
    let rel = parse_collision_shapes_relative(value)?;
    Ok(rel.into_iter().map(|h| h.translated(ship_world)).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classify_object_name_covers_tactical_classes() {
        assert_eq!(classify_object_name("Luthier", "", false), HullClass::Hostile);
        assert_eq!(classify_object_name("Caird", "", false), HullClass::Hostile);
        assert_eq!(classify_object_name("Assembly", "", true), HullClass::Hostile);
        assert_eq!(classify_object_name("Access Dock", "", false), HullClass::Dock);
        assert_eq!(classify_object_name("Supply Station", "", false), HullClass::Dock);
        assert_eq!(classify_object_name("Slingshot", "", false), HullClass::Dock);
        assert_eq!(classify_object_name("Abandoned Frigate", "", false), HullClass::Wreck);
        assert_eq!(classify_object_name("Abandoned Hauler", "", false), HullClass::Wreck);
        assert_eq!(classify_object_name("Cargo Container", "", false), HullClass::Wreck);
        assert_eq!(classify_object_name("Assembly", "", false), HullClass::Ship);
        assert_eq!(classify_object_name("Bloom", "Asteroid", false), HullClass::Asteroid);
        assert_eq!(classify_object_name("Dungeon Decor", "", false), HullClass::Decor);
        assert_eq!(classify_object_name("Creche 01", "", false), HullClass::Structure);
    }
}

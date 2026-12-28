//! Generic mineral yield tables (embedded from `chemistry.json`, build-stamped) and dynamic
//! recipe-chain expansion against live `list_recipes` responses for starter-ship bootstrapping
//! (`Step::Acquire`).
//!
//! Contains only public game chemistry data; no private pilot, ship, or system data belongs here.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::sync::OnceLock;

const CHEMISTRY_JSON: &str = include_str!("../data/chemistry.json");

#[derive(Debug, Clone, Deserialize)]
struct RawChemistry {
    build: String,
    #[serde(rename = "buildLabel")]
    build_label: String,
    #[serde(default)]
    traits: BTreeMap<String, Vec<String>>,
    #[serde(default)]
    regoliths: Vec<RawRegolith>,
}

#[derive(Debug, Clone, Deserialize)]
struct RawRegolith {
    name: String,
    r: u64,
    #[serde(default)]
    rocks: String,
    #[serde(default)]
    yields: Vec<(String, f64)>,
}

/// Parsed regolith entry from `chemistry.json`.
#[derive(Debug, Clone, PartialEq)]
pub struct RegolithSpec {
    pub name: String,
    pub refine_recipe_id: u64,
    /// Primary asteroid kinds that carry this regolith (e.g. `["Bone", "Soot", "Ember"]`).
    pub asteroids: Vec<String>,
    /// `(material_name, kg_per_unit)` refine yields.
    pub yields: Vec<(String, f64)>,
}

/// Parsed `chemistry.json` dataset.
#[derive(Debug, Clone)]
pub struct ChemistryData {
    pub build: String,
    pub build_label: String,
    pub traits: BTreeMap<String, Vec<String>>,
    pub regoliths: Vec<RegolithSpec>,
}

fn parse_asteroids(rocks: &str) -> Vec<String> {
    let mut out = Vec::new();
    for segment in rocks.split(';') {
        for part in segment.split(',') {
            let clean = part.split('(').next().unwrap_or("").trim();
            if !clean.is_empty()
                && !clean.eq_ignore_ascii_case("none")
                && !out.iter().any(|existing: &String| existing.eq_ignore_ascii_case(clean))
            {
                out.push(clean.to_owned());
            }
        }
    }
    out
}

/// Returns the embedded Cycle 8 chemistry dataset (`crates/ghost-world/data/chemistry.json`).
pub fn chemistry_data() -> &'static ChemistryData {
    static DATA: OnceLock<ChemistryData> = OnceLock::new();
    DATA.get_or_init(|| {
        let raw: RawChemistry = serde_json::from_str(CHEMISTRY_JSON)
            .expect("embedded crates/ghost-world/data/chemistry.json must be valid JSON");
        let regoliths = raw
            .regoliths
            .into_iter()
            .map(|r| RegolithSpec {
                asteroids: parse_asteroids(&r.rocks),
                name: r.name,
                refine_recipe_id: r.r,
                yields: r.yields,
            })
            .collect();
        ChemistryData {
            build: raw.build,
            build_label: raw.build_label,
            traits: raw.traits,
            regoliths,
        }
    })
}

/// Returns the known regolith/ore names that a given asteroid kind (e.g. `"Ingot"`, `"Bone"`,
/// `"Debris"`) yields according to `chemistry.json`. Empty if the kind is not in the table.
pub fn regoliths_for_asteroid(kind: &str) -> Vec<String> {
    let needle = kind.trim().to_ascii_lowercase();
    if needle.is_empty() {
        return Vec::new();
    }
    if needle.contains("debris") {
        return vec!["Debris".to_owned(), "Salvageable Debris".to_owned()];
    }
    let mut out = Vec::new();
    for reg in &chemistry_data().regoliths {
        let matches = reg.asteroids.iter().any(|a| {
            let al = a.to_ascii_lowercase();
            al == needle || needle.contains(&al)
        });
        if matches && !out.iter().any(|existing: &String| existing.eq_ignore_ascii_case(&reg.name)) {
            out.push(reg.name.clone());
        }
    }
    out
}

/// Returns true if `name` is a known mineable regolith in `chemistry.json` or debris (`Debris` /
/// `Salvageable Debris`).
pub fn is_known_regolith(name: &str) -> bool {
    let needle = name.trim();
    if needle.eq_ignore_ascii_case("Debris") || needle.eq_ignore_ascii_case("Salvageable Debris") {
        return true;
    }
    chemistry_data().regoliths.iter().any(|r| r.name.eq_ignore_ascii_case(needle))
}

/// One input slot parsed from a live `list_recipes` response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LiveRecipeInput {
    pub name: String,
    pub per_run: f64,
    /// Qualifying material/item names accepted by this input slot.
    pub accepts: Vec<String>,
}

/// One recipe parsed from a live `list_recipes` response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LiveRecipe {
    pub recipe_id: u64,
    pub output_name: String,
    pub output_qty: f64,
    pub machine: String,
    pub inputs: Vec<LiveRecipeInput>,
}

/// Parses a `list_recipes` JSON response for `machine` into `LiveRecipe` entries, expanding any
/// Digital Chemistry trait names via `chemistry_data().traits`.
pub fn parse_live_recipes(listed: &Value, machine: &str) -> Vec<LiveRecipe> {
    let chem = chemistry_data();
    let mut out = Vec::new();
    for recipe in listed["recipes"].as_array().into_iter().flatten() {
        let Some(recipe_id) = recipe["recipe_id"].as_u64() else { continue };
        let mut outputs: Vec<(String, f64)> = Vec::new();
        if let Some(arr) = recipe["outputs"].as_array() {
            for o in arr {
                if let Some(tn) = o["type_name"].as_str().or_else(|| o["name"].as_str()) {
                    let qty = o["quantity"].as_f64().filter(|v| v.is_finite() && *v > 0.0).unwrap_or(1.0);
                    outputs.push((tn.trim().to_owned(), qty));
                }
            }
        }
        if outputs.is_empty() {
            let output_name = recipe["output_name"]
                .as_str()
                .or_else(|| recipe["name"].as_str())
                .or_else(|| recipe["output"]["type_name"].as_str())
                .unwrap_or("")
                .trim()
                .to_owned();
            if !output_name.is_empty() {
                let output_qty = recipe["output_qty"]
                    .as_f64()
                    .or_else(|| recipe["output_quantity"].as_f64())
                    .or_else(|| recipe["output"]["quantity"].as_f64())
                    .filter(|v| v.is_finite() && *v > 0.0)
                    .unwrap_or(1.0);
                outputs.push((output_name, output_qty));
            }
        }
        if outputs.is_empty() {
            continue;
        }
        let mut inputs = Vec::new();
        for inp in recipe["inputs_per_run"].as_array().into_iter().flatten() {
            let per_run = inp["per_run"]
                .as_f64()
                .or_else(|| inp["quantity"].as_f64())
                .unwrap_or(0.0);
            if !per_run.is_finite() || per_run <= 0.0 {
                continue;
            }
            let name = inp["type_name"]
                .as_str()
                .or_else(|| inp["name"].as_str())
                .unwrap_or("")
                .trim()
                .to_owned();
            let mut accepts: Vec<String> = Vec::new();
            for q in inp["qualifying_types"].as_array().into_iter().flatten() {
                if let Some(s) = q.as_str().or_else(|| q["type_name"].as_str())
                    && !accepts.iter().any(|e| e.eq_ignore_ascii_case(s))
                {
                    accepts.push(s.to_owned());
                }
            }
            for s in inp["stacks"].as_array().into_iter().flatten() {
                if let Some(tn) = s["type_name"].as_str()
                    && !accepts.iter().any(|e| e.eq_ignore_ascii_case(tn))
                {
                    accepts.push(tn.to_owned());
                }
            }
            if accepts.is_empty() && !name.is_empty() {
                if let Some((_, mats)) = chem.traits.iter().find(|(t, _)| t.eq_ignore_ascii_case(&name)) {
                    accepts.extend(mats.iter().cloned());
                } else {
                    accepts.push(name.clone());
                }
            }
            if !accepts.is_empty() {
                inputs.push(LiveRecipeInput { name, per_run, accepts });
            }
        }
        for (output_name, output_qty) in outputs {
            out.push(LiveRecipe {
                recipe_id,
                output_name,
                output_qty,
                machine: machine.to_owned(),
                inputs: inputs.clone(),
            });
        }
    }
    out
}

/// One missing raw material needed to complete a bootstrap craft chain.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MaterialNeed {
    pub material: String,
    pub needed_kg: f64,
    pub held_kg: f64,
    pub missing_kg: f64,
    pub from_rock: bool,
}

/// One craft step in bottom-up execution order.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CraftStepPlan {
    pub recipe_id: u64,
    pub output_name: String,
    pub machine: String,
    pub runs: u32,
}

/// A ranked mineable regolith + asteroid recommendation covering one or more missing materials.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RockRank {
    pub regolith_name: String,
    pub asteroids: Vec<String>,
    pub refine_recipe_id: u64,
    pub covered_materials: Vec<String>,
    pub total_useful_kg_per_unit: f64,
    pub units_needed: f64,
}

/// Complete dynamic plan for acquiring `goal` from the current hold and live `list_recipes`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BootstrapPlan {
    pub goal: String,
    pub target_count: u32,
    pub craft_chain: Vec<CraftStepPlan>,
    pub missing_materials: Vec<MaterialNeed>,
    pub unsolvable_materials: Vec<String>,
    pub recommended_rocks: Vec<RockRank>,
    pub ready_to_craft: bool,
    pub solvable_from_rock: bool,
}

fn held_qty(held: &BTreeMap<String, f64>, name: &str) -> f64 {
    held.iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(name))
        .map_or(0.0, |(_, &v)| v.max(0.0))
}

fn take_from_hold(held: &mut BTreeMap<String, f64>, name: &str, amount: f64) -> f64 {
    let key = held.keys().find(|k| k.eq_ignore_ascii_case(name)).cloned();
    let Some(k) = key else { return 0.0 };
    let avail = held.get(&k).copied().unwrap_or(0.0).max(0.0);
    let used = avail.min(amount.max(0.0));
    held.insert(k, (avail - used).max(0.0));
    used
}

fn is_laser_debris(material: &str) -> bool {
    material.eq_ignore_ascii_case("Salvageable Debris") || material.eq_ignore_ascii_case("Debris")
}

fn is_from_rock(material: &str) -> bool {
    is_laser_debris(material)
        || chemistry_data().regoliths.iter().any(|reg| {
            reg.yields
                .iter()
                .any(|(m, kg)| *kg > 0.0 && m.eq_ignore_ascii_case(material))
        })
}

fn expand_bom(
    name: &str,
    qty_needed: f64,
    recipes: &[LiveRecipe],
    working_hold: &mut BTreeMap<String, f64>,
    craft_chain: &mut Vec<CraftStepPlan>,
    raw_needs: &mut BTreeMap<String, f64>,
    depth: usize,
) {
    if qty_needed <= 0.0 || depth > 8 {
        return;
    }
    let used = take_from_hold(working_hold, name, qty_needed);
    let rem = (qty_needed - used).max(0.0);
    if rem <= 1e-9 {
        return;
    }
    let Some(recipe) = recipes.iter().find(|r| r.output_name.eq_ignore_ascii_case(name)) else {
        *raw_needs.entry(name.to_owned()).or_insert(0.0) += rem;
        return;
    };
    let runs = (rem / recipe.output_qty).ceil().max(1.0) as u32;
    for input in &recipe.inputs {
        let total_in = input.per_run * f64::from(runs);
        // Prefer an accepted material that is already held, else one that comes from rock, else first.
        let chosen = input
            .accepts
            .iter()
            .max_by(|a, b| {
                held_qty(working_hold, a)
                    .total_cmp(&held_qty(working_hold, b))
                    .then_with(|| is_from_rock(a).cmp(&is_from_rock(b)))
            })
            .map(String::as_str)
            .unwrap_or(&input.name);
        expand_bom(chosen, total_in, recipes, working_hold, craft_chain, raw_needs, depth + 1);
    }
    if let Some(existing) = craft_chain.iter_mut().find(|c| c.recipe_id == recipe.recipe_id) {
        existing.runs = existing.runs.saturating_add(runs);
    } else {
        craft_chain.push(CraftStepPlan {
            recipe_id: recipe.recipe_id,
            output_name: recipe.output_name.clone(),
            machine: recipe.machine.clone(),
            runs,
        });
    }
}

/// Ranks mineable regoliths (and their asteroids) from `chemistry.json` plus laser-cuttable
/// `Salvageable Debris` by how much of `needs` each unit yields.
pub fn rank_rocks_for_materials(needs: &[MaterialNeed]) -> Vec<RockRank> {
    let mut ranked = Vec::new();
    for need in needs {
        if need.missing_kg > 0.0 && is_laser_debris(&need.material) {
            ranked.push(RockRank {
                regolith_name: need.material.clone(),
                asteroids: vec!["Debris".to_owned()],
                refine_recipe_id: 158,
                covered_materials: vec![need.material.clone()],
                total_useful_kg_per_unit: 1.0,
                units_needed: need.missing_kg.ceil(),
            });
        }
    }
    for reg in &chemistry_data().regoliths {
        let mut covered = Vec::new();
        let mut total_useful = 0.0_f64;
        let mut max_units = 0.0_f64;
        for need in needs {
            if need.missing_kg <= 0.0 {
                continue;
            }
            if let Some((_, kg)) = reg
                .yields
                .iter()
                .find(|(m, kg)| *kg > 0.0 && m.eq_ignore_ascii_case(&need.material))
            {
                covered.push(need.material.clone());
                total_useful += *kg;
                max_units = max_units.max((need.missing_kg / *kg).ceil());
            }
        }
        if !covered.is_empty() {
            ranked.push(RockRank {
                regolith_name: reg.name.clone(),
                asteroids: reg.asteroids.clone(),
                refine_recipe_id: reg.refine_recipe_id,
                covered_materials: covered,
                total_useful_kg_per_unit: total_useful,
                units_needed: max_units,
            });
        }
    }
    ranked.sort_by(|a, b| {
        b.covered_materials
            .len()
            .cmp(&a.covered_materials.len())
            .then_with(|| b.total_useful_kg_per_unit.total_cmp(&a.total_useful_kg_per_unit))
    });
    ranked
}

/// Expands `item_name` (`count` units) against `recipes` (from live `list_recipes`) and `held`
/// cargo (including refineable regolith/ore already aboard), returning the bottom-up craft chain,
/// missing raw materials, any unsolvable materials (such as Brine), and ranked regolith/asteroid
/// targets.
pub fn plan_item_bom(
    item_name: &str,
    count: u32,
    recipes: &[LiveRecipe],
    held: &BTreeMap<String, f64>,
) -> Option<BootstrapPlan> {
    let recipe = recipes
        .iter()
        .find(|r| r.output_name.eq_ignore_ascii_case(item_name.trim()))?;
    let mut working = held.clone();
    // Credit refined yields of any raw regolith/ore already aboard in the hold.
    for reg in &chemistry_data().regoliths {
        let ore_units = held_qty(held, &reg.name);
        if ore_units > 0.0 {
            for (mat, kg_per_unit) in &reg.yields {
                if *kg_per_unit > 0.0 {
                    *working.entry(mat.clone()).or_insert(0.0) += ore_units * *kg_per_unit;
                }
            }
        }
    }
    let mut craft_chain = Vec::new();
    let mut raw_missing = BTreeMap::new();
    expand_bom(
        &recipe.output_name,
        f64::from(count.max(1)),
        recipes,
        &mut working,
        &mut craft_chain,
        &mut raw_missing,
        0,
    );
    let missing_materials: Vec<MaterialNeed> = raw_missing
        .into_iter()
        .map(|(material, missing_kg)| {
            let h = held_qty(held, &material);
            let from_rock = is_from_rock(&material);
            MaterialNeed { material, needed_kg: h + missing_kg, held_kg: h, missing_kg, from_rock }
        })
        .collect();
    let unsolvable_materials: Vec<String> = missing_materials
        .iter()
        .filter(|m| !m.from_rock)
        .map(|m| m.material.clone())
        .collect();
    let recommended_rocks = rank_rocks_for_materials(&missing_materials);
    let solvable_from_rock = unsolvable_materials.is_empty();
    let ready_to_craft = missing_materials.is_empty();
    Some(BootstrapPlan {
        goal: recipe.output_name.clone(),
        target_count: count.max(1),
        craft_chain,
        missing_materials,
        unsolvable_materials,
        recommended_rocks,
        ready_to_craft,
        solvable_from_rock,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn recorded_list_recipes() -> Value {
        json!({
            "recipes": [
                {
                    "recipe_id": 65,
                    "output_name": "Conductor Winding",
                    "output_qty": 1.0,
                    "inputs_per_run": [
                        {"name": "Electrical Conduction", "per_run": 0.05}
                    ]
                },
                {
                    "recipe_id": 69,
                    "output_name": "Structural Plate",
                    "output_qty": 1.0,
                    "inputs_per_run": [
                        {"name": "Structural", "per_run": 0.1},
                        {"name": "Heat and Wear Resistance", "per_run": 0.05}
                    ]
                },
                {
                    "recipe_id": 70,
                    "output_name": "Sensor Proof Mass",
                    "output_qty": 1.0,
                    "inputs_per_run": [
                        {"name": "Glass Formation", "per_run": 0.04}
                    ]
                },
                {
                    "recipe_id": 197,
                    "output_name": "Logic Die",
                    "output_qty": 1.0,
                    "inputs_per_run": [
                        {"name": "Photoconduction", "per_run": 0.0399},
                        {"name": "Electrical Conduction", "per_run": 0.0021}
                    ]
                },
                {
                    "recipe_id": 198,
                    "output_name": "Control Frame",
                    "output_qty": 3.0,
                    "inputs_per_run": [
                        {"type_name": "Logic Die", "per_run": 1.0},
                        {"name": "Glass Formation", "per_run": 0.0282},
                        {"name": "Electrical Conduction", "per_run": 0.0207}
                    ]
                },
                {
                    "recipe_id": 342,
                    "output_name": "Displacement Shield",
                    "output_qty": 1.0,
                    "inputs_per_run": [
                        {"type_name": "Structural Plate", "per_run": 970.0},
                        {"type_name": "Conductor Winding", "per_run": 40.0},
                        {"type_name": "Control Frame", "per_run": 3.0},
                        {"type_name": "Sensor Proof Mass", "per_run": 16.0},
                        {"type_name": "Brine", "per_run": 5.0}
                    ]
                }
            ]
        })
    }

    #[test]
    fn embedded_chemistry_json_has_inkstone_r12_and_build() {
        let chem = chemistry_data();
        assert_eq!(chem.build, "3876833");
        let inkstone = chem.regoliths.iter().find(|r| r.name == "Inkstone").expect("Inkstone");
        assert_eq!(inkstone.refine_recipe_id, 12);
        assert!(inkstone.asteroids.iter().any(|a| a == "Bone"), "{:?}", inkstone.asteroids);
        assert!(inkstone.yields.iter().any(|(m, kg)| m == "Olivine" && (*kg - 1346.0).abs() < 1.0));
    }

    #[test]
    fn control_frames_are_solvable_from_rock_alone_via_logic_dies_r197_r198() {
        let recipes = parse_live_recipes(&recorded_list_recipes(), "Emergency Printer");
        let plan = plan_item_bom("Control Frame", 3, &recipes, &BTreeMap::new()).expect("Control Frame");
        assert!(plan.solvable_from_rock, "Control Frames must be solvable from rock alone");
        assert!(plan.unsolvable_materials.is_empty());
        let ids: Vec<u64> = plan.craft_chain.iter().map(|c| c.recipe_id).collect();
        assert_eq!(ids, vec![197, 198]);
        assert!(!plan.recommended_rocks.is_empty());
        assert!(
            plan.recommended_rocks
                .iter()
                .any(|r| r.regolith_name == "Inkstone" || r.regolith_name == "Basalt"),
            "expected Inkstone or Basalt in recommendations: {:?}",
            plan.recommended_rocks
        );
    }

    #[test]
    fn displacement_shield_r342_flags_only_brine_as_unsolvable_from_ordinary_rock() {
        let recipes = parse_live_recipes(&recorded_list_recipes(), "Emergency Printer");
        let plan = plan_item_bom("Displacement Shield", 1, &recipes, &BTreeMap::new()).expect("Shield");
        assert!(!plan.solvable_from_rock, "Brine does not come from ordinary rock");
        assert_eq!(plan.unsolvable_materials, vec!["Brine".to_owned()]);
        let brine = plan.missing_materials.iter().find(|m| m.material == "Brine").unwrap();
        assert!((brine.missing_kg - 5.0).abs() < 1e-6);
        assert_eq!(plan.craft_chain.last().unwrap().recipe_id, 342);
    }

    #[test]
    fn processor_r158_salvageable_debris_solves_control_frames_by_laser_without_looting() {
        let processor_recipes = json!({
            "recipes": [{
                "recipe_id": 158,
                "outputs": [
                    {"type_name": "Control Frame", "quantity": 3.0},
                    {"type_name": "Organics", "quantity": 1089.0},
                    {"type_name": "Silica", "quantity": 831.0},
                    {"type_name": "Nickel-iron", "quantity": 604.0},
                    {"type_name": "Copper", "quantity": 392.0}
                ],
                "inputs_per_run": [
                    {"type_name": "Salvageable Debris", "per_run": 10.0}
                ]
            }]
        });
        let recipes = parse_live_recipes(&processor_recipes, "Emergency Processor");
        let plan = plan_item_bom("Control Frame", 3, &recipes, &BTreeMap::new()).expect("Control Frame via r158");
        assert!(plan.solvable_from_rock, "Salvageable Debris is cut with laser, no loot right needed");
        assert!(plan.unsolvable_materials.is_empty());
        assert_eq!(plan.craft_chain[0].recipe_id, 158);
        assert!(plan.recommended_rocks.iter().any(|r| r.regolith_name == "Salvageable Debris"));
    }
}

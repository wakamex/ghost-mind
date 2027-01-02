//! Test double for objects to dock with, around the flying ship of `LeapGame`.
//!
//! `dock` starts at most 250 m away. The way in takes 17 s, and 4 s later the ship is docked. When its
//! ports do not close, the way in ends as blocked after 22 s, the magnet goes on pulling, and the ship
//! stays in docking mode, in which it must not be flown. The status keeps the last way in for good. The
//! game tells of a docking, except with an Assembly, and the ship is free 0.6 s after it undocks.
//!
//! A large structure, a rock field and a small object stand around the ship. The game gives one piece of
//! geometry every 2 s, and none to a docked ship.
//!
//! With an [`Outfit`] the ship can be fitted out. A merge answers at once, and 33 s later the ship is free
//! and has the new modules and cargo, which work after 72 s. A module that is fitted shows 0.7 to 2 s later,
//! under a new id when it came from a stack, and one that is taken off still shows for 5 s. Decks hide
//! what is farther away than 3 km, and a marker goes out 7 s after the ship has come to it. Nothing may draw
//! more than the generator gives, and a capacitor that charges takes all that the modules leave.

use crate::leap_game::LeapGame;
use anyhow::{Result, anyhow, bail, ensure};
use ghost_world::shapes::{Vec3, norm, sub};
use gmind_client::{GameError, GhostClient, Kept, KeptGuard};
use serde_json::{Value, json};
use std::cell::{Cell, RefCell};
use std::collections::HashSet;
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::time::Instant;

const DOCK_REACH_M: f64 = 250.0;
/// A docking that begins farther away breaks off.
const CLOSES_FROM_M: f64 = 120.0;
const CAPTURED_S: f64 = 17.0;
const DOCKED_S: f64 = 21.0;
const BLOCKED_S: f64 = 22.0;
/// Time after a docking at which the hold of the port can be read.
const HOLD_S: f64 = 3.0;
const FREE_S: f64 = 0.6;
const GEOMETRY_S: f64 = 2.0;
const CARGO_S: f64 = 3.0;

pub struct Dock {
    pub id: &'static str,
    pub place: Vec3,
    /// The lane of its ports, and how many are ready on the ship's side and on this one.
    pub lane: &'static str,
    pub ready: [u64; 2],
    /// Whether a pair of ports closes. `None` is the choice of the game.
    pub closes: fn(Option<[u64; 2]>) -> bool,
    /// Types of what is in its hold.
    pub hold: Vec<&'static str>,
}

const SEEN_M: f64 = 3_000.0;
const MERGED_S: f64 = 33.0;
const POWERED_S: f64 = 72.0;
const MARKER_S: f64 = 7.0;

/// An Assembly to merge with, or a container.
pub struct Find {
    pub id: &'static str,
    pub owner: &'static str,
    pub place: Vec3,
    /// What comes into the hold with it, and how many.
    pub cargo: Vec<(&'static str, u64)>,
    /// What comes with it on the outside of the ship, and on which side.
    pub outside: Vec<(&'static str, &'static str)>,
}

/// What a module of this type draws, in MW.
fn draw_mw(kind: &str) -> f64 {
    match kind {
        "Fuel Bay" | "Capacitor" => 0.0,
        "Extractor" => 0.35,
        "Railgun" => 2.61,
        _ => 0.01,
    }
}

struct Module {
    id: u64,
    kind: &'static str,
    side: &'static str,
    /// Times from when on it shows and works, and from when on it does not show any more.
    shows_s: f64,
    works_s: f64,
    gone_s: f64,
    section: u64,
}

/// A Section of the ship. A child comes after its parent, and has the connector 1 towards it, while the parent has
/// the child's id as its connector.
#[derive(Clone)]
struct Section {
    id: u64,
    parent: Option<u64>,
    shows_s: f64,
}

/// The Sections as `list_sections` tells of them at `now_s`.
fn list(sections: &[Section], now_s: f64) -> Value {
    let shown: Vec<&Section> = sections.iter().filter(|section| section.shows_s <= now_s).collect();
    let sections = shown.iter().map(|section| {
        let up = section.parent.map(|parent| json!({"connector": 1, "section_id": parent}));
        let children = shown.iter().filter(|child| child.parent == Some(section.id));
        let down = children.map(|child| json!({"connector": child.id, "section_id": child.id}));
        let joints: Vec<Value> = up.into_iter().chain(down).collect();
        json!({"section_id": section.id, "root": section.parent.is_none(), "joints": joints})
    });
    json!({"sections": sections.collect::<Vec<_>>()})
}

/// What there is to fit the ship with, and how far that has come.
pub struct Outfit {
    pub finds: Vec<Find>,
    /// The side on which boosters push the right way.
    pub aft: &'static str,
    /// What the tutorial marks, in order: Fueling Docks by the ids of docks, and beacons by their places.
    pub fuel_docks: Vec<&'static str>,
    /// Whether every Fueling Dock takes the ship into its berth and gives it no fuel.
    pub gives_no_fuel: bool,
    /// Optional per-call Fuel Bay fill step (kg) for `refuel_at_dock` (simulates a multi-bay tank
    /// where each call fills one bay up to `fuel_capacity_kg`).
    pub fuel_bay_kg: Option<f64>,
    /// Optional tank capacity (kg) returned by `get_vitals` and `refuel_at_dock` (defaults to 1498 kg).
    pub fuel_capacity_kg: Option<f64>,
    /// Whether no module fits into the hold any more.
    pub hold_is_full: bool,
    /// Whether the server refuses an install inside the ship, by how many were ordered before it.
    pub refuses_install: fn(usize) -> bool,
    pub beacons: Vec<Vec3>,
    pub merged: Vec<&'static str>,
    /// By the id of an Assembly, how many Sections it is. They join the ship in a row, and what it has outside is
    /// spread over them.
    pub pieces: std::collections::HashMap<&'static str, u64>,
    sections: Vec<Section>,
    /// Whether the server refuses a detach after the game has answered it, so that nothing leaves.
    pub detach_fails: bool,
    /// Set when what a merge brings stays offline without a reason until it is switched on: for how many seconds after a
    /// module shows the server refuses that.
    pub merged_stays_off: Option<f64>,
    /// Own module IDs that were online before a merge and are knocked offline (without a reason)
    /// when `merge_section` runs.
    pub merge_turns_off_own: Vec<u64>,
    /// For how many seconds after the merged modules show the server refuses to take a module off.
    pub merge_syncs_s: f64,
    pub looted: Vec<&'static str>,
    /// Side of each booster that was put on, in order.
    pub sides_tried: Vec<String>,
    /// Places of the boxes of the hull.
    pub hull: Vec<Vec3>,
    /// The words in which the game refuses to merge the ship with an Assembly.
    pub refusal: Option<&'static str>,
    /// Optional per-assembly merge refusal overrides keyed by assembly id.
    pub refusal_by_id: std::collections::HashMap<&'static str, &'static str>,
    /// After how many merges the ship's own Sections block all its connectors.
    pub walled_in_after: Option<usize>,
    /// Maximum exterior modules allowed on the ship (Cycle 8 default is 15).
    pub exterior_limit: usize,
    /// What the generator gives at a time, in MW. Nothing means that the ship's power is off.
    pub generator: fn(f64) -> f64,
    /// How many installs inside the ship were ordered.
    installs: usize,
    merged_at_s: f64,
    modules: Vec<Module>,
    hold: Vec<(u64, &'static str, u64, f64)>,
    last_id: u64,
    /// When the ship came to the beacon that is marked.
    at_beacon_s: Option<f64>,
}

impl Outfit {
    pub fn new(finds: Vec<Find>) -> Self {
        let mut outfit = Self {
            finds,
            aft: "y-",
            fuel_docks: Vec::new(),
            gives_no_fuel: false,
            fuel_bay_kg: None,
            fuel_capacity_kg: None,
            hold_is_full: false,
            refuses_install: |_| false,
            beacons: Vec::new(),
            merged: Vec::new(),
            pieces: std::collections::HashMap::new(),
            sections: vec![
                Section { id: 7, parent: None, shows_s: 0.0 },
                Section { id: 8, parent: Some(7), shows_s: 0.0 },
            ],
            detach_fails: false,
            merged_stays_off: None,
            merge_turns_off_own: Vec::new(),
            merge_syncs_s: 0.0,
            merged_at_s: f64::NEG_INFINITY,
            looted: Vec::new(),
            sides_tried: Vec::new(),
            hull: Vec::new(),
            refusal: None,
            refusal_by_id: std::collections::HashMap::new(),
            walled_in_after: None,
            exterior_limit: 15,
            generator: |_| 1.85,
            installs: 0,
            modules: Vec::new(),
            hold: Vec::new(),
            last_id: 1_000,
            at_beacon_s: None,
        };
        outfit.fit("Fuel Bay", "", 0.0, 0.0);
        outfit
    }

    /// Puts a module on the ship and returns its id.
    pub fn fit(&mut self, kind: &'static str, side: &'static str, shows_s: f64, works_s: f64) -> u64 {
        self.last_id += 1;
        let id = self.last_id;
        self.modules.push(Module { id, kind, side, shows_s, works_s, gone_s: f64::INFINITY, section: 7 });
        id
    }

    /// Puts a module that works inside this Section.
    pub fn fit_into(&mut self, section: u64, kind: &'static str) {
        self.fit(kind, "", 0.0, 0.0);
        self.modules.last_mut().unwrap().section = section;
    }

    /// The ids of the ship's Sections.
    pub fn section_ids(&self) -> Vec<u64> {
        self.sections.iter().map(|section| section.id).collect()
    }

    /// The ids of the modules of this type that are on the ship.
    pub fn fitted(&self, kind: &str, now_s: f64) -> Vec<u64> {
        let on = self.modules.iter().filter(|m| m.kind == kind && m.gone_s > now_s);
        on.map(|m| m.id).collect()
    }

    fn listed_sections(&self, now_s: f64) -> Value {
        list(&self.sections, now_s)
    }

    /// Cuts the joint at this connector, which takes the side away from the root off the ship.
    fn detach(&mut self, args: &Value, now_s: f64) -> Result<Value> {
        let (id, connector) = (args["section_id"].as_u64(), args["connector_id"].as_u64());
        let at = self.sections.iter().find(|section| Some(section.id) == id);
        let at = at.ok_or_else(|| refused("unknown_joint"))?;
        let child = if connector == Some(1) && at.parent.is_some() {
            at.id
        } else {
            let child = self.sections.iter().find(|child| Some(child.id) == connector && child.parent == id);
            child.ok_or_else(|| refused("unknown_joint"))?.id
        };
        let mut leaving = vec![child];
        for section in &self.sections {
            if section.parent.is_some_and(|parent| leaving.contains(&parent)) {
                leaving.push(section.id);
            }
        }
        if args["confirm"] == true {
            if self.detach_fails {
                return Ok(json!({"issued": true}));
            }
            self.sections.retain(|section| !leaving.contains(&section.id));
            for module in self.modules.iter_mut().filter(|m| leaving.contains(&m.section)) {
                module.gone_s = module.gone_s.min(now_s);
            }
            return Ok(json!({"issued": true}));
        }
        let on = self.modules.iter().filter(|m| m.shows_s <= now_s && now_s < m.gone_s && leaving.contains(&m.section));
        let modules: Vec<Value> = on.map(|m| json!({"module_id": m.id, "type_name": m.kind})).collect();
        let leaving: Vec<Value> = leaving.iter().map(|id| json!({"section_id": id})).collect();
        Ok(json!({"sections_leaving": leaving, "modules_leaving": modules, "groups_lost": [], "links_cut": []}))
    }

    /// Puts things into the hold, where they show from a time on.
    pub fn stow(&mut self, kind: &'static str, count: u64, shows_s: f64) {
        self.last_id += 1;
        self.hold.push((self.last_id, kind, count, shows_s));
    }

    /// Types and sides of what is on the ship and works.
    pub fn working(&self, now_s: f64) -> Vec<(&'static str, &'static str)> {
        let on = self.modules.iter().filter(|m| self.works(m, now_s) && m.gone_s > now_s);
        on.map(|m| (m.kind, m.side)).collect()
    }

    fn works(&self, module: &Module, now_s: f64) -> bool {
        let is_booster = matches!(module.kind, "Leap Booster" | "Leap Twin Booster");
        module.works_s <= now_s && (!is_booster || module.side == self.aft)
    }

    fn exterior_count(&self, now_s: f64) -> usize {
        self.modules
            .iter()
            .filter(|m| m.shows_s <= now_s && now_s < m.gone_s && !m.side.is_empty())
            .count()
    }

    fn listed(&self, now_s: f64) -> Value {
        let shown = self.modules.iter().filter(|m| m.shows_s <= now_s && now_s < m.gone_s);
        let exterior_count = self.exterior_count(now_s);
        let modules = shown.map(|m| {
            let is_booster = matches!(m.kind, "Leap Booster" | "Leap Twin Booster");
            let misaligned = is_booster && m.side != self.aft && m.works_s <= now_s;
            let side_kind = if m.side.is_empty() { "interior" } else { "exterior" };
            json!({
                "module_id": m.id, "type_name": m.kind, "name": m.kind, "side": side_kind,
                "online": self.works(m, now_s),
                "offline_reason": misaligned.then_some("Held back: must face backward"), "power_draw": draw_mw(m.kind),
                "placement": {"section_id": m.section, "level": 3, "x": m.id % 50, "y": 0, "facing": m.side}
            })
        });
        json!({
            "ship_powered": true,
            "exterior_count": exterior_count,
            "exterior_ceiling": self.exterior_limit,
            "modules": modules.collect::<Vec<_>>()
        })
    }

    /// Takes one thing out of the hold, and tells its type and whether there were more on its stack.
    fn take_out(&mut self, id: &Value) -> Result<(&'static str, bool)> {
        let stack = self.hold.iter_mut().find(|stack| *id == json!(stack.0));
        let stack = stack.ok_or_else(|| refused("unknown_item"))?;
        stack.2 -= 1;
        let taken = (stack.1, stack.2 > 0);
        self.hold.retain(|stack| stack.2 > 0);
        Ok(taken)
    }

    fn bring(&mut self, find: usize, now_s: f64) -> Find {
        let find = self.finds.remove(find);
        for (kind, count) in &find.cargo {
            self.stow(kind, *count, now_s);
        }
        find
    }

    fn reply(
        &mut self,
        command: &str,
        args: &Value,
        ship: &mut LeapGame,
        docked: &mut Option<(usize, f64)>,
        docks: &[Dock],
    ) -> Option<Result<Value>> {
        let now_s = ship.time_s;
        let away_m = |place: Vec3| norm(sub(place, ship.position));
        if self.at_beacon_s.take_if(|since_s| now_s >= *since_s + MARKER_S).is_some() {
            self.beacons.remove(0);
        }
        if self.beacons.first().is_some_and(|place| away_m(*place) < 150.0) {
            self.at_beacon_s.get_or_insert(now_s);
        }
        let dock = docked.map(|(dock, _)| docks[dock].id);
        let find = |id: &Value| self.finds.iter().position(|find| *id == find.id);
        Some(Ok(match command {
            "list_modules" | "list_abilities" => self.listed(now_s),
            "list_sections" => self.listed_sections(now_s),
            "detach_section" => return Some(self.detach(args, now_s)),
            "list_cargo" => {
                let items = self.hold.iter().filter(|stack| stack.3 <= now_s);
                let items = items.map(|(id, kind, count, _)| {
                    json!({"item_id": id, "type_name": kind, "quantity": count})
                });
                json!({"items": items.collect::<Vec<_>>()})
            }
            "show_info" => {
                let held = self.hold.iter().map(|stack| (stack.0, stack.1));
                let mut all = held.chain(self.modules.iter().map(|module| (module.id, module.kind)));
                let (id, kind) = all.find(|thing| args["item_id"] == json!(thing.0)).expect("an item or a module");
                let row = |name: &str, value: String| json!({"name": name, "value": value});
                let mut rows = vec![row("Mass", "9,603 kg".into())];
                if draw_mw(kind) > 0.0 {
                    rows.push(row("Powergrid Usage", format!("{} MW", draw_mw(kind))));
                }
                json!({"title": kind, "item_id": id, "attributes": rows})
            }
            "list_nearby" => {
                // (a detach looks for the new ship, far and wide)
                let far = args["distance"] == 50_000.0;
                assert!(far || args["skip_category_ids"] == json!([2]), "the decks would fill the list");
                let finds = self.finds.iter().map(|find| {
                    let kind = if find.outside.is_empty() { "Cargo Container" } else { "Assembly" };
                    (find.id, kind, find.owner, find.place)
                });
                let fuel = docks.iter().filter(|dock| self.fuel_docks.contains(&dock.id));
                let fuel = fuel.map(|dock| (dock.id, "Fueling Dock", "Unknown", dock.place));
                let seen = finds.chain(fuel).filter(|thing| away_m(thing.3) <= SEEN_M);
                let seen = seen.map(|(id, kind, owner, place)| {
                    json!({"ball_id": id, "type_name": kind, "owner_name": owner, "distance": away_m(place)})
                });
                json!({"objects": seen.collect::<Vec<_>>()})
            }
            "loot" => {
                let find = find(&args["ball_id"]).expect("a container to loot");
                if away_m(self.finds[find].place) > 2_500.0 {
                    return Some(Err(refused("too_far")));
                }
                let looted = self.bring(find, now_s + 2.0);
                self.looted.push(looted.id);
                let contents = looted.cargo.iter().map(|(kind, count)| json!({"type_name": kind, "quantity": count}));
                json!({"contents": contents.collect::<Vec<_>>(), "taken": [], "cargo_full": false, "pending": true})
            }
            "get_merge_preview" => match find(&json!(dock)) {
                Some(found) => {
                    let modules = self.modules.len() + self.finds[found].outside.len() + 1;
                    let ext_now = self.exterior_count(now_s);
                    let ext_after = ext_now + self.finds[found].outside.len() + 1;
                    let explicit_refusal = self
                        .refusal_by_id
                        .get(self.finds[found].id)
                        .copied()
                        .or(self.refusal);
                    if let Some(refusal) = explicit_refusal {
                        json!({
                            "mergeable": false,
                            "refusal_text": refusal,
                            "section_count": 3,
                            "module_count": modules,
                            "exterior_modules": {"now": ext_now, "after": ext_after, "limit": self.exterior_limit}
                        })
                    } else if ext_after > self.exterior_limit {
                        json!({
                            "mergeable": false,
                            "refusal_code": "CreationError_MergeExteriorCeiling",
                            "refusal_text": format!("{ext_after} exterior Modules, limit {}", self.exterior_limit),
                            "section_count": 3,
                            "module_count": modules,
                            "exterior_modules": {"now": ext_now, "after": ext_after, "limit": self.exterior_limit}
                        })
                    } else {
                        json!({
                            "mergeable": true,
                            "refusal_text": Value::Null,
                            "section_count": 3,
                            "module_count": modules,
                            "exterior_modules": {"now": ext_now, "after": ext_after, "limit": self.exterior_limit}
                        })
                    }
                }
                None => return Some(Err(refused("not_docked"))),
            },
            "merge_section" => {
                let merged = self.bring(find(&json!(dock)).expect("docked with it"), now_s + MERGED_S);
                self.merged.push(merged.id);
                self.merged_at_s = now_s + MERGED_S;
                for m in &mut self.modules {
                    if self.merge_turns_off_own.contains(&m.id) {
                        m.works_s = f64::INFINITY;
                    }
                }
                let works_s = if self.merged_stays_off.is_some() { f64::INFINITY } else { now_s + POWERED_S };
                let count = self.pieces.get(merged.id).copied().unwrap_or(0);
                for n in 0..count {
                    let parent = if n == 0 { 7 } else { 100 + n };
                    self.sections.push(Section { id: 101 + n, parent: Some(parent), shows_s: now_s + MERGED_S });
                }
                for (n, (kind, side)) in (0..).zip(&merged.outside) {
                    self.fit(kind, side, now_s + MERGED_S, works_s);
                    if count > 0 {
                        self.modules.last_mut().unwrap().section = 101 + n % count;
                    }
                }
                // One that stays off for good, and the game gives no reason.
                if count == 0 {
                    self.fit("Spare Gun", "up", now_s + MERGED_S, f64::INFINITY);
                }
                *docked = None;
                let fitted = self.modules.iter().filter(|m| m.gone_s > now_s).count();
                json!({"merged": merged.id, "modules": fitted, "sections": 3})
            }
            "list_fit_spots" => {
                json!({"spots": [{"section_id": 7, "level": 2, "rotation": 90, "x": 0, "y": -2}]})
            }
            "install_module" if (self.refuses_install)(self.installs) => {
                self.installs += 1;
                return Some(Err(refused("The server did not take the change")));
            }
            "install_module" => match self.take_out(&args["item_id"]) {
                Ok((kind, _)) => {
                    self.installs += 1;
                    self.fit(kind, "", now_s + 0.7, now_s + 0.7);
                    json!({"fitted": true})
                }
                Err(err) => return Some(Err(err)),
            },
            "list_exterior_spots" => {
                // 60 to a page. The third page has the first ones on the sides y- and x+.
                let first = args["offset"].as_u64().unwrap();
                let side = |n: u64| match n {
                    0..120 => ["up", "down", "x-"][n as usize % 3],
                    _ => ["y-", "x+"][n as usize % 2],
                };
                let spots = (first..(first + 60).min(150)).map(|n| json!({
                    "section_id": 7, "level": 3, "x": n, "y": 1, "quarter_turns": 0, "facing": side(n)
                }));
                json!({"count": 150, "spots": spots.collect::<Vec<_>>()})
            }
            "install_exterior_module" => match self.take_out(&args["item_id"]) {
                Ok((kind, more)) => {
                    let sides = ["up", "down", "x-", "x+", "y-", "y+"];
                    let side = sides.into_iter().find(|side| args["facing"] == *side).unwrap();
                    self.sides_tried.push(side.into());
                    let id = self.fit(kind, side, now_s + 2.0, now_s + 3.0);
                    if !more {
                        self.modules.last_mut().unwrap().id = args["item_id"].as_u64().unwrap();
                    }
                    json!({"fitted": false, "message": "Sent, but the module is not fitted yet", "id": id})
                }
                Err(err) => return Some(Err(err)),
            },
            "uninstall_module" if self.hold_is_full => return Some(Err(refused("NotEnoughCargoSpace"))),
            "uninstall_module" if now_s < self.merged_at_s + self.merge_syncs_s => {
                return Some(Err(refused(
                    "Still syncing the last split or merge. Your edits are kept and save by themselves when it is done.",
                )));
            }
            "uninstall_module" => {
                let mut modules = self.modules.iter_mut();
                let module = modules.find(|m| args["module_id"] == json!(m.id) && m.gone_s > now_s);
                let module = module.expect("a module to take off");
                module.gone_s = now_s + 5.0;
                let (id, kind) = (module.id, module.kind);
                self.hold.push((id, kind, 1, now_s + 1.0));
                json!({"fitted": true, "message": "Sent, but the module is still fitted"})
            }
            "set_module_online" => {
                let id = &args["module_id"];
                let online = args["online"].as_bool().unwrap_or(true);
                match self.modules.iter().position(|m| *id == json!(m.id)) {
                    Some(at) if !online => {
                        self.modules[at].works_s = f64::INFINITY;
                        json!({"changed": true, "online": false})
                    }
                    Some(at) if self.works(&self.modules[at], now_s) => json!({"changed": false}),
                    Some(at)
                        if self.modules[at].works_s.is_infinite()
                            && now_s >= self.modules[at].shows_s + self.merged_stays_off.unwrap_or_default() =>
                    {
                        self.modules[at].works_s = now_s + 1.0;
                        json!({"changed": false, "issued": true, "pending": true})
                    }
                    _ => return Some(Err(refused("The game refused it"))),
                }
            }
            "list_markers" => {
                let marker = |id: String, kind: &str| json!({"ball_id": id, "type_name": kind});
                let mut markers = Vec::new();
                if ship.fuel_kg < 900.0 && !self.merged.is_empty() {
                    markers.extend(self.fuel_docks.iter().map(|id| marker((*id).into(), "Fueling Dock")));
                }
                if !self.beacons.is_empty() {
                    let id = format!("beacon-{}", self.beacons.len());
                    markers.push(marker(id, "Invisible Locator Beacon"));
                }
                json!({"markers": markers})
            }
            "refuel_at_dock" if dock.is_some() && self.gives_no_fuel => return Some(Err(refused("CustomNotify"))),
            "refuel_at_dock" if dock.is_some_and(|id| self.fuel_docks.contains(&id)) => {
                let cap = self.fuel_capacity_kg.unwrap_or(1_498.0);
                if let Some(step) = self.fuel_bay_kg {
                    ship.fuel_kg = (ship.fuel_kg + step).min(cap);
                } else {
                    ship.fuel_kg = 982.0;
                }
                json!({"fuel": ship.fuel_kg, "fuel_capacity": cap})
            }
            "refuel_at_dock" => return Some(Err(refused("not_docked"))),
            _ => return None,
        }))
    }
}

/// Per-pair refusal hook for `CrecheGame::dock_refusal`.
pub type DockRefusalFn = fn(Option<[u64; 2]>) -> Option<&'static str>;

pub struct CrecheGame {
    pub ship: LeapGame,
    pub docks: Vec<Dock>,
    /// Pairs of ports asked for, in order, each with the time.
    pub asked: Vec<(f64, Option<[u64; 2]>)>,
    pub taken: Vec<&'static str>,
    /// How many of the next flights end 300 m early.
    pub short_flights: usize,
    /// How many of the next dockings the magnet lets go of again, so that the ship drifts off.
    pub lets_go: usize,
    /// How many of the next dockings press the hulls together: the ship ends 5 m off, the way in has ended, no magnet
    /// pulls, and the gap stays.
    pub hangs: usize,
    /// Whether the ship hangs like that on this way in.
    hung: bool,
    /// Whether a flight that is still on when the ship begins to dock cancels the docking as it ends.
    pub flight_cancels_docking: bool,
    /// How long the magnet still pulls after the way in counts as captured.
    pub pulls_s: f64,
    /// Whether the game calls a flight to a port over as soon as that is in reach.
    pub stops_in_reach: bool,
    /// Whether `list_dock_ports` also lists a free `"dock"` (Docking Module) lane, and an unnamed
    /// `dock` order picks that Docking Module port.
    pub extra_dock_lane: bool,
    /// Optional per-pair refusal returned by `dock` before starting the approach.
    pub dock_refusal: Option<DockRefusalFn>,
    /// Optional numeric section_id used for `target_ports` in `list_dock_ports` (defaults to `dock.id`).
    pub target_section_id: Option<u64>,
    /// Optional custom `ship_ports` list returned by `list_dock_ports` (e.g. with `position` and
    /// `facing` for testing overhang-based port selection).
    pub ship_ports: Option<Vec<Value>>,
    /// Whether the large structure stands around the ship, and its type.
    pub inside: bool,
    pub hull_type: &'static str,
    pub outfit: Option<Outfit>,
    /// How long the game takes to list the ship's Sections, in seconds. When it takes any time, the game also takes
    /// further connections, on which it lists them and does nothing else.
    pub sections_take_s: f64,
    /// The same for its modules.
    pub modules_take_s: f64,
    /// How often the Sections were asked for on a further connection.
    pub sections_asked: Rc<Cell<usize>>,
    /// The Sections, for those connections.
    sections: Rc<RefCell<Vec<Section>>>,
    /// When the game last gave geometry.
    geometry_s: f64,
    /// The dock the ship flies in to, since when, and whether it will get there.
    way_in: Option<(usize, f64, bool)>,
    docked: Option<(usize, f64)>,
    /// Whether the magnet lets go of the ship on this way in.
    slips: bool,
    /// Optional velocity imparted once when the magnet loses the ship (simulating a moving run-in).
    pub slips_velocity: Option<Vec3>,
    slip_moved: bool,
    /// Whether a flight is on.
    flies: bool,
    /// How the last way in ended.
    ended: Value,
    undocked_s: f64,
}

fn refused(message: &str) -> anyhow::Error {
    anyhow!(GameError::new(-32000, "game_error", message))
}

impl CrecheGame {
    pub fn new(mut ship: LeapGame, docks: Vec<Dock>) -> Self {
        ship.others.extend(docks.iter().map(|dock| (dock.id, dock.place, 0.0)));
        for command in [
            "list_dock_ports", "dock", "cancel_docking", "undock", "list_dock_hold", "take_from_dock",
            "list_collision_objects", "get_collision_shapes", "look_around",
        ] {
            ship.mock.set_default(command, Value::Null);
        }
        Self {
            ship,
            docks,
            asked: Vec::new(),
            taken: Vec::new(),
            short_flights: 0,
            lets_go: 0,
            hangs: 0,
            hung: false,
            flight_cancels_docking: false,
            pulls_s: 0.0,
            stops_in_reach: false,
            extra_dock_lane: false,
            dock_refusal: None,
            target_section_id: None,
            ship_ports: None,
            inside: true,
            hull_type: "Old Hull",
            outfit: None,
            sections_take_s: 0.0,
            sections_asked: Rc::default(),
            sections: Rc::default(),
            modules_take_s: 0.0,
            geometry_s: f64::NEG_INFINITY,
            way_in: None,
            docked: None,
            slips: false,
            slips_velocity: None,
            slip_moved: false,
            flies: false,
            ended: Value::Null,
            undocked_s: f64::NEG_INFINITY,
        }
    }

    /// The ship with what there is to fit it with.
    pub fn with_outfit(mut self, outfit: Outfit) -> Self {
        for command in [
            "set_ship_power", "merge_section", "get_merge_preview", "list_markers", "list_fit_spots",
            "install_module", "list_exterior_spots", "install_exterior_module", "uninstall_module",
            "set_module_online", "refuel_at_dock", "show_info", "list_sections", "detach_section",
        ] {
            self.ship.mock.set_default(command, Value::Null);
        }
        self.outfit = Some(outfit);
        self
    }

    pub fn is_docked(&self) -> bool {
        self.docked.is_some()
    }

    /// Places the ship directly docked at `dock` (or undocked when `None`) without emitting
    /// `dock_changed`, matching silent connector dockings at an Assembly.
    pub fn set_docked(&mut self, dock: Option<usize>) {
        self.way_in = None;
        self.docked = dock.map(|d| (d, self.ship.time_s));
    }

    /// How much longer than other reads the game takes for this one.
    fn slow_s(&self, command: &str) -> f64 {
        match command {
            "list_sections" => self.sections_take_s,
            "list_modules" => self.modules_take_s,
            _ => 0.0,
        }
    }

    /// Adds to a reading of the ship what only its outfit tells.
    fn complete(&self, command: &str, reading: &mut Value) {
        if command == "get_vitals" {
            if let Some((idx, _)) = self.docked {
                reading["docked_point_id"] = json!(self.docks[idx].id);
            }
            if let Some(outfit) = &self.outfit {
                let output_mw = json!((outfit.generator)(self.ship.time_s));
                reading["fuel_capacity"] = json!(outfit.fuel_capacity_kg.unwrap_or(1_498.0));
                (reading["power_load"], reading["power_output"]) = (output_mw.clone(), output_mw);
            }
        }
    }

    /// Lets a docking that is due happen, and looks whether the main breaker holds.
    fn settle(&mut self) {
        if let Some(outfit) = &self.outfit {
            self.sections.borrow_mut().clone_from(&outfit.sections);
            let (now_s, works) = (self.ship.time_s, outfit.working(self.ship.time_s));
            let (draws, gives) = (works.iter().map(|m| draw_mw(m.0)).sum::<f64>(), (outfit.generator)(now_s));
            assert!(gives <= 0.0 || draws <= gives, "the main breaker tripped: {draws} of {gives} MW at {now_s} s");
        }
        if let Some((_, since, _)) = self.way_in
            && self.slips
            && !self.slip_moved
            && self.ship.time_s >= since + CAPTURED_S
        {
            self.slip_moved = true;
            if let Some(vel) = self.slips_velocity {
                self.ship.velocity = vel;
            }
        }
        if let Some((dock, _, _)) =
            self.way_in.take_if(|(_, since, closes)| *closes && self.ship.time_s >= *since + DOCKED_S)
        {
            self.docked = Some((dock, self.ship.time_s));
            self.ended = json!({"ended": true, "gap": 27.5, "state": "captured", "tilt_degrees": 0.0});
        }
    }

    /// The dock with this id, when it is near enough.
    fn within_reach(&self, args: &Value) -> Result<usize> {
        let dock = self.docks.iter().position(|dock| args["ball_id"] == dock.id).unwrap();
        let distance = norm(sub(self.docks[dock].place, self.ship.position));
        if distance > DOCK_REACH_M {
            return Err(refused("Get within 250 m of it first (fly_to)"));
        }
        Ok(dock)
    }

    fn status(&self) -> Value {
        let hangs = json!({"ended": true, "gap": 41.4, "state": "blocked", "tilt_degrees": 2.0});
        let (approach, magnet) = match self.way_in {
            None => (self.ended.clone(), Value::Null),
            Some(_) if self.hung => (json!({"ended": true, "gap": 5.0, "state": "captured"}), Value::Null),
            Some((_, since, closes)) => match self.ship.time_s - since {
                s if closes && s >= CAPTURED_S => {
                    let magnet = if s < CAPTURED_S + self.pulls_s { "pulling" } else { "captured" };
                    (json!({"ended": true, "gap": 27.5, "state": "captured"}), json!(magnet))
                }
                s if self.slips && s >= CAPTURED_S => {
                    (json!({"ended": true, "gap": 27.5, "state": "captured"}), Value::Null)
                }
                s if !closes && s >= BLOCKED_S => (hangs, json!("pulling")),
                _ => (json!({"ended": false, "gap": 50.0, "state": "approaching"}), Value::Null),
            },
        };
        json!({
            "approach": approach, "docked": self.is_docked(), "docking_mode": self.way_in.is_some(),
            "magnet": magnet, "gap": self.way_in.map(|_| if self.hung { 5.0 } else { 60.0 })
        })
    }

    /// Gives a piece of geometry, when the ship is free and the last one is long enough ago.
    fn geometry(&mut self, piece: Value) -> Result<Value> {
        if self.is_docked() {
            return Err(refused("The ship is docked: undock first (undock)"));
        }
        let wait_s = self.geometry_s + GEOMETRY_S - self.ship.time_s;
        if wait_s > 0.0 {
            return Err(refused(&format!("One read every 2.0 s: wait {wait_s:.1} s")));
        }
        self.geometry_s = self.ship.time_s;
        Ok(piece)
    }

    fn reply(&mut self, command: &str, args: &Value) -> Option<Result<Value>> {
        let now_s = self.ship.time_s;
        if let Some(outfit) = &mut self.outfit
            && let Some(reply) = outfit.reply(command, args, &mut self.ship, &mut self.docked, &self.docks)
        {
            return Some(reply);
        }
        let port = |side: &str| args[side].as_array().map(|port| port[1].as_u64().unwrap());
        Some(match command {
            "get_dock_status" => Ok(self.status()),
            "list_dock_ports" => self.within_reach(args).map(|dock| {
                let dock = &self.docks[dock];
                let is_walled_in = dock.lane == "connect"
                    && self.outfit.as_ref().is_some_and(|o| o.walled_in_after.is_some_and(|n| o.merged.len() >= n));
                let side = |section: Value, count: u64| -> Vec<Value> {
                    if is_walled_in {
                        return (0..count).map(|n| json!({"port": [section, n], "mark": "blocked", "facing": "up"})).collect();
                    }
                    let ports = (0..count).map(|n| json!({"port": [section, n], "mark": "ready", "facing": "up"}));
                    let offline = json!({"port": [section, 9], "mark": "offline", "facing": "down"});
                    ports.chain([offline]).collect()
                };
                let target_sec = self
                    .target_section_id
                    .map_or_else(|| json!(dock.id), |sec| json!(sec));
                let ship_ports = self
                    .ship_ports
                    .clone()
                    .unwrap_or_else(|| side(json!(7), dock.ready[0]));
                let mut lanes = vec![json!({
                    "kind": dock.lane,
                    "ship_ports": ship_ports,
                    "target_ports": side(target_sec.clone(), dock.ready[1])
                })];
                if self.extra_dock_lane {
                    lanes.push(json!({
                        "kind": "dock",
                        "ship_ports": [{"port": [7, 99], "mark": "ready", "facing": "up"}],
                        "target_ports": [{"port": [target_sec, 99], "mark": "ready", "facing": "up"}]
                    }));
                }
                json!({"ball_id": dock.id, "lanes": lanes})
            }),
            "dock" => self.within_reach(args).and_then(|dock| {
                let pair = port("ship_port").zip(port("target_port")).map(|(a, b)| [a, b]);
                self.asked.push((now_s, pair));
                if let Some(msg) = self.dock_refusal.and_then(|f| f(pair)) {
                    return Err(refused(msg));
                }
                if pair.is_none() && self.extra_dock_lane {
                    let target_sec = self
                        .target_section_id
                        .map_or_else(|| json!(self.docks[dock].id), |sec| json!(sec));
                    return Ok(json!({
                        "ball_id": args["ball_id"],
                        "issued": true,
                        "pending": true,
                        "target_port": [target_sec, 99]
                    }));
                }
                let away_m = norm(sub(self.docks[dock].place, self.ship.position));
                self.slips = self.lets_go > 0;
                self.slip_moved = false;
                self.lets_go = self.lets_go.saturating_sub(1);
                self.hung = self.hangs > 0;
                self.hangs = self.hangs.saturating_sub(1);
                if self.hung {
                    self.ship.position = sub(self.docks[dock].place, [0.0, 0.0, 5.0]);
                }
                let closes = !self.slips && !self.hung && away_m <= CLOSES_FROM_M && (self.docks[dock].closes)(pair);
                self.way_in = Some((dock, now_s, closes));
                if std::mem::take(&mut self.flies) && self.flight_cancels_docking {
                    self.way_in = None;
                    self.ended = json!({"ended": true, "gap": 50.0, "state": "cancelled", "tilt_degrees": 2.0});
                    return Ok(json!({"ball_id": args["ball_id"], "issued": true, "pending": true}));
                }
                if self.docks[dock].lane != "connect" {
                    self.ship.news.push((now_s + DOCKED_S, "dock_changed"));
                }
                Ok(json!({"ball_id": args["ball_id"], "issued": true, "pending": true}))
            }),
            "cancel_docking" => {
                let cancelled = self.way_in.is_some();
                self.ended = self.status()["approach"].take();
                self.way_in = None;
                Ok(json!({"cancelled": cancelled}))
            }
            "undock" => self.docked.take().ok_or_else(|| refused("Not docked")).map(|_| {
                self.undocked_s = now_s;
                self.ship.news.push((now_s + FREE_S / 2.0, "dock_changed"));
                json!({"issued": true, "pending": false})
            }),
            "take_from_dock" | "list_dock_hold" => match self.docked {
                Some((dock, since)) if now_s >= since + HOLD_S || command == "list_dock_hold" => {
                    let hold = &mut self.docks[dock].hold;
                    if command == "take_from_dock" {
                        self.taken.append(hold);
                        return Some(Ok(json!({"issued": true, "pending": false})));
                    }
                    let items = hold.iter().map(|kind| json!({"item_id": 1, "quantity": 1, "type_name": kind}));
                    Ok(json!({"items": items.collect::<Vec<_>>()}))
                }
                _ => Err(refused("no_hold")),
            },
            "list_collision_objects" => {
                let object = |id: &str, kind: &str, boxes: u64, pieces: u64| {
                    json!({"ball_id": id, "type_name": kind, "boxes": boxes, "pieces": pieces, "gap": 0.0})
                };
                let mut objects = vec![
                    object("rocks", "Dungeon Decor", 0, 2_128), object("box", "Locker", 1, 0),
                ];
                objects.extend(self.inside.then(|| object("hull", self.hull_type, 15, 7_000)));
                self.geometry(json!({"count": objects.len(), "objects": objects}))
            }
            "get_collision_shapes" if args["ball_id"] == "hull" => {
                assert_eq!(args["max_triangles"], json!(100));
                let place = |at: &Vec3| sub(*at, self.ship.position).map(f64::round);
                let axes = [[4, 0, 0], [0, 4, 0], [0, 0, 4]];
                let hull = self.outfit.iter().flat_map(|outfit| &outfit.hull);
                let boxes: Vec<Value> =
                    hull.map(|at| json!([place(at), axes[0], axes[1], axes[2]])).collect();
                let hull = json!({"ball_id": "hull", "type_name": self.hull_type, "boxes": boxes});
                self.geometry(json!({"objects": [hull], "truncated": true}))
            }
            "get_collision_shapes" => Ok(json!({"shapes": []})),
            "look_around" => {
                // Only a thin look shows a wall close by, and only a wide one what the hull would graze.
                let thin = args["width"] == 0.0;
                let look = |name: &str, direction: Vec3, distance: Option<f64>| {
                    json!({"name": name, "direction": direction, "distance": distance})
                };
                Ok(json!({"looks": [
                    look("ahead", [1.0, 0.0, 0.0], thin.then_some(5.0)),
                    look("up", [0.0, 1.0, 0.0], Some(if thin { 900.0 } else { 300.0 })),
                    look("left", [0.0, 0.0, 1.0], Some(600.0))
                ]}))
            }
            _ => return None,
        })
    }
}

/// A further connection to the game, on which it lists the Sections while the ship goes on.
pub struct SectionsLink {
    sections: Rc<RefCell<Vec<Section>>>,
    asked: Rc<Cell<usize>>,
    known: Arc<Mutex<Kept>>,
    take_s: f64,
    /// The time of the game when it was opened, and since when that is.
    opened: (f64, Instant),
}

impl GhostClient for SectionsLink {
    type Beside = Self;

    async fn call(&mut self, command: &str, _arguments: Value) -> Result<Value> {
        ensure!(command == "list_sections", "{command} on a connection that only lists the Sections");
        self.asked.set(self.asked.get() + 1);
        tokio::time::sleep(Duration::from_secs_f64(self.take_s)).await;
        let now_s = self.opened.0 + self.opened.1.elapsed().as_secs_f64();
        Ok(list(&self.sections.borrow(), now_s))
    }

    async fn beside(&self) -> Result<Self> {
        bail!("it lists the Sections only")
    }

    fn kept(&mut self) -> Option<KeptGuard<'_>> {
        Some(KeptGuard::Locked(self.known.lock().unwrap()))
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
        false
    }

    async fn try_claim(&mut self, _controller_id: &str, _ttl_seconds: u32) -> Result<Value> {
        bail!("it lists the Sections only")
    }

    async fn release(&mut self) -> Result<()> {
        Ok(())
    }

    async fn wait_event(&mut self, _names: &[&str], timeout: Duration) -> Result<Option<Value>> {
        tokio::time::sleep(timeout).await;
        Ok(None)
    }
}

impl GhostClient for CrecheGame {
    type Beside = SectionsLink;

    async fn beside(&self) -> Result<SectionsLink> {
        ensure!(self.sections_take_s > 0.0, "the test has the game to itself");
        Ok(SectionsLink {
            sections: Rc::clone(&self.sections),
            asked: Rc::clone(&self.sections_asked),
            known: self.ship.known(),
            take_s: self.sections_take_s,
            opened: (self.ship.time_s, Instant::now()),
        })
    }

    async fn call(&mut self, command: &str, mut arguments: Value) -> Result<Value> {
        self.settle();
        self.flies = command == "fly_to" || self.flies && command != "stop";
        if command == "fly_to" {
            assert!(self.way_in.is_none(), "flew off in docking mode");
            if self.is_docked() {
                return Err(refused("The ship is docked: undock first (undock)"));
            }
            if self.short_flights > 0 {
                self.short_flights -= 1;
                arguments["distance"] = json!(300);
            }
            let to_a_port = arguments["distance"] == 1 && self.docks.iter().any(|dock| arguments["ball_id"] == dock.id);
            if self.stops_in_reach && to_a_port {
                arguments["distance"] = json!(DOCK_REACH_M);
            }
        }
        let slow_s = self.slow_s(command);
        if slow_s > 0.0 {
            self.ship.pass(slow_s).await;
        }
        let flown = if command == "loot" && self.outfit.is_some() {
            self.ship.pass(CARGO_S).await;
            Ok(Value::Null)
        } else {
            self.ship.call(command, arguments.clone()).await
        };
        self.settle();
        if let Some((_, since)) = self.docked
            && command == "list_dock_hold"
        {
            self.ship.pass((since + HOLD_S - self.ship.time_s).max(0.0)).await;
        }
        let Some(reply) = self.reply(command, &arguments) else {
            let mut flown = flown?;
            self.complete(command, &mut flown);
            if command == "get_flight_input"
                && (self.is_docked() || self.ship.time_s < self.undocked_s + FREE_S)
            {
                flown["suppressed"] = json!(true);
            }
            return Ok(flown);
        };
        flown.and(reply)
    }

    async fn call_batch(&mut self, calls: &[(&str, Value)]) -> Result<Vec<Result<Value>>> {
        // A batch is answered as a whole, so what is slow in it holds up the rest.
        let slow_s: f64 = calls.iter().map(|(command, _)| self.slow_s(command)).sum();
        if slow_s > 0.0 {
            self.ship.pass(slow_s).await;
        }
        let mut replies = self.ship.call_batch(calls).await?;
        self.settle();
        for (reply, (command, arguments)) in replies.iter_mut().zip(calls) {
            if let Some(own) = self.reply(command, arguments) {
                *reply = own;
            } else if let Ok(reading) = reply {
                self.complete(command, reading);
            }
        }
        Ok(replies)
    }

    fn kept(&mut self) -> Option<KeptGuard<'_>> {
        self.ship.kept()
    }

    fn since_landing(&self) -> Option<Duration> {
        self.ship.since_landing()
    }

    fn recent_events(&self, _name: &str, _within: Duration) -> Option<Vec<Value>> {
        None
    }

    fn set_harmless(&self, ships: HashSet<String>) {
        self.ship.set_harmless(ships);
    }

    fn is_in_front(&self) -> Option<bool> {
        None
    }

    fn holds_lease(&self) -> bool {
        self.ship.holds_lease()
    }

    async fn try_claim(&mut self, controller_id: &str, ttl_seconds: u32) -> Result<Value> {
        self.ship.try_claim(controller_id, ttl_seconds).await
    }

    async fn release(&mut self) -> Result<()> {
        self.ship.release().await
    }

    async fn wait_event(&mut self, names: &[&str], timeout: Duration) -> Result<Option<Value>> {
        self.ship.wait_event(names, timeout).await
    }
}

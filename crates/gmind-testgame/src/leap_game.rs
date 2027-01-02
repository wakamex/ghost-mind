//! Test double for flying: a ship that moves the way the live one was measured to move, and casts.
//!
//! It turns onto a `fly_to` point in up to 4 s, pushes along its nose at full from the first moment,
//! and gains and loses speed with a time constant of mass times inertia (3.7 s at 1,750 t), or twice as
//! fast when a guided flight brakes. A Leap engages the moment it is ordered. It ends the guided flight and
//! makes the game refuse `fly_to`, and its speed limit shows a second late. The nose swings on by the spin
//! it has then, and turns onto the line of that flight only slowly while the Leap is held. A read takes
//! 0.05 s and an order 0.25 s, but one to loot or to throw something out 3 s. Wrecks show within 300 km
//! until they are looted, from 2.5 km. What is thrown out lies beside the ship as a can, and only
//! `list_nearby` tells that it is ours.
//!
//! After a landing the game lists what is around the ship 0.3 to 1 s later, and has the ship for 6.1 s
//! or more: until then it ends flights at once and refuses scans. A scan takes 7.2 s and shows what it
//! finds after 1.1 s, some of it for 3.3 s only. The game takes 20 requests a second and up to 40 at
//! once, and a test that sends more fails. Tests that use the ship run on a paused clock, which goes on
//! with every request and which the ship follows when something else waits.
//!
//! The plot is gone while a cast is under way, and the phase and the outcome of the last cast stay. When
//! the client loses the server it refuses every call and does not hear of the landing. A Locus catches a
//! cast that lands near it and sets the ship down 5.3 km in front of the ship that carries it, and the game
//! then calls the cast 0 m off and does not say whose Locus it was.
//!
//! A jump takes 6 s. Then the game names the next system while the ship still has its old id and place, and
//! refuses its vitals and to list ships, then gives neither id nor place, and then has the ship there, under
//! some Strain.
//!
//! A cast from three laid Torches takes the whole capacitor and is over after 22.8 s. One to the next system
//! ends 4.3 s later with a jump that loads for 10.3 s. A hull comes along when all of it is inside the ring,
//! 49 m round the ship.
//!
//! It takes no flight while an axis of the flight input is off zero. A flight that is to go around things is
//! not steered around them here, but a Leap or a flight straight on into the rock or the gate fails the test.
//!
//! A printer does what it is told at once, but the game answers 1 s after an order to start a job, and 2.5 s after
//! one to collect what a job has made. It tells of a finished job 0.3 s late. A processor that refines Debris does the
//! same, and takes 3 s and ten pieces for each run.
//!
//! The game is itself a client, for a test that has one connection. [`LeapGame::share`] serves any number of them.
//!
//! The mining beam takes 0.2 s to swing to another aim. It is on the rock when its line passes the centre
//! within the radius and does not go through where the rock is gone. Every 8 s on rock break off a piece,
//! and after `bore_s` on one aim the rock is gone within 12 m of it. The laser then cools for 2.3 s.

use gmind_spec::daemon_core::EventSignals;
use gmind_spec::industry_types::FORMS_S;
use crate::gun_game::{Gun, Npc};
use crate::hunter_game::GameHunter;
use crate::sunlight::Sunlight;
use crate::walls::WallWorld;
use gmind_spec::run_options as laid_cast;
use gmind_spec::fuel::{
    FIELD_FUEL_COMBUSTIBLE_KG_PER_RUN, FIELD_FUEL_OUTPUT_KG_PER_RUN, FIELD_FUEL_OXIDISER_PER_RUN,
    OXIDISER_ELECTROLYSIS_KG_PER_RUN, OXIDISER_OUTPUT_UNITS_PER_RUN, RECIPE_FIELD_FUEL_ID, RECIPE_OXIDISER_ID,
};
use anyhow::{Result, anyhow, bail, ensure};
use ghost_world::flight::{Flyer, Held, Keys, Moving, UP};
use ghost_world::safety_filter::point_to_segment_distance;
use ghost_world::shapes::{Vec3, add, cross, dot, norm, normalize, scale, sub};
use gmind_client::{GameError, GhostClient, Kept, MockClient};
use serde_json::{Value, json};
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::ops::Range;
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::time::Instant;

/// How fast the ship turns onto the line of a cast.
const TURN_RAD_S: f64 = 0.7;
/// How fast a guided flight turns the ship at most, and how hard.
const FLIGHT_TURN_RAD_S: f64 = 1.1;
const FLIGHT_TURN_RAD_S2: f64 = 0.8;
/// So near to its line the nose settles on it without swinging past. The last look before 51 live Leaps in a row found
/// it within 0.1 degrees, and before all but one of them hardly turning any more.
const SETTLES_RAD: f64 = 0.0175;
/// How fast that goes: what is left shrinks to a third in this time.
const SETTLES_S: f64 = 0.1;
/// How fast it still turns during a Leap, and how long the spin lasts that it had before (a fast one longer).
const LEAP_TURN_RAD_S: f64 = 0.11;
const SPIN_FADES_S: f64 = 0.6;
const STEP_S: f64 = 0.01;
pub const READ_S: f64 = 0.015;
const DEFAULT_ORDER_S: f64 = 0.25;
/// Measured live `deactivate_module` release delay (0.10 to 0.16 s; `engaged_s 0.19 + 0.12 = 0.31 = PUSH_BESIDE_S`).
const DEFAULT_RELEASED_S: f64 = 0.12;
/// How near to a point a guided flight ends that has no gap to keep.
const NEAREST_STOP_M: f64 = 2.8;
/// How far from the star a ship is as cold as in the shade.
const COLD_BEYOND_M: f64 = 1.0e11;
/// Why the game does not fire a laser shortly after a landing.
const NOT_ACTIVATED: &str = "CreationError_CannotActivate";
const REQUESTS_PER_S: f64 = 20.0;
const REQUESTS_AT_ONCE: f64 = 40.0;
/// How long requests may wait for room in a whole test, unless it says otherwise. The start of a step with players around asks for more at once
/// than there is room for.
const NO_ROOM_S: f64 = 2.6;
const CAST_FUEL_KG: f64 = 165.0;
/// How near a ship or a wreck is to come along with a cast, and what it weighs.
const FIELD_M: f64 = 100.0;
const OTHERS_KG: f64 = 2.6e6;
/// How long a cast charges by its distance (m), as the live game quotes it.
const CHARGES_S: [(f64, f64); 8] = [
    (3.0e5, 3.1),
    (1.0e6, 3.3),
    (5.0e6, 4.1),
    (3.0e7, 6.0),
    (3.0e8, 8.7),
    (1.0e10, 12.1),
    (3.0e11, 14.4),
    (2.0e12, 15.2),
];
/// How long the transit of a cast takes.
pub const TRANSIT_S: f64 = 3.0;
/// Within this distance the game lists ships. Raiders were still on the list 2,500 km away, and nobody from where a cast
/// to a far place had begun.
pub const LISTS_WITHIN_M: f64 = 1.0e7;
/// How far from its target a Locus still catches a cast, and how far in front of it the ship then rests.
const LOCUS_REACH_M: f64 = 1.0e6;
const LOCUS_FRONT_M: f64 = 5_342.0;
/// Times after a landing at which the objects around the ship are listed, in two batches.
const LISTED_S: [f64; 2] = [0.31, 0.96];
/// Time that a scan takes.
pub const SCAN_S: f64 = 7.2;
/// Time from the start of a scan until what it finds is listed.
const FOUND_S: f64 = 1.1;
/// Time after which some of that is gone again.
const FLEETING_S: f64 = 3.3;
/// And for how long one that nothing else shows, at the least.
const VEILED_S: f64 = 1.1;
const SHOWN_M: f64 = 300_000.0;
/// How close the ship has to come to what only a scan shows from afar.
const HIDDEN_SHOWN_M: f64 = 67_000.0;
/// A plotted cast can be committed when the nose is this close to its line.
const CIRCLE_RAD: f64 = 0.242;
const LOOT_REACH_M: f64 = 2_500.0;
/// Time from the answer to a loot until the wreck is emptied and its goods are aboard. Over 304 loots of the live ship it
/// was 2 to 5 s for most, and over 15 s for one.
const EMPTIED_S: f64 = 3.0;
/// How much later that is for every time that something opens the wreck meanwhile. No log shows whether it is at all.
const OPENED_S: f64 = 0.3;
/// Time to loot, to load fuel, or to throw something out, which the game asks to confirm.
const CARGO_S: f64 = 3.0;
/// How long the game takes to refuse an order to load fuel while the goods of a loot are on their way. The real one
/// refuses about one in ten of them.
const FUEL_LOCKED_S: f64 = 10.0;
/// How often a pilot may throw something out in 5 minutes, and how long the game takes to refuse one time more.
const THROWS: usize = 5;
const THROW_REFUSED_S: f64 = 11.0;
/// A stack of junk, of which every wreck holds one.
const JUNK_M3: f64 = 24.0;
const GATE_REACH_M: f64 = 2_500.0;
const GATE_ITEM_ID: u64 = 9;
/// Times after the order to jump at which the game names the next system, has the ship nowhere, and has
/// it there, and at which its Strain ends.
const JUMP_S: [f64; 4] = [6.0, 6.7, 8.4, 13.8];
/// How long before the ship is in the next system the shell can show the Strain of the way there.
const STRAIN_AHEAD_S: f64 = 1.8;
/// Time from the lay of the Torches to the end of their cast, and the times of the jump that follows a cast to
/// the next system, without Strain at its end. The status shows the last cast for a moment after the lay.
const LAID_S: f64 = 22.8;
const LAID_SEEN_S: f64 = 0.5;
const LAID_JUMP_S: [f64; 4] = [27.1, 29.9, 37.4, 37.4];
/// The system the ship starts in, the next one, and a place beyond the edge of both.
pub const SYS_A: u64 = 30_000_001;
pub const SYS_B: u64 = 30_000_002;
pub const BEYOND: u64 = 1_234_567;
const RING_M: f64 = 82.0;
const HULL_M: f64 = 28.3;
const PASSENGER_HULL_M: f64 = 8.0;
pub const LEAP_ID: u64 = 102;
pub const SCANNER_ID: u64 = 105;
pub const LASER_ID: u64 = 106;
pub const PRINTER_ID: u64 = 109;

thread_local! {
    static HEARD: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
}

/// Listens to what a run says, for [`heard`].
pub fn listen(line: &str) {
    HEARD.with_borrow_mut(|heard| heard.push(line.into()));
}

/// What the runs of this test have said since it was last asked.
pub fn heard() -> Vec<String> {
    HEARD.take()
}
pub const RAILGUN_ID: u64 = 111;
const REPAIR_ID: u64 = 112;
pub const SECOND_RAILGUN_ID: u64 = 113;
pub const REFINER_ID: u64 = 114;
const SHIELD_ID: u64 = 115;
const EXTRACTOR_ID: u64 = 116;
const EXTRACTOR_REACH_M: f64 = 15_000.0;
/// How long after the order to raise it the shield holds the ship, how long it still does after the order to lower it,
/// and how long it takes from then until it can go up again.
const SHIELD_RISES_S: f64 = 12.0;
const SHIELD_DROPS_S: f64 = 11.0;
const SHIELD_COOLS_S: f64 = 66.0;
/// How long a run of the unit that repairs the hull lasts, what it takes as it begins, and what it gives back as it ends.
const RUN_S: f64 = 12.5;
const RUN_MJ: f64 = 30.0;
pub const RUN_HP: f64 = 300.0;
/// How long after its start the game shows the unit running, and only then it takes the order to switch it off.
const RUNS_SHOWN_S: f64 = 0.8;
/// From how near an Armilla hits the ship, how often, and for how many hull points.
const ARMILLA_HITS_M: f64 = 3_000.0;
const ARMILLA_EVERY_S: f64 = 4.0;
const ARMILLA_HP: f64 = 42.0;
/// By how much of the full Corruption rises and drains in a second, how long it rises after a hit, and from when to when
/// an inoculation keeps it off, counted from its use.
const RISES_PER_S: f64 = 0.0225;
const DRAINS_PER_S: f64 = 0.0106;
const RISES_ON_S: f64 = 15.0;
const INOCULATED_S: Range<f64> = 1.2..32.0;
const INOCULATION_ID: u64 = 5_010;
const SWING_S: f64 = 0.2;
const HOLE_M: f64 = 12.0;
const BEAM_RANGE_M: f64 = 14_049.4;
const PIECE_S: f64 = 8.0;
/// How far from the ship it lies then, and how long the game takes to reel one in.
const PIECE_OFF_M: f64 = 800.0;
/// Within which distance from the surface of a rock its pieces lie beside the ship.
const PIECES_BESIDE_M: f64 = 2_500.0;
pub const REEL_S: f64 = 10.0;
const TAKE_REACH_M: f64 = 2_500.0;
/// A piece that somebody else takes while this ship reels it in, and one that never comes.
pub const THEIRS: &str = "piece-theirs";
pub const STUCK: &str = "piece-stuck";
const FULL_BOX: &str = "message:NotEnoughCargoSpace";
const LASER_COOLS_S: f64 = 2.3;
const FUEL_TOLD_S: f64 = 2.4;
const START_JOB_S: f64 = 1.0;
const COLLECT_S: f64 = 2.5;
/// How long after the end of a job the game tells of it.
const JOB_TOLD_S: f64 = 0.3;
/// How many stacks the game's server merges a second.
pub const MERGES_PER_S: f64 = 20.0;

/// Fuel and slug-chain inputs/outputs tracked in the simulated hold for multi-job Printer tests.
#[derive(Debug, Default, Clone)]
pub struct FuelStock {
    pub dfuel_kg: f64,
    pub oxidiser: f64,
    pub organics_kg: f64,
    pub water_kg: f64,
    pub nickel_iron_kg: f64,
    pub silica_kg: f64,
    pub propellant_grain: f64,
    pub round_charge_kg: f64,
    pub plates: f64,
    pub projectiles: f64,
    pub railgun_slugs: f64,
}

/// The printer of a ship, and the jobs it was given.
#[derive(Debug, Default)]
pub struct Printer {
    /// How long a job takes. Without that the ship has no printer.
    pub job_s: Option<f64>,
    /// Whether the material is missing for the job of an order, by how many orders for a job came before it.
    pub lacks: Option<fn(usize) -> bool>,
    /// How many runs it takes in one job, if not any number.
    pub most_runs: Option<u64>,
    /// Whether the answer to an order that takes out a job is lost, by how many came before it.
    pub loses: Option<fn(usize) -> bool>,
    /// An order that the game refuses, and why.
    pub refuses: Option<(&'static str, &'static str)>,
    orders: usize,
    /// Whether the game takes no connection beside the first.
    pub has_no_link: bool,
    pub is_for_emergencies: bool,
    /// The recipe of the job in it, and when it is done.
    job: Option<(u64, f64)>,
    /// When each job was ordered, with how many runs, and when its output was.
    pub started: Vec<f64>,
    pub recipes: Vec<u64>,
    pub runs: Vec<u64>,
    pub collected: Vec<f64>,
    /// When a finished job was fitted straight onto the hull via `install_module` (`item_id = -PRINTER_ID`).
    pub fitted: Vec<f64>,
    /// How much D-Fuel it has made, which all lies in the hold.
    pub fuel_kg: f64,
    /// When set, `start_job` consumes inputs and `collect_output` credits outputs here, and `list_cargo` reports it.
    pub stock: Option<FuelStock>,
}

impl Printer {
    fn finish_direct_fit(&mut self, now_s: f64) {
        if self.job.take_if(|(_, done_s)| now_s >= *done_s).is_some() {
            self.fitted.push(now_s);
        }
    }

    fn reply(&mut self, command: &str, args: &Value, now_s: f64) -> Option<Result<Value>> {
        let job_s = self.job_s?;
        let refused = |why: &str| Some(Err(anyhow!(GameError::new(-32000, "game_error", why))));
        if let Some((_, why)) = self.refuses.filter(|(refused, _)| *refused == command) {
            return refused(why);
        }
        match command {
            "list_industry" => {
                let job = self.job.map(|(recipe_id, done_s)| {
                    json!({"recipe_id": recipe_id, "state": if now_s < done_s { "running" } else { "ready" }})
                });
                let name = if self.is_for_emergencies { "Emergency Printer" } else { "Printer" };
                Some(Ok(json!({"modules": [{"module_id": PRINTER_ID, "name": name, "job": job}]})))
            }
            "start_job" => {
                self.orders += 1;
                if self.job.is_some() {
                    return refused("The printer is busy");
                }
                if self.lacks.is_some_and(|lacks| lacks(self.orders - 1)) {
                    return refused("NotEnoughMaterial");
                }
                let runs = args["runs"].as_u64().unwrap_or(1);
                if let Some(most) = self.most_runs.filter(|most| runs > *most) {
                    return refused(&format!(
                        "{runs} runs is more than these stacks allow here: at most {most} (each input takes one material, \
                         drawn from every stack of it the job lists, and the facility caps the runs at {most})"
                    ));
                }
                let recipe_id = args["recipe_id"].as_u64().unwrap();
                if let Some(stock) = self.stock.as_mut() {
                    let r = runs as f64;
                    if recipe_id == RECIPE_FIELD_FUEL_ID {
                        let need_org = r * FIELD_FUEL_COMBUSTIBLE_KG_PER_RUN;
                        let need_ox = r * FIELD_FUEL_OXIDISER_PER_RUN;
                        if stock.organics_kg + 1e-6 < need_org || stock.oxidiser + 1e-6 < need_ox {
                            return refused("NotEnoughMaterial");
                        }
                        stock.organics_kg = (stock.organics_kg - need_org).max(0.0);
                        stock.oxidiser = (stock.oxidiser - need_ox).max(0.0);
                    } else if recipe_id == RECIPE_OXIDISER_ID {
                        let need_water = r * OXIDISER_ELECTROLYSIS_KG_PER_RUN;
                        if stock.water_kg + 1e-6 < need_water {
                            return refused("NotEnoughMaterial");
                        }
                        stock.water_kg = (stock.water_kg - need_water).max(0.0);
                    } else if recipe_id == gmind_spec::slug_core::RECIPE_PROPELLANT_GRAIN_ID {
                        let (need_org, need_ox) = (r * 257.0, r * 77.0);
                        if stock.organics_kg + 1e-6 < need_org || stock.oxidiser + 1e-6 < need_ox {
                            return refused("NotEnoughMaterial");
                        }
                        stock.organics_kg = (stock.organics_kg - need_org).max(0.0);
                        stock.oxidiser = (stock.oxidiser - need_ox).max(0.0);
                    } else if recipe_id == gmind_spec::slug_core::RECIPE_ROUND_CHARGE_SLUG_ID {
                        let need_pg = r * 133.0;
                        if stock.propellant_grain + 1e-6 < need_pg {
                            return refused("NotEnoughMaterial");
                        }
                        stock.propellant_grain = (stock.propellant_grain - need_pg).max(0.0);
                    } else if recipe_id == gmind_spec::slug_core::RECIPE_STRUCTURAL_PLATE_ID {
                        let (need_fe, need_si) = (r * 1_367.0, r * 151.0);
                        if stock.nickel_iron_kg + 1e-6 < need_fe || stock.silica_kg + 1e-6 < need_si {
                            return refused("NotEnoughMaterial");
                        }
                        stock.nickel_iron_kg = (stock.nickel_iron_kg - need_fe).max(0.0);
                        stock.silica_kg = (stock.silica_kg - need_si).max(0.0);
                    } else if recipe_id == gmind_spec::slug_core::RECIPE_PROJECTILE_ID {
                        let need_fe = r * 1_053.0;
                        if stock.nickel_iron_kg + 1e-6 < need_fe {
                            return refused("NotEnoughMaterial");
                        }
                        stock.nickel_iron_kg = (stock.nickel_iron_kg - need_fe).max(0.0);
                    } else if recipe_id == gmind_spec::slug_core::RECIPE_RAILGUN_SLUG_ID {
                        let (need_rc, need_pl, need_pr) = (r * 11_167.0, r * 942.0, r * 53.0);
                        if stock.round_charge_kg + 1e-6 < need_rc
                            || stock.plates + 1e-6 < need_pl
                            || stock.projectiles + 1e-6 < need_pr
                        {
                            return refused("NotEnoughMaterial");
                        }
                        stock.round_charge_kg = (stock.round_charge_kg - need_rc).max(0.0);
                        stock.plates = (stock.plates - need_pl).max(0.0);
                        stock.projectiles = (stock.projectiles - need_pr).max(0.0);
                    } else {
                        // Test mission recipe consuming 100 kg Organics per run.
                        let need_org = r * 100.0;
                        if stock.organics_kg + 1e-6 < need_org {
                            return refused("NotEnoughMaterial");
                        }
                        stock.organics_kg = (stock.organics_kg - need_org).max(0.0);
                    }
                }
                self.job = Some((recipe_id, now_s + job_s));
                self.started.push(now_s);
                self.recipes.push(recipe_id);
                self.runs.push(runs);
                Some(Ok(json!({"started": true, "runs": runs as f64})))
            }
            "collect_output" => {
                if self.job.is_none() {
                    return refused("The facility has no job: start_job first");
                }
                let Some((recipe_id, _)) = self.job.take_if(|(_, done_s)| now_s >= *done_s) else {
                    return refused("The job is not done");
                };
                let last_runs = self.runs[self.runs.len() - 1] as f64;
                if recipe_id == RECIPE_FIELD_FUEL_ID {
                    let made = last_runs * FIELD_FUEL_OUTPUT_KG_PER_RUN;
                    self.fuel_kg += made;
                    if let Some(stock) = self.stock.as_mut() {
                        stock.dfuel_kg += made;
                    }
                } else if recipe_id == RECIPE_OXIDISER_ID
                    && let Some(stock) = self.stock.as_mut()
                {
                    stock.oxidiser += last_runs * OXIDISER_OUTPUT_UNITS_PER_RUN;
                } else if let Some(stock) = self.stock.as_mut() {
                    match recipe_id {
                        gmind_spec::slug_core::RECIPE_PROPELLANT_GRAIN_ID => stock.propellant_grain += last_runs * 10.0,
                        gmind_spec::slug_core::RECIPE_ROUND_CHARGE_SLUG_ID => stock.round_charge_kg += last_runs * 11_305.0,
                        gmind_spec::slug_core::RECIPE_STRUCTURAL_PLATE_ID => stock.plates += last_runs * 150.0,
                        gmind_spec::slug_core::RECIPE_PROJECTILE_ID => stock.projectiles += last_runs * 2.0,
                        gmind_spec::slug_core::RECIPE_RAILGUN_SLUG_ID => stock.railgun_slugs += last_runs * 50.0,
                        _ => {}
                    }
                }
                self.collected.push(now_s);
                if self.loses.is_some_and(|loses| loses(self.collected.len() - 1)) {
                    return Some(Err(anyhow!(NO_ANSWER)));
                }
                Some(Ok(json!({"collected": true, "items": [{"type_name": "Railgun"}]})))
            }
            _ => None,
        }
    }
}

/// The processor of a ship, and the Debris in its hold.
#[derive(Debug, Default)]
pub struct Refiner {
    pub is_offline: bool,
    /// An order that the game refuses, and why.
    pub refuses: Option<(&'static str, &'static str)>,
    /// How many pieces are aboard, and how many every wreck brings.
    pub debris: u64,
    pub a_wreck: u64,
    /// The runs of the job in it, and when it is done.
    pub job: Option<(u64, f64)>,
    /// When it was given each order, what the ship did then, and the runs of the job, or 0 to take one out.
    pub orders: Vec<(f64, &'static str, u64)>,
    /// How many runs have come out of it.
    pub made: u64,
}

impl Refiner {
    fn listed(&self, now_s: f64) -> Value {
        let state = |done_s: f64| if now_s < done_s { "running" } else { "ready" };
        json!({
            "module_id": REFINER_ID, "name": "Emergency Processor", "kind": "processor", "online": !self.is_offline,
            "job": self.job.map(|(_, done_s)| json!({"recipe_id": 158, "state": state(done_s)}))
        })
    }

    fn reply(&mut self, command: &str, args: &Value, now_s: f64, does: &'static str) -> Result<Value> {
        let asked = args["runs"].as_u64().unwrap_or(0);
        self.orders.push((now_s, does, asked));
        let refused = |why: &str| Err(anyhow!(GameError::new(-32000, "game_error", why)));
        if let Some((_, why)) = self.refuses.filter(|(refused, _)| *refused == command) {
            return refused(why);
        }
        match (command, self.job) {
            ("start_job", None) => {
                let is_right = args["recipe_id"] == 158 && (1..=10).contains(&asked) && 10 * asked <= self.debris;
                assert!(is_right && !self.is_offline, "{args} with {} pieces aboard", self.debris);
                (self.debris, self.job) = (self.debris - 10 * asked, Some((asked, now_s + 3.0 * asked as f64)));
                Ok(json!({"started": true, "runs": asked as f64}))
            }
            ("collect_output", Some((runs, done_s))) if now_s >= done_s => {
                (self.made, self.job) = (self.made + runs, None);
                Ok(json!({"collected": true, "items": [{"type_name": "Nickel-iron"}]}))
            }
            _ => refused("The facility is busy"),
        }
    }
}

const NO_ANSWER: &str = "the game gave no answer";

fn is_lost(reply: &Result<Value>) -> bool {
    reply.as_ref().is_err_and(|error| error.to_string() == NO_ANSWER)
}

/// Id, group and place of some wrecks.
pub type Wrecks = Vec<(&'static str, &'static str, Vec3)>;
/// Something that changes the game itself.
pub type Change = fn(&mut LeapGame);

/// When each change comes.
pub type Changes = Vec<(f64, Change)>;

/// The mining beam while it is on.
#[derive(Clone, Copy)]
struct Beam {
    /// Centre and radius of the rock it is on.
    rock: (Vec3, f64),
    since_s: f64,
    /// Aims as seen from the rock's centre, and when it started from the one to the other.
    from: Vec3,
    to: Vec3,
    moved_s: f64,
    /// Whether it was on the rock at the last step, and for how long it has been on this aim.
    hit: Option<bool>,
    bored_s: f64,
}

impl Beam {
    /// Where it points while it swings to its aim.
    fn aim(&self, now_s: f64) -> Vec3 {
        let swung = ((now_s - self.moved_s) / SWING_S).min(1.0);
        add(self.from, scale(sub(self.to, self.from), swung))
    }
}

/// A ship of the pilot's.
pub struct OwnShip {
    pub id: &'static str,
    pub item_id: u64,
    pub solar_system_id: u64,
    pub hull_damage: f64,
    pub internal_k: f64,
    /// What the game says of its fittings and hold, by command, once the pilot has boarded it.
    pub says: Vec<(&'static str, Value)>,
}

/// A plotted cast. The game aims it from where the ship was then, so one to a point flies parallel to that line when the
/// ship has moved on.
#[derive(Debug)]
struct Plot {
    to: Vec3,
    /// Where the ship was, for a cast to a point.
    from: Option<Vec3>,
}

/// A unit that repairs the hull. It does one run after the other until it is switched off or lacks charge, and ends the one
/// under way in any case, unless the ship is cast elsewhere meanwhile.
#[derive(Default)]
pub struct RepairUnit {
    /// When each run began.
    pub runs: Vec<f64>,
    ends_s: Option<f64>,
    is_on: bool,
    on_since_s: f64,
    repaired: f64,
}

impl RepairUnit {
    /// One that somebody has switched on before.
    pub fn left_on() -> Self {
        Self { is_on: true, on_since_s: -RUNS_SHOWN_S, ..Self::default() }
    }
}

/// A Displacement Shield. From when it is up until it has dropped, the ship cannot move, and nothing comes of an order to
/// repair it. It cannot turn onto a plot while the shield goes up either.
pub struct Shield {
    is_up: bool,
    /// When it was last raised or lowered.
    since_s: f64,
}

impl Shield {
    /// One that has been up for long.
    pub fn up() -> Self {
        Self { is_up: true, since_s: f64::NEG_INFINITY }
    }

    pub fn down() -> Self {
        Self { is_up: false, since_s: f64::NEG_INFINITY }
    }

    fn holds(&self, now_s: f64) -> bool {
        let takes_s = if self.is_up { SHIELD_RISES_S } else { SHIELD_DROPS_S };
        self.is_up == (now_s >= self.since_s + takes_s)
    }

    fn cools(&self, now_s: f64) -> bool {
        !self.is_up && now_s < self.since_s + SHIELD_COOLS_S
    }

    fn told(&self, now_s: f64) -> Value {
        let (name, cools) = ("Displacement Shield", self.cools(now_s));
        json!({
            "module_id": SHIELD_ID, "name": name, "type_name": name, "online": true, "slot_online": true,
            "active": self.is_up, "cooldown": cools, "abilities": [
                {"ability": "activate_effect", "commands": ["activate_module"], "usable": !self.is_up && !cools},
                {"ability": "deactivate_effect", "commands": ["deactivate_module"], "usable": self.is_up},
            ]
        })
    }
}

/// Corruption in the pilot's shell, which goes as it did live beside an Armilla: it rises for a while after each hit and
/// drains then, and once it has been full it takes points of the shell until it is gone.
#[derive(Default)]
pub struct Corruption {
    /// How far it has risen, from 0 to 1, and how many points it has taken.
    pub risen: f64,
    pub points: f64,
    /// Psyche Inoculations in the hold, and when each was used.
    pub inoculations: usize,
    pub inoculated_s: Vec<f64>,
    /// When the next shot comes, until when the last hit lets it rise, and when it takes points next, once it was full.
    pub shoots_s: f64,
    pub rises_until_s: f64,
    pub takes_s: Option<f64>,
}

impl Corruption {
    fn is_kept_off(&self, now_s: f64) -> bool {
        self.inoculated_s.iter().any(|used_s| INOCULATED_S.contains(&(now_s - used_s)))
    }
}

/// What the casts from laid Torches go by.
pub struct LaidCasts {
    /// Torches in the hold, and how many the game lays although it quotes three.
    pub torches: usize,
    pub lays: usize,
    /// The scatter the game quotes, optional quoted distance/charge_need overrides, Torch capacity
    /// reported by `charge_torches` (MJ per Torch), optional `deploy_cast` refusal override, and
    /// when the Emitters have settled.
    pub scatter_m: f64,
    pub distance_m: Option<f64>,
    pub quote_charge_need_mj: Option<f64>,
    pub torch_capacity_mj: f64,
    pub deploy_error: Option<String>,
    pub settled_s: f64,
    /// Sizes of SYS-A, where the ship is, and of SYS-B as the map shows them, in light seconds.
    pub sizes: [&'static str; 2],
    /// Whether the pilot has been to SYS-B before.
    pub visited: bool,
    /// Whether the map knows a route of Stargates to SYS-B, and the way there in a straight line.
    pub by_gates: bool,
    pub star: Vec3,
    /// Other ships of the pilot's: name and distance.
    pub hulls: Vec<(&'static str, f64)>,
    /// How a cast ends that does not arrive.
    pub fails: Option<&'static str>,
    /// How many casts to SYS-B come down beyond its edge.
    pub misses: usize,
    /// What the game answers to a read beyond the edge of every system, where it answers at all. Of
    /// `get_ship_state` this is the id of the place.
    pub out_there: fn(&str, &Value) -> Option<Value>,
    /// A read the game refuses for now, wherever the ship is.
    pub unread: &'static str,
    /// When Torches were laid, at what speed, and for which point, or for SYS-B.
    pub laid: Vec<(f64, f64, Option<Vec3>)>,
}

pub struct LeapGame {
    pub mock: MockClient,
    pub time_s: f64,
    pub position: Vec3,
    pub velocity: Vec3,
    pub nose: Vec3,
    /// Where the top of the ship points, or pointed before a test turned the nose: see [`Self::top_and_right`].
    pub up: Vec3,
    /// How far the throttle is open, until a flight or a stop closes it.
    pub throttle: f64,
    /// Whether the game's window is in front.
    pub in_front: Option<bool>,
    /// How the nose turns, in rad/s about this axis.
    spin: Vec3,
    /// Where set, the ship flies by these rules of flight in manual flight, under its keys, its Leap and its throttle, and
    /// the nose turns as fast as they have it: up and to the right about the level axes, in rad/s.
    pub flyer: Option<Flyer>,
    turns: [f64; 2],
    /// Whether Assisted Flight is on.
    pub assisted: bool,
    /// Whether the keys turn the ship no more until Assisted Flight has been on again.
    pub keys_dead: bool,
    /// How often Assisted Flight has been turned off.
    pub taken_in_hand: usize,
    /// Where the last guided flight steered the nose.
    steered_to: Vec3,
    pub leap_mps: f64,
    /// Its top speed without a Leap. At 0 the game refuses to fly it.
    pub cruise_mps: f64,
    pub mass_kg: f64,
    /// How many times as strong its drag is across the nose as along it, `ACROSS_THE_NOSE` for the live ship.
    pub across_drag: f64,
    /// How many times the ship's real inertia its stats give.
    pub inertia_times: f64,
    /// How long after an order has taken effect its reply arrives.
    pub late_reply_s: f64,
    /// How long after a Leap ends the game goes on showing the ship as if the Leap went on, as the client does until the
    /// server's word that it ended arrives. The directions to other objects are from where it shows the ship.
    pub pushes_on_s: f64,
    /// From when a Leap engages until the game answers the order for it. The live one took 0.08 to 0.31 s.
    pub engaged_s: f64,
    /// How long after a release order (`deactivate_module` / `stop`) the Leap keeps pushing before
    /// `max_speed` drops back to sublight (~0.16 s per online Leap on merged ships; 0.0 by default).
    pub released_s: f64,
    release_at_s: Option<f64>,
    /// How many of the next orders that would end a Leap (`deactivate_module`, `stop`) the game answers without ending it.
    pub lost_releases: usize,
    /// How fast a guided flight turns the ship, as a share of what the live one does.
    pub turn_share: f64,
    /// Optional explicit reply delay for `deactivate_module` on the Leap module. When `None`, uses
    /// `0.12 s` at the default `order_s` (matching live `RELEASE_DELAY_S = 0.11` and
    /// `engaged_s + release_reply_s = PUSH_BESIDE_S`), or follows any custom `order_s` set by a test.
    pub release_reply_s: Option<f64>,
    pub capacitor_mj: f64,
    /// Maximum capacitor capacity reported by `get_vitals` and used to clamp recharge (default 250 MJ).
    pub capacitor_capacity_mj: f64,
    /// Capacitor drain while Leaping (MW); defaults to `DEFAULT_LEAP_CAP_DRAIN_MW` (2.0 MW) for 1 online Leap.
    pub leap_drain_mw: f64,
    /// What the generator gives, in MW.
    pub generator_mw: f64,
    /// The game holds the ship, as it does for a while after a cast lands: it does not turn.
    pub held: bool,
    /// Centre and radius of a rock that casts a shadow away from a sun at the origin.
    pub rock: Option<(Vec3, f64)>,
    /// What really casts the rock's shadow: a ball this far from the rock's centre, with this radius. Whether
    /// the game tells that shape, as it does of debris and not of rocks.
    pub rock_hull: Option<(Vec3, f64)>,
    pub tells_hull: bool,
    /// How warm the ship is outside of that shadow.
    pub sunny_k: f64,
    /// Temperature outside in the sun.
    pub sun_k: f64,
    /// Temperature outside in shade (2.7 K in single-star systems; higher in binary-star cooling shade).
    pub shade_k: f64,
    /// Time and position of every Leap engagement and release.
    pub engaged: Vec<(f64, Vec3)>,
    /// When a flight key was first held.
    pub keyed_s: Option<f64>,
    pub released: Vec<(f64, Vec3)>,
    /// How many Leaps the game lets start.
    pub most_leaps: usize,
    pub stops: usize,
    pub refused_flights: usize,
    /// Time and position of every flight ordered.
    pub flown_from: Vec<(f64, Vec3)>,
    /// Length of the longest flight ordered.
    pub longest_flight_m: f64,
    pub fuel_kg: f64,
    /// How much fuel the ship takes, and how much more of it the hold has.
    pub tank_kg: f64,
    pub hold_kg: f64,
    /// How much of that one stack holds, and so one load brings at most.
    pub stack_kg: f64,
    /// What the game's own steering left on the pitch axis.
    pub pitch: f64,
    /// The yaw key held: 1 turns the nose left, -1 right.
    pub yaw: f64,
    /// Time an order takes to reach the ship.
    pub order_s: f64,
    /// How long a Leap is on until the ship's state shows its speed limit. The live ship showed it at the first look, mostly
    /// 0.2 s after the order was answered, in 395 Leaps of 395. One of 290 earlier ones did not after 0.36 s.
    pub limit_shown_s: f64,
    /// The wrecks to find and loot, and those that take their place at a time, the next ones first.
    pub wrecks: Wrecks,
    pub exchanges: Vec<(f64, Wrecks)>,
    /// Ids of the wrecks that only a scan shows from afar, of those it shows for `FLEETING_S`, and of those that nothing
    /// else shows from close by either.
    pub hidden: Vec<&'static str>,
    pub fleeting: Vec<&'static str>,
    pub veiled: Vec<&'static str>,
    /// How far a scan shows the hidden ones, and from when on scans fail, as they do without energy. What the game says
    /// when it refuses them for another reason.
    pub scan_reach_m: f64,
    pub scans_fail_from_s: f64,
    pub scans_refused: Option<&'static str>,
    /// When each scan started, and where it was aimed, which is 0 for along the nose.
    pub scans: Vec<(f64, Vec3)>,
    /// What happens at every loot.
    pub on_loot: Option<Box<dyn Fn()>>,
    /// Ids looted, in order, and those that cannot be, which the game shows all the same.
    pub looted: Vec<&'static str>,
    pub sealed: Vec<&'static str>,
    /// How long after its answer to a loot the game empties the wreck, which it does only when the ship is still in reach,
    /// and when that is due for which wreck.
    pub emptied_s: f64,
    emptying: Vec<(f64, &'static str)>,
    /// Ids of the wrecks that hold something too big for the hold, which stays in there when the rest is looted.
    pub bulky: Vec<&'static str>,
    /// The highest speed at which the game lets the ship loot.
    pub loot_mps: f64,
    /// The speed of the ship at each loot.
    pub looted_mps: Vec<f64>,
    /// Room in the hold with no junk aboard, for a ship that has to throw some out.
    pub room_m3: Option<f64>,
    /// Ids of the stacks of junk aboard.
    pub junk: Vec<u64>,
    /// When some of them were thrown out.
    thrown_s: Vec<f64>,
    /// When and where they began to merge into one, and how many there were.
    pub merges: Vec<(f64, Vec3, usize)>,
    /// What was thrown out, and where.
    pub cans: Vec<(String, Vec3)>,
    /// Closest the ship has come to a wreck or to the ball of the gate.
    pub closest_m: f64,
    /// Points plotted and points cast to, in order.
    pub plots: Vec<Vec3>,
    pub casts: Vec<Vec3>,
    pub aborts: usize,
    /// How near a player came to the ship during its casts.
    pub came_near_m: f64,
    /// How often each command was sent.
    pub calls: HashMap<String, usize>,
    /// How many requests the game got, those in batches counted one by one.
    pub requests: usize,
    /// After how many of them the ship is in danger, and whether somebody locks it then or it is badly hurt.
    pub danger: Option<(usize, bool)>,
    /// Centre and radius of something the game does not list, and the chance that it breaks a cast through it.
    pub cover: Option<(Vec3, f64)>,
    pub cover_breaks: f64,
    /// Whether a cast quote sees the walls of the gun, which no look shows, as one did along a line that the game's thin
    /// look saw clear.
    pub quotes_walls: bool,
    /// Centre and radius of something that breaks casts as well, and of which only the quote of a plot tells.
    pub snag: Option<(Vec3, f64)>,
    /// The players whose ships casts took along.
    pub carried: Vec<&'static str>,
    /// How near the nearest ship was that a player flew when each cast was committed or laid.
    pub beside_m: Vec<f64>,
    /// How long after a plot the game weighs the ship and what would come along, when it does next, and what it found.
    pub weighs_after_s: f64,
    weighs_s: f64,
    weighed_kg: Option<f64>,
    /// How far a cast goes without a risk to break.
    pub reach_m: f64,
    /// Time between each cast being lined up and committed.
    pub commit_delays_s: Vec<f64>,
    /// Scans and flights ordered while the game had the ship.
    pub too_early: usize,
    /// When the last cast was committed or laid, when it landed, and for how long the game has the ship after that.
    pub set_out_s: f64,
    pub landed_s: f64,
    pub hold_s: f64,
    /// More rocks at the centre of `rock`, by id and radius. Together they are one asteroid.
    pub parts: Vec<(&'static str, f64)>,
    /// Points, as seen from that centre, around which the rock is gone, and how far.
    pub gone: Vec<(Vec3, f64)>,
    pub bore_s: f64,
    /// Distance of a wall behind the rock, or in front of it.
    pub wall_m: Option<f64>,
    /// Times, from the start of a cut, between which the mining beam misses its rock.
    pub beam_misses_s: (f64, f64),
    /// How long each cut lasted, and for how long the beam was on the rock in all of them.
    pub cuts_s: Vec<f64>,
    pub on_rock_s: f64,
    /// How near to a ship its line has passed.
    pub beam_spared_m: f64,
    /// Rock and aim of each cut, and the time and aim of each move of the beam.
    pub cut_at: Vec<(String, Vec3)>,
    pub aims: Vec<(f64, Vec3)>,
    /// Per-laser start, aim, and stop history plus peak simultaneous lit beams.
    pub beams_started: Vec<(u64, String, Vec3)>,
    pub beams_aimed: Vec<(u64, f64, Vec3)>,
    pub beams_stopped: Vec<u64>,
    pub peak_concurrent_beams: usize,
    /// Laser IDs with no lens loaded (`list_charges` returns null loaded and empty available).
    pub lensless_lasers: HashSet<u64>,
    /// Laser IDs whose `start_mining` fails with `(code, message)`.
    pub laser_start_errors: BTreeMap<u64, (&'static str, &'static str)>,
    /// Laser IDs that report `TooHot` on `start_mining` until `time_s` reaches the given timestamp.
    pub laser_hot_until_s: BTreeMap<u64, f64>,
    /// Optional explicit reply delay (s) for `start_mining` and `stop_mining` orders.
    pub mining_order_s: Option<f64>,
    /// Timestamps (`time_s`) when each `cast_plot` command executed.
    pub cast_plot_times_s: Vec<f64>,
    /// For how long after a landing the game cannot activate a mining laser, and whether it says so by refusing
    /// `start_mining` rather than by a `beam_failed` event after it took the order.
    pub laser_settles_s: f64,
    pub refuses_at_order: bool,
    /// How often the laser was told to fire while it cooled.
    pub fired_hot: usize,
    /// Loose pieces of ore, with their units and places, and how many a cut has broken off.
    pub loose: Vec<(String, f64, Vec3)>,
    /// Extra objects returned by `list_nearby` (for example nearby structures in tests).
    pub extra_nearby: Vec<Value>,
    /// Where a rift is that the ship's extractor works at, and how much Crude Matter that has brought aboard.
    pub rift: Option<Vec3>,
    pub crude: f64,
    pub broken_off: usize,
    /// The piece on the harpoon, and since when. Every one that was, in order.
    reel: Option<(String, f64)>,
    /// Whether a later `take` allows earlier in-flight reels to finish concurrently.
    pub concurrent_reels: bool,
    reels: Vec<(String, f64)>,
    /// Whether removing a reeled loose piece emits an `object_removed` event with its `ball_id`.
    pub emit_object_removed: bool,
    removed_ids: Vec<String>,
    /// How long the game takes to reel one in.
    pub reel_s: f64,
    pub taken: Vec<String>,
    /// Timestamp (s) when each `take` order arrived.
    pub taken_times_s: Vec<(String, f64)>,
    /// Timestamp (s) when each loose piece finished reeling and left space.
    pub reeled_times_s: Vec<(String, f64)>,
    /// Pieces taken while at least one mining beam was lit, and pieces that arrived in cargo while lit.
    pub taken_while_lit: Vec<String>,
    pub reeled_while_lit: Vec<String>,
    /// Units of ore aboard, and how many more fit in.
    pub aboard: f64,
    pub ore_room: f64,
    /// Whether the box that tells of a full hold is open.
    pub full_box: bool,
    /// Optional custom `(prompt_id, text)` payload for the next `prompt_opened` event.
    foreign_prompt: Option<(&'static str, &'static str)>,
    /// Whether the client draws the game world: "on", "off", or "always" when it refuses to stop. The daemon is told
    /// to stop it unless this is empty.
    pub drawing: &'static str,
    /// Centre and radius of a stargate to SYS-B, system 30,000,002.
    pub gate: Option<(Vec3, f64)>,
    /// How far from the gate a cast to it comes down.
    pub gate_landing_m: f64,
    /// The outside temperature that quotes tell for the landing.
    pub landing_k: Option<f64>,
    /// Optional landing spread in metres returned by `get_cast_quote` (defaults to 8.2 m).
    pub landing_spread_m: Option<f64>,
    /// Optional verbatim `get_cast_quote` reply returned instead of the synthetic quote.
    pub cast_quote_override: Option<Value>,
    /// Optional explicit `castable` flag returned by `get_cast_quote` (defaults to `true`;
    /// set to `Some(false)` to simulate a walled/shielded/pre-refuel ship whose quote still
    /// reports `landing_spread` and `reaches`).
    pub quote_castable: Option<bool>,
    /// Optional explicit `arrival` probability returned by `get_cast_quote`.
    pub quote_arrival: Option<f64>,
    /// Optional explicit `miss_chance` probability returned by `get_cast_quote`.
    pub quote_miss_chance: Option<f64>,
    /// When the ship was sent through the gate.
    pub jumped_s: Option<f64>,
    /// How long each of the next orders to jump is held until it is refused, because SYS-B still loads.
    pub gate_loads_s: VecDeque<f64>,
    /// The ship the pilot sits in, and another of theirs beside it.
    pub ship: OwnShip,
    /// Every name that the ship was given, and when.
    pub names: Vec<(f64, String)>,
    /// What some of the `players` call their ships.
    pub called: Vec<(&'static str, &'static str)>,
    /// Who owns some of the `players` (ball_id -> owner name).
    pub owned: Vec<(&'static str, &'static str)>,
    /// Those of the `players` whose ships nobody flies.
    pub adrift: Vec<&'static str>,
    pub other_ship: Option<OwnShip>,
    /// When the pilot changes ships by hand.
    pub boards_s: Vec<f64>,
    /// Until when the game does not tell the fuel level, because the pilot has just changed ships.
    fuel_unknown_s: f64,
    /// How often something was asked of a module that is not on this ship.
    pub strange_modules: usize,
    /// Name of each player ship around, where it is at the start, and its velocity, which the game does
    /// not give.
    pub players: Vec<(&'static str, Vec3, Vec3)>,
    /// The members of the ship's tribe. `None` for one of the game's own, which has no list of them.
    pub tribe: Option<Vec<&'static str>>,
    /// Whether the list of them leaves out the ship's own pilot, whom it names besides them otherwise.
    pub leaves_us_out: bool,
    /// The kind of each raider around, like `players`.
    pub raiders: Vec<(&'static str, Vec3, Vec3)>,
    /// Names of those who shoot at the ship.
    pub attackers: Vec<&'static str>,
    /// One of the `players` who hunts the ship by the hunter rules, and flies their ship by them.
    pub hunter: Option<Box<GameHunter>>,
    /// Who of them all the game lists without details, as it does with some for a few seconds.
    pub untold: Option<&'static str>,
    /// Control file in which someone asks for a stop as soon as a Leap engages.
    pub stop_file: Option<std::path::PathBuf>,
    /// Something else that happens at this time.
    pub then: Option<(f64, Box<dyn FnOnce()>)>,
    /// What else changes in the game, and when.
    pub later: Changes,
    /// How long after each of the next landings of the ship a "Follower" comes down 40 km beside it.
    pub followed_after_s: VecDeque<f64>,
    /// How long after each of the next landings of the ship an unidentified signature appears 100 km off.
    pub sig_followed_after_s: VecDeque<f64>,
    /// Active signatures returned by `list_signatures` as `(title, world_position, blur_radius_m)`.
    pub signatures: Vec<(&'static str, Vec3, f64)>,
    /// Other objects, those named after a rock being more rocks: id, centre and radius. Events that are still
    /// to come.
    pub others: Vec<(&'static str, Vec3, f64)>,
    pub news: Vec<(f64, &'static str)>,
    /// More rocks that stand in the ship's way: centre and radius. The game lists none of them.
    pub rubble: Vec<(Vec3, f64)>,
    /// When the ship is locked and hit, and the damage. The game tells the daemon's `signals` of that
    /// and of each landing.
    pub hits: Vec<(f64, f64)>,
    pub signals: Arc<EventSignals>,
    pub repair_unit: Option<RepairUnit>,
    pub shield: Option<Shield>,
    /// Whether the ship is without power, as when its breaker has tripped, and what the game refuses for now.
    pub is_dark: bool,
    pub refuses: &'static [&'static str],
    /// What an Armilla among the `raiders` brings to the pilot's shell. Without it, one does nothing.
    pub corruption: Option<Corruption>,
    /// Sunlight that heats the ship. Without it, the ship has the fixed temperatures above.
    pub sunlight: Option<Sunlight>,
    /// How long requests may wait for room in all before the test fails. With more than usual, a Leap may wait too.
    pub may_wait_s: f64,
    /// A gun on the ship, with NPC ships around, a second one, and optional extra guns (e.g. 5 Cutting Lasers).
    pub gun: Option<Gun>,
    pub second_gun: Option<Gun>,
    pub extra_guns: Vec<Gun>,
    /// Optional cap on simultaneously firing beam weapons (returns `game_error: refused` above cap).
    pub max_concurrent_beams: Option<usize>,
    pub npcs: Vec<Npc>,
    /// Time from which on the game answers nothing, and how long the client waits for the first answer.
    pub mute_s: f64,
    gives_up_after: Option<Duration>,
    /// How much longer it takes for an order on the hold.
    pub hold_slow_s: f64,
    /// Whether the client holds back all other orders until that one is answered, as the game's does.
    pub holds_back: bool,
    /// When it has answered the last order on the hold.
    hold_free_s: f64,
    /// When the client's single command worker finishes settling the latest `stop_mining`.
    stop_mining_free_s: f64,
    /// When true, `fly_to`, `activate_module`, `cast_plot`, and `cast_commit` fail with `refused`
    /// while any mining beam is still lit (tests escape refusal fallback).
    pub refuse_leave_with_beams: bool,
    /// Optional error message returned by `activate_module` on the Leap module (for testing
    /// lasting refusals such as `LeapNeedsBooster`).
    pub leap_refusal_message: Option<String>,
    /// When the client loses the server.
    pub lost_s: f64,
    /// The phase shown while no cast is under way.
    pub phase: Option<&'static str>,
    /// Whether the game takes a commit and then does not charge.
    pub dud: bool,
    /// Place of a ship with an active Locus, and whether it is ours.
    pub locus: Option<(Vec3, bool)>,
    pub laid: LaidCasts,
    pub printer: Rc<RefCell<Printer>>,
    pub refiner: Option<Refiner>,
    /// Times after `jumped_s` of the steps of a jump, as in `JUMP_S`.
    pub jump_times: [f64; 4],
    pub gear: Vec<(u64, &'static str)>,
    plotted: Option<Plot>,
    /// Where the ship was as it plotted the cast to a point that is under way.
    cast_from: Option<Vec3>,
    /// The way that the last plotted cast or guided flight has turned the nose to, and when it will be on it.
    cast_way: Vec3,
    lined_up_s: f64,
    /// When and where the cast under way lands.
    landing: Option<(f64, Vec3)>,
    /// How the last cast ended, and which share of its way was left when it broke.
    pub outcome: Option<&'static str>,
    short: f64,
    /// How far short of its goal each of the next casts breaks, 0 for one that gets there.
    pub breaks_short_m: VecDeque<f64>,
    /// The system the last cast came to, and the one that the cast or jump under way goes to.
    came_to: u64,
    goes_to: u64,
    /// Fitted online Cutting Laser module IDs (defaults to `[LASER_ID]`).
    lasers: Vec<u64>,
    /// Active mining beams keyed by laser module ID.
    beams: BTreeMap<u64, Beam>,
    /// When each laser's last cut ended.
    cut_s: BTreeMap<u64, f64>,
    /// Solid block counts returned by `get_rock_analysis` keyed by `ball_id` (empty disables it).
    pub rock_solid: BTreeMap<String, u64>,
    /// Rock ball IDs for which `get_rock_analysis` returns the live unanalyzed zero-solid payload
    /// (`analyzed: 0, analyzed_share: 0.0, dwell_s: 0.0, snr: 0.0, solid: 0, materials: []`).
    pub unanalyzed_rocks: HashSet<String>,
    /// Leftover 0-block zones `(centre_offset, radius_m, leftover_ball_id)` where `get_beam_state`
    /// reports `hitting: true` on `leftover_ball_id` instead of cutting the main rock.
    pub leftover_zones: Vec<(Vec3, f64, String)>,
    /// Adjacent composite fragment zones `(centre_offset, radius_m, fragment_ball_id)` where
    /// `get_beam_state` reports `hit_ball_id = fragment_ball_id` and cuts decrement that ball's
    /// `rock_solid` instead of `"rock-1"`.
    pub fragment_zones: Vec<(Vec3, f64, String)>,
    /// Aim offsets (within 10 m) where beams report `hitting: true` on the rock but `rock_solid`
    /// does not decrease (simulates a stalled cut that needs stop + relight on a fresh point).
    pub stall_aims: Vec<Vec3>,
    /// Seconds after `stop_mining` during which `get_beam_state` reports `firing: true, stopping: true`
    /// and `start_mining` refuses with `"stopping"`.
    pub beam_stopping_s: f64,
    stopping_until_s: BTreeMap<u64, f64>,
    /// Seconds of cutting on rock per solid block broken when `rock_solid` is populated.
    pub block_s: f64,
    block_progress_s: f64,
    /// Optional override for seconds of cutting per loose ore piece (defaults to `PIECE_S = 8.0`).
    pub piece_s: Option<f64>,
    /// When the last scan started, and whether it is still under way.
    scan_since_s: f64,
    /// When the ships around were last read, and the longest time of a scan or a reel without that.
    ships_read_s: f64,
    pub unread_s: f64,
    scanning: bool,
    /// How the last scan ended, and why it failed.
    scan_outcome: (&'static str, Option<&'static str>),
    /// Whether the ship has been fast since it last came to rest.
    fast: bool,
    /// Events since the last wait.
    events: Vec<&'static str>,
    guided: Option<(Vec3, f64)>,
    /// From when to when another program holds the writer lease.
    pub other_writer_s: (f64, f64),
    /// When this one was claimed, and when it was given back.
    pub leases: Vec<(f64, bool)>,
    /// Whether the last flight or Leap began under it, and so ends with it.
    leased_flight: bool,
    /// How long a flight that goes around things stands and looks round first, as beside another hull.
    pub looks_round_s: f64,
    sets_off_s: f64,
    /// How many of the next flights end where they are, because something is in the way.
    pub blocked: usize,
    /// Whether a wall stands between two places. A flight into one ends there, also one that goes around.
    pub wall: fn(Vec3, Vec3) -> bool,
    /// Optional 3D solid wall world checked continuously on every physics step and exposed via
    /// `list_collision_objects`, `get_collision_shapes`, and `look_around`.
    pub wall_world: Option<WallWorld>,
    /// Radius of the ship, as the game tells it and as it meets `wall_world`. Merged Sections make it larger.
    pub hull_m: f64,
    /// Number of continuous swept-hull wall collisions recorded against `wall_world`.
    pub wall_hits: usize,
    /// Recorded wall collisions: `(time_s, position, penetration_m)`.
    pub wall_hit_locations: Vec<(f64, Vec3, f64)>,
    /// Minimum surface clearance (m) observed from the ship centre to any `wall_world` slab.
    pub min_wall_clearance_m: f64,
    /// Time from one reply of a batch to the next.
    pub reply_gap_s: f64,
    /// Speed below which the game calls a flight over that brakes into its end. The ship then goes on for up
    /// to 2 s times that speed.
    pub arrives_mps: f64,
    /// Whether something stands between a ship and a rock, given by their places, so that the game does not list it.
    pub hides: fn(Vec3, Vec3) -> bool,
    /// Whether the game goes on looking for a way around the wall instead of ending the flight there.
    pub wanders: bool,
    /// Whether the last flight goes around what is in its way.
    pub goes_around: bool,
    last_end: Value,
    wire: Wire,
    /// Whether the ship has no online Cast Vector Controller (`get_cast_quote` and `cast_plot` refuse).
    pub no_cast_drive: bool,
    /// Optional distance-proportional landing spread (m per Gm of cast distance) reported by `get_cast_quote`.
    pub spread_per_gm_m: Option<f64>,
    /// The clock at `time_s`.
    clock: Instant,
}

/// Returns `(module_id, type_name)` booster entries whose `wire::parse_fitted_modules` estimated
/// Leap speed matches `leap_mps`.
fn boosters_for_leap_speed(leap_mps: f64) -> Vec<(u64, &'static str)> {
    if leap_mps >= 5_500.0 {
        vec![(103, "Leap Twin Booster"), (104, "Leap Twin Booster")]
    } else if leap_mps >= 3_200.0 {
        vec![(103, "Leap Twin Booster")]
    } else if leap_mps >= 1_500.0 {
        vec![(103, "Leap Booster"), (104, "Leap Booster")]
    } else if leap_mps > 0.0 {
        vec![(103, "Leap Booster")]
    } else {
        Vec::new()
    }
}

/// The modules of the ship, which are all online.
fn fitted_with_boosters(leap_mps: f64, lasers: &[u64], more: &[(u64, &str)]) -> Vec<Value> {
    let mut modules: Vec<(u64, &str)> = vec![(LEAP_ID, "Leap")];
    modules.extend(boosters_for_leap_speed(leap_mps));
    modules.extend([
        (SCANNER_ID, "Directional Scanner"),
        (110, "Gravity Sensor"),
    ]);
    for &id in lasers {
        modules.push((id, "Cutting Laser"));
    }
    let online = |(id, name)| json!({"module_id": id, "type_name": name, "online": true, "slot_online": true});
    modules.iter().chain(more).copied().map(online).collect()
}

/// The modules of the ship, which are all online.
fn fitted(more: &[(u64, &str)]) -> Vec<Value> {
    fitted_with_boosters(6_996.0, &[LASER_ID], more)
}

fn abilities_for_leap_speed(leap_mps: f64) -> Value {
    let mut mods = vec![json!({
        "module_id": LEAP_ID,
        "name": "Leap",
        "online": true,
        "abilities": [
            {"ability": "activate_effect", "commands": ["activate_module"], "usable": leap_mps > 0.0}
        ]
    })];
    for (id, name) in boosters_for_leap_speed(leap_mps) {
        mods.push(json!({"module_id": id, "name": name, "online": true, "abilities": []}));
    }
    json!({"ship_powered": true, "modules": mods})
}

/// How long a cast over so many metres charges.
fn charge_s(distance_m: f64) -> f64 {
    let ends = CHARGES_S.windows(2).find(|ends| distance_m < ends[1].0).unwrap_or(&CHARGES_S[CHARGES_S.len() - 2..]);
    let [(from_m, from_s), (to_m, to_s)] = [ends[0], ends[1]];
    from_s + (to_s - from_s) * ((distance_m / from_m).ln() / (to_m / from_m).ln()).clamp(0.0, 1.0)
}

impl LeapGame {
    /// A worn ship that rests in shade with fuel in its hold, and a new one beside it that has nothing
    /// fitted and an empty hold.
    pub async fn with_two_ships() -> Self {
        let mut game = Self::new([502_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        game.rock = Some(([500_000.0, 0.0, 0.0], 1_000.0));
        game.ship.hull_damage = 65.3;
        let fuel = json!({"type_id": 98666, "type_name": "D1 Fuel", "quantity": 16_000.0});
        game.mock.set_default("list_cargo", json!({"items": [fuel]}));
        for command in ["list_abilities", "list_modules", "list_cargo"] {
            game.ship.says.push((command, game.mock.call(command, json!({})).await.unwrap()));
        }
        let bare = json!({"ship_powered": true, "modules": []});
        let says = vec![
            ("list_abilities", bare.clone()),
            ("list_modules", bare),
            ("list_cargo", json!({"items": []})),
        ];
        game.other_ship = Some(OwnShip {
            id: "ship-2",
            item_id: 2,
            solar_system_id: SYS_A,
            hull_damage: 0.0,
            internal_k: 40.0,
            says,
        });
        game
    }

    /// A ship at rest at `position`, its nose `off_deg` degrees away from `target`.
    pub fn new(position: Vec3, target: Vec3, off_deg: f64) -> Self {
        let line = normalize(sub(target, position)).unwrap();
        let side = normalize(cross(line, [0.0, 1.0, 0.0]))
            .or_else(|| normalize(cross(line, [0.0, 0.0, 1.0])))
            .unwrap();
        let off = off_deg.to_radians();
        let mut mock = MockClient::new();
        mock.set_default(
            "get_shell_status",
            json!({"shell_points": 2.0, "shell_points_cap": 100.0}),
        );
        for (command, reply) in [
            ("list_ships", json!({"ships": []})),
            ("get_dock_status", json!({"docked": false, "docking_mode": false})),
            ("list_cargo", json!({"items": []})),
            ("list_charges", json!({"loaded": {"type_name": "Lens"}, "available": []})),
            ("get_collision_shapes", json!({"shapes": []})),
            ("list_landmarks", json!({"landmarks": [{"kind": "Sun", "position": [0.0, 0.0, 0.0]}]})),
            ("list_abilities", json!({"ship_powered": true, "modules": [
                {"module_id": LEAP_ID, "name": "Leap", "online": true, "abilities": [
                    {"ability": "activate_effect", "commands": ["activate_module"], "usable": true}
                ]},
                {"module_id": 103, "name": "Leap Twin Booster", "online": true, "abilities": []},
                {"module_id": 104, "name": "Leap Twin Booster", "online": true, "abilities": []}
            ]})),
            ("list_modules", json!({"modules": fitted(&[])})),
        ] {
            mock.set_default(command, reply);
        }
        let ship = OwnShip {
            id: "self-1",
            item_id: 1,
            solar_system_id: SYS_A,
            hull_damage: 0.0,
            internal_k: 150.0,
            says: Vec::new(),
        };
        Self {
            mock,
            time_s: 0.0,
            position,
            velocity: [0.0; 3],
            nose: add(scale(line, off.cos()), scale(side, off.sin())),
            up: UP,
            throttle: 0.0,
            in_front: None,
            spin: [0.0; 3],
            flyer: None,
            turns: [0.0; 2],
            assisted: true,
            steered_to: line,
            leap_mps: 6_996.0,
            cruise_mps: 77.7,
            mass_kg: 1_750_000.0,
            across_drag: 1.0,
            inertia_times: 1.0,
            late_reply_s: 0.0,
            pushes_on_s: 0.0,
            engaged_s: 0.19,
            released_s: 0.0,
            release_at_s: None,
            lost_releases: 0,
            turn_share: 1.0,
            release_reply_s: None,
            capacitor_mj: 250.0,
            capacitor_capacity_mj: 250.0,
            leap_drain_mw: ghost_world::leap::DEFAULT_LEAP_CAP_DRAIN_MW,
            generator_mw: 16.6,
            held: false,
            rock: None,
            rock_hull: None,
            tells_hull: true,
            sunny_k: 505.0,
            sun_k: 560.0,
            shade_k: 2.7,
            keyed_s: None,
            keys_dead: false,
            taken_in_hand: 0,
            engaged: Vec::new(),
            released: Vec::new(),
            most_leaps: usize::MAX,
            stops: 0,
            refused_flights: 0,
            flown_from: Vec::new(),
            longest_flight_m: 0.0,
            fuel_kg: 900.0,
            tank_kg: f64::INFINITY,
            hold_kg: 0.0,
            stack_kg: f64::INFINITY,
            pitch: 0.0,
            yaw: 0.0,
            order_s: 0.25,
            limit_shown_s: 0.35,
            wrecks: Vec::new(),
            exchanges: Vec::new(),
            hidden: Vec::new(),
            veiled: Vec::new(),
            on_loot: None,
            fleeting: Vec::new(),
            scan_reach_m: f64::INFINITY,
            scans_fail_from_s: f64::INFINITY,
            scans_refused: None,
            scans: Vec::new(),
            looted: Vec::new(),
            sealed: Vec::new(),
            emptied_s: EMPTIED_S,
            emptying: Vec::new(),
            bulky: Vec::new(),
            loot_mps: f64::INFINITY,
            looted_mps: Vec::new(),
            room_m3: None,
            junk: Vec::new(),
            thrown_s: Vec::new(),
            merges: Vec::new(),
            cans: Vec::new(),
            closest_m: f64::INFINITY,
            plots: Vec::new(),
            casts: Vec::new(),
            aborts: 0,
            came_near_m: f64::INFINITY,
            calls: HashMap::new(),
            requests: 0,
            danger: None,
            cover: None,
            cover_breaks: 1.0,
            quotes_walls: false,
            snag: None,
            carried: Vec::new(),
            beside_m: Vec::new(),
            weighs_after_s: 3.0,
            weighs_s: f64::INFINITY,
            weighed_kg: None,
            reach_m: 1.7e16,
            commit_delays_s: Vec::new(),
            too_early: 0,
            set_out_s: f64::NEG_INFINITY,
            landed_s: f64::NEG_INFINITY,
            hold_s: 6.1,
            parts: Vec::new(),
            gone: Vec::new(),
            bore_s: f64::INFINITY,
            wall_m: None,
            beam_misses_s: (f64::INFINITY, f64::INFINITY),
            cuts_s: Vec::new(),
            on_rock_s: 0.0,
            beam_spared_m: f64::INFINITY,
            cut_at: Vec::new(),
            aims: Vec::new(),
            beams_started: Vec::new(),
            beams_aimed: Vec::new(),
            beams_stopped: Vec::new(),
            peak_concurrent_beams: 0,
            lensless_lasers: HashSet::new(),
            laser_start_errors: BTreeMap::new(),
            laser_hot_until_s: BTreeMap::new(),
            mining_order_s: None,
            cast_plot_times_s: Vec::new(),
            laser_settles_s: 0.0,
            refuses_at_order: false,
            fired_hot: 0,
            ship,
            names: Vec::new(),
            called: Vec::new(),
            owned: Vec::new(),
            adrift: Vec::new(),
            other_ship: None,
            boards_s: Vec::new(),
            fuel_unknown_s: f64::NEG_INFINITY,
            strange_modules: 0,
            loose: Vec::new(),
            extra_nearby: Vec::new(),
            rift: None,
            crude: 0.0,
            broken_off: 0,
            reel: None,
            concurrent_reels: false,
            reels: Vec::new(),
            emit_object_removed: true,
            removed_ids: Vec::new(),
            reel_s: REEL_S,
            taken: Vec::new(),
            taken_times_s: Vec::new(),
            reeled_times_s: Vec::new(),
            taken_while_lit: Vec::new(),
            reeled_while_lit: Vec::new(),
            aboard: 0.0,
            ore_room: f64::INFINITY,
            full_box: false,
            foreign_prompt: None,
            drawing: "",
            gate: None,
            jumped_s: None,
            gate_loads_s: VecDeque::new(),
            gate_landing_m: 60_000.0,
            landing_k: None,
            landing_spread_m: None,
            cast_quote_override: None,
            quote_castable: None,
            quote_arrival: None,
            quote_miss_chance: None,
            players: Vec::new(),
            tribe: None,
            leaves_us_out: false,
            raiders: Vec::new(),
            attackers: Vec::new(),
            hunter: None,
            untold: None,
            stop_file: None,
            then: None,
            later: Vec::new(),
            followed_after_s: VecDeque::new(),
            sig_followed_after_s: VecDeque::new(),
            signatures: Vec::new(),
            others: Vec::new(),
            news: Vec::new(),
            rubble: Vec::new(),
            hits: Vec::new(),
            signals: EventSignals::new(),
            repair_unit: None,
            shield: None,
            is_dark: false,
            refuses: &[],
            corruption: None,
            sunlight: None,
            may_wait_s: NO_ROOM_S,
            gun: None,
            second_gun: None,
            extra_guns: Vec::new(),
            max_concurrent_beams: None,
            npcs: Vec::new(),
            mute_s: f64::INFINITY,
            gives_up_after: Some(Duration::from_secs(45)),
            hold_slow_s: 0.0,
            holds_back: true,
            hold_free_s: 0.0,
            stop_mining_free_s: 0.0,
            refuse_leave_with_beams: false,
            leap_refusal_message: None,
            lost_s: f64::INFINITY,
            phase: None,
            dud: false,
            locus: None,
            laid: LaidCasts {
                torches: 0,
                lays: 3,
                scatter_m: 1.3e12,
                distance_m: None,
                quote_charge_need_mj: None,
                torch_capacity_mj: 138.0,
                deploy_error: None,
                settled_s: 0.0,
                sizes: ["8,000 LS", "50,000.5 LS"],
                visited: true,
                by_gates: true,
                star: [0.0, 0.0, 1.0],
                hulls: Vec::new(),
                fails: None,
                misses: 0,
                out_there: |_, _| None,
                unread: "",
                laid: Vec::new(),
            },
            printer: Rc::default(),
            refiner: None,
            jump_times: JUMP_S,
            gear: Vec::new(),
            plotted: None,
            cast_from: None,
            cast_way: [0.0; 3],
            lined_up_s: 0.0,
            landing: None,
            outcome: None,
            short: 0.0,
            breaks_short_m: VecDeque::new(),
            came_to: SYS_A,
            goes_to: SYS_A,
            lasers: vec![LASER_ID],
            beams: BTreeMap::new(),
            cut_s: BTreeMap::new(),
            rock_solid: BTreeMap::new(),
            unanalyzed_rocks: HashSet::new(),
            leftover_zones: Vec::new(),
            fragment_zones: Vec::new(),
            stall_aims: Vec::new(),
            beam_stopping_s: 0.0,
            stopping_until_s: BTreeMap::new(),
            block_s: 4.0,
            block_progress_s: 0.0,
            piece_s: None,
            scan_since_s: f64::NEG_INFINITY,
            ships_read_s: 0.0,
            unread_s: 0.0,
            scanning: false,
            scan_outcome: ("", None),
            fast: false,
            events: Vec::new(),
            guided: None,
            other_writer_s: (f64::INFINITY, f64::INFINITY),
            leases: Vec::new(),
            leased_flight: false,
            looks_round_s: 0.0,
            sets_off_s: 0.0,
            blocked: 0,
            wanders: false,
            wall: |_, _| false,
            wall_world: None,
            hull_m: HULL_M,
            wall_hits: 0,
            wall_hit_locations: Vec::new(),
            min_wall_clearance_m: f64::INFINITY,
            reply_gap_s: 0.0,
            arrives_mps: 0.0,
            hides: |_, _| false,
            goes_around: false,
            last_end: Value::Null,
            wire: Wire::default(),
            no_cast_drive: false,
            spread_per_gm_m: None,
            clock: Instant::now(),
        }
    }

    /// Sets the ship's Leap speed and updates `list_modules` and `list_abilities` so the fitted
    /// Leap Boosters match the speed the simulator flies at from the very first Leap.
    pub fn set_leap_speed(&mut self, leap_mps: f64) {
        self.leap_mps = leap_mps;
        self.mock.set_default("list_modules", json!({"modules": self.fitted()}));
        self.mock.set_default("list_abilities", abilities_for_leap_speed(leap_mps));
    }

    /// A ship at rest in the sun, hot and without a cast drive, with a rock 2 km off that gives shade 30 m wide.
    pub fn with_small_rock() -> Self {
        let mut game = Self::new([500_000.0, 0.0, 0.0], [500_000.0, 0.0, 9e4], 0.0);
        (game.rock, game.rock_hull) = (Some(([500_000.0, 0.0, 2_000.0], 60.0)), Some(([0.0; 3], 15.0)));
        game
    }

    /// The same, but what casts the shadow of the rock is not where its centre is, and the game does not tell.
    pub fn with_deceptive_rock() -> Self {
        let mut game = Self::with_small_rock();
        (game.rock_hull, game.tells_hull) = (Some(([0.0, 300.0, 0.0], 60.0)), false);
        game
    }

    /// Leaves the ship with nothing but its Thruster, as a new one is.
    pub fn strip(&mut self) {
        let thruster = json!({"module_id": 101, "type_name": "Thruster", "online": true, "abilities": []});
        for command in ["list_modules", "list_abilities"] {
            let modules = json!({"ship_powered": true, "modules": [thruster]});
            self.mock.set_default(command, modules);
        }
    }

    /// Fits a Railgun that fires with `command`.
    pub fn fit_railgun(&mut self, command: &str) {
        if command == "fire_weapon" {
            self.gun = Some(Gun { online_s: 0.0, ..Gun::default() });
            return;
        }
        self.mock.set_default("list_modules", json!({"modules": fitted(&[(RAILGUN_ID, "Railgun")])}));
        let slots = [(LEAP_ID, "activate_module"), (RAILGUN_ID, command)].map(|(id, command)| {
            json!({"module_id": id, "online": true, "abilities": [
                {"ability": "activate_effect", "commands": [command], "usable": true}
            ]})
        });
        self.mock.set_default("list_abilities", json!({"ship_powered": true, "modules": slots}));
    }

    pub fn fit_cast_gear(&mut self) {
        self.gear = vec![(107, "Torchlighter"), (108, "Cast Torch")];
        self.mock.set_default("list_modules", json!({"modules": self.fitted()}));
    }

    /// Fits an extractor, and has a rift at this place.
    pub fn fit_extractor(&mut self, rift: Vec3) {
        self.rift = Some(rift);
        self.gear.push((EXTRACTOR_ID, "Crude Matter Extractor"));
        self.mock.set_default("list_modules", json!({"modules": self.fitted()}));
    }

    pub fn fit_lasers(&mut self, ids: &[u64]) {
        self.lasers = ids.to_vec();
        self.mock.set_default("list_modules", json!({"modules": self.fitted()}));
    }

    /// Opens a full-hold prompt box from an unrelated order (e.g. a machine collect) at the current time.
    pub fn open_foreign_prompt(&mut self, prompt_id: &'static str, text: &'static str) {
        self.foreign_prompt = Some((prompt_id, text));
        self.full_box = true;
        self.events.push("prompt_opened");
    }

    /// Puts out every beam without an event.
    pub fn drop_beams(&mut self) {
        self.beams.clear();
    }

    pub fn active_beams(&self) -> usize {
        self.beams.len()
    }

    fn laser_is_cooling(&self, id: u64) -> bool {
        self.cut_s.get(&id).is_some_and(|&t| self.time_s < t + LASER_COOLS_S)
    }

    pub fn fitted(&self) -> Vec<Value> {
        fitted_with_boosters(self.leap_mps, &self.lasers, &self.gear)
    }

    pub fn leaping(&self) -> bool {
        self.engaged.len() > self.released.len()
    }

    pub fn hull_damage(&self) -> f64 {
        let hits = self.hits.iter().filter(|hit| hit.0 < self.time_s + STEP_S / 2.0);
        let repaired = self.repair_unit.as_ref().map_or(0.0, |unit| unit.repaired);
        self.ship.hull_damage + hits.map(|hit| hit.1).sum::<f64>() - repaired
    }

    /// Ends the run that is due to end, and begins the next one.
    fn run_repair_unit(&mut self) {
        let damage = self.hull_damage();
        let Some(unit) = &mut self.repair_unit else { return };
        if unit.ends_s.take_if(|at| self.time_s >= *at).is_some() {
            unit.repaired += damage.min(RUN_HP);
        }
        unit.is_on &= unit.ends_s.is_some() || self.capacitor_mj >= RUN_MJ;
        if unit.is_on && unit.ends_s.is_none() {
            self.capacitor_mj -= RUN_MJ;
            unit.runs.push(self.time_s);
            unit.ends_s = Some(self.time_s + RUN_S);
        }
    }

    pub fn is_shielded(&self) -> bool {
        self.shield.as_ref().is_some_and(|shield| shield.holds(self.time_s))
    }

    /// Lowers the shield, as another program or the pilot does.
    pub fn lower_shield(&mut self) {
        self.shield = Some(Shield { is_up: false, since_s: self.time_s });
    }

    /// Stops the shield for lack of power, as the game does by itself, and tells so.
    pub fn stop_shield(&mut self) {
        self.lower_shield();
        let text = "Activation stopped - Insufficient PowerGrid: Displacement Shield";
        self.signal("game_message", json!({"kind": "notify", "text": text}));
    }

    fn shield_reply(&mut self, command: &str, args: &Value) -> Option<Result<Value>> {
        let is_up = command == "activate_module";
        if !(is_up || command == "deactivate_module") || args["module_id"] != SHIELD_ID {
            return None;
        }
        let (now_s, is_taken) = (self.time_s, self.taken());
        let shield = self.shield.as_mut()?;
        if is_up == shield.is_up || is_up && shield.cools(now_s) {
            return Some(Err(anyhow!(GameError::new(-32000, "game_error", "The game refused it"))));
        }
        // The game takes the order also while it holds the ship after a landing, but then nothing comes of it.
        if !is_taken {
            *shield = Shield { is_up, since_s: now_s };
        }
        Some(Ok(json!({"active": shield.is_up, "issued": true, "module_id": SHIELD_ID, "pending": false})))
    }

    /// How fast the ship can fly now without a Leap.
    fn cruises_at_mps(&self) -> f64 {
        if self.is_dark || self.is_shielded() { 0.0 } else { self.cruise_mps }
    }

    fn repair_reply(&mut self, command: &str, args: &Value) -> Option<Result<Value>> {
        let unit = self.repair_unit.as_ref()?;
        let shows_run = unit.ends_s.is_some() && self.time_s >= unit.on_since_s + RUNS_SHOWN_S;
        match command {
            "list_abilities" | "list_modules" => {
                let mut told = self.mock.answer(command, args.clone()).unwrap();
                let name = "Section Repair Unit (SRU)";
                told["modules"].as_array_mut().unwrap().push(json!({
                    "module_id": REPAIR_ID, "name": name, "type_name": name, "online": true, "slot_online": true,
                    "abilities": [
                        {"ability": "activate_effect", "commands": ["activate_module"], "usable": !shows_run},
                        {"ability": "deactivate_effect", "commands": ["deactivate_module"], "usable": shows_run},
                    ]
                }));
                Some(Ok(told))
            }
            "activate_module" | "deactivate_module" if args["module_id"] == REPAIR_ID => {
                assert!(!self.leaping(), "{command} of the repair unit in the middle of a Leap at {:.1} s", self.time_s);
                let is_on = command == "activate_module";
                if !is_on && !shows_run {
                    return Some(Err(anyhow!(GameError::new(-32000, "game_error", "The module is not active"))));
                }
                // The game takes the order also while it holds the ship after a landing, and behind a shield, but then
                // nothing comes of it.
                let (is_on, now) = (is_on && !self.taken() && !self.is_shielded(), self.time_s);
                let unit = self.repair_unit.as_mut()?;
                (unit.is_on, unit.on_since_s) = (is_on, if is_on { now } else { unit.on_since_s });
                self.run_repair_unit();
                let runs = self.repair_unit.as_ref()?.ends_s.is_some();
                let note = (!runs).then_some("its slot does not show it running");
                Some(Ok(json!({"active": runs, "issued": true, "pending": false, "note": note})))
            }
            _ => None,
        }
    }

    /// Lets an Armilla hit the ship from nearby, and Corruption rise, drain and injure the pilot's shell.
    fn corrupt(&mut self) {
        let hits = |(kind, place)| kind == "Armilla" && norm(sub(place, self.position)) < ARMILLA_HITS_M;
        let is_beside = self.now_at(&self.raiders).any(hits);
        let (now_s, Some(shell)) = (self.time_s, &mut self.corruption) else { return };
        let (was, is_hit) = (shell.risen, is_beside && now_s >= shell.shoots_s);
        if is_hit {
            (shell.shoots_s, shell.rises_until_s) = (now_s + ARMILLA_EVERY_S, now_s + RISES_ON_S);
            self.ship.hull_damage += ARMILLA_HP;
        }
        let change = if now_s < shell.rises_until_s { RISES_PER_S } else { -DRAINS_PER_S };
        shell.risen = (was + change * STEP_S).clamp(0.0, 1.0);
        let is_full = shell.risen >= 1.0;
        let triggers = is_full && shell.takes_s.is_none();
        if triggers {
            shell.takes_s = Some(now_s + 2.0);
        }
        shell.takes_s = shell.takes_s.filter(|_| shell.risen > 0.0);
        let takes = shell.takes_s.is_some_and(|at_s| now_s >= at_s);
        if takes {
            shell.takes_s = Some(now_s + if is_full { 3.0 } else { 24.0 });
        }
        let injures = takes && !shell.is_kept_off(now_s);
        shell.points += if injures { 10.0 } else { 0.0 };
        assert!(shell.points < 100.0, "Corruption kills the pilot at {now_s:.1} s");
        let (risen, points) = (shell.risen, shell.points);
        if is_hit {
            self.tell_of_hit("42 from Armilla - Hits");
        }
        let effect = json!({"key": "feralization", "name": "Corruption", "grace": risen});
        for (name, is_so) in [
            ("status_effect_armed", was == 0.0 && risen > 0.0),
            ("status_effect_triggered", triggers),
            ("status_effect_disarmed", was > 0.0 && risen == 0.0),
        ] {
            if is_so {
                self.signal(name, effect.clone());
            }
        }
        if injures {
            self.signal("shell_injured", json!({"shell_points": points, "shell_points_cap": 100.0}));
        }
    }

    /// Lets the sunlight act on the ship, and asks for a stop once the ship rests at the goal or its pilot is dead.
    fn heat_up(&mut self) {
        let (is_at_rest, position) = (!self.leaping() && norm(self.velocity) < 5.0, self.position);
        let Some(sunlight) = &mut self.sunlight else { return };
        sunlight.heat(position, STEP_S);
        let Some((goal, near_m, control)) = &sunlight.goal else { return };
        let is_there = is_at_rest && norm(sub(*goal, position)) < *near_m;
        if sunlight.ended_s.is_none() && (is_there || sunlight.is_deadly()) {
            sunlight.ended_s = Some(self.time_s);
        }
        // Heat goes on injuring the pilot for a while in shade.
        if sunlight.ended_s.is_some() && !sunlight.told_to_stop && (!sunlight.injures || sunlight.is_deadly()) {
            sunlight.told_to_stop = true;
            gmind_spec::daemon_core::write_stop_request(control, "test").unwrap();
        }
    }

    fn sunlight_reply(&self, command: &str) -> Option<Result<Value>> {
        let sunlight = self.sunlight.as_ref()?;
        match command {
            "get_temperature" => Some(Ok(json!({
                "external": sunlight.external_k(self.position), "internal": sunlight.internal_k, "overheat_at": 500.0
            }))),
            "get_shell_status" => Some(Ok(json!({
                "shell_points": sunlight.injuries.floor(), "shell_points_cap": 100.0, "effects": [{
                    "key": "heat", "name": "Overheating", "armed": sunlight.grace > 0.0, "grace": sunlight.grace,
                    "immune": false, "triggered": sunlight.injures
                }]
            }))),
            _ => None,
        }
    }

    fn shell_reply(&mut self, command: &str, args: &Value) -> Option<Result<Value>> {
        let (now_s, shell) = (self.time_s, self.corruption.as_mut()?);
        match command {
            "get_shell_status" => Some(Ok(json!({"shell_points": shell.points, "shell_points_cap": 100.0, "effects": [{
                "key": "feralization", "name": "Corruption", "armed": shell.risen > 0.0, "grace": shell.risen,
                "immune": shell.is_kept_off(now_s), "triggered": shell.takes_s.is_some()
            }]}))),
            "list_cargo" if shell.inoculations > 0 => Some(Ok(json!({"items": [
                {"item_id": INOCULATION_ID, "type_name": "Psyche Inoculation", "quantity": shell.inoculations}
            ]}))),
            "use_item" if shell.inoculations > 0 && args["item_id"] == INOCULATION_ID => {
                shell.inoculations -= 1;
                shell.inoculated_s.push(now_s);
                Some(Ok(json!({"issued": true, "item_id": INOCULATION_ID, "pending": false})))
            }
            _ => None,
        }
    }

    /// A Leap and a guided flight hold it open.
    fn commanded_throttle(&self) -> f64 {
        if self.leaping() || self.flight()["flight"].is_string() { 1.0 } else { self.throttle }
    }

    /// Whether the game has the ship, as it does for a while after a landing.
    fn taken(&self) -> bool {
        self.time_s < self.landed_s + self.hold_s
    }

    /// How many of the `jump_times` have passed.
    pub fn jump_stage(&self) -> usize {
        let since = self.time_s - self.jumped_s.unwrap_or(f64::INFINITY);
        self.jump_times.iter().filter(|at| since >= **at).count()
    }

    /// The system the game names as the one the ship is in.
    pub fn system_id(&self) -> u64 {
        if self.jump_stage() > 0 { self.goes_to } else { self.ship.solar_system_id }
    }

    /// The id of the ship's ball, which is a new one after every jump.
    fn ball_id(&self) -> &'static str {
        let ids = ["self-1", "self-2", "self-3", "self-4"];
        let now = ids.iter().position(|id| *id == self.ship.id);
        now.map_or(self.ship.id, |now| ids[now + usize::from(self.jump_stage() > 2)])
    }

    /// Starts a cast or a jump to a system from the one the ship is in.
    fn set_off(&mut self, to: u64, jump_times: [f64; 4]) {
        if self.jump_stage() > 2 {
            (self.ship.id, self.ship.solar_system_id) = (self.ball_id(), self.system_id());
        }
        let leaves = to != self.ship.solar_system_id || to == BEYOND;
        (self.goes_to, self.jump_times) = (to, jump_times);
        self.jumped_s = leaves.then_some(self.time_s);
    }

    /// The system in which a cast from laid Torches comes down. One to a point stays in this one up to its edge.
    fn laid_cast_ends(&mut self, point: Option<Vec3>) -> u64 {
        let Some(point) = point else {
            let misses = self.laid.misses > 0;
            self.laid.misses -= usize::from(misses);
            return if misses { BEYOND } else { SYS_B };
        };
        let here = self.system_id();
        let size = self.laid.sizes[usize::from(here == SYS_B)];
        let size_ls: f64 = size.trim_end_matches(" LS").replace(',', "").parse().unwrap();
        let is_inside = here != BEYOND && norm(point) < 2.5 * size_ls * 299_792_458.0;
        if is_inside { here } else { BEYOND }
    }

    /// What the ship can run into.
    fn hulls(&self) -> impl Iterator<Item = &(Vec3, f64)> {
        self.rock.iter().chain(&self.gate).chain(&self.rubble)
    }

    /// Whether something is in the line of a cast to a point, or to SYS-B.
    fn is_shut(&self, to: Option<Vec3>) -> bool {
        self.is_shut_by(to, self.cover.iter().chain(&self.gate))
    }

    fn is_shut_by<'a>(&self, to: Option<Vec3>, mut bodies: impl Iterator<Item = &'a (Vec3, f64)>) -> bool {
        let to = to.map(|to| sub(to, self.position));
        let way = to.map_or(self.laid.star, |to| normalize(to).unwrap());
        bodies.any(|(centre, radius)| {
            let from_ship = sub(*centre, self.position);
            let along = dot(from_ship, way).min(to.map_or(f64::INFINITY, norm));
            along > 0.0 && norm(sub(from_ship, scale(way, along))) < *radius
        })
    }

    fn quote_laid(&self, to: Option<Vec3>) -> Value {
        let is_shut = self.is_shut(to);
        json!({
            "arrival": if is_shut { 0.0 } else { 1.0 },
            "break_chance": is_shut.then_some(1.0),
            "break_warning": is_shut.then_some(true),
            "warning": is_shut.then_some("This cast is sure to break on the way (arrival 0.0)"),
            "castable": true, "charge_need": self.laid.quote_charge_need_mj.unwrap_or(88.8), "charge_s": 17.3, "cooldown_s": 0.0,
            "distance": self.laid.distance_m.unwrap_or(4.4e17), "fuel_kg": null, "fuel_held_kg": null, "fuel_short": false, "heat_k": 90.5,
            "heat_limit_k": 800.0, "landing_spread": self.laid.scatter_m, "limit": "charge",
            "no_generator": false, "over_capacity": false, "overcharge": 0.0, "temperature_k": 74.5,
            "reaches": {"charge": 1.3e18, "cistern": 2.6e18, "fathom": 1.2e19}, "transit_s": 15.9,
            "settle_left_s": (self.laid.settled_s - self.time_s).max(0.0), "walled": false,
            "external_k": self.landing_k.or_else(|| self.shaded().then_some(3.0)),
            "what_if_lanterns": 3, "why_not": null
        })
    }

    /// The phase of the cast and the time left in it.
    pub fn cast_phase(&self) -> Option<(&'static str, f64)> {
        let seen = self.laid.laid.last().is_none_or(|laid| self.time_s > laid.0 + LAID_SEEN_S);
        let Some((lands_s, _)) = self.landing.filter(|_| seen) else {
            return self.phase.map(|last| (last, 0.0));
        };
        let left_s = lands_s - self.time_s;
        let forms_s = if self.laid.laid.is_empty() { FORMS_S } else { laid_cast::LAID_CAST_FORMS_S };
        // How long before the landing each ends.
        let phases = [("charge", forms_s + TRANSIT_S), ("formation", TRANSIT_S), ("transit", 0.0)];
        phases.into_iter().find(|(_, end_s)| left_s > *end_s).map(|(name, end_s)| (name, left_s - end_s))
    }

    fn off_line_rad(&self) -> f64 {
        TURN_RAD_S * (self.lined_up_s - self.time_s).max(0.0)
    }

    /// Where a cast ordered with `args` comes down.
    fn cast_to(&self, args: &Value) -> Vec3 {
        if args["target_id"] == GATE_ITEM_ID {
            let (centre, radius) = self.gate.unwrap();
            let back = normalize(sub(self.position, centre)).unwrap();
            return add(centre, scale(back, radius + self.gate_landing_m));
        }
        if args["x"].is_null()
            && let Some(d) = args["distance"].as_f64()
        {
            return add(self.position, [d, 0.0, 0.0]);
        }
        ["x", "y", "z"].map(|axis| args[axis].as_f64().unwrap())
    }

    fn quote(&self, to: Vec3) -> Value {
        if let Some(ref q) = self.cast_quote_override {
            return q.clone();
        }
        let distance_m = norm(sub(to, self.position));
        let too_far = if distance_m > self.reach_m { 0.18 } else { 0.0 };
        let walls = self.gun.iter().flat_map(|gun| &gun.walls).filter(|_| self.quotes_walls);
        let breaks = if self.is_shut(Some(to)) {
            self.cover_breaks
        } else if self.is_shut_by(Some(to), walls) {
            1.0
        } else {
            too_far
        };
        json!({
            "arrival": self.quote_arrival.unwrap_or(1.0 - breaks),
            "break_chance": (breaks > 0.0).then_some(breaks),
            "break_warning": breaks > 0.1,
            "miss_chance": self.quote_miss_chance,
            "castable": self.quote_castable.unwrap_or(true), "cooldown_s": 0.0, "landing_spread": self.spread_per_gm_m.map(|per_gm| per_gm * (distance_m / 1.0e9)).or(self.landing_spread_m).unwrap_or(8.2),
            "external_k": self.landing_k.or_else(|| self.shaded().then_some(3.0)),
            "distance": distance_m, "charge_s": charge_s(distance_m),
            "fuel_kg": CAST_FUEL_KG, "fuel_held_kg": self.fuel_kg, "fuel_short": false,
            "payload_kg": self.weighed_kg.unwrap_or(self.mass_kg),
            "reaches": {"charge": 4.1e16, "fathom": self.reach_m}
        })
    }

    /// Where a plotted cast goes from where the ship is now.
    fn goal_of(&self, plot: &Plot) -> Vec3 {
        plot.from.map_or(plot.to, |from| add(plot.to, sub(self.position, from)))
    }

    fn quote_plotted(&self, plot: &Plot) -> Value {
        let to = self.goal_of(plot);
        let mut quote = self.quote(to);
        if self.is_shut_by(Some(to), self.snag.iter()) {
            (quote["arrival"], quote["break_chance"]) = (json!(0.0), json!(1.0));
        }
        quote
    }

    fn told_of(&self, plot: &Plot) -> Value {
        json!({
            "quote": self.quote_plotted(plot),
            "direction": normalize(sub(self.goal_of(plot), self.position)),
            "aligned": self.off_line_rad() <= CIRCLE_RAD,
            "off_rad": self.off_line_rad(),
            "circle_rad": CIRCLE_RAD
        })
    }

    /// How near the nearest ship is that a player flies.
    fn nearest_m(&self) -> f64 {
        let flown = self.players_now().filter(|(name, _)| !self.adrift.contains(name));
        flown.map(|(_, place)| norm(sub(place, self.position))).fold(f64::INFINITY, f64::min)
    }

    /// Those of the `ships` that a cast takes along.
    fn in_field(&self, ships: &[(&'static str, Vec3, Vec3)]) -> Vec<&'static str> {
        let near = self.now_at(ships).filter(|(_, place)| norm(sub(*place, self.position)) < FIELD_M);
        near.map(|(name, _)| name).collect()
    }

    /// Whether a mining beam is on its rock.
    fn beam_hits_for(&self, beam: Beam) -> Option<bool> {
        let (centre, radius) = beam.rock;
        let (from, to) = self.beam_misses_s;
        let sight = normalize(sub(centre, self.position)).unwrap();
        let across = |point: Vec3| sub(point, scale(sight, dot(point, sight)));
        let at = across(beam.aim(self.time_s));
        let gone = |(hole, wide): &(Vec3, f64)| norm(sub(at, across(*hole))) < *wide;
        Some(
            !(from..to).contains(&(self.time_s - beam.since_s))
                && norm(at) < radius
                && !self.gone.iter().any(gone),
        )
    }

    /// Notes how near to a ship the beam passes. One that hits nothing goes on to the end of its range.
    fn see_who_is_spared(&mut self, beam: Beam, hits: Option<bool>) {
        let to_aim = sub(add(beam.rock.0, beam.aim(self.time_s)), self.position);
        let reach_m = if hits == Some(true) { norm(to_aim) } else { self.wall_m.unwrap_or(BEAM_RANGE_M) };
        let end = add(self.position, scale(normalize(to_aim).unwrap(), reach_m));
        let ships = self.players_now().chain(self.now_at(&self.raiders));
        let beside_m = ships.map(|(_, place)| point_to_segment_distance(place, self.position, end));
        self.beam_spared_m = beside_m.fold(self.beam_spared_m, f64::min);
        assert!(self.beam_spared_m > HULL_M, "the beam touches a ship after {:.1} s", self.time_s);
    }

    /// Returns the leftover `ball_id` if `beam` currently aims into a configured 0-block leftover zone.
    fn beam_leftover_hit(&self, beam: Beam) -> Option<&str> {
        if self.leftover_zones.is_empty() {
            return None;
        }
        let (centre, _) = beam.rock;
        let sight = normalize(sub(centre, self.position)).unwrap();
        let across = |point: Vec3| sub(point, scale(sight, dot(point, sight)));
        let at = across(beam.aim(self.time_s));
        self.leftover_zones
            .iter()
            .find(|(zone, wide, _)| norm(sub(at, across(*zone))) < *wide)
            .map(|(_, _, id)| id.as_str())
    }

    /// Returns the adjacent fragment `ball_id` if `beam` aims into a configured fragment zone.
    fn beam_fragment_hit(&self, beam: Beam) -> Option<&str> {
        if self.fragment_zones.is_empty() {
            return None;
        }
        let (centre, _) = beam.rock;
        let sight = normalize(sub(centre, self.position)).unwrap();
        let across = |point: Vec3| sub(point, scale(sight, dot(point, sight)));
        let at = across(beam.aim(self.time_s));
        self.fragment_zones
            .iter()
            .find(|(zone, wide, _)| norm(sub(at, across(*zone))) < *wide)
            .map(|(_, _, id)| id.as_str())
    }

    fn beam_is_stalled(&self, beam: Beam) -> bool {
        let aim = beam.aim(self.time_s);
        self.stall_aims.iter().any(|s| norm(sub(aim, *s)) < 10.0)
    }

    /// Lets every active beam cut for one step.
    fn burn(&mut self) {
        let ids: Vec<u64> = self.beams.keys().copied().collect();
        for id in ids {
            let Some(&beam_snap) = self.beams.get(&id) else { continue };
            let hits = self.beam_hits_for(beam_snap);
            self.see_who_is_spared(beam_snap, hits);
            let leftover = self.beam_leftover_hit(beam_snap).is_some();
            let struck_ball = self
                .beam_fragment_hit(beam_snap)
                .unwrap_or("rock-1")
                .to_owned();
            let stalled = self.beam_is_stalled(beam_snap);
            let empty_solid = self.rock_solid.get(&struck_ball).copied() == Some(0);
            let Some(beam) = self.beams.get_mut(&id) else { continue };
            if std::mem::replace(&mut beam.hit, hits) != hits {
                self.events.push("beam_hit_changed");
            }
            if hits != Some(true) || leftover || empty_solid {
                continue;
            }
            beam.bored_s += STEP_S;
            let bored_at = (beam.bored_s >= self.bore_s).then_some(beam.to);
            if let Some(at) = bored_at
                && !self.gone.iter().any(|(h, _)| norm(sub(*h, at)) < 1e-6)
            {
                self.gone.push((at, HOLE_M));
            }
            if !stalled {
                if !self.rock_solid.is_empty() && self.block_s > 0.0 {
                    let prev = (self.block_progress_s / self.block_s).floor();
                    self.block_progress_s += STEP_S;
                    let next = (self.block_progress_s / self.block_s).floor();
                    if next > prev
                        && let Some(solid) = self.rock_solid.get_mut(&struck_ball)
                    {
                        *solid = solid.saturating_sub(1);
                    }
                }
                let piece_s = self.piece_s.unwrap_or(PIECE_S);
                let pieces = |on_rock_s: f64| (on_rock_s / piece_s).floor();
                if pieces(self.on_rock_s + STEP_S) > pieces(self.on_rock_s) {
                    self.broken_off += 1;
                    // A piece comes off the near side of the rock. For a ship in reach of that it lies beside the ship.
                    let (centre, radius_m) = beam.rock;
                    let away = sub(self.position, centre);
                    let from = if norm(away) - radius_m > PIECES_BESIDE_M {
                        add(centre, scale(normalize(away).unwrap(), radius_m))
                    } else {
                        self.position
                    };
                    let place = add(from, [0.0, PIECE_OFF_M, 0.0]);
                    self.loose.push((format!("piece-{}", self.broken_off), 1.0, place));
                }
                self.on_rock_s += STEP_S;
            }
        }
    }

    fn shows(&self, wreck: &(&'static str, &'static str, Vec3)) -> bool {
        let distance_m = norm(sub(wreck.2, self.position));
        let is_veiled = self.veiled.contains(&wreck.0);
        let in_view = if is_veiled || self.hidden.contains(&wreck.0) {
            let shown_s = self.time_s - self.scan_since_s - FOUND_S;
            let fleeting = self.fleeting.contains(&wreck.0).then_some(FLEETING_S);
            let shows_for_s = if is_veiled { VEILED_S } else { fleeting.unwrap_or(f64::INFINITY) };
            (!is_veiled && distance_m <= HIDDEN_SHOWN_M)
                || (distance_m <= self.scan_reach_m && (0.0..shows_for_s).contains(&shown_s))
        } else {
            distance_m <= SHOWN_M
        };
        let is_emptied = self.looted.contains(&wreck.0) && !self.bulky.contains(&wreck.0);
        in_view && self.time_s >= self.landed_s + LISTED_S[1] && !is_emptied
    }

    /// What a wreck still holds.
    fn held_by(&self, id: &str) -> Vec<Value> {
        let goods = (!self.looted.contains(&id)).then_some("Feral Data");
        let big = self.bulky.contains(&id).then_some("Emergency Container");
        goods.into_iter().chain(big).map(|kind| json!({"type_name": kind, "quantity": 1})).collect()
    }

    pub fn shaded(&self) -> bool {
        if let Some(sunlight) = &self.sunlight {
            return sunlight.shaded(self.position);
        }
        let is_behind = |centre: Vec3, radius: f64| {
            let away_from_sun = normalize(centre).unwrap();
            let from_centre = sub(self.position, centre);
            let behind = dot(from_centre, away_from_sun);
            behind > 0.0 && norm(sub(from_centre, scale(away_from_sun, behind))) < radius
        };
        norm(self.position) > COLD_BEYOND_M || self.rock.is_none_or(|(centre, radius)| {
            let (off, radius) = self.rock_hull.unwrap_or(([0.0; 3], radius));
            is_behind(add(centre, off), radius) || self.others.iter().any(|other| is_behind(other.1, other.2))
        })
    }

    /// The refusal of a claim or an act while another program holds the writer lease.
    fn busy(&self) -> Result<()> {
        let (from_s, until_s) = self.other_writer_s;
        ensure!(self.time_s < from_s || self.time_s >= until_s, "control_busy: writer lease is held by \"other\"");
        Ok(())
    }

    /// The guided flight under way, or how the last one has ended.
    fn flight(&self) -> Value {
        let all_but_there = self.guided.is_some_and(|(target, gap)| {
            norm(sub(target, self.position)) < gap + 2.0 * self.arrives_mps && norm(self.velocity) < self.arrives_mps
        });
        let last_end = if all_but_there { json!("arrived") } else { self.last_end.clone() };
        json!({"flight": self.guided.filter(|_| !all_but_there).map(|_| "fly_to"), "last_end": last_end})
    }

    fn end_flight(&mut self, why: &str) {
        if self.guided.take().is_some() {
            self.last_end = json!(why);
        }
    }

    /// Opens the throttle this far, which ends a guided flight.
    pub fn open_throttle(&mut self, throttle: f64) {
        self.end_flight("pilot took control");
        self.throttle = throttle;
    }

    /// Leaves the ship without charge from its first Leap until its second one has ended for want of it.
    pub fn starve_the_second_leap(&mut self) {
        let starve: Change = |game| game.capacitor_mj = if game.released.len() == 1 { 0.0 } else { 250.0 };
        self.later = (0..600).map(|n| (f64::from(n) / 10.0, starve)).collect();
    }

    fn finish_leap(&mut self) {
        if self.leaping() {
            self.release_at_s = None;
            self.released.push((self.time_s, self.position));
        }
    }

    fn end_leap(&mut self) {
        if !self.leaping() {
            return;
        }
        if self.lost_releases > 0 {
            self.lost_releases -= 1;
            return;
        }
        if self.released_s <= 0.0 {
            self.finish_leap();
        } else {
            self.release_at_s.get_or_insert(self.time_s + self.released_s);
        }
    }

    /// Where the game shows the ship and how fast: [`LeapGame::pushes_on_s`] after a Leap has ended, as if it had gone on
    /// along the nose until now.
    fn shown(&self) -> (Vec3, Vec3) {
        let since_s = self.released.last().map_or(f64::INFINITY, |(at, _)| self.time_s - at);
        if self.leaping() || since_s >= self.pushes_on_s {
            return (self.position, self.velocity);
        }
        let tau = self.mass_kg * 2.1e-6;
        let (drive, kept) = (scale(self.nose, self.leap_mps), (-since_s / tau).exp());
        (add(self.position, scale(drive, since_s - tau * (1.0 - kept))), add(self.velocity, scale(drive, 1.0 - kept)))
    }

    /// Flies one step by `flyer`'s rules of flight, with the keys, the Leap and the throttle that the ship holds.
    fn fly_by(&mut self, flyer: Flyer) {
        let keys = if self.keys_dead { Keys::default() } else { Keys { pitch: self.pitch, yaw: self.yaw } };
        let held = Held { keys, leap: self.leaping(), engines: self.throttle > 0.0, ..Held::default() };
        let moving = Moving { at: self.position, velocity: self.velocity, nose: self.nose, up: self.up, turns: self.turns };
        let moved = flyer.flies_at(&moving, &held, self.throttle, STEP_S);
        (self.position, self.velocity, self.nose, self.turns) = (moved.at, moved.velocity, moved.nose, moved.turns);
        self.up = moved.up;
        if self.leaping() {
            self.capacitor_mj -= self.leap_drain_mw * STEP_S;
            if self.capacitor_mj <= 0.0 {
                self.finish_leap();
            }
        }
    }

    /// The ship's top and its right, square to the nose. The keys turn it about these.
    fn top_and_right(&self) -> (Vec3, Vec3) {
        let square = |up: Vec3| normalize(cross(self.nose, up));
        let right = square(self.up).or_else(|| square(UP)).unwrap_or([1.0, 0.0, 0.0]);
        (cross(right, self.nose), right)
    }

    /// Where held yaw/pitch keys turn the nose when `self.flyer` is unset.
    fn keyed_to(&self) -> Vec3 {
        let (up, right) = self.top_and_right();
        normalize(add(scale(right, -self.yaw), scale(up, -self.pitch))).unwrap_or(self.nose)
    }

    /// Where the held yaw key turns the nose: square to it, to the left for 1.
    fn yawed_to(&self) -> Vec3 {
        scale(self.top_and_right().1, -self.yaw)
    }

    /// Turns the nose toward `line`.
    fn steer(&mut self, line: Vec3) {
        let off = dot(self.nose, line).clamp(-1.0, 1.0).acos();
        let square_to = |line: Vec3| Some(cross(self.nose, line)).filter(|axis| norm(*axis) > 1e-9);
        let axis = square_to(line).or_else(|| square_to([0.0, 1.0, 0.0])).unwrap_or([1.0, 0.0, 0.0]);
        let axis = normalize(axis).unwrap();
        let leaping = self.leaping();
        let (turn_rad_s, turn_rad_s2) = (FLIGHT_TURN_RAD_S * self.turn_share, FLIGHT_TURN_RAD_S2 * self.turn_share);
        let wanted = if leaping {
            (off / (4.0 * SPIN_FADES_S)).min(LEAP_TURN_RAD_S)
        } else {
            (2.0 * turn_rad_s2 * off).sqrt().min(turn_rad_s).min(off / SETTLES_S)
        };
        let change = sub(scale(axis, wanted), self.spin);
        let share = if leaping {
            STEP_S / SPIN_FADES_S
        } else if off < SETTLES_RAD {
            1.0
        } else {
            (turn_rad_s2 * STEP_S / norm(change).max(1e-9)).min(1.0)
        };
        self.spin = add(self.spin, scale(change, share));
        let turned = |way: Vec3| normalize(add(way, scale(cross(self.spin, way), STEP_S))).unwrap();
        (self.nose, self.up) = (turned(self.nose), turned(self.top_and_right().0));
    }

    pub fn advance(&mut self, seconds: f64) {
        let tau = self.mass_kg * 2.1e-6;
        for _ in 0..(seconds / STEP_S).round() as usize {
            self.time_s += STEP_S;
            if self.release_at_s.is_some_and(|at| self.time_s + STEP_S / 2.0 >= at) {
                self.finish_leap();
            }
            let mut push = [0.0; 3];
            let by_rules = if self.guided.is_none() && !self.assisted {
                Some(self.flyer.unwrap_or_else(|| Flyer {
                    leap_mps: self.leap_mps,
                    engine_mps: self.cruises_at_mps(),
                    tau_s: tau.max(0.5),
                    drag_aside: self.across_drag,
                    turns_rad_s: gmind_spec::helm::TURNS_RAD_S,
                    turn_lag_s: ghost_world::safety_filter::ASSEMBLY_ANGULAR_AGILITY * tau.max(0.5),
                }))
            } else {
                None
            };
            if let Some(flyer) = by_rules {
                self.fly_by(flyer);
            } else {
                self.turns = [0.0; 2];
                if self.leaping() {
                self.steer(if self.yaw == 0.0 { self.steered_to } else { self.yawed_to() });
                push = scale(self.nose, self.leap_mps);
                self.capacitor_mj -= self.leap_drain_mw * STEP_S;
                if self.capacitor_mj <= 0.0 {
                    self.finish_leap();
                }
            } else if self.guided.is_some() && self.time_s >= self.sets_off_s && self.blocked > 0 {
                self.blocked -= 1;
                self.end_flight("blocked: something is in the way");
            } else if let Some((target, gap)) = self.guided
                && self.time_s >= self.sets_off_s
            {
                let to = sub(target, self.position);
                let line = normalize(to).unwrap_or(self.nose);
                if !self.held {
                    self.steered_to = line;
                    self.steer(line);
                }
                if dot(self.nose, line) > 0.99 {
                    self.cast_way = line;
                }
                let closing = dot(self.velocity, line);
                if norm(to) <= gap.max(NEAREST_STOP_M) + closing.max(0.0) * tau / 2.0 {
                    push = scale(self.velocity, -1.0);
                    if norm(self.velocity) < 1.0 {
                        self.end_flight("arrived");
                    }
                } else if dot(self.nose, line) > 0.99 {
                    push = scale(self.nose, self.cruise_mps);
                }
            } else if self.guided.is_none() {
                if self.yaw != 0.0 || self.pitch != 0.0 {
                    self.steer(self.keyed_to());
                }
                    push = scale(self.nose, self.throttle * self.cruise_mps);
                }
            }
            if !self.leaping() {
                self.capacitor_mj = (self.capacitor_mj + 2.0 * STEP_S).min(self.capacitor_capacity_mj);
            }
            if by_rules.is_none() {
                let slows = sub(push, self.velocity);
                let across = sub(slows, scale(self.nose, dot(slows, self.nose)));
                let drag = add(slows, scale(across, self.across_drag - 1.0));
                self.velocity = add(self.velocity, scale(drag, STEP_S / tau));
                let next = add(self.position, scale(self.velocity, STEP_S));
                let wall_pen = self
                    .wall_world
                    .as_ref()
                    .and_then(|ww| {
                        let c = ww.point_clearance_m(next);
                        if c < self.min_wall_clearance_m {
                            self.min_wall_clearance_m = c;
                        }
                        ww.segment_penetrates(self.position, next, self.hull_m)
                    });
                if let Some(depth_m) = wall_pen {
                    self.wall_hits += 1;
                    if self.wall_hit_locations.len() < 16 {
                        self.wall_hit_locations.push((self.time_s, next, depth_m));
                    }
                    if self.leaping() {
                        self.released.push((self.time_s, self.position));
                    }
                    self.velocity = [0.0; 3];
                    self.end_flight("blocked: wall collision");
                } else if (self.wall)(self.position, next) {
                    assert!(!self.leaping(), "a Leap into the wall at {next:?}");
                    self.velocity = [0.0; 3];
                    if !(self.wanders && self.goes_around) {
                        self.end_flight("blocked: something is in the way");
                    }
                } else {
                    self.position = next;
                }
            }
            if !self.goes_around || self.leaping() || norm(self.velocity) > 2.0 * self.cruise_mps {
                for (centre, radius) in self.hulls() {
                    let from_centre = norm(sub(self.position, *centre));
                    assert!(
                        from_centre > *radius,
                        "ran into something at {:?} after {:.1} s, {:.0} m/s fast",
                        self.position, self.time_s, norm(self.velocity)
                    );
                }
            }
            for (centre, radius) in self.wrecks.iter().map(|wreck| (wreck.2, 0.0)).chain(self.gate) {
                self.closest_m = self.closest_m.min(norm(sub(centre, self.position)) - radius);
            }
            self.launch_slugs();
            self.hunt(STEP_S);
            self.see_npcs();
            self.run_repair_unit();
            self.corrupt();
            self.heat_up();
            self.happen();
        }
    }

    /// Brings as much of a piece aboard as fits, or tells by a box that nothing does.
    fn reeled(&mut self, id: &str) {
        let Some(piece) = self.loose.iter_mut().find(|piece| piece.0 == id && id != STUCK) else {
            return;
        };
        let units = if id == THEIRS { 0.0 } else { piece.1.min(self.ore_room) };
        piece.1 -= units;
        self.aboard += units;
        self.ore_room -= units;
        if units > 0.0 && !self.beams.is_empty() {
            self.reeled_while_lit.push(id.to_owned());
        }
        if units > 0.0 {
            self.reeled_times_s.push((id.to_owned(), self.time_s));
        }
        if units <= 0.0 && id != THEIRS {
            self.full_box = true;
            self.events.push("prompt_opened");
        }
        let before_len = self.loose.len();
        self.loose.retain(|piece| piece.1 > 0.0 && (piece.0 != id || id != THEIRS));
        if self.emit_object_removed && self.loose.len() < before_len {
            self.events.push("object_removed");
            self.removed_ids.push(id.to_owned());
        }
    }

    /// What the game does by itself, with the events that tell of it.
    fn happen(&mut self) {
        if self.exchanges.first().is_some_and(|(at, _)| self.time_s >= *at) {
            self.wrecks = self.exchanges.remove(0).1;
        }
        if let Some((_, act)) = self.then.take_if(|(at, _)| self.time_s >= *at) {
            act();
        }
        while let Some(due) = self.later.iter().position(|(at, _)| self.time_s >= *at) {
            let (_, change) = self.later.remove(due);
            change(self);
        }
        while let Some(due) = self.emptying.iter().position(|(at, _)| self.time_s >= *at) {
            let (_, id) = self.emptying.remove(due);
            let is_in_reach = |place| norm(sub(place, self.position)) <= LOOT_REACH_M;
            if self.wrecks.iter().any(|&(other, _, place)| other == id && is_in_reach(place)) {
                self.looted.push(id);
                self.junk.push(self.looted.len() as u64);
                if let Some(refiner) = &mut self.refiner {
                    refiner.debris += refiner.a_wreck;
                }
            }
        }
        let (now_s, events) = (self.time_s, &mut self.events);
        self.news.retain(|&(at, name)| {
            let to_come = at > now_s;
            events.extend((!to_come).then_some(name));
            to_come
        });
        if let Some(jumped_s) = self.jumped_s {
            let now = |at: f64| (self.time_s - jumped_s - at).abs() < STEP_S / 2.0;
            if now(self.jump_times[0]) {
                self.events.push("jumped");
                self.signal("jumped", json!({
                    "from_solar_system_id": self.ship.solar_system_id, "to_solar_system_id": self.goes_to,
                    "to_solar_system_name": if self.goes_to == BEYOND { "1234567" } else { "SYS-B" }
                }));
            } else if now(self.jump_times[2]) {
                let from_star_m = if self.goes_to == BEYOND { 1.0e9 } else { 4.0e12 };
                (self.position, self.velocity) = ([from_star_m, 0.0, 0.0], [0.0; 3]);
            }
        }
        if let Some((id, _)) = self.reel.take_if(|(_, since_s)| self.time_s >= *since_s + self.reel_s) {
            self.reeled(&id);
        }
        let now_s = self.time_s;
        let reel_s = self.reel_s;
        let mut done_reels = Vec::new();
        self.reels.retain(|(id, since_s)| {
            if now_s >= *since_s + reel_s {
                done_reels.push(id.clone());
                false
            } else {
                true
            }
        });
        for id in done_reels {
            self.reeled(&id);
        }
        if self.boards_s.first().is_some_and(|at| self.time_s >= *at) {
            self.boards_s.remove(0);
            self.change_ships();
        }
        let speed = norm(self.velocity);
        self.fast |= speed > 20.0;
        if self.fast && speed < 2.0 {
            self.fast = false;
            self.events.push("came_to_rest");
        }
        if (self.time_s - self.lost_s).abs() < STEP_S / 2.0 {
            self.phase = self.cast_phase().map(|(name, _)| name);
        }
        if self.time_s >= self.weighs_s {
            let wrecks = self.wrecks.iter().filter(|wreck| norm(sub(wreck.2, self.position)) < FIELD_M).count();
            let along = wrecks + self.in_field(&self.players).len() + self.in_field(&self.raiders).len();
            (self.weighed_kg, self.weighs_s) = (Some(self.mass_kg + OTHERS_KG * along as f64), f64::INFINITY);
        }
        if self.landing.is_some() {
            self.came_near_m = self.came_near_m.min(self.nearest_m());
        }
        if let Some((_, mut point)) = self.landing.take_if(|(at, _)| self.time_s >= *at) {
            if let Some(from) = self.cast_from.take() {
                point = add(point, sub(self.position, from));
                let bodies = self.cover.iter().chain(&self.gate).chain(&self.snag);
                let is_shut = self.is_shut_by(Some(point), bodies);
                assert!(!is_shut, "the cast broke on its way from where the ship had come to");
            }
            let near = |(locus, _): &(Vec3, bool)| norm(sub(*locus, point)) < LOCUS_REACH_M;
            let caught = self.locus.filter(near);
            if let Some((locus, _)) = caught {
                let front = normalize(sub(self.position, locus)).unwrap();
                point = add(locus, scale(front, LOCUS_FRONT_M));
            }
            let (way, short_m) = (sub(self.position, point), self.breaks_short_m.pop_front().unwrap_or(0.0));
            // A cast to another system has no way in this one that it could break on.
            self.short = if short_m > 0.0 { short_m / norm(way) } else { 0.0 };
            point = add(point, scale(way, self.short));
            let carried = self.in_field(&self.players);
            for (_, start, _) in self.players.iter_mut().filter(|ship| carried.contains(&ship.0)) {
                *start = add(*start, sub(point, self.position));
            }
            self.carried.extend(carried);
            (self.position, self.velocity) = (point, [0.0; 3]);
            if let Some(unit) = &mut self.repair_unit {
                (unit.ends_s, unit.is_on) = (None, false);
            }
            self.laid.hulls.retain(|(_, gap_m)| gap_m + HULL_M + 2.0 * PASSENGER_HULL_M < RING_M);
            if let Some(after_s) = self.followed_after_s.pop_front() {
                let comes: Change = |game| {
                    game.players.push(("Follower", add(game.position, [0.0, 40_000.0, 0.0]), [0.0; 3]));
                };
                self.later.push((self.time_s + after_s, comes));
            }
            if let Some(after_s) = self.sig_followed_after_s.pop_front() {
                let comes: Change = |game| {
                    game.signatures.push(("UNK99", add(game.position, [0.0, 100_000.0, 0.0]), 9_000.0));
                };
                self.later.push((self.time_s + after_s, comes));
            }
            if self.time_s < self.lost_s {
                let ends = if short_m > 0.0 { "broke" } else { "arrived" };
                let outcome = if caught.is_some() { "locus" } else { self.laid.fails.unwrap_or(ends) };
                (self.outcome, self.landed_s, self.phase) = (Some(outcome), self.time_s, Some("landing"));
                self.came_to = self.goes_to;
                self.events.push("cast_arrived");
                self.signal("cast_arrived", json!({"outcome": outcome, "solar_system_id": self.came_to}));
            }
        }
        if self.laid.fails == Some("stopped") && self.laid.laid.last().is_some_and(|l| self.time_s > l.0 + 5.0) {
            (self.landing, self.phase) = (None, Some("stopped"));
        }
        let hit = self.hits.iter().find(|(at, _)| (self.time_s - at).abs() < STEP_S / 2.0);
        if let Some(&(_, damage)) = hit {
            self.signal("locked_by", json!({}));
            self.events.push("locked_by");
            self.tell_of_hit(&format!("{damage} from Frail Mycena - Penetrates"));
        }
        let printed_s = self.printer.borrow().job.map(|(_, done_s)| done_s);
        let refined_s = self.refiner.as_ref().and_then(|refiner| refiner.job).map(|(_, done_s)| done_s);
        for (module_id, done_s) in [(PRINTER_ID, printed_s), (REFINER_ID, refined_s)] {
            let told_s = done_s.map(|at| at + JOB_TOLD_S);
            if told_s.is_some_and(|at| (at..at + STEP_S).contains(&self.time_s)) {
                self.events.push("industry_job_ready");
                self.signal("industry_job_ready", json!({"module_id": module_id}));
            }
        }
        let since_landing = self.time_s - self.landed_s;
        if LISTED_S.iter().any(|at| (at - since_landing).abs() < STEP_S / 2.0) {
            self.events.push("object_added");
        }
        self.burn();
        let scanned_s = self.time_s - self.scan_since_s;
        if (scanned_s - FOUND_S).abs() < STEP_S / 2.0 {
            self.events.extend(self.hidden.iter().chain(&self.veiled).map(|_| "object_added"));
        }
        let reeling_s = self
            .reel
            .as_ref()
            .or_else(|| self.reels.first())
            .map(|(_, since_s)| self.time_s - since_s);
        let is_casting = matches!(self.cast_phase(), Some(("charge" | "formation", _)));
        let casting_s = is_casting.then_some(self.time_s - self.set_out_s);
        for busy_s in self.scanning.then_some(scanned_s).into_iter().chain(reeling_s).chain(casting_s) {
            self.unread_s = self.unread_s.max(busy_s.min(self.time_s - self.ships_read_s));
        }
        if self.scanning && scanned_s >= SCAN_S {
            (self.scanning, self.scan_outcome) = (false, ("finished", None));
            self.events.push("scan_finished");
        }
    }

    /// Puts the pilot into the other ship.
    pub fn change_ships(&mut self) {
        std::mem::swap(&mut self.ship, self.other_ship.as_mut().expect("another ship beside this one"));
        for &(command, ref reply) in &self.ship.says {
            self.mock.set_default(command, reply.clone());
        }
        self.fuel_unknown_s = self.time_s + FUEL_TOLD_S;
    }

    pub fn tell_of_hit(&self, text: &str) {
        self.signal("game_message", json!({"kind": "combat", "text": text}));
    }

    /// Tells that a ship locks this one and attacks it, which ends every wait.
    pub fn tell_of_attack(&mut self, ball_id: &str) {
        for event in ["locked_by", "attacked_by"] {
            self.signal(event, json!({"ball_id": ball_id}));
        }
        self.events.push("locked_by");
    }

    fn signal(&self, event: &str, payload: Value) {
        self.signals.ingest(&json!({"event": event, "payload": payload}), None);
    }

    fn players_now(&self) -> impl Iterator<Item = (&'static str, Vec3)> {
        self.now_at(&self.players)
    }

    fn now_at(&self, ships: &[(&'static str, Vec3, Vec3)]) -> impl Iterator<Item = (&'static str, Vec3)> {
        ships.iter().map(|(name, start, velocity)| (*name, add(*start, scale(*velocity, self.time_s))))
    }

    /// Where a ball is, and its radius.
    fn ball(&self, id: &str) -> Option<(Vec3, f64)> {
        match id {
            "rock-1" => self.rock,
            "7001" => self.gate,
            "fault-1" => self.rift.map(|place| (place, 0.0)),
            _ if self.parts.iter().any(|part| part.0 == id) => {
                let radius = self.parts.iter().find(|part| part.0 == id)?.1;
                self.rock.map(|(centre, _)| (centre, radius))
            }
            _ => (self.wrecks.iter().map(|w| (w.0, w.2)))
                .chain(self.players_now())
                .chain(self.now_at(&self.raiders))
                .find(|ball| ball.0 == id)
                .map(|ball| ball.1)
                .or_else(|| self.cans.iter().find(|can| can.0 == id).map(|can| can.1))
                .map(|place| (place, 0.0))
                .or_else(|| self.others.iter().find(|o| o.0 == id).map(|o| (o.1, o.2)))
                .or_else(|| self.loose.iter().find(|p| p.0 == id).map(|p| (p.2, piece_m(p.1))))
                .or_else(|| {
                    let hull = self.laid.hulls.iter().find(|hull| hull.0 == id)?;
                    let centre_m = hull.1 + HULL_M + PASSENGER_HULL_M;
                    Some((add(self.position, [0.0, centre_m, 0.0]), PASSENGER_HULL_M))
                })
                .or_else(|| self.npc_ball(id)),
        }
    }

    pub fn reply(&mut self, command: &str, args: &Value) -> Option<Result<Value>> {
        if command == "list_ships" {
            self.ships_read_s = self.time_s;
        }
        if self.time_s >= self.lost_s {
            let gone = GameError::new(-32000, "no_character", "No character is in session");
            return Some(Err(anyhow!(gone)));
        }
        if self.refuses.contains(&command) {
            let why = "The game refused it (declined: Breaker tripped: No generator)";
            return Some(Err(anyhow!(GameError::new(-32000, "game_error", why))));
        }
        if command == "get_shell_status" && self.danger.is_some_and(|(at, locks)| !locks && self.requests > at) {
            return Some(Ok(json!({"shell_points": 65.0, "shell_points_cap": 100.0})));
        }
        let reply = self.shield_reply(command, args).or_else(|| self.repair_reply(command, args));
        let reply = reply.or_else(|| self.gun_reply(command, args));
        if let Some(reply) = reply.or_else(|| self.shell_reply(command, args)).or_else(|| self.sunlight_reply(command)) {
            return Some(reply);
        }
        let reply = self.refiner_reply(command, args).or_else(|| self.printer_reply(command, args));
        if let Some(reply) = reply {
            return Some(reply);
        }
        let leaves = matches!(command, "fly_to" | "activate_module" | "cast_plot" | "cast_commit");
        if leaves && !self.beams.is_empty() {
            if self.refuse_leave_with_beams {
                return Some(Err(anyhow!(GameError::new(
                    -32000,
                    "refused",
                    format!("{command} refused while mining beams are active"),
                ))));
            }
            assert!(self.lasers.len() > 1, "{command} with the beam on");
        }
        let ship_speed = norm(self.velocity);
        let at = |axis: &str| args[axis].as_f64().unwrap();
        Some(Ok(match command {
            "fly_to" => {
                if self.leaping() {
                    self.refused_flights += 1;
                    return Some(Err(anyhow!(GameError::new(
                        -32000,
                        "client",
                        "The Leap is engaged: release it with stop or deactivate_module",
                    ))));
                }
                if self.cruises_at_mps() == 0.0 {
                    self.refused_flights += 1;
                    return Some(Err(anyhow!(GameError::new(-32000, "can_move", "The ship cannot move: its max speed is 0"))));
                }
                if self.pitch != 0.0 {
                    self.refused_flights += 1;
                    return Some(Err(anyhow!(GameError::new(
                        -32000,
                        "game_error",
                        "The game refused it (FlightKeysHeld); the same call fails again until the situation changes",
                    ))));
                }
                if self.taken() {
                    self.too_early += 1;
                    self.guided = None;
                    self.last_end = json!("the game took the ship (docking, warp or a jump)");
                    return Some(Ok(json!({"issued": true})));
                }
                let (point, radius) = match args["ball_id"].as_str() {
                    Some(id) => self.ball(id).unwrap(),
                    None => ([at("x"), at("y"), at("z")], 0.0),
                };
                self.flown_from.push((self.time_s, self.position));
                self.cast_way = [0.0; 3];
                self.longest_flight_m = self.longest_flight_m.max(norm(sub(point, self.position)));
                let gap = args["distance"].as_f64().filter(|d| *d > 0.0).unwrap_or(500.0);
                (self.guided, self.throttle) = (Some((point, radius + gap)), 0.0);
                let looks = if args["go_around"] == true { self.looks_round_s } else { 0.0 };
                self.sets_off_s = self.time_s + looks;
                self.goes_around = args["go_around"] != false;
                self.last_end = Value::Null;
                json!({"issued": true})
            }
            "set_throttle" => {
                self.open_throttle(at("fraction"));
                json!({"issued": true, "fraction": self.throttle})
            }
            "set_flight_mode" => {
                self.assisted = args["assisted"] == true;
                self.taken_in_hand += usize::from(!self.assisted);
                self.keys_dead &= !self.assisted;
                json!({"issued": true, "assisted": self.assisted})
            }
            "set_flight_input" => {
                (self.pitch, self.yaw) = (at("pitch"), at("yaw"));
                if (self.pitch, self.yaw) != (0.0, 0.0) {
                    self.keyed_s.get_or_insert(self.time_s);
                }
                // A key let go stops the turn that it held.
                if self.yaw == 0.0 {
                    self.spin = [0.0; 3];
                }
                json!({"pitch": self.pitch, "yaw": self.yaw})
            }
            // A plotted cast keeps the Leap from engaging, without a word.
            "activate_module" if self.plotted.is_some() => json!({"issued": true}),
            "activate_module" if args["module_id"] == RAILGUN_ID => json!({"active": true, "issued": true}),
            "activate_module" => {
                assert_eq!(args["module_id"], json!(LEAP_ID));
                if let Some(ref msg) = self.leap_refusal_message {
                    return Some(Err(anyhow!(GameError::new(-32000, "game_error", msg))));
                }
                if self.engaged.len() >= self.most_leaps {
                    return Some(Err(anyhow!(GameError::new(-32000, "game_error", "The game refused it"))));
                }
                self.end_flight("leap engaged: the Leap holds the throttle at full; release it with deactivate_module or stop");
                self.engaged.push((self.time_s, self.position));
                if let Some(ref file) = self.stop_file {
                    gmind_spec::daemon_core::write_stop_request(file, "test").unwrap();
                }
                json!({"active": true, "issued": true})
            }
            "deactivate_module" => {
                self.end_leap();
                json!({"issued": true})
            }
            "stop" => {
                self.stops += 1;
                self.throttle = 0.0;
                self.end_leap();
                self.end_flight("stopped");
                json!({"issued": true})
            }
            "jump" => {
                let (centre, radius) = self.gate.unwrap();
                if norm(sub(centre, self.position)) > radius + GATE_REACH_M {
                    let why = "Get within 2500 m of the gate first";
                    return Some(Err(anyhow!(GameError::new(-32000, "too_far", why))));
                }
                if self.gate_loads_s.pop_front().is_some() {
                    let why = "The game refused it (SystemCheck_JumpFailed_Loading); the same call fails again until \
                               the situation changes";
                    return Some(Err(anyhow!(GameError::new(-32000, "client", why))));
                }
                self.set_off(SYS_B, JUMP_S);
                self.end_flight("jumping");
                json!({"issued": true, "gate": "npc"})
            }
            "get_render_off" => json!({"render_off": self.drawing == "off"}),
            "set_render_off" if self.drawing == "always" || matches!(self.jump_stage(), 1 | 2) => {
                return Some(Err(anyhow!(GameError::new(-32000, "client", "refused"))));
            }
            "set_render_off" => {
                self.drawing = if args["on"] == true { "off" } else { "on" };
                json!({"render_off": args["on"]})
            }
            "list_ships" | "get_vitals" if self.jump_stage() == 1 => {
                let why = match command {
                    "list_ships" => "The new solar system is still loading after a jump: try again in a few seconds",
                    _ => "The game has not loaded your ship yet: wait a few seconds after entering space",
                };
                return Some(Err(anyhow!(GameError::new(-32000, "game_error", why))));
            }
            "list_ships" | "get_cast_status" if self.jump_stage() == 2 => {
                let why = "The ship is not in space";
                return Some(Err(anyhow!(GameError::new(-32000, "not_in_space", why))));
            }
            "list_ships" | "list_tribe_members" | "get_character_sheet" | "get_map_info" | "list_known_systems"
                if self.laid.unread == command =>
            {
                let why = "Its detail has not loaded yet: try again";
                return Some(Err(anyhow!(GameError::new(-32000, "game_error", why))));
            }
            "list_ships" if !(self.players.is_empty() && self.raiders.is_empty() && self.laid.hulls.is_empty() && self.npcs.is_empty()) => {
                let players = self.players_now().map(|(name, place)| {
                    let distance = norm(sub(place, self.position));
                    let ship = self.called.iter().find(|(pilot, _)| *pilot == name).map(|(_, ship)| *ship);
                    let owner = self.owned.iter().find(|(id, _)| *id == name).map(|(_, owner)| *owner);
                    let is_flown = !self.adrift.contains(&name);
                    let (ship, pilot) = if is_flown { (ship, Some(name)) } else { (Some(ship.unwrap_or(name)), None) };
                    let type_name = if !is_flown && name.contains("Wreck") {
                        "Assembly Wreck"
                    } else {
                        "Assembly"
                    };
                    json!({"ball_id": name, "name": ship, "pilot_name": pilot, "pilot_id": pilot.map(pilot_id),
                        "owner_name": owner, "owner_id": owner.map(pilot_id),
                        "npc": false, "distance": distance, "speed": null,
                        "attacking_me": self.attackers.contains(&name), "type_name": type_name})
                });
                let hulls = self.laid.hulls.iter().map(|(name, distance)| {
                    json!({"ball_id": name, "name": name, "pilot_name": null, "pilot_id": null, "npc": false,
                        "distance": distance, "speed": 0.0, "attacking_me": false, "type_name": "Assembly"})
                });
                let raiders = self.now_at(&self.raiders).map(|(kind, place)| {
                    let distance = norm(sub(place, self.position));
                    json!({"ball_id": kind, "type_name": kind, "pilot_name": null, "npc": true, "distance": distance,
                        "speed": null, "attacking_me": self.attackers.contains(&kind)})
                });
                let mut ships: Vec<Value> = players.chain(hulls).chain(raiders).chain(self.npcs_listed()).collect();
                if let Some(ship) = ships.iter_mut().find(|ship| self.untold.is_some_and(|id| ship["ball_id"] == id)) {
                    let nothing = json!({"type_name": "", "name": "", "npc": false, "owner_id": 0, "owner_name": "",
                        "pilot_id": null, "pilot_name": null});
                    ship.as_object_mut().unwrap().extend(nothing.as_object().unwrap().clone());
                }
                let far = |ship: &Value| ship["distance"].as_f64().unwrap();
                ships.retain(|ship| far(ship) < LISTS_WITHIN_M);
                ships.sort_by(|a, b| far(a).total_cmp(&far(b)));
                json!({"ships": ships})
            }
            "list_signatures" => {
                let rows: Vec<Value> = self
                    .signatures
                    .iter()
                    .enumerate()
                    .filter_map(|(i, (title, place, radius))| {
                        let to = sub(*place, self.position);
                        let dist = norm(to);
                        if dist > 1_000_000.0 {
                            return None;
                        }
                        let dir = normalize(to).unwrap_or([1.0, 0.0, 0.0]);
                        Some(json!({
                            "scan_id": format!("sig-{i}"),
                            "title": title,
                            "distance": dist,
                            "direction": dir,
                            "radius": radius,
                            "bars": {"GR": 0.5},
                            "count": 1
                        }))
                    })
                    .collect();
                json!({"signatures": rows})
            }
            "get_character_sheet" => json!({"character_id": OUR_PILOT}),
            "list_tribe_members" => {
                let Some(names) = &self.tribe else {
                    let why = "An NPC tribe shows no member list";
                    return Some(Err(anyhow!(GameError::new(-32000, "npc_tribe", why))));
                };
                let us = (!self.leaves_us_out).then_some((OUR_PILOT, "Us"));
                let members = us.into_iter().chain(names.iter().map(|name| (pilot_id(name), *name)));
                let member = |(id, name): (u64, &str)| json!({"character_id": id, "name": name});
                json!({"members": members.map(member).collect::<Vec<_>>()})
            }
            "get_map_info" | "list_known_systems" if self.system_id() == BEYOND => {
                let why = "The game knows nothing of this place";
                let answer = (self.laid.out_there)(command, args);
                return Some(answer.ok_or_else(|| anyhow!(GameError::new(-32000, "game_error", why))));
            }
            "get_map_info" => {
                let id = self.system_id();
                let (id, name, size) = match args["system"].as_str() {
                    Some("SYS-B" | "30000002") => (SYS_B, "SYS-B", self.laid.sizes[1]),
                    Some("") => (id, "SYS-A", self.laid.sizes[0]),
                    other => {
                        let why = format!("No solar system your character knows is called {other:?}");
                        return Some(Err(anyhow!(GameError::new(-32000, "game_error", why))));
                    }
                };
                let star = json!({"item_id": 40, "kind": "stellar_object", "name": "", "warpable": false});
                let is_charted = id == SYS_A || self.laid.visited;
                json!({"system_id": id, "title": name, "celestials": if is_charted { vec![star] } else { vec![] },
                    "header": [{"caption": "", "text": "PRISTINE"}, {"caption": "", "text": size}]
                })
            }
            "list_known_systems" => json!({"here": {"id": SYS_A, "name": "SYS-A"}, "systems": [
                {"id": 30_000_003, "name": "SYS-B2", "stargate_jumps": 1},
                {"id": SYS_B, "name": "SYS-B", "stargate_jumps": self.laid.by_gates.then_some(1)}
            ]}),
            "list_cargo" if self.printer.borrow().stock.is_some() => {
                let p = self.printer.borrow();
                let s = p.stock.as_ref().unwrap();
                let mut items = Vec::new();
                if s.dfuel_kg > 0.0 {
                    items.push(json!({"item_id": 5_003, "type_name": "D-Fuel", "type_id": 98666, "is_fuel": true, "quantity": s.dfuel_kg}));
                }
                if s.oxidiser > 0.0 {
                    items.push(json!({"item_id": 5_004, "type_name": "Oxidiser", "type_id": 98215, "quantity": s.oxidiser}));
                }
                if s.organics_kg > 0.0 {
                    items.push(json!({"item_id": 5_005, "type_name": "Organics", "type_id": 96697, "quantity": s.organics_kg}));
                }
                if s.water_kg > 0.0 {
                    items.push(json!({"item_id": 5_006, "type_name": "Water", "type_id": 96717, "quantity": s.water_kg}));
                }
                if s.nickel_iron_kg > 0.0 {
                    items.push(json!({"item_id": 5_007, "type_name": "Nickel-iron", "type_id": 96710, "quantity": s.nickel_iron_kg}));
                }
                if s.silica_kg > 0.0 {
                    items.push(json!({"item_id": 5_008, "type_name": "Silica", "type_id": 96713, "quantity": s.silica_kg}));
                }
                if s.propellant_grain > 0.0 {
                    items.push(json!({"item_id": 5_009, "type_name": "Propellant Grain", "type_id": 98217, "quantity": s.propellant_grain}));
                }
                if s.round_charge_kg > 0.0 {
                    items.push(json!({"item_id": 5_010, "type_name": "Round Charge (Slug)", "type_id": 98202, "quantity": s.round_charge_kg}));
                }
                if s.plates > 0.0 {
                    items.push(json!({"item_id": 5_011, "type_name": "Structural Plate", "type_id": 98214, "quantity": s.plates}));
                }
                if s.projectiles > 0.0 {
                    items.push(json!({"item_id": 5_012, "type_name": "Projectile", "type_id": 98218, "quantity": s.projectiles}));
                }
                if s.railgun_slugs > 0.0 {
                    items.push(json!({"item_id": 5_013, "type_name": "Railgun Slug", "type_id": 98687, "quantity": s.railgun_slugs}));
                }
                json!({"items": items})
            }
            "refuel" if self.printer.borrow().stock.as_ref().is_some_and(|s| s.dfuel_kg > 0.0) => {
                let mut p = self.printer.borrow_mut();
                let s = p.stock.as_mut().unwrap();
                let amount = s.dfuel_kg.min(self.stack_kg).min((self.tank_kg - self.fuel_kg).max(0.0));
                self.fuel_kg += amount;
                s.dfuel_kg -= amount;
                json!({"loads": 1, "amount": amount})
            }
            "list_cargo" if self.hold_kg > 0.0 => {
                let stack_kg = self.hold_kg.min(self.stack_kg);
                json!({"items": [{"item_id": 5_003, "type_name": "D-Fuel", "quantity": stack_kg}]})
            }
            "refuel" if !self.emptying.is_empty() => {
                let why = "The game refused it (CustomNotify); the same call fails again until the situation changes";
                return Some(Err(anyhow!(GameError::new(-32000, "client", why))));
            }
            "refuel" if self.hold_kg > 0.0 => {
                let amount = self.hold_kg.min(self.stack_kg).min(self.tank_kg - self.fuel_kg);
                (self.fuel_kg, self.hold_kg) = (self.fuel_kg + amount, self.hold_kg - amount);
                json!({"loads": 1, "amount": amount})
            }
            "list_cargo" if self.laid.torches > 0 => json!({"items": [
                {"item_id": 5_001, "type_name": "Cast Torch", "quantity": 1, "volume": 20.0},
                {"item_id": 5_002, "type_name": "Cast Torch", "quantity": self.laid.torches - 1, "volume": 20.0}
            ]}),
            "get_cast_quote" if args["lanterns"].is_u64() => {
                assert_eq!(args["lanterns"], self.laid.torches.min(3), "not the count a deploy lays");
                self.quote_laid((args["target_id"] == 0).then(|| [at("x"), at("y"), at("z")]))
            }
            "charge_torches" => {
                let n = self.laid.torches.min(3);
                let cap = self.laid.torch_capacity_mj;
                let torches: Vec<Value> = (0..n)
                    .map(|i| json!({"item_id": 5_001 + i as u64, "charge": cap, "capacity": cap}))
                    .collect();
                json!({"energy_moved": cap * n as f64, "torches": torches, "deployable": n})
            }
            "deploy_cast" => {
                if let Some(ref msg) = self.laid.deploy_error {
                    return Some(Err(anyhow!(GameError::new(-32000, "refused", msg.clone()))));
                }
                assert!(self.landing.is_none(), "laid Torches while a cast was under way");
                assert!(self.time_s >= self.laid.settled_s, "laid Torches before the Emitters had settled");
                let point = (args["target_id"] == 0).then(|| [at("x"), at("y"), at("z")]);
                assert!(!self.is_shut(point), "laid Torches with something in the line");
                assert!(point.is_some() || args["target_id"] == SYS_B, "cast to {}", args["target_id"]);
                let to = self.laid_cast_ends(point);
                self.set_off(to, LAID_JUMP_S);
                if self.laid.fails.is_some() {
                    self.jumped_s = None;
                }
                self.laid.laid.push((self.time_s, ship_speed, point));
                self.beside_m.push(self.nearest_m());
                self.laid.torches -= self.laid.lays;
                // A ship that leaves the system stays where it is until its jump, unless its cast breaks right away.
                let short = add(self.position, [0.0, 0.0, if self.laid.fails == Some("broke") { 1.0e4 } else { 0.0 }]);
                let down = point.filter(|_| to == self.ship.solar_system_id).unwrap_or(short);
                (self.set_out_s, self.landing) = (self.time_s, Some((self.time_s + LAID_S, down)));
                self.capacitor_mj = 3.0;
                let ids: Vec<u64> = (0..self.laid.lays as u64).map(|i| 5_003 + i).collect();
                json!({"laid": true, "lanterns": ids, "target": SYS_B, "target_id": args["target_id"]})
            }
            "get_shell_status" if self.jumped_s.is_some() => {
                let begins = self.jumped_s.unwrap() + self.jump_times[0] - STRAIN_AHEAD_S;
                let armed = self.time_s >= begins && self.jump_stage() < 4;
                json!({"shell_points": 2.0, "shell_points_cap": 100.0, "effects": [{
                    "key": "temporal_drift", "name": "Strain", "armed": armed, "triggered": false,
                    "grace": if armed { 0.1 } else { 0.0 }
                }]})
            }
            "get_ship_state" if self.jump_stage() == 2 => json!({
                "in_space": true, "ball_id": null, "ship_item_id": self.ship.item_id,
                "solar_system_id": self.goes_to, "position": null
            }),
            "get_ship_state" => json!({
                "in_space": true,
                "ball_id": self.ball_id(),
                "ship_item_id": self.ship.item_id,
                "ship_name": self.names.last().map(|(_, name)| name),
                "solar_system_id": match self.system_id() {
                    BEYOND => (self.laid.out_there)(command, args).unwrap_or_default(),
                    id => json!(id),
                },
                "position": self.shown().0,
                "speed_fraction": if self.landing.is_some() { Value::Null } else { json!(self.commanded_throttle()) },
                "velocity": self.shown().1,
                "speed": norm(self.shown().1),
                "max_speed": if self.leaping() && self.time_s > self.engaged[self.engaged.len() - 1].0 + self.limit_shown_s {
                    self.leap_mps
                } else {
                    self.cruises_at_mps()
                },
                "radius": self.hull_m
            }),
            "get_flight_input" => json!({
                "throttle": self.commanded_throttle(),
                "forward": self.nose,
                "up": self.top_and_right().0,
                "velocity": self.shown().1,
                "assisted_flight": self.assisted,
                "suppressed": self.taken(),
                "guided": self.flight()
            }),
            "look_around" => {
                let (reach_m, width_m) = (args["reach"].as_f64().unwrap(), args["width"].as_f64().unwrap());
                let right = normalize(cross(self.nose, [0.0, 1.0, 0.0])).unwrap_or([1.0, 0.0, 0.0]);
                let up = cross(right, self.nose);
                let parts = |n: i32| [n / 9 - 1, n / 3 % 3 - 1, n % 3 - 1];
                let sides = |parts: &[i32; 3]| parts.iter().filter(|part| **part != 0).count();
                let most = if args["directions"] == "all" { 3 } else { 1 };
                let looks = (0..27).map(parts).filter(|parts| (1..=most).contains(&sides(parts))).map(|parts| {
                    let names = [["behind", "ahead"], ["left", "right"], ["down", "up"]];
                    let name = |i: usize| (parts[i] != 0).then(|| names[i][usize::from(parts[i] > 0)]);
                    let along = [self.nose, right, up];
                    let sum = (0..3).fold([0.0; 3], |sum, i| add(sum, scale(along[i], f64::from(parts[i]))));
                    let direction = normalize(sum).unwrap();
                    ((0..3).filter_map(name).collect::<Vec<_>>().join("-"), direction)
                });
                let ball_id = args["ball_id"].as_str();
                let toward = ball_id.and_then(|id| Some((id, self.ball(id)?)));
                if let (Some(id), None) = (ball_id, toward) {
                    return Some(Err(no_object(id)));
                }
                let wrecks = self.wrecks.iter().map(|wreck| (wreck.0, (wreck.2, HULL_M)));
                let rubble = self.rubble.iter().map(|&hull| ("rubble", hull));
                let (rock, gate) = (self.rock.map(|rock| ("rock-1", rock)), self.gate.map(|gate| ("7001", gate)));
                let hulls: Vec<_> = wrecks.chain(rock).chain(gate).chain(rubble).collect();
                // What a beam touches from the start blinds the whole look.
                let from_m = |(centre, radius): &(Vec3, f64)| norm(sub(*centre, self.position)) - radius;
                let is_blind = hulls.iter().any(|(_, hull)| from_m(hull) < width_m)
                    || self.wall_world.as_ref().is_some_and(|ww| ww.touches_at(self.position, width_m));
                let first = |direction: Vec3, hulls: &[(&str, (Vec3, f64))]| {
                    let hits = hulls.iter().filter(|_| !is_blind).filter_map(|(id, (centre, radius))| {
                        let to = sub(*centre, self.position);
                        let (level, around) = (dot(to, direction), radius + width_m);
                        let half = around * around - dot(to, to) + level * level;
                        let hit_m = (half > 0.0).then(|| level - half.sqrt()).filter(|m| *m > 0.0 && *m < reach_m)?;
                        Some((id.to_string(), hit_m))
                    });
                    let wall_hit = (!is_blind)
                        .then(|| {
                            self.wall_world.as_ref().and_then(|ww| {
                                ww.raycast(self.position, direction, reach_m, width_m)
                                    .map(|m| (ww.ball_id.clone(), m))
                            })
                        })
                        .flatten();
                    hits.chain(wall_hit).min_by(|a, b| a.1.total_cmp(&b.1))
                };
                let mut rows: Vec<Value> = looks.map(|(name, direction)| {
                    let hit = first(direction, &hulls);
                    let hit_m = hit.as_ref().map(|(_, m)| *m);
                    let kind = hit.as_ref().map(|(id, _)| {
                        if self.wall_world.as_ref().is_some_and(|ww| ww.ball_id == *id) {
                            self.wall_world.as_ref().unwrap().type_name.as_str()
                        } else {
                            "Rock"
                        }
                    });
                    json!({"name": name, "direction": direction, "distance": hit_m, "type_name": kind})
                }).collect();
                // A line of sight meets the other rocks too, and the object itself, and is clear where that comes first.
                if let Some((id, ball)) = toward
                    && let Some(direction) = normalize(sub(ball.0, self.position))
                {
                    let rocks = self.others.iter().filter(|other| other.0.starts_with("rock"));
                    let rocks = rocks.map(|other| (other.0, (other.1, other.2)));
                    let hit = first(direction, &[hulls, rocks.collect(), vec![(id, ball)]].concat());
                    rows.push(json!({
                        "name": "toward", "direction": direction, "target": id,
                        "clear": hit.as_ref().is_none_or(|(first, _)| first == id),
                        "distance": hit.as_ref().map(|hit| hit.1),
                        "ball_id": hit.as_ref().map(|hit| hit.0.clone()),
                        "type_name": hit.as_ref().map(|_| "Rock"),
                    }));
                }
                json!({"looks": rows})
            }
            "list_collision_objects" if self.wall_world.is_some() => {
                let ww = self.wall_world.as_ref().unwrap();
                let mut objects = vec![ww.collision_object_json(self.position)];
                if self.rock_hull.is_some_and(|(_, hull_m)| hull_m >= 2_000.0) {
                    let ((centre, _), (off, hull_m)) = (self.rock.unwrap(), self.rock_hull.unwrap());
                    let gap_m = norm(sub(add(centre, off), self.position)) - hull_m;
                    objects.push(json!({"ball_id": "rock-1", "type_name": "Rock", "spheres": 1, "gap": gap_m, "radius": hull_m}));
                }
                json!({"count": objects.len(), "objects": objects})
            }
            "get_collision_shapes" if self.wall_world.is_some() => {
                let ww = self.wall_world.as_ref().unwrap();
                let req_id = args["ball_id"].as_str();
                if req_id.is_none_or(|id| id == ww.ball_id) {
                    ww.collision_shapes_json(self.position)
                } else if self.rock_hull.is_some() && self.tells_hull && req_id == Some("rock-1") {
                    let ((centre, _), (off, hull_m)) = (self.rock.unwrap(), self.rock_hull.unwrap());
                    let [x, y, z] = sub(add(centre, off), self.position);
                    json!({"objects": [{"ball_id": "rock-1", "type_name": "Rock", "spheres": [[x, y, z, hull_m]]}]})
                } else {
                    json!({"objects": []})
                }
            }
            "list_collision_objects" if self.rock_hull.is_some_and(|(_, hull_m)| hull_m >= 2_000.0) => {
                let ((centre, _), (off, hull_m)) = (self.rock.unwrap(), self.rock_hull.unwrap());
                let gap_m = norm(sub(add(centre, off), self.position)) - hull_m;
                json!({"objects": [{"ball_id": "rock-1", "type_name": "Rock", "spheres": 1, "gap": gap_m, "radius": hull_m}]})
            }
            "get_collision_shapes" if self.rock_hull.is_some() => {
                let ((centre, _), (off, hull_m)) = (self.rock.unwrap(), self.rock_hull.unwrap());
                let [x, y, z] = sub(add(centre, off), self.position);
                let hull = json!({"ball_id": "rock-1", "type_name": "Rock", "spheres": [[x, y, z, hull_m]]});
                let is_told = self.tells_hull && args["ball_id"].as_str().is_none_or(|id| id == "rock-1");
                json!({"objects": if is_told { vec![hull] } else { vec![] }})
            }
            "get_ship_stats" => json!({"sections": [{"stats": [
                {"label": "Mass", "value": self.mass_kg},
                {"label": "Inertia Modifier", "value": 2.1 * self.inertia_times}
            ]}]}),
            "get_cast_quote" if self.no_cast_drive => {
                let why = "Your ship has no online Cast Vector Controller: fit and online one with Emitters (formerly Lanterns).";
                return Some(Err(anyhow!(GameError::new(-32000, "game_error", why))));
            }
            "get_cast_quote" if args["target_id"] == 0 && args["distance"].as_f64().is_some_and(|hop_m| hop_m < 1_000.0) => {
                return Some(Err(anyhow!(GameError::new(-32000, "game_error", "too_close: a hop is at least 1,000 m"))));
            }
            "get_cast_quote" => self.quote(self.cast_to(args)),
            "rename_ship" => {
                self.names.push((self.time_s, args["name"].as_str().unwrap().to_owned()));
                json!({"issued": true, "name": args["name"], "pending": false})
            }
            "directional_scan" if args["module_id"] != json!(SCANNER_ID) => {
                return Some(Err(anyhow!(GameError::new(-32000, "game_error", "That module does not scan"))));
            }
            "directional_scan" if self.scanning => {
                return Some(Err(anyhow!(GameError::new(-32000, "busy", "module busy"))));
            }
            "directional_scan" => {
                let aim = ["x", "y", "z"].map(|axis| args[axis].as_f64().unwrap_or(0.0));
                self.scans.push((self.time_s, aim));
                self.too_early += usize::from(self.taken());
                let refused = self.taken().then_some("Cannot activate this action right now.").or(self.scans_refused);
                if let Some(text) = refused {
                    self.signal("game_message", json!({"kind": "notify", "text": text}));
                }
                if refused.is_some() || self.time_s >= self.scans_fail_from_s {
                    let why = if refused.is_some() { "REFUSED" } else { "NOT_ENOUGH_ENERGY" };
                    self.scan_outcome = ("failed", Some(why));
                    self.events.push("scan_finished");
                } else {
                    (self.scan_since_s, self.scanning) = (self.time_s, true);
                }
                json!({"issued": true})
            }
            "set_ship_power" if args["on"] == false => {
                let changed = !std::mem::replace(&mut self.is_dark, true);
                json!({"changed": changed, "issued": true, "on": false, "pending": changed})
            }
            "set_ship_power" if self.is_dark => {
                self.is_dark = false;
                json!({"changed": true, "issued": true, "on": true, "pending": true})
            }
            "cast_plot" if self.no_cast_drive => {
                let why = "Your ship has no online Cast Vector Controller: fit and online one with Emitters (formerly Lanterns).";
                return Some(Err(anyhow!(GameError::new(-32000, "game_error", why))));
            }
            "cast_plot" if self.is_dark => {
                let why = "The game refused it (RefuseNoCastingVector)";
                return Some(Err(anyhow!(GameError::new(-32000, "game_error", why))));
            }
            "cast_plot" if self.is_shielded() || self.shield.as_ref().is_some_and(|shield| shield.is_up) => {
                let why = "A Mass Displacement Shield holds the ship still, so it cannot turn onto a plot";
                return Some(Err(anyhow!(GameError::new(-32000, "held_still", why))));
            }
            "cast_plot" => {
                self.cast_plot_times_s.push(self.time_s);
                let to = self.cast_to(args);
                let from = (args["target_id"] == 0).then_some(self.position);
                self.plotted = Some(Plot { to, from });
                self.plots.push(to);
                self.weighs_s = self.time_s + self.weighs_after_s;
                let way = normalize(sub(to, self.position)).unwrap();
                if dot(way, self.cast_way) < CIRCLE_RAD.cos() {
                    self.lined_up_s = self.time_s + 3.0;
                }
                self.cast_way = way;
                json!({"aligning": true, "plotted": true, "plot": self.plotted.as_ref().map(|plot| self.told_of(plot))})
            }
            "cast_commit" if self.dud => json!({"committed": true}),
            "cast_commit" => {
                assert!(self.off_line_rad() <= CIRCLE_RAD, "committed before the cast was lined up");
                let plot = self.plotted.take().expect("a cast is plotted before it is committed");
                let (point, from) = (plot.to, plot.from);
                assert_eq!(self.quote(point)["arrival"], 1.0, "committed a cast that will break");
                assert_eq!(self.quote_plotted(&plot)["arrival"], 1.0, "committed a plot that will break");
                self.cast_from = from;
                let lined_up_s = self.lined_up_s - CIRCLE_RAD / TURN_RAD_S;
                self.commit_delays_s.push(self.time_s - lined_up_s);
                self.set_off(self.system_id(), self.jump_times);
                let charge_s = charge_s(norm(sub(point, self.position)));
                self.set_out_s = self.time_s;
                self.landing = Some((self.time_s + charge_s + FORMS_S + TRANSIT_S, point));
                self.fuel_kg -= CAST_FUEL_KG;
                self.casts.push(point);
                self.beside_m.push(self.nearest_m());
                json!({"committed": true, "charge_s": charge_s})
            }
            "cast_abort" if matches!(self.cast_phase(), Some((past, left_s)) if past != "charge" && left_s > 0.0) => {
                let why = "The cast is committed: past the charge the Aperture forms and the ship goes";
                return Some(Err(anyhow!(GameError::new(-32000, "game_error", why))));
            }
            "cast_abort" => {
                self.aborts += 1;
                if self.landing.is_some() {
                    // The game tells this until the next cast charges.
                    self.phase = Some("stopped");
                }
                (self.plotted, self.cast_from, self.landing) = (None, None, None);
                if self.jump_stage() == 0 {
                    self.jumped_s = None;
                }
                json!({"aborted": true})
            }
            "get_cast_status" => json!({
                "arrival": self.outcome.map(|outcome| json!({
                    "outcome": outcome, "caught_by": (outcome == "locus").then_some("locus"),
                    "where": "destination", "off_m": 0.0, "short": self.short, "solar_system_id": self.came_to
                })),
                "charging": self.landing.is_some()
                    && matches!(self.cast_phase(), Some(("charge" | "formation", _))),
                "phase": self.cast_phase().map(|(name, left_s)| json!({
                    "name": name, "left_s": left_s, "within_system": self.goes_to == self.ship.solar_system_id
                })),
                "plotted": self.plotted.is_some(),
                "plot": self.plotted.as_ref().map(|plot| self.told_of(plot))
            }),
            "board_ship" => {
                assert_eq!(args["ball_id"], self.other_ship.as_ref().unwrap().item_id);
                self.change_ships();
                json!({"issued": true, "settled": true})
            }
            "get_vitals" => {
                let [charge_mj, capacity_mj] =
                    if self.is_dark { [0.0; 2] } else { [self.capacitor_mj, self.capacitor_capacity_mj] };
                json!({
                    "hull_hp": 2_100.0,
                    "fuel": (self.time_s >= self.fuel_unknown_s).then_some(self.fuel_kg),
                    "fuel_capacity": self.tank_kg,
                    "hull_damage": self.hull_damage(),
                    "capacitor": charge_mj, "capacitor_capacity": capacity_mj,
                    "power_output": if self.is_dark { 0.0 } else { self.generator_mw }
                })
            }
            "get_temperature" if self.shaded() => {
                json!({"external": self.shade_k, "internal": self.ship.internal_k, "overheat_at": 500.0})
            }
            "get_temperature" => json!({"external": self.sun_k, "internal": self.sunny_k, "overheat_at": 500.0}),
            "list_nearby" if args["mine"] == true => {
                let ours = self.cans.iter().map(|(id, place)| {
                    json!({"ball_id": id, "group_name": "Cargo Container",
                        "distance": norm(sub(*place, self.position))})
                });
                let locus = self.locus.filter(|(_, ours)| *ours).map(|_| json!({"ball_id": "locus-1"}));
                json!({"objects": ours.chain(locus).collect::<Vec<_>>()})
            }
            "list_nearby" => {
                let parts = |centre: Vec3, radius: f64| {
                    let parts = std::iter::once(("rock-1", radius)).chain(self.parts.iter().copied());
                    parts.map(move |(id, radius)| (id, centre, radius))
                };
                let here = self.rock.into_iter().flat_map(|(centre, radius)| parts(centre, radius));
                let elsewhere = self.others.iter().copied().filter(|other| other.0.starts_with("rock"));
                let in_sight = here.chain(elsewhere).filter(|rock| !(self.hides)(self.position, rock.1));
                let rocks = in_sight.map(|(id, centre, radius)| json!({
                    "ball_id": id, "category_name": "Asteroid", "group_name": "Asteroid",
                    "type_name": "Silicate", "distance": norm(sub(centre, self.position)) - radius
                }));
                let pieces = self.loose.iter().map(|(id, units, place)| json!({
                    "ball_id": id, "group_name": "Ore", "type_name": "Silicate Ore",
                    "distance": norm(sub(*place, self.position)) - piece_m(*units)
                }));
                let locus = self.locus.iter().map(|(place, _)| json!({
                    "ball_id": "locus-1", "category_name": "Ship", "group_name": "Modular",
                    "distance": norm(sub(*place, self.position))
                }));
                let within_m = args["distance"].as_f64().unwrap();
                let rift = self.rift.map(|place| json!({
                    "ball_id": "fault-1", "group_name": "Crude Rift", "type_name": "Rift Fault",
                    "distance": norm(sub(place, self.position))
                }));
                let near = rocks.chain(pieces).chain(locus).chain(rift).chain(self.extra_nearby.iter().cloned());
                let near = near.filter(|o| o["distance"].as_f64().unwrap_or(0.0) <= within_m);
                json!({"objects": near.collect::<Vec<_>>()})
            }
            "list_overview" => {
                let wrecks = self.wrecks.iter().filter(|wreck| self.shows(wreck));
                let wrecks = wrecks.map(|&(id, group, place)| (id.to_owned(), group, place));
                let cans = self.cans.iter().map(|(id, place)| (id.clone(), "Cargo Container", *place));
                let near = wrecks.chain(cans).map(|(id, group, position)| {
                    let kind = match group {
                        "Wreck" => "Spilled Cargo",
                        "Cargo Container" => group,
                        _ => "Miner Wreck",
                    };
                    json!({
                        "ball_id": id, "group_name": group, "type_name": kind,
                        "distance": norm(sub(position, self.position)), "lootable": true
                    })
                });
                let shows_gate = self.jump_stage() == 0 && args["lootable_only"] != true;
                let gate = self.gate.filter(|_| shows_gate).map(|(centre, radius)| json!({
                    "ball_id": "7001", "group_name": "Stargate", "name": "Stargate (SYS-B)",
                    "item_id": GATE_ITEM_ID, "distance": norm(sub(centre, self.position)) - radius
                }));
                json!({"objects": near.chain(gate).collect::<Vec<Value>>()})
            }
            // Every wreck brings a stack of junk. Of that not even a part fits when there is no room for all of it.
            "loot" if self.room_m3.is_some_and(|room| room < JUNK_M3 * (self.junk.len() + 1) as f64) => {
                let why = "Your cargo has 2.0 m3 free; the smallest unit here needs 24.0 m3";
                return Some(Err(anyhow!(GameError::new(-32000, "cargo_full", why))));
            }
            "loot" | "list_container" => {
                let id_owned;
                let id = if let Some(s) = args["ball_id"].as_str() {
                    s
                } else {
                    id_owned = args["ball_id"].as_u64().unwrap().to_string();
                    id_owned.as_str()
                };
                assert!(self.cans.iter().all(|can| can.0 != id), "looted {id}, which we threw out");
                let Some(&(id, _, position)) = self.wrecks.iter().find(|w| w.0 == id && self.shows(w)) else {
                    return Some(Err(no_object(id)));
                };
                if norm(sub(position, self.position)) > LOOT_REACH_M {
                    let why = "Get within 2.5 km of it first (approach)";
                    return Some(Err(anyhow!(GameError::new(-32000, "too_far", why))));
                }
                if command == "list_container" {
                    self.emptying.iter_mut().filter(|due| due.1 == id).for_each(|due| due.0 += OPENED_S);
                    return Some(Ok(json!({"ball_id": id, "items": self.held_by(id)})));
                }
                let mps = norm(self.velocity);
                if self.sealed.contains(&id) || mps > self.loot_mps {
                    let orders = self.calls.entry(id.into()).or_default();
                    *orders += 1;
                    assert!(*orders <= 2, "went back to {id}");
                    return Some(Err(anyhow!(GameError::new(-32000, "refused", "The game refused it"))));
                }
                self.emptying.push((self.time_s + self.takes_s("loot", &Value::Null) + self.emptied_s, id));
                self.looted_mps.push(mps);
                if let Some(on_loot) = &self.on_loot {
                    on_loot();
                }
                json!({"contents": self.held_by(id), "pending": true})
            }
            "stack_all" if self.room_m3.is_some() => {
                let stacks = self.junk.len();
                self.merges.push((self.time_s, self.position, stacks));
                json!({"issued": true, "pending": true, "stacks_before": stacks, "stacks_after": stacks})
            }
            "list_cargo" if self.room_m3.is_some() => {
                if let Some((since_s, _, stacks)) = self.merges.last() {
                    let gone = ((self.time_s - since_s) * MERGES_PER_S) as usize;
                    self.junk.truncate(stacks.saturating_sub(gone).max(1));
                }
                let free = self.room_m3.unwrap() - JUNK_M3 * self.junk.len() as f64;
                let stack = |id| json!({"item_id": id, "container_id": 1, "type_name": "Iron sulfide",
                    "quantity": 24_000.0, "volume": JUNK_M3});
                json!({
                    "containers": [{"container_id": 1, "capacity": 350.0, "free": free, "dedicated": false}],
                    "items": self.junk.iter().map(stack).collect::<Vec<_>>()
                })
            }
            "jettison" if !self.may_throw() => {
                let why = "Still in your cargo: 1 (the game allows 5 jettisons in 5 minutes; try again in about 47 s)";
                return Some(Err(anyhow!(GameError::new(-32000, "game_error", why))));
            }
            "jettison" => {
                self.thrown_s.push(self.time_s);
                let out = args["item_ids"].as_array().unwrap();
                self.junk.retain(|id| !out.contains(&json!(id)));
                self.cans.push((format!("can-{}", self.cans.len()), self.position));
                self.events.push("object_added");
                json!({"issued": true})
            }
            "list_charges"
                if args["module_id"]
                    .as_u64()
                    .is_some_and(|id| self.lensless_lasers.contains(&id)) =>
            {
                json!({"loaded": null, "available": []})
            }
            "list_abilities" if self.lasers.iter().any(|&id| self.laser_is_cooling(id)) => {
                let modules: Vec<Value> = self
                    .lasers
                    .iter()
                    .copied()
                    .filter(|&id| self.laser_is_cooling(id))
                    .map(|id| json!({"module_id": id, "name": "Cutting Laser", "online": true, "cooldown": true}))
                    .collect();
                json!({"ship_powered": true, "modules": modules})
            }
            "start_mining" if args["module_id"] == EXTRACTOR_ID => {
                let reaches = self.rift.is_some_and(|rift| norm(sub(rift, self.position)) < EXTRACTOR_REACH_M);
                assert!(reaches, "extracts out of reach of a rift, at {:?}", self.position);
                self.crude += 1.0;
                json!({"issued": true})
            }
            "get_beam_state" if args["module_id"] == EXTRACTOR_ID => {
                json!({"range": EXTRACTOR_REACH_M, "firing": false})
            }
            "list_cargo" if self.crude > 0.0 => {
                json!({"items": [{"type_name": "Crude Matter", "quantity": self.crude, "volume": self.crude}]})
            }
            "start_mining" => {
                let laser_id = args["module_id"].as_u64().unwrap();
                assert!(
                    self.lasers.contains(&laser_id),
                    "start_mining for unknown laser {laser_id} (fitted {:?})",
                    self.lasers
                );
                if let Some(&(code, msg)) = self.laser_start_errors.get(&laser_id) {
                    return Some(Err(anyhow!(GameError::new(-32000, code, msg))));
                }
                if self.stopping_until_s.get(&laser_id).is_some_and(|&until| self.time_s < until) {
                    return Some(Err(anyhow!(GameError::new(-32000, "stopping", "Beam is still stopping"))));
                }
                if self.laser_hot_until_s.get(&laser_id).is_some_and(|&until| self.time_s < until) {
                    return Some(Err(anyhow!(GameError::new(-32000, "TooHot", "laser is too hot"))));
                }
                if self.laser_is_cooling(laser_id) {
                    self.fired_hot += 1;
                    let why = format!("No fitted module can mine right now: module {laser_id} cooldown");
                    return Some(Err(anyhow!(GameError::new(-32000, "game_error", why))));
                }
                let aim = [at("x"), at("y"), at("z")];
                let id = args["ball_id"].as_str().unwrap();
                self.beams_started.push((laser_id, id.into(), aim));
                if self.lasers.len() == 1 || laser_id == self.lasers[0] {
                    self.cut_at.push((id.into(), aim));
                }
                if self.time_s < self.landed_s + self.laser_settles_s {
                    if self.refuses_at_order {
                        return Some(Err(anyhow!(GameError::new(-32000, "game_error", NOT_ACTIVATED))));
                    }
                    self.events.push("beam_failed");
                    return Some(Ok(json!({"issued": true})));
                }
                let elsewhere = self.others.iter().find(|other| other.0 == id).map(|other| (other.1, other.2));
                let rock = elsewhere.or(self.rock).expect("there is a rock to mine");
                self.beams.insert(
                    laser_id,
                    Beam {
                        rock,
                        since_s: self.time_s, from: aim, to: aim, moved_s: self.time_s, hit: None, bored_s: 0.0,
                    },
                );
                self.peak_concurrent_beams = self.peak_concurrent_beams.max(self.beams.len());
                json!({"issued": true})
            }
            "aim_mining" => {
                let laser_id = args["module_id"].as_u64().unwrap_or(LASER_ID);
                let aim = [at("x"), at("y"), at("z")];
                let beam = self.beams.get_mut(&laser_id).expect("the beam is on when it is moved");
                (beam.from, beam.to, beam.moved_s, beam.bored_s) = (beam.to, aim, self.time_s, 0.0);
                self.beams_aimed.push((laser_id, self.time_s, aim));
                if self.lasers.len() == 1 || laser_id == self.lasers[0] {
                    self.aims.push((self.time_s, aim));
                }
                json!({"aimed": true})
            }
            "stop_mining" => {
                let laser_id = args["module_id"].as_u64().unwrap_or(LASER_ID);
                let Some(beam) = self.beams.remove(&laser_id) else {
                    return Some(Err(anyhow!(GameError::new(-32000, "not_firing", "The beam is not on"))));
                };
                self.beams_stopped.push(laser_id);
                self.cuts_s.push(self.time_s - beam.since_s);
                self.cut_s.insert(laser_id, self.time_s);
                if self.beam_stopping_s > 0.0 {
                    self.stopping_until_s.insert(laser_id, self.time_s + self.beam_stopping_s);
                }
                json!({"issued": true})
            }
            "get_beam_state" if self.other_ship.is_some() && self.ship.item_id != 1 => {
                self.strange_modules += 1;
                let why = "The module is not fitted to your ship";
                return Some(Err(anyhow!(GameError::new(-32000, "game_error", why))));
            }
            "get_rock_analysis" if !self.rock_solid.is_empty() || !self.unanalyzed_rocks.is_empty() => {
                let id = args["ball_id"]
                    .as_str()
                    .map(str::to_owned)
                    .or_else(|| args["ball_id"].as_u64().map(|n| n.to_string()))
                    .unwrap_or_default();
                if self.unanalyzed_rocks.contains(&id) {
                    json!({
                        "ball_id": args["ball_id"],
                        "lost": false,
                        "analyzed_share": 0.0,
                        "analyzed": 0,
                        "solid": 0,
                        "dwell_s": 0.0,
                        "snr": 0.0,
                        "materials": []
                    })
                } else {
                    let Some(&solid) = self.rock_solid.get(&id) else {
                        return Some(Err(anyhow!(GameError::new(
                            -32000,
                            "not_a_rock",
                            format!("Object {id} is no composite rock loaded near you"),
                        ))));
                    };
                    json!({
                        "ball_id": args["ball_id"],
                        "lost": false,
                        "analyzed_share": 1.0,
                        "analyzed": solid,
                        "solid": solid,
                        "dwell_s": 0.0,
                        "snr": 0.0,
                        "materials": []
                    })
                }
            }
            "get_beam_state" => {
                let laser_id = args["module_id"].as_u64().unwrap_or(LASER_ID);
                let beam = self.beams.get(&laser_id).copied();
                let stopping = self
                    .stopping_until_s
                    .get(&laser_id)
                    .is_some_and(|&until| self.time_s < until);
                let rock_m = beam.map(|beam| norm(sub(beam.rock.0, self.position)));
                let hit_id = beam.map(|b| {
                    self.beam_leftover_hit(b)
                        .or_else(|| self.beam_fragment_hit(b))
                        .unwrap_or("rock-1")
                        .to_owned()
                });
                let (hits, reach, hit_ball_id) = match (beam.and_then(|b| self.beam_hits_for(b)), hit_id) {
                    (Some(true), Some(id)) => (Some(true), rock_m, Some(id)),
                    (Some(true), None) => (Some(true), rock_m, Some("rock-1".to_owned())),
                    (Some(false), _) => (Some(self.wall_m.is_some()), self.wall_m.or(Some(BEAM_RANGE_M)), None),
                    (None, _) => (None, None, None),
                };
                json!({
                    "firing": beam.is_some() || stopping,
                    "stopping": stopping,
                    "hitting": hits,
                    "reach": reach,
                    "hit_ball_id": hit_ball_id
                })
            }
            "take" => {
                let id = args["ball_id"].as_str().unwrap();
                let Some((_, units, place)) = self.loose.iter().find(|piece| piece.0 == id) else {
                    return Some(Err(no_object(id)));
                };
                if norm(sub(*place, self.position)) - piece_m(*units) > TAKE_REACH_M {
                    return Some(Err(anyhow!(GameError::new(-32000, "game_error", "too_far"))));
                }
                self.taken.push(id.to_owned());
                self.taken_times_s.push((id.to_owned(), self.time_s));
                if !self.beams.is_empty() {
                    self.taken_while_lit.push(id.to_owned());
                }
                if self.concurrent_reels {
                    if !self.reels.iter().any(|(existing, _)| existing == id) {
                        self.reels.push((id.to_owned(), self.time_s));
                    }
                } else {
                    self.reel = Some((id.to_owned(), self.time_s));
                }
                json!({"issued": true})
            }
            "answer_prompt" => {
                assert_eq!((&args["prompt_id"], &args["option"]), (&json!(FULL_BOX), &json!("ok")));
                assert!(std::mem::take(&mut self.full_box), "answered a box that was not open");
                json!({"answered": true})
            }
            "list_cargo" if self.aboard > 0.0 || self.ore_room.is_finite() => json!({
                "containers": [
                    {"container_id": 1, "free": self.ore_room, "dedicated": false},
                    {"container_id": 2, "free": 90.0, "dedicated": true}
                ],
                "items": [{"type_name": "Silicate Ore", "quantity": self.aboard, "volume": self.aboard}]
            }),
            "get_direction" => {
                let id = args["ball_id"].as_str().unwrap();
                let Some((centre, radius)) = self.ball(id) else {
                    return Some(Err(no_object(id)));
                };
                let to = sub(centre, self.shown().0);
                let way = normalize(to);
                let right = normalize(cross(self.nose, [0.0, 1.0, 0.0])).unwrap_or([1.0, 0.0, 0.0]);
                let along = |axis: Vec3| way.map(|way| dot(way, axis));
                let distance = if self.laid.hulls.iter().any(|h| h.0 == id) {
                    (norm(to) - radius - HULL_M).max(0.0)
                } else {
                    norm(to) - radius
                };
                json!({
                    "direction": way, "centre_distance": norm(to), "distance": distance,
                    "ahead": along(self.nose), "right": along(right), "up": along(cross(right, self.nose))
                })
            }
            _ => return None,
        }))
    }
}

/// The character number of the ship's own pilot.
pub const OUR_PILOT: u64 = 1_000_001;

/// That of another one.
pub fn pilot_id(name: &str) -> u64 {
    1_000_000 + name.bytes().map(u64::from).sum::<u64>()
}

/// How large a loose piece of so many units is.
fn piece_m(units: f64) -> f64 {
    5.0 * units.cbrt()
}

fn no_object(id: &str) -> anyhow::Error {
    let text = format!("No object {id} near your ship: use a ball_id from list_nearby");
    anyhow!(GameError::new(-32000, "game_error", text))
}

/// What each connection to the game has for itself.
struct Wire {
    /// Requests that the game would take here at `at_s`.
    room: f64,
    at_s: f64,
    /// How long requests have waited for room so far.
    waited_s: f64,
    /// The latest requests with their times, for the message when there are too many.
    lately: VecDeque<(f64, String)>,
    /// Whether an answer was lost here. It is of no more use then.
    is_cut: bool,
    /// What all connections know, as in the client.
    kept: Arc<Mutex<Kept>>,
}

impl Default for Wire {
    fn default() -> Self {
        Self { room: REQUESTS_AT_ONCE, at_s: 0.0, waited_s: 0.0, lately: VecDeque::new(), is_cut: false, kept: Arc::default() }
    }
}

impl Wire {
    /// Takes `count` requests from what the game allows. Returns how long they have to wait for that.
    fn take(&mut self, count: usize, now_s: f64) -> f64 {
        self.room = (self.room + (now_s - self.at_s) * REQUESTS_PER_S).min(REQUESTS_AT_ONCE) - count as f64;
        self.at_s = now_s;
        let wait_s = (-self.room).max(0.0) / REQUESTS_PER_S;
        self.waited_s += wait_s;
        wait_s
    }

    /// The latest requests, one after the other.
    fn told(&self) -> String {
        self.lately.iter().map(|(at_s, what)| format!("{at_s:.2} {what}")).collect::<Vec<_>>().join("; ")
    }
}

/// Who has the game in hand: a test, or for a moment one of several connections.
trait Reach {
    fn on<T>(&mut self, act: impl FnOnce(&mut LeapGame, &mut Wire) -> T) -> T;
    fn see<T>(&self, look: impl FnOnce(&LeapGame) -> T) -> T;
    /// Opens another connection, unless the game takes none.
    fn open(&self) -> Result<GameLink>;
}

impl Reach for LeapGame {
    fn on<T>(&mut self, act: impl FnOnce(&mut LeapGame, &mut Wire) -> T) -> T {
        let mut wire = std::mem::take(&mut self.wire);
        let told = act(self, &mut wire);
        self.wire = wire;
        told
    }

    fn see<T>(&self, look: impl FnOnce(&LeapGame) -> T) -> T {
        look(self)
    }

    fn open(&self) -> Result<GameLink> {
        bail!("the test has the game to itself")
    }
}

/// One of the connections to a game that serves several.
pub struct GameLink {
    game: Rc<RefCell<LeapGame>>,
    wire: Wire,
}

impl Reach for GameLink {
    fn on<T>(&mut self, act: impl FnOnce(&mut LeapGame, &mut Wire) -> T) -> T {
        act(&mut self.game.borrow_mut(), &mut self.wire)
    }

    fn see<T>(&self, look: impl FnOnce(&LeapGame) -> T) -> T {
        look(&self.game.borrow())
    }

    fn open(&self) -> Result<GameLink> {
        ensure!(!self.see(|game| game.printer.borrow().has_no_link), "no connection");
        let mut link = Self::to(&self.game);
        link.wire.kept = Arc::clone(&self.wire.kept);
        Ok(link)
    }
}

impl GameLink {
    fn to(game: &Rc<RefCell<LeapGame>>) -> Self {
        Self { game: Rc::clone(game), wire: Wire { at_s: game.borrow().time_s, ..Wire::default() } }
    }

    /// The game itself, for a test that plays a part in it, such as that of another ship's game. Each hold of it ends
    /// before the connection closes.
    pub fn game(&self) -> Rc<RefCell<LeapGame>> {
        Rc::clone(&self.game)
    }
}

/// Lets time pass for everyone who has a connection.
async fn pass_on(link: &mut impl Reach, seconds: f64) {
    tokio::time::sleep(Duration::from_secs_f64(seconds)).await;
    link.on(|game, _| game.catch_up());
}

/// Takes `count` requests from what the game allows on a connection, after a wait for room as in the client.
async fn take_requests(link: &mut impl Reach, count: usize, what: String) {
    let wait_s = link.on(|game, wire| {
        game.catch_up();
        wire.lately.push_back((game.time_s, what));
        while wire.lately.len() > 60 {
            wire.lately.pop_front();
        }
        let (now_s, wait_s) = (game.time_s, wire.take(count, game.time_s));
        assert!(wait_s == 0.0 || !game.leaping() || game.may_wait_s > NO_ROOM_S, "a Leap has to wait {wait_s:.2} s for room at {now_s:.1} s");
        assert!(wire.waited_s < game.may_wait_s, "more requests than the game takes at {now_s:.1} s: {}", wire.told());
        wait_s
    });
    pass_on(link, wait_s).await;
}

/// Whether the game still answers. The client waits some time for that, but only once.
async fn hear(link: &mut impl Reach) -> Result<()> {
    ensure!(!link.on(|_, wire| wire.is_cut), "no connection");
    let is_mute = |game: &mut LeapGame, _: &mut Wire| (game.time_s >= game.mute_s).then(|| game.gives_up_after.take());
    if let Some(waits) = link.on(is_mute) {
        tokio::time::sleep(waits.unwrap_or_default()).await;
        bail!(NO_ANSWER);
    }
    Ok(())
}

async fn call_on(link: &mut impl Reach, command: &str, arguments: Value) -> Result<Value> {
    let is_leap_module = arguments["module_id"] == LEAP_ID;
    let (takes_s, order_s) = link.on(|game, _| {
        game.count(command);
        (game.takes_s(command, &arguments), game.order_s)
    });
    take_requests(link, 1, command.to_owned()).await;
    let held_s = link.on(|game, _| game.holds_back_s(command, &arguments));
    pass_on(link, held_s).await;
    // A Leap engages at once, and the game answers when the ship shows it. A printer is as quick, and only a wreck that is
    // in view when the order comes can be looted.
    let is_at_once = matches!(command, "activate_module" | "start_job" | "collect_output" | "loot")
        || takes_s == FUEL_LOCKED_S;
    pass_on(link, if is_at_once { 0.0 } else { takes_s }).await;
    hear(link).await?;
    let reply = link.on(|game, wire| {
        if takes_s != READ_S && !game.holds_lease() {
            game.busy()?;
        }
        if ["fly_to", "activate_module"].contains(&command) && arguments["module_id"] != REPAIR_ID {
            game.leased_flight = game.holds_lease();
        }
        let reply = game.answer(command, arguments);
        wire.is_cut = is_lost(&reply);
        anyhow::Ok(reply)
    })?;
    pass_on(link, if is_at_once { takes_s } else { 0.0 }).await;
    if takes_s == order_s || command == "activate_module" || (command == "deactivate_module" && is_leap_module) {
        let late_s = link.on(|game, _| game.late_reply_s);
        pass_on(link, late_s).await;
    }
    reply
}

fn is_batchable_read(command: &str) -> bool {
    command.starts_with("get_")
        || command.starts_with("list_")
        || matches!(command, "look_around" | "show_info" | "status" | "ping" | "describe_command")
}

async fn call_batch_on(link: &mut impl Reach, calls: &[(&str, Value)]) -> Result<Vec<Result<Value>>> {
    // A batch counts as one request more than it has calls.
    let what = calls.iter().map(|(command, _)| *command).collect::<Vec<_>>().join("+");
    take_requests(link, calls.len() + 1, what).await;
    let held_s = link.on(|game, _| game.stop_mining_wait_s());
    pass_on(link, held_s).await;
    hear(link).await?;
    // The replies tell how it was when the game got the question; the game accepts only read-only calls in a batch.
    let mut replies = Vec::new();
    for (command, arguments) in calls {
        let gap_s = link.on(|game, _| game.reply_gap_s);
        if gap_s > 0.0 && !replies.is_empty() {
            pass_on(link, gap_s).await;
        }
        if !is_batchable_read(command) {
            replies.push(Err(anyhow::anyhow!("batch allows read-only commands only, not {command}")));
            continue;
        }
        replies.push(link.on(|game, _| {
            game.count(command);
            game.answer(command, arguments.clone())
        }));
    }
    pass_on(link, READ_S).await;
    Ok(replies)
}

async fn wait_event_on(link: &mut impl Reach, names: &[&str], timeout: Duration) -> Option<Value> {
    let until_s = timeout.as_secs_f64()
        + link.on(|game, _| {
            game.catch_up();
            game.time_s
        });
    loop {
        let (told, now_s) = link.on(|game, _| (game.next_event(names), game.time_s));
        if told.is_some() || now_s + STEP_S / 2.0 >= until_s {
            return told;
        }
        pass_on(link, STEP_S).await;
    }
}

macro_rules! serve {
    ($($link:ty),*) => {$(
        impl GhostClient for $link {
            type Beside = GameLink;

            async fn call(&mut self, command: &str, arguments: Value) -> Result<Value> {
                call_on(self, command, arguments).await
            }

            async fn beside(&self) -> Result<GameLink> {
                self.open()
            }

            async fn call_batch(&mut self, calls: &[(&str, Value)]) -> Result<Vec<Result<Value>>> {
                call_batch_on(self, calls).await
            }

            async fn wait_event(&mut self, names: &[&str], timeout: Duration) -> Result<Option<Value>> {
                Ok(wait_event_on(self, names, timeout).await)
            }

            async fn try_claim(&mut self, _controller_id: &str, _ttl_seconds: u32) -> Result<Value> {
                take_requests(self, 1, "claim".to_owned()).await;
                pass_on(self, READ_S).await;
                self.on(|game, _| game.lease_out())
            }

            async fn release(&mut self) -> Result<()> {
                take_requests(self, 1, "release".to_owned()).await;
                pass_on(self, READ_S).await;
                self.on(|game, _| game.take_lease_back());
                Ok(())
            }

            fn holds_lease(&self) -> bool {
                self.see(|game| game.mock.holds_lease())
            }

            fn kept(&mut self) -> Option<gmind_client::KeptGuard<'_>> {
                Some(gmind_client::KeptGuard::Locked(self.wire.kept.lock().unwrap()))
            }

            fn since_landing(&self) -> Option<Duration> {
                self.see(|game| Duration::try_from_secs_f64(game.time_s - game.landed_s).ok())
            }

            fn recent_events(&self, name: &str, within: Duration) -> Option<Vec<Value>> {
                self.see(|game| Some(game.signals.feed.recent(name, within)))
            }

            fn set_harmless(&self, ships: HashSet<String>) {
                self.see(|game| game.signals.feed.set_harmless(ships));
            }

            fn is_in_front(&self) -> Option<bool> {
                self.see(|game| game.in_front)
            }
        }
    )*};
}

serve!(LeapGame, GameLink);

impl LeapGame {
    /// What its connections know, for another one that a test double opens.
    pub(crate) fn known(&self) -> Arc<Mutex<Kept>> {
        Arc::clone(&self.wire.kept)
    }

    pub async fn pass(&mut self, seconds: f64) {
        pass_on(self, seconds).await;
    }

    /// Lets `flown` have the game over one connection and as many as it opens beside that.
    pub async fn share<T>(&mut self, flown: impl AsyncFnOnce(GameLink) -> T) -> T {
        let elsewhere = Self::new([1.0, 0.0, 0.0], [0.0; 3], 0.0);
        let shared = Rc::new(RefCell::new(std::mem::replace(self, elsewhere)));
        let told = flown(GameLink::to(&shared)).await;
        *self = Rc::into_inner(shared).expect("all connections are closed").into_inner();
        told
    }

    /// Brings the ship up to the clock.
    pub fn catch_up(&mut self) {
        let steps = (self.clock.elapsed().as_secs_f64() / STEP_S + 1e-3).floor();
        self.clock += Duration::from_secs_f64(steps * STEP_S);
        self.advance(steps * STEP_S);
    }

    fn count(&mut self, command: &str) {
        *self.calls.entry(command.into()).or_default() += 1;
        self.requests += 1;
        if self.danger == Some((self.requests, true)) {
            self.signal("locked_by", json!({}));
            self.events.push("locked_by");
        }
    }

    fn may_throw(&self) -> bool {
        self.thrown_s.iter().filter(|at| self.time_s - **at < 300.0).count() < THROWS
    }

    /// How long the game takes for a command.
    fn takes_s(&self, command: &str, args: &Value) -> f64 {
        match command {
            "refuel" if !self.emptying.is_empty() => FUEL_LOCKED_S,
            "jettison" if !self.may_throw() => THROW_REFUSED_S,
            "loot" | "refuel" | "jettison" => CARGO_S + self.hold_slow_s,
            "start_job" => START_JOB_S + self.hold_slow_s,
            "collect_output" => COLLECT_S + self.hold_slow_s,
            "stack_all" => self.order_s + self.hold_slow_s,
            "look_around" => READ_S,
            // The gun takes a new aim (and releases a held beam) as soon as the game hears of it.
            "aim_weapon" | "stop_weapon" => READ_S,
            "activate_module" => self.engaged_s,
            "deactivate_module" if args["module_id"] == LEAP_ID => self.release_reply_s.unwrap_or_else(|| {
                if (self.order_s - DEFAULT_ORDER_S).abs() < 1e-9 {
                    DEFAULT_RELEASED_S
                } else {
                    self.order_s
                }
            }),
            "start_mining" | "stop_mining" if self.mining_order_s.is_some() => {
                self.mining_order_s.unwrap()
            }
            "jump" => self.gate_loads_s.front().copied().unwrap_or(self.order_s),
            _ if command.starts_with("get_") || command.starts_with("list_") => READ_S,
            _ => self.order_s,
        }
    }

    /// How long the client holds back a command. `stop_mining` runs inside the client's single
    /// `Bridge.pump_one` worker and blocks every other command across all links until it settles.
    fn holds_back_s(&mut self, command: &str, args: &Value) -> f64 {
        let takes_s = self.takes_s(command, args);
        let stop_wait_s = self.stop_mining_wait_s();
        if command == "stop_mining" {
            self.stop_mining_free_s = self.time_s + stop_wait_s + takes_s;
            return stop_wait_s;
        }
        let hold_wait_s = if matches!(command, "loot" | "refuel" | "jettison" | "start_job" | "collect_output" | "stack_all") {
            self.hold_free_s = self.time_s + takes_s;
            0.0
        } else if self.holds_back && takes_s != READ_S {
            (self.hold_free_s - self.time_s).max(0.0)
        } else {
            0.0
        };
        stop_wait_s.max(hold_wait_s)
    }

    fn stop_mining_wait_s(&self) -> f64 {
        (self.stop_mining_free_s - self.time_s).max(0.0)
    }

    fn answer(&mut self, command: &str, arguments: Value) -> Result<Value> {
        let direct_printer_fit = command == "install_module"
            && arguments["item_id"].as_i64() == Some(-(PRINTER_ID as i64));
        let mut told = match self.reply(command, &arguments) {
            Some(reply) => reply,
            None => self.mock.answer(command, arguments),
        };
        if direct_printer_fit && told.is_ok() {
            self.printer.borrow_mut().finish_direct_fit(self.time_s);
        }
        let debris = self.refiner.as_ref().map_or(0, |refiner| refiner.debris);
        if let (Ok(hold), "list_cargo", 1..) = (&mut told, command, debris) {
            let stack = json!({"item_id": 9_001, "type_name": "Debris", "quantity": debris, "volume": 0.15});
            hold["items"].as_array_mut().unwrap().push(stack);
        }
        let printed_kg = if self.printer.borrow().stock.is_none() { self.printer.borrow().fuel_kg } else { 0.0 };
        if let (Ok(hold), "list_cargo", 1.0..) = (&mut told, command, printed_kg) {
            let stack = json!({"item_id": 9_002, "type_name": "D-Fuel", "type_id": 98667, "quantity": printed_kg});
            hold["items"].as_array_mut().unwrap().push(stack);
        }
        if let (Ok(told), "list_abilities" | "list_modules", Some(shield)) = (&mut told, command, &self.shield) {
            told["modules"].as_array_mut().unwrap().push(shield.told(self.time_s));
        }
        if let (Ok(told), "list_abilities" | "list_modules", true) = (&mut told, command, self.is_dark) {
            if command == "list_abilities" {
                told["ship_powered"] = json!(false);
            }
            for module in told["modules"].as_array_mut().into_iter().flatten() {
                module["online"] = json!(false);
                for ability in module.get_mut("abilities").and_then(Value::as_array_mut).into_iter().flatten() {
                    (ability["usable"], ability["reason"]) = (json!(false), json!("ship_powered_off"));
                }
            }
        }
        told
    }

    fn printer_reply(&self, command: &str, args: &Value) -> Option<Result<Value>> {
        self.printer.borrow_mut().reply(command, args, self.time_s)
    }

    fn refiner_reply(&mut self, command: &str, args: &Value) -> Option<Result<Value>> {
        let does = match self.cast_phase() {
            _ if self.leaping() => "leap",
            Some((phase @ ("charge" | "formation" | "transit"), _)) => phase,
            _ if norm(self.velocity) > 1.0 => "flight",
            _ => "rest",
        };
        let printers = if command == "list_industry" { self.printer_reply(command, args) } else { None };
        let refiner = self.refiner.as_mut()?;
        if command == "list_industry" {
            let mut listed = printers.map_or_else(|| json!({"modules": []}), Result::unwrap);
            listed["modules"].as_array_mut().unwrap().push(refiner.listed(self.time_s));
            return Some(Ok(listed));
        }
        (args["module_id"] == REFINER_ID).then(|| refiner.reply(command, args, self.time_s, does))
    }

    fn lease_out(&mut self) -> Result<Value> {
        self.busy()?;
        self.leases.push((self.time_s, true));
        self.mock.set_holds_lease(true);
        Ok(json!({"ok": true}))
    }

    fn take_lease_back(&mut self) {
        self.leases.push((self.time_s, false));
        if std::mem::take(&mut self.leased_flight) {
            self.end_leap();
            self.end_flight("stopped");
        }
        self.mock.set_holds_lease(false);
    }

    /// The first of the named events that has come since the last wait. The others are over then.
    fn next_event(&mut self, names: &[&str]) -> Option<Value> {
        let (now_s, mut emptied) = (self.time_s, RAILGUN_ID);
        for gun in self.gun.iter_mut().chain(self.second_gun.iter_mut()).chain(self.extra_guns.iter_mut()) {
            if gun.empty_s.is_some_and(|at_s| now_s >= at_s) {
                (gun.empty_s, emptied) = (None, gun.id);
                self.events.push("module_empty");
            }
        }
        let news = std::mem::take(&mut self.events);
        let removed = std::mem::take(&mut self.removed_ids);
        // A combat event ends every wait.
        let name = *["locked_by"].iter().chain(names).find(|name| news.contains(name))?;
        let (prompt_id, prompt_text) = self.foreign_prompt.take().unwrap_or((
            FULL_BOX,
            "21.00 cargo units would be required to complete this operation.",
        ));
        let box_of_full_hold = json!({
            "options": "ok", "prompt_id": prompt_id, "title": "Not Enough Cargo Space",
            "text": prompt_text
        });
        let payload = match name {
            "prompt_opened" => box_of_full_hold,
            "scan_finished" => json!({"outcome": self.scan_outcome.0, "reason": self.scan_outcome.1}),
            "module_empty" => json!({"module_id": emptied, "charge_type_id": 98687}),
            "beam_failed" => json!({"reason": NOT_ACTIVATED}),
            "object_removed" => json!({"ball_id": removed.into_iter().next().unwrap_or_default()}),
            _ => json!({}),
        };
        Some(json!({"event": name, "payload": payload}))
    }
}

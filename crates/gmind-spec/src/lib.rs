//! Shared mission specification, schema, linter, policies, telemetry, and runtime types for Ghost Mind.

#![cfg_attr(test, allow(clippy::disallowed_methods))]

pub const BUILD_VERSION: &str = env!("GMIND_BUILD_VERSION");
pub const GIT_SHA: &str = env!("GMIND_GIT_SHA");
pub const BUILD_TARGET: &str = env!("GMIND_TARGET");

pub mod ballistics;
pub mod daemon_core;
pub mod detour;
pub mod dock_types;
pub mod duel;
pub mod escape;
pub mod friends;
pub mod fuel;
pub mod group_fire;
pub mod gun_power;
pub mod helm;
pub mod industry_types;
pub mod kills;
pub mod lint;
pub mod mission;
pub mod overlay;
pub mod pace;
pub mod policy_fn;
pub mod raid;
pub mod resolve;
pub mod run_options;
pub mod safety;
pub mod script_ipc;
pub mod shields;
pub mod sightings;
pub mod signature;
pub mod slug_core;
pub mod solids;
pub mod spar;
pub mod stack_file;
pub mod step;
pub mod telemetry;
pub mod track;
pub mod when;
pub mod wreck_clock;

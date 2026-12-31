//! Navigation, Leap, cast, docking, escape, and safety-gated execution primitives for Ghost Mind.

#![cfg_attr(test, allow(clippy::disallowed_methods))]

pub use gmind_spec::{
    BUILD_TARGET, BUILD_VERSION, GIT_SHA,
    daemon_core as daemon,
    duel, friends, fuel, group_fire, lint, mission, overlay, raid, safety, shields, sightings,
    signature, slug_core as slug_print, spar, stack_file as stack, step, telemetry, when,
};

pub mod resolve {
    pub use crate::exec::resolve_target_settling;
    pub use gmind_spec::resolve::*;
}

pub mod runner {
    pub use gmind_spec::run_options::*;
}

pub mod exec;
pub mod guard;

pub use gmind_spec::detour::{DetourQuery, DetourReply, WaypointDetourHook};
pub use gmind_spec::script_ipc;
pub use gmind_spec::step::parse_mission_str;

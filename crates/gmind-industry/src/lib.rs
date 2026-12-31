//! Crafting, fitting, Creche, harvesting, mining beam, and pickup step executors for Ghost Mind.

#![cfg_attr(test, allow(clippy::disallowed_methods))]

pub use gmind_nav::{guard, resolve};
pub use gmind_spec::{
    BUILD_TARGET, BUILD_VERSION, GIT_SHA,
    daemon_core as daemon,
    duel, friends, fuel, group_fire, industry_types as arbiter, lint, mission, overlay, raid,
    run_options as runner, safety, shields, sightings, signature, slug_core as slug_print, spar,
    stack_file as stack, step, telemetry, when,
};

pub mod exec;

pub use gmind_spec::detour::{DetourQuery, DetourReply, WaypointDetourHook};
pub use gmind_spec::script_ipc;
pub use gmind_spec::step::parse_mission_str;

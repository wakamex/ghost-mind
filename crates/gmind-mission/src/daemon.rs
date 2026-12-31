//! Long-running daemon mode with client reconnect backoff, live `stack.toml` hot-reload,
//! continuous idle safety-chain guard, clean `--stop` cancellation, and external JSON plugin hooks.

pub use gmind_spec::daemon_core::*;

use crate::overlay::{
    LocalOverlay, PilotThreatAction, load_overlay_from, overlay_written,
};
use crate::safety::{
    SafetyLimits, SafetySnapshot, StaggeredPollCache, build_live_world_state_from_tick, hull_base,
    read_live_tick_batch,
};
use crate::telemetry::LogSink;
use anyhow::{Context, Result};
use ghost_world::atlas::Atlas;
use ghost_world::safety_filter::{ChainState, RiskEnvelope, SafetyCalibration, chain};
use gmind_client::GhostClient;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

mod shadow;
mod swap;
#[cfg(test)]
mod tests;

pub use shadow::run_shadow_session;
#[doc(hidden)]
pub use shadow::ContactTracker;
pub use swap::{SwapOptions, SwapReport, execute_daemon_swap, verify_staged_binary};
pub(crate) use swap::spawn_detached_process;

#[allow(unused_imports)]
use shadow::*;
#[allow(unused_imports)]
use swap::*;

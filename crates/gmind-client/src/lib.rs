//! Cross-platform Ghost Protocol client for EVE Frontier.
//!
//! Speaks JSON-RPC 2.0 over the game's Unix domain socket (4-byte big-endian length-prefixed
//! frames on macOS and Linux) or message-mode named pipe (on Windows). Exposes a minimal
//! `GhostClient` async trait shared between the live `Client` and the offline `MockClient`.

pub mod catalog;
pub mod client;
pub mod events;
pub mod mock;
pub mod registry;
pub mod secret_file;
pub mod token_store;
pub mod traits;
pub mod transport;

pub use catalog::{time_limit, time_limit_beside, CatalogCommand, CatalogSchema, WALLET_COMMANDS, goes_beside_flight, scope_of};
pub use client::{CTL_VERSION, Client, DEFAULT_SCOPES, VALID_SCOPES};
pub use events::EventFeed;
pub use mock::{MockCallRecord, MockClient, validate_command_arguments};
pub use registry::{
    Endpoint, Instance, InstanceStatus, RegistryEntry, STALE_HEARTBEAT_SECS, app_root, instances,
    instances_in, process_alive, registry_dir, scan_registry, scan_registry_in, select_instance,
};
pub use token_store::{TokenRecord, default_token_dir, lease_file, load_token, save_token};
pub use traits::{
    GameError, GhostClient, HullSince, Kept, KeptGuard, KeptReply, KillLeft, LeapFitSig, Listed, MAX_BATCH_CALLS,
    ObservedShipSample, RaiderRange, SolidKey, SolidPart, StoodHullBase, Struck, rate_limit_wait,
};
pub use transport::{MAX_REPLY_FRAME_BYTES, MAX_REQUEST_FRAME_BYTES};

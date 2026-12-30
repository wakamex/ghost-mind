#[cfg(feature = "comms")]
mod comms;
mod daemon;
mod data;
mod mission;
mod observe;

#[cfg(feature = "comms")]
pub(crate) use comms::{character_in_game, cmd_comms, comms_files, nostr_to_npub_or_raw, read_signed, sign_text};
pub(crate) use daemon::{
    cmd_daemon_hand_back, cmd_daemon_park, cmd_daemon_run, cmd_daemon_shadow, cmd_daemon_status,
    cmd_daemon_stop, cmd_daemon_swap, cmd_update, daemon_status_file,
};
pub(crate) use data::{cmd_atlas, cmd_overlay, cmd_replay, cmd_when, cmd_wreck_round, parse_hold};
pub(crate) use mission::{
    cmd_diff, cmd_explain, cmd_hash, cmd_keygen, cmd_lint, cmd_pack, cmd_plan, cmd_roster, cmd_run,
    cmd_run_script, cmd_sign, cmd_stack, cmd_verify, saved_plan,
};
#[cfg(feature = "comms")]
pub(crate) use mission::{findings, parse_peer_kind, signature_state};
pub(crate) use observe::{
    cmd_call, cmd_call_serve, cmd_catalog, cmd_detour, cmd_doctor, cmd_events, cmd_instances, cmd_pair, cmd_status,
    cmd_steps,
};

pub mod bootstrap;

pub mod craft {
    pub use crate::craft_goal::{collect_craft_checks_from_goal, goal_cursor_is_unstarted_craft};
    pub use gmind_industry::exec::craft::*;
}

pub use gmind_combat::exec::{combat, cut_ship, wreck, wreck_fields};
pub use gmind_industry::exec::{beam, bursts, creche, fit, harvest};
pub use gmind_nav::exec::{
    ExecContext, Lookout, Progress, UNMET, can, cast, dock, dodge, duo_cast, escape, flight, gate,
    gun_power, home, jump, laid_cast, leap, nav, own_objects, pace, pickup, repair,
    resolve_target_settling, route, scan, shade, shell, shield, unseen, wait_peer, weave,
    what_is_lacking, wreck_clock,
};
#[cfg(test)]
pub use gmind_testgame::{creche_game, gun_game, hunter_game, leap_game};

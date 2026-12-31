//! Pack-hunt coordination over `gmind comms` (`Messenger`):
//! - Deterministic starting directional-scan cone per pack member (sorted member list + optional
//!   job seed) with zero pre-scan handshake.
//! - Immediate `cone_clear` announcements so co-located packmates (within [`PACK_COLOCATED_M`])
//!   skip already-covered cones and wrap around all 10 cones until every sector is covered,
//!   leaving no gap when a member is lost mid-scan or arrives late.
//! - Automatic fallback to an independent full 10-cone sweep when packmates land far apart
//!   (> [`PACK_COLOCATED_M`]).
//! - Fast `target_found` / `target_done` callouts reusable for both pack scanning and pack fighting.

use crate::resolve::{norm, sub};
use crate::spar::{Messenger, Received};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

/// Number of directional-scan cones covering the full 3D sphere (`scan::all_around_directions`).
pub const PACK_CONE_COUNT: usize = 10;

/// Maximum separation (m) between two packmates for a cleared directional-scan cone from one
/// ship to count as covering the same sky for the other. Ships farther apart sweep independently.
pub const PACK_COLOCATED_M: f64 = 50_000.0;

/// Fast peer-to-peer pack messages sent directly over `gmind comms` (`Messenger`).
///
/// Designed so both pack scanning and pack fighting share the same wire contract.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "pack_hunt", rename_all = "snake_case", deny_unknown_fields)]
pub enum PackMessage {
    /// Announces that a packmate finished directional-scan cone `cone` (`0..10`) in `system_id`
    /// from `origin` with no qualifying target found.
    ConeClear {
        job: String,
        system_id: u64,
        cone: u8,
        origin: [f64; 3],
        #[serde(default)]
        sweep: u32,
    },
    /// Fast contact / focus-fire callout when a packmate spots or engages a qualifying target.
    TargetFound {
        job: String,
        system_id: u64,
        pilot_id: u64,
        ball_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        position: Option<[f64; 3]>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        velocity: Option<[f64; 3]>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        distance_m: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        direction: Option<[f64; 3]>,
        origin: [f64; 3],
        #[serde(default)]
        engaging: bool,
    },
    /// Announces that a packmate finished or broke off an engagement on `ball_id`.
    TargetDone {
        job: String,
        system_id: u64,
        pilot_id: u64,
        ball_id: String,
        reason: String,
    },
}

impl PackMessage {
    pub fn read(body: &str) -> Option<Self> {
        serde_json::from_str(body).ok()
    }

    pub fn job(&self) -> &str {
        match self {
            Self::ConeClear { job, .. }
            | Self::TargetFound { job, .. }
            | Self::TargetDone { job, .. } => job,
        }
    }

    pub fn system_id(&self) -> u64 {
        match self {
            Self::ConeClear { system_id, .. }
            | Self::TargetFound { system_id, .. }
            | Self::TargetDone { system_id, .. } => *system_id,
        }
    }
}

/// Active target callout received from a packmate.
#[derive(Debug, Clone, PartialEq)]
pub struct PackCallout {
    pub from: String,
    pub system_id: u64,
    pub pilot_id: u64,
    pub ball_id: String,
    pub position: Option<[f64; 3]>,
    pub velocity: Option<[f64; 3]>,
    pub distance_m: Option<f64>,
    pub direction: Option<[f64; 3]>,
    pub origin: [f64; 3],
    pub engaging: bool,
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// Deals a usefulness-ranked 10-cone list (`ranked`, best first) round-robin across `members`
/// for `job_id`, without any pre-scan handshake.
///
/// Members are sorted and deduplicated case-insensitively and assigned a deterministic slot
/// `(my_idx + shift) % stride` (where `stride = members.len().clamp(1, 10)`). Each ship scans
/// its own round-robin stride first (`ranked[slot], ranked[slot + stride], ...`), so in Round 1
/// the pack covers the top `stride` cones simultaneously and polar cones at the end of `ranked`
/// stay last. Remaining ranks are appended in priority order so that if a packmate is lost or
/// arrives late, survivors pick up the highest-priority uncovered cones with zero gaps.
pub fn cone_order_for_ranked(
    members: &[String],
    self_name: &str,
    job_id: &str,
    ranked: &[usize; PACK_CONE_COUNT],
) -> Vec<usize> {
    let mut sorted: Vec<String> = Vec::new();
    for m in members {
        let trimmed = m.trim();
        if !trimmed.is_empty() && !sorted.iter().any(|e| e.eq_ignore_ascii_case(trimmed)) {
            sorted.push(trimmed.to_ascii_lowercase());
        }
    }
    sorted.sort();
    let stride = sorted.len().clamp(1, PACK_CONE_COUNT);
    let needle = self_name.trim().to_ascii_lowercase();
    let my_idx = sorted.iter().position(|m| m == &needle).unwrap_or(0);
    let shift = if job_id.trim().is_empty() {
        0
    } else {
        (fnv1a_64(job_id.trim().as_bytes()) as usize) % stride
    };
    let slot = (my_idx + shift) % stride;

    // Sanitize `ranked` into a guaranteed full permutation of `0..PACK_CONE_COUNT`.
    let mut perm = Vec::with_capacity(PACK_CONE_COUNT);
    let mut seen = [false; PACK_CONE_COUNT];
    for &c in ranked {
        if c < PACK_CONE_COUNT && !seen[c] {
            seen[c] = true;
            perm.push(c);
        }
    }
    for (c, already) in seen.iter().enumerate() {
        if !already {
            perm.push(c);
        }
    }

    let mut out = Vec::with_capacity(PACK_CONE_COUNT);
    let mut r = slot;
    while r < PACK_CONE_COUNT {
        out.push(perm[r]);
        r += stride;
    }
    for (rank_idx, &cone) in perm.iter().enumerate() {
        if rank_idx % stride != slot {
            out.push(cone);
        }
    }
    out
}

/// Computes the deterministic 10-cone sweep order for `self_name` within `members` for `job_id`
/// against the default cone ranking (`0..8` plane cones first, `8..10` Y poles last).
pub fn cone_order_for_member(members: &[String], self_name: &str, job_id: &str) -> Vec<usize> {
    cone_order_for_ranked(members, self_name, job_id, &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
}

/// Per-step pack coordinator holding cone coverage, fast callouts, and peer messaging state.
pub struct PackCoord<'a> {
    messenger: Option<&'a dyn Messenger>,
    self_name: String,
    members: Vec<String>,
    peers: Vec<String>,
    job: String,
    order: Vec<usize>,
    since_s: u64,
    sweep: u32,
    seen_bodies: HashSet<String>,
    cleared: [bool; PACK_CONE_COUNT],
    own_cleared: [bool; PACK_CONE_COUNT],
    callouts: Vec<PackCallout>,
    done_balls: HashSet<String>,
    announced_targets: HashSet<(String, bool)>,
}

impl<'a> PackCoord<'a> {
    pub fn new(
        messenger: Option<&'a dyn Messenger>,
        members: &[String],
        self_name: &str,
        job: String,
    ) -> Self {
        let self_trimmed = self_name.trim().to_owned();
        let mut peers = Vec::new();
        for m in members {
            let trimmed = m.trim();
            if trimmed.is_empty() || trimmed.eq_ignore_ascii_case(&self_trimmed) {
                continue;
            }
            if !peers.iter().any(|p: &String| p.eq_ignore_ascii_case(trimmed)) {
                peers.push(trimmed.to_owned());
            }
        }
        let order = cone_order_for_member(members, &self_trimmed, &job);
        let since_s = messenger.map_or(0, |m| (m.now_s() - 60.0).max(0.0) as u64);
        Self {
            messenger,
            self_name: self_trimmed,
            members: members.to_vec(),
            peers,
            job,
            order,
            since_s,
            sweep: 0,
            seen_bodies: HashSet::new(),
            cleared: [false; PACK_CONE_COUNT],
            own_cleared: [false; PACK_CONE_COUNT],
            callouts: Vec::new(),
            done_balls: HashSet::new(),
            announced_targets: HashSet::new(),
        }
    }

    /// Updates this ship's sweep order from a freshly computed usefulness ranking (`ranked`, best
    /// first), dealt round-robin across the pack. Already-cleared cones remain cleared.
    pub fn set_ranked_order(&mut self, ranked: &[usize; PACK_CONE_COUNT]) {
        self.order = cone_order_for_ranked(&self.members, &self.self_name, &self.job, ranked);
    }

    /// Returns all active callouts not excluded by `skip_balls`, newest first.
    pub fn active_callouts(&self, skip_balls: &HashSet<String>) -> Vec<&PackCallout> {
        self.callouts
            .iter()
            .rev()
            .filter(|c| !skip_balls.contains(&c.ball_id) && !self.done_balls.contains(&c.ball_id))
            .collect()
    }

    pub fn self_name(&self) -> &str {
        &self.self_name
    }

    pub fn peers(&self) -> &[String] {
        &self.peers
    }

    /// Polls all packmates for newly arrived `PackMessage`s in `system_id`. Returns any newly
    /// received `TargetFound` callouts so the caller can log them once.
    pub async fn poll(&mut self, system_id: u64, my_pos: [f64; 3]) -> Vec<PackCallout> {
        let Some(messenger) = self.messenger else {
            return Vec::new();
        };
        let mut newly_received = Vec::new();
        for peer in &self.peers {
            let Ok(messages) = messenger.received(peer, self.since_s).await else {
                continue;
            };
            for Received { sent_s, body } in messages {
                let dedup_key = format!("{peer}:{sent_s}:{body}");
                if self.seen_bodies.contains(&dedup_key) {
                    continue;
                }
                let Some(msg) = PackMessage::read(&body) else {
                    self.seen_bodies.insert(dedup_key);
                    continue;
                };
                if msg.job() != self.job || msg.system_id() != system_id {
                    self.seen_bodies.insert(dedup_key);
                    continue;
                }
                match msg {
                    PackMessage::ConeClear { cone, origin, sweep, .. } => {
                        if sweep > self.sweep {
                            // Leave unseen until this ship advances to `sweep`.
                            continue;
                        }
                        self.seen_bodies.insert(dedup_key);
                        let idx = usize::from(cone);
                        if sweep == self.sweep
                            && idx < PACK_CONE_COUNT
                            && norm(sub(my_pos, origin)) <= PACK_COLOCATED_M
                        {
                            self.cleared[idx] = true;
                        }
                    }
                    PackMessage::TargetFound {
                        pilot_id,
                        ball_id,
                        position,
                        velocity,
                        distance_m,
                        direction,
                        origin,
                        engaging,
                        ..
                    } => {
                        self.seen_bodies.insert(dedup_key);
                        if self.done_balls.contains(&ball_id) {
                            continue;
                        }
                        let callout = PackCallout {
                            from: peer.clone(),
                            system_id,
                            pilot_id,
                            ball_id: ball_id.clone(),
                            position,
                            velocity,
                            distance_m,
                            direction,
                            origin,
                            engaging,
                        };
                        if let Some(existing) = self.callouts.iter_mut().find(|c| c.ball_id == ball_id) {
                            *existing = callout.clone();
                        } else {
                            self.callouts.push(callout.clone());
                        }
                        newly_received.push(callout);
                    }
                    PackMessage::TargetDone { ball_id, .. } => {
                        self.seen_bodies.insert(dedup_key);
                        self.done_balls.insert(ball_id.clone());
                        self.callouts.retain(|c| c.ball_id != ball_id);
                    }
                }
            }
        }
        newly_received
    }

    /// Next uncovered directional-scan cone in this ship's deterministic ring order, or `None` once
    /// all 10 cones are covered.
    pub fn next_cone(&self) -> Option<usize> {
        self.order.iter().copied().find(|&c| !self.cleared[c])
    }

    pub fn all_cones_cleared(&self) -> bool {
        self.cleared.iter().all(|&c| c)
    }

    pub fn cleared_count(&self) -> usize {
        self.cleared.iter().filter(|&&c| c).count()
    }

    pub fn own_cleared_count(&self) -> usize {
        self.own_cleared.iter().filter(|&&c| c).count()
    }

    pub fn reset_sweep(&mut self) {
        self.sweep = self.sweep.saturating_add(1);
        self.cleared = [false; PACK_CONE_COUNT];
        self.own_cleared = [false; PACK_CONE_COUNT];
    }

    /// Marks `cone` cleared locally and broadcasts `ConeClear` to every packmate.
    pub async fn announce_cone_clear(&mut self, system_id: u64, cone: usize, origin: [f64; 3]) {
        if cone < PACK_CONE_COUNT {
            self.cleared[cone] = true;
            self.own_cleared[cone] = true;
        }
        let msg = PackMessage::ConeClear {
            job: self.job.clone(),
            system_id,
            cone: cone as u8,
            origin,
            sweep: self.sweep,
        };
        self.broadcast(&msg).await;
    }

    /// Broadcasts `TargetFound` once per `(ball_id, engaging)` state to every packmate.
    #[allow(clippy::too_many_arguments)]
    pub async fn announce_target_found(
        &mut self,
        system_id: u64,
        pilot_id: u64,
        ball_id: String,
        position: Option<[f64; 3]>,
        velocity: Option<[f64; 3]>,
        distance_m: Option<f64>,
        direction: Option<[f64; 3]>,
        origin: [f64; 3],
        engaging: bool,
    ) -> bool {
        if !self.announced_targets.insert((ball_id.clone(), engaging)) {
            return false;
        }
        let msg = PackMessage::TargetFound {
            job: self.job.clone(),
            system_id,
            pilot_id,
            ball_id,
            position,
            velocity,
            distance_m,
            direction,
            origin,
            engaging,
        };
        self.broadcast(&msg).await;
        true
    }

    /// Broadcasts `TargetDone` when an engagement ends so packmates can clear the callout.
    pub async fn announce_target_done(
        &mut self,
        system_id: u64,
        pilot_id: u64,
        ball_id: String,
        reason: String,
    ) {
        self.done_balls.insert(ball_id.clone());
        self.callouts.retain(|c| c.ball_id != ball_id);
        let msg = PackMessage::TargetDone {
            job: self.job.clone(),
            system_id,
            pilot_id,
            ball_id,
            reason,
        };
        self.broadcast(&msg).await;
    }

    /// Returns the newest active callout not excluded by `skip_balls`.
    pub fn active_callout(&self, skip_balls: &HashSet<String>) -> Option<&PackCallout> {
        self.callouts
            .iter()
            .rev()
            .find(|c| !skip_balls.contains(&c.ball_id) && !self.done_balls.contains(&c.ball_id))
    }

    async fn broadcast(&self, msg: &PackMessage) {
        let Some(messenger) = self.messenger else {
            return;
        };
        let Ok(body) = serde_json::to_string(msg) else {
            return;
        };
        for peer in &self.peers {
            let _ = messenger.send(peer, &body).await;
        }
    }
}

/// In-memory multi-ship `Messenger` hub for pack simulation tests.
#[doc(hidden)]
pub mod test_hub {
    use super::*;
    use crate::spar::Answer;
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex};
    use tokio::time::Instant;

    #[derive(Default)]
    struct HubState {
        /// `(from_lower, to_lower) -> Vec<(sent_s, body)>`
        boxes: HashMap<(String, String), Vec<(f64, String)>>,
    }

    /// Shared in-memory relay connecting any number of named simulated ships.
    #[derive(Clone)]
    pub struct PackHub {
        origin: Instant,
        state: Arc<Mutex<HubState>>,
    }

    impl Default for PackHub {
        fn default() -> Self {
            Self::new()
        }
    }

    impl PackHub {
        pub fn new() -> Self {
            Self {
                origin: Instant::now(),
                state: Arc::new(Mutex::new(HubState::default())),
            }
        }

        pub fn member(&self, name: &str) -> Arc<dyn Messenger> {
            Arc::new(MemberMessenger {
                me: name.trim().to_ascii_lowercase(),
                origin: self.origin,
                state: Arc::clone(&self.state),
            })
        }

        pub fn messages_from(&self, from: &str) -> Vec<(String, PackMessage)> {
            let from_key = from.trim().to_ascii_lowercase();
            let guard = self.state.lock().unwrap();
            let mut out = Vec::new();
            for ((f, to), msgs) in &guard.boxes {
                if f == &from_key {
                    for (_, body) in msgs {
                        if let Some(parsed) = PackMessage::read(body) {
                            out.push((to.clone(), parsed));
                        }
                    }
                }
            }
            out
        }
    }

    struct MemberMessenger {
        me: String,
        origin: Instant,
        state: Arc<Mutex<HubState>>,
    }

    impl Messenger for MemberMessenger {
        fn send<'a>(&'a self, to: &'a str, body: &'a str) -> Answer<'a, ()> {
            let now = self.now_s();
            let key = (self.me.clone(), to.trim().to_ascii_lowercase());
            let body = body.to_owned();
            let state = Arc::clone(&self.state);
            Box::pin(async move {
                state.lock().unwrap().boxes.entry(key).or_default().push((now, body));
                Ok(())
            })
        }

        fn received<'a>(&'a self, from: &'a str, since_s: u64) -> Answer<'a, Vec<Received>> {
            let key = (from.trim().to_ascii_lowercase(), self.me.clone());
            let state = Arc::clone(&self.state);
            Box::pin(async move {
                let guard = state.lock().unwrap();
                let list = guard
                    .boxes
                    .get(&key)
                    .into_iter()
                    .flatten()
                    .filter(|(at, _)| (*at as u64) >= since_s)
                    .map(|(at, body)| Received {
                        sent_s: *at as u64,
                        body: body.clone(),
                    })
                    .collect();
                Ok(list)
            })
        }

        fn now_s(&self) -> f64 {
            1_700_000_000.0 + self.origin.elapsed().as_secs_f64()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cone_order_splits_three_members_evenly_and_wraps_all_ten_cones() {
        let members = vec!["Charlie".into(), "Alpha".into(), "Bravo".into()];
        let a = cone_order_for_member(&members, "Alpha", "job-1");
        let b = cone_order_for_member(&members, "Bravo", "job-1");
        let c = cone_order_for_member(&members, "Charlie", "job-1");
        assert_eq!(a.len(), 10);
        assert_eq!(b.len(), 10);
        assert_eq!(c.len(), 10);
        assert_ne!(a[0], b[0]);
        assert_ne!(b[0], c[0]);
        assert_ne!(a[0], c[0]);
        // Every ship covers all 10 unique cones if left alone.
        for order in [&a, &b, &c] {
            let uniq: HashSet<usize> = order.iter().copied().collect();
            assert_eq!(uniq.len(), 10);
        }
        // Order is independent of the input list order.
        let reversed = vec!["Bravo".into(), "Charlie".into(), "Alpha".into()];
        assert_eq!(a, cone_order_for_member(&reversed, "Alpha", "job-1"));

        // With nothing known (default ranking), Round 1 scans top 3 plane cones {0, 1, 2}, Round 2
        // scans {3, 4, 5}, and neither Y pole (8 or 9) appears before Round 3 (index >= 2).
        let round1: HashSet<usize> = [a[0], b[0], c[0]].into_iter().collect();
        let round2: HashSet<usize> = [a[1], b[1], c[1]].into_iter().collect();
        assert_eq!(round1, HashSet::from([0, 1, 2]));
        assert_eq!(round2, HashSet::from([3, 4, 5]));
        for order in [&a, &b, &c] {
            assert!(order[0] < 8 && order[1] < 8, "Y poles must not appear in rounds 1-2: {order:?}");
        }
    }

    #[test]
    fn cone_order_for_ranked_deals_top_cones_round_robin_and_leaves_poles_last() {
        let members = vec!["Alpha".into(), "Bravo".into(), "Charlie".into()];
        let ranked = [5, 2, 7, 0, 1, 3, 4, 6, 8, 9];
        let a = cone_order_for_ranked(&members, "Alpha", "ranked-job", &ranked);
        let b = cone_order_for_ranked(&members, "Bravo", "ranked-job", &ranked);
        let c = cone_order_for_ranked(&members, "Charlie", "ranked-job", &ranked);

        // Round 1 covers the top 3 ranked cones simultaneously across the 3 ships.
        let round1: HashSet<usize> = [a[0], b[0], c[0]].into_iter().collect();
        assert_eq!(round1, HashSet::from([5, 2, 7]), "Round 1 must cover top 3: a={a:?} b={b:?} c={c:?}");
        // Round 2 covers ranks 3..6 = {0, 1, 3}.
        let round2: HashSet<usize> = [a[1], b[1], c[1]].into_iter().collect();
        assert_eq!(round2, HashSet::from([0, 1, 3]));
        // Every ship still wraps all 10 unique cones.
        for order in [&a, &b, &c] {
            assert_eq!(order.iter().copied().collect::<HashSet<_>>().len(), 10);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn reset_sweep_isolates_repeat_sweeps_and_applies_peer_rescan_clears() {
        let hub = test_hub::PackHub::new();
        let members = vec!["Alpha".into(), "Bravo".into()];
        let ma = hub.member("Alpha");
        let mb = hub.member("Bravo");
        let mut pa = PackCoord::new(Some(ma.as_ref()), &members, "Alpha", "j1".into());
        let mut pb = PackCoord::new(Some(mb.as_ref()), &members, "Bravo", "j1".into());
        let origin = [0.0, 0.0, 0.0];

        // Sweep 0: Alpha clears cone 0; Bravo sees cone 0 cleared.
        pa.announce_cone_clear(100, 0, origin).await;
        pb.poll(100, origin).await;
        assert_eq!(pb.cleared_count(), 1);

        // Alpha advances to sweep 1 early and clears cone 0 on sweep 1.
        pa.reset_sweep();
        pa.announce_cone_clear(100, 0, origin).await;

        // Bravo is still on sweep 0 -> polls and leaves sweep 1's message unseen.
        pb.poll(100, origin).await;
        assert_eq!(pb.cleared_count(), 1);

        // Bravo advances to sweep 1 -> stale sweep 0 cones are ignored, sweep 1 cone 0 is applied.
        pb.reset_sweep();
        assert_eq!(pb.cleared_count(), 0);
        pb.poll(100, origin).await;
        assert_eq!(pb.cleared_count(), 1);
    }
}

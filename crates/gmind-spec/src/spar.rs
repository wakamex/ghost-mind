//! A spar: a drill against one manned ship whose pilot agrees to it, slug by slug, in messages signed with the keys
//! of gmind comms.
//!
//! The shooter asks, and the target answers with its consent to one slug, which names both ships and holds until a
//! time of the target's choosing. After each slug the target tells its hull and injuries, and agrees to the next one
//! or stops the spar. A consent that is missing, old, or for another session, slug or ship lets no slug fly.

use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::future::Future;
use std::pin::Pin;

/// What a [`Messenger`] answers, later.
pub type Answer<'a, T> = Pin<Box<dyn Future<Output = Result<T>> + 'a>>;

/// Latest ship telemetry and recent mission outcomes observed from a peer's shared comms report.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PeerState {
    /// Timestamp (ms since epoch) of the newest record seen in the peer's report.
    pub observed_ms: u64,
    /// Peer's current solar system ID, from the newest `get_ship_state`.
    pub solar_system_id: Option<u64>,
    /// Peer's current 3D position, from the newest `get_ship_state`.
    pub position: Option<[f64; 3]>,
    /// Peer's current speed (m/s), from the newest `get_ship_state`.
    pub speed_mps: Option<f64>,
    /// Peer's ship name, if reported.
    pub ship_name: Option<String>,
    /// Peer's cargo containers from the newest `list_cargo` report, if shared.
    pub cargo_containers: Vec<serde_json::Value>,
    /// Recent terminal mission outcomes `(ts_ms, goal_id, completed, error)`.
    pub outcomes: Vec<(u64, String, bool, Option<String>)>,
}

/// Parses newline-delimited JSON ship-report records (as written by `gmind comms watch` or carried
/// in a Nostr `NOW` report) into a [`PeerState`].
pub fn parse_peer_state_records(records: &str) -> PeerState {
    let mut state = PeerState::default();
    let mut state_ts = 0u64;
    let mut cargo_ts = 0u64;
    for line in records.lines() {
        let Ok(rec) = serde_json::from_str::<serde_json::Value>(line) else {
            continue;
        };
        let ts_ms = rec["ts_ms"].as_u64().unwrap_or(0);
        if ts_ms > state.observed_ms {
            state.observed_ms = ts_ms;
        }
        let name = rec["name"].as_str().unwrap_or("");
        match name {
            "get_ship_state" => {
                if ts_ms >= state_ts {
                    state_ts = ts_ms;
                    let res = &rec["result"];
                    if let Some(sys) = res["solar_system_id"].as_u64() {
                        state.solar_system_id = Some(sys);
                    }
                    if let Some(pos) = res["position"].as_array()
                        && pos.len() == 3
                        && let (Some(x), Some(y), Some(z)) =
                            (pos[0].as_f64(), pos[1].as_f64(), pos[2].as_f64())
                    {
                        state.position = Some([x, y, z]);
                    }
                    if let Some(spd) = res["speed"].as_f64() {
                        state.speed_mps = Some(spd);
                    }
                    if let Some(sn) = res["ship_name"].as_str()
                        && !sn.trim().is_empty()
                    {
                        state.ship_name = Some(sn.trim().to_owned());
                    }
                }
            }
            "list_cargo" => {
                if ts_ms >= cargo_ts
                    && let Some(containers) = rec["result"]["containers"].as_array()
                {
                    cargo_ts = ts_ms;
                    state.cargo_containers = containers.clone();
                }
            }
            "mission_done" | "goal_failed" => {
                let payload = &rec["payload"];
                if let Some(goal_id) = payload["goal_id"].as_str() {
                    let completed = name == "mission_done";
                    let err = (!completed).then(|| {
                        payload["error"]
                            .as_str()
                            .unwrap_or("goal failed")
                            .to_owned()
                    });
                    state.outcomes.push((ts_ms, goal_id.to_owned(), completed, err));
                }
            }
            _ => {}
        }
    }
    state
}

/// A message from a peer whose key signed it.
#[derive(Debug, Clone, PartialEq)]
pub struct Received {
    /// When the sender wrote it, by the sender's clock, in seconds since 1970.
    pub sent_s: u64,
    pub body: String,
}

/// Messages with the peers on the roster of gmind comms, for a step that agrees on something with another ship.
pub trait Messenger: Send + Sync {
    /// Sends `body` to the peer called `to` on the roster.
    fn send<'a>(&'a self, to: &'a str, body: &'a str) -> Answer<'a, ()>;
    /// What the peer called `from` signed with their key and wrote since `since_s`, oldest first.
    fn received<'a>(&'a self, from: &'a str, since_s: u64) -> Answer<'a, Vec<Received>>;
    /// Seconds since 1970 by this side's clock.
    fn now_s(&self) -> f64;
    /// Latest ship telemetry and mission outcomes shared by `peer` over gmind comms, if available.
    fn peer_state<'a>(&'a self, peer: &'a str) -> Answer<'a, Option<PeerState>> {
        let _ = peer;
        Box::pin(async { Ok(None) })
    }
}

impl fmt::Debug for dyn Messenger {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Messenger")
    }
}

/// The messages of a spar.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "spar", rename_all = "snake_case", deny_unknown_fields)]
pub enum Message {
    /// The shooter, the ship of ball id `shooter`, asks to begin.
    Ask { session: String, shooter: String },
    /// The target agrees to slug `slug` from `shooter` at its ship `ship` until `until_s` by its clock, and tells how
    /// its ship is: hull points left, and injury points of the shell.
    Consent { session: String, slug: u32, ship: String, shooter: String, until_s: f64, hull: f64, injuries: f64 },
    /// The shooter fired slug `slug`.
    Shot { session: String, slug: u32 },
    /// Either side ends the spar.
    Stop { session: String, why: String },
}

impl Message {
    /// The message in `body`, if it is one of a spar and nothing else.
    pub fn read(body: &str) -> Option<Self> {
        serde_json::from_str(body).ok()
    }

    pub fn session(&self) -> &str {
        match self {
            Self::Ask { session, .. } | Self::Consent { session, .. } | Self::Shot { session, .. } | Self::Stop { session, .. } => session,
        }
    }
}

impl fmt::Display for Message {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&serde_json::to_string(self).map_err(|_| fmt::Error)?)
    }
}

/// A new name for a spar, which no consent of another one can carry.
pub fn new_session() -> String {
    let mut bytes = [0u8; 8];
    getrandom::getrandom(&mut bytes).expect("the system gives random bytes");
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// Why `consent` lets slug `slug` of `session` from the ship `shooter` not fly at `now_s`, or nothing when it does.
pub fn refuses(consent: &Message, session: &str, slug: u32, shooter: &str, now_s: f64) -> Option<String> {
    let Message::Consent { session: of, slug: to, shooter: by, until_s, .. } = consent else {
        return Some("no consent".into());
    };
    if of != session {
        Some("a consent for another spar".into())
    } else if *to != slug {
        Some(format!("a consent for slug {to}, not {slug}"))
    } else if by != shooter {
        Some("a consent for another shooter".into())
    } else if now_s >= *until_s {
        Some(format!("a consent that ran out {:.0} s ago", now_s - until_s))
    } else {
        None
    }
}

/// The messages of one spar with one peer.
pub struct Talk<'a> {
    messenger: &'a dyn Messenger,
    peer: &'a str,
    /// The spar that the talk is about, once there is one. Until then it hears only asks.
    pub session: Option<String>,
    /// When the oldest message that the talk has not read yet may have been written.
    since_s: u64,
    /// The bodies read already, which a peer's clock or a relay may bring again.
    read: Vec<String>,
}

impl<'a> Talk<'a> {
    pub fn new(messenger: &'a dyn Messenger, peer: &'a str, session: Option<String>) -> Self {
        // Messages may have been written a little before by a clock that is ahead.
        let since_s = (messenger.now_s() - 60.0).max(0.0) as u64;
        Self { messenger, peer, session, since_s, read: Vec::new() }
    }

    pub async fn send(&self, message: &Message) -> Result<()> {
        self.messenger.send(self.peer, &message.to_string()).await
    }

    /// Seconds since 1970 by this side's clock.
    pub fn now_s(&self) -> f64 {
        self.messenger.now_s()
    }

    /// The messages of this spar that came since the last call, oldest first.
    pub async fn new_messages(&mut self) -> Result<Vec<Message>> {
        let received = self.messenger.received(self.peer, self.since_s).await?;
        let mut new = Vec::new();
        for Received { body, .. } in received {
            if self.read.contains(&body) {
                continue;
            }
            let message = Message::read(&body).filter(|message| match &self.session {
                Some(session) => message.session() == session,
                None => matches!(message, Message::Ask { .. }),
            });
            self.read.push(body);
            new.extend(message);
        }
        Ok(new)
    }
}

/// Two mailboxes in memory, one each way, for tests. Each side's clock is tokio's, from the same start.
#[cfg(any(test, feature = "test-clock"))]
pub mod mailbox {
    use super::*;
    use std::sync::{Arc, Mutex};
    use tokio::time::Instant;

    /// What one side sent, which of its messages never arrive: those for which `lost` is true, and how `forged` changes
    /// each on its way.
    #[derive(Default)]
    pub struct Post {
        pub sent: Vec<(f64, String)>,
        pub lost: Option<fn(&Message) -> bool>,
        pub forged: Option<fn(&mut Message)>,
    }

    /// One side of the talk: it sends into `out` and receives from `inbox`.
    pub struct Mailbox {
        pub out: Arc<Mutex<Post>>,
        pub inbox: Arc<Mutex<Post>>,
        pub start: Instant,
    }

    /// The shooter's and the target's sides.
    pub fn pair() -> (Mailbox, Mailbox) {
        let (a, b) = (Arc::new(Mutex::new(Post::default())), Arc::new(Mutex::new(Post::default())));
        let start = Instant::now();
        (Mailbox { out: a.clone(), inbox: b.clone(), start }, Mailbox { out: b, inbox: a, start })
    }

    impl Messenger for Mailbox {
        fn send<'a>(&'a self, _to: &'a str, body: &'a str) -> Answer<'a, ()> {
            let now_s = self.now_s();
            Box::pin(async move {
                let mut post = self.out.lock().unwrap();
                let Some(mut message) = Message::read(body) else { anyhow::bail!("no message of a spar: {body}") };
                if let Some(forge) = post.forged {
                    forge(&mut message);
                }
                if !post.lost.is_some_and(|lost| lost(&message)) {
                    post.sent.push((now_s, message.to_string()));
                }
                Ok(())
            })
        }

        fn received<'a>(&'a self, _from: &'a str, since_s: u64) -> Answer<'a, Vec<Received>> {
            Box::pin(async move {
                let post = self.inbox.lock().unwrap();
                let since = post.sent.iter().filter(|(at_s, _)| *at_s >= since_s as f64);
                Ok(since.map(|(at_s, body)| Received { sent_s: *at_s as u64, body: body.clone() }).collect())
            })
        }

        fn now_s(&self) -> f64 {
            1_800_000_000.0 + self.start.elapsed().as_secs_f64()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn consent(slug: u32, until_s: f64) -> Message {
        let (session, ship, shooter) = ("s1".into(), "target".into(), "us".into());
        Message::Consent { session, slug, ship, shooter, until_s, hull: 4_191.0, injuries: 0.0 }
    }

    #[test]
    fn a_message_of_a_spar_is_read_only_when_it_is_one_and_nothing_else() {
        let body = r#"{"spar": "consent", "session": "s1", "slug": 1, "ship": "target", "shooter": "us", "until_s": 100.0, "hull": 4191.0, "injuries": 0.0}"#;
        assert_eq!(Message::read(body), Some(consent(1, 100.0)));
        assert_eq!(Message::read(&consent(1, 100.0).to_string()), Some(consent(1, 100.0)));
        let more = body.replace("\"injuries\"", "\"fire_at_will\": true, \"injuries\"");
        for body in [&more[..], "go ahead", r#"{"spar": "consent", "session": "s1"}"#, r#"{"spar": "fire", "session": "s1"}"#] {
            assert_eq!(Message::read(body), None, "{body}");
        }
    }

    #[test]
    fn a_consent_lets_only_its_own_slug_of_its_own_spar_fly_from_its_own_shooter_in_time() {
        let allows = |message: &Message, session, slug, shooter, now_s| refuses(message, session, slug, shooter, now_s);
        assert_eq!(allows(&consent(2, 100.0), "s1", 2, "us", 99.0), None);
        let stop = Message::Stop { session: "s1".into(), why: "enough".into() };
        assert_eq!(
            [
                allows(&stop, "s1", 2, "us", 99.0),
                allows(&consent(2, 100.0), "s2", 2, "us", 99.0),
                allows(&consent(1, 100.0), "s1", 2, "us", 99.0),
                allows(&consent(2, 100.0), "s1", 2, "them", 99.0),
                allows(&consent(2, 100.0), "s1", 2, "us", 130.0),
            ]
            .map(|why| why.unwrap_or_default()),
            [
                "no consent",
                "a consent for another spar",
                "a consent for slug 1, not 2",
                "a consent for another shooter",
                "a consent that ran out 30 s ago",
            ]
            .map(str::to_owned)
        );
    }

    #[tokio::test(start_paused = true)]
    async fn a_talk_reads_each_message_of_its_own_spar_once() {
        let (ours, theirs) = mailbox::pair();
        let mut talk = Talk::new(&ours, "target", Some("s1".into()));
        let other = Message::Stop { session: "s0".into(), why: "old".into() };
        for message in [consent(1, 1e10), other, consent(2, 1e10)] {
            theirs.send("us", &message.to_string()).await.unwrap();
        }
        assert_eq!(talk.new_messages().await.unwrap(), [consent(1, 1e10), consent(2, 1e10)]);
        assert_eq!(talk.new_messages().await.unwrap(), []);
        assert_eq!(new_session().len(), 16);
        // Before there is a spar, the other side hears only asks.
        let ask = Message::Ask { session: "s1".into(), shooter: "us".into() };
        ours.send("target", &ask.to_string()).await.unwrap();
        let mut listens = Talk::new(&theirs, "shooter", None);
        assert_eq!(listens.new_messages().await.unwrap(), [ask]);
    }
}

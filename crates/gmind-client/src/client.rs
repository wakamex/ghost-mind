//! High-level Ghost Protocol JSON-RPC 2.0 client.

use crate::catalog::{time_limit, time_limit_beside};
use crate::events::EventFeed;
use crate::registry::{Endpoint, Instance, process_in_front};
use crate::secret_file::{read_sealed_secret, write_sealed_secret};
use crate::token_store::TokenRecord;
use crate::traits::{GameError, GhostClient, Kept, KeptGuard, MAX_BATCH_CALLS, rate_limit_wait, room_wait};
use crate::transport::Transport;
use anyhow::{Context, Result, anyhow, bail};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;
use tokio::time::Instant;

/// Companion protocol version presented in `handshake`.
pub const CTL_VERSION: &str = "1.0.0";

/// Default pairing scopes requested by `gmind pair` (enough to inspect state and fly safe missions).
pub const DEFAULT_SCOPES: &[&str] = &["observe", "nav", "cargo", "ship"];

/// All scopes recognized by Ghost Protocol.
pub const VALID_SCOPES: &[&str] = &[
    "observe",
    "nav",
    "cargo",
    "chat",
    "player",
    "ship",
    "combat",
    "fleet",
    "industry",
    "build",
    "character",
    "wallet",
    "social",
    "ui",
];

/// An open, handshaken connection to one running EVE Frontier client.
pub struct Client {
    endpoint: Endpoint,
    /// None once an answer has not come in time or the connection failed.
    transport: Option<Transport>,
    /// Why `transport` was closed, preserved so subsequent calls report the real cause instead of
    /// assuming a timeout.
    close_reason: Option<String>,
    auth: Option<Value>,
    control: Arc<Mutex<Option<Value>>>,
    /// Where it lends its lease, and borrows that of another program.
    lease_file: Option<PathBuf>,
    next_id: u64,
    events: Option<Arc<EventFeed>>,
    events_seen: u64,
    kept: Arc<Mutex<Kept>>,
    /// The process of the game, where it is known.
    game_pid: Option<u64>,
    /// Whether it was opened [beside](Self::beside) another one, so that nothing else waits for its answers.
    is_beside: bool,
}

impl Client {
    /// Connects to a discovered game client instance and performs the version handshake.
    pub async fn connect(instance: &Instance) -> Result<Self> {
        Ok(Self { game_pid: Some(instance.pid), ..Self::open(instance.endpoint.clone()).await? })
    }

    /// Connects directly to a Unix domain socket path and performs the version handshake.
    #[cfg(unix)]
    pub async fn connect_unix(path: &std::path::Path) -> Result<Self> {
        Self::open(Endpoint::UnixSocket(path.to_owned())).await
    }

    async fn open(endpoint: Endpoint) -> Result<Self> {
        let mut client = Self {
            transport: Some(Transport::connect(&endpoint).await?),
            close_reason: None,
            endpoint,
            auth: None,
            control: Arc::default(),
            lease_file: None,
            next_id: 1,
            events: None,
            events_seen: 0,
            kept: Arc::default(),
            game_pid: None,
            is_beside: false,
        };
        let reply = client
            .request("handshake", json!({"ctl_version": CTL_VERSION}))
            .await
            .context("Ghost Protocol handshake failed")?;
        if reply["protocol"] != 1 {
            bail!("unexpected protocol version in handshake reply: {reply}");
        }
        Ok(client)
    }

    /// Opens another connection to the same game, for the same character, that shares the lease and the events of this
    /// one. Neither of them waits for what the game answers on the other.
    pub async fn beside(&self) -> Result<Self> {
        Ok(Self {
            auth: self.auth.clone(),
            control: Arc::clone(&self.control),
            lease_file: self.lease_file.clone(),
            events: self.events.clone(),
            events_seen: self.events_seen,
            kept: Arc::clone(&self.kept),
            game_pid: self.game_pid,
            is_beside: true,
            ..Self::open(self.endpoint.clone()).await?
        })
    }

    /// Open a read-only companion asynchronously without borrowing the controller while connecting.
    /// This client does not inherit writer control or a lease file.
    pub fn observer(&self) -> impl Future<Output = Result<Self>> + use<> {
        let (auth, endpoint) = (self.auth.clone(), self.endpoint.clone());
        async move { Ok(Self { auth, ..Self::open(endpoint).await? }) }
    }

    /// Sends a keepalive `ping` request.
    pub async fn ping(&mut self) -> Result<Value> {
        self.request("ping", json!({})).await
    }

    /// Requests a new pairing token from the game client.
    ///
    /// This opens an in-game approval prompt (60 s timeout) on the target character.
    pub async fn pair(
        &mut self,
        program: &str,
        character: &str,
        scopes: &[&str],
    ) -> Result<TokenRecord> {
        validate_pair_request(program, character, scopes)?;
        let reply = self
            .request(
                "pair",
                json!({
                    "program": program,
                    "character": character,
                    "scopes": scopes,
                }),
            )
            .await?;

        let token = reply["token"]
            .as_str()
            .filter(|s| !s.is_empty())
            .context("pair reply did not include a token")?
            .to_owned();
        let resolved_program = reply["program"].as_str().unwrap_or(program).to_owned();
        let resolved_character = reply["character"].as_str().unwrap_or(character).to_owned();
        let resolved_scopes = reply["scopes"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(str::to_owned))
                    .collect::<Vec<_>>()
            })
            .unwrap_or_else(|| scopes.iter().map(|s| (*s).to_owned()).collect());
        let created = reply["created"].as_str().unwrap_or_default().to_owned();

        Ok(TokenRecord {
            schema: 1,
            program: resolved_program,
            character: resolved_character,
            scopes: resolved_scopes,
            created,
            token,
        })
    }

    /// Authenticates subsequent requests with `character` and `token`.
    pub fn login(&mut self, character: &str, token: &str) {
        self.auth = Some(json!({
            "token": token,
            "character": character,
        }));
    }

    /// Authenticates subsequent requests using a stored `TokenRecord`.
    pub fn login_record(&mut self, record: &TokenRecord) {
        self.login(&record.character, &record.token);
    }

    fn limit_of(&self, command: &str) -> Duration {
        if self.is_beside { time_limit_beside(command) } else { time_limit(command) }
    }

    /// Sends one JSON-RPC 2.0 request and returns its `result`, skipping interleaved event
    /// notifications.
    pub async fn request(&mut self, method: &str, mut params: Value) -> Result<Value> {
        if let (Some(auth), Some(map)) = (&self.auth, params.as_object_mut())
            && !matches!(method, "handshake" | "ping" | "pair")
        {
            map.insert("auth".into(), auth.clone());
        }
        let id = self.next_id;
        self.next_id += 1;
        let message = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        });
        let asked = message["params"]["command"].as_str().unwrap_or(method);
        let its_own = |reply: Value| (reply["id"] == id).then_some(reply);
        let reply = self.exchange(&message, asked, self.limit_of(asked), its_own).await?;
        match reply.get("error") {
            Some(error) => Err(anyhow!(GameError::from_rpc_error(error))),
            None => Ok(reply["result"].clone()),
        }
    }

    /// Sends `message` and returns the first reply that `take` accepts, within `limit`. Taking ownership
    /// of the transport for the exchange guarantees that a timeout, I/O error, or dropped future closes
    /// the connection instead of leaving a half-read frame on a live socket.
    async fn exchange<T>(
        &mut self,
        message: &Value,
        asked: &str,
        limit: Duration,
        take: impl Fn(Value) -> Option<T>,
    ) -> Result<T> {
        let encoded = Transport::encode_json(message)?;
        let mut transport = self.transport.take().with_context(|| {
            self.close_reason
                .clone()
                .unwrap_or_else(|| NO_CONNECTION.to_owned())
        })?;
        // If this future is dropped before completing (for example on step cancel), preserve the
        // true cause so follow-up calls do not blame an unanswered game timeout.
        self.close_reason = Some(format!(
            "the connection was closed after an interrupted call to {asked}"
        ));
        let answer = async {
            transport.write_encoded(&encoded).await?;
            loop {
                if let Some(answer) = take(transport.read_json().await?) {
                    return Ok(answer);
                }
            }
        };
        if let Ok(result) = tokio::time::timeout(limit, answer).await {
            match &result {
                Ok(_) => {
                    self.transport = Some(transport);
                    self.close_reason = None;
                }
                Err(err) => {
                    self.close_reason = Some(format!(
                        "the connection was closed after {asked} failed: {err}"
                    ));
                }
            }
            return result;
        }
        self.close_reason = Some(NO_CONNECTION.to_owned());
        bail!("the game gave no answer to {asked} within {} s", limit.as_secs_f64())
    }

    /// Runs one catalog command, attaching the held writer lease when present and retrying
    /// transient rate limits.
    pub async fn call(&mut self, command: &str, arguments: Value) -> Result<Value> {
        let params = self.under_lease(command, arguments);
        let mut attempts = 0u8;
        loop {
            match self.request("call", params.clone()).await {
                Err(error) if attempts < 6 => {
                    if let Some(wait) = rate_limit_wait(&error) {
                        attempts += 1;
                        tokio::time::sleep(wait).await;
                        continue;
                    }
                    return Err(error);
                }
                other => return other,
            }
        }
    }

    fn under_lease(&self, command: &str, arguments: Value) -> Value {
        let mut params = json!({"command": command, "arguments": arguments});
        if let Some(control) = self.lease() {
            params["control"] = control;
        }
        params
    }

    /// Runs 1 to 16 read-only catalog calls as one JSON-RPC batch array frame and returns each
    /// call's outcome in the original order, waiting out transient rate limits and resending only
    /// the refused reads.
    pub async fn call_batch(&mut self, calls: &[(&str, Value)]) -> Result<Vec<Result<Value>>> {
        let mut outcomes = self.send_batch(calls).await?;
        for _ in 0..BATCH_RATE_LIMIT_RETRIES {
            let refused: Vec<(usize, Duration)> = outcomes
                .iter()
                .enumerate()
                .filter_map(|(i, r)| Some((i, rate_limit_wait(r.as_ref().err()?)?)))
                .collect();
            let Some(wait) = refused.iter().map(|&(_, wait)| wait).max() else {
                break;
            };
            // A cooldown ends for all of them at once. Room on the connection comes back request by request, and the
            // game counts the batch itself as one more.
            let mut room: Vec<Duration> = outcomes.iter().filter_map(|r| room_wait(r.as_ref().err()?)).collect();
            room.extend(room.first().copied());
            tokio::time::sleep(wait.max(room.iter().sum())).await;
            let again: Vec<_> = refused.iter().map(|&(i, _)| calls[i].clone()).collect();
            for ((i, _), outcome) in refused.into_iter().zip(self.send_batch(&again).await?) {
                outcomes[i] = outcome;
            }
        }
        Ok(outcomes)
    }

    async fn send_batch(&mut self, calls: &[(&str, Value)]) -> Result<Vec<Result<Value>>> {
        anyhow::ensure!(
            !calls.is_empty() && calls.len() <= MAX_BATCH_CALLS,
            "a batch holds 1 to {MAX_BATCH_CALLS} read calls"
        );
        let first = self.next_id;
        let mut frame = Vec::with_capacity(calls.len());
        for (command, arguments) in calls {
            let mut params = json!({"command": command, "arguments": arguments});
            if let (Some(auth), Some(map)) = (&self.auth, params.as_object_mut()) {
                map.insert("auth".into(), auth.clone());
            }
            frame.push(json!({
                "jsonrpc": "2.0",
                "id": self.next_id,
                "method": "call",
                "params": params,
            }));
            self.next_id += 1;
        }
        let names: Vec<_> = calls.iter().map(|(command, _)| *command).collect();
        let limit = names.iter().map(|command| self.limit_of(command)).max().unwrap_or_default();
        // Without room for even one more request on the connection, the game refuses the batch as a whole.
        let its_own = |reply: Value| match reply {
            Value::Array(replies) => Some(Ok(replies)),
            refusal if refusal["id"].is_null() && !refusal["error"].is_null() => Some(Err(refusal)),
            _ => None,
        };
        let replies = match self.exchange(&Value::Array(frame), &names.join(", "), limit, its_own).await? {
            Ok(replies) => replies,
            Err(refusal) => {
                let refused = || Err(anyhow!(GameError::from_rpc_error(&refusal["error"])));
                return Ok(calls.iter().map(|_| refused()).collect());
            }
        };
        let mut by_id: HashMap<u64, Value> = replies
            .into_iter()
            .filter_map(|r| r["id"].as_u64().map(|id| (id, r)))
            .collect();
        Ok((0..calls.len() as u64)
            .map(|i| {
                let reply = by_id.remove(&(first + i)).unwrap_or_else(|| {
                    json!({
                        "error": {
                            "code": -32603,
                            "message": "no reply in batch",
                            "data": {"code": "missing"}
                        }
                    })
                });
                match reply.get("error") {
                    Some(error) => Err(anyhow!(GameError::from_rpc_error(error))),
                    None => Ok(reply["result"].clone()),
                }
            })
            .collect())
    }

    /// Returns the character's current writer lease status.
    pub async fn control_status(&mut self) -> Result<Value> {
        self.request("control_status", json!({})).await
    }

    /// Asks once for the character's writer lease for `ttl_seconds` (5..=120). The error names the writer that has it,
    /// if one does.
    pub async fn try_claim(&mut self, controller_id: &str, ttl_seconds: u32) -> Result<Value> {
        anyhow::ensure!(
            (5..=120).contains(&ttl_seconds),
            "writer lease ttl_seconds must be between 5 and 120"
        );
        let args = json!({"controller_id": controller_id, "ttl_seconds": ttl_seconds});
        let status = match self.request("control_claim", args).await {
            Err(error) if error.to_string().contains("control_busy") => {
                let writer = self.control_status().await.unwrap_or_default()["writer"].take();
                return Err(error.context(Writer {
                    seconds_left: writer["seconds_left"].as_f64().unwrap_or(0.0).clamp(0.0, 120.0),
                    controller_id: writer["controller_id"].clone(),
                }));
            }
            status => status?,
        };
        let lease = status["lease"]
            .as_str()
            .context("control_claim returned no lease")?;
        self.adopt_lease(json!({"controller_id": controller_id, "lease": lease}));
        Ok(status)
    }

    /// Claims the character's writer lease like [`Client::try_claim`], but waits for one that is about to come free.
    pub async fn claim(&mut self, controller_id: &str, ttl_seconds: u32) -> Result<Value> {
        // No lease outlives this without being renewed.
        let give_up = Instant::now() + Duration::from_secs(120);
        loop {
            let error = match self.try_claim(controller_id, ttl_seconds).await {
                Err(error) if Instant::now() < give_up => error,
                claimed => return claimed,
            };
            let left_s = match error.downcast_ref::<Writer>() {
                // A writer that ended without giving the lease back holds it until it runs out.
                Some(old) if old.controller_id == controller_id || old.controller_id.is_null() => old.seconds_left,
                // The previous writer's last command is still running.
                None if error.to_string().contains("control_draining") => 0.0,
                _ => return Err(error),
            };
            tokio::time::sleep(CLAIM_AGAIN + Duration::from_secs_f64(left_s)).await;
        }
    }

    /// Renews the lease if one is held, and otherwise only keeps the connection, which the game closes when it is idle
    /// for 30 s. For a task beside the client that acts and shares its lease with this one. Returns whether the lease
    /// had run out and is claimed anew. Fails when another writer has taken it, or when the connection is gone.
    pub async fn keep_alive(&mut self, controller_id: &str, ttl_seconds: u32) -> Result<bool> {
        let lease = self.lease();
        let answer = if lease.is_some() { self.renew(ttl_seconds).await } else { self.ping().await };
        let Err(error) = answer else {
            return Ok(false);
        };
        if !error.is::<GameError>() {
            return Err(error);
        }
        // The client that acts may have given the lease back meanwhile, and may have claimed the next one.
        if !is_about_lease(&error) || lease.is_none() || self.lease() != lease {
            return Ok(false);
        }
        let claimed = self.claim(controller_id, ttl_seconds).await;
        if claimed.is_err() {
            self.forget_lease();
        }
        claimed.map(|_| true)
    }

    /// Extends the currently held writer lease to `ttl_seconds` from now.
    pub async fn renew(&mut self, ttl_seconds: u32) -> Result<Value> {
        let control = self.lease().context("no writer lease is held")?;
        self.request(
            "control_renew",
            json!({"control": control, "ttl_seconds": ttl_seconds}),
        )
        .await
    }

    /// Releases the writer lease if held.
    pub async fn release(&mut self) -> Result<()> {
        let held = self.lease();
        self.forget_lease();
        if let Some(control) = held {
            self.request("control_release", json!({"control": control}))
                .await?;
        }
        Ok(())
    }

    /// Drops the local lease record without notifying the game client.
    pub fn forget_lease(&mut self) {
        if self.held().take().is_some()
            && let Some(file) = &self.lease_file
        {
            let _ = std::fs::remove_file(file);
        }
    }

    /// Returns the currently held lease object, if any.
    pub fn lease(&self) -> Option<Value> {
        self.held().clone()
    }

    /// Adopts a lease object obtained on another connection.
    pub fn adopt_lease(&mut self, control: Value) {
        if let Some(file) = &self.lease_file {
            let _ = write_sealed_secret(file, LEASE_ENTROPY, control.to_string().as_bytes());
        }
        *self.held() = Some(control);
    }

    /// Lends the lease through this file while it has one, to other commands of the same user, and borrows it there.
    pub fn lend_through(&mut self, lease_file: PathBuf) {
        self.lease_file = Some(lease_file);
    }

    /// Runs a command that [needs nothing of the ship](crate::goes_beside_flight), also while another program with the
    /// same pairing flies the ship: under the lease that it lends, and on this connection, so that it need not wait for
    /// the answer. The command goes out again only when the game has refused it because of the lease, and so has not
    /// carried it out.
    pub async fn call_beside_flight(&mut self, command: &str, arguments: Value) -> Result<Value> {
        for _ in 0..CHANGES_OF_LEASE {
            let refused = match self.request("call", self.under_lease(command, arguments.clone())).await {
                Err(error) if is_about_lease(&error) => error,
                Err(error) if !error.is::<GameError>() => {
                    return Err(error.context(format!(
                        "whether the game has carried out {command} is not known: look before you send it again"
                    )));
                }
                outcome => return outcome,
            };
            // The one that flies may just have given the lease back, or may have the next one.
            let had = self.lease();
            let lent = self.lease_file.as_ref().and_then(|file| read_sealed_secret(file, LEASE_ENTROPY).ok());
            let lent = lent.and_then(|lease| serde_json::from_slice(&lease).ok());
            if had == lent {
                return Err(refused);
            }
            *self.held() = lent;
        }
        bail!("control of the ship changed hands each time, so {command} did not go out")
    }

    /// Lets `wait_event` end when an event arrives on `feed`, which another connection fills.
    pub fn follow(&mut self, feed: Arc<EventFeed>) {
        self.events = Some(feed);
    }

    /// Returns whether this client currently holds a writer lease.
    pub fn holds_lease(&self) -> bool {
        self.held().is_some()
    }

    /// Fetches the character's catalog of commands and events.
    pub async fn catalog(&mut self) -> Result<Value> {
        self.request("catalog", json!({})).await
    }

    /// Subscribes this connection to game events and spawns a forwarding task.
    ///
    /// One subscription occupies the connection, so open a separate `Client` for regular calls.
    pub async fn into_events(
        self,
        events: Option<Vec<String>>,
    ) -> Result<(Vec<String>, tokio::sync::mpsc::Receiver<Value>)> {
        self.map_events(events, std::convert::identity).await
    }

    /// Stamp each notification immediately after decoding, before the subscriber queue can delay it.
    pub async fn map_events<T: Send + 'static>(
        mut self,
        events: Option<Vec<String>>,
        observe: impl Fn(Value) -> T + Send + 'static,
    ) -> Result<(Vec<String>, tokio::sync::mpsc::Receiver<T>)> {
        let params = match events {
            Some(names) => json!({"events": names}),
            None => json!({}),
        };
        let accepted = self.request("subscribe", params).await?;
        let names = accepted["events"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|v| v.as_str().map(str::to_owned))
            .collect();
        let (sender, receiver) = tokio::sync::mpsc::channel(256);
        let mut transport = self.transport.take().context(NO_CONNECTION)?;
        tokio::spawn(async move {
            while let Ok(message) = transport.read_json().await {
                if message.get("id").is_none() && sender.send(observe(message)).await.is_err() {
                    break;
                }
            }
        });
        Ok((names, receiver))
    }

    fn held(&self) -> std::sync::MutexGuard<'_, Option<Value>> {
        self.control
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

/// The writer that has the lease.
#[derive(Debug)]
struct Writer {
    controller_id: Value,
    seconds_left: f64,
}

impl std::fmt::Display for Writer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "writer lease is held by {}", self.controller_id)
    }
}

const NO_CONNECTION: &str = "the connection was closed, because the game had not answered a call";

/// Times `call_batch` resends rate-limited reads. A refusal that tells neither a wait nor a rate costs about
/// 2 s, so three keep a daemon tick well inside its 10 s lease heartbeat.
const BATCH_RATE_LIMIT_RETRIES: usize = 3;

/// How often a command goes out anew because the lease has changed since.
const CHANGES_OF_LEASE: usize = 5;
const LEASE_ENTROPY: &[u8] = b"gmind writer lease v1";

/// Whether the game refused a call because of the writer lease, and so did nothing.
fn is_about_lease(error: &anyhow::Error) -> bool {
    error.downcast_ref::<GameError>().is_some_and(|refusal| refusal.reason.contains("control"))
}

/// The game closes a connection that has been idle for 30 s.
const KEEPALIVE: Duration = Duration::from_secs(10);
/// Pause between two claims of a lease that is about to come free.
const CLAIM_AGAIN: Duration = Duration::from_millis(100);

impl GhostClient for Client {
    type Beside = Self;

    async fn call(&mut self, command: &str, arguments: Value) -> Result<Value> {
        Client::call(self, command, arguments).await
    }

    async fn beside(&self) -> Result<Self> {
        Client::beside(self).await
    }

    fn holds_lease(&self) -> bool {
        Client::holds_lease(self)
    }

    async fn try_claim(&mut self, controller_id: &str, ttl_seconds: u32) -> Result<Value> {
        Client::try_claim(self, controller_id, ttl_seconds).await
    }

    async fn release(&mut self) -> Result<()> {
        Client::release(self).await
    }

    async fn call_batch(&mut self, calls: &[(&str, Value)]) -> Result<Vec<Result<Value>>> {
        Client::call_batch(self, calls).await
    }

    fn kept(&mut self) -> Option<KeptGuard<'_>> {
        Some(KeptGuard::Locked(self.kept.lock().unwrap_or_else(PoisonError::into_inner)))
    }

    fn since_landing(&self) -> Option<Duration> {
        self.events.as_ref()?.since_landing()
    }

    fn recent_events(&self, name: &str, within: Duration) -> Option<Vec<Value>> {
        Some(self.events.as_ref()?.recent(name, within))
    }

    fn set_harmless(&self, ships: HashSet<String>) {
        if let Some(events) = &self.events {
            events.set_harmless(ships);
        }
    }

    fn is_in_front(&self) -> Option<bool> {
        Some(process_in_front()? == self.game_pid?)
    }

    /// Waits until one of the named events or an urgent one arrives on the feed this client follows,
    /// or until `timeout`. An event that came since the last wait ends it at once. Long waits send
    /// keepalive `ping`s and renew the writer lease if held.
    async fn wait_event(&mut self, names: &[&str], timeout: Duration) -> Result<Option<Value>> {
        let until = Instant::now() + timeout;
        loop {
            let look = until.min(Instant::now() + KEEPALIVE);
            let event = match &self.events {
                Some(feed) => {
                    let news = feed.next(&mut self.events_seen, names);
                    tokio::time::timeout_at(look, news).await.ok()
                }
                None => {
                    tokio::time::sleep_until(look).await;
                    None
                }
            };
            if event.is_some() || look == until {
                return Ok(event);
            }
            self.ping().await?;
            if Client::holds_lease(self) {
                Client::renew(self, 120).await?;
            }
        }
    }
}

fn validate_pair_request(program: &str, character: &str, scopes: &[&str]) -> Result<()> {
    if program.is_empty() || program.len() > 100 || program.chars().any(char::is_control) {
        bail!("program name must be 1 to 100 printable characters");
    }
    if character.trim().is_empty() {
        bail!("character name must not be empty");
    }
    if scopes.is_empty() {
        bail!("at least one pairing scope is required");
    }
    for scope in scopes {
        if !VALID_SCOPES.contains(scope) {
            bail!(
                "unknown scope \"{scope}\"; valid scopes are: {}",
                VALID_SCOPES.join(", ")
            );
        }
    }
    Ok(())
}

#[cfg(all(test, unix))]
mod unix_tests {
    use super::*;
    use crate::traits::KeptReply;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::UnixListener;

    async fn read_frame(stream: &mut tokio::net::UnixStream) -> Option<Value> {
        let mut hdr = [0u8; 4];
        stream.read_exact(&mut hdr).await.ok()?;
        let len = u32::from_be_bytes(hdr) as usize;
        let mut buf = vec![0u8; len];
        stream.read_exact(&mut buf).await.ok()?;
        serde_json::from_slice(&buf).ok()
    }

    async fn write_frame(stream: &mut tokio::net::UnixStream, value: &Value) {
        let bytes = serde_json::to_vec(value).unwrap();
        let len = (bytes.len() as u32).to_be_bytes();
        stream.write_all(&len).await.unwrap();
        stream.write_all(&bytes).await.unwrap();
        stream.flush().await.unwrap();
    }

    /// A client of a game that answers each request after the handshake by its method.
    async fn client_of(mut answer: impl FnMut(&str) -> Value + Send + 'static) -> Client {
        client_of_game(move |request| Some(answer(request["method"].as_str().unwrap()))).await
    }

    /// A client of a game that takes any number of connections, and gives no answer to a request for which there is none.
    async fn client_of_game(answer: impl FnMut(&Value) -> Option<Value> + Send + 'static) -> Client {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("game.sock");
        let (listener, answer) = (UnixListener::bind(&path).unwrap(), Arc::new(Mutex::new(answer)));
        tokio::spawn(async move {
            let _stays_open = dir;
            while let Ok((mut stream, _)) = listener.accept().await {
                let answer = Arc::clone(&answer);
                tokio::spawn(async move {
                    while let Some(request) = read_frame(&mut stream).await {
                        let told = match request["method"].as_str().unwrap() {
                            "handshake" => Some(json!({"result": {"protocol": 1}})),
                            _ => (answer.lock().unwrap())(&request),
                        };
                        let Some(mut reply) = told else { continue };
                        reply["id"] = request["id"].clone();
                        write_frame(&mut stream, &reply).await;
                    }
                });
            }
        });
        Client::connect_unix(&path).await.unwrap()
    }

    fn refusal(code: &str) -> Value {
        json!({"error": {"code": -32004, "message": code, "data": {"code": code}}})
    }

    #[tokio::test]
    async fn claim_takes_the_lease_the_moment_an_ended_writer_runs_out() {
        let started = Instant::now();
        let runs_out = Duration::from_millis(400);
        let claims = Arc::new(Mutex::new(0));
        let counted = Arc::clone(&claims);
        let mut client = client_of(move |method| {
            let left = runs_out.saturating_sub(started.elapsed());
            match method {
                "control_claim" => {
                    *counted.lock().unwrap() += 1;
                    if left.is_zero() {
                        json!({"result": {"lease": "mine"}})
                    } else {
                        refusal("control_busy")
                    }
                }
                "control_status" => json!({"result": {"writer": {
                    "controller_id": "gmind-daemon", "seconds_left": left.as_secs_f64()
                }}}),
                _ => json!({"result": {}}),
            }
        })
        .await;
        client.claim("gmind-daemon", 30).await.unwrap();
        assert!(client.holds_lease());
        assert!(started.elapsed() < Duration::from_millis(1_000), "{:?}", started.elapsed());
        assert_eq!(*claims.lock().unwrap(), 2, "asks once more, when the lease has run out");
    }

    #[tokio::test]
    async fn claim_waits_for_a_draining_writer_but_not_for_another_controller() {
        let started = Instant::now();
        let mut refusals = 3;
        let mut client = client_of(move |method| {
            if method != "control_claim" {
                return json!({"result": {}});
            }
            refusals -= 1;
            if refusals < 0 { json!({"result": {"lease": "mine"}}) } else { refusal("control_draining") }
        })
        .await;
        client.claim("gmind-daemon", 30).await.unwrap();

        let mut client = client_of(|method| match method {
            "control_claim" => refusal("control_busy"),
            "control_status" => json!({"result": {"writer": {
                "controller_id": "someone-else", "seconds_left": 60.0
            }}}),
            _ => json!({"result": {}}),
        })
        .await;
        let refused = client.claim("gmind-daemon", 30).await.unwrap_err();
        assert!(format!("{refused:#}").contains("held by \"someone-else\""), "{refused:#}");
        assert!(started.elapsed() < Duration::from_millis(1_500), "{:?}", started.elapsed());
    }

    #[tokio::test]
    async fn one_try_to_claim_names_who_has_the_lease_even_if_it_is_an_earlier_run_of_its_own() {
        let mut client = client_of(|method| match method {
            "control_claim" => refusal("control_busy"),
            _ => json!({"result": {"writer": {"controller_id": "gmind-daemon", "seconds_left": 25.0}}}),
        })
        .await;
        let started = Instant::now();
        let refused = client.try_claim("gmind-daemon", 30).await.unwrap_err();
        assert!(format!("{refused:#}").contains("writer lease is held by \"gmind-daemon\""), "{refused:#}");
        assert!(!client.holds_lease() && started.elapsed() < Duration::from_secs(1), "{:?}", started.elapsed());
    }

    #[tokio::test]
    async fn keep_alive_renews_the_lease_claims_one_that_ran_out_and_pings_when_there_is_none() {
        let granted = || json!({"result": {"lease": "next"}});
        let ran_out = || refusal("control_required");
        for (held, renewed, claimed, sent, tells) in [
            (false, granted(), granted(), vec!["ping"], Some(false)),
            (true, granted(), granted(), vec!["control_renew"], Some(false)),
            (true, refusal("rate_limited"), granted(), vec!["control_renew"], Some(false)),
            (true, ran_out(), granted(), vec!["control_renew", "control_claim"], Some(true)),
            (true, ran_out(), refusal("control_busy"), vec!["control_renew", "control_claim", "control_status"], None),
        ] {
            let asked = Arc::new(Mutex::new(Vec::new()));
            let noted = Arc::clone(&asked);
            let mut client = client_of(move |method| {
                noted.lock().unwrap().push(method.to_owned());
                match method {
                    "control_renew" => renewed.clone(),
                    "control_claim" => claimed.clone(),
                    "control_status" => json!({"result": {"writer": {"controller_id": "someone-else"}}}),
                    _ => json!({"result": {}}),
                }
            })
            .await;
            if held {
                client.adopt_lease(json!({"controller_id": "gmind-daemon", "lease": "first"}));
            }
            let told = client.keep_alive("gmind-daemon", 30).await.ok();
            assert_eq!((&*asked.lock().unwrap(), told), (&sent.iter().map(|s| s.to_string()).collect(), tells));
            let lease = client.lease().map(|lease| lease["lease"].clone());
            let holds = held.then(|| json!(if tells == Some(true) { "next" } else { "first" }));
            assert_eq!(lease, holds.filter(|_| tells.is_some()), "{sent:?}");
        }
        let mut client = client_of(|_| json!({"result": {}})).await;
        client.transport = None;
        assert!(client.keep_alive("gmind-daemon", 30).await.is_err(), "nothing would renew a lease");
    }

    #[tokio::test]
    async fn keep_alive_leaves_the_lease_to_the_client_that_acts() {
        // While a renewal is under way, that client gives the lease back, and perhaps claims the next one.
        for next in [None, Some(json!({"controller_id": "gmind-daemon", "lease": "second"}))] {
            let acting: Arc<Mutex<Option<Client>>> = Arc::default();
            let (worker, taken) = (Arc::clone(&acting), next.clone());
            let mut client = client_of(move |method| {
                assert_eq!(method, "control_renew");
                let mut worker = worker.lock().unwrap();
                let worker = worker.as_mut().unwrap();
                match &taken {
                    None => worker.forget_lease(),
                    Some(lease) => worker.adopt_lease(lease.clone()),
                }
                refusal("control_required")
            })
            .await;
            client.adopt_lease(json!({"controller_id": "gmind-daemon", "lease": "first"}));
            *acting.lock().unwrap() = Some(client.beside().await.unwrap());
            assert!(!client.keep_alive("gmind-daemon", 30).await.unwrap());
            assert_eq!(client.lease(), next);
        }
    }

    #[tokio::test]
    async fn a_connection_beside_another_acts_for_it_and_waits_for_no_answer_there() {
        let asked = Arc::new(Mutex::new(Vec::new()));
        let noted = Arc::clone(&asked);
        let mut client = client_of_game(move |request| {
            let params = &request["params"];
            noted.lock().unwrap().push((params["command"].clone(), params["auth"].clone(), params["control"].clone()));
            // The game never comes to an end with this one.
            (params["command"] != "loot").then(|| json!({"result": {"lease": "first"}}))
        })
        .await;
        client.login("Some Pilot", "secret");
        client.game_pid = Some(7);
        let feed = Arc::new(EventFeed::default());
        client.follow(Arc::clone(&feed));
        feed.push("locked_by", json!({"event": "locked_by"}), true);
        assert!(client.wait_event(&[], Duration::ZERO).await.unwrap().is_some());
        let place = KeptReply { at: Instant::now(), ship_item_id: Some(7), solar_system_id: 0, place: None, reply: Value::Null, changing: false };
        client.kept.lock().unwrap().temperature = Some(place);

        let mut other = client.beside().await.unwrap();
        assert_eq!(
            (other.game_pid, other.kept.lock().unwrap().temperature.as_ref().unwrap().ship_item_id),
            (Some(7), Some(7))
        );
        // Updates on one connection are visible immediately on its sibling.
        other.kept.lock().unwrap().leap = Some(("ship-7".to_owned(), 7_100.0));
        assert_eq!(client.kept.lock().unwrap().leap, Some(("ship-7".to_owned(), 7_100.0)));
        // It has heard what the first one has, and hears what comes from now on.
        let short = Duration::from_millis(30);
        assert_eq!(other.wait_event(&[], short).await.unwrap(), None);
        feed.push("locked_by", json!({"event": "locked_by"}), true);
        assert!(other.wait_event(&[], Duration::from_secs(5)).await.unwrap().is_some());

        client.try_claim("gmind-daemon", 30).await.unwrap();
        assert_eq!(other.lease(), client.lease());
        let loot = client.call("loot", json!({}));
        tokio::select! {
            biased;
            looted = loot => panic!("{looted:?}"),
            state = other.call("stop", json!({})) => drop(state.unwrap()),
        }
        let auth = json!({"token": "secret", "character": "Some Pilot"});
        let control = json!({"controller_id": "gmind-daemon", "lease": "first"});
        let orders: Vec<_> = asked.lock().unwrap().iter().filter(|order| !order.0.is_null()).cloned().collect();
        let given = |command: &str| (json!(command), auth.clone(), control.clone());
        assert_eq!(orders, [given("loot"), given("stop")]);

        other.release().await.unwrap();
        assert!(!client.holds_lease());
    }

    #[tokio::test]
    async fn a_client_waits_for_the_events_of_the_feed_it_follows() {
        let mut client = client_of(|_| json!({"result": {}})).await;
        let feed = Arc::new(EventFeed::default());
        client.follow(Arc::clone(&feed));
        feed.push("cast_arrived", json!({"event": "cast_arrived"}), false);
        let started = Instant::now();
        let long = Duration::from_secs(5);
        let landed = GhostClient::wait_event(&mut client, &["cast_arrived"], long).await.unwrap();
        assert_eq!(landed, Some(json!({"event": "cast_arrived"})));
        assert!(started.elapsed() < Duration::from_secs(1));
        // A wait of no length takes what has come, so that a later one starts afresh.
        feed.push("scan_finished", Value::Null, false);
        assert_eq!(client.wait_event(&[], Duration::ZERO).await.unwrap(), None);
        let short = Duration::from_millis(30);
        assert_eq!(client.wait_event(&["scan_finished"], short).await.unwrap(), None);
        assert!(started.elapsed() >= short);
        // What a look finds out of reach holds for all who follow the feed.
        client.set_harmless(["far".to_owned()].into());
        assert_eq!(feed.harmless(), ["far".to_owned()].into());
    }

    #[tokio::test]
    async fn full_unix_socket_handshake_pair_batch_lease_and_retry() {
        let dir = tempfile::tempdir().unwrap();
        let sock_path = dir.path().join("test.sock");
        let listener = UnixListener::bind(&sock_path).unwrap();

        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut handshaken = false;
            let mut throttled_once = false;

            while let Some(msg) = read_frame(&mut stream).await {
                if let Some(batch) = msg.as_array() {
                    let mut replies = Vec::new();
                    for item in batch {
                        let id = item["id"].as_u64().unwrap();
                        let cmd = item["params"]["command"].as_str().unwrap();
                        replies.push(json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": {"echo_command": cmd}
                        }));
                    }
                    // Send an unsolicited event notification before the batch reply to verify filtering.
                    write_frame(
                        &mut stream,
                        &json!({"jsonrpc": "2.0", "method": "event", "params": {"name": "tick"}}),
                    )
                    .await;
                    write_frame(&mut stream, &Value::Array(replies)).await;
                    continue;
                }

                let id = msg["id"].as_u64().unwrap();
                let method = msg["method"].as_str().unwrap();
                let params = &msg["params"];

                if !handshaken && method != "handshake" {
                    write_frame(
                        &mut stream,
                        &json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "error": {"code": -32003, "message": "handshake required", "data": {"code": "protocol_mismatch"}}
                        }),
                    )
                    .await;
                    continue;
                }

                let reply = match method {
                    "handshake" => {
                        assert_eq!(params["ctl_version"], CTL_VERSION);
                        handshaken = true;
                        json!({"jsonrpc": "2.0", "id": id, "result": {"protocol": 1}})
                    }
                    "pair" => {
                        assert_eq!(params["program"], "gmind");
                        assert_eq!(params["character"], "DemoPilot");
                        json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": {
                                "token": "demo_token_43_chars_long_123456789012345678",
                                "program": "gmind",
                                "character": "DemoPilot",
                                "scopes": params["scopes"],
                                "created": "2026-12-21T00:00:00Z"
                            }
                        })
                    }
                    "control_claim" => {
                        assert_eq!(params["auth"]["character"], "DemoPilot");
                        json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": {"lease": "lease-secret-1", "ttl_seconds": params["ttl_seconds"]}
                        })
                    }
                    "control_renew" => {
                        assert_eq!(params["control"]["lease"], "lease-secret-1");
                        json!({"jsonrpc": "2.0", "id": id, "result": {"ok": true}})
                    }
                    "control_release" => {
                        assert_eq!(params["control"]["lease"], "lease-secret-1");
                        json!({"jsonrpc": "2.0", "id": id, "result": {"ok": true}})
                    }
                    "call" => {
                        let cmd = params["command"].as_str().unwrap();
                        if cmd == "get_temperature" && !throttled_once {
                            throttled_once = true;
                            json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "error": {
                                    "code": -32005,
                                    "message": "One read every 0.01 s: wait 0.01 s",
                                    "data": {"code": "rate_limited", "wait_seconds": 0.01}
                                }
                            })
                        } else {
                            assert_eq!(params["control"]["lease"], "lease-secret-1");
                            json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "result": {"external": 120.0, "internal": 95.0, "overheat_at": 500.0}
                            })
                        }
                    }
                    "ping" => json!({"jsonrpc": "2.0", "id": id, "result": {"pong": true}}),
                    other => json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "error": {"code": -32601, "message": format!("unknown {other}"), "data": {"code": "unknown_method"}}
                    }),
                };
                write_frame(&mut stream, &reply).await;
            }
        });

        let mut client = Client::connect_unix(&sock_path).await.unwrap();
        let rec = client
            .pair("gmind", "DemoPilot", DEFAULT_SCOPES)
            .await
            .unwrap();
        assert_eq!(rec.character, "DemoPilot");
        assert_eq!(rec.scopes, vec!["observe", "nav", "cargo", "ship"]);
        client.login_record(&rec);

        client.claim("gmind-cli", 60).await.unwrap();
        assert!(client.holds_lease());

        // Triggers one rate_limited retry, then succeeds.
        let temp = client.call("get_temperature", json!({})).await.unwrap();
        assert_eq!(temp["external"], 120.0);

        // Batch read skips the interleaved notification and returns both results in order.
        let batch = client
            .call_batch(&[("get_vitals", json!({})), ("get_shell_status", json!({}))])
            .await
            .unwrap();
        assert_eq!(batch.len(), 2);
        assert_eq!(batch[0].as_ref().unwrap()["echo_command"], "get_vitals");
        assert_eq!(
            batch[1].as_ref().unwrap()["echo_command"],
            "get_shell_status"
        );

        client.renew(60).await.unwrap();
        client.release().await.unwrap();
        assert!(!client.holds_lease());

        drop(client);
        server.await.unwrap();
    }

    #[tokio::test]
    async fn batch_waits_out_a_rate_limit_and_resends_only_the_refused_reads() {
        let dir = tempfile::tempdir().unwrap();
        let sock_path = dir.path().join("batch.sock");
        let listener = UnixListener::bind(&sock_path).unwrap();

        // Refuses get_vitals in the first batch only, and get_shell_status every time.
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let hs = read_frame(&mut stream).await.unwrap();
            write_frame(
                &mut stream,
                &json!({"jsonrpc": "2.0", "id": hs["id"], "result": {"protocol": 1}}),
            )
            .await;
            let mut batches: Vec<Vec<String>> = Vec::new();
            while let Some(msg) = read_frame(&mut stream).await {
                let mut names = Vec::new();
                let mut replies = Vec::new();
                for item in msg.as_array().unwrap() {
                    let cmd = item["params"]["command"].as_str().unwrap();
                    let refuse = cmd == "get_shell_status"
                        || (cmd == "get_vitals" && batches.is_empty());
                    replies.push(if refuse {
                        json!({
                            "jsonrpc": "2.0",
                            "id": item["id"],
                            "error": {
                                "code": -32002,
                                "message": "Too many requests on this connection",
                                "data": {"code": "rate_limited", "wait_seconds": 0.01}
                            }
                        })
                    } else {
                        json!({"jsonrpc": "2.0", "id": item["id"], "result": {"echo_command": cmd}})
                    });
                    names.push(cmd.to_owned());
                }
                batches.push(names);
                write_frame(&mut stream, &Value::Array(replies)).await;
            }
            batches
        });

        let mut client = Client::connect_unix(&sock_path).await.unwrap();
        let read = |command: &'static str| (command, json!({}));
        let out = client
            .call_batch(&[read("get_ship_state"), read("get_vitals"), read("list_ships")])
            .await
            .unwrap();
        let echoed: Vec<&Value> = out
            .iter()
            .map(|r| &r.as_ref().expect("refused read must be resent")["echo_command"])
            .collect();
        assert_eq!(echoed, ["get_ship_state", "get_vitals", "list_ships"]);

        // A limit that never clears comes back as an error instead of holding up the caller.
        let out = client.call_batch(&[read("get_shell_status")]).await.unwrap();
        let err = out[0].as_ref().unwrap_err().to_string();
        assert!(err.contains("rate_limited"), "{err}");

        drop(client);
        let batches = server.await.unwrap();
        assert_eq!(batches[0], ["get_ship_state", "get_vitals", "list_ships"]);
        assert_eq!(batches[1], ["get_vitals"]);
        assert_eq!(batches.len(), 2 + 1 + BATCH_RATE_LIMIT_RETRIES);
    }

    #[tokio::test]
    async fn dropping_an_exchange_mid_read_closes_the_transport() {
        let mut client = client_of_game(|request| {
            let cmd = request["params"]["command"].as_str();
            (cmd != Some("loot")).then(|| json!({"result": {}}))
        })
        .await;
        let cancelled = tokio::time::timeout(Duration::from_millis(40), client.call("loot", json!({}))).await;
        assert!(cancelled.is_err(), "silent server should cause caller timeout/drop");
        assert!(client.transport.is_none(), "dropping exchange mid-read must close the transport");
        let follow_up = client.call("get_temperature", json!({})).await.unwrap_err();
        assert!(
            follow_up.to_string().contains("interrupted call to loot"),
            "{follow_up:#}"
        );
    }

    #[tokio::test]
    async fn pipe_close_preserves_real_cause_on_follow_up_calls() {
        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("close.sock");
        let listener = UnixListener::bind(&sock).unwrap();
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let req = read_frame(&mut stream).await.unwrap();
            write_frame(
                &mut stream,
                &json!({"jsonrpc": "2.0", "id": req["id"], "result": {"protocol": 1}}),
            )
            .await;
            // Read the next call and immediately close the socket without replying.
            let _ = read_frame(&mut stream).await;
            drop(stream);
        });
        let mut client = Client::connect_unix(&sock).await.unwrap();
        let first = client.call("get_ship_state", json!({})).await.unwrap_err();
        assert!(first.to_string().contains("closed the Ghost Protocol"), "{first:#}");
        let second = client.call("stop", json!({})).await.unwrap_err();
        assert!(
            second.to_string().contains("closed the Ghost Protocol"),
            "follow-up call must preserve close reason instead of blaming timeout: {second:#}"
        );
        server.await.unwrap();
    }

    #[tokio::test]
    async fn a_call_without_an_answer_ends_and_closes_the_connection() {
        let mut client = client_of(|method| match method {
            "ping" => json!({"result": {"pong": true}}),
            _ => json!({"method": "event"}),
        })
        .await;
        client.ping().await.unwrap();
        let jump = json!({"jsonrpc": "2.0", "id": 77, "method": "call"});
        let limit = Duration::from_millis(50);
        let err = client.exchange(&jump, "jump", limit, |reply| reply["result"].as_u64()).await.unwrap_err();
        assert_eq!(err.to_string(), "the game gave no answer to jump within 0.05 s");
        let err = client.ping().await.unwrap_err();
        assert_eq!(err.to_string(), NO_CONNECTION);
    }

    /// The game takes so many requests at once on a connection, and more at a steady rate. A batch counts as one more
    /// than it has calls. Its answers are those of the live client, which counts slower: 40 at once and 20 a second.
    #[tokio::test]
    async fn requests_over_the_limit_of_a_connection_go_through_when_there_is_room() {
        const BURST: f64 = 40.0;
        const RATE_PER_S: f64 = 200.0;
        let dir = tempfile::tempdir().unwrap();
        let listener = UnixListener::bind(dir.path().join("game.sock")).unwrap();
        let game = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let (mut room, mut at, mut lone_refusals, mut messages) = (BURST, Instant::now(), 0, 0);
            let (mut was_short, mut short_again) = (false, 0);
            while let Some(message) = read_frame(&mut stream).await {
                room = (room + at.elapsed().as_secs_f64() * RATE_PER_S).min(BURST);
                at = Instant::now();
                let is_short = room < message.as_array().map_or(1, |calls| calls.len() + 1) as f64;
                short_again += usize::from(was_short && is_short);
                was_short = is_short;
                let refusal = json!({
                    "code": -32002,
                    "message": "Too many requests on this connection",
                    "data": {"code": "rate_limited", "detail": {"rate_per_s": RATE_PER_S, "burst": 40}}
                });
                messages += 1;
                // (once in any case, since on a busy machine the room may never run out)
                if message.is_array() && (room < 1.0 || lone_refusals == 0 && messages > 8) {
                    lone_refusals += 1;
                    write_frame(&mut stream, &json!({"jsonrpc": "2.0", "id": null, "error": refusal})).await;
                    continue;
                }
                room -= f64::from(u8::from(message.is_array()));
                let mut answer = |request: &Value| {
                    if room < 1.0 {
                        return json!({"jsonrpc": "2.0", "id": request["id"], "error": refusal});
                    }
                    room -= 1.0;
                    let result = json!({"protocol": 1, "command": request["params"]["command"]});
                    json!({"jsonrpc": "2.0", "id": request["id"], "result": result})
                };
                let reply = match &message {
                    Value::Array(requests) => Value::Array(requests.iter().map(answer).collect()),
                    request => answer(request),
                };
                write_frame(&mut stream, &reply).await;
            }
            (lone_refusals, short_again)
        });

        let mut client = Client::connect_unix(&dir.path().join("game.sock")).await.unwrap();
        let started = Instant::now();
        let reads = ["list_ships", "get_vitals"].repeat(5).into_iter().map(|read| (read, json!({}))).collect::<Vec<_>>();
        for _ in 0..12 {
            let replies = client.call_batch(&reads).await.unwrap();
            let told = |reply: &Result<Value>, read: &str| reply.as_ref().is_ok_and(|told| told["command"] == read);
            assert!(replies.iter().zip(&reads).all(|(reply, read)| told(reply, read.0)), "{replies:?}");
            assert!(told(&client.call("get_ship_state", json!({})).await, "get_ship_state"));
        }
        // 144 requests, of which 40 go at once.
        let took_s = started.elapsed().as_secs_f64();
        assert!((0.4..1.5).contains(&took_s), "took {took_s:.2} s");
        drop(client);
        let (lone_refusals, short_again) = game.await.unwrap();
        assert!(lone_refusals > 0, "no batch was refused as a whole");
        assert_eq!(short_again, 0, "what was refused came again before there was room for it");
    }

    #[tokio::test]
    async fn unix_socket_subscribes_and_streams_events() {
        let dir = tempfile::tempdir().unwrap();
        let sock_path = dir.path().join("events.sock");
        let listener = UnixListener::bind(&sock_path).unwrap();

        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let hs = read_frame(&mut stream).await.unwrap();
            write_frame(
                &mut stream,
                &json!({"jsonrpc": "2.0", "id": hs["id"], "result": {"protocol": 1}}),
            )
            .await;

            let sub = read_frame(&mut stream).await.unwrap();
            assert_eq!(sub["method"], "subscribe");
            write_frame(
                &mut stream,
                &json!({"jsonrpc": "2.0", "id": sub["id"], "result": {"events": ["temperature_changed", "flight_ended"]}}),
            )
            .await;

            write_frame(
                &mut stream,
                &json!({"jsonrpc": "2.0", "method": "event", "params": {"event": "temperature_changed", "external": 115.0}}),
            )
            .await;
            write_frame(
                &mut stream,
                &json!({"jsonrpc": "2.0", "method": "event", "params": {"event": "flight_ended", "reason": "arrived"}}),
            )
            .await;
        });

        let mut client = Client::connect_unix(&sock_path).await.unwrap();
        client.login("DemoPilot", "demo_token");
        let (names, mut rx) = client
            .into_events(Some(vec!["temperature_changed".into(), "flight_ended".into()]))
            .await
            .unwrap();
        assert_eq!(names, vec!["temperature_changed", "flight_ended"]);

        let ev1 = rx.recv().await.unwrap();
        assert_eq!(ev1["params"]["event"], "temperature_changed");
        let ev2 = rx.recv().await.unwrap();
        assert_eq!(ev2["params"]["event"], "flight_ended");
        assert!(rx.recv().await.is_none());

        server.await.unwrap();
    }

    #[tokio::test]
    async fn unix_socket_enforces_frame_size_bounds() {
        let dir = tempfile::tempdir().unwrap();
        let sock_path = dir.path().join("bounds.sock");
        let listener = UnixListener::bind(&sock_path).unwrap();

        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let hs = read_frame(&mut stream).await.unwrap();
            write_frame(
                &mut stream,
                &json!({"jsonrpc": "2.0", "id": hs["id"], "result": {"protocol": 1}}),
            )
            .await;

            // Client tries an oversized request (rejected client-side, never reaches server), then
            // sends a valid ping to which we reply with an illegal > 1 MiB frame header.
            let ping = read_frame(&mut stream).await.unwrap();
            assert_eq!(ping["method"], "ping");
            let too_big = ((crate::transport::MAX_REPLY_FRAME_BYTES as u32) + 1).to_be_bytes();
            stream.write_all(&too_big).await.unwrap();
            stream.flush().await.unwrap();
        });

        let mut client = Client::connect_unix(&sock_path).await.unwrap();
        let huge = "x".repeat(crate::transport::MAX_REQUEST_FRAME_BYTES + 10);
        let send_err = client
            .request("call", json!({"command": "note", "arguments": {"pad": huge}}))
            .await
            .unwrap_err();
        assert!(send_err.to_string().contains("exceeding the 65536 byte limit"));

        let recv_err = client.ping().await.unwrap_err();
        assert!(recv_err.to_string().contains("exceeding the 1048576 byte limit"));

        server.await.unwrap();
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::path::Path;
    use tokio::net::UnixListener;

    fn lease(name: &str) -> Value {
        json!({"controller_id": "gmind-daemon", "lease": name})
    }

    /// Plays a game that greets a program and then takes one message after the other. `answer` checks what each of them
    /// says and tells what the game makes of it, or an error by its code. Without an answer the connection ends.
    async fn play<T>(game: &Path, turns: &[T], answer: impl Fn(&T, &Value) -> Option<Result<Value, String>>) {
        let game = UnixListener::bind(game).unwrap();
        let mut program = Transport::of(game.accept().await.unwrap().0);
        let hello = program.read_json().await.unwrap();
        program.write_json(&json!({"id": hello["id"], "result": {"protocol": 1}})).await.unwrap();
        for turn in turns {
            let message = program.read_json().await.unwrap();
            let reply = match answer(turn, &message["params"]) {
                Some(Ok(result)) => json!({"id": message["id"], "result": result}),
                Some(Err(code)) => json!({"id": message["id"], "error": {"code": -1, "data": {"code": code}}}),
                None => return,
            };
            program.write_json(&reply).await.unwrap();
        }
        assert!(program.read_json().await.is_err(), "the program has said more than expected");
    }

    #[tokio::test]
    async fn a_wallet_command_goes_out_again_only_when_the_game_refused_the_lease() {
        // What is lent at first; under which lease the command comes each time, and what the game makes of it; what the
        // one who sent it hears.
        type Case<'a> = (&'a str, &'a [(&'a str, &'a str)], &'a str);
        let cases: [Case; 9] = [
            ("", &[("", "signed")], "signed"),
            ("now", &[("", "wallet_refused")], "wallet_refused"),
            ("now", &[("", "control_busy"), ("now", "signed")], "signed"),
            // The pilot gets another lease meanwhile.
            ("old", &[("", "control_busy"), ("old", "control_busy, now"), ("now", "signed")], "signed"),
            // The pilot is a program that lends nothing.
            ("", &[("", "control_busy")], "control_busy"),
            ("old", &[("", "control_busy"), ("old", "control_busy")], "control_busy"),
            ("now", &[("", "control_busy"), ("now", "wallet_refused")], "wallet_refused"),
            ("now", &[("", "control_busy"), ("now", "rate_limited")], "rate_limited"),
            ("now", &[("", "control_busy"), ("now", "silence")], "whether the game has carried out sign_dapp_message"),
        ];
        let hello = json!({"message": "hello"});
        for (at_first, turns, heard) in cases {
            let dir = tempfile::tempdir().unwrap();
            let (socket, file) = (dir.path().join("game"), dir.path().join("pilot.lease"));
            let lend = |name| write_sealed_secret(&file, LEASE_ENTROPY, lease(name).to_string().as_bytes()).unwrap();
            if !at_first.is_empty() {
                lend(at_first);
            }
            let game = play(&socket, turns, |(under, makes_of_it), params| {
                let control = if under.is_empty() { Value::Null } else { lease(under) };
                assert_eq!((&params["arguments"], &params["control"]), (&hello, &control));
                match makes_of_it.split_once(", ") {
                    Some((refuses, next)) => {
                        lend(next);
                        Some(Err(refuses.to_owned()))
                    }
                    None if *makes_of_it == "silence" => None,
                    None if *makes_of_it == "signed" => Some(Ok(json!("signed"))),
                    None => Some(Err((*makes_of_it).to_owned())),
                }
            });
            let signs = async {
                tokio::task::yield_now().await;
                let mut program = Client::connect_unix(&socket).await.unwrap();
                program.lend_through(file.clone());
                program.call_beside_flight("sign_dapp_message", hello.clone()).await
            };
            let ((), outcome) = tokio::join!(game, signs);
            let told = outcome.map_or_else(|error| format!("{error:#}"), |signed| signed.as_str().unwrap().to_owned());
            assert!(told.starts_with(heard), "\"{told}\", and not \"{heard}\"");
        }
    }

    #[tokio::test]
    async fn a_lease_is_lent_for_as_long_as_it_is_held() {
        let dir = tempfile::tempdir().unwrap();
        let (socket, file) = (dir.path().join("game"), dir.path().join("pilot.lease"));
        let lent = || serde_json::from_slice::<Value>(&read_sealed_secret(&file, LEASE_ENTROPY).unwrap()).unwrap();
        let claim = json!({"controller_id": "gmind-daemon", "ttl_seconds": 30});
        let turns = [
            (claim.clone(), Ok(json!({"lease": "first"}))),
            (json!({"control": lease("first"), "ttl_seconds": 30}), Err("control_required".to_owned())),
            (claim, Ok(json!({"lease": "second"}))),
            (json!({"control": lease("second")}), Ok(json!({}))),
        ];
        let game = play(&socket, &turns, |(says, answer), params| {
            assert_eq!(params, says);
            Some(answer.clone())
        });
        let pilot = async {
            tokio::task::yield_now().await;
            let mut pilot = Client::connect_unix(&socket).await.unwrap();
            pilot.lend_through(file.clone());
            pilot.claim("gmind-daemon", 30).await.unwrap();
            assert_eq!(lent(), lease("first"));
            assert!(pilot.keep_alive("gmind-daemon", 30).await.unwrap(), "it had run out");
            assert_eq!(lent(), lease("second"));
            pilot.release().await.unwrap();
            assert!(!file.exists());
        };
        tokio::join!(game, pilot);
    }
}

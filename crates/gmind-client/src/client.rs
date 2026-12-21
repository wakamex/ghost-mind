//! High-level Ghost Protocol JSON-RPC 2.0 client.

use crate::registry::Instance;
use crate::token_store::TokenRecord;
use crate::traits::{GameError, GhostClient, MAX_BATCH_CALLS, rate_limit_wait};
use crate::transport::Transport;
use anyhow::{Context, Result, anyhow, bail};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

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
    transport: Transport,
    auth: Option<Value>,
    control: Arc<Mutex<Option<Value>>>,
    next_id: u64,
}

impl Client {
    /// Connects to a discovered game client instance and performs the version handshake.
    pub async fn connect(instance: &Instance) -> Result<Self> {
        let transport = Transport::connect(&instance.endpoint).await?;
        Self::from_transport(transport).await
    }

    /// Connects directly to a Unix domain socket path and performs the version handshake.
    #[cfg(unix)]
    pub async fn connect_unix(path: &std::path::Path) -> Result<Self> {
        let transport = Transport::connect_unix(path).await?;
        Self::from_transport(transport).await
    }

    async fn from_transport(transport: Transport) -> Result<Self> {
        let mut client = Self {
            transport,
            auth: None,
            control: Arc::default(),
            next_id: 1,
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
        self.transport.write_json(&message).await?;
        loop {
            let reply = self.transport.read_json().await?;
            if reply["id"] != id {
                continue;
            }
            if let Some(error) = reply.get("error") {
                return Err(anyhow!(GameError::from_rpc_error(error)));
            }
            return Ok(reply["result"].clone());
        }
    }

    /// Runs one catalog command, attaching the held writer lease when present and retrying
    /// transient rate limits.
    pub async fn call(&mut self, command: &str, arguments: Value) -> Result<Value> {
        let mut params = json!({"command": command, "arguments": arguments});
        if let Some(control) = self.lease() {
            params["control"] = control;
        }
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
            tokio::time::sleep(wait).await;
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
        self.transport.write_json(&Value::Array(frame)).await?;
        let replies = loop {
            if let Value::Array(items) = self.transport.read_json().await? {
                break items;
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

    /// Claims the character's writer lease for `ttl_seconds` (5..=120).
    pub async fn claim(&mut self, controller_id: &str, ttl_seconds: u32) -> Result<Value> {
        anyhow::ensure!(
            (5..=120).contains(&ttl_seconds),
            "writer lease ttl_seconds must be between 5 and 120"
        );
        let args = json!({"controller_id": controller_id, "ttl_seconds": ttl_seconds});
        let mut attempt = 0u32;
        let status = loop {
            match self.request("control_claim", args.clone()).await {
                Err(error) if attempt < 10 && error.to_string().contains("control_draining") => {
                    attempt += 1;
                    tokio::time::sleep(Duration::from_secs(2)).await;
                    let _ = self.control_status().await;
                }
                Err(error) if error.to_string().contains("control_busy") => {
                    let st = self.control_status().await.unwrap_or_default();
                    let holder = &st["writer"]["controller_id"];
                    if (holder != controller_id && !holder.is_null()) || attempt >= 24 {
                        return Err(error)
                            .with_context(|| format!("writer lease is held by {holder}"));
                    }
                    attempt += 1;
                    tokio::time::sleep(Duration::from_secs(5)).await;
                }
                other => break other?,
            }
        };
        let lease = status["lease"]
            .as_str()
            .context("control_claim returned no lease")?;
        self.adopt_lease(json!({"controller_id": controller_id, "lease": lease}));
        Ok(status)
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
        let held = self.held().take();
        if let Some(control) = held {
            self.request("control_release", json!({"control": control}))
                .await?;
        }
        Ok(())
    }

    /// Drops the local lease record without notifying the game client.
    pub fn forget_lease(&mut self) {
        *self.held() = None;
    }

    /// Returns the currently held lease object, if any.
    pub fn lease(&self) -> Option<Value> {
        self.held().clone()
    }

    /// Shares the writer lease slot with another `Client` connection.
    pub fn share_lease(&mut self, other: &Client) {
        self.control = other.control.clone();
    }

    /// Adopts a lease object obtained on another connection.
    pub fn adopt_lease(&mut self, control: Value) {
        *self.held() = Some(control);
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
        mut self,
        events: Option<Vec<String>>,
    ) -> Result<(Vec<String>, tokio::sync::mpsc::Receiver<Value>)> {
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
        tokio::spawn(async move {
            while let Ok(message) = self.transport.read_json().await {
                if message.get("id").is_none() && sender.send(message).await.is_err() {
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

/// Times `call_batch` resends rate-limited reads. A refusal without a stated wait costs about 2 s,
/// so three keep a daemon tick well inside its 10 s lease heartbeat.
const BATCH_RATE_LIMIT_RETRIES: usize = 3;

impl GhostClient for Client {
    async fn call(&mut self, command: &str, arguments: Value) -> Result<Value> {
        Client::call(self, command, arguments).await
    }

    fn holds_lease(&self) -> bool {
        Client::holds_lease(self)
    }

    async fn renew(&mut self, ttl_seconds: u32) -> Result<Value> {
        Client::renew(self, ttl_seconds).await
    }

    async fn call_batch(&mut self, calls: &[(&str, Value)]) -> Result<Vec<Result<Value>>> {
        Client::call_batch(self, calls).await
    }

    /// Sleeps up to `timeout` in 10 s chunks, sending keepalive `ping`s (the game closes idle
    /// connections after 30 s) and renewing the writer lease if held.
    async fn wait_event(&mut self, _names: &[&str], timeout: Duration) -> Result<Option<Value>> {
        let mut left = timeout;
        while !left.is_zero() {
            let chunk = left.min(Duration::from_secs(10));
            tokio::time::sleep(chunk).await;
            left -= chunk;
            if chunk.as_secs() >= 10 {
                self.ping().await?;
                if Client::holds_lease(self) {
                    Client::renew(self, 120).await?;
                }
            }
        }
        Ok(None)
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

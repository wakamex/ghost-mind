//! Offline scripted `GhostClient` implementation for deterministic unit and mission tests.

use crate::traits::{GameError, GhostClient};
use anyhow::{Result, anyhow};
use serde_json::{Value, json};
use std::collections::{HashMap, VecDeque};
use std::time::Duration;

/// One recorded call made against `MockClient`.
#[derive(Debug, Clone, PartialEq)]
pub struct MockCallRecord {
    pub command: String,
    pub arguments: Value,
}

/// Scripted offline `GhostClient` that serves queued per-command replies or sticky defaults and
/// records every call for assertions.
#[derive(Debug, Default)]
pub struct MockClient {
    holds_lease: bool,
    strict_lease_check: bool,
    queued: HashMap<String, VecDeque<std::result::Result<Value, GameError>>>,
    defaults: HashMap<String, Value>,
    history: Vec<MockCallRecord>,
    wait_calls: Vec<Duration>,
}

impl MockClient {
    pub fn new() -> Self {
        Self {
            holds_lease: true,
            strict_lease_check: false,
            queued: HashMap::new(),
            defaults: HashMap::new(),
            history: Vec::new(),
            wait_calls: Vec::new(),
        }
    }

    pub fn set_holds_lease(&mut self, held: bool) -> &mut Self {
        self.holds_lease = held;
        self
    }

    pub fn set_strict_lease_check(&mut self, strict: bool) -> &mut Self {
        self.strict_lease_check = strict;
        self
    }

    pub fn push_reply(&mut self, command: impl Into<String>, reply: Value) -> &mut Self {
        self.queued
            .entry(command.into())
            .or_default()
            .push_back(Ok(reply));
        self
    }

    pub fn push_error(&mut self, command: impl Into<String>, err: GameError) -> &mut Self {
        self.queued
            .entry(command.into())
            .or_default()
            .push_back(Err(err));
        self
    }

    pub fn set_default(&mut self, command: impl Into<String>, reply: Value) -> &mut Self {
        self.defaults.insert(command.into(), reply);
        self
    }

    pub fn history(&self) -> &[MockCallRecord] {
        &self.history
    }

    pub fn wait_calls(&self) -> &[Duration] {
        &self.wait_calls
    }
}

fn is_read_command(command: &str) -> bool {
    command.starts_with("get_")
        || command.starts_with("list_")
        || matches!(command, "show_info" | "preview_recipe" | "directional_scan")
}

impl GhostClient for MockClient {
    async fn call(&mut self, command: &str, arguments: Value) -> Result<Value> {
        self.history.push(MockCallRecord {
            command: command.to_owned(),
            arguments,
        });
        if self.strict_lease_check && !self.holds_lease && !is_read_command(command) {
            return Err(anyhow!(GameError::new(
                -32004,
                "control_required",
                format!("mutating command {command} requires a writer lease"),
            )));
        }
        if let Some(queue) = self.queued.get_mut(command)
            && let Some(item) = queue.pop_front()
        {
            return item.map_err(|e| anyhow!(e));
        }
        if let Some(default) = self.defaults.get(command) {
            return Ok(default.clone());
        }
        Err(anyhow!(GameError::new(
            -32601,
            "no_mock_reply",
            format!("MockClient has no reply configured for {command}"),
        )))
    }

    fn holds_lease(&self) -> bool {
        self.holds_lease
    }

    async fn renew(&mut self, _ttl_seconds: u32) -> Result<Value> {
        if !self.holds_lease {
            return Err(anyhow!(GameError::new(
                -32004,
                "no_lease",
                "no writer lease is held"
            )));
        }
        Ok(json!({"ok": true}))
    }

    async fn wait_event(&mut self, _names: &[&str], timeout: Duration) -> Result<Option<Value>> {
        self.wait_calls.push(timeout);
        Ok(None)
    }
}

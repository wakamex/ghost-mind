//! The connections that a program flies the ship on. The daemon and the commands that run a mission all use these.

use anyhow::{Context, Result};
use gmind_client::{Client, Instance};
use gmind_mission::{
    DAEMON_LEASE_RENEW_S, DAEMON_LEASE_TTL_S, EventSignals, LEASE_HEARTBEAT_MAX_AGE, LeaseHeartbeat, LogSink,
    LoggingClient, PluginHook, spawn_detached_command,
};
use serde_json::{Value, json};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::oneshot;
use tokio::task::JoinHandle;
use tokio::time::MissedTickBehavior;

/// What to do when the program that flies hangs.
#[derive(Default)]
pub(crate) struct DeadMan {
    /// How long without a sign of life, from the program or in its log, until the lease is given back. Without it the
    /// lease is no longer renewed, and runs out.
    pub after: Option<Duration>,
    pub hooks: Vec<PluginHook>,
    pub fallback_cmd: Option<String>,
}

/// One connection for the orders, one after the other, and two beside it: one hears the events of the game, and one
/// renews the writer lease for as long as the program shows that it is alive.
pub(crate) struct Connections {
    pub client: LoggingClient<Client>,
    pub character_id: Option<u64>,
    pub signals: Arc<EventSignals>,
    pub heartbeat: Arc<LeaseHeartbeat>,
    /// Where the lease is kept, for more connections to act under it.
    lease: Arc<Mutex<Option<Value>>>,
    listener: Option<JoinHandle<()>>,
    keeper: JoinHandle<()>,
    ends: oneshot::Sender<()>,
}

impl Connections {
    /// Opens them for the writer `controller_id`. With `claims` it takes the lease at once, and fails when another
    /// program has it.
    pub async fn open(
        connect: &impl AsyncFn() -> Result<(Instance, Client)>,
        controller_id: &'static str,
        claims: bool,
        log: Option<LogSink>,
        dead_man: DeadMan,
    ) -> Result<Self> {
        let (signals, heartbeat) = (EventSignals::new(), LeaseHeartbeat::new());
        let (_, listener) = connect().await?;
        let (_, keeper) = connect().await?;
        let (instance, mut client) = connect().await?;
        client.share_lease(&keeper);
        client.follow(Arc::clone(&signals.feed));
        if claims {
            client.claim(controller_id, DAEMON_LEASE_TTL_S).await.context("claiming Ghost Protocol writer lease")?;
        }
        let listener = match listener.into_events(None).await {
            Ok((_, messages)) => Some(signals.listen(messages, log.clone())),
            Err(err) => {
                eprintln!("no game events ({err:#}); waits run their full time");
                None
            }
        };
        let lease = client.lease_slot();
        let (ends, ended) = oneshot::channel();
        let keeper = keep_lease(keeper, controller_id, Arc::clone(&heartbeat), log.clone(), dead_man, ended);
        Ok(Self {
            client: LoggingClient::new(client, log),
            character_id: instance.character_id,
            signals,
            heartbeat,
            lease,
            listener,
            keeper: tokio::spawn(keeper),
            ends,
        })
    }

    /// Opens one more under the same lease for each order that goes out beside a step.
    pub fn beside<'a, F: AsyncFn() -> Result<(Instance, Client)>>(
        &self,
        connect: &'a F,
        log: Option<LogSink>,
    ) -> impl AsyncFn() -> Result<LoggingClient<Client>> + use<'a, F> {
        let lease = Arc::clone(&self.lease);
        async move || {
            let (_, mut client) = connect().await?;
            client.use_lease_slot(Arc::clone(&lease));
            Ok(LoggingClient::new(client, log.clone()))
        }
    }

    /// Gives the lease back.
    pub async fn close(self) {
        if let Some(listener) = self.listener {
            listener.abort();
        }
        let _ = self.ends.send(());
        let _ = self.keeper.await;
    }
}

/// Renews the lease every few seconds, but not for a program that hangs, and gives it back when `ended` says so.
async fn keep_lease(
    mut client: Client,
    controller_id: &'static str,
    heartbeat: Arc<LeaseHeartbeat>,
    log: Option<LogSink>,
    dead_man: DeadMan,
    mut ended: oneshot::Receiver<()>,
) {
    let mut interval = tokio::time::interval(Duration::from_secs(DAEMON_LEASE_RENEW_S));
    interval.set_missed_tick_behavior(MissedTickBehavior::Delay);
    interval.tick().await;
    loop {
        tokio::select! {
            _ = &mut ended => break,
            _ = interval.tick() => {}
        }
        if let Some(limit) = dead_man.after {
            let log_is_silent = log.as_ref().is_some_and(|log| log.last_write_age() >= limit);
            if log_is_silent || !heartbeat.is_alive(limit) {
                heartbeat.mark_lost();
                let _ = client.release().await;
                let reason = if log_is_silent { "watch_ndjson_silent" } else { "owner_loop_silent" };
                let payload = json!({"reason": reason, "timeout_s": limit.as_secs()});
                for hook in &dead_man.hooks {
                    let _ = hook.invoke("deadman", &payload);
                }
                if let Some(cmd) = &dead_man.fallback_cmd {
                    let _ = spawn_detached_command(cmd, "deadman", &payload);
                }
                return;
            }
        }
        if !heartbeat.is_alive(LEASE_HEARTBEAT_MAX_AGE) {
            continue;
        }
        match client.keep_alive(controller_id, DAEMON_LEASE_TTL_S).await {
            Ok(false) => {}
            Ok(true) => heartbeat.mark_reclaimed(),
            Err(_) => return heartbeat.mark_lost(),
        }
    }
    let _ = client.release().await;
}

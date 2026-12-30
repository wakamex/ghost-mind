//! The connections that a program flies the ship on. The daemon and the commands that run a mission all use these.

use anyhow::{Context, Result};
use gmind_client::{Client, Instance};
use gmind_mission::{
    DAEMON_LEASE_RENEW_S, DAEMON_LEASE_TTL_S, EventSignals, LEASE_HEARTBEAT_MAX_AGE, LeaseHeartbeat, LogSink,
    LoggingClient, PluginHook, spawn_detached_command,
};
use serde_json::json;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::oneshot;
use tokio::task::JoinHandle;
use tokio::time::MissedTickBehavior;

/// What to do when the program that flies hangs.
#[derive(Default)]
pub(crate) struct DeadMan {
    /// How long without a sign of life, from the program, until the lease is given back. Without it the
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
    pub character_name: Option<String>,
    pub instance_id: Option<String>,
    pub client_pid: Option<u64>,
    pub signals: Arc<EventSignals>,
    pub heartbeat: Arc<LeaseHeartbeat>,
    listener: Option<JoinHandle<()>>,
    observer: Option<JoinHandle<()>>,
    keeper: JoinHandle<()>,
    ends: oneshot::Sender<()>,
}

impl Connections {
    /// Opens them beside `client` for the writer `controller_id`. With `claims` it takes the lease at once, and fails when
    /// another program has it.
    pub async fn open(
        (instance, mut client): (Instance, Client),
        controller_id: &'static str,
        claims: bool,
        log: Option<LogSink>,
        dead_man: DeadMan,
    ) -> Result<Self> {
        let (signals, heartbeat) = (EventSignals::new(), LeaseHeartbeat::new());
        let (listener, keeper) = (client.beside().await?, client.beside().await?);
        client.follow(Arc::clone(&signals.feed));
        if claims {
            client.claim(controller_id, DAEMON_LEASE_TTL_S).await.context("claiming Ghost Protocol writer lease")?;
        }
        if let Some(log) = &log {
            log.connected(controller_id);
            if claims {
                log.lease("held", controller_id);
            }
        }
        let listener = match signals.subscribe(listener, log.clone()).await {
            Ok((_, task)) => Some(task),
            Err(err) => {
                eprintln!("no game events ({err:#}); waits run their full time");
                None
            }
        };
        let observer = log
            .as_ref()
            .map(|log| log.observe_beside(&client, Arc::clone(&signals)));
        let (ends, ended) = oneshot::channel();
        let keeper = keep_lease(keeper, controller_id, Arc::clone(&heartbeat), log.clone(), dead_man, ended);
        Ok(Self {
            client: LoggingClient::new(client, log),
            character_id: instance.character_id,
            character_name: instance.character_name,
            instance_id: instance.instance_id,
            client_pid: (instance.pid > 0).then_some(instance.pid),
            signals,
            heartbeat,
            listener,
            observer,
            keeper: tokio::spawn(keeper),
            ends,
        })
    }

    /// Gives the lease back.
    pub async fn close(self) {
        if let Some(listener) = self.listener {
            listener.abort();
        }
        if let Some(observer) = self.observer {
            observer.abort();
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
        if let Some(limit) = dead_man.after
            && !heartbeat.is_alive(limit)
        {
            heartbeat.mark_lost();
            let _ = client.release().await;
            if let Some(log) = &log {
                log.lease("lost", controller_id);
            }
            let payload = json!({"reason": "owner_loop_silent", "timeout_s": limit.as_secs()});
            for hook in &dead_man.hooks {
                let _ = hook.invoke("deadman", &payload);
            }
            if let Some(cmd) = &dead_man.fallback_cmd {
                let _ = spawn_detached_command(cmd, "deadman", &payload);
            }
            return;
        }
        if !heartbeat.is_alive(LEASE_HEARTBEAT_MAX_AGE) {
            continue;
        }
        match client.keep_alive(controller_id, DAEMON_LEASE_TTL_S).await {
            Ok(false) => {}
            Ok(true) => {
                heartbeat.mark_reclaimed();
                if let Some(log) = &log {
                    log.lease("lost", controller_id);
                    log.lease("held", controller_id);
                }
            }
            Err(_) => {
                heartbeat.mark_lost();
                if let Some(log) = &log {
                    log.lease("lost", controller_id);
                }
                return;
            }
        }
    }
    let released = client.release().await.is_ok();
    if let Some(log) = &log {
        log.lease(if released { "released" } else { "lost" }, controller_id);
    }
}

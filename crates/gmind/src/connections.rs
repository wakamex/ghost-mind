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
    keeper: Option<JoinHandle<()>>,
    ends: Option<oneshot::Sender<()>>,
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
            keeper: Some(tokio::spawn(keeper)),
            ends: Some(ends),
        })
    }

    fn stop_side_tasks(&mut self) {
        if let Some(listener) = self.listener.take() {
            listener.abort();
        }
        if let Some(observer) = self.observer.take() {
            observer.abort();
        }
        if let Some(ends) = self.ends.take() {
            let _ = ends.send(());
        }
    }

    /// Gives the lease back.
    pub async fn close(mut self) {
        self.stop_side_tasks();
        if let Some(keeper) = self.keeper.as_mut() {
            let _ = keeper.await;
            self.keeper = None;
        }
    }

    /// Gives the lease back within `timeout`, aborting and awaiting the keeper if the release hangs
    /// so it can never log `released` or `lost` after `close_within` returns.
    pub async fn close_within(mut self, timeout: Duration) {
        self.stop_side_tasks();
        if let Some(keeper) = self.keeper.as_mut() {
            if tokio::time::timeout(timeout, &mut *keeper).await.is_err() {
                keeper.abort();
                let _ = keeper.await;
            }
            self.keeper = None;
        }
    }
}

impl Drop for Connections {
    fn drop(&mut self) {
        if let Some(listener) = self.listener.take() {
            listener.abort();
        }
        if let Some(observer) = self.observer.take() {
            observer.abort();
        }
        if let Some(keeper) = self.keeper.take() {
            keeper.abort();
        }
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

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use gmind_client::Endpoint;
    use serde_json::Value;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::UnixListener;
    use tokio::sync::Notify;

    static NEXT_TEST_ID: AtomicU64 = AtomicU64::new(1);

    fn temp_test_dir(tag: &str) -> PathBuf {
        let id = NEXT_TEST_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "gmind-conn-{tag}-{}-{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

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
        let _ = stream.write_all(&len).await;
        let _ = stream.write_all(&bytes).await;
        let _ = stream.flush().await;
    }

    fn test_instance(sock: &Path) -> Instance {
        Instance {
            schema: Some(1),
            instance_id: Some("test-inst".into()),
            pid: 4242,
            endpoint: Endpoint::UnixSocket(sock.to_path_buf()),
            heartbeat: Some(1.0),
            character_id: Some(1),
            character_name: Some("Pilot".into()),
            solar_system_id: None,
            ship_item_id: None,
        }
    }

    fn spawn_lease_server(
        sock: &Path,
        hold_release: Arc<AtomicBool>,
        release_seen: Arc<AtomicBool>,
        release_go: Arc<Notify>,
    ) -> JoinHandle<()> {
        let listener = UnixListener::bind(sock).unwrap();
        tokio::spawn(async move {
            while let Ok((mut stream, _)) = listener.accept().await {
                let hold_release = Arc::clone(&hold_release);
                let release_seen = Arc::clone(&release_seen);
                let release_go = Arc::clone(&release_go);
                tokio::spawn(async move {
                    while let Some(req) = read_frame(&mut stream).await {
                        let method = req["method"].as_str().unwrap_or("");
                        let mut reply = match method {
                            "handshake" => json!({"result": {"protocol": 1}}),
                            "control_claim" => json!({"result": {"lease": "test-lease-1"}}),
                            "subscribe_events" => json!({"result": {"subscribed": []}}),
                            "control_release" => {
                                release_seen.store(true, Ordering::SeqCst);
                                if hold_release.load(Ordering::SeqCst) {
                                    release_go.notified().await;
                                }
                                json!({"result": {"released": true}})
                            }
                            _ => json!({"result": {}}),
                        };
                        reply["id"] = req["id"].clone();
                        write_frame(&mut stream, &reply).await;
                    }
                });
            }
        })
    }

    fn lease_events(log_path: &Path) -> Vec<String> {
        let text = std::fs::read_to_string(log_path).unwrap_or_default();
        text.lines()
            .filter_map(|line| serde_json::from_str::<Value>(line).ok())
            .filter(|rec| rec["kind"] == "operation" && rec["name"] == "lease_changed")
            .filter_map(|rec| rec["payload"]["to"].as_str().map(str::to_owned))
            .collect()
    }

    #[tokio::test]
    async fn close_within_aborts_hung_keeper_so_nothing_is_logged_after_close_returns() {
        let dir = temp_test_dir("hung");
        let sock = dir.join("game.sock");
        let log_path = dir.join("watch.ndjson");

        let hold_release = Arc::new(AtomicBool::new(true));
        let release_seen = Arc::new(AtomicBool::new(false));
        let release_go = Arc::new(Notify::new());
        let server = spawn_lease_server(
            &sock,
            Arc::clone(&hold_release),
            Arc::clone(&release_seen),
            Arc::clone(&release_go),
        );

        let sink = LogSink::spawn(&log_path, "test").unwrap();
        let client = Client::connect_unix(&sock).await.unwrap();
        let flown = Connections::open(
            (test_instance(&sock), client),
            "daemon",
            true,
            Some(sink.clone()),
            DeadMan::default(),
        )
        .await
        .unwrap();

        let started = std::time::Instant::now();
        flown.close_within(Duration::from_millis(120)).await;
        assert!(
            started.elapsed() < Duration::from_secs(1),
            "close_within should cut off a wedged release promptly, took {:?}",
            started.elapsed()
        );
        assert!(
            release_seen.load(Ordering::SeqCst),
            "keeper should have reached control_release before timing out"
        );

        // Simulate the reconnected session holding the lease right after close_within returns,
        // then unblock the old server handler so any surviving detached keeper would receive the
        // reply (or EOF when server aborts) and log "released" or "lost" after close returned.
        sink.lease("held", "daemon");
        release_go.notify_waiters();
        tokio::time::sleep(Duration::from_millis(80)).await;
        server.abort();
        tokio::time::sleep(Duration::from_millis(80)).await;
        sink.flush();

        let events = lease_events(&log_path);
        assert_eq!(
            events,
            vec!["held".to_owned()],
            "aborted keeper must not log released/lost after close_within returned"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn close_within_waits_for_clean_release_when_within_timeout() {
        let dir = temp_test_dir("clean");
        let sock = dir.join("game.sock");
        let log_path = dir.join("watch.ndjson");

        let hold_release = Arc::new(AtomicBool::new(false));
        let release_seen = Arc::new(AtomicBool::new(false));
        let release_go = Arc::new(Notify::new());
        let server = spawn_lease_server(
            &sock,
            Arc::clone(&hold_release),
            Arc::clone(&release_seen),
            Arc::clone(&release_go),
        );

        let sink = LogSink::spawn(&log_path, "test").unwrap();
        let client = Client::connect_unix(&sock).await.unwrap();
        let flown = Connections::open(
            (test_instance(&sock), client),
            "daemon",
            true,
            Some(sink.clone()),
            DeadMan::default(),
        )
        .await
        .unwrap();

        flown.close_within(Duration::from_secs(2)).await;
        sink.flush();
        server.abort();

        let events = lease_events(&log_path);
        assert_eq!(
            events,
            vec!["held".to_owned(), "released".to_owned()],
            "prompt release should complete and log released before close_within returns"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}

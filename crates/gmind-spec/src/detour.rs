//! External local collision/octree detour hook protocol and persistent `--serve` helper.

use anyhow::{Context, Result, bail};
use ghost_world::shapes::Vec3;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::process::Stdio;
use std::sync::{Arc, LazyLock, Mutex};
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt};

/// to an external detour hook in world coordinates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ObstacleBall {
    pub center: Vec3,
    /// The object's own radius. A hook adds [`DetourQuery::ship_radius_m`] to it.
    pub radius_m: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ball_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub type_name: Option<String>,
}

/// JSON request sent over stdin to an optional private local collision/octree detour hook.
/// Keeps client-extracted collision meshes and octree caches strictly outside public `gmind`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DetourQuery {
    pub solar_system_id: u64,
    pub from: Vec3,
    pub to: Vec3,
    pub ship_radius_m: f64,
    /// Set when the way leads near or through a structure, for which the answer may take 60 s.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub surroundings: Option<Surroundings>,
    /// Asks for a way through a structure that the hook has kept from an earlier query with
    /// `surroundings`. A hook that keeps none there answers [`DetourReply::UnknownSite`].
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub saved_site: bool,
    /// Nearby floating obstacles (ships, wrecks, containers, small assemblies) near the ship or
    /// along the planned way, in world coordinates. Sent on every query including `saved_site`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub balls: Vec<ObstacleBall>,
}

/// What stands around a ship at rest in `DetourQuery::from`, as the game tells it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Surroundings {
    /// The `objects` that `list_collision_objects` gives.
    pub objects: Vec<Value>,
    /// The replies to `get_collision_shapes` with `max_triangles` 100, one for each large object.
    pub samples: Vec<Value>,
}

/// JSON response returned over stdout by an optional private local collision/detour hook.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DetourReply {
    Clear,
    LeapVia { point: Vec3 },
    RockPath {
        waypoints: Vec<Vec3>,
        /// From how near each waypoint the ship can turn to the next and stay clear of the walls.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        turn_radii_m: Option<Vec<f64>>,
    },
    Shut {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reason: Option<String>,
    },
    /// The answer to a query with `saved_site` where the hook has kept no structure.
    UnknownSite,
}

/// Default maximum wall-clock duration allowed for one external `WaypointDetourHook` query so a
/// hung helper process can never stall the daemon's safety loop while leaving headroom for cold
/// startup and large rock-field octree queries.
pub const DEFAULT_DETOUR_HOOK_TIMEOUT: Duration = Duration::from_millis(1_500);

/// In-process detour handler for deterministic cross-platform tests and evals without subprocesses.
type InProcessFn = dyn Fn(&DetourQuery) -> Result<DetourReply> + Send + Sync;

#[derive(Clone)]
struct InProcessDetour(Arc<InProcessFn>);

impl std::fmt::Debug for InProcessDetour {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("InProcessDetour(..)")
    }
}

impl PartialEq for InProcessDetour {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for InProcessDetour {}

/// External local command implementing `DetourQuery` (stdin JSON) -> `DetourReply` (stdout JSON),
/// enforced with a strict execution timeout (`DEFAULT_DETOUR_HOOK_TIMEOUT` = 1,500 ms).
///
/// With the argument [`SERVE`] the process stays for the next query and answers one a line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WaypointDetourHook {
    pub command: Vec<String>,
    pub timeout: Duration,
    in_process: Option<InProcessDetour>,
}

/// The argument by which a hook is asked to stay.
const SERVE: &str = "--serve";

/// The hooks that wait for their next query, by command. One that answers is not among them, so that
/// a query given up on ends its process and never leaves its reply to the next one.
static WAITING_HOOKS: LazyLock<Mutex<HashMap<Vec<String>, ServingHook>>> = LazyLock::new(Mutex::default);

struct ServingHook {
    _process: tokio::process::Child,
    queries: tokio::process::ChildStdin,
    replies: tokio::io::BufReader<tokio::process::ChildStdout>,
    /// Of its file, which may be replaced by a newer one.
    version: Option<std::time::SystemTime>,
}

impl ServingHook {
    fn start(command: &[String]) -> Result<Self> {
        let mut process = spawn_hook(command)?;
        Ok(Self {
            queries: process.stdin.take().context("detour hook without stdin")?,
            replies: tokio::io::BufReader::new(process.stdout.take().context("detour hook without stdout")?),
            _process: process,
            version: Self::version_on_disk(command),
        })
    }

    fn version_on_disk(command: &[String]) -> Option<std::time::SystemTime> {
        std::fs::metadata(&command[0]).and_then(|file| file.modified()).ok()
    }

    /// The line it answers with. `None` when it has ended.
    async fn ask(&mut self, body: &[u8]) -> Option<String> {
        self.queries.write_all(&[body, b"\n"].concat()).await.ok()?;
        self.queries.flush().await.ok()?;
        let mut reply = String::new();
        self.replies.read_line(&mut reply).await.ok().filter(|&read| read > 0).map(|_| reply)
    }
}

fn spawn_hook(command: &[String]) -> Result<tokio::process::Child> {
    let mut cmd = tokio::process::Command::new(&command[0]);
    cmd.args(&command[1..])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true);
    #[cfg(windows)]
    {
        cmd.creation_flags(ghost_world::WINDOWS_CREATE_NO_WINDOW);
    }
    cmd.spawn().with_context(|| format!("spawning detour hook {}", command[0]))
}

/// Asks the hook that waits, else a new one, which then waits for the next query. `None` when neither
/// answers, as a hook that does not know [`SERVE`].
async fn ask_serving_hook(command: &[String], body: &[u8]) -> Result<Option<DetourReply>> {
    let waiting = WAITING_HOOKS.lock().expect("no holder panics").remove(command);
    let waiting = waiting.filter(|hook| hook.version == ServingHook::version_on_disk(command));
    for hook in [waiting, None] {
        let mut hook = hook.map_or_else(|| ServingHook::start(command), Ok)?;
        if let Some(reply) = hook.ask(body).await {
            WAITING_HOOKS.lock().expect("no holder panics").insert(command.to_vec(), hook);
            return serde_json::from_str(&reply).with_context(|| format!("detour hook: {}", reply.trim())).map(Some);
        }
    }
    Ok(None)
}

/// Splits a hook command line into argv tokens, honoring single and double quotes at token
/// boundaries (or immediately after `=`) while preserving Windows path backslashes and unquoted
/// inline JSON payloads such as `echo {"kind":"clear"}`.
pub fn split_command_line(spec: &str) -> Result<Vec<String>> {
    let mut args = Vec::new();
    let mut current = String::new();
    let mut in_token = false;
    let mut quote: Option<char> = None;
    let mut chars = spec.chars().peekable();
    while let Some(ch) = chars.next() {
        match quote {
            Some('\'') if ch == '\'' => quote = None,
            Some('"') if ch == '"' => quote = None,
            Some('"') if ch == '\\' && chars.peek() == Some(&'"') => {
                current.push(chars.next().unwrap_or('"'));
            }
            Some(_) => current.push(ch),
            None if (ch == '\'' || ch == '"') && (!in_token || current.ends_with('=')) => {
                quote = Some(ch);
                in_token = true;
            }
            None if ch.is_whitespace() => {
                if in_token {
                    args.push(std::mem::take(&mut current));
                    in_token = false;
                }
            }
            None => {
                current.push(ch);
                in_token = true;
            }
        }
    }
    if quote.is_some() {
        bail!("unterminated quote in command specification");
    }
    if in_token {
        args.push(current);
    }
    Ok(args)
}

impl WaypointDetourHook {
    pub fn from_command(command: Vec<String>, timeout: Duration) -> Self {
        Self { command, timeout, in_process: None }
    }

    pub fn in_process(
        handler: impl Fn(&DetourQuery) -> Result<DetourReply> + Send + Sync + 'static,
    ) -> Self {
        Self {
            command: Vec::new(),
            timeout: DEFAULT_DETOUR_HOOK_TIMEOUT,
            in_process: Some(InProcessDetour(Arc::new(handler))),
        }
    }

    pub fn parse_spec(spec: &str) -> Result<Self> {
        let command = split_command_line(spec)?;
        if command.is_empty() {
            bail!("detour hook command cannot be empty");
        }
        Ok(Self::from_command(command, DEFAULT_DETOUR_HOOK_TIMEOUT))
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout.max(Duration::from_millis(50));
        self
    }

    /// Queries the external local detour hook asynchronously with a wall-clock timeout, killing
    /// the child process on timeout or drop (`kill_on_drop(true)`). Uses a real wall-clock waiter
    /// so paused-time Tokio tests do not prematurely time out real OS subprocesses.
    pub async fn query(&self, req: &DetourQuery) -> Result<DetourReply> {
        if let Some(handler) = &self.in_process {
            return (handler.0)(req);
        }
        if self.command.is_empty() {
            return Ok(DetourReply::Clear);
        }
        let body = serde_json::to_vec(req)?;
        let command = self.command.clone();
        let timeout = self.timeout;
        Box::pin(async move {
            let run = async {
                let mut once = command.clone();
                once.retain(|arg| arg != SERVE);
                if once.len() < command.len()
                    && let Some(reply) = ask_serving_hook(&command, &body).await?
                {
                    return Ok(reply);
                }
                let mut child = spawn_hook(&once)?;
                if let Some(mut stdin) = child.stdin.take() {
                    let _ = stdin.write_all(&body).await;
                }
                let out = child
                    .wait_with_output()
                    .await
                    .with_context(|| format!("waiting for detour hook {}", command[0]))?;
                if !out.status.success() {
                    bail!("detour hook exited with status {}", out.status);
                }
                serde_json::from_slice(&out.stdout).context("parsing DetourReply JSON from detour hook")
            };
            let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
            let deadline = tokio::task::spawn_blocking(move || {
                matches!(done_rx.recv_timeout(timeout), Err(std::sync::mpsc::RecvTimeoutError::Timeout))
            });
            let res = tokio::select! {
                biased;
                res = run => Some(res),
                timed_out = deadline => {
                    if timed_out.unwrap_or(true) {
                        None
                    } else {
                        Some(Err(anyhow::anyhow!("detour hook waiter cancelled")))
                    }
                }
            };
            drop(done_tx);
            match res {
                Some(res) => res,
                None => bail!(
                    "detour hook {} timed out after {} ms",
                    command[0],
                    timeout.as_millis()
                ),
            }
        })
        .await
    }
}


#[cfg(all(test, unix))]
mod serve_tests {
    use super::*;
    use std::time::Duration;

    #[cfg(unix)]
    #[tokio::test]
    async fn a_serving_hook_stays_for_the_next_query_until_it_fails_or_is_replaced() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("hook.sh");
        // It counts its queries, and hangs on the one to 13.
        let script = r#"[ "$1" = --serve ] || { echo '{"kind":"shut","reason":"once"}'; exit; }
n=0
while read -r query; do
  n=$((n+1))
  case "$query" in *'"to":[13.0'*) exec sleep 10;; *'"to":[7.0'*) exit;; *'"to":[8.0'*) echo '{"error":"no shapes"}';; *) echo "{\"kind\":\"shut\",\"reason\":\"$n\"}";; esac
done"#;
        std::fs::write(&file, script).unwrap();
        let hook = WaypointDetourHook::from_command(
            vec!["/bin/sh".into(), file.display().to_string(), SERVE.into()],
            Duration::from_secs(5),
        );
        async fn ask_with(hook: &WaypointDetourHook, to: f64) -> String {
            let query = DetourQuery { solar_system_id: 1, from: [0.0; 3], to: [to, 0.0, 0.0], ship_radius_m: 30.0, surroundings: None, saved_site: false, balls: Vec::new() };
            match hook.query(&query).await {
                Ok(DetourReply::Shut { reason: Some(reason) }) => reason,
                other => format!("{:#}", other.unwrap_err()),
            }
        }
        let ask = |to: f64| ask_with(&hook, to);
        assert_eq!([ask(1.0).await, ask(1.0).await], ["1", "2"]);
        assert!(ask(8.0).await.contains("no shapes"));
        assert_eq!(ask(1.0).await, "4");
        let short_timeout = hook.clone().with_timeout(Duration::from_millis(400));
        assert!(ask_with(&short_timeout, 13.0).await.contains("timed out"));
        assert_eq!([ask(1.0).await, ask(7.0).await, ask(1.0).await], ["1", "once", "1"]);
        WAITING_HOOKS.lock().unwrap().get_mut(&hook.command).unwrap().version = None;
        assert_eq!([ask(1.0).await, ask(1.0).await], ["1", "2"]);
        WAITING_HOOKS.lock().unwrap().remove(&hook.command);
    }

}

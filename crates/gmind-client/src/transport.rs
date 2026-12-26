//! Low-level wire transport for Ghost Protocol.
//!
//! - On Unix (macOS and Linux): Unix domain stream socket with 4-byte unsigned big-endian length
//!   prefix followed by one UTF-8 JSON message in both directions. Requests are capped at 64 KiB
//!   and replies at 1 MiB.
//! - On Windows: message-mode named pipe with one JSON message per pipe write and no length prefix.

use crate::registry::Endpoint;
use anyhow::{Context, Result, bail};
use serde_json::Value;

/// Maximum outgoing JSON request frame size accepted by the game client (64 KiB).
pub const MAX_REQUEST_FRAME_BYTES: usize = 65_536;

/// Maximum incoming JSON reply frame size produced by the game client (1 MiB).
pub const MAX_REPLY_FRAME_BYTES: usize = 1_048_576;

/// How long to wait for a free instance of the game's pipe, all of which can be taken for a moment when several
/// programs connect at once.
#[cfg(windows)]
const PIPE_WAIT: std::time::Duration = std::time::Duration::from_secs(2);

/// Connected wire transport to a single Ghost Protocol server.
pub struct Transport {
    #[cfg(unix)]
    stream: tokio::net::UnixStream,
    #[cfg(windows)]
    pipe: tokio::net::windows::named_pipe::NamedPipeClient,
    #[cfg(windows)]
    buffer: Vec<u8>,
}

impl Transport {
    /// Opens a transport connection to `endpoint`.
    pub async fn connect(endpoint: &Endpoint) -> Result<Self> {
        #[cfg(unix)]
        match endpoint {
            Endpoint::UnixSocket(path) => Self::connect_unix(path).await,
            Endpoint::NamedPipe(name) => {
                bail!("cannot connect to Windows named pipe {name} on Unix")
            }
        }
        #[cfg(windows)]
        match endpoint {
            Endpoint::NamedPipe(name) => Self::connect_pipe(name).await,
            Endpoint::UnixSocket(path) => {
                bail!(
                    "cannot connect to Unix socket {} on Windows",
                    path.display()
                )
            }
        }
    }

    #[cfg(unix)]
    pub async fn connect_unix(path: &std::path::Path) -> Result<Self> {
        let stream = tokio::net::UnixStream::connect(path).await.with_context(|| {
            format!(
                "connecting to Ghost Protocol socket at {} (ensure the game runs under the same user)",
                path.display()
            )
        })?;
        Ok(Self { stream })
    }

    /// The game's end of a connection, for a game that a test plays.
    #[cfg(all(test, unix))]
    pub(crate) fn of(stream: tokio::net::UnixStream) -> Self {
        Self { stream }
    }

    #[cfg(windows)]
    pub async fn connect_pipe(pipe_name: &str) -> Result<Self> {
        use tokio::net::windows::named_pipe::{ClientOptions, PipeMode};
        use windows_sys::Win32::Foundation::ERROR_PIPE_BUSY;
        let open = || ClientOptions::new().pipe_mode(PipeMode::Message).open(pipe_name);
        let is_busy = |err: &std::io::Error| err.raw_os_error() == Some(ERROR_PIPE_BUSY as i32);
        let gives_up = std::time::Instant::now() + PIPE_WAIT;
        let mut pipe = open();
        // Another program can be quicker to take the free instance.
        while pipe.as_ref().is_err_and(is_busy) && free_instance(pipe_name, gives_up).await {
            pipe = open();
        }
        let pipe = pipe.with_context(|| format!("opening Ghost Protocol pipe {pipe_name}"))?;
        Ok(Self {
            pipe,
            buffer: vec![0; 64 * 1024],
        })
    }

    /// Validates and encodes one JSON frame without touching the underlying socket or pipe.
    pub(crate) fn encode_json(value: &Value) -> Result<Vec<u8>> {
        let payload = serde_json::to_vec(value)?;
        if payload.is_empty() {
            bail!("refusing to send empty JSON frame");
        }
        if payload.len() > MAX_REQUEST_FRAME_BYTES {
            bail!(
                "request frame is {} bytes, exceeding the {} byte limit",
                payload.len(),
                MAX_REQUEST_FRAME_BYTES
            );
        }
        Ok(payload)
    }

    /// Writes one JSON message frame to the game client.
    pub async fn write_json(&mut self, value: &Value) -> Result<()> {
        let payload = Self::encode_json(value)?;
        self.write_raw(&payload).await
    }

    pub(crate) async fn write_encoded(&mut self, payload: &[u8]) -> Result<()> {
        self.write_raw(payload).await
    }

    /// Reads one JSON message frame from the game client.
    pub async fn read_json(&mut self) -> Result<Value> {
        #[cfg(unix)]
        {
            use tokio::io::AsyncReadExt;
            let mut header = [0u8; 4];
            match self.stream.read_exact(&mut header).await {
                Ok(_) => {}
                Err(err) if err.kind() == std::io::ErrorKind::UnexpectedEof => {
                    bail!("the game closed the Ghost Protocol socket");
                }
                Err(err) => return Err(err).context("reading frame length from Ghost Protocol socket"),
            }
            let len = u32::from_be_bytes(header) as usize;
            if len == 0 {
                bail!("received zero-length frame from Ghost Protocol socket");
            }
            if len > MAX_REPLY_FRAME_BYTES {
                bail!(
                    "reply frame is {len} bytes, exceeding the {MAX_REPLY_FRAME_BYTES} byte limit"
                );
            }
            let mut payload = vec![0u8; len];
            self.stream
                .read_exact(&mut payload)
                .await
                .context("reading frame body from Ghost Protocol socket")?;
            serde_json::from_slice(&payload).context("parsing JSON reply from Ghost Protocol")
        }
        #[cfg(windows)]
        {
            use tokio::io::AsyncReadExt;
            let mut message = Vec::new();
            loop {
                let n = self.pipe.read(&mut self.buffer).await?;
                if n == 0 {
                    bail!("the game closed the Ghost Protocol pipe");
                }
                if message.len() + n > MAX_REPLY_FRAME_BYTES {
                    bail!(
                        "reply exceeded the {MAX_REPLY_FRAME_BYTES} byte limit before completing JSON"
                    );
                }
                message.extend_from_slice(&self.buffer[..n]);
                match serde_json::from_slice(&message) {
                    Ok(value) => return Ok(value),
                    Err(err) if err.is_eof() => continue,
                    Err(err) => return Err(err.into()),
                }
            }
        }
    }

    async fn write_raw(&mut self, payload: &[u8]) -> Result<()> {
        #[cfg(unix)]
        {
            use tokio::io::AsyncWriteExt;
            let len = u32::try_from(payload.len())
                .context("frame length overflows u32")?
                .to_be_bytes();
            self.stream
                .write_all(&len)
                .await
                .context("writing frame length to Ghost Protocol socket")?;
            self.stream
                .write_all(payload)
                .await
                .context("writing frame body to Ghost Protocol socket")?;
            self.stream
                .flush()
                .await
                .context("flushing Ghost Protocol socket")?;
            Ok(())
        }
        #[cfg(windows)]
        {
            use tokio::io::AsyncWriteExt;
            self.pipe
                .write_all(payload)
                .await
                .context("writing message to Ghost Protocol pipe")?;
            Ok(())
        }
    }
}

/// Waits until the pipe has a free instance. False when it has none by then.
#[cfg(windows)]
async fn free_instance(pipe_name: &str, gives_up: std::time::Instant) -> bool {
    use windows_sys::Win32::System::Pipes::WaitNamedPipeW;
    let left = gives_up.saturating_duration_since(std::time::Instant::now());
    let name: Vec<u16> = pipe_name.encode_utf16().chain([0]).collect();
    // SAFETY: the name ends with a zero and lives as long as the call.
    let wait = move || unsafe { WaitNamedPipeW(name.as_ptr(), left.as_millis() as u32) != 0 };
    !left.is_zero() && tokio::task::spawn_blocking(wait).await.unwrap_or(false)
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};
    use tokio::net::windows::named_pipe::{NamedPipeServer, PipeMode, ServerOptions};

    /// The only instance of a pipe, and its name.
    fn only_instance(tag: &str) -> (NamedPipeServer, String) {
        let name = format!(r"\\.\pipe\gmind-test-{tag}-{}", std::process::id());
        let server = ServerOptions::new().pipe_mode(PipeMode::Message).max_instances(1).create(&name).unwrap();
        (server, name)
    }

    #[tokio::test]
    async fn a_client_waits_for_an_instance_of_the_pipe_to_be_free() {
        let (server, name) = only_instance("wait");
        let first = Transport::connect_pipe(&name).await.unwrap();
        server.connect().await.unwrap();
        let second = tokio::spawn(async move { Transport::connect_pipe(&name).await.map(drop) });
        tokio::time::sleep(Duration::from_millis(300)).await;
        assert!(!second.is_finished(), "the first still has the only instance");
        drop(first);
        server.disconnect().unwrap();
        let freed = Instant::now();
        server.connect().await.unwrap();
        second.await.unwrap().unwrap();
        assert!(freed.elapsed() < Duration::from_millis(500), "waited {:?}", freed.elapsed());
    }

    #[tokio::test]
    async fn a_pipe_that_stays_busy_ends_the_wait_with_that_error() {
        let (_server, name) = only_instance("busy");
        let _first = Transport::connect_pipe(&name).await.unwrap();
        let since = Instant::now();
        let failed = Transport::connect_pipe(&name).await.err().unwrap();
        assert!(format!("{failed:#}").contains("os error 231"), "{failed:#}");
        assert!((PIPE_WAIT / 2..PIPE_WAIT * 2).contains(&since.elapsed()), "waited {:?}", since.elapsed());
    }
}

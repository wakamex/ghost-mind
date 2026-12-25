//! Has a game that has stopped drawing its world draw it for a while, as for a picture.

use crate::connect_authenticated;
use anyhow::{Context, Result, anyhow, ensure};
use serde_json::json;
use std::future::pending;
use std::time::Duration;
use tokio::process::Command;

/// Has the game draw its world until `command` ends, somebody stops gmind or `longest` is over, and then puts it back as
/// it was. Whoever flies the ship keeps the controls.
pub async fn draw_for_a_while(
    program: &str,
    character: Option<&str>,
    pid: Option<u64>,
    longest: Duration,
    command: &[String],
) -> Result<()> {
    // From here on a stop ends only the wait below.
    let stopped = tokio::spawn(stopped());
    let (instance, mut client) = connect_authenticated(program, character, pid).await?;
    let was_off = client.call("get_render_off", json!({})).await?["render_off"] == true;
    // The standard output is left to the command.
    if was_off {
        client.call_beside_flight("set_render_off", json!({"on": false})).await?;
        eprintln!("The game draws its world now, for at most {} s.", longest.as_secs());
    } else {
        eprintln!("The game draws its world already.");
        if command.is_empty() {
            return Ok(());
        }
    }
    let ended = tokio::select! {
        ended = run(command) => ended,
        _ = stopped => Ok(()),
        () = tokio::time::sleep(longest) => match command {
            [] => Ok(()),
            _ => Err(anyhow!("{} did not end within {} s", command.join(" "), longest.as_secs())),
        },
    };
    if was_off {
        // On a new connection, because the game closes one that has been silent for 30 s.
        let stop = async {
            let (_, mut client) = connect_authenticated(program, character, Some(instance.pid)).await?;
            client.call_beside_flight("set_render_off", json!({"on": true})).await
        };
        stop.await.context("the game still draws its world")?;
        eprintln!("The game has stopped drawing its world again.");
    }
    ended
}

/// Runs a program to its end. Without one this never ends.
async fn run(command: &[String]) -> Result<()> {
    let Some((program, arguments)) = command.split_first() else { return pending().await };
    let ended = Command::new(program).args(arguments).kill_on_drop(true).status().await;
    let ended = ended.with_context(|| format!("starting {program}"))?;
    ensure!(ended.success(), "{program} ended with {ended}");
    Ok(())
}

/// Ends when somebody stops gmind, with Ctrl+C or as another program does it.
async fn stopped() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        let Ok(mut terminated) = signal(SignalKind::terminate()) else { return pending().await };
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = terminated.recv() => {}
        }
    }
    #[cfg(not(unix))]
    let _ = tokio::signal::ctrl_c().await;
}

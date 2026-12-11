//! ssimulacra2 logic using [FFVship](https://codeberg.org/Line-fr/Vship) (GPU accelerated).
use crate::process::{Chunks, CmdError, CommandExt, ensure_success, exit_ok_stderr};
use anyhow::anyhow;
use log::{debug, info, warn};
use std::{io, path::Path, process::Stdio};
use tokio::process::Command;
use tokio_process_stream::{Item, ProcessChunkStream};
use tokio_stream::{Stream, StreamExt};

/// Fail early with a helpful message if FFVship cannot be run.
pub async fn ensure_installed() -> anyhow::Result<()> {
    let out = Command::new("FFVship")
        .arg("--version")
        .stdin(Stdio::null())
        .output()
        .await
        .map_err(spawn_err)?;
    ensure_success("FFVship --version", &out)
}

fn spawn_err(err: io::Error) -> anyhow::Error {
    match err.kind() {
        io::ErrorKind::NotFound => anyhow!(
            "FFVship not found in PATH, it is required for SSIMULACRA2 scoring. \
             See https://codeberg.org/Line-fr/Vship"
        ),
        _ => anyhow!("FFVship failed to start: {err}"),
    }
}

/// Calculate mean SSIMULACRA2 score using FFVship.
pub fn run(
    reference: &Path,
    distorted: &Path,
) -> anyhow::Result<impl Stream<Item = Ssimu2Out> + use<>> {
    info!(
        "ssimu2 {} vs reference {}",
        distorted.file_name().and_then(|n| n.to_str()).unwrap_or(""),
        reference.file_name().and_then(|n| n.to_str()).unwrap_or(""),
    );

    let (reference, distorted) = (reference.to_owned(), distorted.to_owned());
    let spawn = move || {
        let mut cmd = Command::new("FFVship");
        cmd.kill_on_drop(true)
            .arg2("--source", &reference)
            .arg2("--encoded", &distorted)
            .arg2("--metric", "SSIMULACRA2")
            .arg("--live-score-output")
            .stdin(Stdio::null());
        let cmd_str = cmd.to_cmd_str();
        debug!("cmd `{cmd_str}`");
        let ffvship = crate::process::child::AddOnDropChunkStream::from(
            ProcessChunkStream::try_from(cmd).map_err(spawn_err)?,
        );
        anyhow::Ok((ffvship, cmd_str))
    };
    let (mut ffvship, mut cmd_str) = spawn()?;

    Ok(async_stream::stream! {
        for attempt in 1.. {
            let mut stderr = Chunks::default();
            let mut scores = LiveScores::default();
            let mut result = None;
            while let Some(next) = ffvship.next().await {
                match next {
                    Item::Stdout(chunk) => {
                        if let Some((frame, frames)) = scores.push(&chunk) {
                            yield Ssimu2Out::Progress { frame, frames };
                        }
                    }
                    Item::Stderr(chunk) => stderr.push(&chunk),
                    Item::Done(code) => {
                        result = Some(exit_ok_stderr("FFVship", code, &cmd_str, &stderr));
                    }
                }
            }
            match result {
                Some(Err(_)) if attempt < MAX_ATTEMPTS && is_gpu_init_failure(&stderr) => {
                    warn!("FFVship failed to initialise the gpu, retrying");
                    match spawn() {
                        Ok(next) => (ffvship, cmd_str) = next,
                        Err(err) => {
                            yield Ssimu2Out::Err(CmdError(err.to_string()));
                            break;
                        }
                    }
                    continue;
                }
                Some(Err(err)) => yield Ssimu2Out::Err(err),
                _ => match scores.mean() {
                    Some(score) => yield Ssimu2Out::Done(score),
                    None => yield Ssimu2Out::Err(CmdError::new(
                        "could not parse FFVship ssimu2 scores",
                        &cmd_str,
                        &stderr,
                    )),
                },
            }
            break;
        }
    })
}

/// FFVship runs that fail to initialise the gpu are retried up to this many times in total.
const MAX_ATTEMPTS: u32 = 3;

/// Intermittent Vulkan device creation failure, seen on a GTX 970 in ~5% of runs.
/// Occurs before any scoring so is safe to retry.
fn is_gpu_init_failure(stderr: &Chunks) -> bool {
    stderr
        .rfind_line(|l| l.contains("failed to create logical device"))
        .is_some()
}

#[derive(Debug)]
pub enum Ssimu2Out {
    /// `frame` of `frames` scored.
    Progress {
        frame: u64,
        frames: u64,
    },
    /// Mean score.
    Done(f32),
    Err(CmdError),
}

/// Parser of FFVship `--live-score-output` stdout.
///
/// First line is the number of frames, then a `{frame_index} {score}` line per frame.
#[derive(Default)]
struct LiveScores {
    partial: Vec<u8>,
    frames: Option<u64>,
    sum: f64,
    count: u64,
}

impl LiveScores {
    /// Push a stdout chunk, returns progress `(scored, total)` if known.
    fn push(&mut self, chunk: &[u8]) -> Option<(u64, u64)> {
        self.partial.extend_from_slice(chunk);
        let end = self.partial.iter().rposition(|b| *b == b'\n')?;
        let lines: Vec<u8> = self.partial.drain(..=end).collect();
        for line in String::from_utf8_lossy(&lines).lines() {
            let mut parts = line.split_whitespace();
            match (parts.next(), parts.next()) {
                (Some(n), None) if self.frames.is_none() => self.frames = n.parse().ok(),
                (Some(_), Some(score)) => {
                    if let Ok(score) = score.parse::<f64>() {
                        self.sum += score;
                        self.count += 1;
                    }
                }
                _ => {}
            }
        }
        Some((self.count, self.frames?))
    }

    fn mean(&self) -> Option<f32> {
        (self.count > 0).then(|| (self.sum / self.count as f64) as f32)
    }
}

#[test]
fn parse_live_scores() {
    // frames may be out of order & chunks may split lines
    const OUT: &str = "4\n1 80.5\n0 90.25\n3 -10\n2 75.25\n";
    let mut scores = LiveScores::default();
    let mut last_progress = None;
    for chunk in OUT.as_bytes().chunks(3) {
        last_progress = scores.push(chunk).or(last_progress);
    }
    assert_eq!(last_progress, Some((4, 4)));
    assert_eq!(scores.mean(), Some(59.0));
}

#[test]
fn parse_live_scores_empty() {
    let mut scores = LiveScores::default();
    assert_eq!(scores.push(b"0\n"), Some((0, 0)));
    assert_eq!(scores.mean(), None);
}

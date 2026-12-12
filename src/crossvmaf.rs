//! VMAF scoring using [CrossVMAF](https://github.com/MapleMapleCat/CROSSVMAF) (GPU accelerated).
use crate::process::{Chunks, CmdError, CommandExt, ensure_success, exit_ok_stderr};
use anyhow::anyhow;
use log::{debug, info};
use std::{io, path::Path, process::Stdio};
use tokio::process::Command;
use tokio_process_stream::{Item, ProcessChunkStream};
use tokio_stream::{Stream, StreamExt};

const CLI: &str = "crossvmaf";

/// Fail early with a helpful message if crossvmaf cannot be run.
pub async fn ensure_installed() -> anyhow::Result<()> {
    let out = Command::new(CLI)
        .arg("--list-models")
        .stdin(Stdio::null())
        .output()
        .await
        .map_err(spawn_err)?;
    ensure_success("crossvmaf --list-models", &out)
}

fn spawn_err(err: io::Error) -> anyhow::Error {
    match err.kind() {
        io::ErrorKind::NotFound => anyhow!(
            "{CLI} not found in PATH, it is required for --crossvmaf scoring. \
             See https://github.com/MapleMapleCat/CROSSVMAF"
        ),
        _ => anyhow!("{CLI} failed to start: {err}"),
    }
}

/// Calculate the mean VMAF score using crossvmaf, which picks the vmaf v1.0.16 model
/// as ab-av1 does by default.
pub fn run(
    reference: &Path,
    distorted: &Path,
) -> anyhow::Result<impl Stream<Item = CrossvmafOut> + use<>> {
    info!(
        "crossvmaf {} vs reference {}",
        distorted.file_name().and_then(|n| n.to_str()).unwrap_or(""),
        reference.file_name().and_then(|n| n.to_str()).unwrap_or(""),
    );

    let mut cmd = Command::new(CLI);
    cmd.kill_on_drop(true)
        .arg2("--reference", reference)
        .arg2("--distorted", distorted)
        .arg2("--pool", "mean")
        .stdin(Stdio::null());

    let cmd_str = cmd.to_cmd_str();
    debug!("cmd `{cmd_str}`");
    let mut crossvmaf = crate::process::child::AddOnDropChunkStream::from(
        ProcessChunkStream::try_from(cmd).map_err(spawn_err)?,
    );

    Ok(async_stream::stream! {
        let mut stdout = Vec::new();
        let mut stderr = Chunks::default();
        let mut result = None;
        while let Some(next) = crossvmaf.next().await {
            match next {
                Item::Stdout(chunk) => stdout.extend_from_slice(&chunk),
                Item::Stderr(chunk) => stderr.push(&chunk),
                Item::Done(code) => result = Some(exit_ok_stderr("crossvmaf", code, &cmd_str, &stderr)),
            }
        }
        match (result, parse_score(&stdout)) {
            (Some(Err(err)), _) => yield CrossvmafOut::Err(err),
            (_, Some(score)) => yield CrossvmafOut::Done(score),
            _ => yield CrossvmafOut::Err(CmdError::new(
                "could not parse crossvmaf score",
                &cmd_str,
                &stderr,
            )),
        }
    })
}

#[derive(Debug)]
pub enum CrossvmafOut {
    /// Mean score.
    Done(f32),
    Err(CmdError),
}

/// Parse the pooled score from crossvmaf json output.
fn parse_score(json: &[u8]) -> Option<f32> {
    let doc: serde_json::Value = serde_json::from_slice(json).ok()?;
    let score = &doc["pool"]["score"];
    score
        .as_f64()
        .or_else(|| score["decimal"].as_f64())
        .map(|s| s as f32)
}

#[test]
fn parse_crossvmaf_score() {
    let json =
        br#"{"model":"vmaf_v1.0.16_3d0h","pool":{"method":"mean","score":95.25},"frames":[]}"#;
    assert_eq!(parse_score(json), Some(95.25));
    let fixed = br#"{"pool":{"method":"mean","score":{"raw_q32_32":1,"decimal":81.5}}}"#;
    assert_eq!(parse_score(fixed), Some(81.5));
    assert_eq!(parse_score(br#"{"error":"no device"}"#), None);
}

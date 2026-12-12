//! VMAF & SSIMULACRA2 scoring using
//! [VideoMetricsLab-cli](https://github.com/4KVCD/VideoMetricsLab) (GPU accelerated).
use crate::{
    process::{Chunks, CmdError, CommandExt, ensure_success, exit_ok_stderr},
    temporary::{self, TempKind},
};
use anyhow::{anyhow, bail};
use log::{debug, info};
use serde::Deserialize;
use std::{collections::HashMap, io, path::Path, process::Stdio};
use tokio::process::Command;
use tokio_process_stream::{Item, ProcessChunkStream};
use tokio_stream::{Stream, StreamExt};

const CLI: &str = "VideoMetricsLab-cli";

/// Fail early with a helpful message if VideoMetricsLab-cli cannot be run.
pub async fn ensure_installed() -> anyhow::Result<()> {
    let out = Command::new(CLI)
        .arg("--version")
        .stdin(Stdio::null())
        .output()
        .await
        .map_err(spawn_err)?;
    ensure_success("VideoMetricsLab-cli --version", &out)
}

fn spawn_err(err: io::Error) -> anyhow::Error {
    match err.kind() {
        io::ErrorKind::NotFound => anyhow!(
            "{CLI} not found in PATH, it is required for --vml scoring. \
             See https://github.com/4KVCD/VideoMetricsLab"
        ),
        _ => anyhow!("{CLI} failed to start: {err}"),
    }
}

/// A VideoMetricsLab-cli VMAF metric & model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VmafMetric {
    /// Metric key, e.g. "vmaf_v1".
    key: &'static str,
    /// Model option & value, e.g. ("--model-v1", "vmaf_v1_3d0h").
    model: (&'static str, String),
}

impl VmafMetric {
    /// Map the libvmaf model ab-av1 would use, from its ffmpeg libvmaf filter, to the
    /// equivalent VideoMetricsLab-cli metric.
    pub fn from_libvmaf_lavfi(lavfi: &str) -> anyhow::Result<Self> {
        let version = match lavfi.split_once("model=") {
            None => None,
            Some((_, model)) => {
                let model = model.split([':', ',', '[']).next().unwrap_or_default();
                match model.strip_prefix("version=") {
                    Some(version) => Some(version),
                    None => bail!("--vml only supports built-in vmaf models, not `model={model}`"),
                }
            }
        };
        Ok(match version {
            None | Some("vmaf_v0.6.1") => Self {
                key: "vmaf",
                model: ("--model", "standard".into()),
            },
            Some("vmaf_4k_v0.6.1") => Self {
                key: "vmaf",
                model: ("--model", "4k".into()),
            },
            Some(v) => match v.strip_prefix("vmaf_v1.0.16_") {
                Some(variant) => Self {
                    key: "vmaf_v1",
                    model: ("--model-v1", format!("vmaf_v1_{variant}")),
                },
                None => bail!("--vml does not support vmaf model `{v}`"),
            },
        })
    }
}

/// Calculate VMAF and/or SSIMULACRA2 scores using VideoMetricsLab-cli.
pub fn run(
    reference: &Path,
    distorted: &Path,
    vmaf: Option<VmafMetric>,
    ssimu2: bool,
) -> anyhow::Result<impl Stream<Item = VmlOut> + use<>> {
    info!(
        "vml {} vs reference {}",
        distorted.file_name().and_then(|n| n.to_str()).unwrap_or(""),
        reference.file_name().and_then(|n| n.to_str()).unwrap_or(""),
    );

    let json = distorted.with_extension("vml.json");
    temporary::add(&json, TempKind::NotKeepable);

    let metrics: Vec<_> = vmaf
        .as_ref()
        .map(|v| v.key)
        .into_iter()
        .chain(ssimu2.then_some(SSIMU2_KEY))
        .collect();

    let mut cmd = Command::new(CLI);
    cmd.kill_on_drop(true)
        .arg("compare")
        .arg2("-m", metrics.join(","));
    if let Some(VmafMetric {
        model: (opt, model),
        ..
    }) = &vmaf
    {
        cmd.arg2(*opt, model).arg2("--vmaf-on", "gpu");
    }
    cmd
        // more at once is only faster on very powerful GPUs & needs much more GPU memory
        .arg2("--more-gpu-at-once", "off")
        .arg2("--align", "off")
        .arg2("--black-bars", "none")
        .arg2("--scale-to", "reference")
        .arg("--no-save")
        .arg("--no-settings")
        .arg2("--progress", "jsonl")
        .arg2("--json", &json)
        .arg(reference)
        .arg(distorted)
        .stdin(Stdio::null());

    let cmd_str = cmd.to_cmd_str();
    debug!("cmd `{cmd_str}`");
    let mut vml = crate::process::child::AddOnDropChunkStream::from(
        ProcessChunkStream::try_from(cmd).map_err(spawn_err)?,
    );

    Ok(async_stream::stream! {
        let mut stderr = Chunks::default();
        let mut progress = Progress::default();
        let mut result = None;
        while let Some(next) = vml.next().await {
            match next {
                Item::Stdout(chunk) => {
                    if let Some((done, total)) = progress.push(&chunk) {
                        yield VmlOut::Progress { done, total };
                    }
                }
                Item::Stderr(chunk) => stderr.push(&chunk),
                Item::Done(code) => result = Some(exit_ok_stderr("VideoMetricsLab-cli", code, &cmd_str, &stderr)),
            }
        }
        if let Some(Err(err)) = result {
            yield VmlOut::Err(err);
            return;
        }
        let scores = tokio::fs::read(&json)
            .await
            .map_err(|e| e.to_string())
            .and_then(|out| Scores::parse(&out, vmaf.as_ref().map(|v| v.key), ssimu2));
        match scores {
            Ok(scores) => yield VmlOut::Done(scores),
            Err(err) => yield VmlOut::Err(CmdError::new(
                format!("could not read VideoMetricsLab-cli scores: {err}"),
                &cmd_str,
                &stderr,
            )),
        }
    })
}

const SSIMU2_KEY: &str = "ssimulacra2";

#[derive(Debug)]
pub enum VmlOut {
    /// `done` of `total` scoring work units complete.
    Progress {
        done: u64,
        total: u64,
    },
    Done(Scores),
    Err(CmdError),
}

#[derive(Debug, Default, PartialEq)]
pub struct Scores {
    pub vmaf: Option<f32>,
    pub ssimu2: Option<f32>,
}

impl Scores {
    /// Parse the `--json` results document of a single comparison.
    fn parse(json: &[u8], vmaf_key: Option<&str>, ssimu2: bool) -> Result<Self, String> {
        #[derive(Deserialize)]
        struct Document {
            #[serde(default)]
            error: Option<String>,
            #[serde(default)]
            videos: Vec<Video>,
        }
        #[derive(Deserialize)]
        struct Video {
            #[serde(default)]
            error: Option<String>,
            #[serde(default)]
            metrics: HashMap<String, Metric>,
        }
        #[derive(Deserialize)]
        struct Metric {
            score: Option<f32>,
        }

        let doc: Document = serde_json::from_slice(json).map_err(|e| e.to_string())?;
        if let Some(err) = doc.error {
            return Err(err);
        }
        let video = doc.videos.into_iter().next().ok_or("no video result")?;
        if let Some(err) = video.error {
            return Err(err);
        }
        let score = |key: &str| {
            video
                .metrics
                .get(key)
                .and_then(|m| m.score)
                .ok_or_else(|| format!("no {key} score"))
        };
        Ok(Self {
            vmaf: vmaf_key.map(score).transpose()?,
            ssimu2: ssimu2.then(|| score(SSIMU2_KEY)).transpose()?,
        })
    }
}

/// Parser of `--progress jsonl` stdout.
#[derive(Default)]
struct Progress {
    partial: Vec<u8>,
}

impl Progress {
    /// Push a stdout chunk, returns latest progress `(done, total)` if any.
    fn push(&mut self, chunk: &[u8]) -> Option<(u64, u64)> {
        #[derive(Deserialize)]
        struct Event {
            event: String,
            #[serde(default)]
            tasks: Vec<Task>,
        }
        #[derive(Deserialize)]
        struct Task {
            done: u64,
            total: u64,
        }

        self.partial.extend_from_slice(chunk);
        let end = self.partial.iter().rposition(|b| *b == b'\n')?;
        let lines: Vec<u8> = self.partial.drain(..=end).collect();
        lines
            .split(|b| *b == b'\n')
            .rev()
            .filter_map(|line| serde_json::from_slice::<Event>(line).ok())
            .filter(|e| e.event == "progress" && !e.tasks.is_empty())
            .map(|e| {
                e.tasks
                    .iter()
                    .fold((0, 0), |(d, t), task| (d + task.done, t + task.total))
            })
            .next()
    }
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn vmaf_metric_from_lavfi() {
        let metric = |lavfi| VmafMetric::from_libvmaf_lavfi(lavfi).map(|m| (m.key, m.model.1));
        assert_eq!(
            metric("[dis][ref]libvmaf=shortest=true:n_threads=8").unwrap(),
            ("vmaf", "standard".into())
        );
        assert_eq!(
            metric("libvmaf=n_threads=8:model=version=vmaf_4k_v0.6.1").unwrap(),
            ("vmaf", "4k".into())
        );
        assert_eq!(
            metric("libvmaf=n_threads=8:model=version=vmaf_v1.0.16_hfr_1d5h_2160").unwrap(),
            ("vmaf_v1", "vmaf_v1_hfr_1d5h_2160".into())
        );
        assert!(metric("libvmaf=model=path=custom.json").is_err());
        assert!(metric("libvmaf=model=version=vmaf_v0.6.1neg").is_err());
    }

    #[test]
    fn parse_progress() {
        let mut progress = Progress::default();
        let out = concat!(
            r#"{"event":"run_started"}"#,
            "\n",
            r#"{"event":"progress","job":1,"tasks":[{"metrics":["vmaf_v1"],"state":"running","done":40,"total":100,"fps":200.5},"#,
            r#"{"metrics":["ssimulacra2"],"state":"running","done":20,"total":100,"fps":90}]}"#,
            "\n",
        );
        let (a, b) = out.as_bytes().split_at(50);
        assert_eq!(progress.push(a), None);
        assert_eq!(progress.push(b), Some((60, 200)));
    }

    #[test]
    fn parse_scores() {
        let json = br#"{"app":"VideoMetricsLab","reference":{"path":"ref.mkv"},"videos":[
            {"path":"dis.mkv","status":"done","metrics":{
                "vmaf_v1":{"score":95.25,"frames":480},
                "ssimulacra2":{"score":81.5,"frames":480}}}]}"#;
        assert_eq!(
            Scores::parse(json, Some("vmaf_v1"), true),
            Ok(Scores {
                vmaf: Some(95.25),
                ssimu2: Some(81.5)
            })
        );
        assert_eq!(Scores::parse(json, None, false), Ok(Scores::default()));
        assert!(Scores::parse(json, Some("vmaf"), false).is_err());
        assert_eq!(
            Scores::parse(
                br#"{"videos":[{"error":"cannot open"}]}"#,
                Some("vmaf"),
                false
            ),
            Err("cannot open".into())
        );
    }
}

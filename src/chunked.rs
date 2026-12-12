//! Chunked scoring of whole videos for scorers that neither filter nor convert inputs.
//!
//! The reference & distorted are scored a chunk at a time from lossless constant frame rate
//! copies (the reference filtered & converted to the distorted pixel format), so temporary
//! disk use stays small however long the videos are.
use crate::{
    command::{args::PixelFormat, sample_encode::cache},
    ffprobe::{self, Ffprobe},
    process::{CommandExt, ensure_success},
    temporary::{self, TempKind},
};
use anyhow::Context;
use std::{
    future::Future,
    path::{Path, PathBuf},
    process::Stdio,
    time::Duration,
};
use tokio::process::Command;

const CHUNK_DURATION: Duration = Duration::from_secs(60);

pub struct Chunks<'a> {
    reference: &'a Path,
    distorted: &'a Path,
    reference_vfilter: Option<&'a str>,
    pix_fmt: Option<PixelFormat>,
    fps: f64,
    chunk_frames: u64,
    frames: u64,
    temp_dir: PathBuf,
}

/// A prepared chunk, its files are deleted on drop.
pub struct Chunk {
    pub reference: PathBuf,
    pub distorted: PathBuf,
    pub frames: u64,
}

impl Drop for Chunk {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.reference);
        let _ = std::fs::remove_file(&self.distorted);
    }
}

impl<'a> Chunks<'a> {
    pub fn new(
        reference: &'a Path,
        distorted: &'a Path,
        dprobe: &Ffprobe,
        reference_vfilter: Option<&'a str>,
        temp_dir: Option<PathBuf>,
    ) -> anyhow::Result<Self> {
        let fps = dprobe.fps.clone()?;
        let frames = dprobe.nframes()?;
        Ok(Self {
            reference,
            distorted,
            reference_vfilter,
            pix_fmt: dprobe.pixel_format(),
            fps,
            chunk_frames: ((CHUNK_DURATION.as_secs_f64() * fps).round() as u64).max(1),
            frames,
            temp_dir: temporary::process_dir(temp_dir)?,
        })
    }

    pub fn len(&self) -> u64 {
        self.frames.div_ceil(self.chunk_frames)
    }

    /// Losslessly cut chunk `idx` of both videos with identical constant frame rate timestamps.
    pub async fn prepare(&self, idx: u64) -> anyhow::Result<Chunk> {
        let start = CHUNK_DURATION * idx as u32;
        let frames = self.chunk_frames.min(self.frames - idx * self.chunk_frames);
        let name = |kind: &str| {
            self.temp_dir.join(
                self.distorted
                    .with_extension(format!("chunk{idx}.{kind}.mkv"))
                    .file_name()
                    .unwrap(),
            )
        };
        let chunk = Chunk {
            reference: name("ref"),
            distorted: name("dist"),
            frames,
        };
        for (input, dest, vfilter) in [
            (self.reference, &chunk.reference, self.reference_vfilter),
            (self.distorted, &chunk.distorted, None),
        ] {
            temporary::add(dest, TempKind::NotKeepable);
            self.lossless_cut(input, dest, start, frames, vfilter)
                .await?;
        }
        Ok(chunk)
    }

    async fn lossless_cut(
        &self,
        input: &Path,
        dest: &Path,
        start: Duration,
        frames: u64,
        vfilter: Option<&str>,
    ) -> anyhow::Result<()> {
        let out = Command::new("ffmpeg")
            .arg("-y")
            .arg2("-ss", start.as_secs_f64().to_string())
            .arg2("-i", input)
            .arg2("-map", "0:v:0")
            .arg2("-frames:v", frames.to_string())
            .arg2_opt("-vf", vfilter)
            .arg2("-fps_mode", "cfr")
            .arg2("-r", self.fps.to_string())
            .arg2("-c:v", "libx264")
            .arg2("-preset", "ultrafast")
            .arg2("-qp", "0")
            .arg2_opt("-pix_fmt", self.pix_fmt.map(|p| p.as_str()))
            .arg(dest)
            .stdin(Stdio::null())
            .output()
            .await
            .context("ffmpeg lossless chunk")?;
        if String::from_utf8_lossy(&out.stderr).contains("No space left on device") {
            anyhow::bail!(
                "not enough disk space for a {}s lossless chunk in {}, use --temp-dir",
                CHUNK_DURATION.as_secs(),
                self.temp_dir.display()
            );
        }
        ensure_success("ffmpeg lossless chunk", &out)
    }
}

/// Frame weighted mean of chunk scores.
#[derive(Debug, Default)]
pub struct Mean {
    sum: f64,
    frames: u64,
}

impl Mean {
    pub fn push(&mut self, score: f32, frames: u64) {
        self.sum += score as f64 * frames as f64;
        self.frames += frames;
    }

    pub fn get(&self) -> Option<f32> {
        (self.frames > 0).then(|| (self.sum / self.frames as f64) as f32)
    }
}

/// Score `distorted` vs `reference` with `score`, a scorer of two files, using the score cache.
///
/// Scored directly when no `reference_vfilter` is given & the scorer can handle the inputs as
/// they are (`needs_match`: requires equal pixel formats & resolutions), otherwise in chunks.
#[allow(clippy::too_many_arguments)]
pub async fn score<F, Fut>(
    scorer: &str,
    reference: &Path,
    distorted: &Path,
    reference_vfilter: Option<&str>,
    needs_match: bool,
    temp_dir: Option<PathBuf>,
    cache: bool,
    bar: &indicatif::ProgressBar,
    mut score: F,
) -> anyhow::Result<f32>
where
    F: FnMut(PathBuf, PathBuf) -> Fut,
    Fut: Future<Output = anyhow::Result<f32>>,
{
    let (cached, key) =
        cache::cached_score(cache, reference, distorted, (scorer, reference_vfilter)).await;
    if let Some(score) = cached {
        bar.set_message(format!("{scorer} (cache)"));
        return Ok(score);
    }

    let dprobe = ffprobe::probe(distorted);
    let rprobe = ffprobe::probe(reference);
    let res = |r: Option<(u32, u32)>| r.map_or("unknown".into(), |(w, h)| format!("{w}x{h}"));
    let mismatch_err = |rres| {
        anyhow::anyhow!(
            "{scorer} requires matching resolutions, reference {} distorted {}, \
             e.g. use --reference-vfilter scale={}",
            res(rres),
            res(dprobe.resolution),
            dprobe
                .resolution
                .map_or("…".into(), |(w, _)| format!("{w}:-2")),
        )
    };

    let score = match reference_vfilter {
        None if needs_match && rprobe.resolution != dprobe.resolution => {
            return Err(mismatch_err(rprobe.resolution));
        }
        None if !needs_match || rprobe.pixel_format() == dprobe.pixel_format() => {
            score(reference.into(), distorted.into()).await?
        }
        _ => {
            let chunks = Chunks::new(reference, distorted, &dprobe, reference_vfilter, temp_dir)?;
            let mut mean = Mean::default();
            for idx in 0..chunks.len() {
                let progress = mean
                    .get()
                    .map(|m| format!(", mean {m:.2}"))
                    .unwrap_or_default();
                bar.set_message(format!(
                    "{scorer} chunk {}/{}{progress}, ",
                    idx + 1,
                    chunks.len()
                ));
                let chunk = chunks.prepare(idx).await?;
                if idx == 0 && needs_match {
                    let rres = ffprobe::probe(&chunk.reference).resolution;
                    anyhow::ensure!(rres == dprobe.resolution, mismatch_err(rres));
                }
                let chunk_score = score(chunk.reference.clone(), chunk.distorted.clone()).await?;
                mean.push(chunk_score, chunk.frames);
            }
            mean.get().context("no chunks scored")?
        }
    };

    if let Some(key) = key {
        cache::cache_score(key, score).await?;
    }
    Ok(score)
}

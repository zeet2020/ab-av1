use crate::{
    command::{
        PROGRESS_CHARS,
        args::{self, PixelFormat},
    },
    crossvmaf::{self, CrossvmafOut},
    ffprobe,
    log::ProgressLogger,
    process::{CmdError, CommandExt, FfmpegOut, ensure_success},
    temporary::{self, TempKind},
    vmaf::{self, VmafOut},
};
use anyhow::{Context, ensure};
use clap::Parser;
use indicatif::{ProgressBar, ProgressStyle};
use log::warn;
use std::{
    path::{Path, PathBuf},
    pin::pin,
    process::Stdio,
    sync::atomic::Ordering,
    time::{Duration, Instant},
};
use tokio::process::Command;
use tokio_stream::StreamExt;

/// Full VMAF score calculation, distorted file vs reference file.
/// Works with videos and images.
///
/// * Auto sets model version (4k or 1k) according to resolution.
/// * Auto sets `n_threads` to system threads.
/// * Auto upscales lower resolution videos to the model.
#[derive(Parser)]
#[clap(verbatim_doc_comment)]
#[group(skip)]
pub struct Args {
    /// Reference video file.
    #[arg(long)]
    pub reference: PathBuf,

    /// Re-encoded/distorted video file.
    #[arg(long)]
    pub distorted: PathBuf,

    #[clap(flatten)]
    pub vmaf: args::Vmaf,

    #[clap(flatten)]
    pub score: args::ScoreArgs,

    /// Calculate VMAF with CrossVMAF (GPU accelerated) instead of ffmpeg,
    /// see <https://github.com/MapleMapleCat/CROSSVMAF>.
    /// Inputs must have matching resolutions, pixel formats & timestamps.
    #[arg(long)]
    pub crossvmaf: bool,
}

pub async fn vmaf(
    Args {
        reference,
        distorted,
        vmaf,
        score,
        crossvmaf,
    }: Args,
) -> anyhow::Result<()> {
    if crossvmaf {
        return crossvmaf_score(&reference, &distorted).await;
    }

    let bar = ProgressBar::new(1).with_style(
        ProgressStyle::default_bar()
            .template("{spinner:.cyan.bold} {elapsed_precise:.bold} {wide_bar:.cyan/blue} ({msg}eta {eta})")?
            .progress_chars(PROGRESS_CHARS)
    );
    bar.enable_steady_tick(Duration::from_millis(100));
    bar.set_message("vmaf running, ");

    let dprobe = ffprobe::probe(&distorted);
    let rprobe = ffprobe::probe(&reference);
    let nframes = dprobe.nframes().or_else(|_| rprobe.nframes());
    let duration = dprobe.duration.as_ref().or(rprobe.duration.as_ref());
    if let Ok(nframes) = nframes {
        bar.set_length(nframes);
    }

    let (lavfi, v0_lavfi) = vmaf.ffmpeg_lavfi(
        dprobe.resolution,
        PixelFormat::opt_max(dprobe.pixel_format(), rprobe.pixel_format()),
        score.reference_vfilter.as_deref(),
        dprobe.fps.ok(),
    );
    let vmaf_score =
        match do_vmaf_progress(&reference, &distorted, &bar, &nframes, duration, &lavfi).await {
            Ok(v) => v,
            Err(e)
                if let Some(v0_lavfi) = &v0_lavfi
                    && let Some(e) = e.downcast_ref::<CmdError>()
                    && e.could_be_caused_by_vmaf_model()
                    && {
                        warn!("v1 vmaf model not supported, falling back to v0");
                        args::DEFAULT_V0_MODELS.store(true, Ordering::Relaxed);
                        true
                    }
                    && let Ok(Some(score)) = do_vmaf_progress(
                        &reference, &distorted, &bar, &nframes, duration, v0_lavfi,
                    )
                    .await =>
            {
                Some(score)
            }
            Err(e) => return Err(e),
        };
    bar.finish();

    println!("{}", vmaf_score.context("no vmaf score")?);
    Ok(())
}

async fn crossvmaf_score(reference: &Path, distorted: &Path) -> anyhow::Result<()> {
    crossvmaf::ensure_installed().await?;
    let bar = ProgressBar::new_spinner().with_style(
        ProgressStyle::default_spinner()
            .template("{spinner:.cyan.bold} {elapsed_precise:.bold} {msg}")?,
    );
    bar.enable_steady_tick(Duration::from_millis(100));

    // crossvmaf neither scales nor converts, so match the reference to the distorted pixel format
    let (rprobe, dprobe) = (ffprobe::probe(reference), ffprobe::probe(distorted));
    ensure!(
        rprobe.resolution == dprobe.resolution,
        "--crossvmaf requires matching resolutions, reference {:?} distorted {:?}",
        rprobe.resolution,
        dprobe.resolution,
    );
    let mut reference = reference.to_path_buf();
    if let (Some(rfmt), Some(dfmt)) = (rprobe.pixel_format(), dprobe.pixel_format())
        && rfmt != dfmt
    {
        bar.set_message(format!("converting reference {rfmt} -> {dfmt} (lossless)"));
        reference = lossless_reference(&reference, distorted, dfmt).await?;
    }

    bar.set_message("crossvmaf running");
    let mut vmaf_score = None;
    let mut out = pin!(crossvmaf::run(&reference, distorted)?);
    while let Some(next) = out.next().await {
        match next {
            CrossvmafOut::Done(score) => vmaf_score = Some(score),
            CrossvmafOut::Err(e) => return Err(e.into()),
        }
    }
    bar.finish_and_clear();

    println!("{}", vmaf_score.context("no vmaf score")?);
    Ok(())
}

/// Losslessly convert `reference` to `pix_fmt`, keeping its timestamps.
async fn lossless_reference(
    reference: &Path,
    distorted: &Path,
    pix_fmt: PixelFormat,
) -> anyhow::Result<PathBuf> {
    let dest = distorted.with_extension(format!("crossvmaf-ref.{pix_fmt}.mkv"));
    temporary::add(&dest, TempKind::NotKeepable);
    let out = Command::new("ffmpeg")
        .arg("-y")
        .arg2("-i", reference)
        .arg2("-map", "0:v:0")
        .arg2("-fps_mode", "passthrough")
        .arg2("-c:v", "libx264")
        .arg2("-preset", "ultrafast")
        .arg2("-qp", "0")
        .arg2("-pix_fmt", pix_fmt.as_str())
        .arg(&dest)
        .stdin(Stdio::null())
        .output()
        .await
        .context("ffmpeg lossless reference")?;
    ensure_success("ffmpeg lossless reference", &out)?;
    Ok(dest)
}

async fn do_vmaf_progress(
    reference: &Path,
    distorted: &Path,
    bar: &ProgressBar,
    nframes: &Result<u64, ffprobe::ProbeError>,
    duration: Result<&Duration, &ffprobe::ProbeError>,
    lavfi: &args::VmafFfmpeg,
) -> anyhow::Result<Option<f32>> {
    let mut vmaf_score = None;
    let mut vmaf = pin!(vmaf::run(
        reference,
        distorted,
        &lavfi.filter_complex,
        lavfi.fps,
    )?);
    let mut logger = ProgressLogger::new(module_path!(), Instant::now());
    while let Some(vmaf) = vmaf.next().await {
        match vmaf {
            VmafOut::Done(score) => {
                vmaf_score = Some(score);
            }
            VmafOut::Progress(FfmpegOut::Progress {
                frame, fps, time, ..
            }) => {
                if fps > 0.0 {
                    bar.set_message(format!("vmaf {fps} fps, "));
                }
                if nframes.is_ok() {
                    bar.set_position(frame);
                }
                if let Ok(total) = duration {
                    logger.update(*total, time, fps);
                }
            }
            VmafOut::Progress(FfmpegOut::StreamSizes { .. }) => {}
            VmafOut::Err(e) => return Err(e.into()),
        }
    }
    Ok(vmaf_score)
}

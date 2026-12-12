use crate::{
    chunked,
    command::{
        PROGRESS_CHARS,
        args::{self, PixelFormat},
    },
    crossvmaf::{self, CrossvmafOut},
    ffprobe,
    log::ProgressLogger,
    process::{CmdError, FfmpegOut},
    vmaf::{self, VmafOut},
};
use anyhow::Context;
use clap::Parser;
use indicatif::{ProgressBar, ProgressStyle};
use log::warn;
use std::{
    path::{Path, PathBuf},
    pin::pin,
    sync::atomic::Ordering,
    time::{Duration, Instant},
};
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
    /// A reference with a different pixel format or a --reference-vfilter is losslessly prepared
    /// in 60s chunks, resolutions must match after --reference-vfilter.
    #[arg(long)]
    pub crossvmaf: bool,

    /// Directory to store temporary files in, e.g. lossless chunks when the reference is filtered.
    /// Defaults to the current working directory.
    #[arg(long, env = "AB_AV1_TEMP_DIR", value_hint = clap::ValueHint::DirPath)]
    pub temp_dir: Option<PathBuf>,

    /// Enable score caching (--crossvmaf), identifying the videos by path, size & modified time.
    #[arg(
        long,
        default_value_t = true,
        env = "AB_AV1_CACHE",
        action(clap::ArgAction::Set)
    )]
    pub cache: bool,
}

pub async fn vmaf(
    Args {
        reference,
        distorted,
        vmaf,
        score,
        crossvmaf,
        temp_dir,
        cache,
    }: Args,
) -> anyhow::Result<()> {
    if crossvmaf {
        return crossvmaf_score(
            &reference,
            &distorted,
            score.reference_vfilter.as_deref(),
            temp_dir,
            cache,
        )
        .await;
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

async fn crossvmaf_score(
    reference: &Path,
    distorted: &Path,
    reference_vfilter: Option<&str>,
    temp_dir: Option<PathBuf>,
    cache: bool,
) -> anyhow::Result<()> {
    crossvmaf::ensure_installed().await?;
    let bar = ProgressBar::new_spinner().with_style(
        ProgressStyle::default_spinner()
            .template("{spinner:.cyan.bold} {elapsed_precise:.bold} {msg}")?,
    );
    bar.enable_steady_tick(Duration::from_millis(100));
    bar.set_message("crossvmaf running");

    // crossvmaf neither filters, scales nor converts
    let score = chunked::score(
        "crossvmaf",
        reference,
        distorted,
        reference_vfilter,
        true,
        temp_dir,
        cache,
        &bar,
        |reference, distorted| async move {
            let mut out = pin!(crossvmaf::run(&reference, &distorted)?);
            match out.next().await {
                Some(CrossvmafOut::Done(score)) => Ok(score),
                Some(CrossvmafOut::Err(e)) => Err(e.into()),
                None => anyhow::bail!("no crossvmaf score"),
            }
        },
    )
    .await?;
    bar.finish_and_clear();

    println!("{score}");
    Ok(())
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

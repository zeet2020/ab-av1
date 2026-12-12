use crate::{
    command::PROGRESS_CHARS,
    ffprobe, sample,
    ssimu2::{self, Ssimu2Out},
};
use anyhow::Context;
use clap::Parser;
use indicatif::{ProgressBar, ProgressStyle};
use std::{path::PathBuf, pin::pin, time::Duration};
use tokio_stream::StreamExt;

/// Full SSIMULACRA2 score calculation, distorted file vs reference file.
/// Uses FFVship (GPU accelerated, https://codeberg.org/Line-fr/Vship) which must be installed.
///
/// Outputs the mean frame score.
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

    /// Ffmpeg video filter applied to the reference before analysis, e.g. to match a
    /// downscaled encode: --reference-vfilter scale=1920:-2.
    /// The reference is losslessly re-encoded to a temporary file with this filter.
    #[arg(long)]
    pub reference_vfilter: Option<String>,
}

pub async fn ssimu2(
    Args {
        reference,
        distorted,
        reference_vfilter,
    }: Args,
) -> anyhow::Result<()> {
    let bar = ProgressBar::new(1).with_style(
        ProgressStyle::default_bar()
            .template("{spinner:.cyan.bold} {elapsed_precise:.bold} {wide_bar:.cyan/blue} ({msg}eta {eta})")?
            .progress_chars(PROGRESS_CHARS)
    );
    bar.enable_steady_tick(Duration::from_millis(100));
    bar.set_message("ssimu2 running, ");
    ssimu2::ensure_installed().await?;

    // FFVship cannot filter, so score against a lossless filtered reference
    let reference = match reference_vfilter.as_deref() {
        Some(vf) => {
            bar.set_message("preparing lossless reference, ");
            let pix_fmt = ffprobe::probe(&distorted).pixel_format();
            sample::lossless_reference(&reference, &distorted, Some(vf), pix_fmt).await?
        }
        None => reference,
    };

    let mut ssimu2_out = pin!(ssimu2::run(&reference, &distorted)?);
    let mut score = None;
    while let Some(next) = ssimu2_out.next().await {
        match next {
            Ssimu2Out::Done(s) => score = Some(s),
            Ssimu2Out::Progress { frame, frames } => {
                bar.set_length(frames);
                bar.set_position(frame);
                if let Some(fps) = Some(bar.per_sec()).filter(|f| *f > 0.0) {
                    bar.set_message(format!("ssimu2 {fps:.0} fps, "));
                }
            }
            Ssimu2Out::Err(e) => return Err(e.into()),
        }
    }
    bar.finish();

    println!("{}", score.context("no ssimu2 score")?);
    Ok(())
}

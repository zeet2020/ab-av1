use crate::{
    chunked,
    command::PROGRESS_CHARS,
    ssimu2::{self, Ssimu2Out},
};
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
    /// The reference is losslessly prepared with this filter in 60s chunks.
    #[arg(long)]
    pub reference_vfilter: Option<String>,

    /// Directory to store temporary files in, e.g. lossless chunks when the reference is filtered.
    /// Defaults to the current working directory.
    #[arg(long, env = "AB_AV1_TEMP_DIR", value_hint = clap::ValueHint::DirPath)]
    pub temp_dir: Option<PathBuf>,

    /// Enable score caching , identifying the videos by path, size & modified time.
    #[arg(
        long,
        default_value_t = true,
        env = "AB_AV1_CACHE",
        action(clap::ArgAction::Set)
    )]
    pub cache: bool,
}

pub async fn ssimu2(
    Args {
        reference,
        distorted,
        reference_vfilter,
        temp_dir,
        cache,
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

    // FFVship cannot filter, but resizes the distorted & handles pixel formats itself
    let score = chunked::score(
        "ssimu2",
        &reference,
        &distorted,
        reference_vfilter.as_deref(),
        false,
        temp_dir,
        cache,
        &bar,
        |reference, distorted| {
            let bar = bar.clone();
            async move {
                let mut out = pin!(ssimu2::run(&reference, &distorted)?);
                while let Some(next) = out.next().await {
                    match next {
                        Ssimu2Out::Done(s) => return Ok(s),
                        Ssimu2Out::Progress { frame, frames } => {
                            bar.set_length(frames);
                            bar.set_position(frame);
                        }
                        Ssimu2Out::Err(e) => return Err(e.into()),
                    }
                }
                anyhow::bail!("no ssimu2 score")
            }
        },
    )
    .await?;
    bar.finish();

    println!("{score}");
    Ok(())
}

//! ffmpeg logic
use crate::{
    command::args::PixelFormat,
    process::{CommandExt, ensure_success},
    temporary::{self, TempKind},
};
use anyhow::Context;
use std::{
    hash::{DefaultHasher, Hash, Hasher},
    path::{Path, PathBuf},
    process::Stdio,
    time::Duration,
};
use tokio::process::Command;

/// Lossless constant frame rate sample options.
#[derive(Debug, Clone, Copy)]
pub struct Lossless {
    pub fps: f64,
    /// Convert to this pixel format, e.g. to match the encode.
    pub pix_fmt: Option<PixelFormat>,
}

/// Losslessly re-encode `input` with an optional `vfilter` & `pix_fmt`, keeping its timestamps.
///
/// For scorers that neither filter, scale nor convert, e.g. a reference downscaled the same
/// way as the encode & in its pixel format. Written beside `beside` as a temporary file.
pub async fn lossless_reference(
    input: &Path,
    beside: &Path,
    vfilter: Option<&str>,
    pix_fmt: Option<PixelFormat>,
) -> anyhow::Result<PathBuf> {
    let mut hasher = DefaultHasher::new();
    (input, vfilter, pix_fmt.map(|p| p.as_str())).hash(&mut hasher);
    let dest = beside.with_extension(format!("ref{:x}.mkv", hasher.finish() as u32));
    if dest.exists() {
        return Ok(dest);
    }
    temporary::add(&dest, TempKind::Keepable);

    let mut cmd = Command::new("ffmpeg");
    cmd.arg("-y")
        .arg2("-i", input)
        .arg2("-map", "0:v:0")
        .arg2("-fps_mode", "passthrough")
        .arg2_opt("-vf", vfilter)
        .arg2("-c:v", "libx264")
        .arg2("-preset", "ultrafast")
        .arg2("-qp", "0")
        .arg2_opt("-pix_fmt", pix_fmt.map(|p| p.as_str()));
    let out = cmd
        .arg(&dest)
        .stdin(Stdio::null())
        .output()
        .await
        .context("ffmpeg lossless reference")?;
    ensure_success("ffmpeg lossless reference", &out)?;
    Ok(dest)
}

/// Create a sample from `sample_start` + `frames`.
///
/// Fast as this uses `-c:v copy`. With `lossless` the sample is instead encoded
/// losslessly at a constant frame rate, for scorers that require the reference &
/// distorted timestamps & pixel formats to match exactly, which a copied sample's may not.
pub async fn copy(
    input: &Path,
    sample_start: Duration,
    floor_to_sec: bool,
    frames: u32,
    lossless: Option<Lossless>,
    temp_dir: Option<PathBuf>,
) -> anyhow::Result<PathBuf> {
    let mut sample_start_s = sample_start.as_secs_f32();
    if floor_to_sec {
        sample_start_s = sample_start_s.floor();
    }

    let mut dest = temporary::process_dir(temp_dir)?;
    // Always using mkv for the samples works better than, e.g. using mp4 for mp4s
    // see https://github.com/alexheretic/ab-av1/issues/82#issuecomment-1337306325
    dest.push(
        input
            .with_extension(match lossless {
                None => format!("sample{sample_start_s}+{frames}f.mkv"),
                Some(_) => format!("sample{sample_start_s}+{frames}f.cfr.mkv"),
            })
            .file_name()
            .unwrap(),
    );
    if dest.exists() {
        return Ok(dest);
    }
    temporary::add(&dest, TempKind::Keepable);

    if let Some(Lossless { fps, pix_fmt }) = lossless {
        let mut cmd = Command::new("ffmpeg");
        cmd.arg("-y")
            .arg2("-ss", sample_start_s)
            .arg2("-i", input)
            .arg2("-map", "0:v:0")
            .arg2("-frames:v", frames)
            .arg2("-fps_mode", "cfr")
            .arg2("-r", fps.to_string())
            .arg2("-c:v", "libx264")
            .arg2("-preset", "ultrafast")
            .arg2("-qp", "0");
        if let Some(pix_fmt) = pix_fmt {
            cmd.arg2("-pix_fmt", pix_fmt.as_str());
        }
        let out = cmd
            .arg(&dest)
            .stdin(Stdio::null())
            .output()
            .await
            .context("ffmpeg lossless cfr sample")?;
        ensure_success("ffmpeg lossless cfr sample", &out)?;
        return Ok(dest);
    }

    // Note: `-ss` before `-i` & `-frames:v` instead of `-t`
    // See https://github.com/alexheretic/ab-av1/issues/36#issuecomment-1146634936
    let mut out = Command::new("ffmpeg")
        .arg("-y")
        .arg2("-ss", sample_start_s)
        .arg2("-i", input)
        .arg2("-frames:v", frames)
        .arg2("-c:v", "copy")
        .arg("-an")
        .arg("-sn")
        .arg(&dest)
        .stdin(Stdio::null())
        .output()
        .await
        .context("ffmpeg copy")?;

    if !out.status.success()
        && String::from_utf8_lossy(&out.stderr)
            .contains("Can't write packet with unknown timestamp")
    {
        out = Command::new("ffmpeg")
            .arg("-y")
            // try +genpts workaround
            .arg2("-fflags", "+genpts")
            .arg2("-ss", sample_start_s)
            .arg2("-i", input)
            .arg2("-frames:v", frames)
            .arg2("-c:v", "copy")
            .arg("-an")
            .arg("-sn")
            .arg(&dest)
            .stdin(Stdio::null())
            .output()
            .await
            .context("ffmpeg copy")?;
    }

    ensure_success("ffmpeg copy", &out)?;
    Ok(dest)
}

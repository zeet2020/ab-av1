# ab-av1
AV1 video encoding tool with fast VMAF sampling & automatic encoder crf calculation. 
Uses _ffmpeg_, _svt-av1_ & _vmaf_.

![](https://user-images.githubusercontent.com/2331607/151695971-d36f55a7-a157-4d5d-ae06-4cc9e2c0d46f.png "Find the best crf encoding setting for VMAF 95 quality")

Also supports other ffmpeg compatible encoders like libx265 & libx264.

### Command: auto-encode
Automatically determine the best crf to deliver the `--min-vmaf` and use it to encode a video or image.

Two phases:
* [crf-search](#command-crf-search) to determine the best --crf value
* ffmpeg to encode using the settings

```
ab-av1 auto-encode [OPTIONS] -i <INPUT> --preset <PRESET> --min-vmaf <MIN_VMAF>
```

### Command: crf-search
Interpolated binary search using [sample-encode](#command-sample-encode) to find the best 
crf value delivering `--min-vmaf` & `--max-encoded-percent`.

Outputs:
* Best crf value
* Mean sample VMAF score
* Predicted full encode size
* Predicted full encode time

```
ab-av1 crf-search [OPTIONS] -i <INPUT> --preset <PRESET> --min-vmaf <MIN_VMAF>
```

#### Notable options
* `--min-xpsnr <MIN_XPSNR>` may be used as an alternative to VMAF.
* `--min-ssimu2 <MIN_SSIMU2>` may be used as an alternative to VMAF, requires [FFVship](https://codeberg.org/Line-fr/Vship).

### Command: sample-encode
Encode short video samples of an input using provided **crf** & **preset**. 
This is much quicker than full encode/vmaf run. 

Outputs:
* Mean sample VMAF score
* Predicted full encode size
* Predicted full encode time

```
ab-av1 sample-encode [OPTIONS] -i <INPUT> --crf <CRF> --preset <PRESET>
```

#### Notable options
* `--xpsnr` specifies calculation of XPSNR score instead of VMAF.
* `--ssimu2` specifies calculation of SSIMULACRA2 score instead of VMAF, requires [FFVship](https://codeberg.org/Line-fr/Vship).

### Command: encode
Invoke ffmpeg to encode a video or image.

```
ab-av1 encode [OPTIONS] -i <INPUT> --crf <CRF> --preset <PRESET>
```

#### Notable options
These also apply to [auto-encode](#command-auto-encode).
* `--verify` checks the finished encode before it is moved into place: decodes it in full
  failing on decode errors (`--verify-decode`) & fails if its duration does not match the
  input within 2s (`--verify-duration`). Either check can be enabled on its own.
  The encoder can otherwise exit successfully having written a damaged or cut short result,
  e.g. from a truncated input.
* `--fail-fast` stops the encode at the first ffmpeg reported error instead of writing a
  damaged result.

### Command: vmaf
Full VMAF score calculation, distorted file vs reference file.
Works with videos and images.

* Auto sets model version (4k or 1k) according to resolution.
* Auto sets _n_threads_ to system threads.
* Auto upscales lower resolution videos to the model.

```
ab-av1 vmaf --reference <REFERENCE> --distorted <DISTORTED>
```

### Command: xpsnr
Full XPSNR score calculation, distorted file vs reference file.
Works with videos and images.

```
ab-av1 xpsnr --reference <REFERENCE> --distorted <DISTORTED>
```

### Command: ssimu2
Full SSIMULACRA2 score calculation, distorted file vs reference file.
Uses [FFVship](https://codeberg.org/Line-fr/Vship) (GPU accelerated) which must be installed.

```
ab-av1 ssimu2 --reference <REFERENCE> --distorted <DISTORTED>
```

## SSIMULACRA2
[SSIMULACRA2](https://github.com/cloudinary/ssimulacra2) may be used as an alternative to VMAF,
calculated on the GPU by [FFVship](https://codeberg.org/Line-fr/Vship).
Scores are roughly 0-100 (can be negative), higher is better. ~70-80 is a typical target.

```sh
ab-av1 crf-search -i vid.mkv --preset 8 --min-ssimu2 80
ab-av1 sample-encode -i vid.mkv --preset 8 --crf 30 --ssimu2
# also calculate VMAF, the search still targets SSIMULACRA2
ab-av1 crf-search -i vid.mkv --preset 8 --min-ssimu2 80 --and-vmaf
```

### Installing FFVship
`FFVship` must be in `$PATH`.
* Windows: pre-built binaries in the [Vship releases](https://codeberg.org/Line-fr/Vship/releases),
  add the extracted folder to `PATH`.
* Arch Linux: [AUR](https://aur.archlinux.org/packages/ffvship).
* Linux: build from source (requires ffms2 dev package e.g. `libffms2-dev`, and Vulkan headers or CUDA/HIP).
  ```sh
  git clone https://codeberg.org/Line-fr/Vship && cd Vship
  make build BACKEND=Vulkan   # or Cuda / HIP
  make buildFFVSHIP
  make install PREFIX=$HOME/.local
  FFVship --list-gpu
  ```

## CrossVMAF
`--crossvmaf` calculates VMAF with [CrossVMAF](https://github.com/MapleMapleCat/CROSSVMAF)
instead of ffmpeg, on the GPU with Vulkan (including Intel Arc). It picks the vmaf v1.0.16 model as
ab-av1 does by default.

```sh
ab-av1 crf-search -i vid.mkv --preset 8 --min-vmaf 95 --crossvmaf
ab-av1 vmaf --reference vid.mkv --distorted vid.av1.mkv --crossvmaf
```

`crossvmaf` must be in `PATH`, see the [CrossVMAF releases](https://github.com/MapleMapleCat/CROSSVMAF/releases).
CrossVMAF neither scales nor converts videos & requires the reference & encode timestamps to match
exactly, so samples are losslessly encoded at a constant frame rate in the encode's pixel format instead
of copied. `--vfilter`/`--reference-vfilter` (e.g. downscaling 4K to 1080p with `--vfilter scale=1920:-2`)
are applied to a lossless copy of the reference, so the encode is scored at its own resolution, like ffmpeg VMAF
with `--vmaf-scale none`. `ab-av1 vmaf --crossvmaf` & `ab-av1 ssimu2` likewise score with `--reference-vfilter`
(and crossvmaf a differing pixel format) from lossless copies made 60s at a time, so temporary disk use stays at
a couple of GB (see `--temp-dir`) however long the videos are. Their scores are cached (`--cache false` to disable).
`--crossvmaf` does not support images, `--vmaf-scale` upscaling, `--vmaf` args or `--vmaf-fps`.

### Limitations
* FFVship decodes the files itself, so with `--vfilter`/`--reference-vfilter` (e.g. `--vfilter scale=1920:-2`
  for a 4K to 1080p encode) a lossless copy of the reference is filtered instead. `ab-av1 ssimu2` accepts
  `--reference-vfilter` for the same, scoring in 60s chunks. Images are not supported.
* Frames are compared by index, not timestamp, so dropped/duplicated frames misalign the comparison.
  A distorted resolution that differs from the reference is resized by FFVship.
* The score is the arithmetic mean of frame scores, no percentile pooling.
* Identical inputs may score slightly under 100 (e.g. ~99.6 with the Vulkan backend),
  so very high targets may be unreachable.
* GPU selection & FFVship thread options are not exposed, FFVship defaults are used.
* FFVship gpu initialisation failures ("failed to create logical device") are retried up to 3 times.
* With `--and-vmaf` the crf-search result line shows only SSIMULACRA2, VMAF is in the logs (`-v`)
  & json output.

## JSON output
See `--stdout-format json` [docs](./stdout-format-json.md).

## Install
### Arch Linux
Available in the [AUR](https://aur.archlinux.org/packages/ab-av1).

### Linux
Pre-built statically linked x86_64-unknown-linux-musl binary included in the [latest release](https://github.com/alexheretic/ab-av1/releases/latest).

### Windows
Pre-built **ab-av1.exe** included in the [latest release](https://github.com/alexheretic/ab-av1/releases/latest).

### Using cargo
Latest release
```sh
cargo install ab-av1
```

Latest code direct from git
```sh
cargo install --git https://github.com/alexheretic/ab-av1
```

### Requirements
**ffmpeg** that isn't too old with libsvtav1, libvmaf, libopus enabled. 

`ffmpeg` should be in `$PATH`.

Optional: **FFVship** in `$PATH` for SSIMULACRA2 scoring, see [SSIMULACRA2](#ssimulacra2).

## Debug
Enable debug logs by setting env var `RUST_LOG=ab_av1=debug`. This includes all ffmpeg calls.

```
$ RUST_LOG=ab_av1=debug ab-av1 auto-encode -i vid.mkv
```

## Minimum supported rust compiler
Maintained with [latest stable rust](https://gist.github.com/alexheretic/d1e98d8433b602e57f5d0a9637927e0c).

# Open and analyze local recordings

Use this guide for synthetic footage or recordings you have permission to process.
Keep inputs, converted videos, measurements and exported notes private. Studio
never needs a camera URL, an account or an upload. The browser presents saved
results. The optional Python command runs the analysis locally.

| Goal | Start here |
| --- | --- |
| Play aligned MP4s right away | [Empty viewer](#open-the-viewer) · Node only |
| Test the whole workflow without a dataset | [Two camera example](#try-two-cameras) |
| Set offsets, convert clips or measure activity | [Prepare a collection](#prepare-a-collection) |
| Pick a box and save a comparison across cameras | [Reference walkthrough](local-reference.md) |
| Run a CPU detector on authorized samples | [Detector setup](#optional-cpu-detector) |
| Reproduce the CHIRLA study | [Authorized playback](chirla.md) or [benchmark setup](chirla-inference.md) |

## Open the viewer

Install Git and Node 22 with npm. Work from the repository root.

```sh
git clone https://github.com/tanhungp/viewbraid.git
cd viewbraid
npm --prefix studio ci --ignore-scripts
npm --prefix studio run viewer
```

Open `.local/ViewBraid-Viewer.html` in a current desktop browser with H.264
support. Use **Archive → Open folder**. On macOS, press Command+Shift+G in
the picker to enter a hidden directory such as `.local/sessions`. The file picker may call this an
upload. This viewer blocks network connections.

- For one browser-compatible MP4, M4V or WebM per camera, check **Aligned
  files** only when all files share a start. The filename stem becomes the
  camera ID. Use unique simple names. Spaces become hyphens.
- For a Studio archive or UTC year folders, leave **Aligned files** unchecked.
  Select the folder containing `archive.json` or the years. To switch between
  prepared sessions, select a parent folder containing up to 16 such archives
  in immediate subfolders. Use different recording IDs.
- Check the authorization box and choose **Index recordings**. Inspect camera
  IDs, intervals and gaps. Open **Playback** and compare a known event across
  cameras before relying on the clock. File creation dates and camera
  relationships cannot establish synchronization.

Direct video import supplies playback. For Top-K, open a prepared archive
from the next steps. To compare measured regions and enable Review, follow
[the saved reference example](local-reference.md). Everything stays muted. No floor plan is required.

## Try two cameras

Install [uv](https://docs.astral.sh/uv/) and Python 3.12. The initial package
install needs an internet connection or populated caches. The pinned FFmpeg
wheel in the commands below supplies the executable. The model is optional.

```sh
uv sync --frozen --python 3.12
uv run --frozen --with imageio-ffmpeg==0.8.2 python -m studio.spec.timecode --sources --out ".local/Two cameras"
uv run --frozen --with imageio-ffmpeg==0.8.2 python -m studio.collection ".local/Two cameras" --aligned --recording together --check
uv run --frozen --with imageio-ffmpeg==0.8.2 python -m studio.collection ".local/Two cameras" --aligned --recording together --out ".local/sessions/01 together"
uv run --frozen --with imageio-ffmpeg==0.8.2 python -m studio.collection ".local/Two cameras/offsets.json" --out ".local/sessions/02 offset"
```

Select `.local/sessions` in the viewer, leaving **Aligned files** unchecked.
The first session has five seconds per view. One file contains 150 frames
and the other has 65 with a changing frame rate. The second session
deliberately offsets one camera by 125 ms to test the clock.

1. In **Archive**, choose **First result**. **Top-K evidence → Play video**
   plays moving video while the changed-area ranks update once per second.
   Choose **Show measured frame** to inspect an outline. A moving timestamp
   or lighting change can also trigger this measurement.
2. Choose session **offset**. In **Camera wall**, pause at exactly 2.000 s.
   Select the Side view outline, or focus it and press Enter. Its file clock
   reads 1.875 s. Frame 19 started at 1.800 s and is still displayed. The
   next frame has not started. Open **View Top-K** for the comparison.
3. Change **Max branches** or **Min score**, then choose **Reset filters**.
   Switch sessions and check that the earlier playhead returns. These actions
   leave the source JSON files unchanged.

For a saved reference with deliberate rank changes and a video gap, run
`uv run --frozen --with imageio-ffmpeg==0.8.2 python -m studio.spec.timecode --out .local/rank-test`.
Open that folder, enter Playback and select Top-K. Clear the score filter
to see both colored shapes. Rank 1 changes camera at 4 s and 6 s. Camera 2
has no video during [7, 8). This test uses the cart color ranker.

## Prepare a collection

Pass a local file, a folder with one synchronized file per camera, a manifest
or a UTC partition tree. Use a new private output directory **outside** the
input folder. Source files are read only. Supported containers are MP4,
M4V, MOV, MKV, WebM and AVI with usable video timestamps. FFmpeg must be
able to decode the first video stream. Each input is normalized to a silent
H.264 MP4 with the same presentation order. Allow space for these copies.

```sh
uv run --frozen --with imageio-ffmpeg==0.8.2 python -m studio.collection "My videos" --aligned --recording trial-1 --check
uv run --frozen --with imageio-ffmpeg==0.8.2 python -m studio.collection "My videos" --aligned --recording trial-1 --out .local/trial-1
```

`--check` reads packet timestamps and prints each camera, start, exclusive
end, dimensions, frame count and preceding gap. Conversion also checks the
decoded proxy timeline. `--analysis motion` is the default. `--analysis none`
creates playback files only. Use Ctrl+C to cancel. Repeat the same command
with `--resume` to verify and reuse completed clips. The interrupted clip
starts over. Changed inputs, corrupted checkpoints or completed outputs
require a new destination. The final `archive.json` appears only on success.

**Offsets and cuts**. Put a small `sources.json` beside your recordings and
pass its path instead of the directory. Omit `--aligned` and `--recording`.
Only the converter can fill in missing durations. Supply `durationMs` if
you want to check them against the files.

```json
{
  "version": 1, "clock": "elapsed", "recording": "trial-2",
  "segments": [
    {"camera": "A", "path": "entry one.mp4", "startMs": 0},
    {"camera": "B", "path": "side.mov", "startMs": 125},
    {"camera": "A", "path": "entry two.mp4", "startMs": 65000}
  ]
}
```

Use `clock: "utc"` with `originUtc` and per-file `startUtc` for UTC sources.
Alternatively point at a tree containing files like
`2026/05/14/A/20260514T094200.000Z_12000ms.mp4`. The converter uses the
first available clip as the partition origin. Segments on one camera
must not overlap. Omitted intervals stay blank. Split long recordings by
session. See the [full contract](../studio/FORMAT.md) for limits.

## Optional CPU detector

For an authorized offline research check, the Intel retail detector can
measure independent boxes at whole seconds. It uses neither embeddings nor
a reference. Inspect the [model description and upstream terms](https://github.com/openvinotoolkit/open_model_zoo/blob/master/models/intel/person-detection-retail-0013/model.yml)
and [third-party notices](../THIRD_PARTY.md) before obtaining any files.
The ViewBraid licence does not grant rights to weights or footage.

Obtain the official FP32 [XML](https://storage.openvinotoolkit.org/repositories/open_model_zoo/2023.0/models_bin/1/person-detection-retail-0013/FP32/person-detection-retail-0013.xml)
and [BIN](https://storage.openvinotoolkit.org/repositories/open_model_zoo/2023.0/models_bin/1/person-detection-retail-0013/FP32/person-detection-retail-0013.bin)
files separately, about 3.3 MB combined. Save as `pd.xml` and `pd.bin`
in a private directory. Reuse an existing verified `MTMC_CACHE` if available.
The command checks the byte counts and SHA-256 in the [pinned inventory](../src/mtmc/manifests/baseline.json)
before compiling with OpenVINO on CPU. There is no automatic download.

```sh
export MTMC_CACHE="$PWD/.local/models"
uv run --frozen --with imageio-ffmpeg==0.8.2 python -m studio.collection "My videos" --aligned --analysis detector --recording boxes --out .local/boxes
```

Open `.local/boxes`. The detector keeps independent outputs at raw score
0.20 or higher. Even synthetic shapes can trigger it. A box is no proof
of presence or identity. **Min score** is a display filter over saved boxes.
It cannot recover outputs discarded by the model cutoff. The separate
[benchmark](chirla-inference.md) uses its own input contract and methods.

## Review, organize and troubleshoot

- **Camera wall** keeps a fixed order. Page through four views at a time
  for generic archives, or choose a group. **Floor plan → Camera graph**
  works without an image. Create groups, assign cameras under **Edit camera**
  and add display-only directed links. Save a plan for reuse by camera ID.
  Topology and travel time never determine a score.
- **Top-K** shows saved alternatives at the current report. A result at
  3 s is in force from 3.000 up to 4.000 s. The clip itself moves at its
  recorded cadence. **Back · steps** visits measured reports in reverse.
  No reverse video is synthesized. A paused measurement can have an
  earlier file presentation timestamp when its frame spans the report.
  No box is extrapolated between samples.
- **No results** can mean a baseline, a missing measurement, a filter or
  a measured empty sample. Check the labelled state and switch to the wall
  for video coverage. A failed decode or timestamp mismatch hides overlays.
  **Review** decisions are available only for saved reference queries.
- **Old viewer**. A standalone file keeps the code it was built with.
  In **Workspace guide**, look for **Continuous playback** and the offline
  build ID. To create another viewer from updated sources, run
  `npm --prefix studio run viewer -- ../.local/new-viewer.html`. For the
  server, run `npm --prefix studio run build` then
  `uv run --frozen python -m studio --empty --port 0` and open the printed URL.
- **Unsupported file or clock**. Retry one short authorized clip, check
  timestamps and choose a supported container. Conversion refuses duplicate
  timestamps, a changed frame count or a broken final frame duration. If
  one frame covers multiple integer sample times, try `--analysis none`.
- Keep each output folder together. `prepare.json` lists local source names
  and offsets. Each clip directory holds its video, measurements, source and
  video hashes, and a checkpoint checksum. Use a private location outside
  version control. Do not publish or attach these files to an issue.

# From two videos to a saved reference

Use synthetic objects or authorized offline research recordings. This example
starts with **two silent MP4 files and no results**. It measures changed areas,
selects a box at one second and ranks measured regions before and after it.
Everything runs locally. No weights, account or dataset are needed.

## Run it from a checkout

Install Git, Node 22 with npm, [uv](https://docs.astral.sh/uv/) and Python 3.12.
The first install uses the network or populated package caches.

```sh
git clone https://github.com/tanhungp/viewbraid.git
cd viewbraid
uv sync --frozen --python 3.12
npm --prefix studio ci --ignore-scripts
npm --prefix studio run viewer
uv run --frozen --with imageio-ffmpeg==0.8.2 python -m studio.spec.timecode --parcels --out ".local/Parcel videos"
uv run --frozen --with imageio-ffmpeg==0.8.2 python -m studio.collection ".local/Parcel videos" --aligned --recording parcels --out .local/parcels
uv run --frozen --with imageio-ffmpeg==0.8.2 python -m studio.reference .local/parcels --camera A --second 3 --name orange
uv run --frozen --with imageio-ffmpeg==0.8.2 python -m studio.reference .local/parcels --camera B --second 3 --name blue
```

Open `.local/ViewBraid-Viewer.html` in a current desktop browser. In **Archive
→ Open folder**, choose `.local/parcels` and leave **Aligned files** off.
On macOS, press Command+Shift+G in the picker to enter the hidden path.
Confirm authorization, index the recording and choose **orange → Review
comparisons**.

- Check report 2. Camera A should lead. Report 3 is the excluded reference.
  At 4 and 5, B should lead. From 6, A should lead again. Switch to **blue**
  for the reverse ordering. These scores measure visual similarity.
- Choose **Playback → Play video**. Ranks update at whole seconds while both
  videos play continuously. Use **Show measured frame** for boxes and
  **Back · steps** for earlier reports. Try a display minimum of `0.8` on
  these parcels. Scores are uncalibrated. Adjust this value for display.
- Compare a candidate with the reference. Save manual decisions through
  **Review log** before reloading. Notes are separate for each query.
  **Measurements only** restores the original independent scores.

## Pick your own measured box

1. [Prepare your recordings](local-recordings.md#prepare-a-collection) with
   `studio.collection`. Use `--aligned` only if files share a start. For cuts,
   a camera offset or UTC, use a manifest. Choose default pixel change or
   the [optional CPU detector](local-recordings.md#optional-cpu-detector).
   Video-only imports contain no boxes.
2. Open this prepared folder. In **Camera wall**, enable **Recorded boxes**,
   pause at a whole second and click a measured outline or focus it and
   press Enter. Verify the source frame and choose **Save reference selection**.
   Keep the downloaded file private.
3. Run the command below with your folder and selection paths. Export any
   notes and reopen the same folder in Studio. The CLI adds one named
   `*.viewbraid-query.json` beside `archive.json`. Choose a fresh name for
   each run. Existing results and measurements stay unchanged.

```sh
uv run --frozen --with imageio-ffmpeg==0.8.2 python -m studio.reference ".local/my session" --selection "/path/to/viewbraid-selection.json" --name sample
```

For a terminal-only selection, run `studio.reference FOLDER --list` with the
same Python command. It prints up to 25 exact camera, second and pixel box
arguments. Supply `--box LEFT TOP RIGHT BOTTOM` if the camera has multiple
boxes at that second. The second counts from the archive origin, even for UTC.
Arbitrary rectangles, interpolated boxes and live sources are unsupported.

## What a result means

The default compares four color histograms from each measured region.
A motion box spans changed pixels and can include background. Clocks, text
or similarly colored objects can score highly. The detector can return false
positives. Its raw score is separate from the comparison score. Each report
has up to five candidates and remains unknown pending manual review. Missing
measurements and missing descriptors supply no evidence of absence.

To supply your own authorized object vectors, use the
[descriptor template and format](../studio/FORMAT.md#6-saved-region-comparisons).
Limit each comparison to 30 minutes from origin, 64 clips, 20,000 boxes,
256 MiB per proxy and 1 GiB of video in total. Up to eight query files can
be open per collection. If integrity checks fail, move the affected query
aside, verify the inputs and regenerate it. Keep the original archive index.

This path uses the engine's regional color features, cosine comparison and
stable ranking. It does not apply learned CHIRLA routes, motion tracks or
confidence thresholds to unrelated scenes. The
[benchmark workflow](chirla-inference.md) requires its own cameras, dense
observations and frame clock. Keep all recordings, vectors and results private.

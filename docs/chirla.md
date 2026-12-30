# Play CHIRLA in ViewBraid Studio

Open recording **025**, **026** or both in a local browser. Each session
has seven fixed camera positions, one elapsed clock, individual end times
and a room diagram. You need the original videos and a source checkout.
You do **not** need annotations, model weights, a detector, a saved query
or the separate developer ZIP. This workflow runs no inference.

For model setup, benchmark inference or a previously prepared result,
use [CHIRLA model setup and benchmark replay](chirla-inference.md).

## 1. Install from a fresh checkout

Use a POSIX shell, [Git](https://git-scm.com/), [uv](https://docs.astral.sh/uv/getting-started/installation/),
Python 3.12, [Node 22 with npm](https://nodejs.org/en/download) and a current
desktop browser with H.264 MP4 support. Start in a private local directory.
The commands below install the locked project dependencies. The first
`uv run --with` also installs the optional FFmpeg wrapper and its platform
binary. Package installation can require internet access.

```sh
umask 077
git clone https://github.com/tanhungp/viewbraid.git
cd viewbraid
node --version
npm --version
uv --version
uv sync --frozen --python 3.12
npm --prefix studio ci --ignore-scripts
uv run --frozen --with imageio-ffmpeg==0.8.2 python -m studio.chirla --help
```

Run all subsequent commands from this same directory and shell. To try
the interface before obtaining data, run `npm --prefix studio run portable`
and open `.local/ViewBraid.html`. That separate demo shows generated parcel carts.

## 2. Obtain only the recordings you are authorized to use

Read the authors’ [usage conditions and access requirements](https://huggingface.co/datasets/bdager/CHIRLA)
and the [project data notes](../data/README.md). Obtain access independently
through the authors’ [CHIRLA release](https://doi.org/10.57760/sciencedb.20543)
or their dataset card. Follow the provider’s sign-in and acceptance steps
where required. Use the original V2 AVI files under `videos/seq_025/` or
`videos/seq_026/`, cameras 1 through 7 for each selected session.
The [author inventory](https://github.com/bdager/CHIRLA/blob/ae4534fed8ac28cd7068d66f10e53aa4c672e8e5/data/CHIRLA_urls.txt)
identifies the release filenames. Studio never fetches the recordings.

| Selection | Required AVIs | Exact input bytes | Approx. extra MP4 space | Last camera end |
| --- | ---: | ---: | ---: | ---: |
| `025` | 7 | 875,791,008 | 0.58 GB | 269.800 s |
| `026` | 7 | 892,008,998 | 0.61 GB | 258.500 s |
| `both` | 14 | 1,767,800,006 | 1.19 GB | Two separate timelines |

Allow at least 4 GB for both sets of video and temporary files, plus the
development environment. Output sizes vary with the encoder.

Set `MTMC_CACHE` to the **parent of `videos`**. If you already have an
authorized local dataset, set the variable to that directory directly.
Otherwise, create a private cache as follows and place the files there.

```sh
export MTMC_CACHE="$PWD/.local/cache"
mkdir -p "$MTMC_CACHE"
```

```text
$MTMC_CACHE/
  videos/
    seq_025/
      camera_1_<original suffix>.avi
      … through camera_7_<original suffix>.avi
    seq_026/
      camera_1_<original suffix>.avi
      … through camera_7_<original suffix>.avi
```

Keep the original suffix. The existing flat benchmark cache also works
(`025_1.avi` through `025_7.avi` and `026_1.avi` through `026_7.avi`).
The flat file takes precedence if present. Keep only one original per
camera and session. No renaming or copying is necessary for either layout.

## 3. Check and build

Use the same selection twice. For one session, replace `both` with `025`
or `026` in the two commands and in the output folder name.

```sh
uv run --frozen --with imageio-ffmpeg==0.8.2 python -m studio.chirla --check both
uv run --frozen --with imageio-ffmpeg==0.8.2 python -m studio.chirla --playback both
```

The check builds the browser shell in memory, checks FFmpeg for MPEG-4
decoding and libx264 encoding, and verifies file sizes and SHA-256 against
the [pinned manifest](../src/mtmc/manifests/baseline.json). Expect
`7 AVIs verified` for each session. The pins are reproducibility checks.
They do not authenticate a publisher or grant usage rights.

Playback rechecks every input before conversion. Allow several minutes.
The exporter writes a silent H.264 file per view, removes source metadata
and checks each frame count against the [historical audit](../benchmarks/results/coverage.json).
The second session is in `session-026/` when both are present.

## 4. Open the camera wall

Open **`.local/chirla-both/ViewBraid-local.html`** directly in the
browser. On macOS you can run the following from the repository root.

```sh
open -a "Google Chrome" .local/chirla-both/ViewBraid-local.html
```

Keep the HTML beside its MP4s. Reopen that same file on later visits.
No server, sign-in or network connection is needed for playback.

- Expect **Archived playback**, seven tiles and **Playback only**.
  Press Space outside a control to play or pause. Use the arrows to step
  a second, or Shift + arrow to step 100 ms. **Jump to time** accepts
  elapsed seconds. Use **Session** to switch between included recordings.
- In **025**, jump to `268`. All seven cameras still have video. At
  `269.799` only one remains. In **026**, all seven have video at `257`
  and two remain at `258.499`. **Camera ended** clears a finished view.
  **Archive** lists each duration and frame count.
- The benchmark uses the first source frame as zero and a nominal 30 fps.
  The shared clock does not prove physical synchronization. Browser seeks
  and real-time decoding are best effort. Use **Camera layout** to narrow
  the view by room. Doorways come from Figure 1 of the paper. Aggregate
  co-visibility counts are separate from geometry and prove no identity.
- **Review** explains the missing results. **Top-K evidence** is disabled.
  No recorded frame is a tracking claim. A separate [saved-result
  workflow](studio.md#review-an-existing-025-result) exists for previously
  authorized research outputs. The [study replication guide](replicate-study.md)
  covers different inputs and much heavier processing.

## Troubleshooting

| Symptom | Recovery |
| --- | --- |
| Missing, ambiguous or mismatched AVI | Check `echo "$MTMC_CACHE"` in this shell. Match the recording and camera numbers. Remove duplicate paths from the selection. Use complete original files from the approved source. LFS pointers, HTML responses, different releases and re-encodes fail validation. Never bypass the pins. |
| Node or viewer build error | Check Node 22 and rerun `npm --prefix studio ci --ignore-scripts` from the root. Install for the current CPU and OS. Keep optional esbuild platform packages enabled. |
| FFmpeg or codec missing | Use the full `uv run --with` command above. On unsupported platforms set `IMAGEIO_FFMPEG_EXE` to a compatible local executable with MPEG-4 decoding and libx264 encoding. Run the check again. |
| Existing or interrupted export | Existing directories are protected. Reopen a completed viewer, or run `--playback both --out .local/chirla-retry` with a new folder. If only HTML generation failed after all videos finished, run `node studio/replay.mjs .local/chirla-both` once. |
| Blank video or file access blocked | Keep all files together. Try a current desktop H.264 browser. Run `npm --prefix studio run viewer`, open `.local/ViewBraid-Viewer.html` and use **Open folder** on the prepared archive. Folder import keeps the video timeline but omits the embedded aggregate audit. |
| Playback stutters | Try one camera group, pause and seek, or lower playback speed. Seven simultaneous decoders can exceed device capacity. |

For a local browser regression with matching Playwright browsers installed,
run `VIEWBRAID_REPLAY="$PWD/.local/chirla-both" npm --prefix studio run e2e`.
Keep screenshots, traces and video capture disabled for research materials.

## Attribution and privacy

CHIRLA by Bessie Domínguez-Dager, Felix Escalona, Francisco Gómez-Donoso
and Miguel Cazorla, University of Alicante. See the [paper](https://doi.org/10.1038/s41597-025-06425-3),
[dataset](https://doi.org/10.57760/sciencedb.20543) and
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Adaptations
include silent transcoding, elapsed indexing, schematic room grouping
and display of aggregate coverage. No endorsement is implied. Respect
the authors’ terms, consent, privacy and applicable law. Use only for
authorized research. Keep the cache, viewer, clips, screenshots and any
individual results private and out of Git. ViewBraid’s [Apache 2.0 licence](../LICENSE)
covers its original software. [Separate rights](../THIRD_PARTY.md) apply
to the recordings, fitted parameters and model files.

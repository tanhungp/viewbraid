# Studio developer kit · December 2026

Private research preview. Start with [README.md](README.md). The developer
kit can be used without the original research repository or a data download.

## What changed

- The full checkout adds `studio.reference` for comparing an existing
  measured region across an authorized local session. The browser kit can
  open the resulting archive and save a selection for the CLI. The
  [walkthrough](https://github.com/tanhungp/viewbraid/blob/main/docs/local-reference.md)
  uses two generated parcel clips without weights.
- **Top-K evidence** now plays video at the source cadence. Rankings
  update independently on the shared clock. Backward playback explicitly
  steps through reports. The guide identifies standalone builds so old
  HTML copies can be distinguished from updated ones.
- Open aligned MP4s directly or use the full checkout's **studio.collection**
  command for silent conversion and optional pixel changes or CPU detector
  measurements. Switch between independently prepared sessions. The camera
  graph works without a map. Imported video never supplies region-editor
  stills.

- Original software is available under Apache 2.0. The kit and the
  single-file HTML builds include the licence and notices.
- The full source checkout can verify and play CHIRLA 025, 026 or both
  without prepared results. The video converter requires original AVIs
  obtained independently from the authors. The browser kit excludes them.
- The empty viewer opens local files without a server. The runnable example
  converts the generated UTC depot to a valid elapsed-time archive, including
  its measured boxes and an existing ranking. The bundled demo remains a
  separate, immediately playable file.
- One source clock serves playback, comparison and review. Leaving Review
  through the header opens the selected report. Use the reference's play
  button to return to its exact frame.
- Display controls show hidden counts and keep original ranks. Arrows can
  skip empty reports without removing timeline entries. Show all restores
  camera visibility, five branches, all scores and normal navigation.
  Loading review frames keeps the report strip in place.
- Cancelling a file import discards late reads. A late decoder gets bounded
  retries. An early file end clears the image. Invalid room geometry can
  be corrected without making a duplicate. Broken plan backgrounds fail
  before replacing the current map.
- The archive reader preserves an unknown source origin through an index
  round trip. Saved rankings may now declare their pixel dimensions and
  30 fps clock. Legacy result defaults remain supported.

## Known limits

- Four cameras per page in the general wall. The demo is 24 seconds and
  has six H.264 files, four views and 72 precomputed cart queries. The
  example folder includes one query. Imported clips do not create queries.
  To switch between CHIRLA recordings, build both sessions together in
  the full checkout. Top-K needs saved reference results or measured local analysis.
  No participant media or results ship.
- The wall uses a shared playback clock. A snippet moves separately. Compare
  uses one offset from two different timestamps. There are no free-running
  per-tile transports. Decoding and seeking depend on the browser. The UI
  cannot verify real camera synchronization. If a file fails, check its
  duration, codec, dimensions and source origin before reviewing results.
- The demo ranks paint colors. A different cart can score highly. Even
  the separate research engine can return long incorrect sequences. An
  abstention, absent measurement, filter exclusion and video gap have
  different meanings. No report establishes identity or physical absence.
- The graph is a schematic. Corresponding regions are editable only on
  generated backgrounds. A connection, estimated time, or shared room
  provides no proof of overlap or identity.
- There is no cloud service, unattended recording, live feed connection,
  automatic identity decision or arbitrary target search. This is a
  single-user workspace. Export decisions and non-demo plans before leaving.
  Automated accessibility and keyboard checks do not replace a manual
  assessment with assistive technologies.

## Data and component notices

Copyright 2026 Pham Tan Hung. The original software is licensed under
the Apache License, Version 2.0. See `LICENSE`, `NOTICE` and `THIRD_PARTY.md`
in the root of the source checkout or extracted kit. The code grant
excludes branding, media, data and fitted artifacts. Review permissions
for the mark and generated clips before sharing this kit. Use only
synthetic or explicitly consented research media. Keep private footage,
individual results, embeddings and credentials outside releases.

The optional historical layout references CHIRLA by Bessie Dominguez-Dager,
Felix Escalona, Francisco Gomez-Donoso and Miguel Cazorla, University of
Alicante. See the [paper](https://doi.org/10.1038/s41597-025-06425-3),
[dataset release](https://doi.org/10.57760/sciencedb.20543) and
[usage conditions](https://huggingface.co/datasets/bdager/CHIRLA).
The release lists [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Consent, privacy and research-use obligations still apply. No endorsement
is implied.

The browser UI uses platform HTML, SVG and video APIs. The kit contains
dependency metadata, without installed packages, browser engines, codecs
or FFmpeg binaries. The lockfile lists 36 development entries including
optional platform variants.

| Installed for development | Licence in the lockfile |
| --- | --- |
| TypeScript 5.9.3, Playwright and its test runner 1.60.0 | Apache-2.0 |
| esbuild 0.25.12, Prettier 3.10.2, Node types 22.15.30, optional esbuild platforms, fsevents, undici-types | MIT |
| axe-core 4.10.3 | MPL-2.0 |

The full checkout uses NumPy, SciPy, scikit-learn and threadpoolctl (BSD
family), Pillow (MIT-CMU) and OpenVINO (Apache-2.0). The optional
imageio-ffmpeg wrapper is BSD-2-Clause. The tested Mac FFmpeg 9.0 build
reported GPL-2.0-or-later. Review the actual wheel, bundled libraries,
codecs and applicable patent terms separately before redistributing
binaries. These metadata checks do not establish legal clearance or assess security vulnerabilities.

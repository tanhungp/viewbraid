# Product decision · review the evidence before following a branch

Start with one reference, one shared clock and a short list of measured
alternatives. Let a reviewer compare clips, record a decision and return
to an earlier branch. The [operating guide](studio.md) covers the
working controls and formats.

## What the existing project can establish

Studio reads existing reports. It leaves the scoring code, model weights
and frozen benchmark evidence unchanged.

| Entry point | What it does | Boundary in the product |
| --- | --- | --- |
| `mtmc inputs` and `mtmc benchmark` | Inspect research input requirements and run the original comparison | Setup and evaluation stay in the CLI |
| `mtmc handoff` | Rank likely destination cameras conditional on an already known departure | A destination prior cannot establish a sighting. It stays out of the candidate graph |
| `mtmc search` and `SearchSession` | Use an exact one-based source frame and box with measured observations from an indexed, synchronized CHIRLA recording | Read the native report file. The browser does not execute a person model or accept arbitrary footage for inference |
| `benchmarks.loop` | Evaluate synthetic handoff diagnostics and previously seen recorded stress panels | Keep the reserved scenes closed. The cart demo is a functional exercise without benchmark claims |

The [locked comparison](results.md) covers 5,553 labelled seconds. The
preselected Intel listwise ranker reached 56.222% top-one versus 58.887%
for the gallery. The secondary association model on RT-DETRv2 report
measurements reached 84.909% versus 77.778% for its own gallery. A
broader stress panel exposed a continuous 281-second wrong-person run.
These results cannot establish reliability outside the benchmark.

The [review study](review-study.md) gives a sharper product warning.
In the previously seen RT 025/026 simulation, automatic first-choice
confirmation changed top-one from 84.747% to 62.757%. An ideal reviewer
reached 88.207%. Actual reviewers can err. Studio therefore offers
**Unresolved**, allows undo and keeps notes independent of the scores.
It never feeds a displayed choice back to the engine.

In the [synthetic development controls](benchmark-loop.md), fixed versus
rolling positions produced 9 versus 6 accepted returns among 419 events in
scene 070, and 4 versus 3 among 100 in 073. These geometry-only controls
are diagnostic. A drawn path supplies context, never evidence of identity.

## Product patterns and the trade-offs

| Decision | Evidence and reasoning |
| --- | --- |
| One plan for setup and navigation | Generic camera settings and editable coverage sectors make physical layout legible. Studio reuses the same SVG for navigation and editing, with draggable direction, reach and width plus numeric inputs. The diagram has no calibration or occlusion model. [AXIS Site Designer](https://help.axis.com/en-us/axis-site-designer) and [AXIS Camera Station Pro](https://help.axis.com/en-us/axis-camera-station-pro). |
| Separate organizational groups from directed links | A partition is useful for limiting the visible cameras. It cannot describe a one-way connection from one area into another. Store group membership once and connect camera IDs explicitly. Within-group and cross-group labels are derived from those endpoints. A user filter neither creates unseen candidates nor promotes the next score. |
| Separate synchronized playback from relative comparison | XProtect combines timeline navigation with independent playback and a way back to a shared moment. Studio puts aligned coverage lanes under the grid. Compare lets the operator move two clips by the same offset around different source times. Opening Playback returns to the actual recording clock. [Main timeline](https://doc.milestonesys.com/xprotect/xprotect-smart-client/2026r2/en/the-main-timeline) and [independent playback](https://doc.milestonesys.com/xprotect/xprotect-smart-client/2026r2u1/en/view-recorded-video-independently-of-the-main-timeline). |
| Index explicit intervals in UTC | Frigate partitions recordings in UTC. MediaMTX exposes replay spans with start and duration. ViewBraid supports sortable partition names plus an authoritative manifest. A gap removes the old image immediately. Elapsed-only benchmarks retain their own clock. [Frigate recording](https://docs.frigate.video/configuration/record/) and [MediaMTX playback](https://mediamtx.org/docs/features/playback). |
| Triage without endorsing a candidate | Frigate couples previews, filtering and reviewed status. In a ranking task, looking at a frame does not imply a decision. Keep state changes explicit and attach the note to a report and original rank. A suggested review is only a shortcut. [Frigate review](https://docs.frigate.video/usage/review/) and [CVAT manual review](https://docs.cvat.ai/docs/qa-analytics/manual-qa/). |
| Make shortcuts optional | Numeric controls provide a single-pointer alternative to dragging. Camera selection, playback, comparison and review are keyboard operable. The phone layout stacks the graph and shows eight report ticks at a time. Automated scans and reflow checks complement a future assistive-technology review. [WCAG 2.2 dragging movements](https://www.w3.org/WAI/WCAG22/Understanding/dragging-movements). |

## Interpret the graph

The graph shows one measured reference and at most K visible candidates
at one report time. It is intentionally shallow. With five choices per
second, expanding every possible continuation over several minutes would
suggest unsupported trajectories. A history link is available when an
independent synthetic query exists for the chosen box. A new query never
inherits its predecessor's decisions. In imported results the available
choices come entirely from that file.

* The engine's first result may have been returned or withheld. A rank
  score orders a measurement within one method. Where supplied, a
  separate forecast describes first-box correctness, another eligible
  proposal, or lack of an eligible proposal under the benchmark rule.
* K defaults to three in the synthetic demo. A saved 025 review starts
  at five, the native report limit. Its association method opens at a
  reversible 0.10 display minimum. No calibration or accuracy gain is implied. The optional minimum is in each method's
  own units.
  Even a high visible score can coexist with an abstention. Missing
  candidate boxes, absent video, unmeasured instants and hidden results
  each have different meanings.
* Changing the camera scope only filters available results. For example,
  hiding a returned rank one preserves the original label and rank of
  every visible alternative. A group-specific rerun would require a new
  measured query and its own validation.
* Two playback views answer different questions. The camera wall holds
  camera slots fixed and shows video on the shared clock. Top-K presents
  a fresh set of saved frames at each report boundary. Each rank has its
  own card even when several came from one camera. The measurement time
  remains visible beside the running clock. Motion between two reports
  cannot be reconstructed from the two boxes. Short clips hide overlays
  away from the original measured frame. A reference shortcut exists only
  at the source frame of an independently saved query. The second archive,
  026, has video only.
* During playback the wall clock drives all active decoders, with a
  120 ms correction threshold. The renderer suppresses an image more
  than 240 ms out of step. These thresholds are implementation choices,
  never a guaranteed precision. Seeking behavior and codec availability
  depend on the browser. Playback tests compare both the seek time and the
  [presented video frame](https://developer.mozilla.org/en-US/docs/Web/API/HTMLVideoElement/requestVideoFrameCallback)
  at selected report times in Chromium. [Media time](https://developer.mozilla.org/en-US/docs/Web/API/HTMLMediaElement/currentTime)
  and [video codec guidance](https://developer.mozilla.org/en-US/docs/Web/Media/Guides/Formats/Video_codecs).

## Libraries and deployment

The served app uses TypeScript compiled to browser modules, native video,
HTML controls and SVG. There is no third-party JavaScript runtime,
remote tile source, cloud account, analytics or server upload endpoint.
That fits a four-view demo with a five-branch graph. Larger editors might
benefit from generic node layout or a canvas scene graph, at the cost of
another rendering model and more work for focus and semantic controls.
[React Flow](https://reactflow.dev/remove-attribution) is MIT-licensed
and documents its attribution and Pro options.
[Konva](https://github.com/konvajs/konva/blob/master/LICENSE) is also MIT.
Neither ships here.

[MediaMTX](https://github.com/bluenviron/mediamtx/blob/main/LICENSE) is an
MIT-licensed option for a separate media service with
[recording support](https://mediamtx.org/docs/features/record). A persistent
listener, retention policies and production credentials would extend this
trial well beyond local review. The current adapter accepts generated
sources only and exits after a finite recording. Measurement extraction
happens after recording. Live inference remains unavailable.

The optional generator uses the BSD-2-Clause
[imageio-ffmpeg wrapper](https://github.com/imageio/imageio-ffmpeg/blob/main/LICENSE).
The FFmpeg binary has separate terms. The tested build enables GPL and
libx264. The standalone HTML carries the resulting synthetic MP4 files,
without a copy of that binary. Review [FFmpeg licensing](https://github.com/FFmpeg/FFmpeg/blob/master/LICENSE.md)
before changing distribution. The offline packager uses
[esbuild](https://github.com/evanw/esbuild) as a development tool. Tests
use Playwright and axe-core. This research checkout retains its
[existing restrictions](../CONTRIBUTING.md) and
[data terms](../data/README.md). Keep all research inputs and individual results private.

## How to judge the next iteration

A reviewer trial on the generated depot could measure time to inspect a
change, mistaken accepts, explicit abstentions, skipped seconds, missed
alternatives outside K and ability to distinguish a recording gap from an
empty sample. Compare K and display minima at the same number of reviewed
reports. The current automated tests establish software behavior. They do
not establish reduced human workload or improved identification accuracy.

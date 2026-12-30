# Archive and result contracts

A folder is the integration boundary. No server API is required. First run
the generated example from [the starter guide](README.md) to get playable
files. The three JSON blocks here are a **format illustration** for a
two-second generated clip. The contract tests parse them together. They
supply no media or model predictions.

## 1. Recording index

Save `archive.json` at the root. Each segment names one camera, one file,
a start relative to source frame 1 and an explicit positive integer duration.
Omit the two sidecar keys until those files exist.

```json
{
  "version": 1,
  "recording": "cart-test",
  "clock": "elapsed",
  "segments": [
    {"camera": "A", "path": "clips/a.mp4", "startMs": 0, "durationMs": 2000}
  ],
  "measurements": "measurements.json",
  "search": "search.json"
}
```

| Rule | Meaning |
| --- | --- |
| Elapsed | Use `clock: "elapsed"`, omit `originUtc` and supply integer `startMs`. Segments must fit in one day. |
| UTC | Set `clock` to `"utc"` or omit it. Set `originUtc` to source frame 1 and use `startUtc` for every clip, such as `2026-05-14T09:42:00.000Z`. Whole seconds also work. |
| Interval | Start inclusive, end exclusive. Adjacent files may touch. Two files from one camera cannot overlap. Distinct cameras may end at different times. |
| IDs | Start with an ASCII letter or digit. Up to 48 characters, with underscores and hyphens also allowed. Preserve leading zeroes with strings. Camera and recording IDs must agree across files. |
| Paths | Relative to the chosen folder. Use simple ASCII names, forward slashes and distinct files. URLs, absolute paths and parent paths are rejected. |
| Media | H.264 MP4 is tested. M4V and WebM depend on the browser. The decoder checks duration within 100 ms on load. Use constant-rate 30 fps for native search reports. The separate local measurement adapter accepts variable presentation intervals. |
| Limits | 128 archive cameras, 50,000 clips, 16 MiB per JSON input by default. These are parser limits. Test actual throughput on your hardware. |

An optional `credit` string of up to 500 characters and a positive integer
`frameCount` per segment survive **Save index**. This export retains local analysis file paths and alignment
when present. It omits media bytes, native search and version 1 box
references, decisions and plans. Keep the originals.

Without a manifest the browser indexes UTC files such as
`2026/05/14/A/20260514T094200.000Z_2000ms.mp4`. A suffix of `2s` is also
valid. A partition date is the UTC start date, even across midnight. A
partition name used in a manifest must match its row. The earliest available
file may begin after source frame 1. Saving and reopening a partition index
preserves that unknown origin. Supply frame 1 explicitly when attaching results.

## 2. Optional measured boxes

`measurements.json` is sparse. Use a single sample per camera and whole
source second. Each sample must fall within its camera's recorded coverage.
An empty list means the frame was sampled and yielded no boxes. An omitted
sample is unmeasured. A gap means no recording covers that instant.

```json
{
  "version": 1,
  "recording": "cart-test",
  "method": "fixture",
  "resolution": [768, 432],
  "samples": [
    {"camera": "A", "second": 0, "boxes": [[20, 30, 120, 95]]},
    {"camera": "A", "second": 1, "boxes": []}
  ]
}
```

Use up to 50,000 samples and 64 boxes per sample. Rectangles are integer
`[left, top, right, bottom]` pixels, with positive width and height inside
`[width, height]`. There is no interpolation. The browser withholds boxes
when decoded dimensions disagree. A measurement file alone creates no ranking.

## 3. Optional saved ranking

`search.json` uses the native saved-result shape. The adapter reads every
method listed in `cutoffs`. Keep the method names and original order of
suggestions. One reference defines one query.

```json
{
  "recording": "cart-test",
  "cameras": ["A"],
  "fps": 30,
  "resolution": [768, 432],
  "mode": "retrospective",
  "policy": "synthetic",
  "cutoffs": {"fixture": 0.98},
  "seed": {"camera": "A", "second": 0, "frame": 1, "xyxy": [20, 30, 120, 95]},
  "ticks": [
    {"second": 0, "frame": 1, "seed": true},
    {"second": 1, "frame": 31, "fixture": {"state": "unknown", "suggestions": []}}
  ]
}
```

- Reports are contiguous from second 0. Report `t` is frame `1 + 30t`.
  A reference may be off the report grid. Its exact source time is
  `(frame - 1) / 30` seconds and the nearest report is excluded.
- The only supported report clock is 30 fps. Specify `resolution` for
  custom media. Older results without it use 1080 × 720, or 768 × 432 for
  the single `cart_rgb` method.
- `returned` requires a first suggestion. `unknown` may still contain
  alternatives. Each suggestion has `camera`, `xyxy` and a finite `score`.
  Array position defines original rank. `before_selection` covers earlier
  ticks in `prefix_replay`. It and `reviewed` are excluded with empty lists.
- Optional three-way `decision` forecasts contain `first_correct`,
  `other_eligible` and `no_eligible` summing to one. Keep these separate from
  rank scores. Do not fabricate a forecast or convert scores to probabilities.
- Up to 64 query cameras, 16 methods, 86,400 reports and five suggestions
  per method per second. At least one recording interval and matching camera
  must overlap the query. Results may extend outside the selected excerpt.
  **Load results** alone permits inspection without video.

## 4. Local annotations and scene plans

**Review log** writes `version: 1`, a SHA-256 `query` key for the normalized
result and a `decisions` array. Each entry includes a report second, action
(`keep`, `reject` or `unresolved`), note of at most 500 characters and an
original rank for keep or reject. Restore rejects another result's key.
Keep the engine output immutable and save annotations separately.

**Export plan** writes version 1 groups, cameras, rooms, directed links
and an optional embedded background. Diagram coordinates use a 1000 × 640
grid. Each link has `from`, `to`, `seconds` (null or 0–86400), optional
`coverage` (unknown, overlap or gap) and optional paired generated-scene
regions. Each region uses `[x, y, width, height]` in 768 × 432 pixels.
Reverse links share coverage and swapped regions but have independent time
estimates. Plans and time estimates never change the ranking.

## 5. Independent local analysis

See [the two-camera example](https://github.com/tanhungp/viewbraid/blob/main/docs/local-recordings.md#try-two-cameras)
for an executable fixture. This optional adapter is separate from the native
search and unscored boxes above. The converter accepts source manifests
without durations, measures them from each file and writes explicit durations
in the output. Its source clock is limited to one day. One input clip can
have at most 1,000,000 frames.

- The version 1 index adds `alignment` (`single`, `aligned`, `manifest` or
  `partition`) and optionally `analysis`. That object has `version: 1`,
  `method` (`luma-change` or `person-detection-retail-0013`) and `files`,
  one distinct relative JSON path per segment, in segment order.
- Each JSON file repeats `version`, `method`, `recording`, `camera`, proxy
  `path`, `frameCount` and `durationMs`. `offsetMs` is the start minus
  the archive origin. `resolution` is the displayed proxy [width, height].
  Local preparation also records source and proxy SHA-256 values to verify
  completed clips on resume. The browser checks schema, dimensions and
  timing. The optional comparison reader below also checks media hashes.
- Each `samples` row records a whole source `second`, one-based `frame`
  within the file, integer file-relative `ptsUs` and `boxes`. Each box
  contains `xyxy` in pixels and a finite `score` from 0 to 1. At a report
  time the converter takes the latest frame whose presentation timestamp
  is at or before that instant. A timestamp mismatch hides the box. A
  missing row, an empty box list and a `baseline: true` row are distinct.
- `luma-change` compares successive 192 × 108 grayscale samples from one
  clip. Its score is the fraction of pixels changing by at least 24 levels
  on a 0–255 scale. A single extent spans all changed pixels, including
  background and overlays. Each clip starts a new baseline. The detector
  instead measures independent boxes on 544 × 320 inputs. Raw cutoff 0.20.
- Studio orders these unseeded measurements by decreasing score at each
  second. Ties keep segment and box order. It never applies this sort to a
  saved search. At most five cards are visible. The file reader accepts
  up to 100,000 samples, 256 boxes per sample, 16 MiB per JSON file and
  64 MiB total measurement JSON per session.

## 6. Saved region comparisons

The [walkthrough](https://github.com/tanhungp/viewbraid/blob/main/docs/local-reference.md)
uses the full repository CLI. Open a completed `studio.collection` archive
with original `archive.json`, silent proxies, observations and checkpoints.
A file named `NAME.viewbraid-query.json` in its root adds a saved comparison.
Move query files aside to inspect raw inputs if a check fails.

- The browser selection contains `version: 1`, `recording`, `camera`,
  `second`, `xyxy`, `frame`, `ptsUs` and `videoSha256`. Seconds refer to the
  recording origin. File ordinals and presentation times refer to the
  selected segment. Only a measured, unambiguous rectangle can be selected.
- Query fields include `version: 1`, `name`, `recording`, `inputs`, `method`,
  `seed` and `ticks`. The input fingerprint is SHA-256 over concatenated
  lowercase ASCII SHA-256 hex strings. Hash `archive.json` first, then each
  observations file followed by its video, in segment order. Checksums
  detect mismatches. They do not authenticate who produced a result.
- One tick per whole second covers the archive. The reference tick contains
  `second` and `seed: true`. Every other tick records `second`,
  `state: "unknown"`, `compared` and up to five `suggestions`. Seed and
  suggestion coordinates must match existing observations. A suggestion
  adds a finite cosine `score`. Ties follow segment and box order.
  Measurement scores, manual rulings and similarity scores remain separate.
- `color_cosine` uses the four-stripe histogram from `mtmc.vision` on
  an RGB crop from a 544 × 320 decode. `object_cosine` compares supplied
  object descriptors. Both use `mtmc.appearance.dot` and `mtmc.scoring.top`.
  There is no cross-frame assignment or calibrated return threshold.
- A session supports 8 queries, 64 clips, 1,800 seconds from origin and
  20,000 boxes. Each video is limited to 256 MiB, the collection to 1 GiB
  of video and each saved query to 4 MiB. Studio verifies the inputs on open.

### Supply object descriptors

From the source checkout, request a private input file for the exact
measurements. Keep it outside the viewer folder.

```sh
uv run --frozen --with imageio-ffmpeg==0.8.2 python -m studio.reference .local/parcels --template .local/example.viewbraid-features.json
```

Fill only `regions[i].vector` with an array of 2–1,024 finite numbers in a
common feature space. Use one dimension count throughout. Keep order, IDs,
timestamps and boxes unchanged. Leave unavailable descriptors as `null`.
The reference needs a nonzero vector. The CLI normalizes each vector and
compares it independently with the reference, including negative similarities.
Use an input JSON of at most 16 MiB. Missing vectors produce no alternatives.
Run the following after filling the file with your authorized features.

```sh
uv run --frozen --with imageio-ffmpeg==0.8.2 python -m studio.reference .local/parcels --camera A --second 3 --features .local/example.viewbraid-features.json --name supplied
```

The query file excludes vectors. It still contains sensitive local evidence.
Use private storage and follow the terms of any third-party models or data.

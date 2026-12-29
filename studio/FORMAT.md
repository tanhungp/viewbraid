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
| Media | H.264 MP4 is tested. M4V and WebM depend on the browser. The decoder checks duration within 100 ms on load. Use constant-rate 30 fps files with matching dimensions for ranked review. |
| Limits | 128 archive cameras, 50,000 clips, 16 MiB per JSON input by default. These are parser limits. Test actual throughput on your hardware. |

An optional `credit` string of up to 500 characters and a positive integer
`frameCount` per segment survive **Save index**. This export omits files,
result references, decisions and plans. Keep the originals.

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

# ViewBraid Studio

A local review workspace for generated footage and explicitly consented
benchmarks. The [design review](studio-design.md) explains why the operator
sees ranked evidence, uncertainty and missing coverage separately.

## Choose a starting point

- **[Open authorized local recordings](local-recordings.md)** for direct
  playback, UTC and elapsed imports, variable-rate clips, saved pixel changes
  and optional single-frame detector measurements.
- **[Create a reference from measured boxes](local-reference.md)** to rank
  local regions, inspect the original file times and review alternatives.
- **[Watch CHIRLA 025 or 026](chirla.md)** from seven original AVIs per
  session. The playback-only path requires no saved query.
- [Quick start and private kit](../studio/README.md) for a ready-to-open
  generated demo, an empty viewer, or a full checkout.
- [Archive contract](../studio/FORMAT.md) for UTC and elapsed clocks, saved
  results, measured boxes and project plans. The JSON examples are tested.
- [Source map and release steps](../studio/DEVELOPMENT.md) for extending
  the UI, running tests and preparing a private kit.
- [Release notes and limitations](../studio/RELEASE.md) for rights,
  dependency licences and supported workflows.

The remaining instructions cover a source checkout. No private
recordings are needed to develop Studio. The historical replay profile
is optional and never included as media in the generated kit.

## A two-minute walkthrough

1. **Playback** starts with four parcel carts, paused at the orange reference.
   Select a pin or a camera group. Use Space to play, arrows to step a second,
   Shift+arrows for 100 ms. Click outside a control for keyboard shortcuts.
   Scrub the lanes, zoom, or select the date to enter a UTC time. After a
   fractional pause, the crosshair by the clock returns to the start of the
   current source second. **Recorded boxes** shows stored samples at those instants.
   Choose a dashed cart box by click or keyboard to open the saved query
   for that exact generated frame. Empty samples and gaps have no shortcut.
2. **Review branches** opens second 10 from the initial reference. Start
   with three of four candidates. Raise the display minimum to `0.98` to
   keep just one. A group filter can hide rank one. Inspect the original
   rank and state before deciding. **Compare** scrubs up to two seconds
   on either side of *each* measurement. **Playback** returns to a common
   clock across cameras. Highlighted boxes do not follow motion between
   sample times.
3. Inspect second 7 for an unknown with no proposals and second 16 for an
   abstention with alternatives. Open Playback there to see the independent
   Packing gap. **Next change** jumps to a change of leading camera or engine
   state. **Next open** finds an undecided report with visible candidates.
   Neither marks skipped seconds. **Explore as reference** follows an
   independently measured synthetic query when available. Return via history.
4. Leave one decision per report and an optional note. Keep and Reject
   require compatible reference and candidate frames. Unresolved remains
   available when evidence is missing. **Review log** exports decisions
   for the current query and method, bound by a SHA-256 digest of its
   normalized result. A saved decision is a local annotation. There is no
   feedback to training, automatic confirmation or rescoring. Draft text
   is excluded until a decision is saved.
5. **Floor plan** lets you start blank, add rooms or fit a PNG/JPEG under
   8 MiB. Add groups, assign cameras and connect cameras within or across
   groups. A link has one direction and an optional time estimate. Add the
   reverse explicitly if needed. Drag a pin, aim the center handle, or
   change the field with either outer handle. Numeric inputs provide the
   same controls. Export the whole plan as JSON. The diagram uses a
   1,000 × 640 grid with angles clockwise from the right. Walls do not
   occlude the schematic sectors.
6. In **Archive**, filter by UTC day or camera and open a file. Import
   another folder, reuse the plan by camera ID, or open a native search
   JSON alone. The latter shows elapsed reports and marks media unavailable.
   Use the method selector for multi-method results. An engine-requested
   review appears on the requesting method.

### Camera graph and corresponding scene regions

Open **Floor plan → Camera graph** in the parcel demo or an empty
workspace. The group columns include every camera, even when the plan is
blank. Choose the source, then its destination. Choosing an existing arrow
opens its editor. Press Escape to clear the starting camera. **Map editor**
switches back to the same plan.

Choose **Unknown**, **Overlap** or **Gap** for the two views. A travel
estimate is optional and specific to the arrow. A blank value retains
unknown timing, while a zero-second estimate leaves the overlap setting
unchanged. Add a reverse link separately. If both directions exist, updates
to the view relationship and region pair apply to both. The other time
estimate stays unchanged.

The generated depot includes four static backgrounds rendered without
carts. Draw one rectangle on each of the two selected views or enter X, Y,
width and height in source pixels. Clear both to omit the pair. Other media
never supply frames to this tool. Store the result with **Export plan**,
then choose the JSON in **Plan & import**. Undo works on edits and imports.
The link fields store user annotations only. They cannot change a search,
determine identity, supply a probability or generate a transition.

The demo plan, including a background imported while using the demo, may
persist in local browser storage. Other plans, selected files and review
decisions stay in the tab. Export before closing, reloading or switching.
Keep downloaded files private. **Restore demo** in Plan & import resets
the saved demo plan. A browser may call folder selection an upload. Studio
reads these files through the File API without sending them to its server.

## Open a recording archive

Choose **Archive → Open folder**. Select the directory containing
`archive.json` or the directory above the UTC year folders. For a generated
folder that preserves the original measured output while changing from UTC
to an elapsed clock, see the [starter example](../studio/README.md).
The [format guide](../studio/FORMAT.md) is the reference for paths,
intervals, sidecars and limits. **Save index** retains an unknown origin on
a partition-only import. It never exports media or decisions.

## Source and result boundaries

Run one of these from the repository root with a new output folder.

```sh
uv run --frozen --with imageio-ffmpeg==0.8.2 python -m studio.demo --out .local/depot
uv run --frozen --with imageio-ffmpeg==0.8.2 python -m studio.demo --loopback --out .local/rtsp-demo
```

The first command generates six MP4 segments spanning 24 seconds. The
second sends one four-second synthetic stream over RTSP/TCP on an ephemeral
IPv4 loopback port, records it and exits. Both use a fixed synthetic UTC
clock. Add `--video-only` to omit both sidecars or `--measure-only` to keep
box samples alone. `Source.record(window, path)` in
[studio/sources.py](../studio/sources.py) finalizes a video-only file.
The CLI checks the decoded length and writes the index last. There is no
camera URL input, long-running recorder or live inference service.

The depot measures high-chroma regions on decoded pixels, computes cosine
similarity of mean color with the selected cart and uses the existing
`mtmc.scoring.top` ordering. The generator knows the scene schedule. The
measurement and ranking steps receive no route or object ID. The demo's
return rule is `0.98`. Its initial display minimum is `0.8`. Neither
number estimates identity certainty.

For benchmark results, use an existing [`mtmc search` output](search.md).
The adapter reads the original per-method states, up to five ranked boxes,
policy cutoff and available three-way decision forecast. A one-based
30 fps source frame maps to a one-second report at frame `1 + 30t`.
The nearest report to the seed is excluded. Studio retains the exact
reference timestamp. Prefix replay excludes earlier reports. Imported
forecasts describe the original benchmark and candidate set. A score
filter changes the visible list only. **Hide empty reports** skips filtered
reports in arrow navigation while retaining the full timeline. **Show all
branches** clears the minimum, restores visibility and shows up to five ranks.
The header's Playback button uses the selected report's source timestamp.
An excerpt boundary is shown explicitly if that report lacks local footage.

To pair a search with **already authorized and pinned** CHIRLA inputs,
follow the [data terms](../data/README.md) and set `MTMC_CACHE` per
[replication](replicate-study.md). This optional command verifies the local
files and prepares a silent excerpt under `.local/`. It performs no downloads.

```sh
uv run --frozen --with imageio-ffmpeg==0.8.2 python -m studio.chirla \
  --search .local/private-query.json --out .local/private-excerpt --seconds 4
```

Select that directory in Archive. Excerpts are limited to 1–30 seconds.
Reports outside the clip remain inspectable with missing video. No UTC
date is invented. Keep the attribution in the private index. Do not share
footage, individual searches, notes or embeddings.

### Review an existing 025 result

Use [video-only playback](chirla.md) to watch without a prepared result.
The following commands are only for an existing research archive.

For a previously evaluated seven-view 025 association result, use a fresh
private directory. This command reads only the existing pinned files and
retains every frame. Keep both saved queries and all video on the authorized computer.

```sh
uv run --offline --frozen --with imageio-ffmpeg==0.8.2 python -m studio.chirla \
  --search .local/025-native.json --out .local/025-full --full-025
# Optional, only with the previously saved four-view handoff result.
# cp -n .local/release-legacy.json .local/025-full/reference-4.json
# Optional, only if the approved 026 inputs already exist in the same cache.
# uv run --offline --frozen --with imageio-ffmpeg==0.8.2 python -m studio.chirla --playback-026 --out .local/025-full/session-026
node studio/replay.mjs .local/025-full
open -a "Google Chrome" .local/025-full/ViewBraid-local.html
VIEWBRAID_REPLAY=../.local/025-full npm --prefix studio run e2e
```

- The full option accepts the evaluated 025 layout with seven tracks and
  269 report seconds. Each silent H.264 proxy retains its original 30 Hz
  frame count and ends independently. The shared archive stores millisecond
  durations rounded to the nearest millisecond. Report 268 uses frame 8041.
  Some cameras have video after the last report. The clock shows elapsed
  time since source frame 1. Physical camera clock drift is unknown.
- **Session** selects between the included recordings. The optional 026
  export uses its own seven pinned inputs and ends at 258.500 s. It has
  no prepared results here. Review and reference controls are unavailable
  for that session. Returning to 025 restores its selection, clock, filters
  and in-memory notes. **Archive → Open folder** replaces the workspace.
  Save any logs first. Only already prepared files are read.
- **Camera wall** preserves numeric camera order. The checkbox toggles
  the leading visible proposal per camera at a paused report, or the exact
  reference box at its own timestamp. **Top-K evidence** gives each visible
  rank a separate card, including multiple ranks from one camera. Review
  opens playback at the selected report. From the wall, the Top-K view
  keeps the current time, including the unscored tail starting at 269 s.
- **Play video** keeps the visible cards on the shared recording clock.
  Ranking changes at each integer second. At 87.999 s, for example, the video
  is at 87.999 s and the ranking is still from 87 s. The next ranking
  appears at 88 s. Cameras that remain visible keep their decoders.
  **Show measured frame** returns to that report. Boxes appear only when
  paused at the measured instant. **Play clip** previews up to one second on
  each side and returns to the measurement. **Back · steps** moves through
  saved reports in reverse. Empty and excluded reports stay explicit.
  These are saved rankings. Playing them never starts another query.
- **Saved reference** chooses a prepared research output. The primary
  seven-view result uses C6 frame 2393. The optional four-camera handoff
  uses C4 frame 2371 and has six methods, each with one report per second.
  Use the jump buttons on the wall to preview either seed. The dashed
  outline on an alternate reference appears only when paused at that
  saved frame. Click it or use Enter or Space to switch queries. Only C3, C4, C6 and C7 participated in that run. Neither
  reference proves who the subject is. Each reference and method has its
  own tab-local decision history and export key. Use **Review log** before
  reloading or replacing an archive. Opening an archive cannot run inference.
- The 0.10 preset applies only to the primary association result. Its score
  orders proposals and has no calibrated probability interpretation.
  **Show all branches** restores every camera, the original five-rank limit
  and an empty score floor. **Hide empty reports** optionally skips empty
  results with the navigation arrows. Playback and direct jumps keep all
  seconds, including the reference, abstentions and filtered reports.
  A skipped result receives no decision. The stored policy remains unchanged.
- **Camera layout** is a read-only room schematic based on [CHIRLA Figure 1
  and Capture Setup](https://pmc.ncbi.nlm.nih.gov/articles/PMC12852133/#Fig1),
  consistent with [camera IDs](../src/mtmc/ann.py) and [doors](../src/mtmc/graph.py).
  These are undirected room connections. No pairwise camera calibration,
  visibility directions or travel estimates were supplied. The local HTML
  separately shows existing [aggregate coverage](../benchmarks/results/coverage.json)
  for each included session. [The audit](../benchmarks/coverage.py) counts one shared label
  per participant per second per pair. Co-visibility alone cannot establish
  physical overlap or identity. The viewer never feeds these counts to the engine.

### Reopen a private CHIRLA excerpt directly

With the JavaScript dependencies installed, the command below creates
a local HTML viewer next to an existing `studio.chirla` archive. It
accepts a private directory inside this checkout's `.local/` tree and
refuses to overwrite a previous viewer. To refresh after a source update,
pass a new filename, for example
`node studio/replay.mjs .local/private-excerpt Review-updated.html`.
Look for **Continuous playback** and an offline build ID in **Workspace guide**.

```sh
node studio/replay.mjs .local/private-excerpt
open -a "Google Chrome" .local/private-excerpt/ViewBraid-local.html
```

On other systems, open the HTML directly in a desktop browser with H.264
support. The viewer contains a snapshot of the private index and search,
and reads the silent MP4s from the same folder. It does not need a server.
Treat the entire directory as private, including the HTML file. A change
to the underlying search requires a fresh viewer. If local file access
is restricted, use **Open folder** in the loopback app.

The source clock begins at frame 1. A reference between report ticks
keeps its original time in Playback and Compare. In Review, the range
label identifies the local excerpt within the full search. A returned
result outside the excerpt can still have a score. It cannot be kept,
rejected or compared without frames. An unknown result with alternatives
is a separate engine decision.

For the optional acceptance test use a previously prepared full replay
or a compatible 24-second excerpt from second 72. Set `VIEWBRAID_REPLAY`
to its absolute directory and run `npm --prefix studio run e2e`.
Leave screenshot and trace options off for private checks. This test
compares the UI with native report states, input scores and source time.
It does not grade the result against labelled identities.

## Verify a checkout

Run the [development checks](../studio/DEVELOPMENT.md) after the
[quick start](../studio/README.md). Playwright starts a local test server on
`127.0.0.1:18765` for the regular suite. Set `VIEWBRAID_SHOTS=1` for synthetic
Chromium journeys in `.local/screens/` or set it to an explicit new output
folder relative to `studio/`. Leave it unset for any private checks.
Optional environment variables in [import.spec.ts](../studio/spec/import.spec.ts)
select existing CLI outputs, an authorized excerpt or generated loopback
folders. No benchmark download is needed for the regular tests.

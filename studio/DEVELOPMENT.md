# Develop and verify Studio

The browser kit is self-contained for **playback and manual review**.
It includes the frontend, brand mark, developer dependencies lock, generated
demo, empty viewer, example converter and browser tests. It excludes the
research engine, Python generators, benchmark archives, model files and Git
history. Use the full source checkout to work on those components or to convert
authorized CHIRLA video. The [playback guide](https://github.com/tanhungp/viewbraid/blob/main/docs/chirla.md)
covers the historical adapter and data rights.

## Browser kit

Use Node 22 and npm from the extracted folder. On macOS you can verify the
unmodified kit first with `shasum -a 256 -c SHA256SUMS`. The checksums detect
accidental changes and do not authenticate the publisher.

```sh
npm --prefix studio ci --ignore-scripts
npm --prefix studio run check
npm --prefix studio test
npm --prefix studio run viewer -- ../my-viewer.html
npm --prefix studio run example -- ../ViewBraid-Studio.html ../my-example
(cd studio && npx --no-install playwright install chromium webkit)
npm --prefix studio run e2e
```

Skip the browser installation if matching Playwright binaries are already
present. It may download browser binaries. Runtime playback is offline.
Open `my-viewer.html` and select `my-example`. The kit tests also build a
new viewer from the checked-out TypeScript and import a fresh example with
HTTP blocked. To regenerate either output choose a new file or folder.

## Code map

Paths below start at `studio/`.

| Area | Start here | Responsibility |
| --- | --- | --- |
| Import | `web/archive.ts`, `data.ts`, `clock.ts` | Validate relative names and clock metadata, index camera intervals, expose gaps and parse sparse boxes. |
| Local analysis | `collection.py`, `mediafiles.py`, `analysis.py`, `web/analysis.ts` | Full checkout only for conversion. The viewer validates file presentation times and ranks saved local measurements without a reference. |
| Saved local comparisons | `reference.py`, `web/reference.ts` | Full checkout CLI and browser reader for one measured region, per-file times and uncalibrated rankings. See [the walkthrough](https://github.com/tanhungp/viewbraid/blob/main/docs/local-reference.md). |
| Results | `web/search.ts`, `filters.ts` | Normalize existing methods, keep original ranks and state, bind annotations to a result, calculate display counts. |
| App state | `web/app.ts`, `workspace.ts` | Select the active view and query, dispose the previous page, preserve per-query decisions. |
| Media | `web/media.ts`, `playback.ts`, `compare.ts` | Own one disposable decoder per view. Synchronize the wall and compare clips by relative offsets. |
| Review | `web/review.ts`, `evidence.ts` | Render one reference, original alternatives, local decisions and a continuous video clock with discrete rank changes. |
| Topology | `web/plan.ts`, `editor.ts`, `drawing.ts`, `graph.ts`, `connections.ts` | Validate and edit a schematic. Static region pairs are confined to the generated depot. |
| Optional profiles | `web/fixtures.ts`, `benchmark.ts`, `rooms.ts`, `layout.ts` | Isolate generated examples, historical validations and documented rooms from generic imports. |
| Local builds | `offline.mjs`, `viewer.mjs`, `example.mjs` | Bundle the viewer with a hashed script policy and convert the bundled synthetic example. |
| Verification | `spec/` | Run parser, documentation and browser tests. The audit helper stays in the test process. |

## Integrate a generated archive

1. Start at `elapsedIndex` in `example.mjs`. Replace only the generator input
   with your finalized local clips and explicit metadata. Use [FORMAT.md](FORMAT.md).
   Never derive a source origin from a convenient filename if the recording
   starts before the first available clip.
2. Validate the manifest and any optional sidecars with the same modules as
   the browser. After `npm --prefix studio run build` the following is an ES
   module example relative to `studio/`. `files` is a map of already selected
   local file handles keyed by relative path.

```js
import { manifest, parseMeasurements } from "./dist/archive.js";
import { parseSearch } from "./dist/search.js";

export function load(index, files, ranking, samples) {
  const resolve = (path) => {
    const clip = files.get(path);
    if (!clip) throw new Error(`Missing clip ${path}`);
    return clip;
  };
  const data = manifest(index, resolve, ranking ? parseSearch(ranking) : []);
  if (samples) data.measurements = parseMeasurements(samples, data);
  return data;
}
```

3. Finalize each clip before writing the index. Test adjacent files, a missing
   camera, a boundary gap, malformed boxes and a wrong resolution. Open
   the folder and compare the original ranks, visible counts and times. Save
   annotations separately. Preserve the original files byte for byte.
4. Keep project-specific mapping in an adapter. Avoid adding special camera
   names or synthetic start times to the generic reader. A new timebase
   needs an explicit schema and clock tests before it can be used.

## Full checkout only

Run the [two-camera example](https://github.com/tanhungp/viewbraid/blob/main/docs/local-recordings.md#try-two-cameras)
to exercise the real import route without research data. The tests in
`spec/import.spec.ts` instrument moving frames, seeks and rank swaps on a
time-coded generator. They also test a variable-rate proxy, a deliberately
wrong observation timestamp and a session switch with a saved diagram.
The browser kit excludes Python and any detector weights.

`__main__.py` serves the compiled UI and a fixed list of generated assets
on IPv4 loopback. `sources.py` finalizes bounded generated segments.
`scene.py` renders the depot, and `demo.py` measures decoded frames and
calls the stable ranking primitive. `portable.mjs` always renders a fresh
depot. The private historical export tools are excluded from the kit.

Run these commands from the repository root in addition to the setup in
[README.md](README.md). The full checkout runs a larger browser suite
through a test server on `127.0.0.1:18765`.

```sh
uv run --frozen ruff check src tests benchmarks scripts studio
uv run --frozen ruff format --check src tests benchmarks scripts studio
uv run --frozen mypy src/mtmc benchmarks studio
uv run --frozen pytest -q
uv run --frozen pre-commit run --all-files
npm --prefix studio run check
npm --prefix studio test
npm --prefix studio run e2e
VIEWBRAID_PORTABLE=../.local/ViewBraid.html npm --prefix studio run e2e
```

For review, send a focused Conventional Commit with a reproducible synthetic
case, expected behavior and a failure test. Use `npm --prefix studio run format`
before the frontend checks. Inspect the staged diff for generated paths, local
credentials, media, annotations, embeddings, private reports and caches.
Use synthetic screenshots only. Do not change benchmark scoring while
refactoring presentation code.

## Cut a private kit

1. Start from a clean, approved checkout with the checks above passing.
   Use `uv run --frozen python -m studio.kit --out .local/new-kit.zip`.
   The packager only accepts a new ZIP destination. Its explicit source list
   and fresh generator exclude selected archives and private viewers.
2. Inspect the ZIP inventory, read the notices in [RELEASE.md](RELEASE.md)
   and check for accidental private content. The basic path and token checks
   cannot prove that arbitrary source edits are safe.
3. Unzip into a clean folder outside the checkout and run the browser-kit
   commands above. Check both HTML files with HTTP blocked. Record the
   revision, tool versions, ZIP digest, regressions and known limits.
4. Compare `LICENSE`, `NOTICE` and `THIRD_PARTY.md` with the checkout.
   The kit and standalone HTML include these notices. Preserve attribution
   when redistributing code under Apache 2.0. Keep the branded kit private
   until rights for its media, marks and separate materials are resolved.

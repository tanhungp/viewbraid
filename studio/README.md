# ViewBraid Studio

Review a recorded multi-camera experiment on your own computer. The starter
demo shows generated parcel carts. Its measurements and color rankings were
computed from the encoded clips. Nothing in the browser runs a detector or
performs a new search.

**Bringing your own authorized recordings?** [Open a folder or prepare a collection](https://github.com/tanhungp/viewbraid/blob/main/docs/local-recordings.md).
The viewer can open aligned MP4 files directly. The full source checkout
also converts clips, saves independent measurements and
[compares a selected region](https://github.com/tanhungp/viewbraid/blob/main/docs/local-reference.md).
The browser opens those saved comparisons. Running the Python command
requires the full repository.

**Have authorized CHIRLA videos?** Use the [seven-camera quickstart](https://github.com/tanhungp/viewbraid/blob/main/docs/chirla.md)
in the source repository. The browser kit alone cannot convert original AVIs.
Playback works without saved queries.

## Try it in two minutes

**With the private kit**, unzip it, then open `ViewBraid-Studio.html` in a
current desktop browser that can play H.264 MP4. Use the browser itself,
since a file preview may block scripts. No install, account or network is
needed. `ViewBraid-Viewer.html` is the empty version for local imports.

1. In **Playback**, click outside the controls, press Space to play or pause,
   and use the arrows to step. Shift + arrow moves 100 ms. Camera positions
   stay fixed. A gap clears the picture. The crosshair snaps to a measured
   second, always rounding down. **Recorded boxes** switches to stored samples.
   Choose **Top-K evidence → Play video** to watch the current ranked clips.
   Ranks change once a second. **Show measured frame** returns to the
   matching still and box. **Back · steps** visits earlier reports.
2. From the initial paused reference, choose **Review branches**. Report 10
   shows the three original ranks visible at the default display settings.
   Raise **Min score** to `0.98` to show one. At `1.1` all four are hidden.
   Turn on **Hide empty reports** to skip them with the arrows. Click any
   timeline tick to inspect it. **Show all branches** restores the full list.
3. Report 7 has no proposals. Report 16 has an abstention with two withheld
   alternatives, visible when filters are cleared. In Playback, camera 3
   also has a recording gap there. Those are separate facts.
4. **Compare** moves two snippets by the same offset from different
   timestamps. **Playback** opens the selected report on the shared clock.
   The small play button on the reference opens its own recording time.
   Use **Review log** to save decisions before reloading or switching files.
5. In **Floor plan → Camera graph**, choose a starting camera and a destination.
   Draw matching rectangles on the two generated backgrounds, or enter pixel
   coordinates. Export the plan and restore it via **Plan & import**. A zero
   travel estimate leaves overlap unknown unless you set it explicitly.

A rank score orders candidates for one method. It does not give the probability
of identity. A filter never changes the engine state or marks a report reviewed.
Use **Unresolved** when the evidence is insufficient.

## Make an example folder

Run from the extracted kit root with Node 22 and npm. The first install
requires the public npm registry or a populated local cache.

```sh
npm --prefix studio ci --ignore-scripts
npm --prefix studio run example
```

Open `ViewBraid-Viewer.html`, choose **Open folder**, select the new `example`
directory and confirm its generated provenance. Expect four cameras, six files,
a 24-second elapsed clock and 91 stored samples. The example retains one
prepared query. It omits the depot's alternate references and background editor.
To try your own **generated or authorized** archive, start with [FORMAT.md](FORMAT.md).

## Work from the full checkout

From the repository root, install the same Node dependencies. Building an
empty viewer requires only Node. Creating a fresh demo also requires Python
3.12 and [uv](https://docs.astral.sh/uv/).

```sh
npm --prefix studio ci --ignore-scripts
npm --prefix studio run viewer
uv sync --frozen
npm --prefix studio run portable
npm --prefix studio run example
```

Open `.local/ViewBraid-Viewer.html` or `.local/ViewBraid.html`. The example
folder in a source checkout is `.local/example`. Output names
are relative to `studio/` and must be new. To serve the generated workspace
during development, build once and run the local server.

```sh
npm --prefix studio run build
uv run --frozen --with imageio-ffmpeg==0.8.2 python -m studio
```

Open [127.0.0.1:8765](http://127.0.0.1:8765/). Stop with Ctrl+C.
For the empty server use `uv run --frozen python -m studio --empty`.
See [development and release](DEVELOPMENT.md) and [changes and limits](RELEASE.md).

## Code licence and private inputs

Use generated or explicitly consented research inputs. Folder selection
reads files in this tab even if the browser calls it an upload. File imports
and unsaved decisions are lost on reload. Demo plan edits, including a
background, can persist in browser storage. Use **Restore demo** to reset
that plan. Keep plans, indexes and decisions private.

The original Studio software is licensed under Apache 2.0. See the release
root’s `LICENSE`, `NOTICE` and `THIRD_PARTY.md`. Check [separate rights](RELEASE.md#data-and-component-notices)
for media, model files and branding before sharing a build.

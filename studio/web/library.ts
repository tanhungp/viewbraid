import {
  type Archive,
  exportIndex,
  excerptRange,
  gaps,
  index,
  openFolder,
  searchOnly,
} from "./archive.js";
import { change } from "./analysis.js";
import { check, day, duration, readJson, utc } from "./data.js";
import { openSample } from "./fixtures.js";
import { btn, download, e, empty, icon, modal, on, one, option } from "./ui.js";
import { type Workspace, heading, references, wireReferences } from "./workspace.js";

function replaceWarning(ws: Workspace) {
  return ws.data
    ? `<p class="advisory">Opening another archive closes the current session. Export any plan or review notes you want to keep.</p>`
    : "";
}

export function folder(ws: Workspace) {
  const hasPlan =
    ws.plan.cameras.length > 0 || ws.plan.rooms.length > 0 || !!ws.plan.image || ws.history.length > 0;
  modal(
    "Open a recording folder",
    `
    <p>Select a Studio archive, a parent folder of sessions, or UTC year folders. Files stay on this device even if the browser calls this an upload.</p>
    <label class="inline"><input type="checkbox" name="aligned">Aligned files · one MP4 or WebM per camera, all starting together at zero</label>
    <details><summary>My files need conversion, offsets or analysis</summary>
    <p>From the ViewBraid checkout, run the following for a synchronized folder. Then select the new output here. Omit <code>--aligned</code> for a manifest or UTC partitions.</p>
    <code class="sample-path">uv run --frozen --with imageio-ffmpeg==0.8.2 python -m studio.collection "My videos" --aligned --out .local/review</code>
    <p>The default measures changed pixels. Use <code>--analysis none</code> for playback only or see docs/local-recordings.md for detector setup. A partition filename looks like this.</p>
    <code class="sample-path">2026/05/14/1/20260514T094200.000Z_24000ms.mp4</code></details>
    <label>Archive root<input name="files" type="file" webkitdirectory multiple required></label>
    ${hasPlan ? `<label class="inline"><input type="checkbox" name="plan" ${ws.data ? "" : "checked"}>Reuse the current site plan by camera ID</label>` : ""}
    <label class="inline"><input type="checkbox" required>I selected synthetic or consented recordings that I am authorized to review.</label>
    ${replaceWarning(ws)}`,
    "Index recordings",
    async (data, active) => {
      const files = data
        .getAll("files")
        .filter((file): file is File => file instanceof File && !!file.name);
      const a = await openFolder(files, data.has("aligned"), active);
      if (!active()) return;
      ws.open(a, data.has("plan") ? ws.plan : undefined);
      ws.go("archive");
    },
  );
}
function search(ws: Workspace) {
  const a = ws.data;
  const canAttach = a && a.segments.length > 0 && !a.demo;
  modal(
    "Load search results",
    `<p>Choose a JSON output from <code>mtmc search</code>. You can inspect scores without media. Only use results from consented or synthetic benchmarks.</p>
    <label>Result file<input name="result" type="file" accept=".json,application/json" required></label>
    ${
      canAttach
        ? `<label class="inline"><input type="checkbox" name="attach" checked>Attach to the current recording</label>
      <label ${a.absolute ? "" : "hidden"}>UTC instant of source frame 1<input name="origin" spellcheck="false" value="${a.absolute && a.explicitOrigin ? new Date(a.origin).toISOString() : ""}" placeholder="2026-05-14T09:42:00.000Z" ${a.explicitOrigin ? "readonly" : ""}></label>
      <small>Confirm that camera IDs and the 30 fps frame clock match the footage. A folder’s earliest clip may begin after the source origin.</small>`
        : "<p>Results will open on an elapsed clock without footage.</p>"
    }
    ${replaceWarning(ws)}`,
    "Load results",
    async (data, active) => {
      const file = data.get("result");
      check(file instanceof File, "Choose a search result");
      let result = searchOnly(await readJson(file));
      if (!active()) return;
      if (a && canAttach && data.has("attach")) {
        const origin = a.absolute ? utc(data.get("origin")) : 0;
        check(
          !a.explicitOrigin || result.recording === a.recording,
          "Recording IDs do not match. Open without attaching instead.",
        );
        result = index(a.segments, result.recording, origin, result.queries, true);
        result.absolute = a.absolute;
        result.measurements = a.measurements;
        result.credit = a.credit;
        ws.open(result, ws.plan);
      } else ws.open(result);
      ws.go("review");
    },
  );
}

function info() {
  modal(
    "Recording and source support",
    `<h3>Indexed files</h3>
    <p>Choose browser-decodable MP4, M4V or WebM recordings. Use UTC partitions with integer durations in ms or s. An archive.json file also accepts custom relative paths and an elapsed clock for benchmark files without UTC.</p>
    <h3>Recorded measurements</h3>
    <p>Use Recorded boxes in Playback to inspect each camera at a paused whole second. A zero count means the source supplied a sample with no boxes. Missing samples have no measurement.</p>
    ${
      location.protocol === "file:"
        ? ""
        : `    <h3>Synthetic RTSP test</h3>
    <p>Run this from the project root to record four seconds of generated video over 127.0.0.1. Then choose the new folder here.</p>
    <code class="sample-path">uv run --frozen --with imageio-ffmpeg==0.8.2 python -m studio.demo --loopback --out .local/rtsp-demo</code>
    <p>The generator saves box measurements and a cart similarity search after decoding. Use <code>--measure-only</code> for measurements alone or <code>--video-only</code> for the recording alone. Use a new directory for each run.</p>
`
    }
    <h3>Unavailable</h3><p>Camera URLs, background recording, live inference and person searches on arbitrary video are disabled. No service starts at login.</p>`,
  );
}

function results(ws: Workspace, a: Archive) {
  const q = ws.current;
  if (q?.local) {
    const ranked = q.reports.filter((r) => r.suggestions.length).length;
    return `<h2>Saved region comparisons</h2>${references(ws)}
    <dl><dt>Reference</dt><dd>${e(q.seed.camera)} · ${ws.moment(a.origin + q.seed.second * 1000, true)} · file f${q.seed.frame}</dd>
    <dt>Appearance</dt><dd>${q.method === "color_cosine" ? "Color histograms" : "Supplied descriptors"}</dd>
    <dt>With alternatives</dt><dd>${ranked} of ${q.reports.length} reports</dd></dl>
    <p>Scores compare measured regions with the selected reference. No identity or trajectory was inferred. Use Recorded boxes on the camera wall to choose another region.</p>
    <div class="row wrap">${btn("review", "Review comparisons", "branch", "primary")}${btn("ranked", "Play ranked video", "play")}</div>`;
  }
  if (a.analysis) {
    const motion = a.analysis.method === change;
    const r = a.analysis.reports;
    const first = r.find((row) => row.suggestions.length);
    return `<h2>${motion ? "Pixel change" : "Detector results"}</h2>${references(ws)}
    <p>${motion ? "Each outline spans pixels that changed between successive one-second samples. The first sample of each file is a baseline." : "Independent boxes from Intel retail detector 0013 at a raw cutoff of 0.20. No target or identity is assigned."}</p>
    <dl><dt>Samples</dt><dd>${a.analysis.count}</dd><dt>Seconds with results</dt><dd>${r.filter((row) => row.suggestions.length).length}</dd></dl>
    <p>Choose a recorded box on the paused camera wall to inspect its source frame and save a reference selection for the offline CLI. Top-K orders ${motion ? "views by changed pixel fraction" : "boxes by detector score"}.</p>
    ${btn("ranked", first ? "First result · " + ws.moment(a.origin + first.second * 1000) : "View sample timeline", "branch", "primary")}`;
  }
  if (!q && a.historical)
    return `<h2>Playback only</h2><p>There is no prepared search for this recording. Ranked evidence, reference selection and decisions are unavailable.</p>${btn("watch", "Open camera wall", "grid", "primary")}`;
  if (!q)
    return `<h2>Search results</h2><p>None attached. An archive alone provides playback, with no automatic inference.</p>${btn("import", "Load results", "upload")}`;
  const count = (state: string) => q.reports.filter((r) => r.state === state).length;
  return `<div class="row between"><h2>Search results</h2><span class="badge">${q.mode === "prefix_replay" ? "Prefix replay" : "Retrospective"}</span></div>
    ${a.full025 ? references(ws) + `<p>One stored reference per search. Multiple boxes are alternatives. ${q.cameras.length === 4 ? "This handoff result covers C3, C4, C6 and C7. All seven videos remain available." : "This result covers all seven cameras."} Review notes stay separate for each reference and method.</p>` : a.queries.length > 1 ? `<label class="row">Method<select id="method" aria-label="Method">${a.queries.map((x, i) => option(String(i), x.method, x === q)).join("")}</select></label>` : ""}
    ${excerptRange(a) ? `<p>${q.reports.length} reports in full result · ${excerptRange(a)}</p>` : ""}
    <dl><dt>Method</dt><dd>${q.method === "cart_rgb" ? "Cart color cosine" : e(q.method)}</dd>
      <dt>Policy</dt><dd>${e(q.policy)}</dd>
      <dt>Reference</dt><dd>${e(ws.name(q.seed.camera))} · f${q.seed.frame}</dd>
      <dt>Returned / unknown</dt><dd>${count("returned")} / ${count("unknown")}</dd>
      <dt>Excluded reports</dt><dd>${q.reports.length - count("returned") - count("unknown")}</dd>
    </dl>
    <p>${q.method === "cart_rgb" ? "Only the synthetic cart demo uses color matching. No person model ran." : "These are imported one-second reports from the research engine. No detector ran in the browser."}</p>
    ${btn("review", "Review branches", "branch", "primary")}`;
}

function recordings(ws: Workspace, a: Archive) {
  const count = a.segments.length;
  if (!count)
    return empty(
      "Results only",
      "No video or UTC origin was attached. Report times use the source clock.",
      btn("folder", "Open folder", "folder"),
    );
  const gapCount = [...a.lanes.values()].flatMap((l) => gaps(l, a.from, a.to)).length;
  return `<div class="panel recordings">
    <div class="row between wrap"><h2>Recordings</h2>${btn("index", "Save index", "download", "plain")}</div>
    <div class="stats">
      <div><b>${a.lanes.size}</b>Cameras</div><div><b>${count}</b>Files</div><div><b>${a.historical ? `${a.to / 1000} s` : duration(a.to - a.from)}</b>Time span</div><div><b>${gapCount}</b>${a.historical ? "Earlier ends" : "Gaps"}</div>
    </div>
    ${a.alignment ? `<p class="recording-note">${a.alignment === "aligned" ? "Aligned files · you confirmed a shared start at 0 s." : a.alignment === "single" ? "One file · elapsed clock starts at 0 s." : a.alignment === "partition" ? "UTC clock from folder names." : "Offsets supplied by the source manifest."} Check synchronization against a known event.</p>` : ""}
    ${a.historical ? `<p class="recording-note">${a.full025 ? "All 269 reports have video in every view." : "Only recorded footage is available."} Source frame 1 starts at 0 s. Each 30 fps file ends independently. Times are rounded to milliseconds.</p>` : ""}
    <div class="row wrap table-controls">
      <select aria-label="Filter recordings by camera" id="camera-filter">${option("", "All cameras", true)}${[...a.lanes.keys()].map((id) => option(id, ws.name(id), false)).join("")}</select>
      <label class="row small" ${a.absolute ? "" : "hidden"}>UTC day <input aria-label="Filter recordings by UTC day" id="day" type="date" min="${a.absolute ? day(a.from) : ""}" max="${a.absolute ? day(a.to - 1) : ""}"></label>
      <button class="text" data-do="clear">Clear</button>
    </div>
    <div class="table-scroll"><table>
      <thead><tr><th>Camera</th><th>Start · ${ws.clockType}</th><th>${a.historical ? "End · Frames" : "Duration"}</th><th>File</th><th></th></tr></thead>
      <tbody></tbody>
    </table></div>
    <div class="row between"><span id="range" class="small muted"></span><div class="row">${btn("prev-page", "Previous files", "left", "", true)}${btn("next-page", "More files", "right", "", true)}</div></div>
    <small>Save index exports media metadata only. Duration and decoding are checked when opening a segment.</small>
  </div>`;
}

function table(ws: Workspace, a: Archive) {
  let page = 0;
  const camera = one<HTMLSelectElement>("#camera-filter");
  const date = one<HTMLInputElement>("#day");
  const visible = () => {
    const start = date.value ? utc(date.value + "T00:00:00Z") : null;
    const rows = a.segments
      .filter(
        (s) =>
          (!camera.value || s.camera === camera.value) &&
          (start === null || (s.start < start + 86400000 && s.end > start)),
      )
      .sort((a, b) => a.start - b.start);
    const shown = rows.slice(page * 10, page * 10 + 10);
    one("tbody").innerHTML =
      shown
        .map(
          (s, i) => `<tr><td><b>${e(ws.name(s.camera))}</b></td>
      <td class="mono">${a.absolute ? day(s.start) + "<br>" : ""}${ws.moment(s.start, true)}</td><td>${a.historical ? `${ws.moment(s.end, true)} · ${s.frameCount}` : duration(s.end - s.start)}</td>
      <td class="path" title="${e(s.path)}">${e(a.alignment && s.frameCount ? s.path : s.path.split("/").at(-1))}</td><td>${btn("open-file", `Open ${ws.name(s.camera)} at ${ws.moment(s.start)}`, "play", "", true, `data-index="${i}"`)}</td></tr>`,
        )
        .join("") || '<tr><td colspan="5">No files match this filter.</td></tr>';
    one("#range").textContent = rows.length
      ? `${page * 10 + 1}–${page * 10 + shown.length} of ${rows.length} files`
      : "0 files";
    one<HTMLButtonElement>("[data-do=prev-page]").disabled = page === 0;
    one<HTMLButtonElement>("[data-do=next-page]").disabled = (page + 1) * 10 >= rows.length;
    on("open-file", (el) => {
      const s = shown[Number(el.dataset.index)];
      ws.selected = s.camera;
      ws.visible.add(s.camera);
      ws.focus = false;
      ws.seek(s.start);
      ws.go("playback");
    });
  };
  on("prev-page", () => {
    page--;
    visible();
  });
  on("next-page", () => {
    page++;
    visible();
  });
  on("clear", () => {
    page = 0;
    date.value = camera.value = "";
    visible();
  });
  camera.onchange = date.onchange = () => {
    page = 0;
    visible();
  };
  on("index", () => download("archive.json", exportIndex(a)));
  visible();
}
export function library(ws: Workspace, root: HTMLElement) {
  const a = ws.data;
  const replay = !!document.getElementById("private-replay");
  const sources = `<div class="panel source-info"><div class="row between"><h2>Sources</h2>${icon("lock", 18)}</div>
    <dl><dt>Recording folder</dt><dd>Local files</dd><dt>Measurements</dt><dd>${a?.analysis ? e(a.analysis.method) : a?.full025 ? "Ranked boxes only" : a?.measurements ? `${a.measurements.samples.size} samples · ${e(a.measurements.method)}` : "None"}</dd><dt>RTSP recording</dt><dd>${location.protocol === "file:" ? "Unavailable" : "Loopback CLI only"}</dd><dt>Live inference</dt><dd>Unavailable</dd></dl>
    ${a?.credit ? `<p class="small" style="overflow-wrap:anywhere">${e(a.credit)}</p>` : ""}
    ${btn("info", location.protocol === "file:" ? "File formats" : "Formats & test source", "info", "plain")}</div>`;
  root.innerHTML =
    heading(
      ws,
      "Archive",
      (a?.historical || a?.analysis
        ? btn("watch", "Camera wall", "grid")
        : btn("import", "Load results", "upload")) + btn("folder", "Open folder", "folder", "primary"),
    ) +
    `<div class="archive-layout">${a ? recordings(ws, a) : empty("Open local recordings", "Open aligned videos, UTC folders, or a Studio archive. Use authorized recordings only. Files stay on this device.", btn("folder", "Choose folder", "folder", "primary"))}
    <div class="stack">${a ? `<div class="panel source-info">${results(ws, a)}</div>` : ""}${sources}
    <div class="row wrap">
      ${a ? btn("close", "Close session", "close", "plain") : ""}${ws.sampleAvailable && !a?.demo ? btn("sample", replay ? "Reopen private replay" : "Open demo", "play") : ""}
    </div></div></div>`;
  if (a?.segments.length) table(ws, a);
  wireReferences(ws, root);
  on("watch", () => {
    ws.evidence = false;
    ws.go("playback");
  });
  on("ranked", () => {
    const first = (ws.current?.reports ?? a?.analysis?.reports)?.find((row) => row.suggestions.length);
    if (a && first) ws.seek(a.origin + first.second * 1000);
    ws.evidence = true;
    ws.go("playback");
  });
  on("folder", () => folder(ws));
  on("import", () => search(ws));
  on("review", () => ws.go("review"));
  on("info", info);
  on("close", () =>
    modal("Close session?", replaceWarning(ws), "Close session", () => {
      ws.open();
      ws.refresh();
    }),
  );
  on("sample", () =>
    modal(
      replay ? "Reopen local footage?" : "Open synthetic demo?",
      `<p>${replay ? "Reopen the original private replay from this folder." : "The demo contains four views of generated cargo carts."}</p>${replaceWarning(ws)}`,
      replay ? "Reopen" : "Open demo",
      async (_data, active) => {
        const demo = await openSample();
        if (!active()) return;
        check(demo, "Demo disabled. Restart the server without --empty to include it.");
        ws.open(demo);
        ws.go("playback");
      },
    ),
  );
  const method = root.querySelector<HTMLSelectElement>("#method");
  if (method && a)
    method.onchange = () => {
      ws.setQuery(a.queries[Number(method.value)]);
      ws.refresh();
    };
}

import { change } from "./analysis.js";
import { type Archive, findSegment } from "./archive.js";
import { frameTime, reportSecond, sameInstant } from "./clock.js";
import { check, utc, day, clock, clamp, dateLabel, duration } from "./data.js";
import { diagram } from "./rooms.js";
import { evidence, playbackModes } from "./evidence.js";
import { branches } from "./search.js";
import { colour, draw, pins } from "./drawing.js";
import { Player, screen, Transport } from "./media.js";
import { download, modal, btn, e, empty, one, all, on, icon, option, toast } from "./ui.js";
import {
  type Workspace,
  heading,
  groupControls,
  wireGroups,
  references,
  wireReferences,
  preparedReferences,
} from "./workspace.js";

function rail(ws: Workspace) {
  return `<aside class="play-rail panel">
    <div class="row between"><h2>${ws.data?.historical ? "Room connections" : "Floor plan"}</h2>${!ws.data?.historical ? btn("graph", "Camera graph", "branch", "plain", true) : ""}${ws.data?.historical ? btn("map", "Open camera layout", "expand", "plain", true) : btn("map", "Edit floor plan", "edit", "plain", true)}</div>
    <div class="mini-map">${
      ws.data?.historical
        ? `<button class="room-mini" data-do="map" aria-label="Explore room connections">${diagram(ws.selected, true)}</button>`
        : ws.plan.cameras.some((c) => c.placed)
          ? draw(ws.plan, ws.selected, { demo: ws.data?.demo, compact: true })
          : `<button data-do="map" class="text">${icon("pin")}Place cameras on plan</button>`
    }</div>
    <div class="row between rail-count"><h2>Cameras</h2><small>${ws.visible.size} of ${ws.plan.cameras.length}</small></div>
    <div class="cam-list">${ws.plan.groups
      .map(
        (g) => `<div class="list-block">
      <div class="row between group-name"><button class="text" data-do="group-only" data-id="${g.id}" title="Show only this group">${e(g.name)}</button><span>${ws.plan.cameras.filter((c) => c.group === g.id).length}</span></div>
      ${ws.plan.cameras
        .filter((c) => c.group === g.id)
        .map(
          (c) => `<div class="cam-line ${c.id === ws.selected ? "current" : ""}">
        <button class="cam-pick" data-do="camera" data-id="${c.id}" aria-pressed="${c.id === ws.selected}">
        <span class="number" style="background:${colour(ws.plan, c.group)}">${e(c.id)}</span>
        <span class="ellipsis">${e(c.name)}</span></button>
        <input aria-label="Show ${e(c.name)}" data-show="${c.id}" type="checkbox" ${ws.visible.has(c.id) ? "checked" : ""}>
      </div>`,
        )
        .join("")}
    </div>`,
      )
      .join("")}</div>
  </aside>`;
}

function bar(ws: Workspace, a: Archive, ids: string[]) {
  return `<section class="panel timeline" aria-label="Shared playback timeline">
    <div class="transport">
      <div class="row"><span class="stamp" id="stamp"></span><span class="unit">${ws.clockType}</span>${btn("align", "Snap to current report second", "crosshair", "plain", true, "hidden")}</div>
      <div class="row controls">
        ${btn("back", "Back one second", "stepBack", "plain", true)}
        ${btn("toggle", "Play", "play", "play", true)}
        ${btn("next", "Forward one second", "step", "plain", true)}
        <select class="rate" aria-label="Playback speed">${[0.25, 0.5, 1, 1.5, 2, 4].map((n) => option(String(n), n + "×", ws.speed === n)).join("")}</select>
      </div>
      <div class="row zooms">
        <span class="key"><i></i>Recorded<i></i>${a.historical ? "Ended" : "Gap"}</span>
        ${btn("out", "Zoom timeline out", "minus", "plain", true)}
        <span id="scale">${duration((a.to - a.from) / ws.zoom)}</span>
        ${btn("in", "Zoom timeline in", "plus", "plain", true)}
      </div>
    </div>
    <div class="strip">
      <div class="lane-names">${ids.map((key) => `<span class="ellipsis">${e(ws.name(key))}</span>`).join("")}</div>
      <div class="lane-data">
        <div class="bars"></div><div id="playhead"></div>
        <input id="seek" type="range" min="0" max="${a.to - a.from - 1}" step="1" value="${Math.round(ws.time - a.from)}" aria-label="Seek all cameras">
      </div>
    </div>
  </section>`;
}

function timeline(ws: Workspace, a: Archive, ids: string[]) {
  let start = 0,
    end = 0;
  const input = one<HTMLInputElement>("#seek");
  const playhead = one("#playhead");
  const bars = one(".bars");
  const draw = () => {
    const span = Math.min(a.to - a.from, Math.max(1000, Math.round((a.to - a.from) / ws.zoom)));
    start = clamp(Math.round(ws.time - span / 2), a.from, a.to - span);
    end = start + span;
    input.min = String(start - a.from);
    input.max = String(end - a.from - 1);
    const stamps = Array.from({ length: 7 }, (_, i) => {
      const t = start + (span * i) / 6;
      const date = a.absolute && span >= 86400000 ? day(t).slice(5) + " " : "";
      return `<span style="left:${(i * 100) / 6}%">${date}${ws.moment(t, span < 6000 || !!a.historical)}</span>`;
    });
    bars.innerHTML =
      `<div class="axis">${stamps.join("")}</div>` +
      ids
        .map((id) => {
          const lane = (a.lanes.get(id) ?? []).filter((s) => s.start < end && s.end > start);
          return `<div class="lane">${lane
            .map((s) => {
              const left = Math.max(start, s.start),
                right = Math.min(end, s.end);
              return `<i style="left:${(100 * (left - start)) / span}%;width:${(100 * (right - left)) / span}%"></i>`;
            })
            .join("")}</div>`;
        })
        .join("");
    one<HTMLButtonElement>('[data-do="out"]').disabled = ws.zoom <= 1;
    one<HTMLButtonElement>('[data-do="in"]').disabled = span <= 1000;
    one("#scale").textContent = a.historical ? `${span / 1000} s` : duration(span);
  };
  draw();
  const stamp = one("#stamp");
  const date = one("#play-date");
  return {
    input,
    draw,
    paint() {
      if (ws.time < start || ws.time >= end) draw();
      stamp.textContent = ws.moment(ws.time, true);
      date.textContent = a.absolute
        ? dateLabel(ws.time)
        : a.historical
          ? "Jump to time"
          : "Elapsed time";
      input.value = String(Math.floor(ws.time - a.from));
      input.setAttribute("aria-valuetext", `${date.textContent} ${stamp.textContent} ${ws.clockType}`);
      playhead.style.left = `${(100 * (ws.time - start)) / (end - start)}%`;
    },
  };
}

export function playback(ws: Workspace, root: HTMLElement) {
  const a = ws.data;
  if (!a || !a.segments.length) {
    root.innerHTML =
      heading(ws, "Playback", "") +
      empty(
        "No recording attached",
        "Open a local archive of synthetic or consented benchmark video to view the shared timeline.",
        btn("archive", "Open archive", "folder", "primary"),
      );
    on("archive", () => ws.go("archive"));
    return;
  }
  if ((ws.current || a.analysis) && ws.evidence) return evidence(ws, root);
  const prepared = preparedReferences(a);
  const list = ws.active;
  if (list.length && !ws.visible.has(ws.selected)) ws.selected = list[0].id;
  const offset = Math.max(0, Math.floor(list.findIndex((c) => c.id === ws.selected) / 4) * 4);
  const cameras = ws.focus
    ? list.filter((c) => c.id === ws.selected)
    : a.historical
      ? list
      : list.slice(offset, offset + 4);
  const ids = cameras.map((c) => c.id);
  const pagination =
    !a.historical && list.length > 4 && !ws.focus
      ? `<span class="row pager">${btn("prev-page", "Previous cameras", "left", "plain", true, offset === 0 ? "disabled" : "")}${1 + offset / 4} / ${Math.ceil(list.length / 4)}${btn("next-page", "Next cameras", "right", "plain", true, offset + 4 >= list.length ? "disabled" : "")}</span>`
      : "";
  root.innerHTML =
    heading(
      ws,
      a.historical ? "Archived playback" : ws.plan.name,
      `<button class="row date text" data-do="time" aria-label="Jump to ${a.absolute ? "UTC" : "elapsed"} time">${icon("calendar")}<span id="play-date"></span></button>${pagination}${a.measurements || a.analysis ? `<label class="inline evidence-switch" title="Show recorded measurements at paused whole seconds instead of ranked results"><input type="checkbox" id="recorded" ${ws.showMeasurements ? "checked" : ""}>Recorded boxes</label>` : ""}${groupControls(ws)}
    ${ws.current ? btn("review", "Review branches", "branch", "primary") : a.historical || a.analysis ? btn("archive", "Archive details", "archive") : btn("archive", "Load results", "upload")}`,
    ) +
    (a.full025
      ? `<div class="row wrap between playback-tools">
      ${playbackModes(false)}${references(ws)}
      <label class="inline"><input type="checkbox" id="wall-marks" ${ws.wallMarks ? "checked" : ""}>Measured boxes</label>
      <button data-do="go-seed" class="text">View reference</button>
      </div>`
      : a.historical
        ? `<div class="row wrap between playback-tools">${playbackModes(false, false)}<span class="small muted">Playback only · No prepared reports for recording ${e(a.recording)}</span></div>`
        : a.queries[0]?.local
          ? `<div class="row wrap between playback-tools">${playbackModes(false)}${references(ws)}${ws.current ? btn("go-seed", "View reference", "crosshair", "plain") : ""}</div>`
          : ws.current || a.analysis
            ? `<div class="row wrap between playback-tools">${playbackModes(false)}<small>${a.analysis ? "Pause at a whole second. Choose a measured box for details. No identity search." : "Fixed camera order · Switch to Top-K for ranked video."}</small></div>`
            : "") +
    `<div class="monitor ${a.historical ? "archived" : ""}">
      <section class="mosaic count-${ids.length}" aria-label="Camera playback">
      ${cameras
        .map(
          (c) => `<div class="tile" data-tile="${c.id}">
        ${screen}
        <button class="overlay-btn tile-name" data-do="camera" data-id="${c.id}" aria-label="Select camera ${e(c.name)}"><span class="tile-number">${e(c.id)}</span>${e(c.name)}</button>
        ${btn("focus", ws.focus ? "Show grid" : `Expand ${c.name}`, ws.focus ? "collapse" : "expand", "overlay-btn corner", true, `data-id="${c.id}"`)}
        <div class="tile-footer"></div>
      </div>`,
        )
        .join("")}${
        a.full025
          ? `<div class="panel wall-info"><div class="row wrap between"><h2>Camera wall</h2><span class="badge">0 – 268 s · 1 Hz</span></div>
        <p id="wall-state"></p><small>Fixed camera order. Paused report frames show the first visible rank per camera. Top-K plays video with saved ranks.</small>
        ${prepared.length > 1 ? `<div class="row wrap seed-jumps"><small>Jump to a saved frame</small>${prepared.map((q) => `<button type="button" data-do="seed-frame" data-camera="${q.seed.camera}" data-idx="${a.queries.indexOf(q)}" title="View prepared frame at ${ws.moment(frameTime(a.origin, q.seed.frame), true)}">C${q.seed.camera} · f${q.seed.frame}</button>`).join("")}</div><small>Choose a dashed box to switch saved references.</small>` : ""}</div>`
          : a.historical
            ? `<div class="panel wall-info"><h2>Playback only</h2><p>Seven archived cameras · 30 fps</p><small>No prepared search or measured candidate boxes for this recording. All views retain their individual end times.</small></div>`
            : ""
      }</section>
      ${rail(ws)}
    </div>` +
    bar(ws, a, ids);
  if (a.historical) {
    const controls = one(".transport", root);
    controls.classList.add("panel", "wall-transport");
    root.insertBefore(controls, one(".monitor", root));
  }
  const dispose = wireGroups(ws, () => {
    ws.resumePlayback = transport.playing;
  });
  wireReferences(ws, root);
  const players = cameras.map((c) => new Player(one(`[data-tile="${c.id}"]`), a, c.id));
  const transport = new Transport((elapsed) => {
    const time = ws.time + elapsed * ws.speed;
    ws.seek(time);
    if (time >= a.to || document.hidden) {
      pause();
      return false;
    }
    paint();
    return true;
  });
  const tracks = timeline(ws, a, ids);
  const toggle = one("[data-do=toggle]");
  const paint = () => {
    tracks.paint();
    players.forEach((player) => player.show(ws.time, transport.playing, ws.speed));
  };
  const footers = all(".tile-footer", root);
  const align = one<HTMLButtonElement>('[data-do="align"]');
  const currentTick = () => {
    const first = Math.ceil((a.from - a.origin) / 1000),
      n = reportSecond(a.origin, ws.time);
    if (n < first || (ws.current && !ws.current.reports[n])) return undefined;
    return a.origin + n * 1000;
  };
  const setLabels = () => {
    const target = currentTick();
    align.hidden =
      transport.playing ||
      (!a.measurements && !a.analysis && !ws.current) ||
      target === undefined ||
      sameInstant(ws.time, target);
    if (!align.hidden) align.title = `Snap to ${ws.moment(target!)} · ${ws.clockType}`;
    const label = transport.playing ? "Pause" : "Play";
    toggle.title = label;
    toggle.setAttribute("aria-label", label);
    toggle.innerHTML = icon(transport.playing ? "pause" : "play", 21);
    if (a.full025) {
      const sec = reportSecond(a.origin, ws.time);
      const report = ws.current!.reports[sec];
      const n = report ? branches(report, ws.visible, ws.k, ws.floor).length : 0;
      const status = transport.playing
        ? "Playing recorded video"
        : !report
          ? "Recording tail · no report after 268 s"
          : sameInstant(ws.time, ws.seedTime)
            ? "Reference frame · excluded from ranking"
            : !sameInstant(ws.time, a.origin + sec * 1000)
              ? "Between reports · snap to a measured second"
              : report.state === "seed"
                ? "Reference report · excluded"
                : `Report ${sec} · ${report.state === "unknown" ? "abstained" : "returned"} · ${n} of ${report.suggestions.length} ranks visible`;
      one("#wall-state").textContent = status;
    }
    players.forEach((player, i) => {
      const key = player.camera;
      const tile = footers[i].closest<HTMLElement>(".tile")!;
      tile.querySelector(".saved-outline")?.remove();
      const sec = reportSecond(a.origin, ws.time);
      const seed = a.seeds?.get(`${key}/${sec}`);
      const isSeed =
        key === ws.current?.seed.camera &&
        sameInstant(ws.time, ws.seedTime) &&
        (!a.full025 || ws.wallMarks);
      const current = ws.current?.reports[sec];
      const exact = sameInstant(ws.time, a.origin + sec * 1000);
      const shown =
        current && (a.full025 || ws.current?.local)
          ? branches(current, ws.visible, ws.k, ws.floor)
          : current?.suggestions;
      const candidate =
        exact && (!a.full025 || ws.wallMarks) ? shown?.find((v) => v.camera === key) : undefined;
      const mark = isSeed ? ws.current?.seed : candidate;
      if (transport.playing) {
        footers[i].innerHTML = "";
        player.mark(undefined);
        return;
      }
      if (a.analysis && (!ws.current || ws.showMeasurements)) {
        const row = ws.showMeasurements && exact ? a.analysis.reports[sec] : undefined;
        const sample = row?.samples.get(key);
        const items = row?.suggestions.filter((v) => v.camera === key) ?? [];
        const isChange = a.analysis.method === change;
        const label = !sample
          ? "No sample"
          : sample.baseline
            ? "Baseline"
            : isChange
              ? items.length
                ? (items[0].score * 100).toFixed(2) + "% changed"
                : "No change above threshold"
              : items.length + " detections";
        footers[i].innerHTML =
          row && findSegment(a.lanes.get(key), ws.time)
            ? `<span class="marker-label">${icon("crosshair", 14)}${label}${sample ? " · f" + sample.frame : ""}</span>`
            : "";
        player.markBoxes(
          items.map((v) => v.box),
          sample,
          ws.time,
          (index) => {
            const item = items[index];
            if (!sample || !item || tile.dataset.signal !== "ready") return;
            const dlg = modal(
              isChange ? "Measured pixel change" : "Detector measurement",
              `<p>${e(ws.name(key))} · ${ws.moment(ws.time, true)} ${ws.clockType}</p>
            <dl><dt>Source</dt><dd>${e(sample.path)}</dd><dt>File frame</dt><dd>${sample.frame} · ${(sample.ptsUs / 1e6).toFixed(6)} s</dd><dt>Box (pixels)</dt><dd>${item.box.join(", ")}</dd><dt>${isChange ? "Fraction changed" : "Detector score"}</dt><dd title="${item.score}">${item.score.toFixed(4)}</dd><dt>Unfiltered rank</dt><dd>${item.rank}</dd></dl>
            <p>${isChange ? "The rectangle encloses differences between two samples, including background changes." : "One model output on this frame. No identity or trajectory is assigned."} Top-K respects your current display filters.</p>
            ${
              sample.videoSha256
                ? `<div class="reference-pick">
            ${btn("pick-reference", "Save reference selection", "download")}
            <p>Run the comparison in the local checkout, then reopen this collection. Replace FOLDER and the selection path with your private paths.</p>
            <code class="sample-path">uv run --frozen --with imageio-ffmpeg==0.8.2 python -m studio.reference "FOLDER" --selection "viewbraid-selection.json" --name pick-${sec}-${item.rank}</code>
            <p class="small" id="selection-hint" role="status">Keep the file private. It contains recording and camera IDs, box, timing and a video checksum.</p>
            </div>`
                : ""
            }`,
              "View Top-K",
              () => {
                ws.evidence = true;
                ws.focus = false;
                ws.refresh();
              },
            );
            if (sample.videoSha256)
              on(
                "pick-reference",
                () => {
                  download("viewbraid-selection.json", {
                    version: 1,
                    recording: a.recording,
                    camera: key,
                    second: sec,
                    xyxy: item.box,
                    frame: sample.frame,
                    ptsUs: sample.ptsUs,
                    videoSha256: sample.videoSha256,
                  });
                  one("#selection-hint", dlg).textContent =
                    "Selection download requested. Keep it private. The CLI creates the ranking.";
                },
                dlg,
              );
          },
        );
        return;
      }
      const showBoxes = ws.showMeasurements && a.measurements;
      const boxes = showBoxes && exact ? showBoxes.samples.get(`${key}/${sec}`) : undefined;
      if (showBoxes) player.markBoxes(boxes, showBoxes, ws.time);
      else player.mark(mark, ws.current, ws.time);
      const hasMedia = findSegment(a.lanes.get(key), ws.time);
      const showSeed = seed && hasMedia && exact && !isSeed;
      // Offer only an actual alternate, at the exact recorded seed instant.
      const alternate =
        a.demo && exact
          ? seed
          : prepared.find(
              (q) => q.seed.camera === key && sameInstant(ws.time, frameTime(a.origin, q.seed.frame)),
            );
      if (ws.wallMarks && !isSeed && hasMedia && alternate) {
        const { width, height, seed: ref } = alternate;
        const [x, y, right, bottom] = ref.box;
        const label = a.demo
          ? `Review cart from C${key} at ${sec} s`
          : `Use saved reference C${key} frame ${ref.frame}`;
        one(".screen", tile).insertAdjacentHTML(
          "beforeend",
          `<svg class="saved-outline${a.demo ? " cart-shortcut" : ""}" viewBox="0 0 ${width} ${height}"><rect role="button" tabindex="0" aria-label="${label}" x="${x}" y="${y}" width="${right - x}" height="${bottom - y}"><title>${label}</title></rect></svg>`,
        );
        const shortcut = tile.querySelector<SVGRectElement>(".saved-outline rect")!;
        const switchReference = () => {
          const video = one<HTMLVideoElement>("video", tile);
          if (
            tile.dataset.signal !== "ready" ||
            video.seeking ||
            video.videoWidth !== width ||
            video.videoHeight !== height ||
            Math.abs(video.currentTime * 1000 + hasMedia.start - ws.time) >= 1
          )
            return;
          ws.selected = key;
          if (a.demo) {
            ws.setQuery(alternate);
            ws.go("review");
            return;
          }
          ws.setQuery(alternate, ref.second);
          ws.refresh();
          one("#reference").focus({ preventScroll: true });
        };
        shortcut.onclick = switchReference;
        shortcut.onkeydown = (ev) => {
          if (ev.key === "Enter" || ev.key === " ") {
            ev.preventDefault();
            ev.stopPropagation();
            switchReference();
          }
        };
      }
      const held = !ws.current?.local && !isSeed && current?.state === "unknown";
      const tag = showBoxes
        ? exact
          ? boxes
            ? `${boxes.length} ${boxes.length === 1 ? "box" : "boxes"}`
            : "No sample"
          : ""
        : isSeed
          ? "Reference"
          : candidate
            ? held
              ? `Withheld · #${candidate.rank}`
              : `Rank ${candidate.rank}`
            : "";
      footers[i].innerHTML = hasMedia
        ? `${tag ? `<span class="marker-label ${held && !showBoxes ? "withheld" : ""}">${icon(showBoxes || isSeed ? "crosshair" : "branch", 14)}${tag}${a.full025 && candidate && !isSeed ? `<span title="${candidate.score}"> · score ${candidate.score.toFixed(3)}</span>` : ""}</span>` : ""}
      ${showSeed ? btn("probe", "Use as reference", "crosshair", "overlay-btn") : ""}
      ${!a.demo && !a.full025 && current && !isSeed && candidate ? btn("report", "Review report", "branch", "overlay-btn") : ""}`
        : "";
      if (seed)
        on(
          "probe",
          () => {
            ws.setQuery(seed);
            ws.selected = key;
            ws.go("review");
          },
          footers[i],
        );
      on(
        "report",
        () => {
          ws.cursor = sec;
          ws.rank = candidate?.rank ?? 1;
          ws.go("review");
        },
        footers[i],
      );
    });
  };
  function pause() {
    transport.pause();
    paint();
    setLabels();
  }
  const play = () => {
    if (transport.playing) {
      pause();
      return;
    }
    if (ws.time >= a.to - 1) ws.seek(a.from);
    transport.play();
    setLabels();
  };
  function seek(t: number) {
    ws.seek(t);
    pause();
  }
  const choose = (key: string) => {
    ws.selected = key;
    ws.visible.add(key);
    ws.refresh();
  };
  pins(root, choose);
  const recorded = root.querySelector<HTMLInputElement>("#recorded");
  if (recorded)
    recorded.onchange = () => {
      ws.showMeasurements = recorded.checked;
      pause();
    };
  on("align", () => {
    const target = currentTick();
    if (target !== undefined) seek(target);
  });
  on("toggle", play);
  on("next", () => seek(a.origin + reportSecond(a.origin, ws.time) * 1000 + 1000));
  on("back", () => seek(a.origin + Math.ceil((ws.time - a.origin) / 1000) * 1000 - 1000));
  on("in", () => {
    ws.zoom *= 2;
    tracks.draw();
    paint();
  });
  on("out", () => {
    ws.zoom = Math.max(1, ws.zoom / 2);
    tracks.draw();
    paint();
  });
  on("camera", (el) => choose(el.dataset.id!));
  on("next-page", () => choose(list[offset + 4].id));
  on("prev-page", () => choose(list[offset - 4].id));
  on("group-only", (el) => {
    const members = ws.plan.cameras.filter((c) => c.group === el.dataset.id);
    if (!members.length) {
      toast("This group is empty");
      return;
    }
    ws.focus = false;
    ws.visible = new Set(members.map((c) => c.id));
    choose(members[0].id);
  });
  all<HTMLInputElement>("[data-show]", root).forEach(
    (el) =>
      (el.onchange = () => {
        const key = el.dataset.show!;
        if (el.checked) ws.visible.add(key);
        else if (ws.visible.size > 1) ws.visible.delete(key);
        else {
          toast("Keep at least one camera visible");
          el.checked = true;
          return;
        }
        if (!ws.visible.has(ws.selected)) ws.selected = ws.active[0].id;
        ws.focus = false;
        ws.refresh();
        one(`[data-show="${key}"]`).focus();
      }),
  );
  on("focus", (el) => {
    ws.focus = !ws.focus;
    choose(el.dataset.id!);
  });
  const marks = root.querySelector<HTMLInputElement>("#wall-marks");
  if (marks)
    marks.onchange = () => {
      ws.wallMarks = marks.checked;
      setLabels();
    };
  on("seed-frame", (el) => {
    const ref = a.queries[Number(el.dataset.idx)].seed;
    ws.selected = ref.camera;
    ws.visible.add(ws.selected);
    ws.wallMarks = true;
    ws.focus = false;
    ws.seek(frameTime(a.origin, ref.frame));
    ws.refresh();
  });
  on("go-seed", () => {
    ws.selected = ws.current!.seed.camera;
    ws.visible.add(ws.selected);
    ws.focus = false;
    ws.seek(ws.seedTime);
    ws.refresh();
  });
  on("evidence", () => {
    if (!ws.current && !a.analysis) return;
    ws.resumePlayback = transport.playing;
    ws.evidence = true;
    ws.refresh();
  });
  on("graph", () => {
    ws.graph = true;
    ws.go("plan");
  });
  on("map", () => {
    ws.graph = false;
    ws.go("plan");
  });
  on("review", () => {
    ws.reportAtPlayhead();
    ws.go("review");
  });
  on("time", () => {
    pause();
    if (!a.absolute) {
      modal(
        "Jump to elapsed time",
        `<label>Elapsed seconds since source frame 1<input type="number" step="0.001" min="${a.from / 1000}" max="${(a.to - 1) / 1000}" value="${Math.floor(ws.time) / 1000}" name="second" required></label>`,
        "Go to time",
        (data) => seek(Number(data.get("second")) * 1000),
      );
      return;
    }
    modal(
      "Jump to UTC time",
      `<p>Available range from ${new Date(a.from).toISOString()} to ${new Date(a.to).toISOString()} (end excluded).</p>
      <label>UTC date<input type="date" name="day" value="${day(ws.time)}" min="${day(a.from)}" max="${day(a.to - 1)}" required></label>
      <label>UTC time (HH:mm:ss.SSS)<input name="time" value="${clock(ws.time, true)}" required></label>`,
      "Go to time",
      (data) => {
        const t = utc(`${data.get("day")}T${data.get("time")}Z`);
        check(t >= a.from && t < a.to, "Outside the available recording range");
        seek(t);
      },
    );
  });
  on("archive", () => ws.go("archive"));
  one<HTMLSelectElement>(".rate").onchange = (ev) => {
    ws.speed = Number((ev.target as HTMLSelectElement).value);
    paint();
  };
  tracks.input.oninput = () => seek(a.from + Number(tracks.input.value));
  const key = (ev: KeyboardEvent) => {
    if (
      (ev.target as Element).closest("input,button,select,textarea,dialog") ||
      document.querySelector("dialog[open]") ||
      ev.metaKey ||
      ev.ctrlKey ||
      ev.altKey
    )
      return;
    if (ev.key === " ") {
      ev.preventDefault();
      play();
    }
    if (ev.key === "ArrowRight" || ev.key === "ArrowLeft") {
      ev.preventDefault();
      seek(ws.time + (ev.shiftKey ? 100 : 1000) * (ev.key === "ArrowLeft" ? -1 : 1));
    }
  };
  const blur = () => {
    if (document.hidden) pause();
  };
  document.addEventListener("keydown", key);
  document.addEventListener("visibilitychange", blur);
  if (ws.resumePlayback) {
    ws.resumePlayback = false;
    play();
  } else pause();
  return () => {
    dispose();
    transport.pause();
    players.forEach((p) => p.destroy());
    document.removeEventListener("keydown", key);
    document.removeEventListener("visibilitychange", blur);
  };
}

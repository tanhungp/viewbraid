import { change, measurementState, type LocalSample } from "./analysis.js";
import { findSegment } from "./archive.js";
import { reportSecond, sameInstant } from "./clock.js";
import { branches, type Suggestion } from "./search.js";
import { Player, screen, Transport } from "./media.js";
import {
  filters,
  displayControls,
  wireFilters,
  reason,
  filterSummary,
  reportStatus,
} from "./filters.js";
import { btn, icon, one, on, e, labelScore } from "./ui.js";
import { type Workspace, heading, wireGroups } from "./workspace.js";

export function playbackModes(evidence: boolean, available = true) {
  return `<div class="row modes" role="group" aria-label="Archived playback">
 <button data-do="wall" aria-pressed="${!evidence}">${icon("grid", 16)}Camera wall</button>
 <button data-do="evidence" ${available ? "" : 'disabled title="No prepared reports"'} aria-pressed="${evidence}">${icon("branch", 16)}Top-K evidence</button></div>`;
}

/** Keep the same decoder for a camera that remains in the ranking. Two
 * candidates on one camera get distinct clips and a separate measured box. */
function card(ws: Workspace, grid: HTMLElement, camera: string) {
  const a = ws.data!;
  const element = document.createElement("article");
  element.className = "panel measured-card";
  element.dataset.camera = camera;
  element.innerHTML = `<div class="row between wrap"><h2>${e(ws.name(camera))}</h2><span class="rank-tag"></span></div>
    <small class="sample-meta" hidden></small>
    <div class="candidate-video">${screen}</div>
    <div class="row between wrap card-actions"><span class="mono clip-stamp"></span>
    <div class="row">${btn("clip", "Play clip", "play", "", false, "disabled")}${btn("inspect-card", "Inspect", "right", "plain")}</div></div>`;
  grid.append(element);
  const host = one(".candidate-video", element);
  const player = new Player(host, a, camera);
  const stamp = one(".clip-stamp", element);
  const meta = one(".sample-meta", element);
  const clip = one<HTMLButtonElement>("[data-do=clip]", element);
  const inspect = one<HTMLButtonElement>("[data-do=inspect-card]", element);
  let rank = 0,
    at = 0,
    preview: Transport | undefined;

  function label(time: number) {
    stamp.textContent = ws.moment(time, true);
  }
  function updateClip() {
    clip.disabled =
      !preview && (!findSegment(a.lanes.get(camera), at) || host.dataset.signal !== "ready");
  }
  const observer = new MutationObserver(updateClip);
  observer.observe(host, { attributes: true, attributeFilter: ["data-signal"] });
  function stop() {
    if (!preview) return;
    preview.pause();
    preview = undefined;
    clip.innerHTML = icon("play") + "Play clip";
    updateClip();
  }
  return {
    element,
    bind(
      item: Suggestion,
      order: number,
      time: number,
      pause: () => void,
      snap: () => void,
      sample?: LocalSample,
    ) {
      at = time;
      rank = item.rank;
      element.dataset.rank = String(rank);
      element.style.order = String(order);
      const motion = !ws.current && a.analysis?.method === change;
      const scoreName = ws.current?.local
        ? "similarity"
        : motion
          ? "changed"
          : sample
            ? "detector"
            : "score";
      const score = motion
        ? (100 * item.score).toFixed(2) + "%"
        : ws.current?.local
          ? labelScore(item.score)
          : item.score.toFixed(3);
      one(".rank-tag", element).innerHTML =
        `Rank ${rank} · ${scoreName} <span class="mono" title="${item.score}">${score}</span>`;
      const file = sample ?? item.sample;
      if (file) {
        meta.hidden = false;
        meta.textContent = `File frame ${file.frame} · PTS ${(file.ptsUs / 1e6).toFixed(6)} s`;
        meta.title = file.path;
        player.markBoxes([item.box], file, at);
      } else player.mark(item, ws.current, at);
      inspect.setAttribute("aria-label", "Inspect rank " + rank);
      inspect.onclick = () => {
        pause();
        ws.rank = rank;
        if (sample) {
          ws.selected = camera;
          ws.focus = true;
          ws.showMeasurements = true;
          ws.evidence = false;
          ws.seek(at);
          ws.refresh();
        } else ws.go("review");
      };
      updateClip();
      clip.onclick = () => {
        if (preview) {
          snap();
          return;
        }
        const seg = findSegment(a.lanes.get(camera), at);
        if (!seg) return;
        pause();
        let time = Math.max(seg.start, at - 1000);
        clip.innerHTML = icon("pause") + "Back to frame";
        preview = new Transport((dt) => {
          time += dt;
          if (time >= Math.min(at + 1000, seg.end) || document.hidden) {
            snap();
            return false;
          }
          player.show(time, true);
          label(time);
          return true;
        });
        preview.play();
      };
    },
    sync(moving: boolean, speed: number) {
      player.show(ws.time, moving, speed);
      label(ws.time);
    },
    stop,
    dispose() {
      observer.disconnect();
      stop();
      player.destroy();
      element.remove();
    },
  };
}

/** A report is effective on [t, t+1s). Its video follows the exact archive
 * playhead, including fractional seeks. Boxes require a paused measurement. */
export function evidence(ws: Workspace, root: HTMLElement) {
  const a = ws.data!,
    analysis = ws.current ? undefined : a.analysis,
    rows = ws.current?.reports ?? analysis!.reports;
  const first = Math.max(0, Math.ceil((a.from - a.origin) / 1000));
  const last = Math.min(rows.length - 1, reportSecond(a.origin, a.to - 1));
  const empty = new Set<number>();
  const rescan = () => {
    empty.clear();
    if (ws.hideEmpty)
      for (const r of rows) {
        if (r.second >= first && r.second <= last && !branches(r, ws.visible, ws.k, ws.floor).length)
          empty.add(r.second);
      }
  };
  rescan();
  root.innerHTML =
    heading(ws, "Archived playback", filters(ws, true)) +
    `<div class="row between wrap playback-tools">
    ${playbackModes(true)}
    <div class="row wrap report-jump">
      ${btn("prev", "Previous report", "left", "", true)}
      <label class="row small">Report <input aria-label="Jump to report second" type="number" id="evidence-second" min="${first}" max="${last}" required></label>
      ${btn("next", "Next report", "right", "", true)}
      <button type="button" data-do="snap" class="btn plain" aria-label="Show measured frame" title="Show measured frame">${icon("crosshair", 17)}<span class="snap-text">Show measured frame</span><span class="short-snap">Frame</span></button>
    </div>${analysis ? `<span class="badge analysis-label">${analysis.method === change ? "Pixel change" : "Detector boxes"} · No identity query</span>` : btn("review", "Review branches", "branch", "primary")}</div>
    <section class="panel sequence" aria-label="Recorded report timeline">
      <div class="row wrap between">
        <div class="row wrap">
          ${btn("play-reports", "Play video", "play", "primary")}
          <select aria-label="Report direction" id="report-direction"><option value="1">Forward</option><option value="-1">Back · steps</option></select>
          <select aria-label="Report playback speed" id="report-speed"><option value="0.25">0.25×</option><option value=".5">0.5×</option><option value="1">1×</option><option value="1.5">1.5×</option><option value="2">2×</option><option value="4">4×</option></select>
        </div>
        <span class="row"><span class="stamp" id="sequence-time"></span><small>/ ${ws.moment(a.to, true)} ${ws.clockType}</small></span>
        <small id="sequence-hint"></small>
      </div>
      <input type="range" id="report-seek" aria-label="Seek saved evidence" min="0" max="${a.to - a.from - 1}" step="1">
    </section>` +
    displayControls(ws, undefined, { empty }) +
    `<div id="report-cards">
     <div class="row wrap evidence-title"></div>
     <section class="evidence-grid" aria-label="Recorded candidate clips"></section>
     <div class="panel room-panel" id="empty-evidence" hidden></div>
    </div>`;
  const dispose = wireGroups(ws, () => {
    ws.resumePlayback = transport.playing && direction.value === "1";
  });
  const jump = one<HTMLInputElement>("#evidence-second"),
    toggle = one<HTMLButtonElement>("[data-do=play-reports]"),
    clock = one("#sequence-time"),
    slider = one<HTMLInputElement>("#report-seek"),
    direction = one<HTMLSelectElement>("#report-direction"),
    rate = one<HTMLSelectElement>("#report-speed"),
    prev = one<HTMLButtonElement>("[data-do=prev]"),
    next = one<HTMLButtonElement>("[data-do=next]"),
    review = root.querySelector<HTMLButtonElement>("[data-do=review]"),
    snap = one<HTMLButtonElement>("[data-do=snap]"),
    title = one(".evidence-title"),
    grid = one(".evidence-grid"),
    blank = one("#empty-evidence");
  const cards = new Map<string, ReturnType<typeof card>>();
  let displayed = NaN,
    back = 0;
  direction.value = ws.reportDirection;
  rate.value = ws.speed === 0.5 ? ".5" : String(ws.speed);

  function adjacent(step: 1 | -1) {
    for (
      let n = step > 0 ? Math.max(first, displayed + 1) : Math.min(last, displayed - 1);
      n >= first && n <= last;
      n += step
    )
      if (!empty.has(n)) return n;
    return undefined;
  }
  function bind(sec: number) {
    one("#active-filters").textContent = `K ${ws.k}${ws.floor === null ? "" : " · min " + ws.floor}`;
    const tail = sec > last,
      valid = sec >= first && !tail;
    if (ws.cursor !== sec) ws.rank = 1;
    ws.cursor = Math.max(0, Math.min(rows.length - 1, sec));
    jump.value = valid ? String(sec) : "";
    prev.disabled = adjacent(-1) === undefined;
    next.disabled = adjacent(1) === undefined;
    snap.disabled = !valid;
    if (review) review.disabled = !valid;
    const row = valid ? rows[sec] : undefined;
    const items = row ? branches(row, ws.visible, ws.k, ws.floor) : [];
    const at = a.origin + sec * 1000;
    title.hidden = !row;
    if (row && "samples" in row) {
      title.innerHTML = `<h2>${items.length} of ${row.suggestions.length} results</h2>
      <span class="badge">${measurementState(row, analysis!.method)}</span>
      <span class="small">Sampled at <b class="mono" id="stamp">${ws.moment(at, true)}</b> · ${row.samples.size} of ${a.lanes.size} cameras</span>
      ${filterSummary(ws, row)}`;
    } else if (row) {
      const state =
        row.state === "unknown" && !row.comparison
          ? "Unknown · Engine abstained"
          : reportStatus(row, items);
      title.innerHTML = `<h2>${items.length} of ${row.suggestions.length} candidates</h2>
      <span class="badge ${row.state === "unknown" ? "amber" : ""}">${state}</span>
      <span class="small">Ranked at <b class="mono" id="stamp">${ws.moment(at, true)}</b>${row.frame === undefined ? "" : ` · f${row.frame}`}</span>
      ${filterSummary(ws, row)}`;
    } else title.replaceChildren();
    blank.hidden = !!items.length;
    if (!items.length) {
      blank.innerHTML = row
        ? `<h2>${analysis ? (row.suggestions.length ? "All results filtered" : "No result at this sample") : row.suggestions.length ? "No visible branches" : "No branches"}</h2><p>${"samples" in row ? (row.suggestions.length ? "The current display filters hide every result." : row.samples.size ? "Use the arrows to examine other samples, or play all footage in Camera wall." : "No recorded measurement at this second. Check the camera wall for video coverage.") : reason(row, 0)}</p>${row.suggestions.length ? btn("unfilter", "Clear filters", "sliders") : ""}`
        : `<h2>${tail ? "End of saved reports" : "Before saved reports"}</h2><p>No ranking at this time. Switch to Camera wall to see available footage.</p>`;
      on("unfilter", () => one<HTMLButtonElement>("[data-do=show-every]").click(), blank);
    }
    grid.className = "evidence-grid cards-" + items.length + (a.historical ? " historic-ratio" : "");
    const used = new Set<string>();
    const counts = new Map<string, number>();
    items.forEach((item, i) => {
      const count = counts.get(item.camera) ?? 0;
      counts.set(item.camera, count + 1);
      const key = item.camera + "/" + count;
      used.add(key);
      const c = cards.get(key) ?? card(ws, grid, item.camera);
      cards.set(key, c);
      c.bind(item, i, at, pause, () => go(sec), analysis?.reports[sec]?.samples.get(item.camera));
    });
    for (const [key, c] of cards)
      if (!used.has(key)) {
        if (c.element.contains(document.activeElement)) toggle.focus({ preventScroll: true });
        c.dispose();
        cards.delete(key);
      }
  }

  function draw() {
    const sec = reportSecond(a.origin, ws.time);
    clock.textContent = ws.moment(ws.time, true);
    slider.value = String(Math.floor(ws.time - a.from));
    slider.setAttribute("aria-valuetext", clock.textContent);
    if (displayed !== sec) {
      displayed = sec;
      bind(sec);
    }
    const moving = transport.playing && direction.value === "1";
    for (const c of cards.values()) c.sync(moving, ws.speed);
    const measured = !moving && sameInstant(ws.time, a.origin + sec * 1000) && !snap.disabled;
    grid.dataset.phase = measured ? "sample" : "video";
  }
  const transport = new Transport((dt) => {
    if (document.hidden || document.querySelector("dialog[open]")) {
      pause();
      return false;
    }
    if (direction.value === "-1") {
      // Browser video does not portably play in reverse. Step explicitly between
      // recorded reports, never seek a moving decoder on every animation tick.
      back += dt * ws.speed;
      if (back < 1000) return true;
      back %= 1000;
      const n = Math.min(last, displayed - 1);
      if (n < first) {
        pause();
        return false;
      }
      ws.seek(a.origin + n * 1000);
      draw();
      if (n === first) {
        pause();
        return false;
      }
      return true;
    }
    const t = ws.time + ws.speed * dt;
    ws.seek(t);
    if (t >= a.to) {
      pause();
      return false;
    }
    draw();
    return true;
  });
  function controls() {
    const reverse = direction.value === "-1";
    toggle.innerHTML = transport.playing
      ? icon("pause") + "Pause"
      : icon("play") + (reverse ? "Step back" : "Play video");
    one("#sequence-hint").textContent = reverse
      ? "Backward steps through saved reports · no reverse video"
      : "Continuous video · 1 Hz ranks · boxes on samples only";
  }
  function pause() {
    transport.pause();
    for (const c of cards.values()) c.stop();
    controls();
    draw();
  }
  function seek(t: number) {
    ws.seek(t);
    pause();
  }
  function go(n?: number) {
    if (n !== undefined && n >= first && n <= last) seek(a.origin + 1000 * n);
  }
  function play() {
    if (transport.playing) {
      pause();
      return;
    }
    for (const c of cards.values()) c.stop();
    back = 0;
    if (direction.value === "1" && ws.time >= a.to - 1) ws.seek(a.from);
    else if (direction.value === "-1" && ws.time <= a.origin + first * 1000) ws.seek(a.to - 1);
    transport.play();
    controls();
  }
  function redraw() {
    rescan();
    const n = one("#skipped");
    n.hidden = !ws.hideEmpty;
    n.textContent = empty.size + " skipped by arrows";
    one<HTMLInputElement>("#floor").value = String(ws.floor ?? "");
    one<HTMLSelectElement>("#limit").value = String(ws.k);
    one<HTMLInputElement>("#hide-empty").checked = ws.hideEmpty;
    for (const c of cards.values()) c.stop();
    displayed = NaN;
    draw();
  }
  wireFilters(ws, root, redraw);
  rate.onchange = () => {
    ws.speed = Number(rate.value);
    draw();
  };
  direction.onchange = () => {
    ws.reportDirection = direction.value;
    pause();
  };
  on("play-reports", play);
  on("prev", () => go(adjacent(-1)));
  on("next", () => go(adjacent(1)));
  on("snap", () => go(displayed));
  on("wall", () => {
    ws.resumePlayback = transport.playing && direction.value === "1";
    ws.evidence = false;
    ws.focus = false;
    ws.refresh();
  });
  on("review", () => ws.go("review"));
  jump.onfocus = pause;
  jump.onchange = () => {
    if (jump.checkValidity()) go(jump.valueAsNumber);
    else jump.value = snap.disabled ? "" : String(displayed);
  };
  slider.oninput = () => seek(a.from + slider.valueAsNumber);
  const onKey = (ev: KeyboardEvent) => {
    if (
      (ev.target as Element).closest("button,input,textarea,dialog,select") ||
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
    if (ev.key === "ArrowLeft" || ev.key === "ArrowRight") {
      ev.preventDefault();
      const sign = ev.key === "ArrowLeft" ? -1 : 1;
      if (ev.shiftKey) seek(ws.time + 100 * sign);
      else go(adjacent(sign));
    }
  };
  const blur = () => {
    if (document.hidden) pause();
  };
  document.addEventListener("visibilitychange", blur);
  document.addEventListener("keydown", onKey);
  if (ws.resumePlayback) {
    ws.resumePlayback = false;
    direction.value = ws.reportDirection = "1";
    play();
  } else pause();
  return () => {
    document.removeEventListener("visibilitychange", blur);
    document.removeEventListener("keydown", onKey);
    dispose();
    transport.pause();
    for (const c of cards.values()) c.dispose();
  };
}

import { findSegment } from "./archive.js";
import { reportSecond } from "./clock.js";
import { Player, screen, Transport } from "./media.js";
import {
  filters,
  displayControls,
  wireFilters,
  reason,
  filterSummary,
  reportStatus,
} from "./filters.js";
import { btn, icon, one, on, e } from "./ui.js";
import { type Workspace, heading, wireGroups } from "./workspace.js";

export function playbackModes(evidence: boolean, available = true) {
  return `<div class="row modes" role="group" aria-label="Archived playback">
 <button data-do="wall" aria-pressed="${!evidence}">${icon("grid", 16)}Camera wall</button>
 <button data-do="evidence" ${available ? "" : 'disabled title="No prepared reports"'} aria-pressed="${evidence}">${icon("branch", 16)}Top-K evidence</button></div>`;
}

/** Discrete recorded snapshots follow the source timeline. Each clip is independent.
 * A held report always decodes its own measured instant, never a moving-frame overlay. */
function reportCards(ws: Workspace, root: HTMLElement, pauseSequence: () => void) {
  const a = ws.data!,
    q = ws.current!,
    r = q.reports[ws.cursor],
    items = ws.displayed,
    at = ws.reportTime;
  const state = r.state === "unknown" ? "Unknown · Engine abstained" : reportStatus(r, items);
  root.innerHTML = `<div class="row wrap evidence-title">
 <h2>${items.length} of ${r.suggestions.length} candidates</h2><span class="badge ${r.state === "unknown" ? "amber" : ""}">${state}</span>
 <span class="small">Measured at <b class="mono" id="stamp">${ws.moment(at, true)}</b> · f${r.frame}</span>${filterSummary(ws, r)}</div>
 <section class="evidence-grid cards-${items.length}" aria-label="Recorded candidate clips">
 ${items
   .map(
     (b, i) => `<article class="panel measured-card" data-rank="${b.rank}">
 <div class="row between wrap"><h2>${e(ws.name(b.camera))}</h2><span class="rank-tag">Rank ${b.rank} · score <span class="mono" title="${b.score}">${b.score}</span></span></div>
 <div id="measured-${i}">${screen}</div>
 <div class="row wrap between"><span class="mono" id="clip-stamp-${i}">${ws.moment(at, true)}</span>
 <div class="row">${btn("clip", "Play clip", "play", "", false, `data-index="${i}" disabled`)}${btn("inspect-card", "Inspect", "right", "plain", false, `data-index="${i}" aria-label="Inspect rank ${b.rank}"`)}</div></div></article>`,
   )
   .join("")}
 ${items.length ? "" : `<div class="panel room-panel"><h2>${r.suggestions.length ? "No visible branches" : "No branches"}</h2><p>${reason(r, 0)}</p>${r.suggestions.length ? btn("unfilter", "Clear filters", "sliders") : ""}</div>`}
 </section>`;
  const stops: (() => void)[] = [];
  const clips = items.map((b, i) => {
    const el = one("#measured-" + i),
      clock = one("#clip-stamp-" + i),
      button = one<HTMLButtonElement>(`[data-do=clip][data-index="${i}"]`);
    const p = new Player(el, a, b.camera),
      segment = findSegment(a.lanes.get(b.camera), at);
    p.mark(b, q, at);
    p.show(at);
    const observer = new MutationObserver(() => {
      button.disabled = !segment || (!transport.playing && el.dataset.signal !== "ready");
    });
    observer.observe(el, { attributes: true, attributeFilter: ["data-signal"] });
    let time = at;
    const transport = new Transport((dt) => {
      time += dt;
      if (!segment || time >= Math.min(at + 1000, segment.end) || document.hidden) {
        reset();
        return false;
      }
      p.show(time, true);
      clock.textContent = ws.moment(time, true);
      return true;
    });
    function reset() {
      transport.pause();
      button.innerHTML = icon("play") + "Play clip";
      p.show(at);
      clock.textContent = ws.moment(at, true);
    }
    button.onclick = () => {
      if (!segment) return;
      pauseSequence();
      if (transport.playing) {
        reset();
        return;
      }
      time = Math.max(at - 1000, segment.start);
      button.innerHTML = icon("pause") + "Back to frame";
      transport.play();
    };
    stops.push(() => {
      if (transport.playing) reset();
    });
    return () => {
      observer.disconnect();
      transport.pause();
      p.destroy();
    };
  });

  on(
    "inspect-card",
    (el) => {
      ws.rank = items[Number(el.dataset.index)].rank;
      ws.go("review");
    },
    root,
  );
  on(
    "unfilter",
    () => {
      ws.showEveryBranch();
      ws.refresh();
    },
    root,
  );
  return { stop: () => stops.forEach((s) => s()), dispose: () => clips.forEach((drop) => drop()) };
}

export function evidence(ws: Workspace, root: HTMLElement) {
  const a = ws.data!,
    q = ws.current!,
    last = q.reports.length - 1;
  root.innerHTML =
    heading(ws, "Archived playback", filters(ws)) +
    `<div class="row between wrap playback-tools">
 ${playbackModes(true)}
 <div class="row wrap">
 ${btn("prev", "Previous report", "left", "", true)}
 <label class="row small">Report <input aria-label="Jump to report second" type="number" id="evidence-second" min="0" max="${last}" value="${ws.cursor}"></label>
 ${btn("next", "Next report", "right", "", true)}
 </div>${btn("review", "Review branches", "branch", "primary")}</div>
 <section class="panel sequence" aria-label="Recorded report timeline">
 <div class="row wrap between">
 <div class="row wrap">
 ${btn("play-reports", "Play reports", "play", "primary")}
 <select aria-label="Report direction" id="report-direction"><option value="1">Forward</option><option value="-1">Backward</option></select>
 <select aria-label="Report playback speed" id="report-speed"><option value=".5">0.5×</option><option value="1" selected>1×</option><option value="2">2×</option></select>
 </div>
 <span class="row"><span class="stamp" id="sequence-time"></span><small>/ ${ws.moment(a.to, true)}</small></span>
 <small>1 Hz snapshots · Boxes appear only on measured frames.</small>
 </div>
 <input type="range" id="report-seek" aria-label="Seek saved evidence" min="0" max="${a.to - a.from - 1}" step="1">
 </section>` +
    displayControls(ws) +
    `<div id="report-cards"></div>`;
  const dispose = wireGroups(ws);
  wireFilters(ws, root);
  const target = one("#report-cards"),
    jump = one<HTMLInputElement>("#evidence-second"),
    toggle = one<HTMLButtonElement>("[data-do=play-reports]"),
    clock = one("#sequence-time"),
    slider = one<HTMLInputElement>("#report-seek");
  const direction = one<HTMLSelectElement>("#report-direction"),
    rate = one<HTMLSelectElement>("#report-speed");
  direction.value = ws.reportDirection;
  rate.value = ws.reportSpeed;
  direction.onchange = () => {
    ws.reportDirection = direction.value;
  };
  rate.onchange = () => {
    ws.reportSpeed = rate.value;
  };
  const prev = one<HTMLButtonElement>("[data-do=prev]"),
    next = one<HTMLButtonElement>("[data-do=next]"),
    review = one<HTMLButtonElement>("[data-do=review]");
  let displayed = -1,
    content: ReturnType<typeof reportCards> | undefined;
  const transport = new Transport((dt) => {
    const raw = ws.time + Number(direction.value) * Number(rate.value) * dt;
    ws.seek(raw);
    draw();
    if (
      document.hidden ||
      document.querySelector("dialog[open]") ||
      (direction.value === "1" ? raw >= a.to : raw <= a.from)
    ) {
      pause();
      return false;
    }
    return true;
  });
  function pause() {
    transport.pause();
    toggle.innerHTML = icon("play") + "Play reports";
  }
  function draw() {
    const sec = reportSecond(a.origin, ws.time);
    clock.textContent = ws.moment(ws.time, true);
    slider.value = String(Math.floor(ws.time - a.from));
    slider.setAttribute("aria-valuetext", clock.textContent);
    if (sec === displayed) return;
    content?.dispose();
    content = undefined;
    displayed = sec;
    const tail = sec > last;
    if (ws.cursor !== sec) ws.rank = 1;
    ws.cursor = Math.min(sec, last);
    jump.value = tail ? "" : String(sec);
    const nav = ws.reportNavigation;
    prev.disabled = tail ? nav.empty.has(last) && nav.prev === undefined : nav.prev === undefined;
    next.disabled = tail || nav.next === undefined;
    review.disabled = tail;
    if (tail) {
      target.innerHTML = `<div class="panel room-panel"><h2>End of saved reports</h2><p>The last report was at ${last} s. The recording continues to ${a.to / 1000} s. Switch to Camera wall to see the remaining video.</p></div>`;
    } else content = reportCards(ws, target, pause);
  }
  function go(n?: number) {
    if (n === undefined || !q.reports[n]) return;
    pause();
    content?.stop();
    ws.seek(a.origin + 1000 * n);
    draw();
  }
  function play() {
    if (transport.playing) {
      pause();
      return;
    }
    content?.stop();
    if (direction.value === "1" && ws.time >= a.to - 1) ws.seek(a.from);
    else if (direction.value === "-1" && ws.time <= a.from) ws.seek(a.to - 1);
    toggle.innerHTML = icon("pause") + "Pause reports";
    transport.play();
  }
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
      (ev.key === "ArrowLeft" ? prev : next).click();
    }
  };
  const blur = () => {
    if (document.hidden) {
      pause();
      content?.stop();
    }
  };
  document.addEventListener("visibilitychange", blur);
  document.addEventListener("keydown", onKey);
  on("play-reports", play);
  on("prev", () =>
    go(displayed > last && !ws.reportNavigation.empty.has(last) ? last : ws.reportNavigation.prev),
  );
  on("next", () => go(ws.reportNavigation.next));
  jump.onfocus = pause;
  jump.onchange = () => {
    if (jump.checkValidity()) go(jump.valueAsNumber);
  };
  slider.oninput = () => {
    pause();
    content?.stop();
    ws.seek(a.from + slider.valueAsNumber);
    draw();
  };
  on("wall", () => {
    ws.evidence = false;
    ws.focus = false;
    ws.refresh();
  });
  on("review", () => ws.go("review"));
  draw();
  return () => {
    document.removeEventListener("visibilitychange", blur);
    document.removeEventListener("keydown", onKey);
    dispose();
    transport.pause();
    content?.dispose();
  };
}

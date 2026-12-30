import { compare } from "./compare.js";
import { frameTime, SOURCE_FPS } from "./clock.js";
import { excerptRange, findSegment } from "./archive.js";
import { check, int, list, record } from "./data.js";
import { Player, screen, Transport } from "./media.js";
import { roomRelation } from "./rooms.js";
import { linkSummary } from "./plan.js";
import {
  type Query,
  type Report,
  type Suggestion,
  branches,
  queryKey,
  validateRuling,
  type Ruling,
} from "./search.js";
import { labelScore, btn, one, all, on, e, icon, empty, modal, toast, download } from "./ui.js";
import { type Workspace, heading, wireGroups } from "./workspace.js";
import { filters, reason, reportStatus, statuses, displayControls, wireFilters } from "./filters.js";

function summary(q: Query, report: Report) {
  if (q.local)
    return `<details class="evidence"><summary>${icon("info", 16)}How to read this result</summary>
  <p>${q.method === "color_cosine" ? "Color similarity compares four RGB histograms. Background, shadows or lighting can dominate a region." : "Cosine similarity compares supplied object descriptors. Boxes without descriptors are skipped."} Each measured region is compared with the same reference. No temporal links, calibrated cutoff or identity decision.</p>
  <p>Scores are separate from the original measurement. Up to five alternatives are saved per second. Min score filters that saved order. The reference second is excluded.</p>
  <p>Reference file frame ${q.seed.frame} · PTS ${(q.seed.sample!.ptsUs / 1e6).toFixed(6)} s</p></details>`;
  const d = report.decision;
  return `<details class="evidence">
    <summary>${icon("info", 16)}How to read this result</summary>
    <div><p>${q.method === "cart_rgb" ? "Cart color cosine similarity on decoded pixels. Scores close to 1 mean similar paint. No calibrated confidence or identity inference." : "Rank scores order this method’s measured boxes. They are not identity probabilities."}</p>
    <p>The original ${e(q.policy)} cutoff is <b>${e(q.cutoff)}</b>. ${d ? "It applies to the first-box forecast." : "The UI minimum only filters scores for display."} Editing a route or hiding a camera never changes the result.</p>
    ${
      d
        ? `<p>Benchmark forecasts for the original report</p>
    <dl><dt>First box correct</dt><dd>${labelScore(d.first_correct)}</dd><dt>Other eligible box</dt><dd>${labelScore(d.other_eligible)}</dd>
    <dt>No eligible proposal</dt><dd>${labelScore(d.no_eligible)}</dd></dl>
    <p>Estimated on a specific benchmark. A missing eligible proposal does not establish physical absence.</p>`
        : ""
    }
    <p>Frame ${report.frame} · reference frame ${q.seed.frame} · 30 fps · ${q.width} × ${q.height}px</p></div></details>`;
}

function graph(
  ws: Workspace,
  q: Query,
  r: Report,
  items: Suggestion[],
  nav: Workspace["reportNavigation"],
  selected?: Suggestion,
) {
  const missing = reason(r, items.length);
  const seed = q.seed;
  const manual = ws.rulings.get(r.second);
  const paths = items.map((_, i) => {
    const y = (100 * (i + 0.5)) / items.length;
    return `<path d="M0 50H20 C55 50 45 ${y} 78 ${y} H100" class="${items[i] === selected ? "selected" : ""}" vector-effect="non-scaling-stroke"/>`;
  });
  const linkStatus = r.state === "unknown" ? "uncertain" : "";
  return `<section class="panel branch-panel">
    <div class="report-heading row between wrap"><div class="row">
      <span class="stamp">${ws.moment(ws.reportTime)}</span><span class="unit">${ws.clockType}</span>
      <span class="badge ${r.state === "unknown" ? "amber" : r.state === "returned" ? "teal" : ""}">${reportStatus(r, items)}</span>
    </div><span class="row pager">
      ${btn("prev", "Previous report", "left", "", true, nav.prev === undefined ? "disabled" : "")}
      <span>Report ${r.second}${r.frame === undefined ? "" : ` · f${r.frame}`}</span>
      ${btn("next", "Next report", "right", "", true, nav.next === undefined ? "disabled" : "")}
    </span></div>
    <div class="branch-labels"><span>Reference</span><span>${items.length} of ${r.suggestions.length} candidates</span></div>
    <div class="branch-grid">
      <div class="seed-card">
        <div id="seed-screen">${screen}</div>
        <div class="seed-meta"><div class="row between"><b>${e(ws.name(seed.camera))}</b><span class="id-tag">${e(seed.camera)}</span></div>
        <div class="row between"><span class="mono">${ws.moment(ws.seedTime, true)}</span>
        ${btn("open-seed", "View reference in playback", "play", "plain", true, ws.data!.segments.length ? "" : "disabled")}</div>
        ${seed.sample ? `<small>File frame ${seed.frame} · PTS ${(seed.sample.ptsUs / 1e6).toFixed(6)} s</small>` : ""}</div>
      </div>
      <svg class="wires ${linkStatus}" aria-hidden="true" viewBox="0 0 100 100" preserveAspectRatio="none">${paths.join("")}</svg>
      <div class="branches">
        ${
          missing
            ? `<div class="nothing">${icon("branch", 28)}<b>${r.suggestions.length ? "No visible branches" : "No branches"}</b><p>${missing}</p>
        ${r.suggestions.length ? btn("unfilter", "Clear filters", "sliders") : ""}</div>`
            : ""
        }
        ${items
          .map(
            (
              b,
              i,
            ) => `<button data-do="inspect" aria-label="Inspect rank ${b.rank}, ${e(ws.name(b.camera))}" data-rank="${b.rank}" class="branch ${selected === b ? "active" : ""}" aria-pressed="${selected === b}">
          <span class="node-pic" data-node="${i}">${screen}</span>
          <span class="branch-meta">
            <span class="row between"><small>RANK ${b.rank}</small>${manual?.rank === b.rank ? `<small>${manual.action === "keep" ? "Kept" : "Rejected"}</small>` : ""}</span>
            <b class="ellipsis">${e(ws.name(b.camera))}</b>
            <span class="score" title="${b.score}">${labelScore(b.score)} <small>${q.local ? "similarity" : "score"}</small></span>
          </span>
          ${icon("right", 16)}
        </button>`,
          )
          .join("")}
      </div>
    </div>
    <div class="branch-footer">
      <span class="row wrap">${icon("branch", 16)}${q.local ? (q.method === "color_cosine" ? "Color similarity" : "Descriptor similarity") : q.method === "cart_rgb" ? "Cart color similarity" : e(q.method)} · ${q.mode === "retrospective" ? "Retrospective" : "Prefix replay"}</span>
      <span>${q.local ? "Manual review only" : r.state === "unknown" ? "Engine abstained" : "Scores are not identity probabilities"}</span>
    </div>
  </section>`;
}

function actionText(ws: Workspace, q: Query, note: Ruling) {
  if (note.action === "unresolved") return "Unresolved";
  const box = q.reports[note.second].suggestions[note.rank! - 1];
  return `${note.action === "keep" ? "Kept" : "Rejected"} #${note.rank} · ${ws.name(box.camera)}`;
}

function inspector(ws: Workspace, q: Query, r: Report, item?: Suggestion) {
  const decision = ws.rulings.get(r.second);
  const a = ws.data!;
  const within = a.segments.length && ws.reportTime >= a.from && ws.reportTime < a.to;
  const actionable = r.state === "unknown" || r.state === "returned";
  const delta = r.frame === undefined ? r.second - q.seed.second : (r.frame - q.seed.frame) / SOURCE_FPS;
  const status = item
    ? a.full025
      ? roomRelation(item.camera, q.seed.camera)
      : linkSummary(
          ws.plan,
          delta < 0 ? item.camera : q.seed.camera,
          delta < 0 ? q.seed.camera : item.camera,
        )
    : "";
  return `<aside class="panel inspect">
    <div class="row between wrap"><h2>${item ? `Inspect rank ${item.rank}` : "Evidence"}</h2>
      <div class="row">${item ? btn("compare", "Compare", "swap", "plain", false, "disabled") : ""}
      ${btn("multiview", a.full025 ? "Evidence frames" : "Playback", "grid", "plain", false, within ? "" : "disabled")}</div></div>
    ${
      item
        ? `<div class="preview">
      <div id="sample-screen">${screen}</div>
      <span class="overlay-btn preview-tag">${e(ws.name(item.camera))}</span>
      <div class="preview-controls"><span class="mono" id="preview-stamp">${ws.moment(ws.reportTime, true)}</span>
        ${btn("snippet", "Play snippet", "play", "overlay-btn", false, findSegment(a.lanes.get(item.camera), ws.reportTime) ? "" : "disabled")}</div>
      </div>
      <div class="row between small">
        <span class="row" title="Diagram context only">${icon("link", 15)}${e(status)}</span>
        <span class="mono">${delta >= 0 ? "+" : ""}${Number(delta.toFixed(3))} s</span></div>
        ${item.sample ? `<div class="small sample-meta">File frame ${item.sample.frame} · PTS ${(item.sample.ptsUs / 1e6).toFixed(6)} s · ${q.local?.measurement === "luma-change" ? "Changed fraction" : "Detector score"} ${item.measurementScore!.toFixed(4)}</div>` : ""}
        <div id="media-note" class="small muted" role="status"></div>`
        : `<p class="info-text">${actionable ? "You can leave this report open or mark it unresolved. Neither action changes the recorded result." : "This second is excluded from manual decisions. Select a different report to continue."}</p>`
    }
    ${
      actionable
        ? `<div class="manual">
      <div class="row between"><h3>Manual review</h3>
       ${decision ? `<span class="badge teal" id="saved-ruling" tabindex="-1">${e(actionText(ws, q, decision))}</span>` : ""}</div>
      <label class="note"><span class="sr-only">Review note</span><input id="note" placeholder="Add a note (optional)" maxlength="500" value="${e(ws.drafts.get(q)?.get(r.second) ?? decision?.note ?? "")}"></label>
      <div class="row vote">
        ${item ? btn("keep", "Keep", "check", "primary", false, "disabled") + btn("reject", "Reject", "close", "", false, "disabled") : ""}
        ${btn("unresolved", "Unresolved", "help")}
      </div>
      <small>One decision per report · saved in this tab only.</small>
    </div>`
        : ""
    }
    ${item && ws.data?.seeds?.has(`${item.camera}/${r.second}`) ? btn("reseed", "Explore as reference", "crosshair", "plain", false, "disabled") : ""}
    ${summary(q, r)}
  </aside>`;
}

function strip(ws: Workspace, q: Query, r: Report, nav: Workspace["reportNavigation"]) {
  const total = q.reports.length;
  const width = window.matchMedia("(max-width: 630px)").matches ? 8 : 24;
  const start = Math.floor(r.second / width) * width;
  return `<section class="panel report-strip">
    <div class="row between wrap">
      <div class="row wrap"><h2>Reports</h2><span class="small muted">${ws.rulings.size} reviewed · ${total} seconds</span>${excerptRange(ws.data!) ? `<span class="small muted">${excerptRange(ws.data!)}</span>` : ""}</div>
      <div class="row wrap strip-actions">
        ${q.offered !== undefined ? btn("offer", "Suggested review", "pin", "plain") : ""}
        ${btn("undo", "Undo", "undo", "plain", false, ws.edits.get(q)?.length ? "" : "disabled")}
        ${btn("log", "Review log", "list", "")}
        ${btn("change", "Next change", "branch", "", false, nav.change === undefined ? "disabled" : 'title="Next change in engine state or leading camera"')}
        ${btn("pending", "Next open", "skip", "")}
      </div>
    </div>
    <div class="report-ticks">
      ${q.reports
        .slice(start, start + width)
        .map((t) => {
          const note = ws.rulings.get(t.second);
          return `<button class="tick ${t.state} ${note ? "decided" : ""} ${nav.empty.has(t.second) ? "skipped" : ""}" data-do="jump" data-index="${t.second}" aria-current="${t.second === r.second}" aria-label="Report ${t.second}, ${statuses[t.state]}${nav.empty.has(t.second) ? ", skipped by arrows" : ""}${note ? ", " + e(actionText(ws, q, note)) : ""}" title="${ws.moment(ws.data!.origin + t.second * 1000)} · ${statuses[t.state]}">
          <span>${String(t.second).padStart(2, "0")}</span><i></i>
        </button>`;
        })
        .join("")}
    </div>
    <div class="row between wrap legend-row">
      <div class="row wrap legend">
        <span class="seed"><i></i>Reference</span><span class="returned"><i></i>Returned</span><span class="unknown"><i></i>Unknown</span><span class="decided"><i></i>Reviewed</span>
      </div>
      ${ws.hideEmpty ? "<small>Dimmed reports stay on the timeline. Click or jump to any second.</small>" : ""}
      ${total > width ? `<label class="row small">Jump to second <input aria-label="Jump to report second" id="jump-to" type="number" min="0" max="${total - 1}" value="${r.second}"></label>` : "<small>Elapsed seconds · 1 Hz</small>"}
    </div>
  </section>`;
}

async function log(ws: Workspace, q: Query, go: (n: number) => void) {
  const notes = [...ws.rulings.values()].sort((a, b) => a.second - b.second);
  const digest = await queryKey(q);
  if (ws.current !== q || ws.page !== "review") return;
  const dlg = modal(
    "Review log",
    `<p>Decisions are local annotations for this exact result. Save them before reloading or switching archives. Keep the file private.</p>
    <div class="log">${
      notes
        .map(
          (n) => `<button data-do="log-time" data-index="${n.second}">
      <span>${ws.moment(ws.data!.origin + n.second * 1000)}</span><b>${e(actionText(ws, q, n))}</b>
      <small>${e(n.note)}</small></button>`,
        )
        .join("") || "<p>No decisions yet.</p>"
    }</div>
    ${btn("export-log", "Save review JSON", "download", "", false, notes.length ? "" : "disabled")}
    <hr><label>Restore from a local review file<input name="file" type="file" accept=".json" required></label>
    <p>Restoring replaces this result’s decisions. You can undo the change.</p>`,
    "Restore",
    async (data, active) => {
      const file = data.get("file");
      check(file instanceof File && file.size < 4000000, "Choose a review file under 4 MB");
      const json = record(JSON.parse(await file.text()), "review log");
      if (!active()) return;
      check(json.version === 1 && json.query === digest, "This log belongs to a different search");
      const next = new Map<number, Ruling>();
      for (const row of list(json.decisions, "decisions", q.reports.length)) {
        const note = validateRuling(row, q);
        check(!next.has(note.second), "Duplicate decision time");
        next.set(note.second, note);
      }
      const history = ws.edits.get(q) ?? [];
      ws.edits.set(q, [...history.slice(-49), new Map(ws.rulings)]);
      ws.reviews.set(q, next);
      ws.drafts.delete(q);
      ws.refresh();
      toast("Restored manual decisions");
    },
  );
  on(
    "export-log",
    () => download("review.viewbraid.json", { version: 1, query: digest, decisions: notes }),
    dlg,
  );
  on(
    "log-time",
    (el) => {
      dlg.close();
      go(Number(el.dataset.index));
    },
    dlg,
  );
}

function referenceHistory(ws: Workspace, q: Query) {
  if (!ws.prior.length) return "";
  const name = (source: Query) =>
    `${ws.name(source.seed.camera)} · ${ws.moment(frameTime(ws.data!.origin, source.seed.frame), true)}`;
  const previous = ws.prior
    .map(
      ({ query }, i) =>
        `<button class="text" data-do="history" data-index="${i}" aria-label="Return to ${e(name(query))}">${e(name(query))}</button>`,
    )
    .slice(-4);
  return `<div class="row wrap history"><b>Reference history</b>${previous.join(icon("right", 14))}${icon("right", 14)}<span>${e(name(q))}</span></div>`;
}
export function review(ws: Workspace, root: HTMLElement) {
  const q = ws.current,
    a = ws.data;
  if (a?.analysis && !q) {
    root.innerHTML =
      heading(ws, "Review", "") +
      empty(
        "Local measurements",
        "Select a recorded box on the paused wall to save a reference selection. Run studio.reference locally and reopen the folder to review its comparisons.",
        btn("measured", "View measurements", "branch", "primary"),
      );
    on("measured", () => {
      ws.evidence = true;
      ws.go("playback");
    });
    return;
  }
  if (!q || !a) {
    root.innerHTML =
      heading(ws, "Review", "") +
      empty(
        a?.historical ? "Playback only" : "No search results",
        a?.historical
          ? "This session contains recorded video only. There are no saved reports or decisions to review."
          : "Load a saved search JSON from Archive. Opening a recording does not run a detector.",
        btn("archive", "Open archive", "archive", "primary"),
        "branch",
      );
    on("archive", () => ws.go("archive"));
    return;
  }
  const r = q.reports[ws.cursor];
  const nav = ws.reportNavigation;
  const items = ws.displayed;
  const item = items.find((b) => b.rank === ws.rank) ?? items[0];
  root.innerHTML =
    heading(ws, "Review", filters(ws)) +
    referenceHistory(ws, q) +
    displayControls(ws, r, nav) +
    `<div class="review-layout">${graph(ws, q, r, items, nav, item)}${inspector(ws, q, r, item)}</div>${strip(ws, q, r, nav)}`;
  const dispose = wireGroups(ws);
  const players: Player[] = [];
  function still(selector: string, box: Suggestion | Query["seed"], time: number) {
    const player = new Player(one(selector), a!, box.camera);
    players.push(player);
    player.show(time);
    player.mark(box, q, time);
    return player;
  }
  still("#seed-screen", q.seed, ws.seedTime);
  items.forEach((b, i) => still(`[data-node="${i}"]`, b, ws.reportTime));
  const clip = item ? still("#sample-screen", item, ws.reportTime) : undefined;
  const at = ws.reportTime;
  const moment = one("#seed-screen");
  let delay = 0;
  let previewEnd = 1000;
  const transport = new Transport((dt) => {
    delay += dt;
    if (delay >= previewEnd) {
      stop();
      return false;
    }
    clip?.show(at + delay, true);
    one("#preview-stamp").textContent = ws.moment(at + delay, true);
    return true;
  });
  const verified = () => {
    if (!item) return;
    const ready =
      !transport.playing &&
      [moment, one("#sample-screen")].every(
        (el) => el.dataset.signal === "ready" && el.querySelector(".overlay:not([hidden]) rect"),
      );
    for (const b of all<HTMLButtonElement>(
      "[data-do=keep],[data-do=reject],[data-do=reseed],[data-do=compare]",
    ))
      b.disabled = !ready;
    // Keep one line in the inspector so the timeline below doesn't move under the pointer.
    const note = one("#media-note");
    const message = ready
      ? "Both frames ready for review."
      : transport.playing
        ? "Decide on the report frame."
        : "Keep and reject need both frames.";
    if (note.textContent !== message) note.textContent = message;
  };
  const observer = new MutationObserver(verified);
  if (item) {
    for (const target of [moment, one("#sample-screen")])
      observer.observe(target, {
        attributes: true,
        subtree: true,
        attributeFilter: ["data-signal", "hidden"],
      });
    verified();
  }
  function stop() {
    transport.pause();
    clip?.show(at);
    one("#preview-stamp").textContent = ws.moment(at, true);
    one("[data-do=snippet]").innerHTML = icon("play") + "Play snippet";
    verified();
  }
  on("compare", () => {
    if (item) compare(ws, q, item);
  });
  on("snippet", (el) => {
    if (transport.playing) {
      stop();
      return;
    }
    const lane = a.lanes.get(item!.camera);
    const seg = findSegment(lane, at);
    if (!seg) {
      toast("No recording at this report");
      return;
    }
    delay = -Math.min(1000, at - seg.start);
    previewEnd = Math.min(1000, seg.end - at);
    el.innerHTML = icon("pause") + "Back to report";
    transport.play();
    verified();
  });
  const endPreview = () => {
    if (document.hidden && transport.playing) stop();
  };
  document.addEventListener("visibilitychange", endPreview);
  const go = (t: number) => {
    const control = document.activeElement as HTMLElement | null;
    const action = control?.dataset.do;
    const selector =
      control?.id === "jump-to"
        ? "#jump-to"
        : action && ["next", "prev", "pending", "change", "offer"].includes(action)
          ? `[data-do="${action}"]:enabled`
          : undefined;
    ws.cursor = int(t, "report", 0, q.reports.length - 1);
    ws.rank = 1;
    ws.refresh();
    (
      (selector && root.querySelector<HTMLElement>(selector)) ||
      one<HTMLElement>('.tick[aria-current="true"]', root)
    ).focus({ preventScroll: true });
  };
  const focusRefresh = (sel: string) => {
    ws.refresh();
    root.querySelector<HTMLElement>(sel)?.focus({ preventScroll: true });
  };
  on("inspect", (el) => {
    ws.rank = Number(el.dataset.rank);
    focusRefresh(`[data-rank="${ws.rank}"]`);
  });
  wireFilters(ws, root);
  on("jump", (el) => {
    go(Number(el.dataset.index));
  });
  const jump = root.querySelector<HTMLInputElement>("#jump-to");
  if (jump)
    jump.onchange = () => {
      if (jump.checkValidity() && jump.value) go(jump.valueAsNumber);
      else {
        jump.value = String(ws.cursor);
        toast(`Choose a whole report second from 0 to ${q.reports.length - 1}.`);
      }
    };
  const noteInput = root.querySelector<HTMLInputElement>("#note");
  if (noteInput)
    noteInput.oninput = () => {
      const draft = ws.drafts.get(q) ?? new Map();
      draft.set(r.second, noteInput.value);
      ws.drafts.set(q, draft);
    };
  on("change", () => {
    const next = nav.change;
    if (next !== undefined) go(next);
  });
  on("reseed", () => {
    if (!item) return;
    const next = a.seeds?.get(`${item.camera}/${r.second}`);
    if (!next) return;
    const crossing = next.reports.find(
      (row) =>
        row.second > r.second && row.state === "returned" && row.suggestions[0].camera !== item.camera,
    );
    ws.setQuery(next, crossing?.second);
    ws.selected = item.camera;
    ws.refresh();
  });
  on("history", (button) => {
    const i = Number(button.dataset.index),
      prev = ws.prior[i];
    ws.prior.length = i;
    ws.current = prev.query;
    ws.cursor = prev.second;
    ws.rank = prev.rank;
    ws.floor = prev.floor;
    ws.k = prev.k;
    ws.hideEmpty = prev.hideEmpty;
    ws.selected = prev.query.seed.camera;
    ws.refresh();
  });
  on("next", () => {
    if (nav.next !== undefined) go(nav.next);
  });
  on("prev", () => {
    if (nav.prev !== undefined) go(nav.prev);
  });
  on("offer", () => go(q.offered!));
  on("pending", () => {
    const other = [...q.reports.slice(r.second + 1), ...q.reports.slice(0, r.second)];
    const next = other.find(
      (v) => !ws.rulings.has(v.second) && branches(v, ws.visible, ws.k, ws.floor).length,
    );
    if (next) go(next.second);
    else toast("No other open reports with visible candidates");
  });
  const open = (time: number, key?: string) => {
    if (time < a.from || time >= a.to) {
      toast("Report falls outside the recording range");
      return;
    }
    if (key) {
      ws.selected = key;
      ws.visible.add(key);
    }
    ws.focus = false;
    ws.seek(time);
    ws.go("playback");
  };
  on("multiview", () => ws.reportPlayback(item?.camera));
  on("open-seed", () => open(ws.seedTime, q.seed.camera));
  on("log", () => void log(ws, q, go));
  on("undo", () => {
    const old = ws.edits.get(q)?.pop();
    if (old) {
      ws.reviews.set(q, old);
      focusRefresh('.tick[aria-current="true"]');
      toast("Decision undone");
    }
  });
  for (const action of ["keep", "reject", "unresolved"] as const) {
    on(action, () => {
      const note = one<HTMLInputElement>("#note").value.trim();
      const ruling = validateRuling({ second: ws.cursor, action, rank: item?.rank, note }, q);
      ws.record(ruling);
      focusRefresh("#saved-ruling");
      toast(`${actionText(ws, q, ruling)} · saved in this tab`);
    });
  }
  const narrow = window.matchMedia("(max-width: 630px)");
  // A browser can signal a media query change during a full-page capture or zoom.
  // Avoid dropping the decoder state unless the number of visible ticks actually changes.
  const wasNarrow = narrow.matches;
  const onResize = () => {
    if (narrow.matches !== wasNarrow) ws.refresh();
  };
  narrow.addEventListener("change", onResize);
  return () => {
    document.removeEventListener("visibilitychange", endPreview);
    narrow.removeEventListener("change", onResize);
    dispose();
    observer.disconnect();
    transport.pause();
    players.forEach((p) => p.destroy());
  };
}

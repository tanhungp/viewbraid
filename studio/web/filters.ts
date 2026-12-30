import { change } from "./analysis.js";
import { type Report, type Suggestion, hiddenCounts } from "./search.js";
import { one, on, option, icon, toast } from "./ui.js";
import { type Workspace, groupControls, references, wireReferences, displayFloor } from "./workspace.js";

export const statuses: Record<Report["state"], string> = {
  seed: "Reference · excluded",
  unknown: "Unknown",
  returned: "Top result returned",
  reviewed: "Review · excluded",
  before_selection: "Before selection",
};
export function reason(report: Report, visible: number) {
  if (report.state === "seed") return "The report nearest the reference is never scored.";
  if (report.state === "before_selection") return "This prefix replay begins after the reference.";
  if (report.state === "reviewed") return "The extra selection was withheld from assisted scoring.";
  if (report.comparison?.missing) return report.comparison.missing;
  if (!report.suggestions.length) return "No measured proposals at this second. Presence is unknown.";
  if (!visible) return "The current filters hide every candidate. Lower Min score or show more cameras.";
  return "";
}

export function reportStatus(r: Report, items: Suggestion[]) {
  if (r.comparison)
    return r.suggestions.length
      ? `Manual review · ${r.comparison.compared} of ${r.comparison.total} boxes compared`
      : "No alternatives · unknown";
  return r.state === "returned" && !items.some((i) => i.rank === 1)
    ? "Returned · rank 1 hidden"
    : statuses[r.state];
}
export function filters(ws: Workspace, compact = false) {
  const controls = `${groupControls(ws)}
    <label class="constraint">Max branches<select id="limit" aria-label="Maximum branches">${[1, 2, 3, 4, 5].map((i) => option(String(i), String(i), ws.k === i)).join("")}</select></label>
    <label class="constraint">Min score<input id="floor" type="number" step="any" aria-label="Minimum rank score" aria-describedby="rank-explainer" placeholder="Any" value="${ws.floor ?? ""}"></label>`;
  if (!compact) return references(ws) + controls;
  return `${references(ws)}<button type="button" class="btn filter-toggle" data-do="filter-panel" aria-expanded="false" aria-controls="display-inputs display-settings">${icon("sliders", 15)}Filters<span id="active-filters"></span></button><div id="display-inputs" class="row wrap">${controls}</div>`;
}
export function filterSummary(ws: Workspace, r: Pick<Report, "suggestions">) {
  const h = hiddenCounts(r, ws.visible, ws.k, ws.floor);
  const reasons = [
    h.score ? `${h.score} below min` : "",
    h.camera ? `${h.camera} by camera` : "",
    h.limit ? `${h.limit} over limit` : "",
  ]
    .filter(Boolean)
    .join(" · ");
  return `<span class="filter-count" role="status"><b>${h.total} hidden</b>${reasons ? " · " + reasons : ""}</span>`;
}
export function displayControls(
  ws: Workspace,
  r?: Report,
  nav: { empty: Set<number> } = ws.reportNavigation,
) {
  return `<div id="display-settings" class="panel filter-bar row wrap between">
 <div class="row wrap"><span id="rank-explainer">${icon("sliders", 15)} Display only · ${ws.current?.local ? "Region similarity, uncalibrated. No identity decision." : ws.data?.analysis?.method === change ? "Min score is the changed pixel fraction (0–1)." : ws.data?.analysis ? "Detector scores are uncalibrated." : "Rank scores are uncalibrated."}</span>${r ? filterSummary(ws, r) : ""}</div>
 <div class="row wrap">
 ${ws.data?.full025 && ws.current?.method === "association" ? `<button class="text" data-do="preset">${displayFloor.toFixed(2)} preset</button>` : ""}
 <label class="inline" title="Skip reports without visible branches when navigating. Every second remains available below."><input type="checkbox" id="hide-empty" ${ws.hideEmpty ? "checked" : ""}>Hide empty reports</label>
 <span class="small" id="skipped" ${ws.hideEmpty ? "" : "hidden"}>${nav.empty.size} skipped by arrows</span>
 <button class="text" data-do="show-every" title="Show all cameras, remove the minimum and reset the limit to five">${ws.data?.analysis ? "Reset filters" : "Show all branches"}</button></div></div>`;
}

export function wireFilters(ws: Workspace, root: HTMLElement, redraw = ws.refresh) {
  const focusRefresh = (sel: string) => {
    redraw();
    root.querySelector<HTMLElement>(sel)?.focus({ preventScroll: true });
  };
  wireReferences(ws, root);
  on("filter-panel", (button) =>
    button.setAttribute("aria-expanded", String(button.getAttribute("aria-expanded") !== "true")),
  );
  one<HTMLSelectElement>("#limit").onchange = (ev) => {
    ws.k = Number((ev.target as HTMLSelectElement).value);
    focusRefresh("#limit");
  };
  one<HTMLInputElement>("#floor").onchange = (ev) => {
    const input = ev.target as HTMLInputElement;
    if (!input.validity.valid || (input.value && !Number.isFinite(input.valueAsNumber))) {
      input.value = String(ws.floor ?? "");
      toast("Enter a finite rank score or clear the field. Filter unchanged.");
      return;
    }
    ws.floor = input.value === "" ? null : input.valueAsNumber;
    focusRefresh("#floor");
  };
  const hide = root.querySelector<HTMLInputElement>("#hide-empty");
  if (hide)
    hide.onchange = () => {
      ws.hideEmpty = hide.checked;
      focusRefresh("#hide-empty");
    };
  function reset() {
    const groupsChanged = ws.visible.size !== ws.plan.cameras.length;
    ws.showEveryBranch();
    if (groupsChanged) {
      ws.refresh();
      root.querySelector<HTMLElement>("[data-do=show-every]")?.focus({ preventScroll: true });
    } else focusRefresh("[data-do=show-every]");
  }
  on("show-every", reset);
  on("preset", () => {
    ws.floor = displayFloor;
    focusRefresh("[data-do=preset]");
  });
  on("unfilter", reset);
}

import { diagram, doors, rooms } from "./rooms.js";
import { btn, e, on, icon } from "./ui.js";
import { type Workspace, heading } from "./workspace.js";

export function layout(ws: Workspace, root: HTMLElement) {
  const audit = ws.data?.coVisibility;
  const table = audit
    ? `<section class="panel room-panel co-visible">
  <div class="row wrap between"><h2>Co-visibility in ${e(ws.data!.recording)}</h2><span class="badge">Label audit · 1 Hz</span></div>
  <p>${audit.multi} of ${audit.total.toLocaleString("en-US")} labelled participant-seconds have two or more views. Each row counts seconds per participant labelled in both cameras. A three-view observation contributes to three pairs.</p>
  <div class="pair-grid">${audit.pairs.map(([pair, count]) => `<div><span>${e("C" + pair.replace("-", " + C"))}</span><b>${count}</b></div>`).join("")}</div>
  <p>Only pairs with observations are shown. Zero observations cannot rule out overlap. These counts describe the full recording across participants, independently of any search.</p>
  <small>Source · benchmarks/results/coverage.json · ${e(ws.data!.recording)} / seven</small></section>`
    : "";
  root.innerHTML =
    heading(ws, "Camera layout", btn("wall", "Playback", "grid")) +
    `<div class="layout-grid"><section class="panel room-panel">
  <div class="row between wrap"><h2>Room connections</h2><span class="badge teal">Documented · 5 doors</span></div>
  <p>Lines join areas with a direct doorway. The schematic omits scale, camera angles and travel direction.</p>
  <div class="room-map">${diagram(ws.selected)}</div>
  <p class="door-list">${doors.map((d) => `<span>${d.join(" – ")}</span>`).join("")}</p>
  <div class="room-note">${icon("info")}<div><b>Pairwise field of view unknown</b><p>The authors describe little or no overlap overall. A shared room or doorway cannot establish which pixels two cameras see in common. No pairwise calibration was supplied here.</p></div></div>
  <small>CHIRLA · Figure 1 and Capture Setup · doi:10.1038/s41597-025-06425-3</small>
 </section><div class="stack"><section class="panel room-panel">
  <h2>Open a room in Playback</h2>
  <p>Keep the same elapsed time. Camera groups also filter Review.</p>
  ${rooms.map((r) => `<button data-do="room" data-id="${r.id}" class="room-link row"><b>${r.name} ${r.id}</b><span>${r.cameras.map((c) => "C" + c).join(" · ")}</span>${icon("right")}</button>`).join("")}
  <button class="text" data-do="all-rooms">Show all cameras</button>
 </section>${table}</div></div>`;
  const show = (keys: string[]) => {
    ws.visible = new Set(keys);
    ws.selected = keys[0];
    ws.focus = false;
    ws.go("playback");
  };
  on("room", (b) => show(rooms.find((r) => r.id === b.dataset.id)!.cameras));
  on("all-rooms", () => show(ws.plan.cameras.map((c) => c.id)));
  on("wall", () => ws.go("playback"));
}

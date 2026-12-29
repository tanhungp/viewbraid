import { link } from "./connections.js";
import { colour } from "./drawing.js";
import { estimate, relationName } from "./plan.js";
import { btn, e, icon, one, all, on } from "./ui.js";
import { type Workspace } from "./workspace.js";

/** Layout only. Camera positions, calibration and measurements have no role in graph routing. */
export function network(ws: Workspace, root: HTMLElement) {
  const p = ws.plan;
  const columns = p.groups.map((g) => {
    const cams = p.cameras.filter((c) => c.group === g.id);
    return `<div class="net-group" style="--tint:${colour(p, g.id)}"><h3 class="row"><span></span>${e(g.name)}<small>${cams.length}</small></h3>${
      cams
        .map(
          (
            c,
          ) => `<button class="net-camera" data-do="node" data-camera="${c.id}" aria-pressed="false"><span class="net-icon">${icon("camera", 20)}</span>
  <span><b>${e(c.name)}</b><small>Camera ${e(c.id)}</small></span></button>`,
        )
        .join("") || "<p>Empty group</p>"
    }</div>`;
  });
  const nodes = p.links.map(
    (edge, i) => `<button data-do="open-edge" class="net-edge" data-index="${i}">
  <span class="row"><b>${e(ws.name(edge.from))}</b>${icon("arrow", 15)}<b>${e(ws.name(edge.to))}</b>${icon("edit", 15)}</span>
  <span class="row wrap"><span class="badge ${edge.coverage === "overlap" ? "teal" : edge.coverage === "gap" ? "amber" : ""}">${relationName(edge)}</span><small>${estimate(edge)}</small>${edge.regions ? `<small class="row">${icon("image", 14)}2 regions</small>` : ""}</span></button>`,
  );
  const first = p.cameras[0]?.id;
  root.insertAdjacentHTML(
    "beforeend",
    `<div class="editor-layout graph-layout">
 <section class="panel net-panel">
 <div class="row wrap between"><div class="row wrap">${btn("groups", "Groups", "layers", "plain")}${btn("connect", "Connect", "link", "", false, p.cameras.length < 2 ? "disabled" : "")}</div>
 ${btn("undo", "Undo", "undo", "plain", false, ws.history.length ? "" : "disabled")}</div>
 <div class="net-instruction row wrap between"><span id="net-guide" role="status"></span><button type="button" class="text" data-do="end-link" hidden>Cancel selection</button></div>
 <div class="net-scroll" tabindex="0" role="region" aria-label="Camera connections by group"><div id="network" style="--columns:${p.groups.length}">${columns.join("")}<svg id="paths" aria-hidden="true"></svg></div></div>
 <div class="row wrap diagram-note">${icon("info", 16)}Only arrows define connections. The layout groups cameras independently of the floor plan.</div>
 </section>
 <aside class="panel edit-panel">
 <div class="row wrap between"><h2>Directed links · ${p.links.length}</h2>${btn("connect", "Add link", "plus", "", true, p.cameras.length < 2 ? "disabled" : "")}</div>
 <div class="network-list">${nodes.join("") || "<p>No links yet. Choose two cameras to add a connection.</p>"}</div>
 <small>Each direction has its own time estimate. Coverage and timing are display notes only.</small>
 <hr><div class="row between"><h2>Camera details</h2>${first ? btn("edit-node", "Edit camera", "edit", "plain") : ""}</div>
 ${first ? `<select id="graph-camera" aria-label="Camera to edit">${p.cameras.map((c) => `<option value="${e(c.id)}" ${ws.selected === c.id ? "selected" : ""}>${e(c.id)} · ${e(c.name)}</option>`).join("")}</select>` : "<p>Add a camera to start.</p>"}
 </aside></div>`,
  );
  const container = one("#network"),
    svg = one<SVGSVGElement>("#paths");
  const buttons = all<HTMLButtonElement>(".net-camera");
  let from = "";
  const render = () => {
    const area = container.getBoundingClientRect();
    const boxes = new Map(buttons.map((el) => [el.dataset.camera, el.getBoundingClientRect()]));
    const paths = p.links.map((edge, i) => {
      const a = boxes.get(edge.from)!,
        b = boxes.get(edge.to)!;
      const ax = (a.left + a.right) / 2 - area.left,
        bx = (b.left + b.right) / 2 - area.left;
      const ay = (a.top + a.bottom) / 2 - area.top,
        by = (b.top + b.bottom) / 2 - area.top;
      const cross = Math.abs(bx - ax) > 5;
      const sign = cross ? Math.sign(bx - ax) : Math.sign(by - ay);
      const startX = ax + (cross ? (sign * a.width) / 2 : 0),
        startY = ay + (cross ? 0 : (sign * a.height) / 2);
      const endX = bx - (cross ? sign * (b.width / 2 + 4) : 0),
        endY = by - (cross ? 0 : sign * (b.height / 2 + 4));
      const reverse = p.links.some((l) => l.from === edge.to && l.to === edge.from);
      const shift = reverse ? sign * 14 : 0;
      const d = cross
        ? `M${startX} ${startY + shift} C${(ax + bx) / 2} ${startY + shift},${(ax + bx) / 2} ${endY + shift},${endX} ${endY + shift}`
        : Math.abs(ay - by) > a.height + 100
          ? `M${ax + (sign * a.width) / 2} ${ay} C${ax + sign * (a.width / 2 + 52)} ${ay},${bx + sign * (b.width / 2 + 52)} ${by},${bx + sign * (b.width / 2 + 4)} ${by}`
          : `M${startX + shift} ${startY}L${endX + shift} ${endY}`;
      return `<g data-edge="${i}" class="${from && from !== edge.from ? "dim" : ""}"><path class="arrow-line" d="${d}" marker-end="url(#net-tip)"/><path class="arrow-hit" d="${d}"><title>${e(ws.name(edge.from))} → ${e(ws.name(edge.to))} · ${relationName(edge)} · ${estimate(edge)}</title></path></g>`;
    });
    svg.innerHTML = `<defs><marker id="net-tip" markerWidth="6" markerHeight="6" refX="5.5" refY="3" orient="auto"><path d="M0,0 L6,3 L0,6Z" fill="#087974"/></marker></defs>${paths.join("")}`;
    all<SVGGElement>("[data-edge]", svg).forEach(
      (g) => (g.onclick = () => edit(Number(g.dataset.edge))),
    );
  };
  const guide = one("#net-guide");
  const select = (id: string) => {
    from = id;
    guide.textContent =
      p.cameras.length < 2
        ? "Add two cameras to connect them."
        : from
          ? `From ${ws.name(from)} · Choose a destination`
          : "Choose a starting camera, then its destination.";
    one("[data-do=end-link]").hidden = !from;
    buttons.forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.camera === id)));
    render();
  };
  function edit(i: number) {
    const edge = p.links[i];
    select("");
    link(ws, edge.from, edge.to, i);
  }
  on("open-edge", (el) => edit(Number(el.dataset.index)));
  on("node", (el) => {
    const to = el.dataset.camera!;
    if (!from || to === from) {
      select(from ? "" : to);
      return;
    }
    const i = p.links.findIndex((l) => l.from === from && l.to === to);
    if (i >= 0) edit(i);
    else {
      const start = from;
      select("");
      link(ws, start, to);
    }
  });
  on("end-link", () => select(""));
  on("connect", () => link(ws, from || ws.selected || first));
  const escape = (ev: KeyboardEvent) => {
    if (from && ev.key === "Escape" && !document.querySelector("dialog[open]")) select("");
  };
  document.addEventListener("keydown", escape);
  const observer = new ResizeObserver(render);
  observer.observe(container);
  select("");
  return () => {
    observer.disconnect();
    document.removeEventListener("keydown", escape);
  };
}

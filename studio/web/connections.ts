import { check, clamp, id } from "./data.js";
import { type Workspace } from "./workspace.js";
import {
  type Link,
  type Region,
  type Relation,
  parseRegion,
  configureLink,
  reverseRegions,
} from "./plan.js";
import { all, btn, e, icon, modal, one, option, on } from "./ui.js";

type End = "from" | "to";
const ends: End[] = ["from", "to"];
const fields = ["X", "Y", "Width", "Height"];
const name = (end: End) => (end === "from" ? "From" : "To");

/** The scene is the static generated background, without any moving objects.
 * Use its own pixel coordinates for drawing and keyboard entry. */
function regionEditor(el: HTMLElement, end: End, label: string, src: string, initial?: Region) {
  el.innerHTML = `<div class="row between"><b>${name(end)} · ${e(label)}</b><button type="button" class="text" data-do="clear-mark">Clear</button></div>
 <div class="still">
  <img width="768" height="432" alt="Generated background for ${e(label)}" src="${e(src)}" draggable="false"/>
  <svg viewBox="0 0 768 432" aria-hidden="true" data-scene="${end}"><rect hidden/></svg>
 </div>
 <div class="rect-fields">${fields.map((f, i) => `<label>${f}<input aria-label="${name(end)} ${f}" type="number" min="${i < 2 ? 0 : 1}" max="${(i % 2 ? 432 : 768) - (i < 2 ? 1 : 0)}" step="1" placeholder="–"></label>`).join("")}</div>
 <small class="region-hint" role="status"></small>`;
  const coordinates = all<HTMLInputElement>("input", el);
  const canvas = one<SVGSVGElement>("svg", el),
    rect = one<SVGRectElement>("rect", el);
  const img = one<HTMLImageElement>("img", el),
    hint = one(".region-hint", el);
  const read = (): Region | undefined => {
    if (coordinates.every((i) => i.value === "")) return;
    return parseRegion(coordinates.map((i) => i.valueAsNumber));
  };
  function update() {
    let value: Region | undefined;
    try {
      value = read();
    } catch {
      hint.textContent = "Enter four values within 768 × 432.";
      rect.setAttribute("hidden", "");
      return;
    }
    if (!value) {
      rect.setAttribute("hidden", "");
      hint.textContent = "No region drawn";
      return;
    }
    rect.removeAttribute("hidden");
    ["x", "y", "width", "height"].forEach((k, i) => rect.setAttribute(k, String(value![i])));
    hint.textContent = `${value[2]} × ${value[3]} px at (${value[0]}, ${value[1]})`;
  }
  function set(value?: Region) {
    coordinates.forEach((c, i) => (c.value = value ? String(value[i]) : ""));
    update();
  }
  coordinates.forEach((c) => (c.oninput = update));
  on("clear-mark", () => set(), el);
  set(initial);
  img.onerror = () => {
    hint.textContent = "Background unavailable. No new drawing.";
    canvas.style.pointerEvents = "none";
  };
  const point = (ev: PointerEvent) => {
    const b = canvas.getBoundingClientRect();
    return [
      Math.round(clamp(((ev.clientX - b.left) * 768) / b.width, 0, 768)),
      Math.round(clamp(((ev.clientY - b.top) * 432) / b.height, 0, 432)),
    ];
  };
  let start: number[] | undefined;
  let before: Region | undefined;
  canvas.onpointerdown = (ev) => {
    if (!ev.isPrimary || ev.button !== 0 || img.naturalWidth !== 768 || img.naturalHeight !== 432)
      return;
    ev.preventDefault();
    start = point(ev);
    try {
      before = read();
    } catch {
      before = undefined;
    }
    canvas.setPointerCapture(ev.pointerId);
  };
  const draw = (ev: PointerEvent) => {
    if (!start || !ev.isPrimary) return;
    const [x, y] = point(ev),
      w = Math.abs(x - start[0]),
      h = Math.abs(y - start[1]);
    if (w && h) set([Math.min(x, start[0]), Math.min(y, start[1]), w, h]);
  };
  canvas.onpointermove = draw;
  canvas.onpointerup = (ev) => {
    draw(ev);
    start = undefined;
  };
  canvas.onpointercancel = () => {
    if (start) set(before);
    start = undefined;
  };
  return () => {
    const bounds = read();
    if (bounds)
      check(
        img.naturalWidth === 768 && img.naturalHeight === 432,
        "Wait for both synthetic reference frames",
      );
    return bounds;
  };
}

export function link(ws: Workspace, from: string, to?: string, at?: number) {
  const plan = ws.plan;
  const old = at === undefined ? undefined : plan.links[at];
  const destination = to ?? plan.cameras.find((c) => c.id !== from)!.id;
  const choices = (selected: string) =>
    plan.cameras.map((c) => option(c.id, `${c.id} · ${c.name}`, c.id === selected)).join("");
  const scenes = ws.data?.demo ? ws.data.scenes : undefined;
  const readers = new Map<End, () => Region | undefined>();
  let savedPair: Link["regions"];
  const dlg = modal(
    old ? "Edit directed link" : "Add directed link",
    `
 <div class="connection-fields">
 <div class="pair select-pair">
 <label>From<select name="from">${choices(from)}</select></label>
 <label>To<select name="to">${choices(destination)}</select></label>${icon("arrow")}</div>
 <div class="pair">
 <label>View relationship<select name="coverage">${(["unknown", "overlap", "gap"] as const).map((k) => option(k, { unknown: "Unknown", overlap: "Overlap", gap: "Gap" }[k], k === (old?.coverage ?? "unknown"))).join("")}</select></label>
 <label>Estimated travel time (seconds)<input type="number" step="any" min="0" max="86400" name="seconds" placeholder="Unknown" value="${old?.seconds ?? ""}"></label></div>
 <p>Time applies in this direction only. Leave blank if unknown. Zero seconds does not establish overlap. These notes never affect ranking.</p>
 <div id="reverse-note" class="advisory" hidden>Both directions share the view relationship and scene regions. The reverse time stays unchanged.</div>
 <div id="scene-pair"></div>
 ${old ? btn("remove-link", "Remove link", "trash", "danger") : ""}
 </div>`,
    old ? "Save link" : "Add link",
    (d) => {
      const time = String(d.get("seconds") ?? "");
      const edge: Link = {
        from: id(d.get("from")),
        to: id(d.get("to")),
        coverage: String(d.get("coverage")) as Relation,
        seconds: time === "" ? null : Number(time),
      };
      const first = readers.get("from")?.(),
        last = readers.get("to")?.();
      check(!!first === !!last, "Draw a corresponding region on both frames, or clear both.");
      if (first && last) edge.regions = { scene: "depot-background-v1", from: first, to: last };
      // Editing a saved map without the generated stills must not erase the
      // opposite arrow's regions. An explicit Clear in a rendered editor does.
      else if (!readers.size && savedPair) edge.regions = savedPair;
      ws.savePlan(configureLink(plan, edge, at));
      ws.selected = edge.from;
      ws.refresh();
    },
  );
  const choose = (end: End) => one<HTMLSelectElement>(`select[name="${end}"]`, dlg);
  const show = () => {
    readers.clear();
    const panel = one("#scene-pair", dlg);
    const a = choose("from").value,
      b = choose("to").value;
    const reverse = plan.links.find((l, i) => i !== at && l.from === b && l.to === a);
    const same = old?.from === a && old.to === b;
    one("#reverse-note", dlg).hidden = !reverse;
    one<HTMLSelectElement>("select[name=coverage]", dlg).value =
      (same ? old?.coverage : reverse?.coverage) ?? "unknown";
    one<HTMLInputElement>("input[name=seconds]", dlg).value = String((same ? old?.seconds : null) ?? "");
    savedPair = same ? old?.regions : reverse?.regions ? reverseRegions(reverse.regions) : undefined;
    if (a === b) {
      panel.innerHTML = "<p>Choose two different cameras.</p>";
      return;
    }
    if (!scenes || !scenes.has(a) || !scenes.has(b)) {
      panel.innerHTML = savedPair
        ? "<small>Saved synthetic regions are retained. Open the generated depot to edit them.</small>"
        : "<small>Scene annotation is available only for two generated depot cameras.</small>";
      return;
    }
    panel.innerHTML = `<div class="row wrap between"><h3>Corresponding regions</h3><span class="badge">Optional · Synthetic stills</span></div>
  <p>Drag a rectangle over a fixed scene feature on each frame or enter pixel coordinates. Changing the cameras resets this pair.</p>
  <div class="pair region-pair"><div id="from-scene"></div><div id="to-scene"></div></div>`;
    for (const end of ends) {
      const camera = choose(end).value;
      const region = savedPair?.[end];
      readers.set(
        end,
        regionEditor(one("#" + end + "-scene", dlg), end, ws.name(camera), scenes.get(camera)!, region),
      );
    }
  };
  for (const end of ends) choose(end).onchange = show;
  show();
  if (at !== undefined)
    on(
      "remove-link",
      () => {
        const next = structuredClone(plan);
        next.links.splice(at, 1);
        ws.savePlan(next);
        dlg.close();
        ws.refresh();
      },
      dlg,
    );
}

import { check, clamp, id, label, readJson } from "./data.js";
import { link } from "./connections.js";
import { network } from "./graph.js";
import { colour, draw, pins } from "./drawing.js";
import {
  type Camera,
  type Plan,
  type Room,
  WIDTH,
  HEIGHT,
  blank,
  adjustCone,
  camera,
  depot,
  parsePlan,
  withCameras,
} from "./plan.js";
import { btn, one, all, on, e, icon, option, modal, toast, download, errorText } from "./ui.js";
import { type Workspace, heading } from "./workspace.js";

function field(text: string, name: string, value: string | number, min = 0, max = 1000) {
  const attrs =
    typeof value === "number"
      ? `type="number" min="${min}" max="${max}" step="1"`
      : `maxlength="${max}"`;
  return `<label>${e(text)}<input ${attrs} name="${name}" value="${e(value)}" required></label>`;
}
function cameraOptions(plan: Plan, key: string, omit?: string) {
  return plan.cameras
    .filter((c) => c.id !== omit)
    .map((c) => option(c.id, `${c.id} · ${c.name}`, key === c.id))
    .join("");
}

function groupOptions(plan: Plan, key: string) {
  return plan.groups.map((g) => option(g.id, g.name, key === g.id)).join("");
}

function editCamera(ws: Workspace, existing?: Camera) {
  const plan = ws.plan;
  let i = 1;
  while (plan.cameras.some((c) => c.id === String(i))) i++;
  const cam = existing ?? camera(String(i), plan.groups[0].id, plan.cameras.length);
  const connected = ws.data?.lanes.has(cam.id);
  const dlg = modal(
    existing ? "Edit camera" : "Add camera",
    `
    ${
      existing
        ? `<p>Camera ID <b>${cam.id}</b> · ${connected ? "Linked to this archive" : "Plan only"}</p>`
        : field("Camera ID", "id", cam.id, 0, 48)
    }
    ${field("Camera name", "name", cam.name, 0, 36)}
    <label>Group<select name="group">${groupOptions(plan, cam.group)}</select></label>
    ${ws.graph ? "<small>Groups organize the wall. Edit the map separately to place cameras.</small>" : `<div class="pair">${field("X position", "x", cam.x, 0, WIDTH)}${field("Y position", "y", cam.y, 0, HEIGHT)}</div>`}
    ${existing && (!connected || !ws.graph) ? btn("remove-camera", connected ? "Remove from map" : "Delete camera", "trash", "danger") : ""}`,
    existing ? "Save camera" : "Add camera",
    (data) => {
      const key = id(data.get("id") ?? cam.id),
        next = structuredClone(plan);
      const result = {
        ...cam,
        id: key,
        name: label(data.get("name"), 36),
        group: id(data.get("group")),
        x: ws.graph ? cam.x : Number(data.get("x")),
        y: ws.graph ? cam.y : Number(data.get("y")),
        placed: ws.graph ? cam.placed : true,
      };
      if (existing) next.cameras[next.cameras.findIndex((c) => c.id === key)] = result;
      else next.cameras.push(result);
      ws.savePlan(next);
      ws.selected = key;
      ws.visible.add(key);
      ws.refresh();
    },
  );
  on(
    "remove-camera",
    () => {
      const next = structuredClone(plan);
      if (connected) next.cameras.find((c) => c.id === cam.id)!.placed = false;
      else {
        next.cameras = next.cameras.filter((c) => c.id !== cam.id);
        next.links = next.links.filter((l) => l.from !== cam.id && l.to !== cam.id);
      }
      ws.savePlan(next);
      if (!ws.visible.size && ws.selected) ws.visible.add(ws.selected);
      dlg.close();
      ws.refresh();
      toast(
        connected
          ? "Camera unplaced. Recordings are unchanged."
          : "Camera removed. Use Undo to restore.",
      );
    },
    dlg,
  );
}

function editGroups(ws: Workspace) {
  const plan = ws.plan;
  modal(
    "Camera groups",
    `<p>Assign each camera to a group in Edit camera. A directed link may cross groups.</p>
    ${plan.groups
      .map(
        (g) => `<div class="row group-edit">${field(`Group ${g.id}`, "group-" + g.id, g.name, 0, 36)}
       <label class="inline"><input type="checkbox" name="remove-${g.id}" ${plan.cameras.some((c) => c.group === g.id) ? "disabled" : ""}>Remove</label></div>`,
      )
      .join("")}
    <small>Move cameras out of a group before removing it.</small>
    <label>New group<input name="new" maxlength="36" placeholder="Optional group name"></label>`,
    "Save groups",
    (data) => {
      const next = structuredClone(plan);
      next.groups = next.groups
        .filter((g) => !data.has("remove-" + g.id))
        .map((g) => ({ ...g, name: label(data.get("group-" + g.id), 36) }));
      const name = String(data.get("new")).trim();
      if (name) {
        let i = 1;
        while (next.groups.some((g) => g.id === "g" + i)) i++;
        next.groups.push({ id: "g" + i, name });
      }
      ws.savePlan(next);
      ws.refresh();
    },
  );
}

function editRoom(ws: Workspace, room?: Room, index?: number) {
  const r = room ?? { name: "New room", x: 100, y: 100, w: 280, h: 160 };
  const dialog = modal(
    index === undefined ? "Add room" : "Edit room",
    `
    ${field("Room name", "name", r.name, 0, 32)}
    <div class="pair">${field("Left", "x", r.x)}${field("Top", "y", r.y, 0, HEIGHT)}</div>
    <div class="pair">${field("Width", "w", r.w, 40)}${field("Height", "h", r.h, 40, HEIGHT)}</div>
    <small>Measurements use the 1000 × 640 diagram grid.</small>
    ${index !== undefined ? btn("remove-room", "Remove room", "trash", "danger") : ""}`,
    index === undefined ? "Add room" : "Save room",
    (d) => {
      const next = structuredClone(ws.plan);
      const changed = {
        name: label(d.get("name"), 32),
        x: Number(d.get("x")),
        y: Number(d.get("y")),
        w: Number(d.get("w")),
        h: Number(d.get("h")),
      };
      if (index !== undefined) next.rooms[index] = changed;
      else next.rooms.push(changed);
      ws.savePlan(next);
      ws.refresh();
    },
  );
  if (index !== undefined)
    on(
      "remove-room",
      () => {
        const next = structuredClone(ws.plan);
        next.rooms.splice(index, 1);
        ws.savePlan(next);
        dialog.close();
        ws.refresh();
      },
      dialog,
    );
}
async function imageData(file: File) {
  check(
    file.size > 0 && file.size < 8 * 1024 * 1024 && ["image/png", "image/jpeg"].includes(file.type),
    "Choose a PNG or JPEG under 8 MiB",
  );
  const url = URL.createObjectURL(file);
  try {
    const image = new Image();
    image.src = url;
    await image.decode();
    const scale = Math.min(1, 1800 / image.width, 1152 / image.height);
    const canvas = document.createElement("canvas");
    canvas.width = Math.max(1, Math.round(image.width * scale));
    canvas.height = Math.max(1, Math.round(image.height * scale));
    const ctx = canvas.getContext("2d")!;
    ctx.fillStyle = "#fff";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(image, 0, 0, canvas.width, canvas.height);
    return canvas.toDataURL("image/jpeg", 0.88);
  } finally {
    URL.revokeObjectURL(url);
  }
}
function manage(ws: Workspace) {
  const plan = ws.plan;
  const dlg = modal(
    "Site plan",
    `
    ${field("Site name", "name", plan.name, 0, 48)}
    <label>Replace the plan or background<input name="file" type="file" accept=".json,image/png,image/jpeg"></label>
    <small>A plan JSON restores groups, positions and links. A PNG or JPEG is fitted without stretching and embedded locally. Only use synthetic or authorized diagrams.</small>
    ${plan.image ? '<label class="inline"><input type="checkbox" name="clear-image">Remove background</label>' : ""}
    <label class="inline"><input type="checkbox" name="clear-rooms">Clear room outlines</label>
    <p>${ws.data?.demo ? "This demo plan is saved in this browser." : "This plan lives in this tab. Export before closing."}</p>
    <div class="row wrap">${btn("new", "Blank plan", "plus")}${ws.data?.demo ? btn("reset", "Restore demo", "undo") : ""}</div>`,
    "Apply",
    async (data, active) => {
      let next = structuredClone(plan);
      next.name = label(data.get("name"), 48);
      const file = data.get("file");
      if (data.has("clear-image")) delete next.image;
      if (data.has("clear-rooms")) next.rooms = [];
      if (file instanceof File && file.name) {
        if (file.name.toLowerCase().endsWith(".json")) {
          next = withCameras(
            parsePlan(await readJson(file, 4 * 1024 * 1024)),
            ws.data?.lanes.keys() ?? [],
          );
          if (next.image) {
            const bg = new Image();
            bg.src = next.image;
            try {
              await bg.decode();
            } catch {
              throw new Error("Cannot decode the embedded plan background.");
            }
          }
        } else next.image = await imageData(file);
        if (!active()) return;
      }
      ws.savePlan(next);
      if (ws.selected) ws.visible.add(ws.selected);
      ws.refresh();
    },
  );
  function reset(next: Plan) {
    ws.savePlan(next);
    ws.visible = new Set(next.cameras.map((c) => c.id));
    dlg.close();
    ws.refresh();
    toast("Plan replaced. Use Undo to restore.");
  }
  on("new", () => reset(blank([...(ws.data?.lanes.keys() ?? [])])), dlg);
  on("reset", () => reset(depot()), dlg);
}

function slider(
  cam: Camera,
  key: "angle" | "heading" | "range",
  name: string,
  min: number,
  max: number,
) {
  return `<div class="slider">
    <label for="${key}">${name}</label>
    <input type="range" aria-label="Adjust ${name}" min="${min}" max="${max}" data-property="${key}" value="${cam[key]}">
    <input type="number" min="${min}" max="${max}" id="${key}" required value="${cam[key]}" data-property="${key}">
  </div>`;
}
function inspector(plan: Plan, cam?: Camera) {
  if (!cam)
    return `<h2>No cameras</h2><p>Place a camera to configure its field of view and outgoing links.</p>${btn("add", "Add camera", "plus", "primary")}`;
  return `<div class="row between"><h2>Camera</h2>${btn("change", "Edit camera", "edit", "plain")}</div>
    <select aria-label="Camera to edit" id="picked">${cameraOptions(plan, cam.id)}</select>
    <div class="row between">
      <span class="group-key" style="--group:${colour(plan, cam.group)}">${e(plan.groups.find((g) => g.id === cam.group)!.name)}</span>
      <span class="small">${cam.placed ? `X ${cam.x} · Y ${cam.y}` : "Unplaced"}</span>
    </div>
    ${!cam.placed ? `<p>Tap a spot on the diagram or edit the camera’s X and Y position to place it.</p>` : ""}
    <div class="sliders">
      ${slider(cam, "heading", "Direction °", 0, 359)}
      ${slider(cam, "angle", "Field °", 5, 175)}
      ${slider(cam, "range", "Reach", 30, 600)}
    </div>
    <small>Diagram units · clockwise from the right</small>`;
}
function edges(plan: Plan) {
  return (
    plan.links
      .map((l, i) => {
        const a = plan.cameras.find((c) => c.id === l.from)!,
          b = plan.cameras.find((c) => c.id === l.to)!;
        return `<button class="link-row" data-do="edit-link" data-index="${i}" aria-label="Edit link ${e(a.name)} to ${e(b.name)}">
      <span class="number" style="background:${colour(plan, a.group)}">${e(a.id)}</span>
      ${icon("arrow", 15)}<span class="number" style="background:${colour(plan, b.group)}">${e(b.id)}</span>
      <span class="small">${a.group === b.group ? "Within group" : "Cross-group"}</span><span class="mono">${l.seconds === null ? "Time ?" : l.seconds + " s"}</span>${icon("right", 14)}</button>`;
      })
      .join("") || "<p>No directed links yet.</p>"
  );
}

export function editor(ws: Workspace, root: HTMLElement): void | (() => void) {
  let plan = ws.plan,
    cam = plan.cameras.find((c) => c.id === ws.selected);
  const unplaced = plan.cameras.filter((c) => !c.placed).length;
  root.innerHTML = heading(
    ws,
    ws.graph ? "Camera graph" : "Floor plan",
    btn("graph", ws.graph ? "Map editor" : "Camera graph", ws.graph ? "plan" : "branch") +
      btn("manage", "Plan & import", "image") +
      btn("export", "Export plan", "download") +
      btn("add", "Add camera", "plus", "primary"),
  );
  if (ws.graph) {
    const cleanup = network(ws, root);
    actions();
    on("edit-node", () => {
      const key = one<HTMLSelectElement>("#graph-camera").value;
      editCamera(
        ws,
        plan.cameras.find((c) => c.id === key),
      );
    });
    return cleanup;
  }
  root.insertAdjacentHTML(
    "beforeend",
    `<div class="editor-layout">
      <section class="panel map-panel">
        <div class="row between wrap toolbar">
          <div class="row wrap">${btn("add-room", "Add room", "plan", "plain")}${btn("groups", "Groups", "layers", "plain")}
          ${btn("add-link", "Connect", "link", "plain", false, plan.cameras.length < 2 ? "disabled" : "")}</div>
          ${btn("undo", "Undo", "undo", "plain", false, ws.history.length ? "" : "disabled")}
        </div>
        <div id="canvas"></div>
        <div class="row between wrap map-controls">
          <div class="row wrap">${plan.groups.map((g) => `<button class="group-key text" style="--group:${colour(plan, g.id)}" data-do="group" data-id="${g.id}">${e(g.name)}</button>`).join("")}</div>
          <div class="row wrap"><label class="inline"><input type="checkbox" id="coverage" ${ws.showCones ? "checked" : ""}>Fields of view</label>
            <label class="inline"><input type="checkbox" id="links" ${ws.showLinks ? "checked" : ""}>Links</label></div>
        </div>
        <div class="diagram-note">${icon("info", 16)}<span>Drag a pin to move it. Drag the center handle to aim and set reach, or an edge to widen the field. Coverage is schematic. Links never change ranks.</span></div>
      </section>
      <aside class="panel edit-panel">
        ${inspector(plan, cam)}
        <hr><div class="row between"><h2>Directed links <small>${plan.links.length}</small></h2>
          ${btn("add-link", "Add link", "plus", "", true, plan.cameras.length < 2 ? "disabled" : "")}</div>
        <div class="edge-list">${edges(plan)}</div>
        <hr><details><summary>Rooms · ${plan.rooms.length}</summary>
          ${plan.rooms.map((r, i) => btn("edit-room", r.name, "edit", "plain", false, `data-index="${i}"`)).join("")}</details>
        ${
          unplaced
            ? `<div class="advisory">${unplaced} unplaced · ${plan.cameras
                .filter((c) => !c.placed)
                .map(
                  (c) =>
                    `<button class="text" data-do="unplaced" data-id="${c.id}">${e(c.name)}</button>`,
                )
                .join(", ")}</div>`
            : ""
        }
      </aside>
    </div>`,
  );
  actions();
  function actions() {
    on("graph", () => {
      ws.graph = !ws.graph;
      ws.refresh();
      one("[data-do=graph]").focus({ preventScroll: true });
    });
    on("add", () => editCamera(ws));
    on("groups", () => editGroups(ws));
    on("manage", () => manage(ws));
    on("export", () => download("plan.viewbraid.json", plan));
    on("undo", () => {
      const old = ws.history.pop();
      if (old) {
        ws.savePlan(old, false);
        if (ws.selected) ws.visible.add(ws.selected);
        ws.refresh();
      }
    });
  }
  const canvas = one("#canvas");
  const choose = (key: string) => {
    ws.selected = key;
    ws.refresh();
  };
  const coverage = one<HTMLInputElement>("#coverage"),
    links = one<HTMLInputElement>("#links");
  let moved = false;
  function renderView(next: Plan) {
    canvas.innerHTML = draw(next, ws.selected, {
      demo: ws.data?.demo,
      cones: coverage.checked,
      links: links.checked,
    });
    pins(canvas, (key) => {
      if (!moved) choose(key);
    });
  }
  renderView(plan);
  coverage.onchange = links.onchange = () => {
    ws.showCones = coverage.checked;
    ws.showLinks = links.checked;
    renderView(plan);
  };
  const picked = root.querySelector<HTMLSelectElement>("#picked");
  if (picked)
    picked.onchange = () => {
      choose(picked.value);
      one("#picked").focus();
    };
  on("change", () => editCamera(ws, cam));
  on("unplaced", (el) => choose(el.dataset.id!));
  on("group", (el) => {
    const first = plan.cameras.find((c) => c.group === el.dataset.id);
    if (first) choose(first.id);
    else toast("Assign a camera using Edit camera");
  });
  on("add-room", () => editRoom(ws));
  on("edit-room", (el) => editRoom(ws, plan.rooms[Number(el.dataset.index)], Number(el.dataset.index)));
  on("add-link", () => link(ws, ws.selected));
  on("edit-link", (el) => {
    const i = Number(el.dataset.index),
      l = plan.links[i];
    link(ws, l.from, l.to, i);
  });

  all<HTMLInputElement>("[data-property]", root).forEach((input) => {
    const key = input.dataset.property as "heading" | "angle" | "range";
    const update = () => {
      if (!input.value || !input.validity.valid) return;
      const next = structuredClone(plan);
      const changed = next.cameras.find((c) => c.id === ws.selected)!;
      changed[key] = input.valueAsNumber;
      return next;
    };
    input.oninput = () => {
      const next = update();
      if (!next) return;
      for (const box of all<HTMLInputElement>(`[data-property="${key}"]`))
        if (box !== input) box.value = input.value;
      renderView(next);
    };
    input.onchange = () => {
      const next = update();
      if (!next) {
        const value = plan.cameras.find((c) => c.id === ws.selected)![key];
        for (const field of all<HTMLInputElement>(`[data-property="${key}"]`))
          field.value = String(value);
        renderView(plan);
        toast(`Use a whole number from ${input.min} to ${input.max}. Previous value restored.`);
        return;
      }
      // Preserve the focused control. Replacing the DOM on blur would swallow the next click.
      ws.savePlan(next);
      plan = ws.plan;
      cam = plan.cameras.find((c) => c.id === ws.selected);
      one<HTMLButtonElement>("[data-do=undo]").disabled = false;
      renderView(plan);
    };
  });
  let drag:
    | { key: string; handle?: "angle" | "direction"; startX: number; startY: number; preview: Plan }
    | undefined;
  const point = (ev: PointerEvent) => {
    const matrix = one<SVGSVGElement>("svg", canvas).getScreenCTM()!;
    const p = new DOMPoint(ev.clientX, ev.clientY).matrixTransform(matrix.inverse());
    return { x: clamp(Math.round(p.x), 0, WIDTH), y: clamp(Math.round(p.y), 0, HEIGHT) };
  };
  canvas.onpointerdown = (ev) => {
    if (ev.button !== 0 || !ev.isPrimary) return;
    moved = false;
    const target = (ev.target as Element).closest<SVGGElement>("[data-pin],[data-handle]");
    if (!target) return;
    drag = {
      key: target.dataset.pin ?? target.dataset.id!,
      handle: target.dataset.handle as "direction" | "angle" | undefined,
      startX: ev.clientX,
      startY: ev.clientY,
      preview: structuredClone(plan),
    };
    canvas.setPointerCapture(ev.pointerId);
  };
  canvas.onpointermove = (ev) => {
    if (!drag || !ev.isPrimary) return;
    if (!moved && Math.hypot(ev.clientX - drag.startX, ev.clientY - drag.startY) < 3) return;
    moved = true;
    const c = drag.preview.cameras.find((c) => c.id === drag!.key)!;
    const p = point(ev);
    if (drag.handle) {
      adjustCone(c, drag.handle, p.x, p.y);
      for (const input of all<HTMLInputElement>("[data-property]", root))
        input.value = String(c[input.dataset.property as "angle" | "heading" | "range"]);
    } else Object.assign(c, p);
    renderView(drag.preview);
  };
  canvas.onpointercancel = () => {
    drag = undefined;
    ws.refresh();
  };
  canvas.onpointerup = (ev) => {
    if (!ev.isPrimary) return;
    if (drag) {
      const { key, preview } = drag;
      drag = undefined;
      if (moved) ws.savePlan(preview);
      choose(key);
    } else if (cam && !cam.placed) {
      const next = structuredClone(plan);
      Object.assign(
        next.cameras.find((c) => c.id === ws.selected)!,
        point(ev),
        { placed: true },
      );
      try {
        ws.savePlan(next);
        ws.refresh();
      } catch (error) {
        toast(errorText(error));
      }
    } else {
      const room = (ev.target as Element).closest<SVGGElement>("[data-room]");
      if (room) editRoom(ws, plan.rooms[Number(room.dataset.room)], Number(room.dataset.room));
    }
  };
}

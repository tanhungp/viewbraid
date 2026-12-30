import { type Archive } from "./archive.js";
import { frameTime, reportSecond, sameInstant } from "./clock.js";
import { clock, clamp } from "./data.js";
import { blank, depot, parsePlan, withCameras, type Plan } from "./plan.js";
import { branches, firstReview, navigation, type Query, type Ruling } from "./search.js";
import { groupRooms } from "./rooms.js";
import { btn, e, icon, one, on, toast, option } from "./ui.js";

export type Page = "playback" | "review" | "plan" | "archive";
export type Dispose = () => void;
export const displayFloor = 0.1;
const storedDemo = "viewbraid:depot:plan:v1";

export class Workspace {
  data?: Archive;
  sampleAvailable = false;
  sessions: Archive[] = [];
  private saved = new Map<string, ReturnType<Workspace["position"]>>();
  private position() {
    return {
      time: this.time,
      plan: this.plan,
      history: this.history,
      prior: this.prior,
      showMeasurements: this.showMeasurements,
      graph: this.graph,
      selected: this.selected,
      visible: new Set(this.visible),
      current: this.current,
      cursor: this.cursor,
      k: this.k,
      floor: this.floor,
      hideEmpty: this.hideEmpty,
      rank: this.rank,
      speed: this.speed,
      zoom: this.zoom,
      wallMarks: this.wallMarks,
      reportDirection: this.reportDirection,
    };
  }
  switchSession(id: string) {
    const target = this.sessions.find((s) => s.recording === id);
    if (!target || target === this.data || !this.data) return;
    this.saved.set(this.data.recording, this.position());
    this.data = target;
    const keys = [...target.lanes.keys()].sort((x, y) => x.localeCompare(y, "en", { numeric: true }));
    this.plan = target.historical ? groupRooms(blank(keys), target.recording) : blank(keys);
    if (!target.historical) this.plan.name = ("Recording " + target.recording).slice(0, 48);
    this.history = [];
    this.prior = [];
    this.graph = false;
    this.showMeasurements = !!(target.analysis || target.measurements) && !target.queries.length;
    this.evidence = false;
    this.focus = false;
    const pos = this.saved.get(id);
    if (pos) Object.assign(this, pos);
    else {
      this.time = target.from;
      this.selected = keys[0];
      this.visible = new Set(keys);
      this.current = undefined;
      this.cursor = 0;
      this.speed = 1;
      this.zoom = 1;
      this.hideEmpty = false;
      this.k = 3;
      this.floor = null;
      this.rank = 1;
      this.wallMarks = true;
      this.reportDirection = "1";
      if (target.queries[0]) this.setQuery(target.queries[0], 0);
    }
    this.go(this.page === "review" && !this.current ? "playback" : this.page);
  }
  plan: Plan = blank();
  history: Plan[] = [];
  selected = "";
  visible = new Set<string>();
  time = 0;
  speed = 1;
  reportDirection = "1";
  zoom = 1;
  focus = false;
  showMeasurements = false;
  showCones = true;
  showLinks = true;
  cursor = 0;
  k = 3;
  hideEmpty = false;
  evidence = false;
  resumePlayback = false;
  graph = false;
  wallMarks = true;
  private preferences = new Map<
    Query,
    { k: number; floor: number | null; rank: number; hideEmpty: boolean }
  >();
  floor: number | null = null;
  rank = 1;
  current?: Query;
  reviews = new Map<Query, Map<number, Ruling>>();
  edits = new Map<Query, Map<number, Ruling>[]>();
  drafts = new Map<Query, Map<number, string>>();
  prior: {
    query: Query;
    second: number;
    rank: number;
    floor: number | null;
    k: number;
    hideEmpty: boolean;
  }[] = [];
  page: Page = "playback";
  refresh: () => void = () => {};
  get rulings() {
    const q = this.current!;
    if (!this.reviews.has(q)) this.reviews.set(q, new Map());
    return this.reviews.get(q)!;
  }
  record(ruling: Ruling) {
    const q = this.current!;
    const history = this.edits.get(q) ?? [];
    history.push(new Map(this.rulings));
    this.edits.set(q, history.slice(-50));
    this.rulings.set(ruling.second, ruling);
    this.drafts.get(q)?.delete(ruling.second);
  }
  setQuery(query: Query, second?: number) {
    if (this.current && this.current !== query && (this.data?.full025 || this.current.local)) {
      this.preferences.set(this.current, {
        k: this.k,
        floor: this.floor,
        rank: this.rank,
        hideEmpty: this.hideEmpty,
      });
    } else if (this.current && this.current !== query) {
      this.prior.push({
        query: this.current,
        second: this.cursor,
        rank: this.rank,
        floor: this.floor,
        k: this.k,
        hideEmpty: this.hideEmpty,
      });
      if (this.prior.length > 32) this.prior.shift();
    }
    this.current = query;
    this.cursor = second ?? firstReview(query);
    this.rank = 1;
    this.k = 3;
    this.hideEmpty = false;
    this.floor = query.method === "cart_rgb" ? 0.8 : null;
    if (this.data?.full025 || query.local) {
      const previous = this.preferences.get(query);
      this.k = previous?.k ?? 5;
      this.hideEmpty = previous?.hideEmpty ?? false;
      this.floor = previous ? previous.floor : query.method === "association" ? displayFloor : null;
      this.rank = previous?.rank ?? 1;
    }
  }
  open(a?: Archive, previous?: Plan) {
    const keys = [...(a?.lanes.keys() ?? [])].sort((a, b) =>
      a.localeCompare(b, "en", { numeric: true }),
    );
    let plan = blank(keys);
    if (a?.historical) plan = groupRooms(plan, a.recording);
    else if (previous) plan = withCameras(previous, keys);
    else if (a?.demo) {
      plan = depot();
      try {
        const saved = localStorage.getItem(storedDemo);
        if (saved) plan = withCameras(parsePlan(JSON.parse(saved)), keys);
      } catch {
        toast("Could not restore the saved demo map. Using the original plan.");
      }
    } else if (a)
      plan.name = a.recording === "local" ? "Local archive" : `Recording ${a.recording}`.slice(0, 48);
    // Validate the prospective archive and plan before releasing the active review.
    this.data = a;
    this.sessions = a?.historical
      ? [a, ...(a.secondSession ? [a.secondSession] : [])]
      : a?.otherSessions?.length
        ? [a, ...a.otherSessions]
        : [];
    this.saved.clear();
    this.current = undefined;
    this.reviews.clear();
    this.preferences.clear();
    this.evidence = false;
    this.resumePlayback = false;
    this.graph = false;
    this.wallMarks = true;
    this.hideEmpty = false;
    this.drafts.clear();
    this.prior = [];
    this.edits.clear();
    this.history = [];
    this.plan = plan;
    this.time = a ? a.from : 0;
    this.focus = false;
    this.floor = null;
    this.cursor = 0;
    this.rank = 1;
    this.showMeasurements = !!(a?.analysis || a?.measurements) && !a?.queries.length;
    this.zoom = 1;
    this.speed = 1;
    this.reportDirection = "1";
    this.k = 3;
    this.selected = keys[0] ?? plan.cameras[0]?.id ?? "";
    this.visible = new Set(keys);
    if (a?.queries.length) {
      if (a.full025) {
        this.setQuery(a.queries[0], 0);
        return;
      }
      // The built-in demo opens on a useful crossing. Imported results always use their own report order.
      this.setQuery(a.queries[0], a.demo ? a.queries[0].reports[10]?.second : undefined);
      this.selected = a.queries[0].seed.camera;
      this.seek(this.seedTime);
    }
  }
  seek(t: number) {
    const a = this.data;
    if (a) this.time = clamp(t, a.from, a.to - 1);
  }
  // The selected report owns the timestamp for both the header and the inspector shortcut.
  get reportNavigation() {
    return navigation(this.current!, this.cursor, this.visible, this.k, this.floor, this.hideEmpty);
  }
  get displayed() {
    return branches(this.current!.reports[this.cursor], this.visible, this.k, this.floor);
  }
  get chosen() {
    const cards = this.displayed;
    return cards.find((x) => x.rank === this.rank) ?? cards[0];
  }
  reportAtPlayhead() {
    if (!this.data?.segments.length || !this.current) return;
    const sec =
      !this.evidence && sameInstant(this.time, this.seedTime)
        ? this.current.seed.second
        : reportSecond(this.data.origin, this.time);
    // Opening a demo at its initial reference goes to the first useful comparison.
    if (!this.evidence && !this.data.full025 && sameInstant(this.time, this.seedTime)) return;
    if (!this.current.reports[sec]) {
      this.cursor = sec < 0 ? 0 : this.current.reports.length - 1;
      this.rank = 1;
      toast(
        sec < 0
          ? "Before report coverage. Showing the first report."
          : "No report in the tail. Showing the final measured report.",
      );
      return;
    }
    if (this.cursor !== sec) this.rank = 1;
    this.cursor = sec;
  }
  reportPlayback(key?: string) {
    const a = this.data;
    if (!a?.segments.length || !this.current) {
      this.go("playback");
      return;
    }
    if (this.reportTime < a.from || this.reportTime >= a.to) {
      this.seek(this.reportTime);
      this.go("playback");
      toast("Report outside recording. Showing the nearest recording boundary.");
      return;
    }
    if (key) {
      this.selected = key;
      this.visible.add(key);
    }
    this.focus = false;
    this.evidence = !!(a.full025 || this.current.local);
    this.seek(this.reportTime);
    this.go("playback");
  }
  showEveryBranch() {
    this.visible = new Set(this.plan.cameras.map((c) => c.id));
    this.k = 5;
    this.floor = null;
    this.hideEmpty = false;
  }
  go(page: Page) {
    const changing = this.page !== page;
    if (page !== "playback") this.evidence = false;
    this.page = page;
    this.refresh();
    if (changing) {
      window.scrollTo(0, 0);
      one("#main").focus({ preventScroll: true });
    }
  }
  name(key: string) {
    return this.plan.cameras.find((c) => c.id === key)?.name ?? `Camera ${key}`;
  }
  savePlan(next: Plan, keepHistory = true) {
    const checked = parsePlan(next);
    if (keepHistory) {
      this.history.push(this.plan);
      if (this.history.length > 30) this.history.shift();
    }
    this.plan = checked;
    for (const key of this.visible)
      if (!this.plan.cameras.some((c) => c.id === key)) this.visible.delete(key);
    if (!this.plan.cameras.some((c) => c.id === this.selected))
      this.selected = this.plan.cameras[0]?.id ?? "";
    if (this.data?.demo) {
      try {
        localStorage.setItem(storedDemo, JSON.stringify(checked));
      } catch {
        toast("Local storage unavailable. Export the plan before closing.");
      }
    }
  }
  moment(ms: number, exact = false) {
    if (this.data?.absolute) return clock(ms, exact);
    // The end of a full elapsed day is not the start of another recording.
    return "+" + (ms === 86_400_000 ? (exact ? "24:00:00.000" : "24:00:00") : clock(ms, exact));
  }
  get active() {
    return this.plan.cameras.filter((c) => this.visible.has(c.id));
  }
  get clockType() {
    return this.data?.absolute ? "UTC" : "Elapsed";
  }
  get seedTime() {
    const q = this.current!;
    return q.local
      ? this.data!.origin + q.seed.second * 1000
      : frameTime(this.data!.origin, q.seed.frame);
  }
  get reportTime() {
    return this.data!.origin + this.cursor * 1000;
  }
}

function sessionSelect(ws: Workspace) {
  return `<label class="row small session-select">Session<select id="session" aria-label="Recording session">${ws.sessions.map((s) => option(s.recording, s.recording + (s.queries.length ? " · Review" : s.analysis ? " · Measurements" : " · Video only"), s === ws.data)).join("")}${ws.sessions.length === 1 && ws.data?.recording === "025" ? '<option disabled value="026">026 · Not included</option>' : ""}${ws.page === "archive" ? '<option value=":choose">Open another archive…</option>' : ""}</select></label>`;
}
export function heading(ws: Workspace, title: string, actions: string) {
  return `<div class="page-heading">
    <div class="row wrap heading-text"><h1>${e(title)}</h1>
    ${ws.sessions.length ? sessionSelect(ws) : title === ws.plan.name ? "" : `<span class="separator"></span><span class="site-name">${e(ws.plan.name)}</span>`}
    ${ws.data ? `<span class="badge ${ws.data.demo ? "teal" : ""}">${e(ws.data.source)}</span>` : ""}</div>
    <div class="row wrap actions">${actions}</div>
  </div>`;
}

export function groupControls(ws: Workspace) {
  return `<div class="group-switch">
    ${btn("groups", ws.visible.size === ws.plan.cameras.length ? "All cameras" : `${ws.visible.size} cameras`, "layers", "", false, 'aria-expanded="false" aria-controls="groups"')}
    <div id="groups" class="popover panel" hidden>
      <div class="row between"><b>Visible cameras</b><button class="text" data-do="select-all">Show all</button></div>
      ${ws.plan.groups
        .map((g) => {
          const cameras = ws.plan.cameras.filter((c) => c.group === g.id);
          if (!cameras.length) return "";
          const count = cameras.filter((c) => ws.visible.has(c.id)).length;
          return `<div class="group-section">
          <div class="row between"><label class="group-box"><input type="checkbox" data-group="${g.id}" ${count === cameras.length ? "checked" : ""} ${count > 0 && count < cameras.length ? "data-some" : ""}>${e(g.name)}</label>
          <button class="text" data-do="solo" data-group="${g.id}" aria-label="Only ${e(g.name)}">Only</button></div>
          ${cameras.map((c) => `<label><input type="checkbox" data-camera="${c.id}" ${ws.visible.has(c.id) ? "checked" : ""}>${e(c.name)}<span class="id-tag">${e(c.id)}</span></label>`).join("")}
        </div>`;
        })
        .join("")}
      <button class="btn primary" data-do="finish-groups">${icon("check")}Done</button>
    </div>
  </div>`;
}
export function wireGroups(ws: Workspace, beforeChange?: () => void): Dispose {
  const pop = one("#groups");
  const anchor = one("[data-do=groups]");
  const show = (open: boolean) => {
    pop.hidden = !open;
    anchor.setAttribute("aria-expanded", String(open));
    if (open) one("[data-do=select-all]", pop).focus({ preventScroll: true });
    else anchor.focus({ preventScroll: true });
  };
  on("groups", () => show(pop.hidden));
  on("finish-groups", () => show(false));
  function update(keys: string[], only = false, open = true) {
    if (!keys.length) return;
    const set = new Set(only ? [] : ws.visible);
    const remove = !only && keys.every((k) => set.has(k));
    keys.forEach((k) => (remove ? set.delete(k) : set.add(k)));
    if (set.size) {
      ws.visible = set;
      if (!set.has(ws.selected)) ws.selected = [...set][0];
      ws.focus = false;
    } else toast("Keep at least one camera visible");
    const focus = document.activeElement as HTMLInputElement | null;
    const selector = focus?.dataset.camera
      ? `[data-camera="${focus.dataset.camera}"]`
      : focus?.dataset.group
        ? `input[data-group="${focus.dataset.group}"]`
        : "[data-do=finish-groups]";
    beforeChange?.();
    ws.refresh();
    one("#groups").hidden = !open;
    one("[data-do=groups]").setAttribute("aria-expanded", String(open));
    one(open ? selector : "[data-do=groups]").focus();
  }
  const keys = (group?: string) =>
    ws.plan.cameras.filter((c) => !group || c.group === group).map((c) => c.id);
  on("select-all", () => update(keys(), true, false));
  on("solo", (el) => update(keys(el.dataset.group), true, false));
  pop.querySelectorAll<HTMLInputElement>("input").forEach((input) => {
    input.indeterminate = input.hasAttribute("data-some");
    input.onchange = () =>
      update(input.dataset.camera ? [input.dataset.camera] : keys(input.dataset.group));
  });
  const click = (ev: Event) => {
    if (!pop.hidden && !(ev.target as Element).closest(".group-switch")) show(false);
  };
  const key = (ev: KeyboardEvent) => {
    if (ev.key === "Escape" && !pop.hidden) show(false);
  };
  document.addEventListener("pointerdown", click);
  document.addEventListener("keydown", key);
  return () => {
    document.removeEventListener("pointerdown", click);
    document.removeEventListener("keydown", key);
  };
}

export function preparedReferences(a: Archive) {
  return a.full025
    ? a.queries.filter(
        (x, i) =>
          a.queries.findIndex(
            (y) => y.seed.camera === x.seed.camera && y.seed.frame === x.seed.frame,
          ) === i,
      )
    : [];
}

/** Two saved references can have different methods and camera layouts. Keep their decision logs separate. */
export function references(ws: Workspace) {
  const q = ws.current,
    a = ws.data;
  if (a?.analysis && a.queries.length) {
    const options = a.queries.map((x, i) =>
      option(
        String(i),
        `${x.local!.name} · ${x.seed.camera} · ${ws.moment(a.origin + x.seed.second * 1000, true)} · f${x.seed.frame}`,
        q === x,
      ),
    );
    return `<label class="row small session-select">Reference<select id="reference" aria-label="Saved reference">${option("raw", "Measurements only", !q)}${options.join("")}</select></label>`;
  }
  if (!q || !a?.full025) return "";
  const seeds = preparedReferences(a);
  const methods = a.queries.filter((x) => x.seed.camera === q.seed.camera);
  return `<div class="row wrap reference-select">
 <label>Saved reference<select id="reference" aria-label="Saved reference" ${seeds.length === 1 ? "disabled" : ""}>
 ${seeds.map((x) => option(String(a.queries.indexOf(x)), `C${x.seed.camera} · f${x.seed.frame} · ${ws.moment(frameTime(a.origin, x.seed.frame), true).slice(4)} · ${x.cameras.length} views`, x.seed.camera === q.seed.camera)).join("")}</select></label>
 ${methods.length > 1 ? `<label>Method<select id="saved-method" aria-label="Saved method">${methods.map((x) => option(String(a.queries.indexOf(x)), x.method, x === q)).join("")}</select></label>` : `<small>${e(q.method)}</small>`}
 </div>`;
}

export function wireReferences(ws: Workspace, root: HTMLElement) {
  root.querySelectorAll<HTMLSelectElement>("#reference,#saved-method").forEach((el) => {
    el.onchange = () => {
      if (el.value === "raw") {
        ws.current = undefined;
        ws.floor = null;
        ws.k = 3;
        ws.hideEmpty = false;
        ws.showMeasurements = true;
        if (ws.page === "review") {
          ws.seek(ws.reportTime);
          ws.evidence = true;
          ws.go("playback");
          return;
        }
      } else {
        const q = ws.data!.queries[Number(el.value)];
        ws.setQuery(q, ws.page === "archive" && q.local ? undefined : ws.cursor);
        if (q.local) ws.showMeasurements = false;
      }
      ws.refresh();
      root.querySelector<HTMLElement>("#" + el.id)?.focus({ preventScroll: true });
    };
  });
}

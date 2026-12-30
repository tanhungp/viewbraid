import { check } from "./data.js";

const icons = {
  play: "M7 4l13 8-13 8z",
  pause: "M8 5v14m8-14v14",
  stepBack: "M5 5v14m14-14L9 12l10 7z",
  step: "M19 5v14M5 5l10 7-10 7z",
  camera: "M4 6h10q2 0 2 2v8q0 2-2 2H4q-2 0-2-2V8q0-2 2-2Zm12 4 6-3v10l-6-3",
  playback: "M3 4h18v16H3zM10 9l5 3-5 3z",
  grid: "M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z",
  archive: "M3 4h18v4H3zM5 8v12h14V8M10 12h4",
  folder: "M2 6q0-2 2-2h5l3 3h8q2 0 2 2v9a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2zM2 10h20",
  plan: "M3 3h18v18H3zM3 12h6m0-9v13m0 3v2m6-12h6m-6 0v6",
  branch:
    "M4 9a3 3 0 1 0 0 6 3 3 0 1 0 0-6ZM19 2a3 3 0 1 0 0 6 3 3 0 1 0 0-6Zm0 14a3 3 0 1 0 0 6 3 3 0 1 0 0-6ZM7 12h1q3 0 3-3v-1q0-3 3-3h2M8 12q3 0 3 3v1q0 3 3 3h2",
  expand: "M3 9V3h6m6 0h6v6m0 6v6h-6M9 21H3v-6",
  collapse: "M9 3v6H3m18 0h-6V3M3 15h6v6m6 0v-6h6",
  link: "M13 6l1.5-1.5a4 4 0 1 1 5 6L16 14a4 4 0 0 1-6 0m1 4-1.5 1.5a4 4 0 1 1-5-6L8 10a4 4 0 0 1 6 0",
  lock: "M6 10h12a1 1 0 0 1 1 1v9H5v-9a1 1 0 0 1 1-1Zm2 0V7a4 4 0 1 1 8 0v3M12 14v2",
  help: "M12 2a10 10 0 1 0 .001 0M9 9a3 3 0 1 1 5 2.2c-1.4 1-2 1-2 2.8m0 3h.01",
  info: "M12 2a10 10 0 1 0 .001 0M12 11v6m0-10h.01",
  plus: "M5 12h14M12 5v14",
  minus: "M5 12h14",
  close: "M6 6l12 12M18 6 6 18",
  down: "M6 9l6 6 6-6",
  right: "M9 6l6 6-6 6",
  left: "M15 6l-6 6 6 6",
  arrow: "M4 12h16m-6-6 6 6-6 6",
  check: "M4 12l5 5L20 6",
  upload: "M4 15v5h16v-5M12 15V3M7 8l5-5 5 5",
  download: "M4 15v5h16v-5M12 3v12m-5-5 5 5 5-5",
  undo: "M3 11h11a5 5 0 1 1 0 10H8M9 5l-6 6 6 6",
  trash: "M4 6h16m-14 0 1 15h10l1-15M9 6V3h6v3m-5 4v7m4-7v7",
  edit: "M15 5l4 4M4 16 17 3a1.4 1.4 0 0 1 2 0l2 2a1.4 1.4 0 0 1 0 2L8 20l-5 1z",
  calendar: "M3 5h18v16H3zM7 3v4m10-4v4M3 11h18",
  layers: "M12 3 2 8l10 5L22 8zM2 12l10 5 10-5M2 16l10 5 10-5",
  clock: "M12 2a10 10 0 1 0 .001 0M12 6v6l4 2",
  crosshair: "M3 8V3h5m8 0h5v5m0 8v5h-5m-8 0H3v-5m9-8a4 4 0 1 0 .01 0",
  list: "M3 5h.01M8 5h13M3 12h.01M8 12h13M3 19h.01M8 19h13",
  swap: "M3 7h18l-4-4M21 17H3l4 4",
  image: "M3 4h18v16H3zM3 17l6-6 5 5 3-3 4 4M16 8a1.5 1.5 0 1 0 .01 0",
  alert: "M12 3 2 20h20zM12 9v4m0 3h.01",
  pin: "M12 22Q4 14 4 9a8 8 0 0 1 16 0q0 5-8 13ZM12 6a3 3 0 1 0 .01 0",
  skip: "M5 5l7 7-7 7m7-14 7 7-7 7",
  sliders: "M3 7h7m4 0h7M3 17h12m4 0h2M12 5a2 2 0 1 0 .01 0M17 15a2 2 0 1 0 .01 0",
};
export type Icon = keyof typeof icons;
export function icon(key: Icon, size = 18) {
  return `<svg aria-hidden="true" class="icon" width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round"><path d="${icons[key]}"/></svg>`;
}
export function e(v: unknown): string {
  return String(v)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}
export function btn(action: string, name: string, shape: Icon, kind = "", only = false, attrs = "") {
  return `<button type="button" class="btn ${only ? "square" : ""} ${kind}" data-do="${e(action)}" ${only ? `aria-label="${e(name)}" title="${e(name)}"` : ""} ${attrs}>${icon(shape)}${only ? "" : e(name)}</button>`;
}
export function one<T extends Element = HTMLElement>(selector: string, root: ParentNode = document): T {
  const node = root.querySelector<T>(selector);
  check(node, `Control unavailable (${selector})`);
  return node;
}
export function all<T extends Element = HTMLElement>(
  selector: string,
  root: ParentNode = document,
): T[] {
  return Array.from(root.querySelectorAll<T>(selector));
}
export function on(
  action: string,
  fn: (el: HTMLButtonElement, ev: MouseEvent) => void,
  root: ParentNode = document,
) {
  all<HTMLButtonElement>(`[data-do="${action}"]`, root).forEach(
    (el) => (el.onclick = (ev) => fn(el, ev)),
  );
}
let timeout = 0;
export function toast(text: string) {
  const slot = one("#toast");
  slot.textContent = text;
  slot.classList.add("show");
  clearTimeout(timeout);
  timeout = window.setTimeout(() => slot.classList.remove("show"), 3600);
}
export function errorText(err: unknown) {
  return err instanceof Error ? err.message : "Could not complete this action";
}
export function download(name: string, doc: unknown) {
  const a = document.createElement("a");
  a.download = name;
  a.href = URL.createObjectURL(new Blob([JSON.stringify(doc, null, 2)], { type: "application/json" }));
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

export function modal(
  title: string,
  body: string,
  confirm = "Done",
  save?: (data: FormData, active: () => boolean) => void | Promise<void>,
) {
  const dlg = one<HTMLDialogElement>("#dialog");
  dlg.innerHTML = `<form>
    <div class="row between"><h2 id="dialog-title">${e(title)}</h2>${btn("close-modal", "Close", "close", "plain", true)}</div>
    <div class="dialog-body">${body}</div>
    <div class="problem" role="alert"></div>
    <div class="row end">${save ? btn("close-modal", "Cancel", "close", "plain") : ""}
    <button type="submit" class="btn primary">${e(confirm)}</button></div>
  </form>`;
  const form = one<HTMLFormElement>("form", dlg);
  on("close-modal", () => dlg.close(), dlg);
  form.onsubmit = async (ev) => {
    ev.preventDefault();
    const submit = one<HTMLButtonElement>("button[type=submit]", dlg);
    if (submit.disabled) return;
    submit.disabled = true;
    // File reading can outlast this dialog. Discard its result after Cancel
    // even if another operation has already reused the same <dialog>.
    const active = () => dlg.open && form.isConnected;
    try {
      await save?.(new FormData(form), active);
      if (active()) dlg.close();
    } catch (error) {
      if (active()) one(".problem", form).textContent = errorText(error);
    } finally {
      submit.disabled = false;
    }
  };
  dlg.showModal();
  return dlg;
}
export function empty(title: string, info: string, action = "", shape: Icon = "archive") {
  return `<section class="blank panel">${icon(shape, 34)}<h2>${e(title)}</h2><p>${e(info)}</p>${action}</section>`;
}
export function option(value: string, name: string, selected: boolean) {
  return `<option value="${e(value)}" ${selected ? "selected" : ""}>${e(name)}</option>`;
}

export function labelScore(n: number) {
  return Number.isInteger(n)
    ? n.toFixed(3)
    : n > 0.9995 && n < 1
      ? ">0.999"
      : n < 0.0005 && n > 0
        ? "<0.001"
        : n.toFixed(3);
}

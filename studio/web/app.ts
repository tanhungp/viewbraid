import { openSample } from "./fixtures.js";
import { layout } from "./layout.js";
import { editor } from "./editor.js";
import { library, folder } from "./library.js";
import { playback } from "./playback.js";
import { review } from "./review.js";
import { btn, one, on, e, errorText, icon, modal, toast, type Icon } from "./ui.js";
import { Workspace, type Page, type Dispose } from "./workspace.js";

const ws = new Workspace();
const root = one("#main");
const pages: Record<
  Page,
  { title: string; icon: Icon; show: (ws: Workspace, root: HTMLElement) => void | Dispose }
> = {
  playback: { title: "Playback", icon: "playback", show: playback },
  review: { title: "Review", icon: "branch", show: review },
  plan: { title: "Floor plan", icon: "plan", show: editor },
  archive: { title: "Archive", icon: "archive", show: library },
};
let cleanup: void | Dispose;
function help() {
  const build = document.querySelector<HTMLMetaElement>('meta[name="viewbraid-build"]')?.content;
  modal(
    "Using ViewBraid",
    `
    <p class="small">Studio · Continuous playback · ${build ? "Offline build " + e(build) : "Local server"}</p>
    <p>Local research workspace for generated or explicitly authorized, consented recordings. No live camera service is enabled.</p>
    ${
      ws.data?.historical
        ? `<h3>Archived playback</h3><p>Camera wall keeps the same camera order. Outside a control, use Space to play or pause. The arrows step one second, or 100 ms with Shift. The shared clock follows source timestamps. A camera that ends early goes blank.</p>
    ${
      ws.current
        ? `<h3>Top-K evidence</h3><p>Play video keeps cards on the same clock as the wall. Each second uses the saved ranking at its start. Select Show measured frame to see exact boxes. Backward steps between reports. Play clip previews one camera with the shared clock paused. Inspect opens that rank in Review.</p>
    <h3>Saved references</h3><p>Each query has one recorded reference. Multiple boxes are alternatives. Choose a saved reference in the menu or pause on its exact frame and select its dashed outline. No new search runs. Notes stay separate by query and method. Export each Review log before reloading or replacing an archive.</p>
    <h3>Display filters</h3><p>Rank scores order candidates. Min score changes only which cards are visible. Hide empty reports affects the navigation arrows. Direct jumps and Play video keep every second.</p>`
        : "<h3>Playback only</h3><p>This recording has no prepared reports. Studio displays the recorded frames without running a search.</p>"
    }
    <h3>Camera layout</h3><p>Room connections come from the paper. The separate counts use existing aggregate labels. Neither establishes camera overlap.</p>`
        : `<h3>Playback</h3><p>Use Space to play or pause. Arrow keys move one second, or 100 ms with Shift. Select a camera to bring its page into view. The clock is shared, with best-effort browser synchronization. After pausing between seconds, use the crosshair next to the time to snap to the start of the current second. Recorded boxes shows stored samples at those instants.</p>
    <h3>Top-K evidence</h3><p>Video follows the shared clock. Ranks come from the last whole second. Choose Show measured frame for a saved box and Back · steps for earlier reports.</p>
    ${
      ws.data?.analysis
        ? `<h3>Local measurements</h3><p>In the wall, pause at a whole second and select a recorded box to inspect its file timestamp. Pixel change compares two samples from the same file. Detector scores describe independent proposals. Neither mode assigns identities.</p>
    <h3>Saved region comparisons</h3><p>Use Recorded boxes on the paused camera wall. Save a reference selection and run the command shown there on a local authorized collection. Export any review notes before reopening the folder. A saved comparison ranks existing regions by similarity in both time directions. Measurements only restores the independent box scores. Use Review log to save decisions for each reference.</p>`
        : ws.current
          ? `<h3>Review</h3><p>${ws.data?.demo ? "Start with the demo’s orange cart. Pause on a whole second and choose a dashed cart box to open its previously measured example." : "The selected search supplies the reference and ranked reports. Outside excerpt means the recording was not included for that second."} A branch compares one measured box with the reference. Min score filters the displayed ranking. Hide empty reports skips them with the arrows, while the timeline retains every second. Play a short snippet and record your own decision. Use Review log to save it.</p>`
          : "<h3>Recordings</h3><p>Choose Archive → Open folder. For files without a clock, confirm a shared start or prepare a manifest and measurements using studio.collection.</p>"
    }
    <h3>Floor plan</h3><p>Use Camera graph without a floor plan or place cameras on an optional map. The diagram supports navigation. No route proves an identity.</p>`
    }
    <h3>Privacy</h3><p>Imported media and manual reviews stay in the current tab. The demo plan uses local browser storage. Keep downloaded indexes, plans and decisions private. ${document.getElementById("private-replay") ? "Reloading restores the original private replay and clears unsaved work. Keep this viewer and its folder private." : "Reloading clears imported files."}</p>`,
  );
}

function header() {
  const el = one("#header");
  const mark = one<HTMLLinkElement>("link[rel=icon]").href;
  el.innerHTML = `<div class="top">
    <span class="brand"><img width="36" height="36" alt="" src="${mark}">ViewBraid</span>
    <nav aria-label="Workspace">${(Object.keys(pages) as Page[]).map((key) => `<button data-do="nav" data-page="${key}" ${ws.page === key ? 'aria-current="page"' : ""}>${icon(pages[key].icon, 19)}${pages[key].title}</button>`).join("")}</nav>
    <div class="row local">${icon("lock", 15)}Local only ${btn("help", "Workspace guide", "help", "plain", true)}</div>
    </div>`;
  on(
    "nav",
    (button) => {
      const page = button.dataset.page as Page;
      if (ws.page === "review" && page === "playback" && ws.current) {
        ws.reportPlayback(ws.chosen?.camera);
        return;
      }
      if (ws.page === "playback" && page === "review" && ws.current) {
        ws.reportAtPlayhead();
      }
      if (page !== ws.page) ws.go(page);
    },
    el,
  );
  on("help", help, el);
}
ws.refresh = () => {
  cleanup?.();
  cleanup = undefined;
  pages.plan = ws.data?.historical
    ? { title: "Camera layout", icon: "plan", show: layout }
    : { title: "Floor plan", icon: "plan", show: editor };
  document.title = `${pages[ws.page].title} · ViewBraid`;
  root.dataset.page = ws.page;
  header();
  cleanup = pages[ws.page].show(ws, root);
  const session = root.querySelector<HTMLSelectElement>("#session");
  if (session)
    session.onchange = () => {
      if (session.value === ":choose") {
        session.value = ws.data!.recording;
        folder(ws);
      } else ws.switchSession(session.value);
    };
};
async function start() {
  try {
    const sample = await openSample();
    ws.sampleAvailable = !!sample;
    ws.open(sample);
    if (!sample) ws.page = "archive";
  } catch (err) {
    ws.open();
    ws.page = "archive";
    toast(errorText(err));
  }
  ws.refresh();
}
void start();

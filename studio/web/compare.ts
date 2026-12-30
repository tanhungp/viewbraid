import { Player, screen, Transport } from "./media.js";
import type { Query, Suggestion } from "./search.js";
import { btn, e, icon, modal, on, one } from "./ui.js";
import type { Workspace } from "./workspace.js";

/** A local, relative-time comparison. The two source clocks intentionally stay distinct. */
export function compare(ws: Workspace, q: Query, item: Suggestion) {
  const a = ws.data!;
  const points = [
    { box: q.seed, time: ws.seedTime, label: "Reference" },
    {
      box: item,
      time: ws.reportTime,
      label: `Rank ${item.rank} · ${q.local ? "Unresolved" : q.reports[ws.cursor].state === "unknown" ? "Withheld" : "Candidate"}`,
    },
  ];
  const first = -Math.min(2000, ...points.map((p) => Math.floor(p.time - a.from)));
  const last = Math.min(2000, ...points.map((p) => Math.floor(a.to - 1 - p.time)));
  const dialog = modal(
    "Compare snippets",
    `
 <div id="compare-clips">
 ${points
   .map(
     ({ box, label }, i) => `<section>
  <div class="row between wrap"><h3>${e(ws.name(box.camera))}</h3><span class="badge">${label}</span></div>
  <div class="compare-view" id="pair-${i}">${screen}</div>
  <div class="row between"><span class="mono" id="pair-clock-${i}"></span><small>${ws.clockType}</small></div>
 </section>`,
   )
   .join("")}
 </div>
 <div class="scrub-pair">
 ${btn("pair-play", "Play both", "play", "primary")}
 <input type="range" id="pair-time" aria-label="Offset from each measured frame" min="${first}" max="${last}" step="1" value="0">
 <output for="pair-time" class="mono" id="pair-offset"></output>
 ${btn("pair-center", "Show boxes", "crosshair")}
 </div>
 <p>Both clips move by the same offset from their own timestamps. Boxes appear at zero.</p>`,
  );
  const pair = one("#compare-clips", dialog);
  const players = points.map(({ box, time }, i) => {
    const player = new Player(one(`#pair-${i}`, dialog), a, box.camera);
    player.mark(box, q, time);
    return player;
  });
  const clocks = points.map((_, i) => one(`#pair-clock-${i}`, dialog));
  const input = one<HTMLInputElement>("#pair-time", dialog);
  const offset = one("#pair-offset", dialog);
  const toggle = one<HTMLButtonElement>("[data-do=pair-play]", dialog);
  let dt = 0;
  const transport = new Transport((elapsed) => {
    dt += elapsed;
    if (dt >= last || document.hidden) {
      stop(0);
      return false;
    }
    paint();
    return true;
  });
  function paint() {
    players.forEach((p, i) => {
      const time = points[i].time + dt;
      p.show(time, transport.playing);
      clocks[i].textContent = ws.moment(time, true);
    });
    input.value = String(Math.round(dt));
    offset.textContent = `${dt > 0 ? "+" : ""}${(dt / 1000).toFixed(3)} s`;
    input.setAttribute("aria-valuetext", offset.textContent);
  }
  function stop(time: number) {
    transport.pause();
    dt = time;
    toggle.innerHTML = icon("play") + "Play both";
    paint();
  }
  on(
    "pair-play",
    () => {
      if (transport.playing) {
        stop(dt);
        return;
      }
      if (dt === 0 || dt >= last) dt = first;
      toggle.innerHTML = icon("pause") + "Pause both";
      transport.play();
    },
    dialog,
  );
  on("pair-center", () => stop(0), dialog);
  input.oninput = () => stop(input.valueAsNumber);
  const blur = () => {
    if (document.hidden) stop(dt);
  };
  document.addEventListener("visibilitychange", blur);
  dialog.addEventListener(
    "close",
    () => {
      document.removeEventListener("visibilitychange", blur);
      transport.pause();
      players.forEach((p) => p.destroy());
      pair.remove();
    },
    { once: true },
  );
  paint();
}

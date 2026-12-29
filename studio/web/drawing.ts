import { type Plan, cone, onArc } from "./plan.js";
import { e } from "./ui.js";

const palette = ["#077e79", "#6558bb", "#286bae", "#ad6040", "#935083", "#467331"];

export function colour(plan: Plan, group: string) {
  return palette[plan.groups.findIndex((g) => g.id === group) % palette.length];
}

function fixture(x: number, y: number, w: number, count: number) {
  const slots = Array.from(
    { length: count },
    (_, i) =>
      `<rect x="${x + 5 + (i * (w - 8)) / count}" y="${y + 4}" width="${(w - 8) / count - 3}" height="21" rx="1" />`,
  );
  return `<g stroke="#b6c5cb" stroke-width="1.5" fill="#edf1f3"><rect x="${x}" y="${y}" width="${w}" height="29" rx="3" fill="#f9fbfc"/>${slots.join("")}</g>`;
}

/** Use the same schematic for navigation and editing. Decoration belongs to the demo alone. */
export function draw(
  plan: Plan,
  selected: string,
  opts: {
    demo?: boolean;
    compact?: boolean;
    cones?: boolean;
    links?: boolean;
    linking?: boolean;
    rooms?: boolean;
  } = {},
) {
  const compact = opts.compact;
  const rooms = plan.rooms
    .map((r, i) => {
      const { x, y, w, h } = r;
      const inset = opts.demo && !plan.image && w === 390 && h === 230;
      const right = x >= 500,
        bottom = y > 310;
      const side = right ? x : x + w;
      const dy = bottom ? y + 48 : y + h - 100;
      const delta = right ? 1 : -1;
      return `<g ${!compact ? `data-room="${i}"` : ""}>
      <rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${plan.image ? "#f6fafb33" : "#fcfdfd"}" stroke="#83959f" stroke-width="${compact ? 6 : 4}" rx="2"/>
      ${
        inset
          ? `<path d="M${side} ${dy}v52" stroke="#fcfdfd" stroke-width="7"/>
      <path d="M${side} ${dy}h${52 * delta}A52 52 0 0 ${right ? 1 : 0} ${side} ${dy + 52}" fill="none" stroke="#9fadb4" stroke-width="2"/>
      ${fixture(right ? x + 24 : x + 170, bottom ? y + h - 50 : y + 18, 196, 7)}
      ${fixture(right ? x + w - 191 : x + 16, bottom ? y + 21 : y + h - 50, 175, 5)}
      <path d="M${x + 18} ${y + h / 2}h${w - 36}" stroke="#d2dce1" stroke-width="2" stroke-dasharray="12 8"/>`
          : ""
      }
      ${!compact ? `<text x="${x + w / 2}" y="${y + h / 2 + 5}" stroke="#fcfdfd" stroke-width="8" paint-order="stroke" fill="#596d76" text-anchor="middle" font-weight="600" font-size="16">${e(r.name)}</text>` : ""}
    </g>`;
    })
    .join("");
  const cameras = plan.cameras.filter((c) => c.placed);
  const arcs = cameras
    .map((c) => {
      const tone = colour(plan, c.group);
      return `<path d="${cone(c)}" fill="${tone}" fill-opacity="${c.id === selected ? 0.24 : 0.12}" stroke="${tone}" stroke-opacity=".62" stroke-width="${compact ? 4 : 1.6}" stroke-dasharray="5 4" pointer-events="none"/>`;
    })
    .join("");
  const active = cameras.find((c) => c.id === selected);
  let controls = "";
  if (active && !compact && opts.cones !== false) {
    const tint = colour(plan, active.group);
    controls = `<g aria-hidden="true">
      <path d="M${active.x} ${active.y}L${onArc(active, active.heading)}" stroke="${tint}" stroke-opacity=".65" stroke-dasharray="4 4" fill="none" pointer-events="none"/>
      ${[-1, 0, 1]
        .map(
          (
            side,
          ) => `<g class="handle" data-handle="${side ? "angle" : "direction"}" data-id="${active.id}" transform="translate(${onArc(active, active.heading + (side * active.angle) / 2)})">
       <title>${side ? "Drag to adjust field width" : "Drag to aim and adjust reach"}</title>
       <circle r="15" fill="transparent"/>
       <circle r="${side ? 6 : 8}" fill="#fff" stroke="${tint}" stroke-width="2.5"/>
       ${side ? "" : `<circle r="4" fill="${tint}"/>`}
      </g>`,
        )
        .join("")}
    </g>`;
  }
  const links = plan.links
    .map((edge) => {
      const a = cameras.find((c) => c.id === edge.from),
        b = cameras.find((c) => c.id === edge.to);
      if (!a || !b) return "";
      const dx = b.x - a.x,
        dy = b.y - a.y,
        d = Math.hypot(dx, dy);
      if (d < 1) return "";
      const endGap = Math.min(compact ? 50 : 32, d * 0.35);
      const reverse = plan.links.some((l) => l.to === a.id && l.from === b.id);
      const shift = reverse ? 13 : 0;
      const path = `M${a.x + (dx * endGap) / d - (shift * dy) / d} ${a.y + (dy * endGap) / d + (shift * dx) / d} L${b.x - (dx * endGap) / d - (shift * dy) / d} ${b.y - (dy * endGap) / d + (shift * dx) / d}`;
      const active = a.id === selected;
      const tone = active ? "#087975" : "#536477";
      return `<g pointer-events="none"><path d="${path}" stroke="#fff" stroke-width="${compact ? 11 : 7}"/>
     <path d="${path}" stroke="${tone}" stroke-width="${compact ? 7 : 3}" marker-end="url(#${active ? "highlight" : "normal"})" stroke-dasharray="${compact ? "15 10" : "8 5"}"/></g>`;
    })
    .join("");
  const pins = cameras
    .map((c) => {
      const tint = colour(plan, c.group),
        r = compact ? 43 : 21;
      const action = opts.linking ? "Connect to" : "Select";
      return `<g class="pin" tabindex="0" role="button" aria-label="${action} ${e(c.name)} (${e(c.id)})" data-pin="${c.id}" transform="translate(${c.x} ${c.y})">
      <title>${e(c.name)}</title>
      <circle class="pin-focus" r="${r + 6}" fill="none" stroke="${c.id === selected ? tint : "transparent"}" stroke-width="${compact ? 7 : 3}"/>
      <circle r="${r}" fill="${tint}" stroke="#fff" stroke-width="${compact ? 7 : 3}"/>
      <text fill="white" y="${compact ? 15 : 6}" font-size="${compact ? 43 : 16}" text-anchor="middle" font-weight="750">${e(c.id.length > 3 ? c.id.slice(-3) : c.id)}</text>
    </g>`;
    })
    .join("");
  return `<svg class="map" role="group" aria-label="Camera diagram" viewBox="0 0 1000 640" xmlns="http://www.w3.org/2000/svg">
    <defs>
      ${["normal", "highlight"].map((key, i) => `<marker id="${key}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="${compact ? 5 : 4}" markerHeight="${compact ? 5 : 4}" orient="auto-start-reverse"><path d="M0 0L10 5 0 10Z" fill="${i ? "#087975" : "#536477"}"/></marker>`).join("")}
      <pattern id="dots" width="20" height="20" patternUnits="userSpaceOnUse"><circle cx="10" cy="10" r="1.1" fill="#b6c4cb"/></pattern>
    </defs>
    <rect width="1000" height="640" fill="#f1f5f7"/>
    <rect width="1000" height="640" fill="url(#dots)"/>
    ${plan.image ? `<image width="1000" height="640" href="${e(plan.image)}" preserveAspectRatio="xMidYMid meet"/>` : ""}
    ${opts.rooms !== false ? rooms : ""}
    ${opts.cones !== false ? arcs : ""}
    ${opts.links !== false ? links : ""}
    ${controls}
    ${pins}
  </svg>`;
}

export function pins(root: ParentNode, choose: (key: string) => void) {
  root.querySelectorAll<SVGGElement>("[data-pin]").forEach((pin) => {
    pin.onclick = () => choose(pin.dataset.pin!);
    pin.onkeydown = (ev) => {
      if (ev.key === "Enter" || ev.key === " ") {
        ev.preventDefault();
        choose(pin.dataset.pin!);
      }
    };
  });
}

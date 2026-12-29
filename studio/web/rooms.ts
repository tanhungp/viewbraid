import type { Plan } from "./plan.js";

// CHIRLA, Capture Setup and Fig. 1, doi:10.1038/s41597-025-06425-3.
// Positions are for the diagram only. They are never passed to a search or to plan.links.
export const rooms = [
  { id: "O1", name: "Office", cameras: ["1"], x: 400, y: 72 },
  { id: "L2", name: "Lab", cameras: ["2", "3"], x: 400, y: 232 },
  { id: "L3", name: "Lab", cameras: ["4"], x: 674, y: 232 },
  { id: "H1", name: "Corridor", cameras: ["5", "6"], x: 400, y: 392 },
  { id: "L1", name: "Lab", cameras: ["7"], x: 126, y: 232 },
];
export const doors = [
  ["O1", "L2"],
  ["L2", "L3"],
  ["H1", "L1"],
  ["H1", "L2"],
  ["H1", "L3"],
];
const zone = (camera: string) => rooms.find((r) => r.cameras.includes(camera))?.id;
export function groupRooms(plan: Plan, recording = "025") {
  plan.name = "Recording " + recording;
  plan.groups = rooms.map(({ id, name }) => ({ id, name: name + " " + id }));
  for (const c of plan.cameras) c.group = zone(c.id)!;
  return plan;
}
export function roomRelation(a: string, b: string) {
  const first = zone(a),
    second = zone(b);
  if (!first || !second) return "Unknown room";
  if (a === b) return first + " · Same camera";
  if (first === second) return first + " · Same area";
  const direct = doors.some((pair) => pair.includes(first) && pair.includes(second));
  return first + " / " + second + (direct ? " · Shared doorway" : " · No direct door documented");
}
export function diagram(selected: string, mini = false) {
  const nodes = rooms.map(
    (
      r,
    ) => `<g transform="translate(${r.x},${r.y})" class="${r.cameras.includes(selected) ? "highlight" : ""}">
    <rect x="-105" y="-54" width="210" height="108" rx="17"/>
    <text y="-7">${mini ? r.id : r.name + " " + r.id}</text>
    <text y="32">${r.cameras.map((c) => "C" + c).join(" · ")}</text>
  </g>`,
  );
  const lines = doors.map(([from, to]) => {
    const a = rooms.find((r) => r.id === from)!,
      b = rooms.find((r) => r.id === to)!;
    return `<path data-door="${from}-${to}" d="M${a.x} ${a.y}H${b.x}V${b.y}"/>`;
  });
  return `<svg class="rooms ${mini ? "mini" : ""}" viewBox="0 0 800 464" aria-hidden="true">${lines.join("")}${nodes.join("")}</svg>`;
}

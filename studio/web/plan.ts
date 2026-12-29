import { check, clamp, id, label, list, num, record } from "./data.js";

/** Map coordinates are diagram units. No metric or identity inference is implied. */
export const WIDTH = 1000,
  HEIGHT = 640;
export type Group = { id: string; name: string };
export type Camera = Group & {
  group: string;
  x: number;
  y: number;
  heading: number;
  angle: number;
  range: number;
  placed: boolean;
};
// Synthetic stills only. Coordinates are integer pixels in the 768 × 432 depot clip.
export type Region = [number, number, number, number];
export type PairRegions = { scene: "depot-background-v1"; from: Region; to: Region };
export type Relation = "unknown" | "overlap" | "gap";
export type Link = {
  from: string;
  to: string;
  seconds: number | null;
  coverage?: Relation;
  regions?: PairRegions;
};
export function reverseRegions(regions: PairRegions): PairRegions {
  return { scene: regions.scene, from: [...regions.to], to: [...regions.from] };
}
/** Only an existing reverse arrow shares the pair's geometry. Never create an inferred route. */
export function configureLink(plan: Plan, edge: Link, index?: number): Plan {
  const next = structuredClone(plan);
  if (index !== undefined) next.links[index] = edge;
  else next.links.push(edge);
  const reverse = next.links.find((l) => l.from === edge.to && l.to === edge.from);
  if (reverse && reverse !== edge) {
    reverse.coverage = edge.coverage ?? "unknown";
    if (edge.regions) reverse.regions = reverseRegions(edge.regions);
    else delete reverse.regions;
  }
  return next;
}

export function parseRegion(raw: unknown): Region {
  const values = list(raw, "rectangle coordinates", 4);
  check(
    values.length === 4 && values.every((v) => Number.isSafeInteger(v)),
    "Use whole pixel coordinates for both scene regions",
  );
  const [x, y, w, h] = values as Region;
  check(
    x >= 0 && y >= 0 && w > 0 && h > 0 && x + w <= 768 && y + h <= 432,
    "Keep both scene regions inside the frame",
  );
  return [x, y, w, h];
}
export const relationName = (link: Link) =>
  ({ unknown: "Unknown", overlap: "Overlap", gap: "Gap" })[link.coverage ?? "unknown"];
export const estimate = (link: Link) =>
  link.seconds === null ? "Time unknown" : `${link.seconds} s estimate`;
export type Room = { name: string; x: number; y: number; w: number; h: number };
export type Plan = {
  version: 1;
  name: string;
  groups: Group[];
  cameras: Camera[];
  links: Link[];
  rooms: Room[];
  image?: string;
};

export function camera(key: string, group: string, index: number): Camera {
  return {
    id: key,
    name: key.length <= 29 ? `Camera ${key}` : `Camera ${key.slice(0, 13)}…${key.slice(-15)}`,
    group,
    x: 100 + (index % 5) * 200,
    y: 100 + (Math.floor(index / 5) % 4) * 130,
    heading: 45,
    angle: 70,
    range: 180,
    placed: false,
  };
}
export function blank(keys: string[] = []): Plan {
  return {
    version: 1,
    name: "New site",
    groups: [{ id: "g1", name: "Main floor" }],
    cameras: keys.map((key, i) => camera(key, "g1", i)),
    links: [],
    rooms: [],
  };
}

export function depot(): Plan {
  return {
    version: 1,
    name: "Parcel depot",
    groups: [
      { id: "in", name: "Inbound" },
      { id: "out", name: "Outbound" },
    ],
    cameras: [
      {
        id: "1",
        name: "Receiving",
        group: "in",
        x: 130,
        y: 128,
        heading: 32,
        angle: 68,
        range: 281,
        placed: true,
      },
      {
        id: "2",
        name: "Sort lane",
        group: "in",
        x: 836,
        y: 120,
        heading: 151,
        angle: 72,
        range: 266,
        placed: true,
      },
      {
        id: "3",
        name: "Packing",
        group: "out",
        x: 865,
        y: 506,
        heading: 214,
        angle: 76,
        range: 253,
        placed: true,
      },
      {
        id: "4",
        name: "Dispatch",
        group: "out",
        x: 134,
        y: 505,
        heading: 324,
        angle: 70,
        range: 264,
        placed: true,
      },
    ],
    rooms: [
      { name: "Receiving", x: 50, y: 54, w: 390, h: 230 },
      { name: "Sort lane", x: 560, y: 54, w: 390, h: 230 },
      { name: "Dispatch", x: 50, y: 356, w: 390, h: 230 },
      { name: "Packing", x: 560, y: 356, w: 390, h: 230 },
    ],
    links: [
      { from: "1", to: "2", seconds: 1 },
      { from: "2", to: "3", seconds: 1 },
      { from: "3", to: "4", seconds: 0 },
    ],
  };
}

export function parsePlan(input: unknown): Plan {
  const doc = record(input, "site plan");
  check(doc.version === 1, "Expected a version 1 site plan");
  const named = (raw: unknown) => {
    const item = record(raw, "camera or group");
    return { id: id(item.id), name: label(item.name, 36) };
  };
  const groups = list(doc.groups, "groups", 24).map(named);
  const groupIDs = new Set(groups.map((g) => g.id));
  check(
    groups.length && groupIDs.size === groups.length,
    "Provide at least one group with distinct IDs",
  );
  check(
    new Set(groups.map((g) => g.name.toLowerCase())).size === groups.length,
    "Group names must be unique",
  );
  const cameras = list(doc.cameras, "cameras", 128).map((raw) => {
    const c = record(raw, "camera"),
      group = id(c.group);
    check(groupIDs.has(group) && typeof c.placed === "boolean", "Invalid camera group or placement");
    return {
      ...named(raw),
      group,
      placed: c.placed,
      x: num(c.x, "x", 0, WIDTH),
      y: num(c.y, "y", 0, HEIGHT),
      heading: num(c.heading, "heading", 0, 359),
      angle: num(c.angle, "field of view", 5, 175),
      range: num(c.range, "reach", 30, 600),
    };
  });
  const keys = new Set(cameras.map((c) => c.id));
  check(cameras.length === keys.size, "Camera IDs must be unique");
  const pairs = new Set<string>();
  const links = list(doc.links, "directed links", 512).map((raw) => {
    const link = record(raw, "link"),
      from = id(link.from),
      to = id(link.to);
    check(
      keys.has(from) && keys.has(to) && from !== to,
      "A link needs two different cameras on the plan",
    );
    check(!pairs.has(from + ":" + to), "Duplicate directed link");
    pairs.add(from + ":" + to);
    const edge: Link = {
      from,
      to,
      seconds: link.seconds === null ? null : num(link.seconds, "estimated travel seconds", 0, 86400),
    };
    if (link.coverage !== undefined) {
      check(
        link.coverage === "unknown" || link.coverage === "overlap" || link.coverage === "gap",
        "Invalid view relationship",
      );
      edge.coverage = link.coverage;
    }
    if (link.regions !== undefined) {
      const r = record(link.regions, "scene regions");
      check(
        r.scene === "depot-background-v1" && [from, to].every((k) => /^[1-4]$/.test(k)),
        "Use two generated depot frames",
      );
      edge.regions = { scene: "depot-background-v1", from: parseRegion(r.from), to: parseRegion(r.to) };
    }
    return edge;
  });
  const lookup = new Map(links.map((l) => [l.from + ":" + l.to, l]));
  for (const link of links) {
    const reverse = lookup.get(link.to + ":" + link.from);
    if (!reverse) continue;
    check(
      (link.coverage ?? "unknown") === (reverse.coverage ?? "unknown"),
      "The two directions disagree about coverage",
    );
    check(
      JSON.stringify(link.regions) ===
        JSON.stringify(reverse.regions && reverseRegions(reverse.regions)),
      "The two directions disagree about scene regions",
    );
  }
  const rooms = list(doc.rooms, "rooms", 128).map((raw) => {
    const r = record(raw, "room"),
      x = num(r.x, "room x", 0, WIDTH),
      y = num(r.y, "room y", 0, HEIGHT);
    return {
      name: label(r.name, 32),
      x,
      y,
      w: num(r.w, "room width", 40, WIDTH - x),
      h: num(r.h, "room depth", 40, HEIGHT - y),
    };
  });
  const plan: Plan = { version: 1, name: label(doc.name, 48), groups, cameras, rooms, links };
  if (doc.image !== undefined) {
    check(
      typeof doc.image === "string" &&
        doc.image.length <= 3_000_000 &&
        /^data:image\/(png|jpeg);base64,[A-Za-z0-9+/]+=*$/.test(doc.image),
      "Use a small embedded JPEG or PNG floor plan",
    );
    plan.image = doc.image;
  }
  return plan;
}

export function withCameras(plan: Plan, keys: Iterable<string>): Plan {
  const result = structuredClone(plan);
  for (const key of keys)
    if (!result.cameras.some((c) => c.id === key))
      result.cameras.push(camera(key, result.groups[0].id, result.cameras.length));
  return parsePlan(result);
}
export function onArc(cam: Camera, deg: number) {
  const r = (deg * Math.PI) / 180;
  return `${cam.x + cam.range * Math.cos(r)} ${cam.y + cam.range * Math.sin(r)}`;
}
export function adjustCone(cam: Camera, handle: "direction" | "angle", x: number, y: number) {
  const dx = x - cam.x,
    dy = y - cam.y;
  if (dx === 0 && dy === 0) return;
  const bearing = (Math.atan2(dy, dx) * 180) / Math.PI;
  if (handle === "direction") {
    cam.heading = (360 + Math.round(bearing)) % 360;
    cam.range = clamp(Math.round(Math.hypot(dx, dy)), 30, 600);
  } else {
    const delta = Math.abs(((bearing - cam.heading + 540) % 360) - 180);
    cam.angle = clamp(Math.round(delta * 2), 5, 175);
  }
}
export function cone(cam: Camera) {
  const point = (deg: number) => onArc(cam, deg);
  return `M ${cam.x} ${cam.y} L ${point(cam.heading - cam.angle / 2)} A ${cam.range} ${cam.range} 0 0 1 ${point(cam.heading + cam.angle / 2)} Z`;
}

export function linkSummary(plan: Plan, from: string, to: string) {
  if (from === to) return "Same camera";
  const edge = plan.links.find((l) => l.from === from && l.to === to);
  if (!edge) return "No direct link drawn";
  return `${relationName(edge)} · ${estimate(edge)}`;
}

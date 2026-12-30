import { check, id, int, list, record, utc, readJson, resolution } from "./data.js";
import { addHandoff, applyBenchmarkProfile } from "./benchmark.js";
import { parseSearch, parseBox, type Box, type Query } from "./search.js";

export type Segment = {
  camera: string;
  path: string;
  start: number;
  end: number;
  frameCount?: number;
  media: File | string;
};
export type Measurements = {
  method: string;
  width: number;
  height: number;
  samples: Map<string, Box[]>;
};
export type Archive = {
  recording: string;
  origin: number;
  absolute: boolean;
  explicitOrigin: boolean;
  from: number;
  to: number;
  segments: Segment[];
  lanes: Map<string, Segment[]>;
  queries: Query[];
  measurements?: Measurements;
  seeds?: Map<string, Query>;
  demo: boolean;
  scenes?: Map<string, string>;
  source: string;
  credit?: string;
  /** A full 025 archive with a prepared review. Both sessions also support video only. */
  full025?: boolean;
  historical?: boolean;
  secondSession?: Archive;
  coVisibility?: { total: number; multi: number; pairs: [string, number][] };
};

function pathOf(v: unknown): string {
  check(
    typeof v === "string" &&
      v.length <= 384 &&
      v.split("/").every((p) => p !== "." && p !== ".." && /^[A-Za-z0-9_. ()-]+$/.test(p)),
    "Use relative file paths with simple names",
  );
  return v;
}
const partition =
  /^(\d{4})\/(\d\d)\/(\d\d)\/([^/]+)\/(\d{4})(\d\d)(\d\d)T(\d\d)(\d\d)(\d\d)(\.\d{3})?Z_(\d+)(ms|s)\.(mp4|webm|m4v)$/i;
export function parsePartition(name: string) {
  const m = partition.exec(name);
  check(m, "Use YYYY/MM/DD/camera/YYYYMMDDTHHMMSS.sssZ_12000ms.mp4 or provide archive.json");
  check(m[1] === m[5] && m[2] === m[6] && m[3] === m[7], "UTC date and folder partition disagree");
  const start = utc(`${m[5]}-${m[6]}-${m[7]}T${m[8]}:${m[9]}:${m[10]}${m[11] ?? ""}Z`);
  const duration = int(
    Number(m[12]) * (m[13].toLowerCase() === "s" ? 1000 : 1),
    "duration in ms",
    1,
    86400000,
  );
  return { path: name, camera: id(m[4]), start, end: start + duration };
}

export function index(
  segments: Segment[],
  recording: string,
  origin: number,
  queries: Query[] = [],
  explicitOrigin = true,
): Archive {
  check(
    Number.isSafeInteger(origin) && Number.isFinite(new Date(origin).getTime()),
    "Invalid archive origin",
  );
  const lanes = new Map<string, Segment[]>();
  const paths = new Set<string>();
  let from = Infinity,
    to = -Infinity;
  for (const s of segments.toSorted((a, b) => a.start - b.start)) {
    check(!paths.has(s.path), "Duplicate archive path");
    paths.add(s.path);
    check(
      s.end > s.start &&
        Number.isSafeInteger(s.start) &&
        Number.isSafeInteger(s.end) &&
        Number.isFinite(new Date(s.end).getTime()),
      "Invalid recording interval",
    );
    const lane = lanes.get(s.camera) ?? [];
    check(
      !lane.length || lane[lane.length - 1].end <= s.start,
      `Overlapping segments on camera ${s.camera}`,
    );
    lane.push(s);
    lanes.set(s.camera, lane);
    from = Math.min(from, s.start);
    to = Math.max(to, s.end);
  }
  for (const q of queries) {
    check(q.recording === recording, "The search and archive recording IDs differ");
    const end = origin + q.reports.length * 1000;
    if (!segments.length) {
      from = origin;
      to = end;
    } else {
      check(
        q.cameras.some((camera) => lanes.get(camera)?.length),
        "No matching camera IDs",
      );
      const included = new Set(q.cameras);
      check(
        segments.some((s) => included.has(s.camera) && s.start < end && s.end > origin),
        "The search and recording clocks do not overlap on a matching camera",
      );
    }
    for (const camera of q.cameras) if (!lanes.has(camera)) lanes.set(camera, []);
  }
  check(lanes.size > 0 && lanes.size <= 128, "Expected 1–128 cameras");
  return {
    recording,
    origin,
    absolute: segments.length > 0,
    explicitOrigin,
    from,
    to,
    segments,
    lanes,
    queries,
    demo: false,
    source: "Local files",
  };
}

/** Reports can describe a longer time span than a locally selected excerpt. */
export function excerptRange(a: Archive) {
  if (a.absolute || !a.segments.length || !a.queries.length) return "";
  if (a.from === 0 && a.to >= a.queries[0].reports.length * 1000) return "";
  const first = Math.ceil(a.from / 1000);
  const last = Math.ceil(a.to / 1000) - 1;
  return first <= last ? `Video at reports ${first}–${last}` : "No whole report within this excerpt";
}

export function findSegment(lane: Segment[] | undefined, t: number): Segment | undefined {
  if (!lane) return;
  let lo = 0,
    hi = lane.length;
  while (lo < hi) {
    const mid = Math.floor((lo + hi) / 2);
    if (lane[mid].start <= t) lo = mid + 1;
    else hi = mid;
  }
  const s = lane[lo - 1];
  return s && t < s.end ? s : undefined;
}

export function gaps(lane: Segment[], from: number, to: number) {
  const out: { start: number; end: number }[] = [];
  let cursor = from;
  for (const s of lane) {
    if (s.start > cursor) out.push({ start: cursor, end: Math.min(s.start, to) });
    cursor = Math.max(cursor, s.end);
    if (cursor >= to) break;
  }
  if (cursor < to) out.push({ start: cursor, end: to });
  return out;
}

export function manifest(
  input: unknown,
  resolve: (path: string) => string | File,
  queries: Query[] = [],
): Archive {
  const doc = record(input, "archive");
  check(doc.version === 1, "Expected archive version 1");
  check(
    doc.clock === undefined || doc.clock === "utc" || doc.clock === "elapsed",
    "Unknown archive clock",
  );
  const elapsed = doc.clock === "elapsed";
  check(!elapsed || doc.originUtc === undefined, "Elapsed archives must not set a UTC origin");
  const segments = list(doc.segments, "recordings", 50000).map((raw) => {
    const s = record(raw, "segment"),
      path = pathOf(s.path);
    check(/\.(mp4|webm|m4v)$/i.test(path), "Use browser-compatible MP4, M4V or WebM");
    const camera = id(s.camera),
      start = elapsed ? int(s.startMs, "elapsed start", 0, 86400000) : utc(s.startUtc);
    check(elapsed ? s.startUtc === undefined : s.startMs === undefined, "Use a single archive clock");
    const end = start + int(s.durationMs, "durationMs", 1, 86400000);
    if (elapsed)
      check(
        end <= 86400000 && !partition.test(path),
        "Elapsed clips must fit one day and use non-UTC filenames",
      );
    if (partition.test(path)) {
      const expected = parsePartition(path);
      check(
        expected.camera === camera && expected.start === start && expected.end === end,
        "Filename disagrees with manifest",
      );
    }
    return {
      camera,
      start,
      end,
      path,
      media: resolve(path),
      ...(s.frameCount === undefined ? {} : { frameCount: int(s.frameCount, "frame count", 1) }),
    };
  });
  check(segments.length, "No media in manifest");
  for (const sidecar of [doc.search, doc.measurements]) {
    if (sidecar !== undefined)
      check(/\.json$/i.test(pathOf(sidecar)), "Use a relative JSON filename for each sidecar");
  }
  check(
    doc.search === undefined || doc.search !== doc.measurements,
    "Search and measurements must be different files",
  );
  // A folder index tells us the first *available* clip, not necessarily
  // the frame-1 origin. Preserve that distinction across Save index → import.
  const inferred = !elapsed && doc.originUtc === undefined;
  if (inferred)
    check(
      doc.recording === "local" &&
        !queries.length &&
        !doc.measurements &&
        !doc.search &&
        segments.every((s) => partition.test(s.path)),
      "Provide originUtc for a named recording or a result sidecar",
    );
  const origin = elapsed ? 0 : inferred ? Math.min(...segments.map((s) => s.start)) : utc(doc.originUtc);
  const a = index(segments, id(doc.recording), origin, queries, !inferred);
  a.absolute = !elapsed;
  if (doc.credit !== undefined) {
    check(
      typeof doc.credit === "string" && doc.credit.length <= 500,
      "Use at most 500 characters for credit",
    );
    a.credit = doc.credit;
  }
  applyBenchmarkProfile(a, doc);
  return a;
}

/** Sparse local evidence. Empty lists are measured samples, absent rows have no result. */
export function parseMeasurements(input: unknown, a: Archive): Measurements {
  const doc = record(input, "measurements");
  check(
    doc.version === 1 && doc.recording === a.recording,
    "Measurements must match this recording and use version 1",
  );
  const { width, height } = resolution(doc.resolution);
  const samples = new Map<string, Box[]>();
  for (const value of list(doc.samples, "measurement samples", 50000)) {
    const row = record(value, "measurement sample");
    const camera = id(row.camera);
    const t = int(row.second, "source second", 0, 8640000000);
    const key = `${camera}/${t}`;
    check(!samples.has(key), "Duplicate measurement time on this camera");
    check(
      findSegment(a.lanes.get(camera), a.origin + 1000 * t),
      "Measurement outside the recorded camera interval",
    );
    samples.set(
      key,
      list(row.boxes, "measurement boxes", 64).map((b) => parseBox(b, width, height)),
    );
  }
  return { method: id(doc.method), width, height, samples };
}

export function exportIndex(a: Archive) {
  return {
    version: 1,
    recording: a.recording,
    ...(a.credit !== undefined ? { credit: a.credit } : {}),
    ...(!a.absolute
      ? { clock: "elapsed" }
      : a.explicitOrigin
        ? { originUtc: new Date(a.origin).toISOString() }
        : {}),
    segments: a.segments.map((s) => ({
      path: s.path,
      camera: s.camera,
      ...(a.absolute ? { startUtc: new Date(s.start).toISOString() } : { startMs: s.start }),
      durationMs: s.end - s.start,
      ...(s.frameCount !== undefined ? { frameCount: s.frameCount } : {}),
    })),
  };
}

export async function openFolder(files: File[]) {
  const items = new Map<string, File>();
  for (const file of files) {
    const path = file.webkitRelativePath.split("/").slice(1).join("/") || file.name;
    check(!items.has(path), "Duplicate file paths");
    items.set(path, file);
  }
  function get(path: string): File {
    const file = items.get(path);
    check(file, `Missing ${path}`);
    return file;
  }
  const info = items.get("archive.json");
  if (info) {
    const doc = record(await readJson(info), "manifest");
    const results = doc.search !== undefined ? parseSearch(await readJson(get(pathOf(doc.search)))) : [];
    const archive = manifest(doc, get, results);
    if (archive.full025 && items.has("reference-4.json"))
      addHandoff(archive, await readJson(get("reference-4.json")));
    if (archive.historical && archive.recording === "025" && items.has("session-026/archive.json")) {
      const extra = manifest(await readJson(get("session-026/archive.json")), (path) =>
        get("session-026/" + path),
      );
      check(extra.historical && extra.recording === "026", "Invalid second recording");
      archive.secondSession = extra;
    }
    if (doc.measurements !== undefined)
      archive.measurements = parseMeasurements(await readJson(get(pathOf(doc.measurements))), archive);
    return archive;
  }
  const media = [...items].filter(([p]) => /\.(mp4|m4v|webm)$/i.test(p));
  check(
    media.length > 0 && media.length <= 50000,
    "Choose a folder with 1–50,000 recordings or archive.json",
  );
  const segments = media.map(([path, file]) => ({ ...parsePartition(path), media: file }));
  return index(segments, "local", Math.min(...segments.map((s) => s.start)), [], false);
}

export function searchOnly(input: unknown) {
  const queries = parseSearch(input);
  const a = index([], queries[0].recording, 0, queries, false);
  a.source = "Results only";
  return a;
}

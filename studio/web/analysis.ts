/** Saved local single-frame measurements. No query seed, association or identity state. */
import type { Archive, Segment } from "./archive.js";
import { check, int, list, num, record, resolution } from "./data.js";
import { parseBox, type Suggestion } from "./search.js";

export const change = "luma-change";
export const detector = "person-detection-retail-0013";
export type LocalSample = {
  width: number;
  height: number;
  frame: number;
  ptsUs: number;
  baseline: boolean;
  videoSha256?: string;
  path: string;
};
export type LocalRow = {
  second: number;
  samples: Map<string, LocalSample>;
  suggestions: Suggestion[];
};
export type Analysis = {
  method: typeof change | typeof detector;
  reports: LocalRow[];
  count: number;
  files: string[];
};

export function newAnalysis(a: Archive, input: unknown): Analysis {
  const doc = record(input, "analysis");
  const method = doc.method;
  check(doc.version === 1 && (method === change || method === detector), "Unsupported local analysis");
  check(
    !a.queries.length && !a.measurements && !a.historical && a.explicitOrigin,
    "Open local analysis separately from prepared research results",
  );
  const size = Math.ceil((a.to - a.origin) / 1000);
  check(a.from >= a.origin && size > 0 && size <= 86400, "Local analysis must fit one day from origin");
  const files = list(doc.files, "measurement files", 50000).map((v) => {
    check(typeof v === "string" && v.endsWith(".json"), "Expected a measurement JSON path");
    return v;
  });
  check(
    files.length === a.segments.length && new Set(files).size === files.length,
    "Expected a distinct measurement file per clip",
  );
  return {
    method,
    files,
    count: 0,
    reports: Array.from({ length: size }, (_, second) => ({
      second,
      samples: new Map(),
      suggestions: [],
    })),
  };
}

export function readSamples(out: Analysis, a: Archive, seg: Segment, input: unknown) {
  const doc = record(input, "clip measurements");
  const offset = seg.start - a.origin;
  check(
    doc.version === 1 &&
      doc.method === out.method &&
      doc.recording === a.recording &&
      doc.camera === seg.camera &&
      doc.offsetMs === offset &&
      doc.durationMs === seg.end - seg.start &&
      doc.path === seg.path &&
      seg.frameCount &&
      doc.frameCount === seg.frameCount,
    "Measurement file does not match the recording, clip or clock",
  );
  const size = resolution(doc.resolution);
  let lastPts = -1,
    lastFrame = 0,
    previous = -1;
  for (const value of list(doc.samples, "measured seconds", 86400)) {
    const row = record(value, "measurement");
    const second = int(row.second, "sample second", 0, out.reports.length - 1);
    const time = a.origin + second * 1000;
    const frame = int(row.frame, "file frame", 1, seg.frameCount);
    const ptsUs = int(row.ptsUs, "file presentation time", 0, (time - seg.start) * 1000);
    const r = out.reports[second];
    check(
      time >= seg.start &&
        time < seg.end &&
        second > previous &&
        !r.samples.has(seg.camera) &&
        ptsUs > lastPts &&
        frame > lastFrame &&
        (time - seg.start) * 1000 - ptsUs < 1_000_000 &&
        (frame === 1) === (ptsUs === 0),
      "Out-of-order, duplicate or stale measurement",
    );
    const baseline = row.baseline === true;
    check(
      (row.baseline === undefined || baseline) &&
        (!baseline || out.method === change) &&
        (out.method !== change || baseline || (previous >= 0 && second === previous + 1)),
      "A change measurement requires a preceding sample from the same clip",
    );
    const boxes = list(row.boxes, "local boxes", baseline ? 0 : out.method === change ? 1 : 256);
    const videoSha256 =
      typeof doc.videoSha256 === "string" && /^[a-f0-9]{64}$/.test(doc.videoSha256)
        ? doc.videoSha256
        : undefined;
    r.samples.set(seg.camera, { ...size, frame, ptsUs, baseline, path: seg.path, videoSha256 });
    for (const entry of boxes) {
      const box = record(entry, "scored box");
      r.suggestions.push({
        camera: seg.camera,
        box: parseBox(box.xyxy, size.width, size.height),
        score: num(box.score, "local score", 0, 1),
        rank: 0,
      });
    }
    lastFrame = frame;
    previous = second;
    lastPts = ptsUs;
    check(++out.count <= 100000, "Split this archive into smaller analysis sessions");
  }
}

export function rankSamples(a: Analysis) {
  // Stable ties preserve the file and detection order. Only local, unranked
  // measurements use this step. Native research ranks are always read as supplied.
  for (const r of a.reports) {
    r.suggestions.sort((x, y) => y.score - x.score);
    r.suggestions.forEach((item, i) => (item.rank = i + 1));
  }
  return a;
}

export function measurementState(r: LocalRow, method: string) {
  if (!r.samples.size) return "No sample · check recording gaps";
  if ([...r.samples.values()].every((s) => s.baseline)) return "Baseline · first frame in each clip";
  if (!r.suggestions.length)
    return method === change ? "No change above the pixel threshold" : "No detections above cutoff";
  return method === change ? "Changed area · adjacent samples" : "Detector output · independent boxes";
}

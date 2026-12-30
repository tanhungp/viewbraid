import type { LocalSample } from "./analysis.js";
import { check, id, int, list, num, record, resolution } from "./data.js";
import { nearestReport, reportFrame, SOURCE_FPS } from "./clock.js";

export type Box = [number, number, number, number];
export type Observation = { camera: string; box: Box; sample?: LocalSample; measurementScore?: number };
export type Suggestion = Observation & { score: number; rank: number };
export type Decision = { first_correct: number; other_eligible: number; no_eligible: number };
export type Report = {
  second: number;
  frame?: number;
  comparison?: { compared: number; total: number; missing?: string };
  state: "returned" | "unknown" | "before_selection" | "reviewed" | "seed";
  suggestions: Suggestion[];
  decision?: Decision;
};
export type Query = {
  recording: string;
  cameras: string[];
  width: number;
  height: number;
  mode: "prefix_replay" | "retrospective";
  policy: string;
  method: string;
  cutoff?: number;
  local?: { name: string; inputs: string; measurement: string };
  seed: Observation & { second: number; frame: number };
  reports: Report[];
  offered?: number;
};

export function parseBox(input: unknown, width: number, height: number): Box {
  const xy = list(input, "box coordinates", 4);
  check(xy.length === 4, "A result box needs four coordinates");
  const box = xy.map((x, j) => int(x, "pixel", 0, j % 2 === 0 ? width : height)) as Box;
  check(box[2] > box[0] && box[3] > box[1], "Empty result box");
  return box;
}

export function parseSearch(input: unknown): Query[] {
  const doc = record(input, "search");
  const cameras = list(doc.cameras, "cameras", 64).map(id);
  check(cameras.length && new Set(cameras).size === cameras.length, "Expected distinct search cameras");
  const cuts = record(doc.cutoffs, "method cutoffs");
  const methods = Object.keys(cuts).map(id);
  check(methods.length > 0 && methods.length <= 16, "Expected 1–16 search methods");
  const cart = methods.length === 1 && methods[0] === "cart_rgb";
  // Older engine exports predate the optional pixel dimensions. Explicit
  // dimensions are authoritative for integrations and checked against video.
  const { width, height } = resolution(
    doc.resolution === undefined ? (cart ? [768, 432] : [1080, 720]) : doc.resolution,
  );
  check(doc.fps === undefined || doc.fps === SOURCE_FPS, "Saved reports require a 30 fps source clock");
  const recording = id(doc.recording),
    policy = id(doc.policy),
    mode = doc.mode;
  check(mode === "retrospective" || mode === "prefix_replay", "Unknown replay mode");
  const ticks = list(doc.ticks, "one-second ticks", 86400);
  check(ticks.length, "A search needs at least one report");
  const readObservation = (raw: unknown): Observation => {
    const item = record(raw, "observation"),
      camera = id(item.camera);
    check(cameras.includes(camera), "A result camera is outside the search layout");
    return { camera, box: parseBox(item.xyxy, width, height) };
  };
  const s = record(doc.seed, "seed");
  const seed = {
    ...readObservation(s),
    second: int(s.second, "seed second", 0, ticks.length - 1),
    frame: int(s.frame, "seed frame", 1),
  };
  check(nearestReport(seed.frame) === seed.second, "Seed does not map to the excluded report");
  const offered =
    doc.review_request === undefined
      ? undefined
      : int(
          record(doc.review_request, "review request").second,
          "requested second",
          0,
          ticks.length - 1,
        );
  return methods.map((method) => {
    const cutoff = num(cuts[method], "policy cutoff");
    const reports: Report[] = ticks.map((raw, second) => {
      const row = record(raw, "tick");
      const frame = reportFrame(second);
      check(
        row.second === second && row.frame === frame,
        "Search ticks must be contiguous 1 Hz reports at 30 fps",
      );
      if (second === seed.second) {
        check(row.seed === true && row[method] === undefined, "Expected an excluded seed report");
        return { second, frame, state: "seed", suggestions: [] };
      }
      check(row.seed === undefined, "Unexpected second seed");
      const report = record(row[method], method);
      const state = report.state;
      check(
        state === "returned" ||
          state === "unknown" ||
          state === "before_selection" ||
          state === "reviewed",
        "Unknown engine state",
      );
      const suggestions = list(report.suggestions, "suggestions per report", 5).map((v, i) => ({
        ...readObservation(v),
        rank: i + 1,
        score: num(record(v, "suggestion").score, "rank score"),
      }));
      check(state !== "returned" || suggestions.length, "Returned report has no measurement");
      check(
        !["before_selection", "reviewed"].includes(state) || !suggestions.length,
        "Excluded reports cannot have suggestions",
      );
      check(
        (mode === "prefix_replay" && second < seed.second) === (state === "before_selection"),
        "Inconsistent before-selection report",
      );
      let decision: Decision | undefined;
      if (report.decision !== undefined) {
        const d = record(report.decision, "decision");
        decision = {
          first_correct: num(d.first_correct, "first", 0, 1),
          other_eligible: num(d.other_eligible, "other", 0, 1),
          no_eligible: num(d.no_eligible, "none", 0, 1),
        };
        check(
          Math.abs(Object.values(decision).reduce((a, b) => a + b, 0) - 1) < 1e-5,
          "Decision forecasts must sum to one",
        );
      }
      return { second, frame, state, suggestions, decision };
    });
    // Only the method that requested a second probe gets the review shortcut.
    return {
      recording,
      cameras,
      width,
      height,
      mode,
      policy,
      method,
      cutoff,
      seed,
      reports,
      offered: method === "listwise" || method === "reranked" ? offered : undefined,
    };
  });
}

/** Filter the supplied order without reassigning engine rank, state or probabilities. */
export function branches(
  report: Pick<Report, "suggestions">,
  visible: Set<string>,
  k: number,
  floor: number | null,
) {
  int(k, "K", 1, 5);
  if (floor !== null) num(floor, "score floor");
  return report.suggestions
    .filter((v) => visible.has(v.camera) && (floor === null || v.score >= floor))
    .slice(0, k);
}

export function firstReview(q: Query): number {
  if (q.offered !== undefined) return q.offered;
  return (
    q.reports.find((r) => r.second > q.seed.second && r.suggestions.length) ??
    q.reports.find((r) => r.suggestions.length) ??
    q.reports.find((r) => r.second !== q.seed.second) ??
    q.reports[0]
  ).second;
}

export type Ruling = {
  second: number;
  action: "keep" | "unresolved" | "reject";
  rank?: number;
  note: string;
};
export function validateRuling(value: unknown, q: Query): Ruling {
  const row = record(value, "manual review");
  const second = int(row.second, "review time", 0, q.reports.length - 1),
    r = q.reports[second];
  const action = row.action;
  check(r.state === "unknown" || r.state === "returned", "This report is excluded from review");
  check(action === "keep" || action === "unresolved" || action === "reject", "Unknown manual decision");
  const rank =
    action === "unresolved" ? undefined : int(row.rank, "original rank", 1, r.suggestions.length);
  check(
    typeof row.note === "string" && row.note.length <= 500,
    "Review notes are limited to 500 characters",
  );
  return { second, action, rank, note: row.note };
}

/** Bind portable local annotations to one immutable normalized method, not a filename. */
export async function queryKey(q: Query): Promise<string> {
  const bytes = new TextEncoder().encode(JSON.stringify(q));
  const hash = await crypto.subtle.digest("SHA-256", bytes);
  return Array.from(new Uint8Array(hash), (b) => b.toString(16).padStart(2, "0")).join("");
}

/** Navigation only. A new leading camera or a change in abstention merits a look,
 * never a silent acceptance of the seconds in between. */
export function nextChange(
  q: Query,
  after: number,
  include: (r: Report) => boolean = () => true,
): number | undefined {
  const base = q.reports[after];
  for (let i = after + 1; i < q.reports.length; i++) {
    const row = q.reports[i];
    if (!include(row)) continue;
    if (row.state === "seed" || row.state === "reviewed" || row.state === "before_selection") continue;
    if (row.state !== base.state || row.suggestions[0]?.camera !== base.suggestions[0]?.camera) return i;
  }
  return;
}

/** A view over the complete report clock. Skips never enter the decision log. */
export function navigation(
  q: Query,
  at: number,
  visible: Set<string>,
  k: number,
  floor: number | null,
  hideEmpty: boolean,
) {
  const empty = new Set<number>();
  if (hideEmpty)
    for (const r of q.reports) if (!branches(r, visible, k, floor).length) empty.add(r.second);
  const include = (r: Report) => !empty.has(r.second);
  const step = (d: -1 | 1) => {
    for (let i = at + d; i >= 0 && i < q.reports.length; i += d) if (!empty.has(i)) return i;
    return undefined;
  };
  return { empty, prev: step(-1), next: step(1), change: nextChange(q, at, include) };
}

export function hiddenCounts(
  r: Pick<Report, "suggestions">,
  visible: Set<string>,
  k: number,
  floor: number | null,
) {
  let camera = 0,
    score = 0;
  for (const v of r.suggestions) {
    if (!visible.has(v.camera)) camera++;
    else if (floor !== null && v.score < floor) score++;
  }
  const limit = Math.max(0, r.suggestions.length - camera - score - k);
  return { camera, score, limit, total: camera + score + limit };
}

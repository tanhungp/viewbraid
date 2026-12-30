/** Optional, read-only CHIRLA replay profile. Generic archives never infer a
 * physical layout, working query or clock from a recording name alone. */
import type { Archive } from "./archive.js";
import { SOURCE_FPS } from "./clock.js";
import { check, record, int } from "./data.js";
import { parseSearch } from "./search.js";

// Public decode counts from benchmarks/results/coverage.json, in numeric camera order.
// The file-only kit has no access to the checkout. Reject a mismatched frame clock
// even when the supplied rounded duration is consistent with that wrong count.
const frames025 = [8093, 8089, 8087, 8084, 8077, 8094, 8069];
const frames026 = [7755, 7755, 7754, 7752, 7753, 7734, 7741];

export function applyBenchmarkProfile(a: Archive, doc: Record<string, unknown>) {
  if (doc.extent === "full-025" || doc.extent === "full-026") {
    const { segments, queries } = a;
    const primary = doc.extent === "full-025";
    const review = primary && queries.length > 0;
    const frames = primary ? frames025 : frames026;
    check(
      !a.absolute &&
        a.recording === (primary ? "025" : "026") &&
        a.credit?.startsWith("CHIRLA") &&
        segments.map((s) => s.camera).join(",") === "1,2,3,4,5,6,7" &&
        segments.every(
          (s, i) =>
            s.path === `view-${s.camera}.mp4` &&
            s.start === 0 &&
            s.frameCount === frames[i] &&
            Math.round((s.frameCount * 1000) / SOURCE_FPS) === s.end,
        ) &&
        doc.measurements === undefined &&
        (review
          ? doc.search === "search.json" &&
            queries.length === 1 &&
            queries[0].method === "association" &&
            queries[0].mode === "retrospective" &&
            queries[0].width === 1080 &&
            queries[0].height === 720 &&
            queries[0].seed.camera === "6" &&
            queries[0].seed.frame === 2393 &&
            queries[0].reports.length === 269 &&
            queries[0].cameras.join(",") === "1,2,3,4,5,6,7"
          : !queries.length && doc.search === undefined),
      `Invalid full ${primary ? "025" : "026"} archive or saved reference`,
    );
    a.historical = true;
    a.full025 = review;
    a.source = review ? "CHIRLA · Full recording" : "CHIRLA · Playback only";
  }
}

// Import only a supplied historical reference. No new boxes or searches are generated.
export function addHandoff(a: Archive, raw: unknown) {
  const queries = parseSearch(raw);
  check(
    a.full025 &&
      queries.some((q) => q.method === "reranked") &&
      queries.every(
        (q) =>
          q.recording === "025" &&
          q.width === 1080 &&
          q.height === 720 &&
          q.seed.camera === "4" &&
          q.seed.frame === 2371 &&
          q.reports.length === 269 &&
          q.mode === "retrospective" &&
          q.cameras.join(",") === "3,4,6,7",
      ),
    "Expected the four-camera 025 handoff output",
  );
  a.queries.push(
    ...queries.toSorted((x, y) => Number(y.method === "reranked") - Number(x.method === "reranked")),
  );
}

export function readAudit(a: Archive, raw: unknown) {
  const audit = record(raw, "coverage audit");
  const total = int(audit.total, "labelled participant-seconds", 1);
  const pairs = Object.entries(record(audit.pairs, "pairs"))
    .map(([name, n]): [string, number] => {
      check(/^[1-7]-[1-7]$/.test(name) && name[0] < name[2], "Invalid camera pair");
      return [name, int(n, "co-visibility count", 1, total)];
    })
    .sort((x, y) => y[1] - x[1]);
  a.coVisibility = { total, multi: int(audit.multi, "multi-view count", 0, total), pairs };
}

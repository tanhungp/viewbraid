/** Retrospective region comparisons on measured collection boxes. No model runs here. */
import { measurementState } from "./analysis.js";
import type { Archive } from "./archive.js";
import { check, id, int, list, num, readJson, record } from "./data.js";
import { parseBox, type Query, type Report } from "./search.js";

export const suffix = ".viewbraid-query.json";

async function digest(bytes: ArrayBuffer) {
  const hash = await crypto.subtle.digest("SHA-256", bytes);
  return Array.from(new Uint8Array(hash), (b) => b.toString(16).padStart(2, "0")).join("");
}

export function parseReference(a: Archive, value: unknown, inputs: string): Query {
  const doc = record(value, "local comparison"),
    analysis = a.analysis!;
  const method = doc.method;
  check(
    doc.version === 1 && doc.recording === a.recording && doc.inputs === inputs,
    "Saved query belongs to different video, timing or measurements",
  );
  check(method === "color_cosine" || method === "object_cosine", "Unsupported comparison method");
  const name = id(doc.name);
  const ticks = list(doc.ticks, "comparison reports", 1800);
  check(ticks.length === analysis.reports.length, "Expected one comparison per archive second");
  function observation(item: Record<string, unknown>, second: number) {
    const row = analysis.reports[second],
      camera = id(item.camera);
    const sample = row.samples.get(camera);
    check(
      sample && item.second === second && item.frame === sample.frame && item.ptsUs === sample.ptsUs,
      "Comparison is not on the measured file frame",
    );
    const box = parseBox(item.xyxy, sample.width, sample.height);
    const matches = row.suggestions.filter(
      (r) => r.camera === camera && r.box.every((v, i) => v === box[i]),
    );
    check(matches.length === 1, "Comparison must use exactly one saved region");
    return { camera, box, sample, measurementScore: matches[0].score };
  }
  const pick = record(doc.seed, "selected region");
  const second = int(pick.second, "selected second", 0, ticks.length - 1);
  const source = observation(pick, second);
  const reports: Report[] = ticks.map((raw, sec) => {
    const r = record(raw, "comparison");
    check(r.second === sec, "Out-of-order comparison");
    if (sec === second) {
      check(
        r.seed === true && r.suggestions === undefined && r.state === undefined,
        "Expected an excluded reference report",
      );
      return { second: sec, state: "seed", suggestions: [] };
    }
    check(
      r.state === "unknown" && r.seed === undefined && r.decision === undefined,
      "Local comparisons cannot claim an identity decision",
    );
    const measured = analysis.reports[sec];
    const total = measured.suggestions.length;
    const compared = int(r.compared, "number of descriptors", 0, total);
    check(
      method !== "color_cosine" || compared === total,
      "Decoded color reports require all measured regions",
    );
    const missing =
      total === 0
        ? measurementState(measured, analysis.method)
        : !compared
          ? "No descriptors for the measured boxes"
          : undefined;
    const seen = new Set<string>();
    let previous = 1;
    const suggestions = list(r.suggestions, "alternatives", 5).map((entry, index) => {
      const item = record(entry, "alternative");
      const observed = observation(item, sec);
      const key = observed.camera + "/" + observed.box.join(",");
      const score = num(item.score, "cosine similarity", method === "color_cosine" ? 0 : -1, 1);
      check(!seen.has(key) && score <= previous, "Repeated or out-of-order alternative");
      seen.add(key);
      previous = score;
      return { ...observed, score, rank: index + 1 };
    });
    check(suggestions.length === Math.min(compared, 5), "Missing or unexpected ranked boxes");
    return { second: sec, state: "unknown", suggestions, comparison: { compared, total, missing } };
  });
  return {
    recording: a.recording,
    cameras: [...a.lanes.keys()],
    method,
    policy: "manual-review",
    mode: "retrospective",
    width: source.sample.width,
    height: source.sample.height,
    seed: { ...source, second, frame: source.sample.frame },
    reports,
    local: { name, inputs, measurement: analysis.method },
  };
}

export async function openReferences(a: Archive, items: Map<string, File>, active: () => boolean) {
  const files = [...items.keys()].filter((p) => !p.includes("/") && p.endsWith(suffix)).sort();
  if (!files.length) return;
  check(
    a.analysis && files.length <= 8 && a.segments.length <= 64 && a.analysis.reports.length <= 1800,
    "Limit comparisons to 8 queries on 64 clips within 30 minutes",
  );
  check(crypto.subtle, "To verify the local query, open the standalone file or the loopback viewer");
  const hashes = [await digest(await items.get("archive.json")!.arrayBuffer())];
  let total = 0;
  for (const [i, segment] of a.segments.entries()) {
    check(active(), "Cancelled");
    const media = items.get(segment.path)!;
    total += media.size;
    check(
      media.size <= 256 * 1024 ** 2 && total <= 1024 ** 3,
      "Large collection. Use at most 256 MiB per video and 1 GiB per query session.",
    );
    hashes.push(
      await digest(await items.get(a.analysis.files[i])!.arrayBuffer()),
      await digest(await media.arrayBuffer()),
    );
  }
  const fingerprint = await digest(new TextEncoder().encode(hashes.join("")).buffer);
  for (const file of files) {
    check(active(), "Cancelled");
    try {
      const q = parseReference(a, await readJson(items.get(file)!, 4 * 1024 ** 2), fingerprint);
      check(file === q.local!.name + suffix, "Keep each query's original filename");
      a.queries.push(q);
    } catch (err) {
      const reason = err instanceof Error ? err.message : "Invalid saved query";
      throw new Error(
        `${file} · ${reason}. Move this query file aside to open the underlying measurements.`,
      );
    }
  }
}

/** Load the bundled generated depot or a private, file-only research replay.
 * Archive imports intentionally do not inherit any of these trusted demo controls. */
import { type Archive, manifest, parseMeasurements } from "./archive.js";
import { parseSearch } from "./search.js";
import { addHandoff, readAudit } from "./benchmark.js";
import { check, record } from "./data.js";

async function loadJSON(path: string): Promise<unknown> {
  const resp = await fetch(path);
  check(resp.ok, "Cannot load synthetic recordings");
  return resp.status === 204 ? null : resp.json();
}

const adjacentClip = (prefix: string) => (path: string) => {
  check(/^view-[1-7]\.mp4$/.test(path), "Use an adjacent local camera clip");
  return prefix + path;
};

export async function openSample(): Promise<Archive | undefined> {
  const replay = document.getElementById("private-replay");
  if (replay) {
    check(location.protocol === "file:", "Open the private viewer from a local folder");
    const data = record(JSON.parse(replay.textContent ?? ""), "local replay");
    const queries = data.search === undefined ? [] : parseSearch(data.search);
    const a = manifest(data.archive, adjacentClip("./"), queries);
    check(
      !a.absolute && a.credit?.startsWith("CHIRLA") && (a.historical || queries.length),
      "Expected a local CHIRLA replay",
    );
    if (data.alternate !== undefined) addHandoff(a, data.alternate);
    if (a.historical && data.audit !== undefined) readAudit(a, data.audit);
    if (a.historical && a.recording === "025" && data.session026 !== undefined) {
      const extra = manifest(data.session026, adjacentClip("./session-026/"));
      check(extra.historical && extra.recording === "026", "Invalid second recording");
      if (data.audit026 !== undefined) readAudit(extra, data.audit026);
      a.secondSession = extra;
    }
    if (!a.historical) a.source = "CHIRLA · Private replay";
    return a;
  }
  const inline = document.getElementById("depot");
  if (!inline && location.protocol === "file:") return;
  const data = inline ? record(JSON.parse(inline.textContent ?? ""), "offline demo") : undefined;
  const raw = data ? data.archive : await loadJSON("/demo/archive.json");
  if (!raw) return;
  const [result, seeds, measurements] = data
    ? [data.search, data.queries, data.measurements]
    : await Promise.all([
        loadJSON("/demo/search.json"),
        loadJSON("/demo/queries.json"),
        loadJSON("/demo/measurements.json"),
      ]);
  const media = (path: string) => {
    if (!data) return "/demo/" + path;
    const encoded = record(data.media, "demo media")[path];
    check(typeof encoded === "string", "Incomplete offline demo");
    const decoded = atob(encoded);
    const bytes = new Uint8Array(decoded.length);
    for (let i = 0; i < bytes.length; i++) bytes[i] = decoded.charCodeAt(i);
    return new File([bytes], path, { type: "video/mp4" });
  };
  const a = manifest(raw, media, parseSearch(result));
  a.measurements = parseMeasurements(measurements, a);
  a.seeds = new Map(
    Object.entries(record(seeds, "sample queries")).map(([key, value]) => [key, parseSearch(value)[0]]),
  );
  const initial = a.queries[0];
  a.seeds.set(`${initial.seed.camera}/${initial.seed.second}`, initial);
  a.source = "Synthetic demo";
  a.demo = true;
  a.scenes = new Map(
    ["1", "2", "3", "4"].map((k) => {
      if (!data) return [k, `/demo/scene-${k}.jpg`];
      const file = record(data.scenes, "synthetic scene backgrounds")[k];
      check(
        typeof file === "string" && /^[a-zA-Z0-9+/=]+$/.test(file),
        "Expected a generated scene background",
      );
      return [k, "data:image/jpeg;base64," + file];
    }),
  );
  return a;
}

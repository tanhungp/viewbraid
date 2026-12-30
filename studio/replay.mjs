/** Make a private file viewer alongside a private studio.chirla export.
 * The index and native results stay local. Never embed or copy the MP4s. */
import { existsSync, lstatSync, readFileSync, realpathSync, writeFileSync } from "node:fs";
import { join, dirname, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";
import { offlineShell } from "./offline.mjs";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "../.local");
if (![3, 4].includes(process.argv.length))
  throw Error("Specify one .local/ folder from studio.chirla and an optional new HTML filename");
const name = process.argv[3] ?? "ViewBraid-local.html";
if (!/^[A-Za-z0-9][A-Za-z0-9_-]{0,63}\.html$/.test(name))
  throw Error("Use a simple .html filename without a directory");
const dir = realpathSync(process.argv[2]);
if (!dir.startsWith(root + sep)) throw Error("Keep the private replay under .local/");
function localFile(name) {
  const file = join(dir, name);
  const stat = lstatSync(file);
  if (!stat.isFile() || !stat.size || (name.endsWith(".json") && stat.size > 16 * 1024 ** 2))
    throw Error("Expected a local, non-empty regular file");
  return file;
}
const json = (name) => JSON.parse(readFileSync(localFile(name), "utf8"));
const archive = json("archive.json");
// Video-only exports never discover a query, even if an unrelated JSON file is nearby.
// Early bounded excerpt exports had no extent field. They still require a matching search.
const excerpt = archive.extent === "excerpt" || archive.extent === undefined;
const full025 = archive.extent === "full-025";
const full = full025 || archive.extent === "full-026";
const withResults = archive.search === "search.json";
if (archive.search !== undefined && !withResults) throw Error("Invalid private search path");
const search = withResults ? json("search.json") : undefined;
if (
  archive.version !== 1 ||
  archive.clock !== "elapsed" ||
  !archive.credit?.startsWith("CHIRLA") ||
  !/^\d{3}$/.test(archive.recording) ||
  archive.measurements !== undefined ||
  !Array.isArray(archive.segments) ||
  !archive.segments.length ||
  archive.segments.length > 7 ||
  (full
    ? archive.segments.length !== 7 || archive.extent !== `full-${archive.recording}`
    : !excerpt || !search) ||
  (withResults &&
    (!search ||
      search.recording !== archive.recording ||
      archive.segments.length !== search.cameras?.length))
)
  throw Error("Expected a CHIRLA archive from studio.chirla");
if (
  full &&
  search &&
  (!full025 ||
    search.cameras.join(",") !== "1,2,3,4,5,6,7" ||
    search.ticks?.length !== 269 ||
    search.mode !== "retrospective" ||
    search.seed?.camera !== 6 ||
    search.seed.frame !== 2393 ||
    Object.keys(search.cutoffs).join() !== "association")
)
  throw Error("Expected the evaluated seven-camera 025 association replay");
for (const [i, s] of archive.segments.entries()) {
  if (
    !/^[1-7]$/.test(s.camera) ||
    s.path !== `view-${s.camera}.mp4` ||
    s.camera !== String(full ? i + 1 : search.cameras[i]) ||
    !Number.isSafeInteger(s.startMs) ||
    !Number.isSafeInteger(s.durationMs) ||
    s.startMs < 0 ||
    s.durationMs < 1 ||
    (!full && s.durationMs > 30000)
  )
    throw Error("Expected bounded, adjacent CHIRLA camera files");
  localFile(s.path);
}
// Optional second release fixture. Never discover or run other queries in this folder.
let alternate;
if (full025 && search && existsSync(join(dir, "reference-4.json"))) {
  alternate = json("reference-4.json");
  if (
    alternate.recording !== "025" ||
    alternate.mode !== "retrospective" ||
    alternate.ticks?.length !== 269 ||
    alternate.cameras?.join(",") !== "3,4,6,7" ||
    alternate.seed?.camera !== 4 ||
    alternate.seed.frame !== 2371 ||
    !Object.hasOwn(alternate.cutoffs, "reranked")
  )
    throw Error("Expected the published four-view 025 handoff reference");
}
// Read only the pre-existing, aggregated audit. No identities or annotations enter the viewer.
function coverage(manifest) {
  const source = JSON.parse(
    readFileSync(join(dirname(root), "benchmarks/results/coverage.json"), "utf8"),
  )[manifest.recording];
  const {
    participant_seconds: total,
    simultaneous_pairs: pairs,
    camera_count_per_sighting: counts,
  } = source.reports.seven;
  if (!Number.isSafeInteger(total) || !Number.isSafeInteger(counts["1"]))
    throw Error("Unexpected historical audit");
  for (const [i, s] of manifest.segments.entries()) {
    const key = String(i + 1);
    if (
      s.camera !== key ||
      s.startMs !== 0 ||
      s.path !== `view-${key}.mp4` ||
      s.frameCount !== source.streams[key].decode.decoded ||
      s.durationMs !== Math.round((s.frameCount * 1000) / 30)
    )
      throw Error("Track disagrees with historical frame audit");
  }
  return { total, multi: total - counts["1"], pairs };
}
const audit = full ? coverage(archive) : undefined;
let session026, audit026;
if (full025 && existsSync(join(dir, "session-026"))) {
  const child = join(dir, "session-026");
  if (!lstatSync(child).isDirectory() || realpathSync(child) !== child)
    throw Error("Expected a direct session-026 subfolder");
  session026 = json("session-026/archive.json");
  if (
    session026.version !== 1 ||
    session026.extent !== "full-026" ||
    session026.clock !== "elapsed" ||
    session026.recording !== "026" ||
    !session026.credit?.startsWith("CHIRLA") ||
    session026.search !== undefined ||
    session026.measurements !== undefined ||
    session026.segments.length !== 7
  )
    throw Error("Expected only the seven 026 recordings");
  audit026 = coverage(session026);
  for (const s of session026.segments) localFile(join("session-026", s.path));
}
const output = join(dir, name);
if (existsSync(output))
  throw Error(
    "Viewer exists. Supply a new filename such as ViewBraid-updated.html after the folder. The old viewer will stay intact.",
  );
writeFileSync(
  output,
  await offlineShell({ archive, search, alternate, audit, session026, audit026 }, true),
  {
    flag: "wx",
    mode: 0o600,
  },
);
console.log("Open this private viewer on the same computer:", output);

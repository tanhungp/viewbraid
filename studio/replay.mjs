/** Make a private file viewer alongside a private studio.chirla export.
 * The index and native results stay local. Never embed or copy the MP4s. */
import { existsSync, lstatSync, readFileSync, realpathSync, writeFileSync } from "node:fs";
import { join, dirname, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";
import { offlineShell } from "./offline.mjs";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "../.local");
if (process.argv.length !== 3) throw Error("Specify one .local/ folder from studio.chirla");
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
const search = json("search.json");
if (
  archive.version !== 1 ||
  archive.clock !== "elapsed" ||
  archive.search !== "search.json" ||
  !archive.credit?.startsWith("CHIRLA") ||
  !/^\d{3}$/.test(archive.recording) ||
  search.recording !== archive.recording ||
  !archive.segments?.length ||
  archive.segments.length !== search.cameras.length ||
  archive.segments.length > 7
)
  throw Error("Expected a matching private CHIRLA recording and search");
const full = archive.extent === "full-025";
if (
  full &&
  (search.recording !== "025" ||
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
    s.camera !== String(search.cameras[i]) ||
    !Number.isSafeInteger(s.startMs) ||
    !Number.isSafeInteger(s.durationMs) ||
    s.startMs < 0 ||
    s.durationMs < 1 ||
    (full
      ? s.startMs !== 0 ||
        !Number.isSafeInteger(s.frameCount) ||
        s.frameCount <= 8040 ||
        s.frameCount > 8100 ||
        s.durationMs !== Math.round((s.frameCount * 1000) / 30)
      : s.durationMs > 30000)
  )
    throw Error("Expected bounded, adjacent CHIRLA camera files");
  localFile(s.path);
}
// Optional second release fixture. Never discover or run other queries in this folder.
let alternate;
if (full && existsSync(join(dir, "reference-4.json"))) {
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
if (full && existsSync(join(dir, "session-026"))) {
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
const output = join(dir, "ViewBraid-local.html");
writeFileSync(
  output,
  await offlineShell({ archive, search, alternate, audit, session026, audit026 }, true),
  {
    flag: "wx",
    mode: 0o600,
  },
);
console.log("Open this private viewer on the same computer:", output);

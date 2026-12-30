/** Convert the bundled generated UTC depot to a portable elapsed-time archive.
 * No script from the input HTML is run. All output names are generated here.
 * For another synthetic producer start at elapsedIndex and supply your own rows. */
import { existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { dirname, resolve, join } from "node:path";
import { fileURLToPath } from "node:url";
import { manifest, parseMeasurements } from "./dist/archive.js";
import { parseSearch } from "./dist/search.js";

const root = dirname(fileURLToPath(import.meta.url));
const checkout = existsSync(join(root, "portable.mjs"));
const input = resolve(
  root,
  process.argv[2] ?? (checkout ? "../.local/ViewBraid.html" : "../ViewBraid-Studio.html"),
);
const output = resolve(root, process.argv[3] ?? (checkout ? "../.local/example" : "../example"));
if (!existsSync(input))
  throw Error(
    checkout
      ? "Generate the synthetic demo with npm --prefix studio run portable first."
      : "Run the example beside the generated ViewBraid-Studio.html from the kit.",
  );

function elapsedIndex(archive) {
  return {
    version: 1,
    recording: archive.recording,
    clock: "elapsed",
    credit: "Generated parcel carts · local integration example",
    search: "search.json",
    measurements: "measurements.json",
    segments: archive.segments.map((clip, i) => ({
      path: `clips/segment-${i + 1}.mp4`,
      camera: clip.camera,
      startMs: clip.start - archive.origin,
      durationMs: clip.end - clip.start,
    })),
  };
}

const info = statSync(input);
if (!info.isFile() || info.size > 64 * 1024 * 1024)
  throw new Error("Expected a generated Studio demo under 64 MiB");
const html = readFileSync(input, "utf8");
const tag = '<script id="depot" type="application/json">';
const begin = html.indexOf(tag),
  end = html.indexOf("</script>", begin);
if (begin < 0 || end < 0) throw new Error("Choose the generated ViewBraid-Studio.html demo");
const { archive, media, search, measurements } = JSON.parse(html.slice(begin + tag.length, end));
if (
  archive?.source !== "synthetic" ||
  archive.recording !== "depot" ||
  archive.segments?.length !== 6 ||
  search?.policy !== "synthetic"
) {
  throw new Error("This example only accepts the generated depot");
}
const results = parseSearch(search);
const source = manifest(archive, (path) => path, results);
const index = elapsedIndex(source);
// Validate all metadata with the exact adapters used by the browser.
const local = manifest(index, (path) => path, results);
const boxes = parseMeasurements(measurements, local);
const clips = source.segments.map(({ path }) => {
  const encoded = media[path];
  if (typeof encoded !== "string" || !/^[A-Za-z0-9+/]+={0,2}$/.test(encoded))
    throw new Error("Missing generated clip");
  const bytes = Buffer.from(encoded, "base64");
  if (bytes.toString("ascii", 4, 8) !== "ftyp") throw new Error("Expected MP4 media");
  return bytes;
});
mkdirSync(output, { mode: 0o700 }); // new directory only
mkdirSync(join(output, "clips"), { mode: 0o700 });
const save = (name, bytes) => writeFileSync(join(output, name), bytes, { mode: 0o600, flag: "wx" });
index.segments.forEach(({ path }, i) => save(path, clips[i]));
for (const [name, data] of [
  ["measurements.json", measurements],
  ["search.json", search],
  ["archive.json", index],
])
  save(name, JSON.stringify(data, null, 2) + "\n");
console.log(
  `${local.lanes.size} cameras, ${clips.length} clips, ${boxes.samples.size} samples, ${results[0].reports.length} reports. Open this folder in Archive: ${output}`,
);

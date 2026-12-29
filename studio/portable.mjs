/** Build a standalone local file from source and a freshly generated synthetic depot.
 * There is deliberately no argument for an existing archive or research cache. */
import { offlineShell } from "./offline.mjs";
import { execFileSync } from "node:child_process";
import { mkdtempSync, mkdirSync, readFileSync, rmSync, writeFileSync, existsSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const root = dirname(fileURLToPath(import.meta.url));
const output = resolve(root, process.argv[2] ?? "../.local/ViewBraid.html");
if (!output.endsWith(".html") || existsSync(output)) throw new Error("Specify a new .html output path");
const utf8 = (path) => readFileSync(path, "utf8");
const base64 = (path) => readFileSync(path).toString("base64");

function depot() {
  const dir = mkdtempSync(join(tmpdir(), "viewbraid-"));
  try {
    const generated = join(dir, "depot");
    execFileSync(
      "uv",
      [
        "run",
        "--frozen",
        "--with",
        "imageio-ffmpeg==0.8.2",
        "python",
        "-m",
        "studio.demo",
        "--all-seeds",
        "--out",
        generated,
      ],
      { cwd: resolve(root, ".."), stdio: "inherit" },
    );
    const json = (name) => JSON.parse(utf8(join(generated, name + ".json")));
    const archive = json("archive");
    if (archive.source !== "synthetic" || archive.segments.length !== 6)
      throw new Error("Unexpected generated demo");
    const media = {};
    for (const { path } of archive.segments) {
      if (!/^2026\/05\/14\/[1-4]\/20260514T0942\d\d\.000Z_\d+ms\.mp4$/.test(path))
        throw new Error("Unexpected generated clip");
      media[path] = base64(join(generated, path));
    }
    return {
      archive,
      search: json("search"),
      queries: json("queries"),
      measurements: json("measurements"),
      scenes: Object.fromEntries(
        [1, 2, 3, 4].map((c) => [String(c), base64(join(generated, `scene-${c}.jpg`))]),
      ),
      media,
    };
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

const html = await offlineShell(depot());
mkdirSync(dirname(output), { recursive: true, mode: 0o700 });
writeFileSync(output, html, { flag: "wx", mode: 0o600 });
console.log("Open the offline demo locally at", output);

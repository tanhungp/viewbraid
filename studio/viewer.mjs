/** A local folder viewer. No embedded inputs, Python, FFmpeg or server required. */
import { mkdirSync, writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { offlineShell } from "./offline.mjs";

const root = dirname(fileURLToPath(import.meta.url));
const output = resolve(root, process.argv[2] ?? "../.local/ViewBraid-Viewer.html");
if (!output.endsWith(".html")) throw new Error("Choose a new .html file");
const html = await offlineShell();
mkdirSync(dirname(output), { recursive: true, mode: 0o700 });
writeFileSync(output, html, { flag: "wx", mode: 0o600 });
console.log("Open the viewer locally at", output);

/** Build the local shell. Only the private replay may reference adjacent video files. */
import { build } from "esbuild";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
const root = dirname(fileURLToPath(import.meta.url));
const utf8 = (path) => readFileSync(path, "utf8");
const base64 = (path) => readFileSync(path).toString("base64");
export async function offlineShell(data, replay = false) {
  if (replay && data === undefined) throw new Error("Missing local replay");
  const id = replay ? "private-replay" : "depot";
  const payload =
    data === undefined
      ? ""
      : `<script id="${id}" type="application/json">${JSON.stringify(data).replaceAll("<", "\\u003c")}</script>`;
  const { outputFiles } = await build({
    absWorkingDir: root,
    entryPoints: [join(root, "web/app.ts")],
    bundle: true,
    format: "iife",
    target: "es2022",
    charset: "utf8",
    write: false,
  });
  const js = outputFiles[0].text;
  const hash = createHash("sha256").update(js).digest("base64");
  const policy = `default-src 'none'; script-src 'sha256-${hash}'; style-src 'unsafe-inline'; img-src data: blob:; media-src blob:${replay ? " file:" : ""}; connect-src 'none'; base-uri 'none'; form-action 'none'`;
  const css = utf8(join(root, "web/style.css"));
  if (/<\/script/i.test(js) || /<\/style/i.test(css))
    throw new Error("Inline content cannot close the containing tag");
  const template = utf8(join(root, "web/index.html"));
  const icon = "data:image/svg+xml;base64," + base64(join(root, "../assets/brand/mark-light.svg"));
  // Keep the notices with a standalone HTML copy, outside the executable payload.
  const notices = ["NOTICE", "LICENSE", "THIRD_PARTY.md"]
    .map((name) => utf8(join(root, "..", name)))
    .join("\n");
  if (notices.includes("--")) throw new Error("Invalid HTML comment in release notices");
  const buildId = createHash("sha256")
    .update(js)
    .update(css)
    .update(template)
    .digest("hex")
    .slice(0, 12);
  const html = template
    .replace("<head>", `<head><meta name="viewbraid-build" content="${buildId}">`)
    .replace("</head>", () => `<!--\n${notices}-->\n  </head>`)
    .replace(
      '<meta charset="utf-8" />',
      `<meta charset="utf-8" /><meta http-equiv="Content-Security-Policy" content="${policy}">`,
    )
    .replace('href="/mark.svg"', () => `href="${icon}"`)
    .replace('<link rel="stylesheet" href="/style.css" />', () => `<style>${css}</style>`)
    .replace('<script type="module" src="/app.js"></script>', "")
    .replace("</body>", () => `${payload}<script>${js}</script></body>`);
  if (
    !html.includes(hash) ||
    (data !== undefined && !html.includes(`id="${id}"`)) ||
    /(src|href)="\//.test(html)
  )
    throw new Error("Unexpected page template");
  return html;
}

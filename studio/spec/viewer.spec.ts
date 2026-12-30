import { expect, test } from "@playwright/test";
import { accessChecks } from "./access.js";
import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const demo = resolve(process.env.VIEWBRAID_PORTABLE ?? "../ViewBraid-Studio.html");
const run = (script: string, ...args: string[]) =>
  execFileSync(process.execPath, [fileURLToPath(new URL("../" + script, import.meta.url)), ...args], {
    stdio: "pipe",
    encoding: "utf8",
  });

test("build the empty viewer and import a generated elapsed archive entirely offline", async ({
  page,
  context,
}, info) => {
  const errors: string[] = [],
    requests: string[] = [];
  page.on("pageerror", (err) => errors.push(err.message));
  page.on("request", (req) => {
    if (/^https?:/.test(req.url())) requests.push(req.url());
  });
  await context.route(/^https?:\/\//, (route) => route.abort());
  const viewer = info.outputPath("Empty.html");
  const folder = info.outputPath("example");
  run("viewer.mjs", viewer);
  const html = readFileSync(viewer, "utf8");
  expect(html).toContain("connect-src 'none'");
  for (const name of ["NOTICE", "LICENSE", "THIRD_PARTY.md"]) {
    expect(html).toContain(readFileSync(new URL(`../../${name}`, import.meta.url), "utf8"));
  }
  expect(html).not.toMatch(/<script id="(?:depot|private-replay)"|media-src [^;]*file:/);
  expect(() => run("viewer.mjs", viewer)).toThrow(/EEXIST/);
  expect(() => run("example.mjs", viewer, folder)).toThrow(/generated/);
  expect(run("example.mjs", demo, folder)).toContain("4 cameras, 6 clips, 91 samples, 24 reports");
  expect(() => run("example.mjs", demo, folder)).toThrow(/EEXIST/);
  const index = JSON.parse(readFileSync(resolve(folder, "archive.json"), "utf8"));
  expect(index.clock).toBe("elapsed");
  expect(index.originUtc).toBeUndefined();
  const original = readFileSync(resolve(folder, "search.json"), "utf8");
  const open = process.env.VIEWBRAID_VIEWER ? resolve(process.env.VIEWBRAID_VIEWER) : viewer;
  await page.goto(pathToFileURL(open).href);
  const button = (name: string) => page.getByRole("button", { name, exact: true });
  await expect(page.getByText("Open local recordings")).toBeVisible();
  await expect(button("Open demo")).toHaveCount(0);
  const check = await accessChecks(page);
  expect(await check()).toEqual([]);
  await expect(page.locator(".source-info")).toContainText("RTSP recordingUnavailable");
  await button("Open folder").click();
  await expect(page.getByLabel("Reuse the current site plan by camera ID")).toHaveCount(0);
  await page.locator("input[webkitdirectory]").setInputFiles(folder);
  const consent = page.getByRole("checkbox", { name: /synthetic or consented/ });
  await expect(consent).not.toBeChecked();
  await consent.check();
  await button("Index recordings").click();
  await expect(page.locator("dialog")).toBeHidden();
  await expect(page.locator("tbody tr")).toHaveCount(6);
  await expect(page.getByText("91 samples · cart_rgb")).toBeVisible();
  await button("Playback").click();
  await expect(page.getByRole("heading", { name: "Recording depot" })).toBeVisible();
  await expect(page.locator(".tile[data-signal=ready]")).toHaveCount(4);
  await expect(page.locator("#stamp")).toHaveText("+00:00:03.000");
  await expect(page.locator(".cart-shortcut")).toHaveCount(0);
  await page.locator("#seek").fill("16000");
  await expect(page.locator('[data-tile="3"]')).toContainText("Recording gap");
  await button("Review branches").click();
  await expect(page.locator(".report-heading")).toContainText("Report 16 · f481");
  await expect(page.getByText("Engine abstained")).toBeVisible();
  await expect(page.getByText("No visible branches")).toBeVisible();
  await button("Show all branches").click();
  await expect(page.locator(".branch")).toHaveCount(2);
  await expect(button("Keep")).toBeEnabled();
  await button("Unresolved").click();
  await expect(page.getByText("1 reviewed · 24 seconds")).toBeVisible();
  expect(readFileSync(resolve(folder, "search.json"), "utf8")).toEqual(original);
  await page.reload();
  await expect(page.getByText("Open local recordings")).toBeVisible();
  expect(requests).toEqual([]);
  expect(errors).toEqual([]);
});

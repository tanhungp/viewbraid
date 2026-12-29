import { test, expect, type Page, type TestInfo } from "@playwright/test";
import { readFile, mkdir, writeFile } from "node:fs/promises";
import { dirname, join, resolve } from "node:path";

async function choose(page: Page, directory: string) {
  await page.getByRole("button", { name: "Open folder", exact: true }).first().click();
  await page.locator("input[webkitdirectory]").setInputFiles(directory);
  await page.getByRole("checkbox", { name: /synthetic or consented/ }).check();
  await page.getByRole("button", { name: "Index recordings" }).click();
}

async function sample(page: Page, info: TestInfo) {
  const directory = info.outputPath("generated");
  const index = await (await page.request.get("/demo/archive.json")).json();
  const search = await (await page.request.get("/demo/search.json")).json();
  const clip = index.segments[0];
  const video = await (await page.request.get("/demo/" + clip.path)).body();
  await mkdir(join(directory, dirname(clip.path)), { recursive: true });
  await writeFile(join(directory, clip.path), video);
  return { directory, index, search, clip, video };
}

test.beforeEach(async ({ page }) => {
  page.on("pageerror", (err) => {
    throw err;
  });
  await page.goto("/");
  await page.getByRole("navigation").getByRole("button", { name: "Archive" }).click();
});

test("read local manifest, play a real file and review an attached result", async ({ page }, info) => {
  const { directory, index, search, clip } = await sample(page, info);
  await writeFile(
    join(directory, "archive.json"),
    JSON.stringify({ ...index, measurements: undefined, segments: [clip] }),
  );
  await writeFile(join(directory, "search.json"), JSON.stringify(search));
  const urls: string[] = [];
  page.on("request", (req) => {
    if (!req.url().startsWith("blob:")) urls.push(req.url());
  });
  await choose(page, directory);
  await expect(page.locator("dialog")).not.toBeVisible();
  await expect(page.locator("tbody tr")).toHaveCount(1);
  await page.getByRole("navigation").getByRole("button", { name: "Playback" }).click();
  await expect(page.locator('[data-tile="1"]')).toHaveAttribute("data-signal", "ready");
  await expect(page.locator('[data-tile="1"] video')).toHaveAttribute("src", /^blob:/);
  await expect(page.locator('.tile[data-signal="gap"]')).toHaveCount(3);
  await page.getByRole("button", { name: "Review branches" }).click();
  // Rank one at 10 belongs to camera 2, intentionally missing from this import.
  await page.getByRole("button", { name: "Report 10, Top result returned", exact: true }).click();
  await expect(page.locator("#sample-screen")).toHaveAttribute("data-signal", "gap");
  await expect(page.getByRole("button", { name: "Keep", exact: true })).toBeDisabled();
  await page.getByRole("button", { name: "Report 4, Top result returned", exact: true }).click();
  await expect(page.getByRole("button", { name: "Keep", exact: true })).toBeEnabled();
  expect(urls.filter((url) => !url.endsWith("/mark.svg"))).toEqual([]);
});
test("index partitions without a manifest, then attach by explicit UTC origin", async ({
  page,
}, info) => {
  const { directory, search } = await sample(page, info);
  await choose(page, directory);
  await expect(page.locator("dialog")).toBeHidden();
  await expect(page.getByText("None attached.", { exact: false })).toBeVisible();
  await page.getByRole("button", { name: "Load results", exact: true }).first().click();
  const modal = page.getByRole("dialog");
  await modal.locator("input[type=file]").setInputFiles({
    name: "result.json",
    mimeType: "application/json",
    buffer: Buffer.from(JSON.stringify(search)),
  });
  await modal.getByRole("button", { name: "Load results" }).click();
  await expect(modal.getByRole("alert")).toContainText("UTC timestamp");
  await modal.getByRole("textbox").fill("2026-05-14T09:42:00.000Z");
  await modal.getByRole("button", { name: "Load results" }).click();
  await expect(page.locator("#seed-screen")).toHaveAttribute("data-signal", "ready");
  await expect(page.getByRole("heading", { name: "Review", exact: true })).toBeVisible();
});

test("invalid clip metadata or codecs never produce an active video", async ({ page }, info) => {
  const { directory, video } = await sample(page, info);
  await writeFile(join(directory, "short.mp4"), video);
  await writeFile(join(directory, "broken.webm"), "no video here");
  const s = { camera: "1", path: "short.mp4", startUtc: "2026-01-01T00:00:00Z", durationMs: 4000 };
  const data = {
    version: 1,
    recording: "short",
    originUtc: s.startUtc,
    segments: [s, { ...s, camera: "2", path: "broken.webm" }],
  };
  await writeFile(join(directory, "archive.json"), JSON.stringify(data));
  await choose(page, directory);
  await page.getByRole("navigation").getByRole("button", { name: "Playback" }).click();
  await expect(page.getByText("Duration mismatch")).toBeVisible();
  await expect(page.getByText("Cannot decode video")).toBeVisible();
  await expect(page.locator('.tile[data-signal="ready"]')).toHaveCount(0);
});
test("incompatible and unsafe manifests leave the previous session intact", async ({ page }, info) => {
  const { directory, clip, index } = await sample(page, info);
  await writeFile(
    join(directory, "archive.json"),
    JSON.stringify({ ...index, search: undefined, segments: [{ ...clip, path: "../private.mp4" }] }),
  );
  await choose(page, directory);
  await expect(page.getByRole("dialog").getByRole("alert")).toContainText("relative file paths");
  await page.keyboard.press("Escape");
  await expect(page.locator("tbody tr")).toHaveCount(6);
  await expect(page.getByText("Synthetic demo", { exact: true })).toBeVisible();
});

test("only whitelisted sample files are reachable, with single-range support", async ({ page }) => {
  const { request } = page;
  const index = await (await request.get("/demo/archive.json")).json();
  const url = "/demo/" + index.segments[0].path;
  const head = await request.head(url);
  const length = Number(head.headers()["content-length"]);
  const tail = await request.get(url, { headers: { range: "bytes=-16" } });
  expect(tail.status()).toBe(206);
  expect(tail.headers()["content-range"]).toBe(`bytes ${length - 16}-${length - 1}/${length}`);
  expect((await tail.body()).length).toBe(16);
  expect((await request.get(url, { headers: { range: `bytes=${length}-` } })).status()).toBe(416);
  expect((await request.get("/.git/config")).status()).toBe(404);
  expect((await request.get("/.local/private-query.json")).status()).toBe(404);
  expect((await request.post("/")).status()).toBe(501);
  expect((await request.get("/", { headers: { "Sec-Fetch-Site": "cross-site" } })).status()).toBe(403);
  expect((await request.get("/", { headers: { host: "other.invalid" } })).status()).toBe(403);
  expect(head.headers()["content-security-policy"]).toContain("frame-ancestors 'none'");
});

for (const [label, source] of Object.entries({
  single: process.env.VIEWBRAID_CHECK_SEARCH,
  comparison: process.env.VIEWBRAID_CHECK_ALL,
  prefix: process.env.VIEWBRAID_CHECK_PREFIX,
})) {
  if (!source) continue;
  test(`compare every supplied ${label} CLI report against browser state without media`, async ({
    page,
  }) => {
    test.setTimeout(45000);
    const file = resolve(source);
    const doc = JSON.parse(await readFile(file, "utf8"));
    const methods = Object.keys(doc.cutoffs);
    await page.getByRole("button", { name: "Load results", exact: true }).click();
    const dlg = page.getByRole("dialog");
    await dlg.locator("input[type=file]").setInputFiles(file);
    await dlg.getByRole("button", { name: "Load results" }).click();
    await expect(dlg).toBeHidden();
    for (const [index, method] of methods.entries()) {
      if (index > 0) {
        const select = page.getByRole("combobox", { name: "Method", exact: true });
        await expect(select).toBeVisible();
        await select.selectOption(String(index));
        await page.getByRole("button", { name: "Review branches", exact: true }).click();
      }
      await expect(page.getByRole("heading", { name: "Review", exact: true })).toBeVisible();
      await expect(page.getByText("Elapsed", { exact: true })).toBeVisible();
      const offered = doc.review_request && ["listwise", "reranked"].includes(method);
      if (offered) {
        await expect(page.getByRole("button", { name: "Suggested review" })).toBeVisible();
        await expect(page.locator(".tick[aria-current=true]")).toHaveAttribute(
          "data-index",
          String(doc.review_request.second),
        );
      }
      const states = [];
      for (let start = 0; start < doc.ticks.length; start += 24) {
        const jump = page.locator("#jump-to");
        await jump.fill(String(start));
        await jump.press("Enter");
        await expect(page.locator(".tick").first()).toHaveAttribute("data-index", String(start));
        states.push(
          ...(await page.locator(".tick").evaluateAll((nodes) => nodes.map((n) => n.classList[1]))),
        );
      }
      expect(states).toEqual(
        doc.ticks.map((t: Record<string, any>) => (t.seed ? "seed" : t[method].state)),
      );
      // Compare the first available candidate set, retaining original order and raw scores.
      const t = doc.ticks.find((row: Record<string, any>) => row[method]?.suggestions.length);
      if (t) {
        await page.getByLabel("Maximum branches").selectOption("5");
        await page.locator("#jump-to").fill(String(t.second));
        await page.locator("#jump-to").press("Enter");
        const raw = await page
          .locator(".branch .score")
          .evaluateAll((nodes) => nodes.map((n) => Number(n.getAttribute("title"))));
        expect(raw).toEqual(t[method].suggestions.map((s: { score: number }) => s.score));
        await expect(page.getByRole("button", { name: "Keep", exact: true })).toBeDisabled();
      }
      await page.getByRole("navigation").getByRole("button", { name: "Archive" }).click();
      await expect(page.locator(".source-info dd").first()).toHaveText(method);
    }
  });
}

if (process.env.VIEWBRAID_CHECK_RTSP) {
  test("play and inspect the recorded four-second loopback clip", async ({ page }) => {
    await choose(page, resolve(process.env.VIEWBRAID_CHECK_RTSP!));
    await expect(page.locator("tbody tr")).toHaveCount(1);
    await page.getByRole("navigation").getByRole("button", { name: "Playback" }).click();
    await expect(page.locator(".tile")).toHaveAttribute("data-signal", "ready");
    await expect
      .poll(() => page.locator("video").evaluate((v: HTMLVideoElement) => v.duration))
      .toBeCloseTo(4);
    await page.getByRole("button", { name: "Review branches" }).click();
    await expect(page.getByRole("button", { name: "Keep", exact: true })).toBeEnabled();
  });
}

if (process.env.VIEWBRAID_CHECK_EXCERPT) {
  test("replay a verified benchmark excerpt on its elapsed clock with the off-grid seed", async ({
    page,
  }) => {
    const path = resolve(process.env.VIEWBRAID_CHECK_EXCERPT!);
    const archive = JSON.parse(await readFile(join(path, "archive.json"), "utf8"));
    const query = JSON.parse(await readFile(join(path, "search.json"), "utf8"));
    await choose(page, path);
    await expect(page.getByRole("dialog")).not.toBeVisible();
    await expect(page.locator("tbody tr")).toHaveCount(archive.segments.length);
    await expect(page.getByRole("columnheader", { name: "Start · Elapsed" })).toBeVisible();
    await expect(page.getByText(/1970-01/)).toHaveCount(0);
    await page.getByRole("navigation").getByRole("button", { name: "Playback" }).click();
    const tile = page.locator(`[data-tile="${query.seed.camera}"]`);
    await expect(tile).toHaveAttribute("data-signal", "ready");
    await expect(tile.locator(".overlay rect")).toHaveCount(1);
    const start = archive.segments[0].startMs / 1000;
    const presented = await tile.locator("video").evaluate((v: HTMLVideoElement) => v.currentTime);
    expect(Math.abs(presented + start - (query.seed.frame - 1) / 30)).toBeLessThan(0.01);
    await page.getByRole("button", { name: "Review branches" }).click();
    await expect(page.getByRole("button", { name: "Keep", exact: true })).toBeEnabled();
    await page.getByText("How to read this result").click();
    await expect(page.getByText("First box correct")).toBeVisible();
    await page.getByRole("button", { name: "Unresolved", exact: true }).click();
    await expect(page.getByText(/1 reviewed ·/)).toBeVisible();
  });
}

if (process.env.VIEWBRAID_CHECK_MODES) {
  for (const name of ["video", "samples", "review"]) {
    test("loopback mode " + name + " has only the requested evidence", async ({ page }) => {
      await choose(page, resolve(process.env.VIEWBRAID_CHECK_MODES!, name));
      await expect(page.getByRole("dialog")).toBeHidden();
      await expect(page.locator("tbody tr")).toHaveCount(1);
      await expect(page.getByText("4 samples · cart_rgb", { exact: true })).toHaveCount(
        name === "video" ? 0 : 1,
      );
      await page.getByRole("navigation").getByRole("button", { name: "Playback" }).click();
      const boxes = page.getByLabel("Recorded boxes");
      await expect(boxes).toHaveCount(name === "video" ? 0 : 1);
      if (name !== "video") await boxes.check();
      await expect(page.locator(".tile")).toHaveAttribute("data-signal", "ready");
      await expect(page.getByRole("button", { name: "Review branches" })).toHaveCount(
        name === "review" ? 1 : 0,
      );
      if (name === "review") {
        await expect(page.locator(".tile .overlay:not([hidden]) rect")).toHaveCount(1);
        await page.getByRole("button", { name: "Review branches" }).click();
        await expect(page.getByRole("button", { name: "Keep", exact: true })).toBeEnabled();
      }
    });
  }
}

test("withhold review when the decoded size disagrees with an otherwise compatible report", async ({
  page,
}, info) => {
  const { directory, index, search, clip } = await sample(page, info);
  // Repackage the same small synthetic boxes as a normal 1080 x 720 result.
  const renamed = {
    ...search,
    cutoffs: { example: 0.98 },
    resolution: [1080, 720],
    ticks: search.ticks.map(({ cart_rgb, ...tick }: { cart_rgb?: unknown }) =>
      cart_rgb ? { ...tick, example: cart_rgb } : tick,
    ),
  };
  await writeFile(
    join(directory, "archive.json"),
    JSON.stringify({ ...index, measurements: undefined, segments: [clip] }),
  );
  await writeFile(join(directory, "search.json"), JSON.stringify(renamed));
  await choose(page, directory);
  await page.getByRole("navigation").getByRole("button", { name: "Review" }).click();
  await page.getByRole("button", { name: "Report 4, Top result returned", exact: true }).click();
  await expect(page.locator("#seed-screen")).toHaveAttribute("data-signal", "wrong-size");
  await expect(page.locator("#sample-screen")).toHaveAttribute("data-signal", "wrong-size");
  await expect(page.getByRole("button", { name: "Keep", exact: true })).toBeDisabled();
  await expect(page.getByRole("button", { name: "Reject", exact: true })).toBeDisabled();
  await expect(page.getByRole("button", { name: "Compare", exact: true })).toBeDisabled();
  await expect(page.getByRole("button", { name: "Unresolved", exact: true })).toBeEnabled();
});

test("cancelling a slow import does not replace the current session or the next dialog", async ({
  page,
}, info) => {
  const { directory, index, clip } = await sample(page, info);
  await writeFile(
    join(directory, "archive.json"),
    JSON.stringify({ ...index, measurements: undefined, search: undefined, segments: [clip] }),
  );
  // Resolve file.text only after Cancel, without relying on disk timing.
  await page.evaluate(() => {
    const read = File.prototype.text;
    File.prototype.text = async function () {
      if (this.name === "archive.json")
        await new Promise<void>((resolve) => {
          document.body.dataset.read = "pending";
          window.addEventListener("release-read", () => resolve(), { once: true });
        });
      const value = await read.call(this);
      document.body.dataset.read = "done";
      return value;
    };
  });
  await choose(page, directory);
  await expect(page.locator("body")).toHaveAttribute("data-read", "pending");
  await page.getByRole("button", { name: "Cancel", exact: true }).click();
  await page.getByRole("button", { name: "Load results", exact: true }).first().click();
  await page.evaluate(() => window.dispatchEvent(new Event("release-read")));
  await expect(page.locator("body")).toHaveAttribute("data-read", "done");
  await expect(page.getByRole("dialog")).toContainText("Load search results");
  await expect(page.locator("tbody tr")).toHaveCount(6);
  await expect(page.getByText("Synthetic demo", { exact: true })).toBeVisible();
});
test("a declared tail beyond the decoder duration stays blank and is reversible", async ({
  page,
}, info) => {
  const { directory, index, clip, video } = await sample(page, info);
  await writeFile(join(directory, "sample.mp4"), video);
  await writeFile(
    join(directory, "archive.json"),
    JSON.stringify({
      ...index,
      search: undefined,
      measurements: undefined,
      segments: [{ ...clip, path: "sample.mp4", durationMs: clip.durationMs + 60 }],
    }),
  );
  await choose(page, directory);
  await page.getByRole("navigation").getByRole("button", { name: "Playback" }).click();
  const tile = page.locator('[data-tile="1"]');
  await expect(tile).toHaveAttribute("data-signal", "ready");
  await page.locator("#seek").press("End");
  await expect(tile).toContainText("File ended before declared end");
  await expect(tile.locator("video")).toHaveCSS("visibility", "hidden");
  await page.locator("#seek").press("Home");
  await expect(tile).toHaveAttribute("data-signal", "ready");
});

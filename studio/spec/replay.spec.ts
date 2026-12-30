/** Optional browser checks for local 025/026 video or an existing 025 review.
 * No private screenshot, trace, video or fixture is written into the repo. */
import { test, expect } from "@playwright/test";
import { accessChecks } from "./access.js";
import { readFile } from "node:fs/promises";
import { existsSync, readFileSync } from "node:fs";
import { resolve, join } from "node:path";
import { pathToFileURL } from "node:url";

type Suggestion = { camera: number; score: number };
type Tick = { second: number; association?: { state: string; suggestions: Suggestion[] } };
// Source-specific ranks, states and cameras stay in the operator's local files.
const suggestions = (tick: Tick) => tick?.association?.suggestions ?? [];
const visible = (tick: Tick) => suggestions(tick).filter((s) => s.score >= 0.1);
const dir = resolve(process.env.VIEWBRAID_REPLAY!);
const rootIndex = JSON.parse(readFileSync(join(dir, "archive.json"), "utf8"));
const isFull = rootIndex.extent === "full-025";
const videoOnly = rootIndex.search === undefined;

if (videoOnly)
  test("seven synchronized views keep their source limits without any prepared reports", async ({
    page,
    context,
  }) => {
    test.setTimeout(90000);
    const errors: string[] = [];
    await context.route(/^https?:\/\//, (route) => {
      errors.push("network request");
      return route.abort();
    });
    page.on("pageerror", (e) => errors.push(e.message));
    const nav = (name: string) => page.locator(`[data-do="nav"][data-page="${name}"]`).click();
    const session = page.getByLabel("Recording session");
    const ready = page.locator('.tile[data-signal="ready"]');
    const seek = async (ms: number) => {
      await page.locator("#seek").fill(String(ms));
      await expect(page.locator("#stamp")).toHaveText("+" + new Date(ms).toISOString().slice(11, 23));
    };
    await page.goto(pathToFileURL(join(dir, "ViewBraid-local.html")).href);
    const check = await accessChecks(page);
    const viewer = JSON.parse((await page.locator("#private-replay").textContent())!);
    expect(viewer.archive).toEqual(rootIndex);
    expect(viewer.search).toBeUndefined();
    expect(viewer.alternate).toBeUndefined();
    const sessions = [rootIndex];
    if (existsSync(join(dir, "session-026", "archive.json"))) {
      const extra = JSON.parse(readFileSync(join(dir, "session-026", "archive.json"), "utf8"));
      expect(viewer.session026).toEqual(extra);
      sessions.push(extra);
    }
    for (const index of sessions) {
      if (index !== rootIndex) await session.selectOption(index.recording);
      await expect(session).toHaveValue(index.recording);
      await expect(page.locator("#stamp")).toHaveText("+00:00:00.000");
      await expect(ready).toHaveCount(7);
      expect(
        await page
          .locator(".tile")
          .evaluateAll((nodes) => nodes.map((n) => n.getAttribute("data-tile"))),
      ).toEqual(["1", "2", "3", "4", "5", "6", "7"]);
      await expect(page.locator("#reference, #wall-marks, [data-do=review], .marker-label")).toHaveCount(
        0,
      );
      await expect(page.locator("[data-do=evidence]")).toBeDisabled();
      expect(await check()).toEqual([]);
      const toggle = page.locator("[data-do=toggle]");
      await toggle.click();
      await expect
        .poll(() =>
          ready
            .locator("video")
            .evaluateAll(
              (vs) => vs.length === 7 && vs.every((v) => (v as HTMLVideoElement).currentTime > 0.2),
            ),
        )
        .toBe(true);
      await toggle.click();
      for (const sec of [87, 100, index.recording === "025" ? 268 : 257]) {
        await seek(sec * 1000);
        await expect(ready).toHaveCount(7);
        await expect
          .poll(() =>
            ready
              .locator("video")
              .evaluateAll(
                (vs, s) =>
                  vs.length === 7 &&
                  vs.every((v) => Math.abs((v as HTMLVideoElement).currentTime - s) < 0.002),
                sec,
              ),
          )
          .toBe(true);
        await expect(page.locator(".overlay:not([hidden]) rect")).toHaveCount(0);
      }
      const ends: number[] = index.segments.map((s: { durationMs: number }) => s.durationMs);
      const end = Math.max(...ends);
      await seek(end - 1);
      await expect(ready).toHaveCount(ends.filter((v) => v === end).length);
      for (const s of index.segments) {
        if (s.durationMs === end) continue;
        const tile = page.locator(`[data-tile="${s.camera}"]`);
        await expect(tile).toContainText("Camera ended");
        expect(await tile.locator("video").getAttribute("src")).toBeNull();
      }
      await nav("archive");
      await expect(page.locator("tbody tr")).toHaveCount(7);
      await expect(page.getByText(/CC BY 4.0/)).toBeVisible();
      expect(await check()).toEqual([]);
      await nav("review");
      await expect(page.getByText("Playback only", { exact: true })).toBeVisible();
      await expect(page.locator(".branch, #reference, [data-do=keep]")).toHaveCount(0);
      expect(await check()).toEqual([]);
      await nav("plan");
      await expect(page.locator("[data-door]")).toHaveCount(5);
      await expect(page.locator(".co-visible")).toHaveCount(1);
      expect(await check()).toEqual([]);
      await nav("playback");
    }
    if (sessions.length === 2) {
      await session.selectOption("025");
      await expect(page.locator("#stamp")).toHaveText("+00:04:29.799");
    }
    expect(errors).toEqual([]);
  });

if (!videoOnly && !isFull)
  test("local 025 replay preserves elapsed frames, native ranks and abstention through a manual review", async ({
    page,
    context,
  }) => {
    const root = resolve(process.env.VIEWBRAID_REPLAY!);
    const src = join(root, "search.json");
    const orig = await readFile(src, "utf8");
    const native = JSON.parse(orig);
    const files = JSON.parse(await readFile(join(root, "archive.json"), "utf8"));
    expect(native.recording).toBe("025");
    expect(native.seed.frame).toBe(2393);
    expect(files.segments).toHaveLength(7);
    const events: string[] = [];
    context.on("request", (r) => {
      if (/^https?:/.test(r.url())) events.push("Unexpected HTTP request");
    });
    await context.route(/^https?:\/\//, (route) => route.abort());
    page.on("pageerror", (err) => events.push(err.message));
    const button = (name: string) => page.getByRole("button", { name, exact: true }).first();
    const go = (name: string) =>
      page.getByRole("navigation").getByRole("button", { name, exact: true }).click();
    const tiles = page.locator('.tile[data-signal="ready"]');
    const branches = page.locator(".branch");
    const jump = async (n: number) => {
      const box = page.getByLabel("Jump to report second");
      await box.fill(String(n));
      await box.press("Enter");
      await expect(page.locator(".tick[aria-current=true]")).toHaveAttribute("data-index", String(n));
    };
    const scores = () =>
      page
        .locator(".branch .score")
        .evaluateAll((nodes) => nodes.map((n) => Number(n.getAttribute("title"))));
    const sample = (n: number) => native.ticks[n].association;
    const rows: Tick[] = native.ticks;
    const inside = rows.filter(
      (t) =>
        t.second >= files.segments[0].startMs / 1000 &&
        t.second < (files.segments[0].startMs + files.segments[0].durationMs) / 1000,
    );
    const returned = inside.find((t) => {
      const s = suggestions(t);
      return (
        t.association?.state === "returned" &&
        s.length >= 3 &&
        s[0].camera !== s[1].camera &&
        s[0].score > s[1].score
      );
    })!;
    const pick = returned.second;
    const abstention = inside.find(
      (t) => t.association?.state === "unknown" && suggestions(t).length > 0,
    )!.second;
    const first = rows.find((t) => t.second > native.seed.second && suggestions(t).length)!.second;
    const rawScores = (n: number) => sample(n).suggestions.map((s: { score: number }) => s.score);
    await page.goto(pathToFileURL(join(root, "ViewBraid-local.html")).href);
    await expect(tiles).toHaveCount(3);
    const t = (native.seed.frame - 1) / 30;
    const start = files.segments[0].startMs / 1000;
    await expect(page.locator('[data-tile="6"] .overlay rect')).toHaveCount(1);
    for (const vid of await tiles.locator("video").all()) {
      await expect(vid).toHaveJSProperty("videoWidth", 1080);
      await expect(vid).toHaveJSProperty("videoHeight", 720);
      expect(
        Math.abs((await vid.evaluate((v: HTMLVideoElement) => v.currentTime)) + start - t),
      ).toBeLessThan(0.01);
    }
    await button("Review branches").click();
    await expect(page.locator(".tick[aria-current=true]")).toHaveAttribute("data-index", String(first));
    await go("Playback");
    await button("Play").click();
    await expect
      .poll(() =>
        page
          .locator("video")
          .first()
          .evaluate((v: HTMLVideoElement) => v.currentTime),
      )
      .toBeGreaterThan(t - start + 0.3);
    await button("Pause").click();
    await expect(tiles).toHaveCount(3);
    const times = await tiles
      .locator("video")
      .evaluateAll((nodes) => nodes.map((v) => (v as HTMLVideoElement).currentTime));
    expect(Math.max(...times) - Math.min(...times)).toBeLessThan(0.15);
    await button("Previous cameras").click();
    await expect(tiles).toHaveCount(4);
    await go("Archive");
    await expect(page.locator("tbody tr")).toHaveCount(7);
    await expect(page.getByText(/Video at reports 72–95/)).toBeVisible();
    await expect(page.getByText(/CC BY 4.0/)).toBeVisible();
    await expect(page.getByRole("columnheader", { name: "Start · Elapsed" })).toBeVisible();
    await page.getByLabel("Filter recordings by camera").selectOption("5");
    await expect(page.locator("tbody tr")).toHaveCount(1);
    await page.locator("tbody button").click();
    await expect(page.locator("#stamp")).toHaveText("+00:01:12.000");
    await go("Review");
    await jump(pick);
    await expect(page.locator(".branch [data-signal=ready]")).toHaveCount(3);
    expect(await scores()).toEqual(rawScores(pick).slice(0, 3));
    await page.getByLabel("Maximum branches").selectOption("5");
    expect(await scores()).toEqual(rawScores(pick));
    await page.getByText("How to read this result").click();
    await expect(
      page.getByText(`Frame ${pick * 30 + 1} · reference frame ${native.seed.frame}`, { exact: false }),
    ).toBeVisible();
    const floor = page.getByLabel("Minimum rank score");
    await floor.fill(String((rawScores(pick)[0] + rawScores(pick)[1]) / 2));
    await floor.press("Enter");
    await expect(branches).toHaveCount(1);
    await floor.fill(String(rawScores(pick)[0] + 1));
    await floor.press("Enter");
    await expect(branches).toHaveCount(0);
    await expect(page.getByText("Returned · rank 1 hidden")).toBeVisible();
    await button("Clear filters").click();
    await button("All cameras").click();
    await page.locator(`#groups input[data-camera="${suggestions(returned)[0].camera}"]`).uncheck();
    await button("Done").click();
    await expect(branches.first()).toHaveAttribute("data-rank", "2");
    await expect(page.getByText("Returned · rank 1 hidden")).toBeVisible();
    await page.locator("[data-do=groups]").click();
    await button("Show all").click();
    await expect(button("Compare")).toBeEnabled();
    await button("Compare").click();
    await expect(page.locator(".compare-view[data-signal=ready]")).toHaveCount(2);
    await expect(page.locator("#pair-clock-0")).toContainText("00:01:19.733");
    await expect(page.locator("#pair-clock-1")).toContainText(
      new Date(pick * 1000).toISOString().slice(11, 23),
    );
    await button("Play both").click();
    await expect.poll(() => page.locator("#pair-time").inputValue().then(Number)).toBeGreaterThan(100);
    await page.keyboard.press("Escape");
    await jump(abstention);
    await expect(page.getByText("Engine abstained")).toBeVisible();
    await expect(button("Reject")).toBeEnabled();
    expect(await scores()).toEqual(rawScores(abstention).slice(0, 5));
    await page.getByLabel("Review note").fill("Local integration check");
    await button("Unresolved").click();
    await button("Review log").click();
    const wait = page.waitForEvent("download");
    await button("Save review JSON").click();
    const file = await (await wait).path();
    const log = JSON.parse(await readFile(file, "utf8"));
    expect(log.decisions).toEqual([
      { second: abstention, action: "unresolved", note: "Local integration check" },
    ]);
    await page.keyboard.press("Escape");
    await button("Undo").click();
    await expect(page.getByText("0 reviewed · 269 seconds")).toBeVisible();
    await button("Review log").click();
    await page.locator("dialog input[type=file]").setInputFiles(file);
    await button("Restore").click();
    await expect(page.getByText("1 reviewed · 269 seconds")).toBeVisible();
    await expect(page.getByText("Engine abstained")).toBeVisible();
    expect(await scores()).toEqual(rawScores(abstention).slice(0, 5));
    await jump(native.seed.second);
    await expect(page.getByText("Reference · excluded")).toBeVisible();
    await jump(96);
    await expect(page.locator("#sample-screen")).toContainText("Outside excerpt");
    for (const action of ["Compare", "Keep", "Reject", "Play snippet"])
      await expect(button(action)).toBeDisabled();
    await expect(button("Unresolved")).toBeEnabled();
    await jump(pick);
    expect(await scores()).toEqual(rawScores(pick));
    const embedded = await page.locator("#private-replay").textContent();
    expect(JSON.parse(embedded!).search).toEqual(native);
    expect((await readFile(src, "utf8")) === orig).toBe(true);
    await page.reload();
    await expect(tiles).toHaveCount(3);
    await go("Review");
    await expect(page.getByText("0 reviewed · 269 seconds")).toBeVisible();
    expect(events).toEqual([]);
  });

if (!videoOnly && isFull)
  test("full 025 · wall, selected evidence, filters, query isolation, layout and source boundaries", async ({
    page,
    context,
  }) => {
    test.setTimeout(90000);
    // Observe the browser's presented frame independently of the seek request.
    const checkDecodedFrames = context.browser()?.browserType().name() === "chromium";
    if (checkDecodedFrames)
      await page.addInitScript(() => {
        const attached = new WeakSet<HTMLVideoElement>();
        const monitor = new MutationObserver(() => {
          for (const video of document.querySelectorAll<HTMLVideoElement>("video")) {
            if (attached.has(video)) continue;
            attached.add(video);
            const observe: VideoFrameRequestCallback = (_, metadata) => {
              if (!video.isConnected) return;
              video.dataset.presentedFrame = String(Math.round(metadata.mediaTime * 30) + 1);
              video.requestVideoFrameCallback(observe);
            };
            video.requestVideoFrameCallback(observe);
          }
        });
        monitor.observe(document, { childList: true, subtree: true });
      });
    const hasSecond = existsSync(join(dir, "session-026", "archive.json"));
    const session = page.getByLabel("Recording session");
    const native = await readFile(join(dir, "search.json"), "utf8");
    const search = JSON.parse(native);
    const archive = JSON.parse(await readFile(join(dir, "archive.json"), "utf8"));
    const issues: string[] = [];
    await context.route(/^https?:\/\//, (route) => {
      issues.push("Network request");
      return route.abort();
    });
    page.on("pageerror", (e) => issues.push(e.message));
    await page.goto(pathToFileURL(join(dir, "ViewBraid-local.html")).href);
    const check = await accessChecks(page);
    const auditEvidence = async () => {
      expect((await check()).map((v) => v.rule)).toEqual([]);
    };
    const act = (name: string) => page.locator(`[data-do="${name}"]`).first().click();
    const nav = (name: string) => page.locator(`[data-do="nav"][data-page="${name}"]`).click();
    const ready = page.locator(".tile[data-signal=ready]");
    const stamp = page.locator("#stamp");
    const seek = async (ms: number) => {
      await page.locator("#seek").fill(String(ms));
      await expect(stamp).toHaveText("+" + new Date(ms).toISOString().slice(11, 23));
    };
    const jump = async (n: number) => {
      const input = page.getByLabel("Jump to report second");
      await input.fill(String(n));
      await input.press("Enter");
      await expect(input).toHaveValue(String(n));
    };
    const frames = async (selector: string, n: number, k: number) => {
      const video = page.locator(selector);
      await expect(video).toHaveCount(k);
      await expect
        .poll(async () =>
          video.evaluateAll(
            (vs, s) => vs.every((v) => Math.abs((v as HTMLVideoElement).currentTime - s) < 0.002),
            n,
          ),
        )
        .toBe(true);
    };
    const rows: Tick[] = search.ticks;
    const raw = (n: number) => suggestions(rows[n]).map((s) => s.score);
    const skip = rows.find(
      (row, i) =>
        i > 0 &&
        i + 1 < rows.length &&
        row.association?.state === "unknown" &&
        suggestions(row).length &&
        !visible(row).length &&
        visible(rows[i - 1]).length &&
        visible(rows[i + 1]).length,
    )!.second;
    const prev = skip - 1,
      next = skip + 1;
    const selected = visible(rows[87]);
    const last = visible(rows[268]).length;
    const sources = (items: Suggestion[]) => items.map((s) => "Camera " + s.camera);
    const tiles = () =>
      page.locator(".tile").evaluateAll((els) => els.map((el) => el.getAttribute("data-tile")));
    const cards = page.locator(".measured-card");
    const reference = page.getByLabel("Saved reference", { exact: true });
    const marks = page.locator(".tile .overlay:not([hidden]) rect");
    const floor = page.getByLabel("Minimum rank score");
    await expect(ready).toHaveCount(7);
    await expect(stamp).toHaveText("+00:00:00.000");
    const order = await tiles();
    expect(order).toEqual(["1", "2", "3", "4", "5", "6", "7"]);
    await act("toggle");
    await expect
      .poll(() =>
        page
          .locator("video")
          .first()
          .evaluate((v) => (v as HTMLVideoElement).currentTime),
      )
      .toBeGreaterThan(0.2);
    await expect(marks).toHaveCount(0);
    await act("toggle");
    await act("go-seed");
    await expect(page.locator('[data-tile="6"] .overlay:not([hidden]) rect')).toHaveCount(1);
    await frames(".tile video", 2392 / 30, 7);
    if (checkDecodedFrames)
      await expect(page.locator('[data-tile="6"] video')).toHaveAttribute(
        "data-presented-frame",
        "2393",
      );
    if ((await reference.locator("option").count()) === 2) {
      const ref4 = page.locator('[data-do="seed-frame"][data-camera="4"]');
      const ref6 = page.locator('[data-do="seed-frame"][data-camera="6"]');
      const saved = page.locator(".saved-outline rect");
      await ref4.click();
      await frames(".tile video", 79, 7);
      await expect(reference).toHaveValue("0");
      await expect(saved).toHaveAccessibleName("Use saved reference C4 frame 2371");
      await expect(saved).toBeVisible();
      await seek(79001);
      await expect(saved).toHaveCount(0);
      await ref4.click();
      await saved.click();
      await expect(reference).toHaveValue("1");
      await expect(saved).toHaveCount(0);
      await ref6.click();
      await frames(".tile video", 2392 / 30, 7);
      await expect(saved).toHaveAccessibleName("Use saved reference C6 frame 2393");
      await expect(saved).toBeVisible();
      await saved.press("Enter");
      await expect(reference).toHaveValue("0");
      await expect(saved).toHaveCount(0);
    }
    await seek(83943);
    await frames(".tile video", 83.943, 7);
    await expect(marks).toHaveCount(0);
    await nav("review");
    await jump(87);
    await expect(page.locator(".branch")).toHaveCount(selected.length);
    await expect(page.locator(".filter-count")).toContainText(
      `${raw(87).length - selected.length} hidden`,
    );
    await expect(floor).toHaveValue("0.1");
    await nav("playback");
    await expect(stamp).toHaveText("+00:01:27.000");
    await expect(cards).toHaveCount(selected.length);
    expect(await cards.locator("h2").allTextContents()).toEqual(sources(selected));
    await expect(cards.first().locator(".rank-tag [title]")).toHaveAttribute(
      "title",
      String(selected[0].score),
    );
    await frames(".measured-card video", 87, selected.length);
    if (checkDecodedFrames)
      await expect(cards.locator('video[data-presented-frame="2611"]')).toHaveCount(selected.length);
    await auditEvidence();
    const playhead = page.locator("#report-seek");
    await playhead.fill("87999");
    await expect(page.locator("#evidence-second")).toHaveValue("87");
    await expect(page.locator("#sequence-time")).toHaveText("+00:01:27.999");
    await expect(stamp).toHaveText("+00:01:27.000");
    await frames(".measured-card video", 87.999, selected.length);
    await expect(cards.locator(".overlay:not([hidden]) rect")).toHaveCount(0);
    await act("snap");
    await frames(".measured-card video", 87, selected.length);
    await expect(cards.locator(".overlay:not([hidden]) rect")).toHaveCount(selected.length);
    await act("clip");
    await expect(cards.first().locator(".overlay:not([hidden]) rect")).toHaveCount(0);
    await expect
      .poll(() =>
        cards
          .first()
          .locator("video")
          .evaluate((v) => (v as HTMLVideoElement).currentTime),
      )
      .toBeLessThan(87);
    await act("clip");
    await expect(cards.locator(".overlay:not([hidden]) rect")).toHaveCount(selected.length);
    await act("wall");
    await expect(stamp).toHaveText("+00:01:27.000");
    await expect(ready).toHaveCount(7);
    await frames(".tile video", 87, 7);
    expect(await tiles()).toEqual(order);
    await expect(
      page.locator(`[data-tile="${selected[0].camera}"] .overlay:not([hidden]) rect`),
    ).toHaveCount(1);
    await page.locator("#wall-marks").uncheck();
    await expect(marks).toHaveCount(0);
    await page.locator("#wall-marks").check();
    await expect(marks).toHaveCount(new Set(sources(selected)).size);
    await seek(87001);
    await expect(marks).toHaveCount(0);
    await act("review");
    await jump(100);
    await expect(page.locator("#sample-screen[data-signal=ready]")).toHaveCount(1);
    await frames("#sample-screen video", 100, 1);
    await act("multiview");
    await expect(stamp).toHaveText("+00:01:40.000");
    await act("show-every");
    await expect(cards.locator(".overlay:not([hidden]) rect")).toHaveCount(raw(100).length);
    await frames(".measured-card video", 100, raw(100).length);
    if (checkDecodedFrames)
      await expect(cards.locator('video[data-presented-frame="3001"]')).toHaveCount(raw(100).length);
    expect(
      await cards
        .locator(".rank-tag [title]")
        .evaluateAll((els) => els.map((v) => Number(v.getAttribute("title")))),
    ).toEqual(raw(100));
    expect(await cards.locator("h2").allTextContents()).toEqual(sources(suggestions(rows[100])));
    await act("preset");
    await jump(prev);
    await page.getByLabel("Hide empty reports").check();
    await act("next");
    await expect(page.locator("#evidence-second")).toHaveValue(String(next));
    await act("prev");
    await expect(page.locator("#evidence-second")).toHaveValue(String(prev));
    // Arrow shortcuts can skip empty reports. The playback clock includes every second.
    const tick = page.locator("#evidence-second");
    const clock = page.locator("#sequence-time");
    await page.locator("#report-speed").selectOption(".5");
    await page.locator("#report-seek").fill(String(skip * 1000 - 100));
    await act("play-reports");
    await expect(tick).toHaveValue(String(skip));
    await expect(page.locator(".evidence-title")).toContainText("abstained");
    await expect(cards).toHaveCount(0);
    await expect(tick).toHaveValue(String(next));
    await act("play-reports");
    await expect(clock).toContainText(new Date(next * 1000).toISOString().slice(11, 20));
    const paused = Number(await page.locator("#report-seek").inputValue()) / 1000;
    expect(Math.floor(paused)).toBe(next);
    await frames(".measured-card video", paused, visible(rows[next]).length);
    await act("snap");
    await frames(".measured-card video", next, visible(rows[next]).length);
    await page.locator("#report-direction").selectOption("-1");
    await act("play-reports");
    await expect(tick).toHaveValue(String(skip));
    await expect(cards).toHaveCount(0);
    await expect(tick).toHaveValue(String(prev));
    await act("play-reports");
    await expect(page.locator(".measured-card .overlay:not([hidden]) rect")).toHaveCount(
      visible(rows[prev]).length,
    );
    await page.locator("#report-direction").selectOption("1");
    await page.locator("#report-speed").selectOption("1");
    await jump(skip);
    await expect(page.locator(".evidence-title")).toContainText("abstained");
    await expect(cards).toHaveCount(0);
    await auditEvidence();
    await nav("review");
    await expect(page.locator(".tick.skipped[aria-current=true]")).toHaveAttribute(
      "data-index",
      String(skip),
    );
    await expect(page.getByText("0 reviewed · 269 seconds")).toBeVisible();
    await act("next");
    await expect(page.locator("#jump-to")).toHaveValue(String(next));
    await act("prev");
    await expect(page.locator("#jump-to")).toHaveValue(String(prev));
    await jump(skip);
    await act("show-every");
    await expect(page.locator(".branch")).toHaveCount(raw(skip).length);
    await expect(page.getByLabel("Hide empty reports")).not.toBeChecked();
    await expect(page.getByText("Engine abstained")).toBeVisible();
    await jump(search.seed.second);
    await expect(page.getByText("Reference · excluded")).toBeVisible();
    await jump(77);
    await act("preset");
    await page.getByLabel("Review note").fill("Local test");
    await act("unresolved");
    await expect(page.getByText("1 reviewed · 269 seconds")).toBeVisible();
    if (hasSecond) {
      await session.selectOption("026");
      await expect(ready).toHaveCount(7);
      await expect(stamp).toHaveText("+00:00:00.000");
      await expect(reference).toHaveCount(0);
      await expect(page.locator("[data-do=evidence]")).toBeDisabled();
      await expect(page.locator(".saved-outline, .marker-label")).toHaveCount(0);
      expect(await tiles()).toEqual(order);
      await seek(257000);
      await frames(".tile video", 257, 7);
      await seek(258499);
      await expect(ready).toHaveCount(2);
      await expect(page.locator(".tile[data-signal=gap]")).toHaveCount(5);
      await expect(marks).toHaveCount(0);
      await nav("review");
      await expect(page.getByText("Playback only", { exact: true })).toBeVisible();
      await session.selectOption("025");
      await expect(page.locator("#jump-to")).toHaveValue("77");
      await expect(page.getByLabel("Review note")).toHaveValue("Local test");
      await expect(floor).toHaveValue("0.1");
      await expect(page.getByText("1 reviewed · 269 seconds")).toBeVisible();
    }
    await act("log");
    const downloading = page.waitForEvent("download");
    await page.getByRole("button", { name: "Save review JSON" }).click();
    const file = await (await downloading).path();
    await page.keyboard.press("Escape");
    if ((await reference.locator("option").count()) === 2) {
      const original = await readFile(join(dir, "reference-4.json"), "utf8");
      await reference.selectOption("1");
      await expect(page.locator("#jump-to")).toHaveValue("77");
      await expect(page.locator("#saved-method option:checked")).toHaveText("reranked");
      await frames("#seed-screen video", 79, 1);
      await expect(page.getByText("0 reviewed · 269 seconds")).toBeVisible();
      await expect(floor).toHaveValue("");
      await act("log");
      await page.locator("dialog input[type=file]").setInputFiles(file);
      await page.getByRole("button", { name: "Restore", exact: true }).click();
      await expect(page.getByText(/belongs to a different search/)).toBeVisible();
      await page.keyboard.press("Escape");
      await act("unresolved");
      await page.locator("#saved-method").selectOption({ label: "cosine" });
      await expect(page.getByText("0 reviewed · 269 seconds")).toBeVisible();
      await reference.selectOption("0");
      await expect(floor).toHaveValue("0.1");
      await expect(page.getByLabel("Review note")).toHaveValue("Local test");
      expect(JSON.parse((await page.locator("#private-replay").textContent())!).alternate).toEqual(
        JSON.parse(original),
      );
      expect((await readFile(join(dir, "reference-4.json"), "utf8")) === original).toBe(true);
    }
    await act("undo");
    await expect(page.getByText("0 reviewed · 269 seconds")).toBeVisible();
    await jump(268);
    await expect(page.locator(".branch")).toHaveCount(last);
    await expect(page.locator(".report-heading")).toContainText("f8041");
    await act("multiview");
    await frames(".measured-card video", 268, last);
    if (checkDecodedFrames)
      await expect(cards.locator('video[data-presented-frame="8041"]')).toHaveCount(last);
    await expect(page.locator("[data-do=next]")).toBeDisabled();
    await act("wall");
    await frames(".tile video", 268, 7);
    for (const { camera, durationMs, frameCount } of archive.segments) {
      expect(durationMs).toBe(Math.round((frameCount * 1000) / 30));
      const tile = page.locator(`[data-tile="${camera}"]`);
      await seek(durationMs - 1);
      await expect(tile).toHaveAttribute("data-signal", "ready");
      await frames(`[data-tile="${camera}"] video`, (durationMs - 1) / 1000, 1);
      if (durationMs < 269800) {
        await seek(durationMs);
        await expect(tile).toContainText("Camera ended");
        expect(await tile.locator("video").getAttribute("src")).toBeNull();
      }
    }
    await seek(269799);
    await expect(ready).toHaveCount(1);
    await expect(marks).toHaveCount(0);
    await expect(page.locator("#wall-state")).toContainText("no report");
    await act("evidence");
    await expect(page.getByText("End of saved reports", { exact: true })).toBeVisible();
    await expect(cards).toHaveCount(0);
    await expect(page.locator("[data-do=review]")).toBeDisabled();
    await act("prev");
    await expect(tick).toHaveValue("268");
    await frames(".measured-card video", 268, last);
    await act("play-reports");
    await expect(page.getByText("End of saved reports", { exact: true })).toBeVisible();
    await expect(clock).toHaveText("+00:04:29.799");
    await expect(cards).toHaveCount(0);
    await nav("archive");
    await expect(page.locator("tbody tr")).toHaveCount(7);
    await expect(page.locator("tbody")).toContainText("+00:04:28.967 · 8069");
    await expect(page.locator('#session option[value="026"]')).toHaveJSProperty("disabled", !hasSecond);
    if (hasSecond) {
      await session.selectOption("026");
      await expect(page.locator("tbody tr")).toHaveCount(7);
      await expect(page.locator("tbody")).toContainText("+00:04:18.500 · 7755");
      await nav("playback");
      await expect(stamp).toHaveText("+00:04:18.499");
      await session.selectOption("025");
      await expect(stamp).toHaveText("+00:04:29.799");
      await nav("archive");
    }
    await page.getByLabel("Recording session").selectOption(":choose");
    await expect(page.getByRole("dialog")).toContainText("Open a recording folder");
    await page.keyboard.press("Escape");
    await nav("plan");
    await expect(page.locator("[data-door]")).toHaveCount(5);
    await expect(page.locator(".pair-grid>div")).toHaveCount(9);
    await expect(page.locator(".co-visible")).toContainText("511 of 1,610");
    await page.locator('[data-do=room][data-id="L2"]').click();
    expect(await tiles()).toEqual(["2", "3"]);
    await nav("plan");
    await act("all-rooms");
    expect(await tiles()).toEqual(order);
    const embedded = JSON.parse((await page.locator("#private-replay").textContent())!);
    expect(embedded.search).toEqual(search);
    expect((await readFile(join(dir, "search.json"), "utf8")) === native).toBe(true);
    expect(issues).toEqual([]);
  });

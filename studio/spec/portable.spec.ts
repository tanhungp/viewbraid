import { expect, test } from "@playwright/test";
import { pathToFileURL } from "node:url";
import { readFile } from "node:fs/promises";

test("standalone file loads four clips, reviews a branch and exports notes with networking offline", async ({
  page,
  context,
  browserName,
}) => {
  let stage = "initial";
  const requests: string[] = [],
    problems: string[] = [];
  page.on("pageerror", (err) => problems.push(err.message));
  page.on("console", (msg) => {
    if (msg.type() === "error") problems.push(stage + " " + msg.text());
  });
  page.on("request", (req) => {
    if (/^https?:/.test(req.url())) requests.push(req.url());
  });
  const local = pathToFileURL(process.env.VIEWBRAID_PORTABLE ?? "../ViewBraid-Studio.html").href;
  // WebKit offline emulation also blocks file: navigation. Refuse all HTTP from the outset.
  await context.route(/^https?:\/\//, (route) => route.abort());
  if (browserName === "chromium") await context.setOffline(true);
  await page.goto(local);
  await expect(page.locator('.tile[data-signal="ready"]')).toHaveCount(4);
  await expect(page.locator(".brand img")).toHaveAttribute("src", /^data:image\/svg/);
  await page.getByRole("button", { name: "Play", exact: true }).click();
  await expect
    .poll(() =>
      page
        .locator("video")
        .first()
        .evaluate((v: HTMLVideoElement) => v.currentTime),
    )
    .toBeGreaterThan(3.25);
  await page.getByRole("button", { name: "Pause", exact: true }).click();
  stage = "switch to review";
  await page.getByRole("navigation").getByRole("button", { name: "Review" }).click();
  // Playback may stop between reports. Choose a known comparison explicitly.
  await page.locator('.tick[data-index="10"]').click();
  await expect(page.locator(".branch")).toHaveCount(3);
  await expect(page.locator('.branch [data-signal="ready"]')).toHaveCount(3);
  await expect(page.getByRole("button", { name: "Keep", exact: true })).toBeEnabled();
  stage = "review";
  await page.getByLabel("Review note").fill("Inspect route separately");
  await page.getByRole("button", { name: "Unresolved", exact: true }).click();
  await page.getByRole("button", { name: "Review log" }).click();
  await expect(page.getByRole("dialog")).toContainText("Inspect route separately");
  stage = "download";
  const saved = page.waitForEvent("download");
  await page.getByRole("button", { name: "Save review JSON" }).click();
  const downloaded = await saved;
  expect(downloaded.suggestedFilename()).toBe("review.viewbraid.json");
  expect(await downloaded.failure()).toBeNull();
  expect(JSON.parse(await readFile(await downloaded.path(), "utf8")).decisions[0].note).toBe(
    "Inspect route separately",
  );
  stage = "navigate";
  await page.keyboard.press("Escape");
  await page.getByRole("navigation").getByRole("button", { name: "Floor plan" }).click();
  await expect(page.locator(".pin")).toHaveCount(4);
  await page.getByRole("button", { name: "Camera graph", exact: true }).click();
  await expect(page.locator(".net-camera")).toHaveCount(4);
  await page.locator(".net-camera[data-camera='1']").click();
  await page.locator(".net-camera[data-camera='4']").click();
  await expect(page.locator(".still img")).toHaveCount(2);
  await expect(page.locator(".still img").last()).toHaveJSProperty("naturalWidth", 768);
  await page.keyboard.press("Escape");
  await page.getByRole("navigation").getByRole("button", { name: "Archive" }).click();
  await expect(page.locator("tbody tr")).toHaveCount(6);
  expect(requests).toEqual([]);
  expect(problems).toEqual([]);
});

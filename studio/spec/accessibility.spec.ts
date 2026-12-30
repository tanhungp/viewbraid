import { test, expect } from "@playwright/test";
import { accessChecks } from "./access.js";

test("scan each synthetic workspace and the setup dialog for automated AA violations", async ({
  page,
}) => {
  await page.goto("/");
  const check = await accessChecks(page);
  const audit = async (name: string) => {
    expect.soft(await check(), name).toEqual([]);
  };
  for (const name of ["Playback", "Review", "Floor plan", "Archive"]) {
    await page.getByRole("navigation").getByRole("button", { name, exact: true }).click();
    if (name === "Playback") await expect(page.locator('.tile[data-signal="ready"]')).toHaveCount(4);
    if (name === "Review")
      await expect(page.getByRole("button", { name: "Keep", exact: true })).toBeEnabled();
    await audit(name);
    if (name === "Review") {
      await page.getByRole("button", { name: "Compare", exact: true }).click();
      await expect(page.locator(".compare-view[data-signal=ready]")).toHaveCount(2);
      await audit("Compare snippets");
      await page.keyboard.press("Escape");
    }
    if (name === "Floor plan") {
      await page.getByRole("button", { name: "Edit camera" }).click();
      await audit("Edit camera");
      await page.keyboard.press("Escape");
      await page.getByRole("button", { name: "Camera graph", exact: true }).click();
      await audit("Grouped camera graph");
      await page.locator(".net-camera").first().click();
      await page.locator(".net-camera").last().click();
      await expect(page.locator(".still img").first()).toHaveJSProperty("naturalWidth", 768);
      await audit("Pair synthetic regions");
      await page.keyboard.press("Escape");
    }
  }
});

test("keyboard control works outside dialogs and group controls restore focus", async ({ page }) => {
  await page.goto("/");
  const group = page.getByRole("button", { name: "All cameras", exact: true });
  await group.focus();
  await page.keyboard.press("Enter");
  await expect(page.getByRole("button", { name: "Show all" })).toBeFocused();
  await page.keyboard.press("Escape");
  await expect(group).toBeFocused();
  const jump = page.getByRole("button", { name: "Jump to UTC time" });
  await jump.focus();
  await page.keyboard.press("Enter");
  const input = page.locator("dialog input[name=time]");
  await input.focus();
  await page.keyboard.press("ArrowRight");
  await page.keyboard.press("Escape");
  await expect(jump).toBeFocused();
  await page.locator("#main").focus();
  await page.keyboard.press("ArrowRight");
  await expect(page.locator("#stamp")).toContainText("09:42:04");
  await page.keyboard.press("Shift+ArrowLeft");
  await expect(page.locator("#stamp")).toContainText("09:42:03.900");
  await page.getByRole("button", { name: "Snap to current report second" }).click();
  await expect(page.locator("#stamp")).toContainText("09:42:03.000");
  await page.locator("#main").focus();
  await page.keyboard.press("Space");
  await expect(page.getByRole("button", { name: "Pause", exact: true })).toBeVisible();
  await page.keyboard.press("Space");
  await expect(page.getByRole("button", { name: "Play", exact: true })).toBeVisible();
});

test("reflow workspace at narrow, tablet and desktop widths without losing a draft", async ({
  page,
}) => {
  await page.goto("/");
  for (const name of ["Playback", "Review", "Floor plan", "Archive"]) {
    await page.getByRole("navigation").getByRole("button", { name, exact: true }).click();
    if (name === "Review") await page.getByLabel("Review note").fill("Check gap");
    for (const width of [320, 360, 390, 480, 520, 630, 631, 768, 820, 981, 1024, 1280]) {
      await page.setViewportSize({ width, height: 780 });
      if (name === "Review") {
        await expect(page.locator(".tick")).toHaveCount(width <= 630 ? 8 : 24);
        await expect(page.getByLabel("Review note")).toHaveValue("Check gap");
      }
      const overflow = await page.evaluate(() => ({
        overflow: document.documentElement.scrollWidth - window.innerWidth,
        right: Array.from(
          document.querySelectorAll(
            "main > *, header nav, .report-ticks, .review-layout > *, .editor-layout > *, .archive-layout > *, .mosaic",
          ),
        )
          .filter((el) => el.getBoundingClientRect().right > window.innerWidth + 1)
          .map((el) => el.className),
      }));
      expect.soft(overflow, name + " " + width).toEqual({ overflow: 0, right: [] });
    }
  }
});

import { expect, test, type Page, type TestInfo } from "@playwright/test";

async function screenshot(page: Page, info: TestInfo, name: string) {
  if (process.env.VIEWBRAID_SHOTS && info.project.name === "chromium") {
    // Wait for all visible video elements, including unselected branches. A decoder
    // can have enough data for an initial frame while its requested seek is pending.
    await page.waitForFunction(() =>
      Array.from(document.querySelectorAll<HTMLVideoElement>("video[src]")).every(
        (v) =>
          !v.getClientRects().length ||
          (v.readyState >= 2 &&
            !v.seeking &&
            getComputedStyle(v).visibility === "visible" &&
            v.closest("[data-signal]")?.getAttribute("data-signal") === "ready"),
      ),
    );
    await page.evaluate(async () => {
      await document.fonts.ready;
      await new Promise<void>((done) =>
        requestAnimationFrame(() => requestAnimationFrame(() => done())),
      );
    });
    await expect(page.locator('[data-signal="pending"]:visible')).toHaveCount(0);
    const media = await page.locator("video[src]").elementHandles();
    await page.screenshot({
      path: `${process.env.VIEWBRAID_SHOTS === "1" ? "../.local/screens" : process.env.VIEWBRAID_SHOTS}/${name}.png`,
      fullPage: !(await page.locator("dialog[open]").count()),
      animations: "disabled",
    });
    for (const element of media) expect(await element.evaluate((v) => v.isConnected)).toBe(true);
    await expect(page.locator('[data-signal="pending"]:visible')).toHaveCount(0);
  }
}

test.beforeEach(async ({ page }) => {
  page.on("pageerror", (error) => {
    throw error;
  });
  await page.goto("/");
  await expect(page.getByRole("heading", { name: "Parcel depot" })).toBeVisible();
  await expect(page.locator('.tile[data-signal="ready"]')).toHaveCount(4);
});

test("playback user journey", async ({ page }, info) => {
  await screenshot(page, info, "playback");
  await page.getByRole("button", { name: "Play", exact: true }).click();
  await expect
    .poll(() =>
      page
        .locator("video")
        .first()
        .evaluate((v: HTMLVideoElement) => v.currentTime),
    )
    .toBeGreaterThan(3.5);
  await page.getByRole("button", { name: "Pause", exact: true }).click();
  const times = await page
    .locator("video")
    .evaluateAll((videos: HTMLVideoElement[]) =>
      videos.map((v, i) => v.currentTime + (i === 3 ? 2 : 0)),
    );
  expect(Math.max(...times) - Math.min(...times)).toBeLessThan(0.15);
});

test("compare reports and leave a manual decision", async ({ page }, info) => {
  await page.getByRole("button", { name: "Review branches" }).click();
  await expect(page.getByRole("button", { name: "Keep", exact: true })).toBeEnabled();
  await expect(page.locator(".branch")).toHaveCount(3);
  await screenshot(page, info, "review");
  await page.getByRole("button", { name: "Inspect rank 2, Dispatch" }).click();
  await expect(page.locator("#sample-screen")).toHaveAttribute("data-signal", "ready");
  await page.getByRole("button", { name: "Play snippet" }).click();
  await expect(page.getByText("Back to report")).toBeVisible();
  await expect(page.getByText("Play snippet")).toBeVisible();
  await page.getByLabel("Review note").fill("Yellow cart, different paint.");
  await page.getByRole("button", { name: "Reject", exact: true }).click();
  await expect(page.locator("#saved-ruling")).toBeFocused();
  await expect(page.getByText("1 reviewed · 24 seconds")).toBeVisible();
  await page.getByRole("button", { name: "Report 7, Unknown", exact: true }).click();
  await expect(page.getByText("No branches")).toBeVisible();
  await expect(page.getByRole("button", { name: "Keep", exact: true })).toHaveCount(0);
  await expect(page.locator("#seed-screen")).toHaveAttribute("data-signal", "ready");
  await expect(page.getByRole("status").filter({ hasText: "saved in this tab" })).not.toHaveClass(
    /show/,
  );
  await screenshot(page, info, "unknown");
});

test("inspect the map, drag a camera and add a cross-group edge", async ({ page }, info) => {
  await page.getByRole("button", { name: "Floor plan", exact: true }).click();
  await expect(page.locator(".pin")).toHaveCount(4);
  await screenshot(page, info, "plan");
  const pin = page.locator('[data-pin="1"]');
  const pos = await pin.boundingBox();
  await page.mouse.move(pos!.x + pos!.width / 2, pos!.y + pos!.height / 2);
  await page.mouse.down();
  await page.mouse.move(pos!.x + 100, pos!.y + 80, { steps: 5 });
  await page.mouse.up();
  const after = await pin.boundingBox();
  expect(after!.x - pos!.x).toBeGreaterThan(50);
  await page.getByLabel("Direction °", { exact: true }).fill("65");
  await page.getByLabel("Direction °", { exact: true }).press("Enter");
  await page.getByRole("button", { name: "Connect", exact: true }).click();
  await page.getByRole("combobox", { name: "To", exact: true }).selectOption("4");
  await page.getByLabel("Estimated travel time (seconds)").fill("3");
  await page.getByRole("button", { name: "Add link", exact: true }).last().click();
  await expect(page.locator(".link-row")).toHaveCount(4);
  await page.reload();
  await page.getByRole("button", { name: "Floor plan", exact: true }).click();
  await expect(page.locator(".link-row")).toHaveCount(4);
  await expect(page.getByLabel("Direction °", { exact: true })).toHaveValue("65");
  await expect(page.getByText("Cross-group")).toHaveCount(2);
  await screenshot(page, info, "edit");
});
test("archive navigation and real camera gaps", async ({ page }, info) => {
  await page.getByRole("button", { name: "Archive", exact: true }).click();
  await expect(page.locator("tbody tr")).toHaveCount(6);
  await screenshot(page, info, "archive");
  await page.getByLabel("Filter recordings by camera").selectOption("3");
  await expect(page.locator("tbody tr")).toHaveCount(2);
  await page.getByRole("button", { name: "Open Packing at 09:42:17" }).click();
  await page.getByRole("button", { name: "Back one second" }).click();
  await expect(page.locator('[data-tile="3"]')).toHaveAttribute("data-signal", "gap");
  await expect(page.locator('[data-tile="3"] video')).not.toHaveAttribute("src", /.+/);
  await expect(page.locator('.tile[data-signal="ready"]')).toHaveCount(3);
  await screenshot(page, info, "gap");
});

test("phone layout", async ({ page }, info) => {
  await page.setViewportSize({ width: 390, height: 844 });
  for (const [nav, name] of [
    ["Playback", "playback"],
    ["Review", "review"],
    ["Floor plan", "plan"],
    ["Archive", "archive"],
  ]) {
    await page.getByRole("navigation").getByRole("button", { name: nav, exact: true }).click();
    if (name === "review")
      await expect(page.getByRole("button", { name: "Keep", exact: true })).toBeEnabled();
    await screenshot(page, info, "mobile-" + name);
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
  }
});

test("filter candidates by score, K and camera group without changing the return", async ({ page }) => {
  await page.getByRole("button", { name: "Review branches" }).click();
  const branch = page.locator(".branch");
  await page.getByLabel("Maximum branches").selectOption("2");
  await expect(branch).toHaveCount(2);
  await page.getByLabel("Maximum branches").selectOption("3");
  const floor = page.getByLabel("Minimum rank score");
  await floor.fill("0.98");
  await floor.press("Enter");
  await expect(branch).toHaveCount(1);
  await floor.fill("1.01");
  await floor.press("Enter");
  await expect(branch).toHaveCount(0);
  await expect(page.getByText("Returned · rank 1 hidden")).toBeVisible();
  await page.getByRole("button", { name: "Clear filters" }).click();
  await page.getByRole("button", { name: "All cameras", exact: true }).click();
  await page.getByRole("button", { name: "Only Outbound" }).click();
  await expect(branch).toHaveCount(2);
  await expect(branch.first()).toHaveAccessibleName("Inspect rank 2, Dispatch");
  await expect(page.getByText("Returned · rank 1 hidden")).toBeVisible();
  await page.getByRole("navigation").getByRole("button", { name: "Playback" }).click();
  await expect(page.locator(".tile")).toHaveCount(2);
});

test("follow a measured alternative, return to prior notes and skip unchanged reports", async ({
  page,
}, info) => {
  await page.getByRole("button", { name: "Review branches" }).click();
  const note = page.getByLabel("Review note");
  await note.fill("Double check later");
  await page.getByRole("button", { name: "Explore as reference" }).click();
  await expect(page.getByText("Reference history")).toBeVisible();
  await expect(page.locator("#seed-screen")).toHaveAttribute("data-signal", "ready");
  await expect(page.getByRole("button", { name: "Keep", exact: true })).toBeEnabled();
  await screenshot(page, info, "history");
  await page.getByRole("button", { name: /Return to Receiving/ }).click();
  await expect(note).toHaveValue("Double check later");
  await page.getByRole("button", { name: "Next change" }).click();
  await expect(page.locator(".tick[aria-current=true]")).toHaveAttribute("data-index", "14");
  await expect(page.getByText("0 reviewed · 24 seconds")).toBeVisible();
});

test("save and restore a decision, prevent mismatched logs and undo", async ({ page }) => {
  await page.getByRole("button", { name: "Review branches" }).click();
  const note = page.getByLabel("Review note");
  await note.fill("Color alone is ambiguous");
  await page.getByRole("button", { name: "Keep", exact: true }).click();
  await page.getByRole("button", { name: "Review log" }).click();
  const output = page.waitForEvent("download");
  await page.getByRole("button", { name: "Save review JSON" }).click();
  const download = await output;
  const file = await download.path();
  await page.keyboard.press("Escape");
  await page.getByRole("button", { name: "Undo", exact: true }).click();
  await expect(page.getByText("0 reviewed · 24 seconds")).toBeVisible();
  await page.getByRole("button", { name: "Review log" }).click();
  const dlg = page.getByRole("dialog");
  await dlg.locator("input[type=file]").setInputFiles(file);
  await dlg.getByRole("button", { name: "Restore", exact: true }).click();
  await expect(note).toHaveValue("Color alone is ambiguous");
  await page.getByRole("button", { name: "Explore as reference" }).click();
  await page.getByRole("button", { name: "Review log" }).click();
  await dlg.locator("input[type=file]").setInputFiles(file);
  await dlg.getByRole("button", { name: "Restore", exact: true }).click();
  await expect(dlg.getByRole("alert")).toContainText("different search");
});

test("seek across a real file boundary and propagate withheld state into the graph", async ({
  page,
}) => {
  const time = page.getByRole("button", { name: "Jump to UTC time" });
  async function seek(t: string) {
    await time.click();
    await page.locator("dialog input[name=time]").fill(t);
    await page.getByRole("button", { name: "Go to time" }).click();
  }
  await seek("09:42:10.800");
  const lane = page.locator('[data-tile="2"] video');
  await expect(lane).toHaveAttribute("src", /_11000ms.mp4/);
  await page.getByRole("button", { name: "Play", exact: true }).click();
  await expect(lane).toHaveAttribute("src", /_13000ms.mp4/);
  await expect(page.locator('[data-tile="2"]')).toHaveAttribute("data-signal", "ready");
  await page.getByRole("button", { name: "Pause", exact: true }).click();
  await seek("09:42:16.000");
  await expect(page.getByText("Withheld · #1")).toBeVisible();
  await page.getByRole("button", { name: "Review branches" }).click();
  await expect(page.locator(".tick[aria-current=true]")).toHaveAttribute("data-index", "16");
  await expect(page.getByText("Engine abstained")).toBeVisible();
});

test("build a plan, edit groups, fit a PNG, round trip JSON and undo", async ({ page }) => {
  const button = (name: string) => page.getByRole("button", { name, exact: true });
  const dlg = page.getByRole("dialog");
  const confirm = async (name: string) => dlg.getByRole("button", { name, exact: true }).click();
  const apply = () => confirm("Apply");
  await button("Floor plan").click();
  await button("Plan & import").click();
  await confirm("Blank plan");
  await expect(page.locator(".pin")).toHaveCount(0);
  await button("Add room").click();
  await dlg.getByLabel("Room name").fill("Test hall");
  await confirm("Add room");
  await expect(page.locator("[data-room]")).toContainText("Test hall");
  await button("Groups").click();
  await dlg.getByLabel("New group").fill("Processing");
  await confirm("Save groups");
  await button("Edit camera").click();
  await dlg.getByLabel("Group").selectOption({ label: "Processing" });
  await dlg.getByLabel("Camera name").fill("Inbound bay");
  await dlg.getByLabel("X position").fill("280");
  await dlg.getByLabel("Y position").fill("370");
  await confirm("Save camera");
  await expect(page.locator('[data-pin="1"]')).toHaveAttribute("transform", "translate(280 370)");
  await button("Add camera").click();
  await dlg.getByLabel("Camera ID").fill("1");
  await confirm("Add camera");
  await expect(dlg.getByRole("alert")).toContainText("unique");
  await dlg.getByLabel("Camera ID").fill("A1");
  await dlg.getByLabel("Camera name").fill("Example");
  await confirm("Add camera");
  await expect(page.locator(".pin")).toHaveCount(2);
  await button("Connect").click();
  await confirm("Add link");
  await expect(page.getByText("Cross-group")).toBeVisible();
  const png = await page.evaluate(() => {
    const c = document.createElement("canvas");
    c.width = 240;
    c.height = 120;
    const context = c.getContext("2d")!;
    context.strokeRect(10, 10, 100, 90);
    return c.toDataURL("image/png").split(",")[1];
  });
  await button("Plan & import").click();
  await dlg.getByLabel("Site name").fill("Test lab");
  await dlg
    .locator('[name="file"]')
    .setInputFiles({ name: "test.png", mimeType: "image/png", buffer: Buffer.from(png, "base64") });
  await apply();
  await expect(page.locator("svg.map image")).toHaveAttribute("href", /^data:image\/jpeg;base64,/);
  const downloaded = page.waitForEvent("download");
  await button("Export plan").click();
  const download = await downloaded;
  const buffer = await (await import("node:fs/promises")).readFile(await download.path());
  const data = JSON.parse(buffer.toString());
  expect(data.cameras[0].group).toBe("g2");
  expect(data.links).toEqual([{ from: "A1", to: "1", seconds: null, coverage: "unknown" }]);
  await button("Plan & import").click();
  await confirm("Restore demo");
  await expect(page.locator(".pin")).toHaveCount(4);
  await button("Plan & import").click();
  await dlg
    .locator('[name="file"]')
    .setInputFiles({ name: download.suggestedFilename(), mimeType: "application/json", buffer });
  await apply();
  await expect(page.getByText("Test lab", { exact: true })).toBeVisible();
  await expect(page.locator(".pin")).toHaveCount(2);
  await expect(page.locator("svg.map image")).toHaveCount(1);
  await button("Undo").click();
  await expect(page.locator(".pin")).toHaveCount(4);
  await expect(page.locator("svg.map image")).toHaveCount(0);
  await button("Playback").click();
  await expect(page.locator(".tile")).toHaveCount(4);
});

test("inspect recorded box samples separately from a ranked search", async ({ page }, info) => {
  const boxes = page.getByLabel("Recorded boxes");
  await boxes.check();
  await expect(page.locator(".tile .overlay:not([hidden]) rect")).toHaveCount(4);
  await expect(page.getByText("1 box", { exact: true })).toHaveCount(4);
  await screenshot(page, info, "measurements");
  await page.getByRole("button", { name: "Jump to UTC time" }).click();
  await page.locator("dialog input[name=time]").fill("09:42:07.000");
  await page.getByRole("button", { name: "Go to time" }).click();
  await expect(page.getByText("0 boxes", { exact: true })).toHaveCount(4);
  await expect(page.locator(".tile .overlay:not([hidden]) rect")).toHaveCount(0);
  await boxes.uncheck();
  await page.getByRole("button", { name: "Review branches" }).click();
  await expect(page.getByText("No branches", { exact: true })).toBeVisible();
});

test("compare two snippets at a shared offset while keeping both source times", async ({
  page,
}, info) => {
  await page.getByRole("button", { name: "Review branches" }).click();
  const compare = page.getByRole("button", { name: "Compare", exact: true });
  await compare.click();
  const dlg = page.getByRole("dialog", { name: "Compare snippets" });
  await expect(dlg.locator(".compare-view[data-signal=ready]")).toHaveCount(2);
  await expect(dlg.locator(".overlay:not([hidden]) rect")).toHaveCount(2);
  await expect(dlg.locator("#pair-clock-0")).toHaveText("09:42:03.000");
  await expect(dlg.locator("#pair-clock-1")).toHaveText("09:42:10.000");
  await screenshot(page, info, "compare");
  const time = dlg.getByRole("slider");
  await time.focus();
  await time.press("End");
  await expect(dlg.locator("#pair-clock-0")).toHaveText("09:42:05.000");
  await expect(dlg.locator("#pair-clock-1")).toHaveText("09:42:12.000");
  await expect(dlg.locator(".overlay:not([hidden]) rect")).toHaveCount(0);
  await expect(dlg.locator(".compare-view[data-signal=ready]")).toHaveCount(2);
  await dlg.getByRole("button", { name: "Show boxes" }).click();
  await expect(dlg.locator(".overlay:not([hidden]) rect")).toHaveCount(2);
  await dlg.getByRole("button", { name: "Play both" }).click();
  await expect.poll(() => time.inputValue().then(Number)).toBeGreaterThan(-1600);
  await dlg.getByRole("button", { name: "Pause both" }).click();
  await expect(dlg.locator(".compare-view[data-signal=ready]")).toHaveCount(2);
  const decoded = await dlg
    .locator("video")
    .evaluateAll((vs: HTMLVideoElement[]) => vs.map((v) => v.currentTime));
  expect(Math.abs(decoded[1] - decoded[0] - 7)).toBeLessThan(0.03);
  await page.keyboard.press("Escape");
  await expect(dlg).toBeHidden();
  await expect(page.locator("dialog video[src]")).toHaveCount(0);
  await expect(page.getByText("0 reviewed · 24 seconds")).toBeVisible();
  await page.setViewportSize({ width: 390, height: 844 });
  await expect(page.locator(".tick")).toHaveCount(8);
  await compare.click();
  await expect(dlg.locator(".overlay:not([hidden]) rect")).toHaveCount(2);
  await screenshot(page, info, "mobile-compare");
  expect(await dlg.evaluate((el) => el.scrollWidth <= el.clientWidth)).toBeTruthy();
});

test("aim and resize the camera cone, undo, and keep display settings while selecting", async ({
  page,
}) => {
  await page.getByRole("button", { name: "Floor plan", exact: true }).click();
  const map = (await page.locator("#canvas svg.map").boundingBox())!;
  async function drag(handle: string, x: number, y: number) {
    const pos = (await page.locator(`[data-handle="${handle}"]`).first().boundingBox())!;
    await page.mouse.move(pos.x + pos.width / 2, pos.y + pos.height / 2);
    await page.mouse.down();
    await page.mouse.move(map.x + (x * map.width) / 1000, map.y + (y * map.height) / 640, { steps: 6 });
    await page.mouse.up();
  }
  await drag("direction", 330, 128);
  const direction = Number(await page.getByLabel("Direction °", { exact: true }).inputValue());
  expect([359, 0, 1]).toContain(direction);
  const range = Number(await page.getByLabel("Reach", { exact: true }).inputValue());
  expect(Math.abs(range - 200)).toBeLessThanOrEqual(2);
  await drag("angle", 286, 38);
  expect(
    Math.abs(Number(await page.getByLabel("Field °", { exact: true }).inputValue()) - 60),
  ).toBeLessThan(4);
  await page.getByRole("button", { name: "Undo", exact: true }).click();
  await expect(page.getByLabel("Field °", { exact: true })).toHaveValue("68");
  await page.getByLabel("Fields of view").uncheck();
  await page.getByLabel("Camera to edit").selectOption("3");
  await expect(page.locator("[data-handle]")).toHaveCount(0);
  await page.getByLabel("Fields of view").check();
  await expect(page.locator('[data-handle][data-id="3"]')).toHaveCount(3);
});

test("standalone graph edits a paired scene without a floor plan, round trips and keeps direction-specific times", async ({
  page,
}, info) => {
  const button = (name: string) => page.getByRole("button", { name, exact: true }).first();
  const dlg = page.getByRole("dialog");
  const submit = async (name: string) => dlg.getByRole("button", { name, exact: true }).click();
  const node = (key: string) => page.locator(`.net-camera[data-camera="${key}"]`);
  const rel = dlg.getByLabel("View relationship");
  const time = dlg.getByLabel("Estimated travel time (seconds)");
  const graph = page.locator("#network");
  await button("Review branches").click();
  const scores = () =>
    page.locator(".branch .score").evaluateAll((els) => els.map((s) => s.getAttribute("title")));
  const initial = await scores();
  await button("Floor plan").click();
  await button("Plan & import").click();
  await submit("Blank plan");
  await button("Camera graph").click();
  await expect(node("4")).toBeVisible();
  await expect(graph.locator("[data-edge]")).toHaveCount(0);
  await node("1").focus();
  await page.keyboard.press("Enter");
  await expect(page.locator("#net-guide")).toContainText("destination");
  await page.keyboard.press("Escape");
  await expect(node("1")).toHaveAttribute("aria-pressed", "false");
  await node("1").click();
  await node("4").click();
  await expect(rel).toHaveValue("unknown");
  await expect(time).toHaveValue("");
  await time.fill("0");
  await expect(rel).toHaveValue("unknown");
  await rel.selectOption("overlap");
  await expect(dlg.locator(".still img").first()).toHaveJSProperty("naturalWidth", 768);
  const rect = await dlg.locator('[data-scene="from"]').boundingBox();
  await page.mouse.move(rect!.x + 28, rect!.y + 30);
  await page.mouse.down();
  await page.mouse.move(rect!.x + 122, rect!.y + 109, { steps: 5 });
  await page.mouse.up();
  await expect(dlg.locator(".still rect:not([hidden])")).toHaveCount(1);
  await submit("Add link");
  await expect(dlg.getByRole("alert")).toContainText("both frames");
  for (const [label, value] of Object.entries({ X: 23, Y: 31, Width: 123, Height: 57 })) {
    await dlg.getByLabel("To " + label, { exact: true }).fill(String(value));
  }
  await expect(dlg.locator(".still rect:not([hidden])")).toHaveCount(2);
  await submit("Add link");
  await expect(page.locator(".net-edge")).toHaveCount(1);
  await node("4").click();
  await node("1").click();
  await expect(time).toHaveValue("");
  await expect(rel).toHaveValue("overlap");
  await expect(dlg.getByLabel("From Width")).toHaveValue("123");
  await time.fill("2.5");
  await submit("Add link");
  await expect(graph.locator("[data-edge]")).toHaveCount(2);
  const save = page.waitForEvent("download");
  await button("Export plan").click();
  const output = await save;
  const buffer = await (await import("node:fs/promises")).readFile(await output.path());
  const exported = JSON.parse(buffer.toString());
  expect(exported.links.map((l: { seconds: number }) => l.seconds)).toEqual([0, 2.5]);
  expect(exported.links[0].regions.to).toEqual([23, 31, 123, 57]);
  expect(exported.links[1].regions.to).toEqual(exported.links[0].regions.from);
  expect(exported.cameras.every((c: { placed: boolean }) => !c.placed)).toBe(true);
  expect(buffer.toString()).not.toContain("data:image");
  await button("Undo").click();
  await expect(page.locator(".net-edge")).toHaveCount(1);
  await button("Plan & import").click();
  await dlg
    .locator("input[type=file]")
    .setInputFiles({ name: output.suggestedFilename(), mimeType: "application/json", buffer });
  await submit("Apply");
  await expect(page.locator(".net-edge")).toHaveCount(2);
  await page.reload();
  await button("Floor plan").click();
  await button("Camera graph").click();
  await expect(page.locator(".net-edge")).toHaveCount(2);
  await page.locator(".net-edge").last().click();
  await expect(time).toHaveValue("2.5");
  await expect(dlg.locator(".still rect:not([hidden])")).toHaveCount(2);
  await rel.selectOption("gap");
  await time.fill("");
  await submit("Save link");
  await expect(page.locator(".net-edge .badge")).toHaveText(["Gap", "Gap"]);
  await expect(page.locator(".net-edge").last()).toContainText("Time unknown");
  await expect(page.locator(".net-edge").first()).toContainText("0 s estimate");
  await page.setViewportSize({ width: 390, height: 820 });
  await expect(page.locator("#net-guide")).toBeVisible();
  await expect(page.locator(".net-edge")).toHaveCount(2);
  expect(await page.evaluate(() => document.body.scrollWidth <= innerWidth)).toBe(true);
  await node("4").click();
  await node("1").click();
  expect(await dlg.evaluate((el) => el.scrollWidth <= el.clientWidth)).toBe(true);
  await submit("Remove link");
  await expect(page.locator(".net-edge")).toHaveCount(1);
  await button("Review").click();
  expect(await scores()).toEqual(initial);
  await screenshot(page, info, "graph-no-rerank");
  // Reuse a single-arrow plan in the empty editor, where synthetic stills
  // are unavailable. Adding its reverse must retain both saved regions.
  await button("Archive").click();
  await button("Close session").click();
  await submit("Close session");
  await button("Floor plan").click();
  await button("Plan & import").click();
  await dlg.locator("input[type=file]").setInputFiles({
    name: "one-way.json",
    mimeType: "application/json",
    buffer: Buffer.from(JSON.stringify({ ...exported, links: exported.links.slice(0, 1) })),
  });
  await submit("Apply");
  await button("Camera graph").click();
  await node("4").click();
  await node("1").click();
  await expect(dlg).toContainText("Saved synthetic regions are retained");
  await expect(dlg.locator(".still")).toHaveCount(0);
  await time.fill("2.5");
  await submit("Add link");
  const after = page.waitForEvent("download");
  await button("Export plan").click();
  const reread = await (await import("node:fs/promises")).readFile(await (await after).path());
  expect(JSON.parse(reread.toString()).links).toEqual(exported.links);
});

test("only premeasured cart frames offer pointer and keyboard reference shortcuts", async ({ page }) => {
  const boxes = page.locator(".cart-shortcut rect");
  const dispatch = page.locator('[data-tile="3"] .cart-shortcut rect');
  await expect(boxes).toHaveCount(3);
  await expect(dispatch).toHaveAccessibleName("Review cart from C3 at 3 s");
  await dispatch.hover();
  await dispatch.click();
  await expect(page.getByText("Reference history")).toBeVisible();
  await expect(page.locator("#seed-screen")).toHaveAttribute("data-signal", "ready");
  await expect(page.getByText("0 reviewed · 24 seconds")).toBeVisible();
  // The header now follows the report. Use the seed shortcut to return to the original frame.
  await page.getByRole("button", { name: "View reference in playback" }).click();
  await expect(page.locator("#stamp")).toHaveText("09:42:03.000");
  await expect(dispatch).toHaveCount(0);
  await expect(boxes).toHaveCount(3);
  await page.locator("#seek").fill("3001");
  await expect(boxes).toHaveCount(0);
  await page.locator("#seek").fill("7000");
  await expect(boxes).toHaveCount(0);
  await page.locator("#seek").fill("10000");
  await expect(boxes).toHaveCount(4);
  await expect(dispatch).toBeVisible();
  await dispatch.press("Enter");
  await expect(page.locator("#seed-screen")).toHaveAttribute("data-signal", "ready");
  await expect(page.getByText("0 reviewed · 24 seconds")).toBeVisible();
});

test("the report strip stays in place as the two review frames load", async ({ page }) => {
  await page.getByRole("button", { name: "Review branches" }).click();
  const floor = page.getByLabel("Minimum rank score");
  await floor.fill("0.98");
  await floor.press("Enter");
  await page.getByLabel("Hide empty reports").check();
  const nextTick = '.tick[data-index="6"]';
  // Read during the same task as navigation, before the video decoder can report readiness.
  const pendingTop = await page.locator('.tick[data-index="5"]').evaluate((button, selector) => {
    (button as HTMLButtonElement).click();
    return document.querySelector<HTMLElement>(selector)!.offsetTop;
  }, nextTick);
  await expect(page.getByRole("button", { name: "Keep", exact: true })).toBeEnabled();
  expect(await page.locator(nextTick).evaluate((tick) => (tick as HTMLElement).offsetTop)).toBe(
    pendingTop,
  );
});

test("filter arrows skip empty reports while preserving direct access, focus and the original ranking", async ({
  page,
}, info) => {
  const button = (name: string) => page.getByRole("button", { name, exact: true });
  await button("Review branches").click();
  const floor = page.getByLabel("Minimum rank score");
  await expect(floor).toHaveAccessibleDescription(/Display only/);
  const setFloor = async (v: string) => {
    await floor.fill(v);
    await floor.press("Enter");
  };
  await setFloor("0.98");
  await expect(page.locator(".filter-count")).toContainText("3 hidden");
  await page.getByLabel("Hide empty reports").check();
  await page.locator('.tick[data-index="5"]').click();
  const next = button("Next report");
  await next.focus();
  await next.press("Enter");
  await expect(next).toBeFocused();
  await expect(page.locator(".tick[aria-current=true]")).toHaveAttribute("data-index", "8");
  await button("Previous report").click();
  await expect(page.locator(".tick[aria-current=true]")).toHaveAttribute("data-index", "5");
  await page.locator('.tick[data-index="6"]').click();
  await expect(page.locator(".tick[aria-current=true].skipped")).toBeFocused();
  await expect(page.getByText("Engine abstained")).toBeVisible();
  await expect(page.getByText("No visible branches")).toBeVisible();
  await page.locator('.tick[data-index="7"]').click();
  await expect(page.getByText("No branches")).toBeVisible();
  await page.locator('.tick[data-index="10"]').click();
  await setFloor("1.1");
  await expect(next).toBeDisabled();
  await expect(button("Previous report")).toBeDisabled();
  await expect(page.locator(".tick")).toHaveCount(24);
  await expect(page.getByText("24 skipped by arrows")).toBeVisible();
  await screenshot(page, info, "filtered");
  await button("Show all branches").click();
  await expect(page.locator(".branch")).toHaveCount(4);
  await expect(page.locator(".branch").first()).toHaveAttribute("data-rank", "1");
  await expect(page.getByLabel("Hide empty reports")).not.toBeChecked();
  await expect(page.getByText("0 reviewed · 24 seconds")).toBeVisible();
});
test("header moves between the selected report and fixed wall without stale boxes", async ({ page }) => {
  const nav = (name: string) =>
    page.getByRole("navigation").getByRole("button", { name, exact: true }).click();
  const order = () =>
    page.locator("[data-tile]").evaluateAll((els) => els.map((el) => el.getAttribute("data-tile")));
  const initial = await order();
  await nav("Review");
  await page.locator('.tick[data-index="12"]').click();
  await nav("Playback");
  await expect(page.locator("#stamp")).toHaveText("09:42:12.000");
  expect(await order()).toEqual(initial);
  const tile = page.locator('[data-tile="2"]');
  await expect(tile.locator(".overlay:not([hidden]) rect")).toBeVisible();
  await expect
    .poll(() => tile.locator("video").evaluate((v: HTMLVideoElement) => v.currentTime))
    .toBeCloseTo(1, 3);
  await page.locator("#main").press("Shift+ArrowLeft");
  await expect(page.locator("#stamp")).toHaveText("09:42:11.900");
  await expect(page.locator(".tile .overlay:not([hidden]) rect")).toHaveCount(0);
  await nav("Review");
  await expect(page.locator(".tick[aria-current=true]")).toHaveAttribute("data-index", "11");
  await page.locator('[data-do="multiview"]').click();
  await expect(page.locator("#stamp")).toHaveText("09:42:11.000");
  expect(await order()).toEqual(initial);
});
test("correct invalid room geometry on retry and reject a broken background without replacing the plan", async ({
  page,
}) => {
  const button = (name: string) => page.getByRole("button", { name, exact: true });
  const dlg = page.getByRole("dialog");
  await button("Floor plan").click();
  const count = await page.locator("[data-room]").count();
  await button("Add room").click();
  await dlg.getByLabel("Left").fill("940");
  await dlg.getByRole("button", { name: "Add room" }).click();
  await expect(dlg.getByRole("alert")).toContainText("room width");
  await dlg.getByLabel("Left").fill("40");
  await dlg.getByRole("button", { name: "Add room" }).click();
  await expect(dlg).toBeHidden();
  await expect(page.locator("[data-room]")).toHaveCount(count + 1);
  const heading = page.locator("#heading");
  const saved = await heading.inputValue();
  await heading.fill("410");
  await heading.press("Tab");
  await expect(heading).toHaveValue(saved);
  const plan = await page.evaluate(() => JSON.parse(localStorage.getItem("viewbraid:depot:plan:v1")!));
  await button("Plan & import").click();
  await dlg.locator("input[type=file]").setInputFiles({
    name: "broken.json",
    mimeType: "application/json",
    buffer: Buffer.from(JSON.stringify({ ...plan, image: "data:image/png;base64,QUJD" })),
  });
  await dlg.getByRole("button", { name: "Apply" }).click();
  await expect(dlg.getByRole("alert")).toContainText("decode");
  await page.keyboard.press("Escape");
  await expect(page.locator("svg.map image")).toHaveCount(0);
  await expect(page.locator("[data-room]")).toHaveCount(count + 1);
});

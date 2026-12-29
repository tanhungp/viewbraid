/** Browser-only distribution. These tests need local files and no server. */
import { defineConfig } from "@playwright/test";

export default defineConfig({
  testDir: "spec",
  testMatch: ["portable.spec.ts", "viewer.spec.ts"],
  workers: 1,
  timeout: 30000,
  use: {
    viewport: { width: 1440, height: 900 },
    locale: "en-GB",
    timezoneId: "Asia/Singapore",
  },
  projects: [
    { name: "chromium", use: { browserName: "chromium" } },
    { name: "webkit", use: { browserName: "webkit" } },
  ],
});

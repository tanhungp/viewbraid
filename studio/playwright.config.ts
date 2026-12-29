import { defineConfig } from "@playwright/test";
import standalone from "./standalone.config.js";

const portable = !!process.env.VIEWBRAID_PORTABLE;
const replay = !!process.env.VIEWBRAID_REPLAY;
if (portable && replay) throw new Error("Choose either a generated demo or a local replay");
const baseURL = "http://127.0.0.1:18765";
const server = {
  command: "cd .. && uv run --frozen --with imageio-ffmpeg==0.8.2 python -m studio --port 18765",
  url: baseURL,
  reuseExistingServer: false,
  timeout: 120000,
};
export default defineConfig({
  ...standalone,
  testMatch: replay ? "replay.spec.ts" : portable ? standalone.testMatch : "*.spec.ts",
  testIgnore:
    portable || replay ? [] : ["**/portable.spec.ts", "**/viewer.spec.ts", "**/replay.spec.ts"],
  use: { ...standalone.use, baseURL },
  webServer: portable || replay ? undefined : server,
});

/** Input boundary shared by the archive, plan and search adapters. */
export function check(value: unknown, message: string): asserts value {
  if (!value) throw new Error(message);
}

export function record(v: unknown, name: string): Record<string, unknown> {
  check(v !== null && typeof v === "object" && !Array.isArray(v), `Expected ${name} object`);
  return v as Record<string, unknown>;
}
export function list(v: unknown, name: string, max: number): unknown[] {
  check(Array.isArray(v) && v.length <= max, `Expected at most ${max} ${name}`);
  return v;
}
export function num(v: unknown, name: string, min = -Infinity, max = Infinity): number {
  check(typeof v === "number" && Number.isFinite(v) && v >= min && v <= max, `Invalid ${name}`);
  return v;
}
export function int(v: unknown, name: string, min = 0, max = Number.MAX_SAFE_INTEGER): number {
  check(Number.isSafeInteger(v), `Expected an integer for ${name}`);
  return num(v, name, min, max);
}
export function id(v: unknown): string {
  if (typeof v === "number") v = String(int(v, "ID"));
  check(
    typeof v === "string" && /^[a-zA-Z0-9][a-zA-Z0-9_-]{0,47}$/.test(v),
    "IDs accept letters, digits, underscores and hyphens (1–48)",
  );
  return v;
}
export function label(v: unknown, max = 60): string {
  check(
    typeof v === "string" && v.trim().length > 0 && v.length <= max && !/[\u0000-\u001f]/.test(v),
    `Enter a name of 1–${max} characters`,
  );
  return v.trim();
}
export async function readJson(file: File, limit = 16 * 1024 * 1024): Promise<unknown> {
  check(file.size <= limit, `JSON is larger than ${limit / 1024 / 1024} MiB`);
  try {
    return JSON.parse(await file.text());
  } catch {
    throw new Error("Cannot read this JSON file");
  }
}
export function clamp(n: number, min: number, max: number) {
  return Math.min(max, Math.max(min, n));
}
export function utc(v: unknown): number {
  check(
    typeof v === "string" && /^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d{3})?Z$/.test(v),
    "Use a UTC timestamp ending in Z",
  );
  const ts = Date.parse(v);
  check(
    Number.isFinite(ts) &&
      new Date(ts).toISOString() === (v.includes(".") ? v : v.slice(0, -1) + ".000Z"),
    "Invalid calendar date or time",
  );
  return ts;
}
export function clock(ms: number, msPart = false) {
  return new Date(Math.floor(ms)).toISOString().slice(11, msPart ? 23 : 19);
}
export function day(ms: number) {
  return new Date(ms).toISOString().slice(0, 10);
}
export function dateLabel(ms: number) {
  return new Intl.DateTimeFormat("en-GB", {
    day: "numeric",
    month: "short",
    year: "numeric",
    timeZone: "UTC",
  }).format(ms);
}
export function duration(ms: number) {
  if (ms < 60000) return `${Number((ms / 1000).toFixed(3))} s`;
  const seconds = Math.floor(ms / 1000);
  return `${seconds >= 3600 ? Math.floor(seconds / 3600) + "h " : ""}${Math.floor(seconds / 60) % 60}m ${seconds % 60}s`;
}

/** Shared by measurement and ranked-result sidecars. */
export function resolution(value: unknown) {
  const pair = list(value, "resolution", 2);
  check(pair.length === 2, "Expected [width, height] in pixels");
  return { width: int(pair[0], "width", 1, 16384), height: int(pair[1], "height", 1, 16384) };
}

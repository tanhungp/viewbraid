import assert from "node:assert/strict";
import { readFileSync, existsSync } from "node:fs";
import test from "node:test";
import { manifest, parseMeasurements } from "../dist/archive.js";
import { parseSearch } from "../dist/search.js";

test("the archive, measurement and search examples in FORMAT.md work together", () => {
  const path = ["../FORMAT.md", "../../FORMAT.md"]
    .map((name) => new URL(name, import.meta.url))
    .find((url) => existsSync(url));
  assert.ok(path, "Expected FORMAT.md in the checkout or extracted kit");
  const examples = [...readFileSync(path, "utf8").matchAll(/```json\n([\s\S]*?)\n```/g)].map((m) =>
    JSON.parse(m[1]),
  );
  assert.equal(examples.length, 3);
  const [index, samples, result] = examples;
  const archive = manifest(index, (name) => name, parseSearch(result));
  const boxes = parseMeasurements(samples, archive);
  assert.equal(archive.to, 2000);
  assert.deepEqual(boxes.samples.get("A/0")[0], archive.queries[0].seed.box);
  assert.deepEqual(boxes.samples.get("A/1"), []);
  assert.equal(archive.queries[0].reports[1].state, "unknown");
});

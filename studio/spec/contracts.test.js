import test from "node:test";
import { parseReference } from "../dist/reference.js";
import assert from "node:assert/strict";
import {
  newAnalysis,
  readSamples,
  rankSamples,
  measurementState,
  change,
  detector,
} from "../dist/analysis.js";
import {
  openFolder,
  parsePartition,
  parseMeasurements,
  index,
  manifest,
  gaps,
  findSegment,
  exportIndex,
  excerptRange,
  searchOnly,
} from "../dist/archive.js";
import {
  navigation,
  hiddenCounts,
  parseSearch,
  queryKey,
  branches,
  validateRuling,
  nextChange,
} from "../dist/search.js";
import { doors, rooms, groupRooms, roomRelation } from "../dist/rooms.js";
import { blank, configureLink } from "../dist/plan.js";
import { utc } from "../dist/data.js";
import { frameTime, nearestReport, reportFrame, reportSecond, sameInstant } from "../dist/clock.js";
import { depot, parsePlan, withCameras, cone, adjustCone } from "../dist/plan.js";

const at = "2026-05-14T09:42:00.000Z";
const ms = utc(at);
const clip = { camera: "1", path: "door.mp4", startUtc: at, durationMs: 1600 };
const doc = { version: 1, recording: "025", originUtc: at, segments: [clip] };
const resolve = (path) => "file:" + path;

test("UTC validation, subsecond resolution, midnight spans and units", () => {
  const part = parsePartition("2026/05/14/c-2/20260514T235959.980Z_75ms.mp4");
  assert.equal(part.end, utc("2026-05-15T00:00:00.055Z"));
  assert.equal(parsePartition("2026/05/14/1/20260514T094200Z_2s.webm").end, ms + 2000);
  for (const time of [
    "2026-02-30T09:42:00.000Z",
    "2026-05-14T24:00:00Z",
    at.slice(0, -1),
    at.replace("Z", "+08:00"),
  ])
    assert.throws(() => utc(time));
  for (const bad of [
    "2026/05/13/1/20260514T094200Z_1s.mp4",
    "2026/05/14/1/20260514T094200Z_0ms.mp4",
    "2026/05/14/1/20260514T094200_45.mp4",
  ])
    assert.throws(() => parsePartition(bad));
});
test("half-open segments, boundaries and independent gaps", () => {
  const one = { camera: "1", path: "a.mp4", media: "a", start: 0, end: 10 };
  const two = { ...one, start: 10, end: 19, path: "b.mp4" };
  const a = index([two, one, { ...one, camera: "2", path: "c.mp4" }], "demo", 0);
  const lane = a.lanes.get("1");
  assert.equal(findSegment(lane, -1), undefined);
  assert.equal(findSegment(lane, 9.999), one);
  assert.equal(findSegment(lane, 10), two);
  assert.equal(findSegment(lane, 19), undefined);
  assert.deepEqual(gaps(lane, -1, 21), [
    { start: -1, end: 0 },
    { start: 19, end: 21 },
  ]);
  assert.throws(() => index([one, { ...two, start: 9 }], "demo", 0), /Overlapping/);
});
test("index round trip never exports media objects, external paths or ambiguous timestamps", () => {
  assert.deepEqual(exportIndex(manifest(doc, resolve)), doc);
  for (const patch of [
    { path: "https://example.org/a.mp4" },
    { path: "../a.mp4" },
    { durationMs: 0 },
    { camera: "../1" },
    { path: "2026/05/14/1/20260514T094200Z_1s.mp4" },
  ]) {
    assert.throws(() => manifest({ ...doc, segments: [{ ...clip, ...patch }] }, resolve));
  }
});
const box = { camera: 1, xyxy: [0, 10, 25, 90] };
const query = {
  recording: "025",
  policy: "balanced",
  mode: "retrospective",
  cameras: [1, 2],
  cutoffs: { association: 0.8 },
  seed: { ...box, frame: 16, second: 1 },
  ticks: [
    {
      second: 0,
      frame: 1,
      association: {
        state: "unknown",
        suggestions: [
          { ...box, score: 0.94 },
          { ...box, camera: 2, score: 0.7 },
        ],
        decision: { first_correct: 0.2, other_eligible: 0.6, no_eligible: 0.2 },
      },
    },
    { second: 1, frame: 31, seed: true },
    { second: 2, frame: 61, association: { state: "unknown", suggestions: [] } },
  ],
};
test("elapsed excerpt ranges use source seconds and preserve the full search", () => {
  const q = parseSearch(query);
  const piece = (startMs, durationMs) =>
    manifest(
      {
        version: 1,
        recording: "025",
        clock: "elapsed",
        credit: "Local attribution",
        segments: [{ camera: "1", path: "view-1.mp4", startMs, durationMs }],
      },
      resolve,
      q,
    );
  const partial = piece(500, 1600);
  assert.equal(excerptRange(partial), "Video at reports 1–2");
  assert.equal(partial.credit, "Local attribution");
  assert.equal(partial.queries[0].reports.length, 3);
  assert.equal(excerptRange(piece(0, 3000)), "");
  assert.equal(excerptRange(piece(50, 950)), "No whole report within this excerpt");
  assert.equal(excerptRange(searchOnly(query)), "");
  assert.equal(excerptRange(manifest(doc, resolve, q)), "");
});

test("UI filters never promote alternatives or turn abstention into a claim", () => {
  const [q] = parseSearch(query),
    report = q.reports[0];
  assert.equal(q.seed.frame, 16);
  const both = new Set(["1", "2"]);
  assert.equal(branches(report, both, 3, 0.8).length, 1);
  assert.equal(branches(report, both, 1, null).length, 1);
  assert.equal(branches(report, both, 3, 1).length, 0);
  assert.equal(branches(report, new Set(["2"]), 3, null)[0].rank, 2);
  assert.equal(report.state, "unknown");
  assert.deepEqual(report.decision, query.ticks[0].association.decision);
  assert.equal(searchOnly(query).absolute, false);
  assert.equal(q.reports[2].suggestions.length, 0);
});
test("reject incompatible clocks, invalid boxes and malformed engine output", () => {
  for (const change of [
    (q) => (q.seed.frame = 15),
    (q) => (q.ticks[2].frame = 60),
    (q) => (q.seed.xyxy[3] = 721),
    (q) => (q.ticks[2].association.state = "returned"),
    (q) => (q.ticks[0].association.decision.first_correct = 0.5),
    (q) => (q.ticks[0].association.suggestions[0].camera = 3),
    (q) => (q.ticks[0].association.suggestions[0].score = NaN),
    (q) => (q.mode = "prefix_replay"),
  ]) {
    const q = structuredClone(query);
    change(q);
    assert.throws(() => parseSearch(q));
  }
  assert.throws(() => manifest({ ...doc, recording: "test" }, resolve, parseSearch(query)));
});
test("rulings bind to the original score, seed and method", async () => {
  const [q] = parseSearch(query),
    q2 = structuredClone(q);
  q2.reports[0].suggestions[0].score = 0.95;
  assert.notEqual(await queryKey(q), await queryKey(q2));
  assert.throws(() => validateRuling({ second: 1, action: "keep", rank: 1, note: "" }, q));
  assert.throws(() => validateRuling({ second: 2, action: "keep", rank: 1, note: "" }, q));
  assert.equal(validateRuling({ second: 2, action: "unresolved", note: "Gap" }, q).note, "Gap");
});
test("schematic topology preserves direction, unplaced cameras and disabled links", () => {
  const plan = depot();
  plan.links.push({ from: "2", to: "1", seconds: 4 });
  assert.deepEqual(parsePlan(plan), plan);
  const add = withCameras(plan, ["4", "5"]);
  assert.equal(add.cameras.length, 5);
  assert.equal(add.cameras[4].placed, false);
  assert.match(cone(plan.cameras[0]), / A /);
  assert.throws(() => parsePlan({ ...plan, image: "https://example.org/image.png" }));
  assert.throws(() => parsePlan({ ...plan, cameras: plan.cameras.slice(1) }));
  assert.throws(() => parsePlan({ ...plan, links: [...plan.links, plan.links[0]] }));
  assert.throws(() => parsePlan({ ...plan, groups: plan.groups.slice(1) }));
});

test("elapsed-only excerpts never get a manufactured calendar date", () => {
  const relative = {
    version: 1,
    recording: "025",
    clock: "elapsed",
    segments: [{ camera: "1", path: "excerpt.mp4", startMs: 18000, durationMs: 2000 }],
  };
  const archive = manifest(relative, resolve);
  assert.equal(archive.absolute, false);
  assert.deepEqual(exportIndex(archive), relative);
  assert.throws(() => manifest({ ...relative, originUtc: at }, resolve));
  assert.throws(() =>
    manifest({ ...relative, segments: [{ ...relative.segments[0], startUtc: at }] }, resolve),
  );
});

test("change navigation follows the original leading camera and abstention, not rank scores or excluded reports", () => {
  const [q] = parseSearch(query);
  const r = q.reports[0];
  q.reports.push(
    { ...r, second: 3 },
    { ...r, second: 4, suggestions: [{ ...r.suggestions[0], score: 0.4 }] },
    { ...r, second: 5, state: "returned" },
  );
  assert.equal(nextChange(q, 0), 2);
  assert.equal(nextChange(q, 2), 3);
  assert.equal(nextChange(q, 3), 5);
  assert.equal(nextChange(q, 5), undefined);
});

test("sparse box measurements distinguish empty samples, missing samples and invalid times", () => {
  const archive = manifest(doc, resolve);
  const first = { camera: "1", second: 0, boxes: [] };
  const row = {
    version: 1,
    method: "cart_rgb",
    recording: "025",
    resolution: [200, 100],
    samples: [first],
  };
  const parsed = parseMeasurements(row, archive);
  assert.deepEqual(parsed.samples.get("1/0"), []);
  assert.equal(parsed.samples.get("1/1"), undefined);
  for (const samples of [
    [{ ...first, boxes: [[0, 0, 234, 100]] }],
    [first, first],
    [{ ...first, camera: "3" }],
    [{ ...first, second: 2 }],
    [{ ...first, second: 0.5 }],
  ]) {
    assert.throws(() => parseMeasurements({ ...row, samples }, archive));
  }
  assert.throws(() => parseMeasurements({ ...row, recording: "different" }, archive));
});

test("search sidecars need a common recording clock and camera", () => {
  const q = parseSearch(query);
  assert.throws(
    () => manifest({ ...doc, segments: [{ ...clip, camera: "3" }] }, resolve, q),
    /matching camera/,
  );
  assert.throws(() => manifest({ ...doc, originUtc: "2020-01-01T00:00:00Z" }, resolve, q), /overlap/);
});

test("aim and angle editing take the short arc across zero degrees and respect the drawing limits", () => {
  const cam = depot().cameras[0];
  adjustCone(cam, "direction", cam.x + 400, cam.y - 7);
  assert.equal(cam.heading, 359);
  assert.equal(cam.range, 400);
  adjustCone(cam, "angle", cam.x + 100, cam.y + 2);
  assert.equal(cam.angle, 5);
  adjustCone(cam, "angle", cam.x - 50, cam.y);
  assert.equal(cam.angle, 175);
  adjustCone(cam, "direction", cam.x, cam.y + 1);
  assert.equal(cam.heading, 90);
  assert.equal(cam.range, 30);
});

test("review navigation skips filtered branches without reassigning rank or report state", () => {
  const q = parseSearch(query)[0];
  const measured = q.reports[0];
  q.reports.push(
    { ...measured, second: 3, frame: 91 },
    { ...measured, second: 4, frame: 121, state: "returned" },
  );
  const before = JSON.stringify(q);
  const visible = new Set(["1", "2"]);
  const a = navigation(q, 0, visible, 5, 0.8, true);
  assert.equal(a.next, 3);
  assert.equal(a.change, 4);
  assert.equal(navigation(q, 3, visible, 5, 0.8, true).prev, 0);
  assert.equal(navigation(q, 0, visible, 5, 0.8, false).next, 1);
  const none = navigation(q, 3, visible, 5, 2, true);
  assert.equal(none.prev, undefined);
  assert.equal(none.next, undefined);
  assert.equal(none.empty.size, 5);
  assert.deepEqual(hiddenCounts(measured, visible, 1, 0.7), { limit: 1, score: 0, camera: 0, total: 1 });
  assert.deepEqual(hiddenCounts(measured, new Set(["2"]), 5, 0.8), {
    limit: 0,
    score: 1,
    camera: 1,
    total: 2,
  });
  assert.deepEqual(hiddenCounts(measured, visible, 5, 0.8), { limit: 0, score: 1, camera: 0, total: 1 });
  assert.equal(JSON.stringify(q), before);
});

test("CHIRLA grouped rooms never introduce camera calibration, directions or travel times", () => {
  const plan = groupRooms(blank(["1", "2", "3", "4", "5", "6", "7"]));
  assert.deepEqual(
    parsePlan(plan).cameras.map((c) => c.group),
    ["O1", "L2", "L2", "L3", "H1", "H1", "L1"],
  );
  assert.deepEqual(doors, [
    ["O1", "L2"],
    ["L2", "L3"],
    ["H1", "L1"],
    ["H1", "L2"],
    ["H1", "L3"],
  ]);
  assert.equal(rooms.length, 5);
  assert.equal(
    plan.cameras.some((c) => c.placed),
    false,
  );
  assert.equal(plan.links.length, 0);
  assert.match(roomRelation("1", "2"), /Shared doorway/);
  assert.match(roomRelation("2", "1"), /Shared doorway/);
  assert.match(roomRelation("2", "3"), /Same area/);
  assert.match(roomRelation("1", "5"), /No direct door documented/);
  assert.match(roomRelation("8", "7"), /Unknown/);
});

test("arbitrary elapsed recordings cannot opt in to the documented 025 layout", () => {
  const bad = {
    version: 1,
    extent: "full-025",
    recording: "025",
    clock: "elapsed",
    credit: "CHIRLA",
    segments: [{ camera: "1", startMs: 0, durationMs: 269000, frameCount: 8070, path: "view-1.mp4" }],
  };
  assert.throws(() => manifest(bad, resolve, parseSearch(query)), /Invalid full 025/);
});

test("separate one-way time, view relationship and paired static regions", () => {
  const p = depot();
  p.links = [
    { from: "1", to: "2", seconds: 0, coverage: "unknown" },
    {
      from: "4",
      to: "1",
      seconds: null,
      coverage: "overlap",
      regions: { scene: "depot-background-v1", from: [0, 0, 768, 432], to: [1, 2, 46, 81] },
    },
    { from: "1", to: "3", seconds: 2.5, coverage: "gap" },
  ];
  assert.deepEqual(parsePlan(JSON.parse(JSON.stringify(p))), p);
  const two = configureLink(p, {
    from: "1",
    to: "4",
    seconds: 1.2,
    coverage: "overlap",
    regions: { scene: "depot-background-v1", from: [1, 2, 46, 81], to: [0, 0, 768, 432] },
  });
  assert.deepEqual(parsePlan(two), two);
  assert.equal(two.links[1].seconds, null);
  const changed = configureLink(two, { from: "4", to: "1", seconds: 0, coverage: "gap" }, 1);
  assert.equal(changed.links.at(-1).seconds, 1.2);
  assert.equal(changed.links.at(-1).coverage, "gap");
  assert.equal(changed.links.at(-1).regions, undefined);
  assert.equal(two.links.at(-1).coverage, "overlap");
  assert.equal(p.links.length, 3);
  assert.throws(
    () =>
      parsePlan({ ...two, links: two.links.map((x, i) => (i === 1 ? { ...x, coverage: "gap" } : x)) }),
    /disagree/,
  );
  const fail = (edge) => assert.throws(() => parsePlan({ ...p, links: [{ ...p.links[1], ...edge }] }));
  fail({ coverage: "certain" });
  fail({ seconds: -1 });
  fail({ seconds: "" });
  fail({ regions: { ...p.links[1].regions, scene: "arbitrary" } });
  for (const from of [
    null,
    undefined,
    [0, 0, 0, 1],
    [1, 0, 768, 432],
    [0, 1, 3, 432],
    [1.5, 1, 1, 2],
    [0, 0, 0],
  ]) {
    fail({ regions: { ...p.links[1].regions, from } });
  }
});

test("026 is a seven-stream, elapsed, playback-only archive with independent ends", () => {
  const frames = [7755, 7755, 7754, 7752, 7753, 7734, 7741];
  const session = {
    version: 1,
    extent: "full-026",
    recording: "026",
    clock: "elapsed",
    credit: "CHIRLA",
    segments: frames.map((n, i) => ({
      camera: String(i + 1),
      path: `view-${i + 1}.mp4`,
      startMs: 0,
      frameCount: n,
      durationMs: Math.round((n * 1000) / 30),
    })),
  };
  const archive = manifest(session, resolve);
  assert.equal(archive.historical, true);
  assert.equal(archive.full025, false);
  assert.equal(archive.to, 258500);
  assert.equal(archive.queries.length, 0);
  assert.equal(findSegment(archive.lanes.get("6"), 257800), undefined);
  assert.ok(findSegment(archive.lanes.get("2"), 258499));
  for (const patch of [
    { recording: "025" },
    { search: "search.json" },
    { measurements: "boxes.json" },
    { segments: session.segments.slice(1) },
    { segments: session.segments.map((s, i) => (i ? s : { ...s, frameCount: 7740 })) },
    {
      segments: session.segments.map((s, i) => (i ? s : { ...s, frameCount: 7740, durationMs: 258000 })),
    },
  ])
    assert.throws(() => manifest({ ...session, ...patch }, resolve), /Invalid full 026/);
});

test("source frames have one clock for elapsed and UTC playback including off-grid references", () => {
  for (const origin of [0, ms]) {
    assert.equal(frameTime(origin, 1), origin);
    assert.equal(reportFrame(87), 2611);
    assert.equal(nearestReport(2393), 80);
    assert.equal(reportSecond(origin, frameTime(origin, 2393)), 79);
    assert.ok(sameInstant(frameTime(origin, 2393), origin + (2392 * 1000) / 30));
    assert.ok(!sameInstant(frameTime(origin, 2611), origin + 87001));
    assert.equal(reportFrame(268), 8041);
  }
});

test("explicit custom result dimensions round-trip, legacy defaults remain and bad clocks fail", () => {
  const [legacy] = parseSearch(query);
  assert.deepEqual([legacy.width, legacy.height], [1080, 720]);
  const [adapted] = parseSearch({ ...query, resolution: [640, 360], fps: 30 });
  assert.deepEqual([adapted.width, adapted.height], [640, 360]);
  for (const resolution of [
    [500, 80],
    [],
    [400, null],
    [640, 360, 3],
    [0, 200],
    false,
    [300, 143.5],
    null,
  ]) {
    assert.throws(() => parseSearch({ ...query, resolution }));
  }
  assert.throws(() => parseSearch({ ...query, fps: 25 }), /30 fps/);
  assert.throws(() => parseSearch({ ...query, ticks: [] }), /at least one report/);
});

test("a partition-only index cannot manufacture the source clock on reimport", () => {
  const seg = parsePartition("2026/05/14/north/20260514T094203.000Z_4000ms.mp4");
  const a = index([{ ...seg, media: resolve(seg.path) }], "local", seg.start, [], false);
  const out = exportIndex(a);
  assert.equal(out.originUtc, undefined);
  const round = manifest(out, resolve);
  assert.equal(round.explicitOrigin, false);
  assert.equal(round.from, ms + 3000);
  assert.throws(() => manifest({ ...out, search: "search.json" }, resolve), /originUtc/);
  assert.throws(() => manifest({ ...out, recording: "external" }, resolve), /originUtc/);
});

test("validate file references and retain credit and frame counts without exporting private results", () => {
  const input = {
    ...doc,
    credit: "Generated fixture",
    search: "results.json",
    segments: [{ ...clip, frameCount: 48 }],
  };
  const out = exportIndex(manifest(input, resolve));
  assert.equal(out.credit, input.credit);
  assert.equal(out.segments[0].frameCount, 48);
  assert.equal(out.search, undefined);
  for (const patch of [
    { search: "../result.json" },
    { measurements: "bad.mp4" },
    { search: "file:///tmp/result.json" },
    { search: "x.json", measurements: "x.json" },
  ])
    assert.throws(() => manifest({ ...doc, ...patch }, resolve));
  assert.throws(() => index([], "test", NaN), /origin/);
  const longId = "a".repeat(48);
  assert.equal(parsePlan(blank([longId])).cameras[0].id, longId);
});

function videoOnly(recording, frames) {
  return {
    version: 1,
    extent: `full-${recording}`,
    recording,
    clock: "elapsed",
    credit: "CHIRLA · test manifest",
    segments: frames.map((n, i) => ({
      camera: String(i + 1),
      path: `view-${i + 1}.mp4`,
      startMs: 0,
      frameCount: n,
      durationMs: Math.round((1000 * n) / 30),
    })),
  };
}
const video025 = videoOnly("025", [8093, 8089, 8087, 8084, 8077, 8094, 8069]);

test("025 can open with video alone, retaining its seven clocks without an implicit review", () => {
  const archive = manifest(video025, resolve);
  assert.equal(archive.historical, true);
  assert.equal(archive.full025, false);
  assert.equal(archive.queries.length, 0);
  assert.equal(archive.to, 269800);
  assert.equal(findSegment(archive.lanes.get("7"), 268967), undefined);
  assert.ok(findSegment(archive.lanes.get("6"), 269799));
  for (const patch of [
    { credit: undefined },
    { measurements: "samples.json" },
    { search: "search.json" },
    { segments: video025.segments.slice(1) },
  ])
    assert.throws(() => manifest({ ...video025, ...patch }, resolve), /Invalid full 025/);
});

test("video-only folder loading ignores unlisted reports and switches to the independent 026 archive", async () => {
  const inputs = [];
  const add = (path, body = "") => {
    const file = new File([body], path.split("/").at(-1));
    Object.defineProperty(file, "webkitRelativePath", { value: "demo/" + path });
    inputs.push(file);
  };
  const session = videoOnly("026", [7755, 7755, 7754, 7752, 7753, 7734, 7741]);
  for (const [root, index] of [
    ["", video025],
    ["session-026/", session],
  ]) {
    add(root + "archive.json", JSON.stringify(index));
    for (const s of index.segments) add(root + s.path);
    add(root + "search.json", "Invalid on purpose");
    add(root + "reference-4.json", "Must be ignored");
  }
  const a = await openFolder(inputs);
  assert.equal(a.recording, "025");
  assert.equal(a.queries.length, 0);
  assert.equal(a.secondSession.recording, "026");
  assert.equal(a.secondSession.queries.length, 0);
  assert.equal(a.secondSession.to, 258500);
  await assert.rejects(
    () => openFolder(inputs.filter((f) => !f.webkitRelativePath.endsWith("session-026/view-7.mp4"))),
    /Missing session-026/,
  );
});

test("unseeded analysis validates real file intervals, preserves original order and separates gaps", () => {
  const a = manifest({ ...doc, segments: [{ ...clip, durationMs: 3000, frameCount: 72 }] }, resolve);
  const desc = { version: 1, method: detector, files: ["clip.json"] };
  const box = (score) => ({ score, xyxy: [10, 20, 30, 40] });
  const first = { frame: 1, ptsUs: 0, second: 0, boxes: [box(0.4), box(0.9), box(0.7)] };
  const second = { frame: 25, ptsUs: 1000000, second: 1, boxes: [] };
  const record = {
    ...desc,
    camera: clip.camera,
    path: clip.path,
    recording: a.recording,
    offsetMs: 0,
    durationMs: 3000,
    frameCount: 72,
    resolution: [100, 100],
    samples: [first, second],
  };
  function parse(patch = {}, type = detector) {
    const analysis = newAnalysis(a, { ...desc, method: type });
    readSamples(analysis, a, a.segments[0], { ...record, method: type, ...patch });
    return rankSamples(analysis);
  }
  const result = parse();

  assert.equal(result.count, 2);
  assert.equal(a.queries.length, 0);
  assert.deepEqual(
    result.reports[0].suggestions.map((s) => s.score),
    [0.9, 0.7, 0.4],
  );
  assert.deepEqual(
    first.boxes.map((b) => b.score),
    [0.4, 0.9, 0.7],
  );
  const visible = branches(result.reports[0], new Set(["1"]), 3, 0.6);
  assert.deepEqual(
    visible.map((s) => s.rank),
    [1, 2],
  );
  assert.match(measurementState(result.reports[1], detector), /No detections/);
  assert.match(measurementState(result.reports[2], detector), /No sample/);
  for (const key of ["path", "camera", "recording", "durationMs", "frameCount", "offsetMs"]) {
    assert.throws(() => parse({ [key]: "mismatch" }), /does not match/);
  }
  for (const patch of [
    { ptsUs: 1000001 },
    { frame: 73 },
    { frame: 1 },
    { second: 3 },
    { boxes: [box(1.02)] },
    { baseline: true },
  ]) {
    assert.throws(() => parse({ samples: [first, { ...second, ...patch }] }));
  }
  assert.throws(() => parse({ samples: [second, second] }), /duplicate/);
  assert.throws(() => parse({ samples: [second] }, change), /preceding/);
  assert.throws(() => newAnalysis(a, { ...desc, method: "something-else" }), /Unsupported/);
  const motion = parse({ samples: [{ ...first, boxes: [], baseline: true }, second] }, change);
  assert.match(measurementState(motion.reports[0], change), /Baseline/);
  assert.match(measurementState(motion.reports[1], change), /No change/);
  assert.throws(() => newAnalysis({ ...a, measurements: {} }, desc), /separately/);
});

test("saved region comparison retains original detector scores, local frame times and unknown states", () => {
  const a = manifest({ ...doc, segments: [{ ...clip, durationMs: 5000, frameCount: 120 }] }, resolve);
  const spec = { version: 1, method: detector, files: ["boxes.json"] };
  const region = (x, score) => ({ xyxy: [x, 10, x + 15, 75], score });
  const boxes = [region(0, 0.9), region(30, 0.25)];
  const sample = (sec, items) => ({ second: sec, frame: 24 * sec + 1, ptsUs: sec * 1e6, boxes: items });
  const samples = [sample(0, boxes), sample(1, [boxes[0]]), sample(2, []), sample(4, boxes)];
  a.analysis = newAnalysis(a, spec);
  readSamples(a.analysis, a, a.segments[0], {
    ...spec,
    recording: a.recording,
    path: clip.path,
    camera: clip.camera,
    offsetMs: 0,
    durationMs: 5000,
    frameCount: 120,
    resolution: [100, 100],
    samples,
  });
  rankSamples(a.analysis);
  const pick = (s, i, score) => ({
    camera: clip.camera,
    second: s.second,
    frame: s.frame,
    ptsUs: s.ptsUs,
    xyxy: s.boxes[i].xyxy,
    score,
  });
  const result = {
    version: 1,
    recording: a.recording,
    inputs: "integrity",
    name: "probe",
    method: "object_cosine",
    seed: pick(samples[1], 0),
    ticks: [
      {
        second: 0,
        state: "unknown",
        compared: 2,
        suggestions: [pick(samples[0], 1, 0.93), pick(samples[0], 0, 0.38)],
      },
      { second: 1, seed: true },
      ...[2, 3, 4].map((second) => ({ second, state: "unknown", compared: 0, suggestions: [] })),
    ],
  };
  const q = parseReference(a, result, "integrity");
  assert.equal(q.seed.frame, 25);
  assert.equal(q.reports[0].suggestions[0].score, 0.93);
  assert.equal(q.reports[0].suggestions[0].measurementScore, 0.25);
  assert.equal(q.reports[0].suggestions[0].sample.frame, 1);
  assert.equal(q.reports[0].state, "unknown");
  assert.equal(q.reports[0].decision, undefined);
  assert.equal(q.reports[0].frame, undefined);
  assert.match(q.reports[2].comparison.missing, /No detections/);
  assert.match(q.reports[3].comparison.missing, /No sample/);
  assert.match(q.reports[4].comparison.missing, /No descriptors/);
  for (const change of [
    (r) => (r.inputs = "other"),
    (r) => (r.recording = "other"),
    (r) => (r.method = "association"),
    (r) => r.seed.frame++,
    (r) => (r.ticks[0].decision = {}),
    (r) => (r.ticks[0].state = "returned"),
    (r) => (r.ticks[1].seed = false),
    (r) => r.ticks[0].suggestions.reverse(),
    (r) => r.ticks[0].suggestions[0].xyxy[0]++,
    (r) => r.ticks[0].suggestions[0].frame++,
    (r) => r.ticks[0].suggestions[0].ptsUs++,
    (r) => (r.ticks[0].suggestions[1] = r.ticks[0].suggestions[0]),
    (r) => (r.ticks[0].suggestions[0].score = 1.1),
    (r) => (r.ticks[0].compared = 1),
    (r) => r.ticks.pop(),
    (r) => (r.method = "color_cosine"),
  ]) {
    const bad = structuredClone(result);
    change(bad);
    assert.throws(() => parseReference(a, bad, "integrity"));
  }
});

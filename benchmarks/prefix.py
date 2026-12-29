"""Compare after-seed retrieval, exact filtering and retrospective smoothing on identical ticks."""

import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from mtmc.appearance import Probe
from mtmc.association import Estimator
from mtmc.benchmark import Trial, trial_output
from mtmc.confidence import evidence
from mtmc.evaluate import compare
from mtmc.prefix import Prefix, index
from mtmc.runtime import LAYOUT, WORK, store_json
from mtmc.scene import Scene
from mtmc.search import detector_kind, read_obs
from mtmc.topology import Topology
from mtmc.trajectory import Models

from . import policy
from .draw_features import draws
from .metrics import Case, summarize
from .study import PANELS, bundle_digest, load_cases, store_private, summary_csv

NAMES = ("prefix_diffusion", "prefix_listwise")
OTHER = ("cosine", "filter", "smoother", "gallery10", "diffusion", "listwise", "trajectory")


def score(s: str, layout: str, models: Path, diffusion: Path, out: Path) -> None:
    cameras = LAYOUT[layout]
    obs = read_obs(s, cameras)
    detector = detector_kind(s, cameras)
    net = Models.read(diffusion, detector)
    if detector != json.loads((models / "fit.json").read_text()).get("detector", "intel"):
        raise ValueError("Detector and temporal models differ")
    edge = Estimator.load(models / "edge.npz")
    topo = Topology.load(models / "topology.npz")
    end = 2 * obs.shape[0] // 3
    print("Building prefix graphs", s, layout, end, obs.shape[0], flush=True)
    # Re-read and truncate raw detections, rebuild motion tokens, descriptors,
    # neighborhoods and query expansions. No full-clip track cache is consulted.
    short = Prefix.build(index(s, cameras, obs, end), edge, topo, net.settings)
    full = Prefix.build(index(s, cameras, obs), edge, topo, net.settings)
    n = len(short.x.time)
    for x, y in zip(short.layers, full.layers, strict=True):
        np.testing.assert_allclose(x, y[:n], atol=1e-7, rtol=1e-6)
    sc = Scene(s, cameras)
    np.testing.assert_array_equal(sc.obs.box, obs.box)
    folder = out / f"{s}_{layout}"
    checked = count = cells = 0
    worst = 0.0
    for pid, frame, seed, _ in draws(s, vision=False):
        if seed.t >= sc.T:
            continue
        probe = Probe(seed, frame)
        scores = full.scores(probe, net.ranker)
        if seed.t + 1 < end:
            earlier = short.scores(probe, net.ranker)
            width = short.x.obs.shape[1]
            for name, item in earlier.items():
                measured = scores[name][:end, :width]
                np.testing.assert_allclose(item, measured, atol=1e-7, rtol=1e-6)
                np.testing.assert_array_equal(item.argmax(1), measured.argmax(1))
                worst = max(worst, float(np.abs(item - measured).max()))
            checked += 1
            cells += end - 1 - seed.t
        active = obs.good & (np.arange(sc.T)[:, None] > seed.t)
        row = trial_output(sc, Trial("draw", pid, seed, frame), scores, active)
        row["recording"] = np.asarray(s)
        row["truth"][0] = np.arange(sc.T) > seed.t
        for name, values in scores.items():
            row["evidence_" + name] = evidence(values, active)
            _, _, slots, rival = row[name]
            labels = sc.who[np.arange(sc.T), slots.astype(int)]
            row["rival_" + name] = np.where(rival > 0, labels, -1)
        store_private(folder / f"{count:04d}.npz", row)
        count += 1
    if not checked:
        raise ValueError("No actual after-seed prefix was checked")
    store_json(
        folder / "index.json",
        dict(
            recording=s,
            layout=layout,
            queries=count,
            methods=list(NAMES),
            settings=dict(models=bundle_digest(models), diffusion=bundle_digest(diffusion)),
            check=dict(
                prefix_length=end,
                queries=checked,
                report_seconds=cells,
                maximum_absolute_error=worst,
            ),
        ),
    )
    print("Checked", s, checked, cells, worst, flush=True)


def train(run: Path, layout: str) -> None:
    cfg, rows = load_cases(run, "020", layout)
    fitted = policy.fit(rows, NAMES, {})
    store_json(run / f"{layout}.json", dict(**fitted, settings=cfg["settings"], layout=layout))


def later(q: Case, extra: Case) -> Case:
    """Restrict every episode and scoring denominator to times after this selection."""
    for k in ("meta", "box", "recording"):
        np.testing.assert_array_equal(q[k], extra[k])
    np.testing.assert_array_equal(q["truth"][1:], extra["truth"][1:])
    start = int(q["meta"][2])
    expected = np.arange(q["truth"].shape[1]) > start
    np.testing.assert_array_equal(extra["truth"][0], expected)
    meta = q["meta"].copy()
    meta[2] = 0
    out = {
        "meta": meta,
        "recording": q["recording"],
        "truth": extra["truth"][:, start:],
        "unseen": q["unseen"],
    }
    for k in ("views", "omitted", "overlap"):
        out[k] = q[k][start:]
    for name in (*NAMES, *OTHER):
        row = q if name in OTHER else extra
        out[name] = row[name][:, start:]
        out["rival_" + name] = row["rival_" + name][start:]
    return out


def report(run: Path, reference: Path, policies: Path, layout: str, panel: str, out: Path) -> None:
    baseline = json.loads((policies / f"{layout}.json").read_text())
    cfg = json.loads((run / f"{layout}.json").read_text())
    checks = {}
    rows: list[Case] = []
    for s in PANELS[panel]:
        old, queries = load_cases(reference, s, layout)
        meta, current = load_cases(run, s, layout)
        if old["settings"] != baseline["settings"] or meta["settings"] != cfg["settings"]:
            raise ValueError("Model settings differ from the respective calibration")
        if any(old["settings"][k] != v for k, v in meta["settings"].items()):
            raise ValueError("Prefix and retrospective models differ")
        policy.apply(queries, OTHER, baseline["confidence"])
        policy.apply(current, NAMES, cfg["confidence"])
        rows.extend(later(a, b) for a, b in zip(queries, current, strict=True))
        checks[s] = meta["check"]
    earlier = {**baseline["cutoffs"], **baseline["forward"]}
    cuts = {k: earlier[k] for k in OTHER} | cfg["cutoffs"]
    results = summarize(rows, cuts)
    for method in NAMES:
        results[method]["paired_vs_filter"] = compare(rows, "filter", method)
        results[method]["hindsight_gain"] = compare(rows, method, method.removeprefix("prefix_"))
    data = dict(checks=checks, methods=results)
    stem = f"{panel}_{layout}"
    store_json(out / (stem + ".json"), data)
    summary_csv(out / (stem + ".csv"), data)
    print(stem, {k: r["all"]["top1_pct"] for k, r in results.items()}, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=WORK / "prefix")
    parser.add_argument("--layout", choices=tuple(LAYOUT), default="seven")
    parser.add_argument("--reference", type=Path, default=WORK / "study")
    parser.add_argument("--policy", type=Path, default=WORK / "policy")
    parser.add_argument("--models", type=Path, default=WORK / "association")
    parser.add_argument("--diffusion", type=Path, default=WORK / "diffusion")
    parser.add_argument("--panels", choices=tuple(PANELS), nargs="+", required=True)
    parser.add_argument("--out", type=Path, default=WORK / "prefix-reports")
    parser.add_argument("action", choices=("score", "report"))
    parser.add_argument(
        "--keep-calibration", action="store_true", help="Reuse the frozen 020 policy"
    )
    a = parser.parse_args()
    with threadpool_limits(limits=1):
        for panel in a.panels:
            if a.action == "score":
                for s in PANELS[panel]:
                    score(s, a.layout, a.models, a.diffusion, a.run)
                if panel == "development" and not a.keep_calibration:
                    train(a.run, a.layout)
            else:
                report(a.run, a.reference, a.policy, a.layout, panel, a.out)


if __name__ == "__main__":
    main()

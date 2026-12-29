"""Repeat the seven-camera comparison from a report index and frozen parameters."""

import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from mtmc.appearance import Probe
from mtmc.benchmark import Trial
from mtmc.runtime import LAYOUT, WORK, store_json
from mtmc.scene import Scene

from . import policy
from .draw_features import draws
from .drift import sensitivity
from .freeze import FROZEN, verify
from .metrics import Case, summarize
from .study import PANELS, Index, exposed, load_cases, score_case, summary_csv

METHODS = (
    "cosine",
    "gallery10",
    "generic",
    "diffusion",
    "association",
    "listwise",
    "listwise_generic",
    "listwise_permuted",
    "listwise_no_remote",
)


def agree(current: list[Case], original: list[Case]) -> None:
    for actual, expected in zip(current, original, strict=True):
        for key in ("truth", "box", "meta", "unseen", "recording"):
            np.testing.assert_array_equal(actual[key], expected[key])
        for name in METHODS:
            np.testing.assert_array_equal(actual[name][[0, 2, 3]], expected[name][[0, 2, 3]])
            np.testing.assert_allclose(actual[name][1], expected[name][1], atol=1e-7, rtol=1e-6)


def run(panel: str, *, compare_run: Path | None = None, detector: str = "intel") -> dict:
    verify(FROZEN)
    layout = "seven"
    if detector not in ("intel", "rtdetr"):
        raise ValueError("Unknown report detector")
    suffix = "-rt" if detector == "rtdetr" else ""
    cfg = json.loads((FROZEN / ("policies" + suffix) / "seven.json").read_text())
    rows = []
    sessions = {}
    seen = exposed()
    for recording in PANELS[panel]:
        index = Index(
            recording,
            layout,
            FROZEN / ("models" + (suffix or "-v1")),
            diffusion=FROZEN / ("diff-models" + suffix),
        )
        sc = Scene(recording, LAYOUT[layout])
        for key in ("box", "cam", "conf", "feat", "col"):
            np.testing.assert_array_equal(getattr(index.obs, key), getattr(sc.obs, key))
        cases = []
        missing = 0
        for pid, frame, seed, _ in draws(recording, vision=False):
            if seed.t >= sc.T:
                missing += 1
                continue
            ranking = index.scores(Probe(seed, frame))
            trial = Trial("draw", pid, seed, frame)
            cases.append(score_case(sc, trial, {k: ranking[k] for k in METHODS}, exposed_ids=seen))
        if not cases:
            raise ValueError("No available starts")
        if compare_run:
            meta, expected = load_cases(compare_run, recording, layout)
            if meta["settings"] != cfg["settings"]:
                raise ValueError("Reference from a different experiment")
            agree(cases, expected)
            print("Verified identical rankings and choices", recording, len(cases), flush=True)
        sessions[recording] = dict(queries=len(cases), excluded=missing, seconds=sc.T)
        rows.extend(cases)
        print("Complete", recording, sessions[recording], flush=True)
    policy.apply(rows, METHODS, cfg["confidence"])
    result = summarize(rows, {name: cfg["cutoffs"][name] for name in METHODS})
    return dict(
        detector=detector,
        sessions=sessions,
        methods=result,
        sensitivity=sensitivity(rows, "listwise"),
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel", choices=tuple(PANELS), default="primary")
    p.add_argument("--out", type=Path, default=WORK / "compact")
    p.add_argument("--compare-run", type=Path)
    p.add_argument("--detector", choices=("intel", "rtdetr"), default="intel")
    a = p.parse_args()
    with threadpool_limits(limits=1):
        data = run(a.panel, compare_run=a.compare_run, detector=a.detector)
    filename = f"{a.panel}_seven" + ("_rtdetr" if a.detector == "rtdetr" else "")
    dest = a.out / filename
    store_json(dest.with_suffix(".json"), data)
    summary_csv(dest.with_suffix(".csv"), data)
    for method, row in data["methods"].items():
        item = row["all"]
        print(method, item["top1"], "/", item["visible"], item["top1_pct"], "%", flush=True)
    print("Listwise minus gallery10", data["methods"]["listwise"]["paired"], flush=True)


if __name__ == "__main__":
    main()

"""Descriptive precision and wrong-person risk across a range of fixed return volumes."""

import argparse
import json
from pathlib import Path

import numpy as np

from mtmc.evaluate import pct
from mtmc.runtime import LAYOUT, WORK, store_json

from .metrics import Case
from .policy import apply
from .study import PANELS, load_cases

BASE = (
    "gallery10",
    "reranked",
    "association",
    "diffusion",
    "listwise",
    "listwise_no_remote",
    "trajectory",
)
EXTRA = ("quality_listwise", "quality_diffusion")
PERCENTAGES = (1, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100)


def curve(cases: list[Case], method: str) -> dict:
    """Only ranking scores determine selection. Stable order breaks ties at a volume boundary."""
    elapsed = visible = 0
    rows = []
    for q in cases:
        active, vis = q["truth"][:2]
        ok = active & (q[method][2] >= 0)
        elapsed += int(active.sum())
        visible += int((active & vis).sum())
        rows.append(q[method][:, ok])
    values = np.concatenate(rows, axis=1)
    if not values.shape[1]:
        raise ValueError("Need at least one candidate to measure selective risk")
    order = np.argsort(-values[1], kind="stable")
    hit = values[0, order] == 1
    rival = values[3, order] > 0
    if np.any(hit & rival):
        raise ValueError("A match cannot also be a rival")
    cumulative = np.r_[0, hit.cumsum()]
    competing = np.r_[0, rival.cumsum()]
    n = len(order)
    counts = np.arange(1, n + 1)
    risks = 1 - cumulative[1:] / counts
    optimal = 1 - np.minimum(counts, cumulative[-1]) / counts
    points = []
    for requested in PERCENTAGES:
        k = min(n, elapsed * requested // 100)
        correct = int(cumulative[k])
        mistakes = k - correct
        other = int(competing[k])
        points.append(
            dict(
                requested_pct=requested,
                coverage_pct=pct(k, elapsed),
                claims=k,
                correct=correct,
                wrong=mistakes,
                rival=other,
                unmatched=mistakes - other,
                precision_pct=pct(correct, k),
                visible_recall_pct=pct(correct, visible),
                rival_per_elapsed_pct=pct(other, elapsed),
            )
        )
    return dict(
        elapsed=elapsed,
        visible=visible,
        candidate_seconds=n,
        top1=int(cumulative[-1]),
        mean_risk_pct=float(risks.mean() * 100),
        minimum_mean_risk_pct=float(optimal.mean() * 100),
        excess_mean_risk_pp=float((risks - optimal).mean() * 100),
        points=points,
    )


def panel(inputs: Path, policy: Path, quality: Path, layout: str, label: str) -> dict:
    results = {}
    for source, calibration, methods in ((inputs, policy, BASE), (quality, quality, EXTRA)):
        params = json.loads((calibration / f"{layout}.json").read_text())
        rows = []
        for s in PANELS[label]:
            meta, current = load_cases(source, s, layout)
            if meta["settings"] != params["settings"] or params["layout"] != layout:
                raise ValueError("Inputs and scoring configuration differ")
            rows.extend(current)
        apply(rows, methods, params["confidence"])
        for name in methods:
            results[name] = curve(rows, name)
    for k in ("elapsed", "visible", "candidate_seconds"):
        if len({data[k] for data in results.values()}) != 1:
            raise ValueError("Return budgets require identical measurement opportunities")
    for name in EXTRA:
        if results[name]["top1"] != results[name.removeprefix("quality_")]["top1"]:
            raise ValueError("Measurement quality changed the ranking")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=WORK / "study")
    parser.add_argument("--policy", type=Path, default=WORK / "policy")
    parser.add_argument("--quality", type=Path, default=WORK / "quality")
    parser.add_argument("--panels", nargs="+", choices=tuple(PANELS), required=True)
    parser.add_argument("--out", type=Path, default=WORK / "selectivity")
    a = parser.parse_args()
    for label in a.panels:
        for layout in LAYOUT:
            results = panel(a.run, a.policy, a.quality, layout, label)
            store_json(a.out / f"{label}_{layout}.json", results)
            print(
                label,
                layout,
                "coverage curve",
                results["listwise"]["candidate_seconds"],
                flush=True,
            )


if __name__ == "__main__":
    main()

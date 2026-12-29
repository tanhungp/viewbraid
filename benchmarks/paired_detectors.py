"""Compare proposal systems on identical requests, clocks and absolute claim budgets."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from mtmc.evaluate import paired, pct
from mtmc.runtime import LAYOUT, WORK, store_json

from .metrics import Case, costs, decisions, matched_volume
from .policy import apply
from .study import PANELS, load_cases

METHODS = ("gallery10", "diffusion", "listwise", "association", "trajectory")


def stratify(queries: list[tuple[Case, Case]], left: str, right: str) -> dict:
    totals: dict[str, Counter[str]] = defaultdict(Counter)
    samples: dict[str, list] = defaultdict(list)
    for a, b in queries:
        for key in ("meta", "box", "recording", "views", "unseen", "omitted"):
            np.testing.assert_array_equal(a[key], b[key])
        np.testing.assert_array_equal(a["truth"][[0, 1, 3]], b["truth"][[0, 1, 3]])
        active, visible, possible = a["truth"][:3]
        shared = b["truth"][2]
        for key, mask in {
            "all": visible,
            "shared": possible & shared,
            "gained": ~possible & shared,
            "lost": possible & ~shared,
            "neither": visible & ~possible & ~shared,
        }.items():
            use = active & mask
            original = a[left][0, use] == 1
            changed = b[right][0, use] == 1
            c = totals[key]
            n = int(use.sum())
            c.update(
                seconds=n,
                intel=int(original.sum()),
                rtdetr=int(changed.sum()),
                gains=int((changed & ~original).sum()),
                losses=int((original & ~changed).sum()),
            )
            samples[key].append((a["meta"][0], n, int(original.sum()), int(changed.sum())))
    return {
        key: dict(
            **v,
            intel_pct=pct(v["intel"], v["seconds"]),
            rtdetr_pct=pct(v["rtdetr"], v["seconds"]),
            paired=paired(samples[key]),
        )
        for key, v in totals.items()
    }


def select(q: Case, name: str, n: int) -> np.ndarray:
    score, slot = q[name][1:3]
    ix = np.flatnonzero(q["truth"][0] & (slot >= 0))
    if len(ix) < n:
        raise ValueError("Insufficient candidates for the requested budget")
    mask = np.zeros(len(score), bool)
    mask[ix[np.argsort(-score[ix], kind="stable")[:n]]] = True
    return mask


def panel(
    roots: tuple[Path, Path], policies: tuple[Path, Path], recordings: tuple[str, ...], layout: str
) -> dict:
    cohorts = []
    configs = []
    for run, folder in zip(roots, policies, strict=True):
        cfg = json.loads((folder / f"{layout}.json").read_text())
        cohort = []
        for s in recordings:
            meta, rows = load_cases(run, s, layout)
            if meta["settings"] != cfg["settings"] or cfg["layout"] != layout:
                raise ValueError("Inconsistent detector models")
            apply(rows, METHODS, cfg["confidence"])
            cohort.extend(rows)
        cohorts.append(cohort)
        configs.append(cfg)
    first, second = cohorts
    pairs = list(zip(first, second, strict=True))
    comparisons = {name: stratify(pairs, name, name) for name in METHODS}
    comparisons["listwise_vs_original_gallery"] = stratify(pairs, "gallery10", "listwise")
    threshold = configs[0]["cutoffs"]["gallery10"]["balanced"]
    wanted = [int(decisions(a, "gallery10", threshold).sum()) for a in first]
    feasible = [int((b["truth"][0] & (b["gallery10"][2] >= 0)).sum()) for b in second]
    n = min(sum(wanted), sum(feasible))
    common = [min(i, j) for i, j in zip(wanted, feasible, strict=True)]
    result = {}
    for detector, queries in zip(("intel", "rtdetr"), cohorts, strict=True):
        result[detector] = {
            name: dict(
                global_budget=matched_volume(queries, name, n),
                per_start=costs(
                    queries,
                    name,
                    [select(q, name, k) for q, k in zip(queries, common, strict=True)],
                ),
            )
            for name in METHODS
        }
        for item in result[detector].values():
            assert item["global_budget"]["claims"] == n
            assert item["per_start"]["claims"] == sum(common)
    return dict(
        queries=len(pairs),
        sessions=list(recordings),
        strata=comparisons,
        requested=sum(wanted),
        global_budget=n,
        matched_per_start=sum(common),
        costs=result,
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=WORK / "study")
    p.add_argument("--alternative", type=Path, default=WORK / "study-rt")
    p.add_argument("--policy", type=Path, default=WORK / "policy")
    p.add_argument("--rt-policy", type=Path, default=WORK / "policy-rt")
    p.add_argument("--panels", nargs="+", choices=tuple(PANELS), required=True)
    p.add_argument("--out", type=Path, default=WORK / "detector-pairs")
    a = p.parse_args()
    for label in a.panels:
        for layout in LAYOUT:
            data = panel((a.run, a.alternative), (a.policy, a.rt_policy), PANELS[label], layout)
            store_json(a.out / f"{label}_{layout}.json", data)
            print(
                label,
                layout,
                data["global_budget"],
                {k: v["listwise"]["global_budget"]["correct"] for k, v in data["costs"].items()},
                flush=True,
            )


if __name__ == "__main__":
    main()

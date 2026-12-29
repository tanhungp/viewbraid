"""Paired person sensitivity and longest shared failure spans without exporting identities."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from mtmc.evaluate import runs
from mtmc.runtime import LAYOUT, WORK, store_json
from mtmc.scoring import BASE, FINAL

from .metrics import Case, Cutoffs, decisions
from .policy import apply
from .study import PANELS, load_cases

METHODS = (BASE, FINAL, "association", "diffusion", "listwise", "trajectory")


def sensitivity(rows: list[Case], name: str, reference: str = BASE) -> dict:
    """Collapse starts by participant before measuring pair influence."""
    sums: dict[int, np.ndarray] = defaultdict(lambda: np.zeros(3, dtype=int))
    gains = losses = perfect = recoverable = 0
    for q in rows:
        active, visible, possible = q["truth"][:3]
        eligible = active & visible
        left = (q[reference][0] == 1) & eligible
        right = (q[name][0] == 1) & eligible
        gains += int((right & ~left).sum())
        losses += int((left & ~right).sum())
        if eligible.any():
            perfect += int(np.all(right[eligible]))
            recoverable += int(np.all(possible[eligible]))
            sums[int(q["meta"][0])] += [int(x.sum()) for x in (eligible, left, right)]
    if not sums:
        return {}
    by_key = np.stack(list(sums.values()))
    n, a, b = by_key.T
    assert b.sum() - a.sum() == gains - losses
    leave_out = []
    if len(sums) > 1:
        size, x, y = (by_key.sum(0) - by_key).T
        leave_out = np.round(100 * (y - x) / size, 3).tolist()
    return dict(
        keys=len(sums),
        gained_seconds=gains,
        lost_seconds=losses,
        keys_better=int((b > a).sum()),
        keys_equal=int((b == a).sum()),
        keys_worse=int((b < a).sum()),
        key_mean_delta_pp=round(float(np.mean(100 * (b - a) / n)), 3),
        leave_one_key_out_pp=[min(leave_out), max(leave_out)] if leave_out else None,
        all_visible_recoverable_starts=recoverable,
        all_visible_correct_starts=perfect,
    )


def worst(rows: list[Case], name: str, cut: float, same_rival: bool) -> tuple[Case, slice] | None:
    """Find one maximum run. Input order resolves ties. A seed breaks every run."""
    best = None
    length = 0
    for q in rows:
        returned = decisions(q, name, cut)
        if same_rival:
            ids = np.where(returned, q["rival_" + name], -1)
            edges = np.r_[0, np.flatnonzero(np.diff(ids)) + 1, len(ids)]
            keep = ids[edges[:-1]] >= 0
            starts, ends = edges[:-1][keep], edges[1:][keep]
        else:
            starts, ends = runs(returned & (q[name][0] != 1))
        for start, end in zip(starts, ends, strict=True):
            if end - start > length:
                best = q, slice(start, end)
                length = end - start
    return best


def spanned(rows: list[Case], cuts: Cutoffs, ref: str, same_rival: bool) -> dict | None:
    """Compare all methods on the identical challenging region of one request."""
    match = worst(rows, ref, cuts[ref]["balanced"], same_rival)
    if match is None:
        return None
    q, period = match
    active, visible, measured = q["truth"][:3, period]
    assert active.all()
    outcomes = {}
    for name in cuts:
        mask = decisions(q, name, cuts[name]["balanced"])[period]
        ranks = q[name][0, period]
        ids = q["rival_" + name][period]
        correct = mask & (ranks == 1)
        rival = mask & (ids >= 0)
        outcomes[name] = dict(
            top1=int((ranks == 1).sum()),
            top5=int((ranks <= 5).sum()),
            claims=int(mask.sum()),
            correct=int(correct.sum()),
            unknown=int((~mask).sum()),
            rival=int(rival.sum()),
            same_as_reference_rival=int((rival & (ids == q["rival_" + ref][period])).sum()),
            unmatched=int((mask & ~rival & ~correct).sum()),
        )
    return dict(
        recording=str(q["recording"]),
        seconds=len(active),
        visible=int(visible.sum()),
        possible=int(measured.sum()),
        outcomes=outcomes,
    )


def report(rows: list[Case], cuts: Cutoffs) -> dict:
    return {
        name: dict(
            sensitivity=sensitivity(rows, name),
            longest_wrong=spanned(rows, cuts, name, False),
            longest_single_rival=spanned(rows, cuts, name, True),
        )
        for name in cuts
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=WORK / "study")
    p.add_argument("--policy", type=Path, default=WORK / "policy")
    p.add_argument("--panels", nargs="+", choices=tuple(PANELS), required=True)
    p.add_argument("--out", type=Path, default=WORK / "drift")
    a = p.parse_args()
    for layout in LAYOUT:
        cfg = json.loads((a.policy / f"{layout}.json").read_text())
        for label in a.panels:
            rows = []
            for s in PANELS[label]:
                meta, trials = load_cases(a.run, s, layout)
                if meta["settings"] != cfg["settings"] or layout != cfg["layout"]:
                    raise ValueError("Mismatched measurements or calibration")
                rows.extend(trials)
            apply(rows, METHODS, cfg["confidence"])
            results = report(rows, {name: cfg["cutoffs"][name] for name in METHODS})
            store_json(a.out / f"{label}_{layout}.json", results)
            print(label, layout, results["listwise"]["sensitivity"], flush=True)


if __name__ == "__main__":
    main()

"""Compare every retained rough start with the frozen handover replay on the same machine."""

import argparse
import json
from pathlib import Path

import numpy as np

from mtmc.runtime import JOBS, WORK, store_json
from mtmc.scoring import METHODS

from .metrics import Case
from .study import load_cases


def verify(rows: list[Case], original: list[Case]) -> dict:
    if not rows or len(rows) != len(original):
        raise ValueError("Different query population")
    errors = dict.fromkeys(METHODS, 0.0)
    seconds = 0
    for trial, baseline in zip(rows, original, strict=True):
        for name in ("meta", "box", "truth"):
            np.testing.assert_array_equal(trial[name], baseline[name])
        seconds += int(trial["truth"][0].sum())
        for name in METHODS:
            a, b = trial[name], baseline[name]
            np.testing.assert_array_equal(a[[0, 2, 3]], b[[0, 2, 3]])
            np.testing.assert_allclose(a[1], b[1], atol=1e-7, rtol=1e-6)
            errors[name] = max(errors[name], float(np.abs(a[1] - b[1]).max()))
    return dict(
        queries=len(rows),
        elapsed=seconds,
        choices_equal=True,
        maximum_absolute_score_differences=errors,
    )


def replay(run: Path, frozen: Path) -> dict:
    checks = {}
    for s, layout in JOBS[1:]:
        meta, rows = load_cases(run, s, layout)
        if meta["excluded"]:
            raise ValueError("A release start was excluded")
        root = frozen / f"{s}_{layout}"
        original = []
        for group, file in json.loads((root / "trials.json").read_text()):
            if group == "draw":
                with np.load(root / file, allow_pickle=False) as f:
                    original.append(dict(f))
        checks[f"{s}_{layout}"] = verify(rows, original)
    return checks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=WORK / "study")
    parser.add_argument("--frozen", type=Path, default=WORK)
    parser.add_argument("--out", type=Path, default=WORK / "panel-checks.json")
    args = parser.parse_args()
    checks = replay(args.run, args.frozen)
    store_json(args.out, checks)
    for label, result in checks.items():
        print(
            label, result["queries"], result["elapsed"], "all six rankings and selected boxes agree"
        )


if __name__ == "__main__":
    main()

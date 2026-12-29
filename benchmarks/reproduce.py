"""Compare a local frozen replay to the published Linux release, including all panels."""

import argparse
import csv
import hashlib
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path

from mtmc.runtime import WORK, store_json

PUBLISHED = Path(__file__).resolve().parent / "published"
KEY = ("panel", "selection", "method")
FILES = ("metrics.json", "summary.csv", "overlap.json", "paths.json")


def rows(folder: Path) -> dict[tuple, dict]:
    with (folder / "summary.csv").open(newline="") as f:
        records = list(csv.DictReader(f))
    result = {tuple(row[k] for k in KEY): row for row in records}
    if len(result) != len(records):
        raise ValueError("Duplicate aggregate panel")
    return result


def compare_rows(reference: dict, local: dict) -> dict:
    if reference.keys() != local.keys():
        raise ValueError("Different comparison population")
    changes = {}
    enrolled: dict[str, dict[str, list[str]]] = {}
    maximum = 0.0
    column_changes: dict[str, int] = {}
    for k, expected in reference.items():
        measured = local[k]
        if expected.keys() != measured.keys():
            raise ValueError("Different metrics")
        for key in ("queries", "elapsed", "visible"):
            if expected[key] != measured[key]:
                # "click" is the detection-conditioned subset of the full fallback
                # population. Treat a changed denominator as a finding, never as a
                # ranking comparison. All full cohorts must match exactly.
                if k[1] != "click":
                    raise ValueError(f"Protocol denominator changed for {k} {key}")
                panel = enrolled.setdefault(k[0], {})
                pair = [expected[key], measured[key]]
                if panel.setdefault(key, pair) != pair:
                    raise ValueError(f"Inconsistent enrollment between methods for {k[0]}")
        diff = {name: [v, measured[name]] for name, v in expected.items() if v != measured[name]}
        if diff:
            changes["/".join(k)] = diff
            for col in diff:
                column_changes[col] = column_changes.get(col, 0) + 1
            if "top1_pct" in diff and k[1] in ("draw", "midpoint"):
                x, y = map(float, diff["top1_pct"])
                maximum = max(maximum, abs(x - y))
    totals = [
        local[p, g, "gallery10"]
        for p in ("four", "seven", "transfer")
        for g in ("draw", "midpoint", "fallback")
    ]
    return dict(
        queries=sum(int(r["queries"]) for r in totals),
        elapsed=sum(int(r["elapsed"]) for r in totals),
        rows=len(reference),
        changed_rows=len(changes),
        max_top1_delta_pp=round(maximum, 3),
        max_top1_selections=["draw", "midpoint"],
        selectable_denominator_changes=enrolled,
        exact_aggregate_replay=not bool(changes),
        column_changes=column_changes,
        changes=changes,
    )


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def compare(local: Path) -> dict:
    published = rows(PUBLISHED)
    measured = rows(local)
    summary = compare_rows(published, measured)
    versions = {k: version(k) for k in ("openvino", "Pillow", "numpy", "scipy", "scikit-learn")}
    versions.update(
        python=platform.python_version(),
        arch=platform.machine(),
        os=platform.system(),
        ffmpeg=subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0],
    )
    files = {}
    for name in FILES:
        a, b = digest(PUBLISHED / name), digest(local / name)
        files[name] = dict(published=a, local=b, byte_equal=a == b)
    main = {}
    for key, row in published.items():
        if key[:2] == ("seven", "draw"):
            main[key[-1]] = {
                k: [row[k], measured[key][k]]
                for k in (
                    "visible",
                    "possible",
                    "top1",
                    "top3",
                    "top5",
                    "accepted",
                    "wrong",
                    "rival",
                    "longest_rival",
                    "top1_pct",
                )
            }
    return dict(versions=versions, files=files, seven_draw=main, comparison=summary)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=Path, default=WORK / "results")
    parser.add_argument("--out", type=Path, default=WORK / "replay.json")
    args = parser.parse_args()
    result = compare(args.local)
    store_json(args.out, result)
    print({k: v for k, v in result["comparison"].items() if k not in ("changes", "column_changes")})
    print(result["seven_draw"]["gallery10"])


if __name__ == "__main__":
    main()

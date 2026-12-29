"""Run the paired, annotation-only benchmark. The reserved split requires a clean, named commit."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from mtmc.evaluate import compare, paired, pct, stats
from mtmc.runtime import store_json
from mtmc.scoring import top

from .metrics import Case, costs, decisions, matched_per_query
from .smartspaces import DEV, HOLDOUT, REVISION, ROOT, Gap, Labels, load, screen

MIN_HEIGHT = 96
GATE_M = 2.0
CUTOFF = 1 / (1 + GATE_M)
REFERENCE = "fixed"
CANDIDATE = "rolling"


def controls(xy: np.ndarray, valid: np.ndarray, seed: np.ndarray) -> dict[str, np.ndarray]:
    """No labels, reference locations or future evidence. Larger scores mean closer points."""
    fixed = 1 / (1 + np.linalg.norm(xy - seed, axis=2))
    rolling = np.zeros_like(fixed)
    point = seed
    for t in np.flatnonzero(valid.any(1)):
        rolling[t] = 1 / (1 + np.linalg.norm(xy[t] - point, axis=1))
        index = int(np.argmax(np.where(valid[t], rolling[t], -np.inf)))
        if rolling[t, index] >= CUTOFF:
            point = xy[t, index]
    return {REFERENCE: fixed, CANDIDATE: rolling}


def queries(data: Labels) -> dict[int, Case]:
    """One forward trial per sampled identity. Grade the same candidates for both controls."""
    cases = {}
    for pid, views in enumerate(data.views[:, data.ticks]):
        visible = views != 0
        if not visible.any():
            continue
        start = int(visible.argmax())
        chosen = int(np.where(data.person[start] == pid, data.area[start], -1).argmax())
        source = data.camera[start, chosen]
        active = np.arange(len(views)) > start
        valid = active[:, None] & (data.height >= MIN_HEIGHT)
        xy = np.where(valid[:, :, None], data.xy, 0.0)
        scores = controls(xy, valid, data.xy[start, chosen])
        possible = (valid & (data.person == pid)).any(1)
        away = visible & ((views & (1 << source)) == 0)
        q: Case = dict(
            meta=np.array([pid, data.ticks[start], start, source, 1]),
            truth=np.stack([active, visible, possible, away]),
            omitted=np.zeros_like(active),
        )
        for method, values in scores.items():
            if values.shape != valid.shape or not np.isfinite(values[valid]).all():
                raise ValueError(f"Invalid scores from {method}")
            ix, confidence = top(values, valid)
            who = np.where(ix >= 0, np.take_along_axis(data.person, ix, axis=1), -1)
            hit = who == pid
            rank = np.where(hit.any(axis=1), 1 + hit.argmax(axis=1), 99)
            rival = (who[:, 0] >= 0) & ~hit[:, 0]
            q[method] = np.stack([rank, confidence, ix[:, 0], rival])
            q["rival_" + method] = np.where(rival, who[:, 0], -1)
        cases[pid] = q
    return cases


def returns(cases: dict[int, Case], ticks: np.ndarray, gaps: list[Gap]) -> dict:
    """Five report instants on or after each native arrival, with no resets or padding."""
    rows = []
    for g in gaps:
        q = cases.get(g.person)
        if q is None or ticks[int(q["meta"][2])] > g.departure:
            continue
        start = int(ticks.searchsorted(g.arrival))
        window = slice(start, start + 5)
        active, visible, possible = q["truth"][:3, window]
        if len(active) != 5 or not active.all():
            raise ValueError("Incomplete follow-up")
        row = dict(person=g.person, visible=visible.any(), possible=possible.any())
        for method in (REFERENCE, CANDIDATE):
            hit = q[method][0, window] == 1
            accepted = hit & decisions(q, method, CUTOFF)[window]
            row[method + "_top1"] = hit.any()
            row[method + "_accepted"] = accepted.any()
            row[method + "_stable2"] = (accepted[:-1] & accepted[1:]).any()
        rows.append(row)
    comparison = paired(
        [
            (r["person"], 1, int(r[REFERENCE + "_accepted"]), int(r[CANDIDATE + "_accepted"]))
            for r in rows
        ]
    )
    fields = ["visible", "possible"] + [
        f"{m}_{k}" for m in (REFERENCE, CANDIDATE) for k in ("top1", "accepted", "stable2")
    ]
    counts = {k: int(sum(r[k] for r in rows)) for k in fields}
    return dict(
        episodes=len(rows),
        identities=len({r["person"] for r in rows}),
        **counts,
        accepted_delta_pp=comparison["delta_pp"] if comparison else None,
        interval_pp=comparison["interval_pp"] if comparison else None,
    )


def evaluate(data: Labels) -> dict:
    coverage, gaps = screen(data.views, data.audit["cameras"])
    by_id = queries(data)
    cases = list(by_id.values())
    if not cases:
        raise ValueError("No labelled starts")
    methods = {}
    for name in (REFERENCE, CANDIDATE):
        masks = [decisions(q, name, CUTOFF) for q in cases]
        s = stats(cases, name, dict(balanced=CUTOFF, strict=CUTOFF))
        served = costs(cases, name, masks)
        methods[name] = dict(
            top1=s["top1"],
            top1_pct=s["top1_pct"],
            top1_given_proposal_pct=pct(s["top1"], s["possible"]),
            other_view_top1=s["elsewhere_correct"],
            other_view_top1_pct=s["other_top1_pct"],
            intact10=s["intact"],
            intact10_pct=s["intact10_pct"],
            accepted_intact10=s["verified"],
            accepted_intact10_pct=s["verified10_pct"],
            lost_labelled=s["visible"] - s["correct"],
            missed_despite_proposal=s["possible"] - s["correct"],
            ranking_misses=s["possible"] - s["top1"],
            withheld_correct_first=s["top1"] - s["correct"],
            policy=served,
            matched_per_query=matched_per_query(cases, name, REFERENCE, CUTOFF),
        )
    return dict(
        audit=data.audit,
        gaps=coverage,
        starts=len(cases),
        no_start=len(data.views) - len(cases),
        no_labelled_followup=sum(not (q["truth"][0] & q["truth"][1]).any() for q in cases),
        elapsed=s["elapsed"],
        labelled=s["visible"],
        only_other_views=s["outside"],
        with_proposal=s["possible"],
        missing_proposal=s["visible"] - s["possible"],
        proposal_coverage_pct=s["ceiling_pct"],
        ten_second_windows=s["windows"],
        methods=methods,
        paired_top1=compare(cases, REFERENCE, CANDIDATE),
        paired_other_views=compare(cases, REFERENCE, CANDIDATE, "other"),
        returns=returns(by_id, data.ticks, gaps),
        never_covisible_returns=returns(by_id, data.ticks, [g for g in gaps if g.never_covisible]),
        stable_never_covisible_returns=returns(
            by_id, data.ticks, [g for g in gaps if g.never_covisible and g.stable_5s]
        ),
    )


def run(split: str, download: bool, lock: str | None, root: Path = ROOT) -> dict:
    """Guard the entire reserved set before verifying, fetching or reading any labels."""
    if split not in ("dev", "holdout"):
        raise ValueError("Unknown split")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"]))
    receipt = root / "holdout.commit"
    if split == "holdout":
        if lock != commit or dirty:
            raise ValueError(
                "Holdout requires --locked-commit with the full SHA of a clean checkout"
            )
        if receipt.exists() and receipt.read_text().strip() != commit:
            raise ValueError("This holdout has already been opened at a different commit")
    elif lock is not None:
        raise ValueError("--locked-commit applies only to holdout")
    simulations = DEV if split == "dev" else HOLDOUT
    paths = {s.scene: s.inputs(root, download) for s in simulations}
    if split == "holdout" and not receipt.exists():
        with receipt.open("x") as f:
            f.write(commit + "\n")
    results = {scene: evaluate(load(*files)) for scene, files in paths.items()}
    return dict(
        split=split,
        commit=commit,
        dirty=dirty,
        source_revision=REVISION,
        inputs="synthetic annotation boxes only",
        min_height_px=MIN_HEIGHT,
        gate_m=GATE_M,
        scenes=results,
    )


def measured() -> None:
    """Replay the real, previously seen historical panel using the existing compact CLI."""
    cache = Path(os.environ.get("MTMC_CACHE", ".local/rtdetr"))
    if not cache.is_dir():
        raise FileNotFoundError("Missing RT report cache. See docs/replicate-study.md.")
    # The benchmark reads MTMC_CACHE at import time. Keep the subprocess independent.
    out = ROOT / "replay"
    cmd = [
        sys.executable,
        "-m",
        "benchmarks.primary",
        "--panel",
        "historical",
        "--detector",
        "rtdetr",
        "--out",
        str(out),
    ]
    subprocess.run(cmd, env=dict(os.environ, MTMC_CACHE=str(cache.resolve())), check=True)
    path = out / "historical_seven_rtdetr.json"
    rows = json.loads(path.read_text())["methods"]
    for method in ("gallery10", "association"):
        print_row(method, rows[method]["policy"], rows[method]["matched_per_query"])
    print("Association minus gallery in pp", rows["association"]["paired"])
    print("Historical replay", path)


def print_row(name: str, policy: dict, matched: dict) -> None:
    print(
        f"  {name}   claims {policy['claims']}   correct {policy['correct']}   "
        f"rival {policy['rival']}   longest same rival {policy['longest_same_rival']} s   "
        f"matched rival {matched['rival']}/{matched['claims']}"
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "split",
        choices=("dev", "holdout", "measured"),
        help="dev and holdout use synthetic labels. measured replays historical CHIRLA from the RT cache.",
    )
    p.add_argument(
        "--download",
        action="store_true",
        help="Fetch missing or invalid pinned labels and calibration",
    )
    p.add_argument("--locked-commit", help="Full Git commit frozen before opening holdout")
    a = p.parse_args()
    try:
        if a.split == "measured":
            if a.download or a.locked_commit:
                p.error("The historical replay uses only the existing RT cache")
            measured()
            return
        result = run(a.split, a.download, a.locked_commit)
    except (FileNotFoundError, ValueError, subprocess.CalledProcessError) as e:
        p.error(str(e))
    path = ROOT / f"{a.split}.json"
    store_json(path, result)
    print("Synthetic geometry controls. No video, detector or appearance features.")
    for scene, r in result["scenes"].items():
        g = r["gaps"]
        print(
            f"{scene}   {r['starts']} starts   proposals {r['with_proposal']}/{r['labelled']}   "
            f"disjoint gaps with follow-up {g['complete_disjoint_2s']}   "
            f"never co-visible {g['never_covisible']}"
        )
        for name, row in r["methods"].items():
            events = r["returns"]
            print(
                f"  {name}   top1 {row['top1']}/{r['labelled']}   "
                f"intact10 {row['intact10']}/{r['ten_second_windows']}   "
                f"accepted within 5 s {events[name + '_accepted']}/{events['episodes']}"
            )
            print_row(name, row["policy"], row["matched_per_query"])
        print("  Rolling minus fixed in pp", r["paired_top1"])
    print("Aggregate report", path)


if __name__ == "__main__":
    main()

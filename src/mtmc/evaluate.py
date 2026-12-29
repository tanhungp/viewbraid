"""Outcome measures for a single box selected anywhere in a recording.

Denominators use all reporting times other than the seed, including seconds with
no usable detection. Metrics are paired by query. No threshold is chosen here.
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from .benchmark import recordings
from .runtime import WORK, store_json
from .scoring import BASE, FINAL, METHODS

PANELS = {
    "four": (("025", "four"), ("026", "four")),
    "seven": (("025", "seven"), ("026", "seven")),
    "transfer": (("024", "four"),),
}
GROUPS = ("draw", "click", "midpoint", "fallback")


def pct(n, d):
    return round(100.0 * int(n) / int(d), 3) if d else None


def cohort(trials, key):
    if key == "fallback":
        return [q for g, q in trials if g == "click"]
    return [q for g, q in trials if g == key and q["meta"][-1]]


def runs(x):
    edges = np.diff(np.r_[False, x, False].astype(int))
    return np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)


def paired(rows):
    """Resample participant keys with replacement, retaining all their queries."""
    rows = [row for row in rows if row[1]]
    ids = sorted({int(row[0]) for row in rows})
    if not ids:
        return None
    per_id = np.array([[sum(r[i] for r in rows if r[0] == p) for i in (1, 2, 3)] for p in ids])
    b = np.random.default_rng(5621).integers(len(ids), size=(10000, len(ids)))
    v = per_id[b].sum(1)
    n, before, after = per_id.sum(0)
    return dict(
        keys=len(ids),
        queries=len(rows),
        seconds=int(n),
        delta_pp=round(100 * float(after - before) / n, 3),
        interval_pp=np.round(
            np.quantile(100 * (v[:, 2] - v[:, 1]) / v[:, 0], [0.025, 0.975]), 3
        ).tolist(),
        mean_query_pp=round(100 * float(np.mean([(a - b) / n for _, n, b, a in rows])), 3),
        better=sum(int(a > b) for _, _, b, a in rows),
        worse=sum(int(a < b) for _, _, b, a in rows),
    )


def report_mask(q, subset):
    active, vis, available, away = q["truth"]
    age = np.arange(len(active)) - q["meta"][2]
    if subset == "review":
        t = q["review_status"][0]
        return active & ((t < 0) | (np.abs(np.arange(len(active)) - t) > 5))
    return (
        active
        & {
            "all": True,
            "earlier": age < 0,
            "later": age > 0,
            "other": away,
            "distant": np.abs(age) > 30,
            "detected": available,
        }[subset]
    )


def compare(qs, left, right, subset="all"):
    rows = []
    for q in qs:
        m = report_mask(q, subset) & q["truth"][1]
        rows.append(
            (q["meta"][0], m.sum(), (q[left][0, m] == 1).sum(), (q[right][0, m] == 1).sum())
        )
    return paired(rows)


def stats(qs, method, cut, subset="all"):
    n: Counter[str] = Counter()
    collected = []
    for q in qs:
        take = report_mask(q, subset)
        _, visible, available, away = q["truth"]
        rank, score, idx, rival = q[method]
        assert (rank[~visible] == 99).all() and (rank[~available] == 99).all()
        ok = take & (idx >= 0)
        hit = take & (rank == 1)
        claimed = ok & (score >= cut["balanced"])
        strict = ok & (score >= cut["strict"])
        assert not np.any(hit & ~ok)
        for k, valid in dict(
            elapsed=take,
            visible=take & visible,
            possible=take & available,
            outside=take & away,
            elsewhere_correct=hit & away,
            top1=hit,
            top3=take & (rank <= 3),
            top5=take & (rank <= 5),
            accepted=claimed,
            correct=hit & claimed,
            wrong=claimed & ~hit,
            rival=claimed & (rival > 0),
            blind=take & ~visible,
            blind_claims=claimed & ~visible,
            strict=strict,
            strict_correct=strict & hit,
        ).items():
            n[k] += int(valid.sum())
        a, b = runs(claimed & ~hit)
        n["wrong_streaks_5"] += int(((b - a) >= 5).sum())
        n["longest_wrong"] = max(n["longest_wrong"], int((b - a).max(initial=0)))
        a, b = runs(claimed & (rival > 0))
        n["rival_streaks_5"] += int(((b - a) >= 5).sum())
        n["longest_rival"] = max(n["longest_rival"], int((b - a).max(initial=0)))
        # A span must lie entirely within one side of the query and be fully visible.
        for k, window in [
            ("windows", take & visible),
            ("intact", hit),
            ("verified", hit & claimed),
        ]:
            a, b = runs(window)
            n[k] += int(np.maximum(b - a - 9, 0).sum())
        collected.append(np.stack((score[ok], hit[ok])))
    pool = np.concatenate(collected, axis=1)
    wanted = n["elapsed"] // 2
    chosen = np.argsort(-pool[0], kind="stable")[:wanted]
    return dict(
        queries=len(qs),
        **dict(n),
        top1_pct=pct(n["top1"], n["visible"]),
        top3_pct=pct(n["top3"], n["visible"]),
        top5_pct=pct(n["top5"], n["visible"]),
        ceiling_pct=pct(n["possible"], n["visible"]),
        other_top1_pct=pct(n["elsewhere_correct"], n["outside"]),
        precision_pct=pct(n["correct"], n["accepted"]),
        correct_elapsed_pct=pct(n["correct"], n["elapsed"]),
        incorrect_elapsed_pct=pct(n["wrong"], n["elapsed"]),
        withheld_pct=pct(n["elapsed"] - n["accepted"], n["elapsed"]),
        accepted_visible_pct=pct(n["correct"], n["visible"]),
        blind_claim_pct=pct(n["blind_claims"], n["blind"]),
        strict_precision_pct=pct(n["strict_correct"], n["strict"]),
        strict_correct_elapsed_pct=pct(n["strict_correct"], n["elapsed"]),
        intact10_pct=pct(n["intact"], n["windows"]),
        verified10_pct=pct(n["verified"], n["windows"]),
        half_n=int(len(chosen)),
        half_wanted=wanted,
        half_precision_pct=pct(pool[1, chosen].sum(), len(chosen)),
    )


def events(q, reference_cut, reference=BASE):
    """Outward from the seed. Use BASE for shared windows or a method for its own mistakes."""
    active, visible, *_ = q["truth"]
    _, score, idx, rival = q[reference]
    error = (rival > 0) & (score >= reference_cut) & (idx >= 0)
    t0 = q["meta"][2]
    for order in (np.arange(t0 - 1, -1, -1), np.arange(t0 + 1, len(active))):
        v = np.r_[True, visible[order]]
        starts, ends = runs(~v)
        for a, b in zip(starts, ends):
            # Index b is the return on the timeline including the seed.
            if b - a >= 2 and b + 5 <= len(v):
                yield "return", order[b - 1 : b + 4]
        for i in runs(error[order])[0]:
            slots = order[i + 1 : i + 6]
            if len(slots) == 5 and visible[slots].any():
                yield "error", slots


def recovery(qs, method, cut, reference_cut):
    count = Counter(
        {
            kind + "_" + k: 0
            for kind in ("return", "error", "own_error")
            for k in ("n", "first", "any5", "top5_any5", "accepted5", "stable2")
        }
    )
    for q in qs:
        windows = list(events(q, reference_cut))
        windows.extend(("own_error", ix) for kind, ix in events(q, cut, method) if kind == "error")
        for kind, ix in windows:
            rank, confidence, idx, _ = q[method][:, ix]
            h = rank == 1
            ok = h & (confidence >= cut) & (idx >= 0)
            count[kind + "_n"] += 1
            for desc, x in [
                ("first", h[0]),
                ("any5", h.any()),
                ("top5_any5", (rank <= 5).any()),
                ("accepted5", ok.any()),
                ("stable2", np.any(ok[1:] & ok[:-1])),
            ]:
                count[kind + "_" + desc] += int(x)
    return dict(count)


def validate(qs):
    for q in qs:
        active, visible, possible, away = q["truth"]
        assert active.sum() == len(active) - 1 and not active[q["meta"][2]]
        assert not np.any((possible | away) & ~visible)
        for method in METHODS:
            assert not np.any(q[method][2, ~active] >= 0)
            assert np.array_equal(q[method][2] >= 0, q[BASE][2] >= 0)
        assert np.array_equal(q[FINAL][2], q["offers"][:, 0])


def compute(jobs, cfg):
    trials = [(g, q) for s, layout in jobs for g, q in recordings(s, layout)]
    requested = cohort(trials, "fallback")
    validate([q for _, q in trials])
    report: dict[str, Any] = {
        "enrolment": {
            "attempted": len(requested),
            "selectable": len(cohort(trials, "click")),
            "failed_visible": int(
                sum((q["truth"][0] & q["truth"][1]).sum() for q in requested if not q["meta"][-1])
            ),
        }
    }
    for group in GROUPS:
        qs = cohort(trials, group)
        if not qs:
            continue
        result = {}
        for m in METHODS:
            row = stats(qs, m, cfg[m])
            if group == "click":
                row["attempted_top1_pct"] = pct(
                    row["top1"], row["visible"] + report["enrolment"]["failed_visible"]
                )
            result[m] = row
        obj = {
            "all": result,
            "paired": {
                a + "_vs_" + b: compare(qs, b, a)
                for a, b in [
                    ("consensus", BASE),
                    (FINAL, BASE),
                    (FINAL, "gallery5"),
                    (FINAL, "cosine"),
                    (FINAL, "consensus"),
                    (BASE, "cosine"),
                ]
            },
            "recovery": {
                m: recovery(qs, m, cfg[m]["balanced"], cfg[BASE]["balanced"]) for m in METHODS
            },
        }
        if group in ("draw", "click"):
            for subset in ["earlier", "later", "other", "distant", "detected"]:
                obj[subset] = {m: stats(qs, m, cfg[m], subset) for m in METHODS}
            obj["paired_other"] = compare(qs, BASE, FINAL, "other")
        if group == "draw" and all("assisted" in q for q in qs):
            obj["review"] = dict(
                asked=sum(int(q["review_status"][0] >= 0) for q in qs),
                confirmed=sum(int(q["review_status"][1]) for q in qs),
                unassisted=stats(qs, FINAL, cfg[FINAL], "review"),
                assisted=stats(qs, "assisted", cfg[FINAL], "review"),
                paired=compare(qs, FINAL, "assisted", "review"),
            )
        report[group] = obj
    return report


def publish(out, panels=PANELS):
    cfg = json.loads((WORK / "models/cutoffs.json").read_text())
    data = {p: compute(jobs, cfg) for p, jobs in panels.items()}
    for p, jobs in panels.items():
        if len(jobs) > 1:
            for job in jobs:
                data[f"{job[0]}_{p}"] = compute([job], cfg)
    store_json(out / "metrics.json", data)
    rows = []
    for panel, report in data.items():
        for group in GROUPS:
            if group not in report:
                continue
            for m, stats_ in report[group]["all"].items():
                rows.append(
                    dict(
                        panel=panel,
                        selection=group,
                        method=m,
                        **stats_,
                        **report[group]["recovery"][m],
                    )
                )
    columns = list(dict.fromkeys(k for r in rows for k in r))
    with (out / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print("Published", len(rows), "rows in", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=WORK / "results")
    publish(parser.parse_args().out)

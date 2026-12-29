"""Post-run audit. Change only the label-to-detection overlap used for scoring."""

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from .benchmark import recordings
from .evaluate import PANELS, pct, runs
from .runtime import LAYOUT, WORK, store_json
from .scene import Scene, iou
from .scoring import METHODS


def rematch(sc, threshold):
    out = np.full_like(sc.who, -2)
    for t in range(sc.T):
        for cam in sc.cams:
            ids = np.flatnonzero(sc.obs.cam[t] == cam)
            if not len(ids):
                continue
            out[t, ids] = -1
            labels = [(p, b) for p, c, b, _ in sc.labels[t] if c == cam]
            if not labels:
                continue
            target = np.stack([b for p, b in labels])
            u = iou(sc.obs.box[t, ids], target)
            ii, jj = linear_sum_assignment(-(u + (u >= threshold) * 100))
            for a, b in zip(ii, jj):
                if u[a, b] >= threshold:
                    out[t, ids[a]] = labels[b][0]
    return out


def audit(jobs, cfg):
    stats: dict[str, dict[str, Any]] = {key: Counter() for key in METHODS}
    worst: dict[str, dict[str, Any]] = {key: dict(seconds=0) for key in METHODS}
    for s, layout in jobs:
        sc = Scene(s, LAYOUT[layout])
        maps = {k: rematch(sc, k / 100) for k in (30, 50, 70)}
        np.testing.assert_array_equal(maps[50], sc.who)
        t = np.arange(sc.T)
        for kind, q in recordings(s, layout):
            if kind != "draw":
                continue
            p = q["meta"][0]
            visible = q["truth"][0] & q["truth"][1]
            for m in METHODS:
                z = stats[m]
                rank, score, idx, rival = q[m]
                j = idx.astype(int)
                active = (idx >= 0) & q["truth"][0]
                claimed = active & (score >= cfg[m]["balanced"])
                z["visible"] += int(visible.sum())
                by = {}
                for k, who in maps.items():
                    hit = active & (who[t, j] == p)
                    by[k] = hit
                    z[f"possible_{k}"] += int((((who == p).any(1)) & visible).sum())
                    z[f"hits_{k}"] += int(hit.sum())
                    z[f"returned_hits_{k}"] += int((claimed & hit).sum())
                    if k == 50:
                        assert np.array_equal(hit, rank == 1)
                wrong = claimed & ~by[50]
                other = wrong & (rival > 0)
                loose = (wrong & ~other) & by[30]
                rest = wrong & ~(other | loose)
                z["accepted"] += int(claimed.sum())
                z["wrong"] += int(wrong.sum())
                z["rival"] += int(other.sum())
                z["unmatched_recovered_30"] += int(loose.sum())
                z["remaining_unmatched"] += int(rest.sum())
                a, b = runs(wrong)
                for x, y in zip(a, b):
                    if y - x > worst[m]["seconds"]:
                        target = sc.truth(p)[t, sc.obs.cam[t, j]][x:y]
                        best = []
                        heights = []
                        areas = []
                        containment = []
                        for h in range(x, y):
                            c = sc.obs.cam[h, j[h]]
                            gt = [bb for pid, cam, bb, _ in sc.labels[h] if pid == p and cam == c]
                            if gt:
                                det = sc.obs.box[h, j[h]]
                                ref = gt[iou(det[None], np.array(gt))[0].argmax()]
                                heights.append((det[3] - det[1]) / (ref[3] - ref[1]))
                                area_a = np.prod(det[2:] - det[:2])
                                area_b = np.prod(ref[2:] - ref[:2])
                                areas.append(area_a / area_b)
                                inter = np.maximum(
                                    0, np.minimum(det[2:], ref[2:]) - np.maximum(det[:2], ref[:2])
                                )
                                containment.append(np.prod(inter) / min(area_a, area_b))
                            best.append(
                                float(iou(sc.obs.box[h, j[h]][None], np.array(gt))[0].max())
                                if gt
                                else 0
                            )
                        worst[m] = dict(
                            recording=s,
                            seconds=int(y - x),
                            same_view=int(target.sum()),
                            median_height_ratio=round(float(np.median(heights)), 3)
                            if heights
                            else None,
                            median_area_ratio=round(float(np.median(areas)), 3) if areas else None,
                            median_contained=round(float(np.median(containment)), 3)
                            if containment
                            else None,
                            median_iou=round(float(np.median(best)), 3),
                            rival=int(other[x:y].sum()),
                            unmatched_recovered_30=int(loose[x:y].sum()),
                            remaining_unmatched=int(rest[x:y].sum()),
                        )
    for m, z in stats.items():
        for k in (30, 50, 70):
            z[f"ceiling_{k}_pct"] = pct(z[f"possible_{k}"], z["visible"])
            z[f"top1_{k}_pct"] = pct(z[f"hits_{k}"], z["visible"])
            z[f"precision_{k}_pct"] = pct(z[f"returned_hits_{k}"], z["accepted"])
        assert z["wrong"] == z["rival"] + z["unmatched_recovered_30"] + z["remaining_unmatched"]
        z["longest"] = worst[m]
    return stats


def publish(out):
    cfg = json.loads((WORK / "models/cutoffs.json").read_text())
    rows = {name: audit(jobs, cfg) for name, jobs in PANELS.items()}
    store_json(out / "overlap.json", rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=WORK / "results")
    publish(ap.parse_args().out)

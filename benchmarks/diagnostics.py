"""Audit localization, measurement coverage and the paired removal of three cameras."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from mtmc.audit import rematch
from mtmc.evaluate import paired, pct
from mtmc.runtime import LAYOUT, WORK, store_json
from mtmc.scene import Scene, iou

from .metrics import Case, decisions
from .policy import apply
from .study import PANELS, load_cases

RANKINGS = ("gallery10", "diffusion", "listwise")
COVERAGE = ("cosine", "generic", *RANKINGS, "diffusion_generic", "listwise_generic")
IOU = (30, 50, 70)


def align(four: Case, seven: Case) -> int:
    """The four-camera population must be nested in the seven on their shared clock."""
    for key in ("meta", "box", "recording"):
        np.testing.assert_array_equal(four[key], seven[key])
    n = min(len(four["views"]), len(seven["views"]))
    a, b = four["truth"][:, :n], seven["truth"][:, :n]
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(
        four["views"][:n, LAYOUT["four"]], seven["views"][:n, LAYOUT["four"]]
    )
    np.testing.assert_array_equal(four["omitted"][:n], b[1] & ~a[1])
    if np.any(a[1:3] & ~b[1:3]):
        raise ValueError("Inconsistent nested populations")
    return n


def coverage(rows: list[tuple[Case, Case]], methods: tuple[str, ...] = COVERAGE) -> dict:
    """Quantify help from additional views separately from a change of denominator."""
    strata: dict[str, Counter] = defaultdict(Counter)
    contrasts: dict[tuple[str, str], list] = defaultdict(list)
    dropped: Counter = Counter()
    for four, seven in rows:
        n = align(four, seven)
        dropped["four"] += four["truth"].shape[1] - n
        dropped["seven"] += seven["truth"].shape[1] - n
        on, seen, measured = four["truth"][:3, :n]
        total, possible = seven["truth"][1:3, :n]
        for key, use in {
            "any_label": total,
            "shared_label": seen,
            "extra_label_only": total & ~seen,
            "shared_measurement": measured,
            "rescued_measurement": seen & ~measured & possible,
            "missed_by_both": total & ~possible,
        }.items():
            mask = on & use
            counts = strata[key]
            num = int(mask.sum())
            counts["seconds"] += num
            counts["four_possible"] += int((mask & measured).sum())
            counts["seven_possible"] += int((mask & possible).sum())
            for name in methods:
                left = four[name][0, :n][mask] == 1
                right = seven[name][0, :n][mask] == 1
                gains = int((right & ~left).sum())
                losses = int((left & ~right).sum())
                counts[name + "_gains"] += gains
                counts[name + "_losses"] += losses
                counts[name + "_four"] += int(left.sum())
                counts[name + "_seven"] += int(right.sum())
                contrasts[key, name].append(
                    (four["meta"][0], num, int(left.sum()), int(right.sum()))
                )
    return dict(
        starts=len(rows),
        excluded_tail=dict(dropped),
        strata={
            key: dict(
                seconds=c["seconds"],
                four_possible=c["four_possible"],
                seven_possible=c["seven_possible"],
                methods={
                    name: dict(
                        gains=c[name + "_gains"],
                        losses=c[name + "_losses"],
                        four=c[name + "_four"],
                        seven=c[name + "_seven"],
                        four_pct=pct(c[name + "_four"], c["seconds"]),
                        seven_pct=pct(c[name + "_seven"], c["seconds"]),
                        seven_minus_four=paired(contrasts[key, name]),
                    )
                    for name in methods
                },
            )
            for key, c in strata.items()
        },
    )


def localization(
    sc: Scene, q: Case, method: str, maps: dict[int, np.ndarray], cutoff: float
) -> tuple[dict[int, Counter], list[tuple[float, float]]]:
    """Keep the fitted model, order and policy fixed when changing the grading IoU."""
    pid = int(q["meta"][0])
    active, visible = q["truth"][:2]
    slot = q[method][2].astype(int)
    first = active & (slot >= 0)
    chosen = decisions(q, method, cutoff)
    time = np.arange(len(slot))
    results = {}
    diagnostics = []
    for threshold, labels in maps.items():
        identity = labels[time, slot]
        hit = first & (identity == pid)
        available = (labels == pid).any(1)
        wrong = chosen & ~hit
        rival = wrong & (identity >= 0)
        unmatched = wrong & ~rival
        counts = Counter(
            visible=int((active & visible).sum()),
            possible=int((active & available).sum()),
            top1=int(hit.sum()),
            claimed=int(chosen.sum()),
            correct=int((hit & chosen).sum()),
            rival=int(rival.sum()),
            unmatched=int(unmatched.sum()),
            unlabelled=int((unmatched & ~visible).sum()),
        )
        if threshold == 50:
            np.testing.assert_array_equal(hit, q[method][0] == 1)
            np.testing.assert_array_equal(available, q["truth"][2])
            for t in np.flatnonzero(unmatched & visible):
                j = slot[t]
                camera = sc.obs.cam[t, j]
                target = [box for p, c, box, _ in sc.labels[t] if p == pid and c == camera]
                if not target:
                    continue
                box = sc.obs.box[t, j]
                overlap = iou(box[None, :], np.asarray(target))[0]
                label = target[int(np.argmax(overlap))]
                area = np.prod(box[2:] - box[:2]) / np.prod(label[2:] - label[:2])
                diagnostics.append((float(overlap.max()), float(area)))
        results[threshold] = counts
    return results, diagnostics


def diagnose(run: Path, policies: Path, recordings: tuple[str, ...]) -> dict:
    params = {k: json.loads((policies / f"{k}.json").read_text()) for k in LAYOUT}
    loc: dict[tuple[str, str, int], Counter] = defaultdict(Counter)
    cases: list[tuple[Case, Case]] = []
    ratios: dict[tuple[str, str], list] = defaultdict(list)
    for s in recordings:
        both = {}
        for layout, cfg in params.items():
            meta, rows = load_cases(run, s, layout)
            if meta["settings"] != cfg["settings"] or cfg["layout"] != layout:
                raise ValueError("Different measurements or calibration")
            apply(rows, RANKINGS, cfg["confidence"])
            sc = Scene(s, LAYOUT[layout])
            maps = {k: rematch(sc, k / 100) for k in IOU}
            np.testing.assert_array_equal(sc.who, maps[50])
            for q in rows:
                for name in RANKINGS:
                    counts, sizes = localization(
                        sc, q, name, maps, cfg["cutoffs"][name]["balanced"]
                    )
                    ratios[layout, name].extend(sizes)
                    for threshold, count in counts.items():
                        loc[layout, name, threshold].update(count)
            both[layout] = rows
        cases.extend(zip(both["four"], both["seven"], strict=True))
    locations: dict = {}
    for layout in LAYOUT:
        locations[layout] = {}
        for method in RANKINGS:
            data = np.asarray(ratios[layout, method]).reshape(-1, 2)
            values = {}
            for k in IOU:
                summary = loc[layout, method, k]
                values[str(k)] = dict(**summary, top1_pct=pct(summary["top1"], summary["visible"]))
            locations[layout][method] = dict(
                grading=values,
                unmatched_with_target_in_same_camera=len(data),
                same_camera_overlap=int((data[:, 0] > 0).sum()),
                median_iou=float(np.median(data[:, 0])) if len(data) else None,
                median_area_ratio=float(np.median(data[:, 1])) if len(data) else None,
            )
    return dict(localization=locations, coverage=coverage(cases))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=WORK / "study")
    p.add_argument("--policy", type=Path, default=WORK / "policy")
    p.add_argument("--panels", nargs="+", choices=tuple(PANELS), required=True)
    p.add_argument("--out", type=Path, default=WORK / "diagnostics")
    a = p.parse_args()
    for panel in a.panels:
        result = diagnose(a.run, a.policy, PANELS[panel])
        store_json(a.out / f"{panel}.json", result)
        print(
            panel,
            "shared-label seven minus four",
            {
                k: v["seven_minus_four"]["delta_pp"]
                for k, v in result["coverage"]["strata"]["shared_label"]["methods"].items()
                if v["seven_minus_four"]
            },
            flush=True,
        )


if __name__ == "__main__":
    main()

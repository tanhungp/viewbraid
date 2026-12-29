"""Inspect the handover clip's twelve report instants without exporting any boxes."""

import argparse
import json
from pathlib import Path

import numpy as np

from mtmc.runtime import WORK, store_json
from mtmc.scene import iou


def compare(example: dict, result: dict) -> dict:
    if example["seed"] != result["seed"] or example["recording"] != result["recording"]:
        raise ValueError("The two selections do not agree")
    seed = result["seed"]["second"]
    if not result["ticks"][seed].get("seed"):
        raise ValueError("The click second must be excluded")
    report = {}
    for method in ("cosine", "gallery10", "reranked"):
        overlap = []
        pixel = []
        returned = []
        state_equal = 0
        for sample in example["samples"]:
            if sample["t"] == seed:
                continue
            ref = sample[method]
            new = result["ticks"][sample["t"]][method]
            state_equal += int(new["state"] == ref["state"])
            align = 0.0
            if new["suggestions"] and ref["box"]:
                best = new["suggestions"][0]
                if best["camera"] == ref["box"][0]:
                    a = np.array(ref["box"][1:])
                    b = np.array(best["xyxy"])
                    align = float(iou(a[None], b[None])[0, 0])
                    pixel.append(float(max(abs(a - b))))
            overlap.append(align)
            if new["state"] == "returned":
                returned.append(align)
        report[method] = dict(
            checks=len(overlap),
            same_return_state=state_equal,
            same_rectangle=sum(o == 1 for o in overlap),
            at_least_90_iou=sum(o >= 0.9 for o in overlap),
            median_max_pixel_delta=float(np.median(pixel)) if pixel else None,
            minimum_iou_returned=min(returned, default=None),
        )
    return dict(seconds=len(result["ticks"]), seed_equal=True, methods=report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("result", type=Path)
    parser.add_argument("--out", type=Path, default=WORK / "example.json")
    args = parser.parse_args()
    info = compare(json.loads(args.case.read_text()), json.loads(args.result.read_text()))
    store_json(args.out, info)
    print(info)


if __name__ == "__main__":
    main()

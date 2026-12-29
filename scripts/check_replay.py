"""Verify the single-box CLI against the private measured midpoint and rough trials."""

import argparse
from pathlib import Path

import numpy as np

from mtmc.benchmark import recordings
from mtmc.model_io import MODELS
from mtmc.runtime import LAYOUT
from mtmc.scoring import FINAL
from mtmc.search import query, read_obs


def check(kind, cam, frame, box, models):
    (q,) = [
        q
        for g, q in recordings("025", "four")
        if g == kind
        and q["meta"][1] == frame
        and q["meta"][3] == cam
        and q["box"].astype(int).tolist() == box
    ]
    v = query("025", "four", cam, frame, box, "all", "balanced", models, True)
    o = read_obs("025", LAYOUT["four"])
    assert v["seed"]["second"] == q["meta"][2] and len(v["ticks"]) == len(q["truth"][0])
    count = 0
    for t, row in enumerate(v["ticks"]):
        if not q["truth"][0, t]:
            assert row.get("seed") and FINAL not in row
            continue
        count += 1
        for name, threshold in v["cutoffs"].items():
            _, score, j, _ = q[name][:, t]
            choices = row[name]["suggestions"]
            assert (j >= 0 and score >= threshold) == (row[name]["state"] == "returned")
            if j >= 0:
                assert choices[0]["camera"] == o.cam[t, int(j)]
                assert choices[0]["xyxy"] == o.box[t, int(j)].tolist()
                np.testing.assert_allclose(choices[0]["score"], score, rtol=1e-6, atol=1e-7)
            else:
                assert not choices
        assert len(row[FINAL]["suggestions"]) == sum(q["offers"][t] >= 0)
    for route in v["paths"]["exact"]:
        assert len(route["timeline"]) == len(v["ticks"])
        assert route["timeline"][v["seed"]["second"]] is None
    print(
        "Matched", count, "non-seed times for", kind, frame, "across", len(v["cutoffs"]), "methods."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--models", type=Path, default=MODELS)
    a = p.parse_args()
    check("midpoint", 3, 3991, [348, 109, 404, 376], a.models)
    check("draw", 6, 2393, [553, 186, 633, 622], a.models)

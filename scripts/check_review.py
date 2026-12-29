"""Private regression of the review and single-rate APIs against one scored draw."""

import argparse
from pathlib import Path

import numpy as np

from mtmc.benchmark import recordings
from mtmc.model_io import MODELS
from mtmc.runtime import LAYOUT
from mtmc.scene import Scene
from mtmc.search import query


def check(models):
    sc = Scene("025", LAYOUT["four"])
    q = next(q for kind, q in recordings("025", "four") if kind == "draw" and q["review_status"][1])
    p, frame, t, c, _ = map(int, q["meta"])
    u = int(q["review_status"][0])
    j = next(j for j in q["offers"][u] if j >= 0 and sc.who[u, j] == p)
    confirm = [u, int(sc.obs.cam[u, j]), *sc.obs.box[u, j].astype(int).tolist()]
    seed = ("025", "four", c, frame, q["box"].astype(int).tolist())
    a = query(*seed, method="all", models=models, confirm=confirm)
    assert a["review_request"]["confirmed"] in a["review_request"]["confirm_options"]
    assert a["ticks"][u]["assisted"]["state"] == "reviewed"
    for i, row in enumerate(a["ticks"]):
        if i in (t, u):
            continue
        pick = row["assisted"]["suggestions"]
        slot = int(q["assisted"][2, i])
        if slot < 0:
            assert not pick
            continue
        assert pick[0]["camera"] == sc.obs.cam[i, slot]
        assert pick[0]["xyxy"] == sc.obs.box[i, slot].astype(int).tolist()
        np.testing.assert_allclose(pick[0]["score"], q["assisted"][1, i], atol=1e-7)
    print("Checked corrected search", seed, "option", confirm, flush=True)
    for m in ("gallery5", "gallery10"):
        b = query(*seed, method=m, models=models)
        for ra, rb in zip(a["ticks"], b["ticks"], strict=True):
            if ra["second"] == t:
                continue
            assert ra[m] == rb[m]
        print(m, "single-rate mode matches the full run", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--models", type=Path, default=MODELS)
    check(p.parse_args().models)

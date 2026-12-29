"""Compare an explicit listwise CLI response with an independent two-probe calculation.

This is a wiring check with a designated option. Its choice makes no claim about accuracy.
"""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

from mtmc.appearance import Probe
from mtmc.confidence import STATES, evidence
from mtmc.runtime import LAYOUT
from mtmc.scene import Seed
from mtmc.search import SearchSession, select_seed


def check(cli: str, folder: Path, option: int, original: Path | None) -> None:
    box, camera, frame = [553, 186, 633, 622], 6, 2393
    command = [
        cli,
        "search",
        "--recording",
        "025",
        "--layout",
        "seven",
        "--camera",
        str(camera),
        "--frame",
        str(frame),
        "--box",
        *map(str, box),
        "--method",
        "listwise",
    ]

    def call(name: str, *args: str) -> dict:
        path = folder / f"{name}.json"
        subprocess.run([*command, *args, "--out", str(path)], check=True)
        assert path.stat().st_mode & 0o077 == 0
        return json.loads(path.read_text())

    a = call("first", "--offer-review")
    request = a.pop("review_request")
    if original:
        assert a == json.loads(original.read_text())
    chosen = request["confirm_options"][option]
    t, c, *coords = chosen
    assert request["confirmed"] is None and t == request["second"]
    b = call("confirmed", "--confirm", *map(str, chosen))
    assert b.pop("review_request") == dict(request, confirmed=chosen)
    assert b["cutoffs"].pop("assisted") == a["cutoffs"]["listwise"]

    engine = SearchSession("025", "seven", "listwise")
    model = engine.learned
    assert model is not None
    o = engine.o
    seed = select_seed("025", camera, frame, box, LAYOUT["seven"], o.shape[0])
    first, active, original_post, cut = model.score(Probe(seed, frame))
    assert t == np.where(active.any(axis=1), original_post[:, 1], -1).argmax()
    (j,) = np.flatnonzero((o.cam[t] == c) & (o.box[t] == coords).all(1))
    selected = Seed(t, c, o.box[t, j], o.feat[t, j], o.col[t, j])
    other = model.rank(Probe(selected, 30 * t + 1))
    active[t] = False
    eps = np.finfo(float).eps
    x, y = (z[active].astype(float).clip(eps, 1 - eps) for z in (first, other))
    pooled = np.full(first.shape, -1e6)
    pooled[active] = np.sqrt(x * y) / (np.sqrt(x * y) + np.sqrt((1 - x) * (1 - y)))
    post = model.confidence.predict(evidence(pooled, active))
    checked = 0
    for row in b["ticks"]:
        u = row["second"]
        if u == seed.t:
            assert row.get("seed")
            continue
        assisted = row.pop("assisted")
        if u == t:
            assert assisted == dict(state="reviewed", suggestions=[])
            continue
        checked += 1
        order = np.argsort(-pooled[u], kind="stable")[: min(5, int(active[u].sum()))]
        assert len(order) == len(assisted["suggestions"])
        for i, item in zip(order, assisted["suggestions"], strict=True):
            assert item["camera"] == o.cam[u, i] and item["xyxy"] == o.box[u, i].tolist()
            np.testing.assert_allclose(item["score"], pooled[u, i], atol=1e-9)
        np.testing.assert_allclose([assisted["decision"][k] for k in STATES], post[u], atol=1e-9)
        accepted = len(order) and post[u, 0] >= cut["balanced"]
        assert assisted["state"] == ("returned" if accepted else "unknown")
    assert a == b and checked == o.shape[0] - 2
    print("Verified unchanged original search and", checked, "two-probe report times")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cli", default="mtmc")
    p.add_argument("--option", type=int, default=1, choices=range(5))
    p.add_argument("--original", type=Path, help="Optional seven-camera unassisted 025 CLI result")
    args = p.parse_args()
    with threadpool_limits(limits=1), TemporaryDirectory() as tmp:
        check(args.cli, Path(tmp), args.option, args.original)

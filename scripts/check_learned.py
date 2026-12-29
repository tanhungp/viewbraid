"""Run the installed CLI on a public research example and verify against private benchmarks."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

from benchmarks.policy import apply
from mtmc.confidence import STATES
from mtmc.retrieval import METHODS, PREFIX, QUALITY
from mtmc.runtime import LAYOUT, store_json
from mtmc.scene import Scene


def verify(result: dict, method: str, scene: Scene, q: dict, cfg: dict) -> dict:
    t0 = int(q["meta"][2])
    pid = int(q["meta"][0])
    mode = "prefix_replay" if method in PREFIX else "retrospective"
    assert result["seed"]["second"] == t0 and result["mode"] == mode
    assert len(result["ticks"]) == scene.T
    level = cfg["cutoffs"][method][result["policy"]]
    assert result["cutoffs"] == {method: level}
    apply([q], [method], cfg["confidence"])
    returned = checked = 0
    delta = 0.0
    for t, row in enumerate(result["ticks"]):
        assert row["second"] == t and row["frame"] == 1 + 30 * t
        if t == t0:
            assert row["seed"] and method not in row
            continue
        prediction = row[method]
        if method in PREFIX and t < t0:
            assert prediction == {"state": "before_selection", "suggestions": []}
            continue
        checked += 1
        rank, conf, slot, _ = q[method][:, t]
        accepted = slot >= 0 and conf >= level
        assert prediction["state"] == ("returned" if accepted else "unknown")
        returned += int(accepted)
        prob = np.array([prediction["decision"][state] for state in STATES])
        expect = q["post_" + method][t]
        assert np.isclose(prob.sum(), 1) and (prob >= 0).all()
        np.testing.assert_allclose(prob, expect, rtol=1e-5, atol=1e-6)
        delta = max(delta, float(np.abs(prob - expect).max()))
        choices = prediction["suggestions"]
        assert len(choices) == min(int(scene.obs.good[t].sum()), 5)
        previous = np.inf
        actual_rank = 99
        seen = set()
        for k, item in enumerate(choices):
            idx = np.flatnonzero(
                (scene.obs.cam[t] == item["camera"])
                & (scene.obs.box[t].astype(int) == item["xyxy"]).all(1)
            )
            assert len(idx) == 1 and idx[0] not in seen
            seen.add(idx[0])
            assert item["score"] <= previous
            previous = item["score"]
            if k == 0:
                assert idx[0] == slot
                np.testing.assert_allclose(
                    item["score"], q["evidence_" + method][t, 0], rtol=1e-5, atol=1e-6
                )
            if scene.who[t, idx[0]] == pid:
                actual_rank = min(k + 1, actual_rank)
        assert rank == actual_rank
    assert checked == (scene.T - t0 - 1 if method in PREFIX else scene.T - 1)
    return dict(mode=mode, ticks=checked, returned=returned, max_probability_difference=delta)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--policy", type=Path, required=True)
    p.add_argument("--prefix", type=Path)
    p.add_argument("--quality", type=Path)
    p.add_argument("--layout", choices=tuple(LAYOUT), default="seven")
    p.add_argument("--level", choices=("balanced", "strict"), default="balanced")
    p.add_argument("--method", nargs="+", choices=METHODS, default=list(METHODS))
    p.add_argument("--models", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--summary", type=Path)
    p.add_argument("--resume", action="store_true", help="Recheck existing outputs in this run")
    p.add_argument("--cli", default="mtmc")
    args = p.parse_args()
    args.output.mkdir(mode=0o700, parents=True, exist_ok=True)
    scene = Scene("025", LAYOUT[args.layout])
    results = {}
    for method in args.method:
        run, policies = args.run, args.policy
        if method in PREFIX:
            run = policies = args.prefix
        if method in QUALITY:
            run = policies = args.quality
        if not run or not policies:
            p.error("Specify --prefix or --quality for the corresponding methods")
        cfg = json.loads((policies / f"{args.layout}.json").read_text())
        with np.load(run / f"025_{args.layout}" / "0000.npz", allow_pickle=False) as f:
            q = dict(f)
        _, frame, _, camera, _ = q["meta"]
        out = args.output / f"{args.layout}_{method}_{args.level}.json"
        cmd = [
            args.cli,
            "search",
            "--recording",
            "025",
            "--layout",
            args.layout,
            "--camera",
            str(camera),
            "--frame",
            str(frame),
            "--box",
            *map(str, q["box"]),
            "--method",
            method,
            "--policy",
            args.level,
            "--out",
            str(out),
        ]
        if args.models:
            cmd.extend(("--models", str(args.models)))
        if not (args.resume and out.exists()):
            subprocess.run(cmd, check=True)
        assert out.stat().st_mode & 0o077 == 0
        results[method] = verify(json.loads(out.read_text()), method, scene, q, cfg)
        print(method, results[method], flush=True)
    if args.summary:
        store_json(args.summary, dict(layout=args.layout, policy=args.level, checks=results))


if __name__ == "__main__":
    main()

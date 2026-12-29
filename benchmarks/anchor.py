"""Fit local selection association using training crops and observed measurements."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import logit, softmax
from threadpoolctl import threadpool_limits

from mtmc.anchor import Nearby, local_fields
from mtmc.appearance import Probe
from mtmc.association import Estimator
from mtmc.benchmark import Trial
from mtmc.diffusion import competing_mass
from mtmc.evaluate import stats
from mtmc.runtime import LAYOUT, WORK, store_json
from mtmc.scene import Scene, Seed, norm
from mtmc.search import detector_kind

from .controls import graph_index
from .corpus import SPLITS
from .draw_features import draws
from .metrics import grade
from .train import Dataset, Rows


def add_local(data: Dataset, out: Rows) -> None:
    if data.recording not in SPLITS["fit"] or data.layout != "seven":
        raise ValueError("Local anchor model requires complete fitting recordings")
    x = data.x
    sc = Scene(data.recording, LAYOUT[data.layout])
    np.testing.assert_array_equal(x.obs.box, sc.obs.box)
    selections = data.starts.copy()
    # Uniform temporal subsampling limits the number of highly correlated rows.
    for t in range(0, sc.T, 3):
        for pid, cam, box, descriptor in sc.labels[t]:
            source = Seed(t, cam, box, descriptor[:256], descriptor[256:])
            selections.append((pid, Probe(source, 30 * t + 1)))
    for pid, probe in selections:
        indices, fields = local_fields(x, probe)
        labels = data.ids[indices]
        out.add(fields, labels == pid, labels >= 0)


def fit(out: Path) -> None:
    sessions = SPLITS["fit"]
    versions = {detector_kind(s, LAYOUT["seven"]) for s in sessions}
    if len(versions) != 1:
        raise ValueError("Inconsistent detector")
    examples = Rows()
    for s in sessions:
        add_local(Dataset.read(s, "seven", vision=False), examples)
        print("Loaded", s, len(examples.labels), flush=True)
    examples.fit("anchor", out)
    store_json(
        out / "anchor.json",
        dict(
            training=sessions,
            detector=versions.pop(),
            selections=len(examples.labels),
            pairs=sum(map(len, examples.labels)),
        ),
    )


def assess(layout: str, path: Path, models: Path, diffusion: Path) -> dict:
    """Seen-session diagnostics only. No classifier or operating point selection here."""
    s = "020"
    detector = detector_kind(s, LAYOUT[layout])
    if detector != json.loads((path / "anchor.json").read_text())["detector"]:
        raise ValueError("Mismatched detector")
    edge = Estimator.load(path / "anchor.npz")
    model, net, topology = graph_index(s, layout, models, diffusion)
    x = net.gallery.x
    sc = Scene(s, LAYOUT[layout])
    np.testing.assert_array_equal(x.obs.box, sc.obs.box)
    cases = []
    for pid, frame, seed, _ in draws(s, vision=False):
        if seed.t >= sc.T:
            continue
        probe = Probe(seed, frame)
        p = logit(model.ranker.score(net.fields(probe)).clip(1e-7, 1 - 1e-7))
        f = Nearby.score(x, probe, edge, topology).evidence(net, probe)
        z = {"listwise": p, "near_sum": f["near_reference"] + f["near_walk"] + p / 8}
        for key in ("near_reference", "near_walk", "near_updated", "neighborhood"):
            z[key] = f[key]
            z[key + "_mix"] = f[key] + p / 8
            z[key + "_heavy"] = f[key] + p / 16
            z[key + "_contrast"] = f[key] + p / 8 - 0.5 * f["opposite"]
        # A second family uses the whole gallery to find simultaneous distractors.
        # These are exploratory scales. None is learned on the final recording.
        a = net.gallery.anchor(probe)
        for name, v in (("mixed", net.gallery.mixed), ("final", net.layers[-1])):
            for temperature in (8, 16, 24):
                weights = softmax(temperature * (v @ a))
                target = norm(weights @ v)
                negative = norm(competing_mass(x, weights) @ v)
                for scale in (0.25, 0.5, 1.0):
                    key = f"{name}_{temperature}_{scale}"
                    z[key] = v @ norm(a + target - scale * negative) + p / 8
        case = grade(sc, Trial("draw", pid, seed, frame), {k: x.expand(v) for k, v in z.items()})
        cases.append(case)
    out = {}
    for method in z:
        r = stats(cases, method, dict(balanced=np.inf, strict=np.inf))
        out[method] = {
            k: r[k]
            for k in (
                "queries",
                "visible",
                "possible",
                "top1",
                "top1_pct",
                "top5_pct",
                "intact10_pct",
            )
        }
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=WORK / "anchor")
    p.add_argument(
        "--assess", type=Path, help="Write development-only comparison here instead of fitting"
    )
    p.add_argument("--models", type=Path, default=WORK / "association")
    p.add_argument("--diffusion", type=Path, default=WORK / "diffusion")
    args = p.parse_args()
    with threadpool_limits(limits=1):
        if args.assess:
            data = {}
            for name in LAYOUT:
                data[name] = assess(name, args.out, args.models, args.diffusion)
                print(name, data[name]["listwise"], data[name]["near_updated"], flush=True)
            store_json(args.assess, data)
        else:
            fit(args.out)


if __name__ == "__main__":
    main()

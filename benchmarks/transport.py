"""Evaluate whole-recording fragment assignment separately from the original candidate graph."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from mtmc.appearance import Probe
from mtmc.benchmark import Trial
from mtmc.bridge import Assignment, Endpoints, Model, augment, contrast, features
from mtmc.confidence import evidence
from mtmc.evaluate import compare, pct
from mtmc.runtime import LAYOUT, WORK, store_json
from mtmc.scene import Scene
from mtmc.search import detector_kind

from . import policy
from .bridge import targets
from .controls import graph_index
from .corpus import SPLITS
from .draw_features import draws
from .metrics import Case, grade, summarize
from .study import PANELS, bundle_digest, load_cases, store_private, summary_csv

VARIANTS = ("bridge", "bridge_generic", "bridge_permuted")
METHODS = (*VARIANTS, "contrast", "bridge_contrast")
REFERENCE = ("gallery10", "diffusion", "listwise")


def check_links(
    e: Endpoints, match: Assignment, t: np.ndarray, ids: np.ndarray, y: np.ndarray
) -> dict:
    ix = np.arange(len(e.first))
    partner = match.links.argmax(1)
    weight = match.links[ix, partner]
    accepted = weight > match.exit_slack
    correct = y[ix, partner] > 0
    eligible = (y > 0).any(1)
    available = ids[e.last] >= 0
    later = np.zeros_like(available)
    for pid in np.unique(ids[ids >= 0]):
        later |= (ids[e.last] == pid) & (e.end < t[ids == pid].max())
    if np.any(eligible & ~later):
        raise AssertionError("Link without a later measurement")
    shifted = (y > 0) & (e.camera[:, None] != e.camera)
    omitted = (y > 0) & ((e.start - e.end[:, None]) > 2)
    hits = (y > 0) & (np.arange(len(ix))[None, :] == partner[:, None])
    counts: Counter[str] = Counter()
    for key, v in {
        "observed": available,
        "later_match": later,
        "eligible": eligible,
        "links": accepted,
        "correct": accepted & correct,
        "top1": correct,
        "switch": shifted.any(1),
        "switch_hits": (hits & shifted).any(1),
        "gap": omitted.any(1),
        "gap_hits": (hits & omitted).any(1),
        "longer_than_nine": ((y > 0) & ((e.start - e.end[:, None]) > 9)).any(1),
        "longer_than_nine_hits": (hits & ((e.start - e.end[:, None]) > 9)).any(1),
        "correct_unmatched": ~accepted & ~eligible,
    }.items():
        counts[key] = int(v.sum())
    return dict(
        tracks=len(ix),
        **counts,
        top1_pct=pct(counts["top1"], counts["eligible"]),
        precision_pct=pct(counts["correct"], counts["links"]),
        residual=match.residual,
    )


def score(
    s: str, layout: str, models: Path, diffusion: Path, bridge: Path, reference: Path, out: Path
) -> None:
    meta, base = load_cases(reference, s, layout)
    settings = dict(
        models=bundle_digest(models),
        diffusion=bundle_digest(diffusion),
        bridge=bundle_digest(bridge),
    )
    if any(settings[k] != meta["settings"][k] for k in ("models", "diffusion")):
        raise ValueError("Reference models differ")
    data = json.loads((bridge / "bridge.json").read_text())
    cams = LAYOUT[layout]
    if data["detector"] != detector_kind(s, cams) or data["training"] != list(SPLITS["fit"]):
        raise ValueError("Endpoint model trained on other measurements")
    print("Building fragment graph", s, layout, flush=True)
    model, net, _ = graph_index(s, layout, models, diffusion)
    x = net.gallery.x
    ends = Endpoints.build(x)
    i, j = ends.pairs()
    measured = features(x, ends, i, j)
    graphs = {}
    checks = {}
    sc = Scene(s, cams)
    np.testing.assert_array_equal(x.obs.box, sc.obs.box)
    ids = sc.who[x.obs.good]
    y = targets(ends, x.time, ids)
    for name in VARIANTS:
        params = Model.load(
            data["generic"] if name == "bridge_generic" else data["layouts"][layout]
        )
        match = params.predict(ends, i, j, measured, permute=name == "bridge_permuted")
        checks[name] = check_links(ends, match, x.time, ids, y)
        graphs[name] = augment(net, ends, match)
        print(s, layout, name, checks[name]["eligible"], checks[name]["top1"], flush=True)
    folder = out / f"{s}_{layout}"
    source = [a for a in draws(s, vision=False) if a[2].t < meta["common_seconds"]]
    for k, ((pid, frame, seed, _), other) in enumerate(zip(source, base, strict=True)):
        probe = Probe(seed, frame)
        original, signed = contrast(net, probe, model.ranker)
        updated, combined = contrast(graphs["bridge"], probe, model.ranker)
        values = dict(
            listwise=x.expand(original),
            contrast=x.expand(signed),
            bridge=x.expand(updated),
            bridge_contrast=x.expand(combined),
        )
        for key in VARIANTS[1:]:
            values[key] = x.expand(model.ranker.score(graphs[key].fields(probe)))
        q = grade(sc, Trial("draw", pid, seed, frame), values)
        for key in ("meta", "box", "truth"):
            np.testing.assert_array_equal(q[key], other[key])
        np.testing.assert_array_equal(q["listwise"][[0, 2, 3]], other["listwise"][[0, 2, 3]])
        np.testing.assert_allclose(q["listwise"][1], other["listwise"][1], atol=1e-7)
        active = x.obs.good.copy()
        active[seed.t] = False
        for key in METHODS:
            q["evidence_" + key] = evidence(values[key], active)
        store_private(folder / f"{k:04d}.npz", q)
    store_json(
        folder / "index.json",
        dict(
            recording=s,
            layout=layout,
            queries=len(base),
            methods=list(METHODS),
            settings=settings,
            fragments=checks,
        ),
    )
    print("Completed", s, layout, len(base), flush=True)


def report(layout: str, run: Path, reference: Path, policies: Path, panel: str, out: Path) -> None:
    cfg = json.loads((run / f"{layout}.json").read_text())
    base = json.loads((policies / f"{layout}.json").read_text())
    examples: list[Case] = []
    checks = {}
    for s in PANELS[panel]:
        original, rows = load_cases(reference, s, layout)
        meta, computed = load_cases(run, s, layout)
        if original["settings"] != base["settings"] or meta["settings"] != cfg["settings"]:
            raise ValueError("Model or calibration mismatch")
        policy.apply(rows, REFERENCE, base["confidence"])
        policy.apply(computed, METHODS, cfg["confidence"])
        checks[s] = meta["fragments"]
        for q, new in zip(rows, computed, strict=True):
            for name in METHODS:
                for part in ("", "rival_", "post_", "evidence_"):
                    q[part + name] = new[part + name]
            examples.append(q)
    cuts = {name: base["cutoffs"][name] for name in REFERENCE} | cfg["cutoffs"]
    methods = summarize(examples, cuts)
    for method in methods:
        methods[method]["confidence"] = policy.audit(examples, method)
    pairs = {
        b + "_minus_" + a: compare(examples, a, b)
        for a, b in [
            ("listwise", "bridge"),
            ("bridge_generic", "bridge"),
            ("bridge_permuted", "bridge"),
            ("listwise", "contrast"),
            ("contrast", "bridge_contrast"),
        ]
    }
    result = dict(fragments=checks, methods=methods, comparisons=pairs)
    name = panel + "_" + layout
    store_json(out / (name + ".json"), result)
    summary_csv(out / (name + ".csv"), result)
    print(name, {k: v["all"]["top1_pct"] for k, v in methods.items()}, flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("score", "report"))
    p.add_argument("--layout", choices=tuple(LAYOUT), default="seven")
    p.add_argument("--models", type=Path, default=WORK / "association")
    p.add_argument("--diffusion", type=Path, default=WORK / "diffusion")
    p.add_argument("--bridge", type=Path, default=WORK / "bridge")
    p.add_argument("--run", type=Path, default=WORK / "transport")
    p.add_argument("--reference", type=Path, default=WORK / "study")
    p.add_argument("--policy", type=Path, default=WORK / "policy")
    p.add_argument("--panels", nargs="+", choices=tuple(PANELS), required=True)
    p.add_argument("--out", type=Path, default=WORK / "transport-reports")
    p.add_argument("--keep-calibration", action="store_true", help="Reuse the frozen 020 policy")
    a = p.parse_args()
    with threadpool_limits(limits=1):
        for panel in a.panels:
            if a.action == "score":
                for s in PANELS[panel]:
                    score(s, a.layout, a.models, a.diffusion, a.bridge, a.reference, a.run)
                if panel == "development" and not a.keep_calibration:
                    meta, rows = load_cases(a.run, "020", a.layout)
                    cfg = policy.fit(rows, METHODS, {})
                    store_json(
                        a.run / f"{a.layout}.json",
                        dict(**cfg, settings=meta["settings"], layout=a.layout),
                    )
            else:
                report(a.layout, a.run, a.reference, a.policy, panel, a.out)


if __name__ == "__main__":
    main()

"""Separate measurement quality in ranking and in the return decision."""

import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from mtmc.appearance import Attachment, Features, Probe
from mtmc.association import Estimator
from mtmc.benchmark import Trial
from mtmc.confidence import evidence, quality_evidence
from mtmc.diffusion import Diffusion, Gallery
from mtmc.fusion import Motion
from mtmc.links import Links
from mtmc.reliability import Reliability
from mtmc.runtime import LAYOUT, WORK, store_json
from mtmc.scene import Scene
from mtmc.search import detector_kind, read_obs
from mtmc.topology import Topology
from mtmc.trajectory import Models

from . import policy
from .draw_features import draws
from .metrics import Case, grade, summarize
from .study import PANELS, bundle_digest, load_cases, store_private, summary_csv

NAMES = ("quality_diffusion", "quality_listwise", "identity_only", "factored", "validity_weighted")
REFERENCES = ("gallery10", "diffusion", "listwise")


def attach(q: Case, validity: np.ndarray) -> None:
    for method in ("listwise", "diffusion"):
        name = "quality_" + method
        q[name] = q[method].copy()
        q["rival_" + name] = q["rival_" + method].copy()
        q["evidence_" + name] = quality_evidence(q["evidence_" + method], q[method][2], validity)


def score(
    s: str,
    layout: str,
    models: Path,
    diffusion: Path,
    reliability: Path,
    reference: Path,
    out: Path,
) -> None:
    meta, rows = load_cases(reference, s, layout)
    original = meta["settings"]
    settings = dict(
        models=bundle_digest(models),
        diffusion=bundle_digest(diffusion),
        reliability=bundle_digest(reliability),
    )
    if any(settings[k] != original[k] for k in ("models", "diffusion")):
        raise ValueError("Reference ranking models changed")
    cams = LAYOUT[layout]
    obs = read_obs(s, cams)
    x = Features(obs, Motion(s, cams, obs, 10), Attachment.read(s, cams))
    detector = detector_kind(s, cams)
    if json.loads((reliability / "reliability.json").read_text())["detector"] != detector:
        raise ValueError("Measurement model detector mismatch")
    model = Models.read(diffusion, detector)
    links = Links.build(
        x, Estimator.load(models / "edge.npz"), Topology.load(models / "topology.npz")
    )
    net = Diffusion.build(Gallery.build(x, model.settings), links.walk)
    estimate = Reliability.load(x, reliability)
    valid = x.expand(estimate.eligible)
    sc = Scene(s, cams)
    np.testing.assert_array_equal(sc.obs.box, obs.box)
    diagnostics = policy.reliability(sc.who[obs.good] >= 0, estimate.eligible)
    folder = out / f"{s}_{layout}"
    starts = [a for a in draws(s, vision=False) if a[2].t < meta["common_seconds"]]
    for i, (q, (pid, frame, seed, _)) in enumerate(zip(rows, starts, strict=True)):
        fields = net.fields(Probe(seed, frame))
        identity, joint = estimate.combine(fields)
        scores = {
            "identity_only": x.expand(identity),
            "factored": x.expand(joint),
            "validity_weighted": x.expand(estimate.eligible * model.ranker.score(fields)),
        }
        extra = grade(sc, Trial("draw", pid, seed, frame), scores)
        for k in ("truth", "box", "meta"):
            np.testing.assert_array_equal(q[k], extra[k])
        active = obs.good.copy()
        active[seed.t] = False
        for k, v in scores.items():
            extra["evidence_" + k] = evidence(v, active)
        attach(q, valid)
        for k in ("quality_diffusion", "quality_listwise"):
            for part in ("", "rival_", "evidence_"):
                extra[part + k] = q[part + k]
        store_private(folder / f"{i:04d}.npz", extra)
    store_json(
        folder / "index.json",
        dict(
            recording=s,
            layout=layout,
            queries=len(rows),
            methods=list(NAMES),
            settings=settings,
            measurement=diagnostics,
        ),
    )
    print("Scored measurement quality", s, layout, len(rows), flush=True)


def train(run: Path, layout: str) -> None:
    cfg, rows = load_cases(run, "020", layout)
    params = policy.fit(rows, NAMES, {})
    store_json(run / f"{layout}.json", dict(**params, settings=cfg["settings"], layout=layout))


def report(run: Path, reference: Path, policies: Path, layout: str, panel: str, out: Path) -> None:
    cfg = json.loads((run / f"{layout}.json").read_text())
    base = json.loads((policies / f"{layout}.json").read_text())
    examples: list[Case] = []
    quality = {}
    for s in PANELS[panel]:
        meta, rows = load_cases(run, s, layout)
        old, source = load_cases(reference, s, layout)
        if meta["settings"] != cfg["settings"] or old["settings"] != base["settings"]:
            raise ValueError("Changed measurement or reference models")
        quality[s] = meta["measurement"]
        policy.apply(source, REFERENCES, base["confidence"])
        policy.apply(rows, NAMES, cfg["confidence"])
        for q, new in zip(source, rows, strict=True):
            for name in NAMES:
                for part in ("", "rival_", "post_", "evidence_"):
                    q[part + name] = new[part + name]
            for name in ("listwise", "diffusion"):
                np.testing.assert_array_equal(q[name][[0, 2, 3]], q["quality_" + name][[0, 2, 3]])
            examples.append(q)
    cuts = {k: base["cutoffs"][k] for k in REFERENCES} | cfg["cutoffs"]
    methods = summarize(examples, cuts)
    for method in methods:
        methods[method]["confidence"] = policy.audit(examples, method)
    result = dict(measurement=quality, methods=methods)
    label = panel + "_" + layout
    store_json(out / (label + ".json"), result)
    summary_csv(out / (label + ".csv"), result)
    print(
        label,
        {
            k: (v["all"]["top1_pct"], v["matched"]["correct"], v["matched"]["rival"])
            for k, v in methods.items()
        },
        flush=True,
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("score", "report"))
    p.add_argument("--run", type=Path, default=WORK / "quality")
    p.add_argument("--layout", choices=tuple(LAYOUT), default="seven")
    p.add_argument("--reference", type=Path, default=WORK / "study")
    p.add_argument("--policy", type=Path, default=WORK / "policy")
    p.add_argument("--models", type=Path, default=WORK / "association")
    p.add_argument("--diffusion", type=Path, default=WORK / "diffusion")
    p.add_argument("--reliability", type=Path, default=WORK / "reliability")
    p.add_argument("--out", type=Path, default=WORK / "quality-reports")
    p.add_argument("--panels", choices=tuple(PANELS), nargs="+", required=True)
    p.add_argument("--keep-calibration", action="store_true", help="Reuse the frozen 020 policy")
    a = p.parse_args()
    with threadpool_limits(limits=1):
        for panel in a.panels:
            if a.action == "score":
                for s in PANELS[panel]:
                    score(s, a.layout, a.models, a.diffusion, a.reliability, a.reference, a.run)
                if panel == "development" and not a.keep_calibration:
                    train(a.run, a.layout)
            else:
                report(a.run, a.reference, a.policy, a.layout, panel, a.out)


if __name__ == "__main__":
    main()

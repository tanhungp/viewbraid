"""Export verified association and calibration parameters for mtmc search."""

import argparse
import json
import shutil
from pathlib import Path

from mtmc.association import Estimator
from mtmc.confidence import Confidence
from mtmc.retrieval import BASE_FILES, PREFIX, QUALITY, RETROSPECTIVE
from mtmc.runtime import LAYOUT, WORK, store_json
from mtmc.topology import Topology
from mtmc.trajectory import Models

from .redetect import VERSION
from .study import bundle_digest, digest


def policies(
    path: Path,
    layout: str,
    settings: dict,
    methods: tuple[str, ...],
) -> dict:
    cfg = json.loads((path / f"{layout}.json").read_text())
    if (
        any(cfg["settings"].get(k) != v for k, v in settings.items())
        or cfg["layout"] != layout
        or cfg["calibration"] != "020"
    ):
        raise ValueError("Fitting and calibration must use the same models and layout")
    selected = {}
    for method in methods:
        confidence = cfg["confidence"][method]
        Confidence.load(confidence)
        selected[method] = dict(confidence=confidence, cutoffs=cfg["cutoffs"][method])
    return selected


def build(
    models: Path,
    policy: Path,
    out: Path,
    *,
    detector: str,
    layouts: list[str],
    diffusion: Path | None = None,
    prefix: Path | None = None,
    reliability: Path | None = None,
    quality: Path | None = None,
) -> None:
    if detector not in ("intel", "rtdetr"):
        raise ValueError("Unknown report detector")
    version = "intel" if detector == "intel" else VERSION
    fit = json.loads((models / "fit.json").read_text())
    if fit["vision"]:
        raise ValueError("The standalone version expects the original embedding channels")
    if version != fit.get("detector", "intel"):
        raise ValueError("Packaging detector differs from the fitted model")
    files = {k: models / k for k in BASE_FILES}
    for name, path in files.items():
        if name == "topology.npz":
            Topology.load(path)
        else:
            Estimator.load(path)
    if (quality is None) != (reliability is None):
        raise ValueError("Both the reliability model and quality policy are required")
    if (quality or prefix) and not diffusion:
        raise ValueError("Quality and prefix calibration require diffusion models")
    settings = {"models": bundle_digest(models)}
    methods: tuple[str, ...] = ("association",)
    if diffusion is not None:
        Models.read(diffusion, version)
        if json.loads((diffusion / "diffusion.json").read_text())["training"] != fit["training"]:
            raise ValueError("Model training recordings differ")
        files.update({k: diffusion / k for k in ("diffusion.json", "trajectory.json")})
        settings["diffusion"] = bundle_digest(diffusion)
        methods = (*methods, *RETROSPECTIVE)
    if reliability is not None:
        info = json.loads((reliability / "reliability.json").read_text())
        if info["detector"] != version or info["training"] != fit["training"]:
            raise ValueError("Reliability model training data differ")
        files["measurement.npz"] = reliability / "measurement.npz"
        Estimator.load(files["measurement.npz"])
    selected = {}
    for layout in layouts:
        choices = policies(policy, layout, settings, methods)
        if prefix is not None:
            choices.update(policies(prefix, layout, settings, PREFIX))
        if quality is not None and reliability is not None:
            extra = dict(settings, reliability=bundle_digest(reliability))
            choices.update(policies(quality, layout, extra, QUALITY))
        selected[layout] = dict(methods=choices)
    manifest = dict(
        detector=version,
        training=fit["training"],
        calibration="020",
        layouts=selected,
        files={k: digest(v) for k, v in files.items()},
    )
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    for name in files:
        if (out / name).exists() and digest(out / name) != manifest["files"][name]:
            raise FileExistsError("Choose a new directory for different parameters")
    existing = out / "policy.json"
    if existing.exists() and json.loads(existing.read_text()) != manifest:
        raise FileExistsError("Choose a new directory for different calibration")
    for name, path in files.items():
        if not (out / name).exists():
            shutil.copyfile(path, out / name)
    store_json(existing, manifest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=WORK / "association")
    parser.add_argument("--policy", type=Path, default=WORK / "policy")
    parser.add_argument("--diffusion", type=Path)
    parser.add_argument("--prefix", type=Path)
    parser.add_argument("--reliability", type=Path)
    parser.add_argument("--quality", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--layout", nargs="+", choices=tuple(LAYOUT), default=list(LAYOUT))
    parser.add_argument("--detector", choices=("intel", "rtdetr"), default="intel")
    args = parser.parse_args()
    build(
        args.models,
        args.policy,
        args.out,
        layouts=args.layout,
        detector=args.detector,
        diffusion=args.diffusion,
        prefix=args.prefix,
        reliability=args.reliability,
        quality=args.quality,
    )


if __name__ == "__main__":
    main()

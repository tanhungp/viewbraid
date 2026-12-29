"""Copy only numerical parameters needed by mtmc search into an inference directory."""

import argparse
import json
import shutil
from pathlib import Path

from mtmc.association import Estimator
from mtmc.confidence import Confidence
from mtmc.runtime import LAYOUT, WORK, store_json
from mtmc.topology import Topology

from .redetect import VERSION
from .study import bundle_digest, digest

REQUIRED = ("direct.npz", "head.npz", "edge.npz", "topology.npz")


def build(models: Path, policy: Path, out: Path, *, detector: str, layouts: list[str]) -> None:
    settings = bundle_digest(models)
    if json.loads((models / "fit.json").read_text())["vision"]:
        raise ValueError("The standalone deployment expects the original embedding channels")
    for name in REQUIRED:
        if name == "topology.npz":
            Topology.load(models / name)
        else:
            Estimator.load(models / name)
    selected = {}
    for layout in layouts:
        values = json.loads((policy / f"{layout}.json").read_text())
        if (
            values["settings"]["models"] != settings
            or values["layout"] != layout
            or values["calibration"] != "020"
        ):
            raise ValueError("Fitting and calibration must use the same models and layout")
        confidence = values["confidence"]["association"]
        Confidence.load(confidence)
        selected[layout] = dict(confidence=confidence, cutoffs=values["cutoffs"]["association"])
    manifest: dict = dict(
        detector="intel" if detector == "intel" else VERSION,
        layouts=selected,
        files={name: digest(models / name) for name in REQUIRED},
    )
    if manifest["detector"] != json.loads((models / "fit.json").read_text()).get(
        "detector", "intel"
    ):
        raise ValueError("Packaging detector differs from the fitted model")
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    for name in REQUIRED:
        if (out / name).exists() and digest(out / name) != manifest["files"][name]:
            raise FileExistsError("Choose a new directory for different parameters")
    existing = out / "policy.json"
    if existing.exists() and json.loads(existing.read_text()) != manifest:
        raise FileExistsError("Choose a new directory for different calibration")
    for name in REQUIRED:
        if not (out / name).exists():
            shutil.copyfile(models / name, out / name)
    store_json(existing, manifest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=WORK / "association")
    parser.add_argument("--policy", type=Path, default=WORK / "policy")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--layout", nargs="+", choices=tuple(LAYOUT), default=list(LAYOUT))
    parser.add_argument("--detector", choices=("intel", "rtdetr"), default="intel")
    args = parser.parse_args()
    build(args.models, args.policy, args.out, layouts=args.layout, detector=args.detector)


if __name__ == "__main__":
    main()

"""Capture and verify fitted research parameters without copying observations or trials."""

import argparse
import json
import shutil
from pathlib import Path

from mtmc.runtime import LAYOUT, store_json

from .corpus import SPLITS
from .redetect import VERSION
from .study import bundle_digest, digest

FROZEN = Path(__file__).resolve().parent / "frozen"
BASE = (
    "direct.npz",
    "edge.npz",
    "generic.npz",
    "head.npz",
    "topology.npz",
    "shifted.npz",
    "fit.json",
)
POLICIES = ("policies", "quality", "prefix", "transport")


def paths() -> list[Path]:
    """Explicit file list, including only fitted models, their summaries and calibration."""
    files = [Path("models-dino", name) for name in BASE]
    for layout in LAYOUT:
        files.extend(Path("handoffs", layout + end) for end in (".json", "-reverse.json"))
    for suffix in ("", "-rt"):
        folders = {
            "models" + (suffix or "-v1"): BASE,
            "diff-models" + suffix: ("diffusion.json", "trajectory.json"),
            "validity" + suffix: ("identity.npz", "measurement.npz", "reliability.json"),
            "bridge" + suffix: ("bridge.json",),
            "continuity" + suffix: ("continuation.json", "seven.json"),
        }
        for branch in ("camera", "single"):
            folders[f"seq{suffix}/{branch}"] = ("topology.npz", "sequence.json")
        for folder, names in folders.items():
            files.extend(Path(folder, name) for name in names)
        for group in POLICIES:
            files.extend(Path(group + suffix, f"{layout}.json") for layout in LAYOUT)
    return sorted(files)


def describe(root: Path) -> dict:
    files = paths()
    hashes = {p.as_posix(): digest(root / p) for p in files}
    fit = list(SPLITS["fit"])
    for file in files:
        if file.suffix != ".json":
            continue
        data = json.loads((root / file).read_text())
        name = file.parts[0]
        suffix = "-rt" if name.endswith("-rt") else ""
        family = name.removesuffix("-rt")
        local = family == "continuity" and file.name == "seven.json"
        if family not in POLICIES and not local:
            if data.get("training", data.get("recordings")) != fit:
                raise ValueError(f"Unexpected training split in {file}")
            if family != "handoffs" and data.get("detector", "intel") != (
                VERSION if suffix else "intel"
            ):
                raise ValueError(f"Unexpected detector in {file}")
            continue
        if [data["calibration"]] != list(SPLITS["calibrate"]) or (
            not local and data["layout"] != file.stem
        ):
            raise ValueError(f"Unexpected calibration in {file}")
        settings: dict = {
            "models": bundle_digest(root / ("models" + (suffix or "-v1"))),
            "diffusion": bundle_digest(root / ("diff-models" + suffix)),
        }
        if family == "policies":
            settings.update(
                full_baseline=True,
                vision=None if suffix else bundle_digest(root / "models-dino"),
                sequence={
                    part: bundle_digest(root / ("seq" + suffix) / part)
                    for part in ("camera", "single")
                },
            )
        elif family == "quality":
            settings["reliability"] = bundle_digest(root / ("validity" + suffix))
        elif family == "transport":
            settings["bridge"] = bundle_digest(root / ("bridge" + suffix))
        elif local:
            settings["continuation"] = digest(root / name / "continuation.json")
        if data["settings"] != settings:
            raise ValueError(f"Calibration does not match parameters in {file}")
    return dict(training=fit, calibration=list(SPLITS["calibrate"]), sha256=hashes)


def verify(source: Path) -> dict:
    manifest = json.loads((source / "manifest.json").read_text())
    current = describe(source)
    if current != manifest:
        raise ValueError("Parameter manifest mismatch")
    return current


def copy(source: Path, out: Path, *, capture: bool) -> dict:
    manifest = describe(source) if capture else verify(source)
    for rel in paths():
        dest = out / rel
        if dest.exists() and digest(dest) != manifest["sha256"][rel.as_posix()]:
            raise FileExistsError(f"Distinct parameters already exist in {dest}")
    for rel in paths():
        dest = out / rel
        if not dest.exists():
            dest.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
            shutil.copyfile(source / rel, dest)
    if describe(out) != manifest:
        raise ValueError("Inconsistent copied parameters")
    if capture:
        store_json(out / "manifest.json", manifest)
    return manifest


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("capture", "verify", "restore"))
    p.add_argument("--root", type=Path, default=Path(".local"))
    p.add_argument("--frozen", type=Path, default=FROZEN)
    args = p.parse_args()
    if args.action == "verify":
        summary = verify(args.frozen)
    elif args.action == "capture":
        summary = copy(args.root, args.frozen, capture=True)
    else:
        summary = copy(args.frozen, args.root, capture=False)
    print(args.action, len(summary["sha256"]), "verified parameter files")


if __name__ == "__main__":
    main()

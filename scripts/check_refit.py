"""Check independent refits against the delivered measurements, including policy cutoffs."""

import argparse
import json
from pathlib import Path

import numpy as np

from benchmarks.freeze import FROZEN, verify
from benchmarks.study import digest
from mtmc.runtime import store_json

FIT = "models-v1/fit.json"


def canonical(path: Path, fit_digest: str) -> dict:
    """Normalize the one known schema default and the verified references to that file."""
    data = json.loads(path.read_text())
    if path.name == "fit.json" and path.parent.name == "models-v1":
        data.setdefault("detector", "intel")
    models = data.get("settings", {}).get("models", {})
    if models.get("fit.json") == fit_digest:
        models["fit.json"] = FIT
    return data


def arrays_equal(a: Path, b: Path) -> bool:
    with np.load(a, allow_pickle=False) as left, np.load(b, allow_pickle=False) as right:
        return sorted(left.files) == sorted(right.files) and all(
            left[k].dtype == right[k].dtype and np.array_equal(left[k], right[k])
            for k in left.files
        )


def compare(a: Path, b: Path) -> dict:
    """Both manifests must be internally consistent before normalizing a reference."""
    ma, mb = verify(a), verify(b)
    left, right = ma["sha256"], mb["sha256"]
    if left.keys() != right.keys():
        raise ValueError("File sets differ")
    changed = [k for k in sorted(left) if left[k] != right[k]]
    different, metadata, storage = [], [], []
    for rel in changed:
        original, refit = a / rel, b / rel
        if original.suffix == ".npz" and arrays_equal(original, refit):
            storage.append(rel)
        elif original.suffix == ".json" and canonical(original, left[FIT]) == canonical(
            refit, right[FIT]
        ):
            metadata.append(rel)
        else:
            different.append(rel)
    return dict(
        training=ma["training"],
        calibration=ma["calibration"],
        total=len(left),
        byte_identical=len(left) - len(changed),
        frozen_manifest=digest(a / "manifest.json"),
        refit_manifest=digest(b / "manifest.json"),
        equivalent_json=metadata,
        equivalent_arrays=storage,
        different=different,
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frozen", type=Path, default=FROZEN)
    p.add_argument("--refit", type=Path, default=Path(".local/refitted-models"))
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    report = compare(args.frozen, args.refit)
    if args.out:
        store_json(args.out, report)
    print(json.dumps(report, indent=2))
    if report["different"]:
        raise SystemExit("Some parameters changed. Inspect them before reusing the new fit.")


if __name__ == "__main__":
    main()

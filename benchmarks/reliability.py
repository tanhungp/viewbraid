"""Fit measurement success independently from identity using the real association labels."""

import argparse
from pathlib import Path

from threadpoolctl import threadpool_limits

from mtmc.diffusion import Settings
from mtmc.reliability import measurement_fields
from mtmc.runtime import LAYOUT, WORK, store_json
from mtmc.search import detector_kind

from .corpus import SPLITS
from .diffusion import folds
from .train import Dataset, Rows


def train(out: Path) -> None:
    sessions = SPLITS["fit"]
    versions = {detector_kind(s, LAYOUT["seven"]) for s in sessions}
    if len(versions) != 1:
        raise ValueError("Inconsistent training detectors")
    data = [Dataset.read(s, layout, vision=False) for s in sessions for layout in LAYOUT]
    eligible = Rows()
    identity = Rows()
    for d in data:
        if d.layout == "seven":
            eligible.add(measurement_fields(d.x), d.ids >= 0)
    eligible.fit("measurement", out)
    for d, net in folds(data, Settings()):
        for pid, probe in d.probes():
            use = (d.ids >= 0) & (d.x.time != probe.seed.t)
            identity.add(net.fields(probe), d.ids == pid, use)
    identity.fit("identity", out)
    store_json(
        out / "reliability.json",
        dict(
            training=sessions,
            detector=versions.pop(),
            measurements=sum(map(len, eligible.labels)),
            identity_examples=sum(map(len, identity.labels)),
        ),
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=WORK / "reliability")
    args = p.parse_args()
    with threadpool_limits(limits=1):
        train(args.out)


if __name__ == "__main__":
    main()

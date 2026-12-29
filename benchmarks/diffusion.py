"""Fit a listwise retrieval model on recording-wise cross-fitted graph features."""

import argparse
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from mtmc.appearance import matrix
from mtmc.diffusion import Diffusion, Gallery, Ranker, Settings
from mtmc.links import Links
from mtmc.runtime import LAYOUT, WORK, store_json
from mtmc.search import detector_kind

from .corpus import SPLITS
from .sequence import TrainingGraph
from .sequence import fit as trajectory_fit
from .topology import fit_topology
from .train import Dataset, Rows, add_edges


@dataclass
class Listwise:
    values: np.ndarray
    target: np.ndarray
    start: np.ndarray
    groups: np.ndarray

    @classmethod
    def make(cls, x: np.ndarray, y: np.ndarray, tick: np.ndarray) -> "Listwise":
        """One unit of supervision at each report with a matching observation.

        Share its mass uniformly across all simultaneous correct detections.
        A tick without a positive cannot teach an ordering. Keep those rows
        for the subsequent fit of the decision statistic.
        """
        if not len(x) or len(x) != len(tick) or len(x) != len(y) or np.any(np.diff(tick) < 0):
            raise ValueError("Expected ordered query-time groups")
        _, group = np.unique(tick, return_inverse=True)
        count = np.bincount(group, weights=y)[group]
        use = count > 0
        if not use.any():
            raise ValueError("No comparable positive observations")
        _, start, ids = np.unique(group[use], return_index=True, return_inverse=True)
        return cls(x[use].astype(float), y[use] / count[use], start, ids)

    def loss(self, weights: np.ndarray, penalty: float) -> tuple[float, np.ndarray]:
        logits = self.values @ weights
        relative = logits - np.maximum.reduceat(logits, self.start)[self.groups]
        scores = np.exp(relative)
        mass = np.add.reduceat(scores, self.start)
        loss = np.log(mass).sum() - self.target @ relative + 0.5 * penalty * (weights @ weights)
        grad = (scores / mass[self.groups] - self.target) @ self.values + penalty * weights
        return float(loss), grad


def folds(data: list[Dataset], settings: Settings) -> Iterator[tuple[Dataset, Diffusion]]:
    for held in SPLITS["fit"]:
        fold = tuple(s for s in SPLITS["fit"] if s != held)
        edges = Rows()
        for d in data:
            if d.recording in fold and d.layout == "seven":
                add_edges(d, edges)
        edge = edges.fit("edge")
        topology = fit_topology(fold)
        for d in data:
            if d.recording != held:
                continue
            print("Scoring out-of-recording", fold, "->", held, d.layout, flush=True)
            x = d.x
            gallery = Gallery.build(x, settings)
            net = Diffusion.build(gallery, Links.build(x, edge, topology).walk)
            yield d, net


def examples(
    data: list[Dataset], settings: Settings
) -> tuple[tuple[str, ...], np.ndarray, np.ndarray, np.ndarray]:
    features, truth, index = [], [], []
    offset = 0
    schema: tuple[str, ...] = ()
    for d, net in folds(data, settings):
        x = d.x
        for pid, probe in d.probes():
            fields = net.fields(probe)
            if schema and tuple(fields) != schema:
                raise ValueError("Incompatible diffusion columns")
            schema = tuple(fields)
            use = x.time != probe.seed.t
            features.append(matrix(fields)[use])
            truth.append(d.ids[use] == pid)
            index.append(offset + x.time[use])
            offset += x.obs.shape[0]
    return schema, np.concatenate(features), np.concatenate(truth), np.concatenate(index)


def fit(
    names: tuple[str, ...],
    values: np.ndarray,
    y: np.ndarray,
    tick: np.ndarray,
    *,
    penalty: float = 10.0,
) -> tuple[Ranker, dict]:
    task = Listwise.make(values, y, tick)
    result = minimize(
        task.loss,
        np.zeros(len(names)),
        args=(penalty,),
        jac=True,
        method="L-BFGS-B",
        options=dict(ftol=1e-12, maxiter=500, maxcor=30),
    )
    if not result.success:
        raise ValueError(f"Listwise fit failed: {result.message}")
    # This monotone rescaling has no influence on ranking. Final winner reliability
    # is estimated independently on the development recording.
    score = (values @ result.x).reshape(-1, 1)
    adjust = LogisticRegression(max_iter=1000, random_state=77).fit(score, y)
    model = Ranker(
        dict(zip(names, result.x.tolist(), strict=True)),
        float(adjust.coef_[0, 0]),
        float(adjust.intercept_[0]),
    )
    info = dict(
        objective=float(result.fun),
        penalty=penalty,
        steps=int(result.nit),
        groups=len(task.start),
        candidates=len(y),
        correct=int(y.sum()),
    )
    return model, info


def train(out: Path, *, trajectory: bool = False) -> None:
    parts = SPLITS["fit"]
    detectors = {detector_kind(s, LAYOUT["seven"]) for s in parts}
    if len(detectors) != 1:
        raise ValueError("Inconsistent report detectors")
    settings = Settings()
    data = [Dataset.read(s, layout, vision=False) for s in parts for layout in LAYOUT]
    if trajectory:
        graphs = [TrainingGraph.build(d, memory=True, net=net) for d, net in folds(data, settings)]
        sequence, info = trajectory_fit(graphs, memory=True)
        if not info["converged"]:
            raise ValueError("Trajectory fit failed")
        store_json(
            out,
            dict(
                detector=detectors.pop(),
                training=parts,
                settings=asdict(settings),
                trajectory=sequence.export(),
                fit=info,
            ),
        )
        print("Fitted", out, info, flush=True)
        return
    model, info = fit(*examples(data, settings))
    store_json(
        out,
        dict(
            detector=detectors.pop(),
            training=parts,
            settings=asdict(settings),
            ranker=asdict(model),
            fit=info,
        ),
    )
    print("Fitted", out, info, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=WORK / "diffusion.json")
    parser.add_argument(
        "--trajectory", action="store_true", help="Fit a CRF with the same graph features"
    )
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        train(args.out, trajectory=args.trajectory)


if __name__ == "__main__":
    main()

"""Fit conditional trajectories, summing over every compatible view of the target."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from mtmc.appearance import matrix
from mtmc.diffusion import Diffusion, sequence_fields
from mtmc.runtime import LAYOUT, WORK, store_json
from mtmc.search import detector_kind
from mtmc.sequence import Parameters, allowed, marginalize, observations, transitions

from .corpus import SPLITS
from .topology import fit_topology
from .train import Dataset


@dataclass
class TrainingGraph:
    names: tuple[str, ...]
    links: tuple[str, ...]
    x: np.ndarray
    edges: np.ndarray
    times: np.ndarray
    slots: np.ndarray
    valid: np.ndarray
    targets: np.ndarray

    @classmethod
    def build(cls, d: Dataset, *, memory: bool, net: Diffusion | None = None) -> "TrainingGraph":
        if d.recording not in SPLITS["fit"]:
            raise ValueError("Unexpected recording for conditional likelihood")
        other = tuple(s for s in SPLITS["fit"] if s != d.recording)
        topo = fit_topology(other)
        x = d.x
        selections = list(d.probes())
        people = np.array([p for p, _ in selections])
        probes = [a for _, a in selections]
        h = 8 if memory else 1
        valid = allowed(x, probes, h)
        truth = np.zeros_like(valid)
        truth[x.time, :, x.slot + h] = d.ids[:, None] == people
        truth[:, :, h:] &= valid[:, :, h:]
        truth[:, :, :h] = ~truth[:, :, h:].any(axis=2, keepdims=True) & valid[:, :, :h]
        names, edges = transitions(x, topo, memory=memory)
        arrays = []
        for probe in probes:
            features = (
                observations(x.query(probe)) if net is None else sequence_fields(net.fields(probe))
            )
            arrays.append(matrix(features))
        rows = np.stack(arrays, axis=1).astype(float)
        return cls(tuple(features), names, rows, edges, x.time, x.slot + h, valid, truth)

    def loss(self, theta: np.ndarray) -> tuple[float, np.ndarray]:
        size = len(self.names)
        measurements = self.x.reshape(-1, size)
        paths = self.edges.reshape(-1, len(self.links))
        state = np.zeros(self.valid.shape)
        state[self.times, :, self.slots] = (measurements @ theta[:size]).reshape(self.x.shape[:2])
        edge = (paths @ theta[size:]).reshape(self.edges.shape[:-1])
        full, p, q = marginalize(state, edge, self.valid)
        restricted, u, v = marginalize(state, edge, self.targets)
        node_gradient = (p - u)[self.times, :, self.slots].ravel() @ measurements
        edge_gradient = (q - v).ravel() @ paths
        return full - restricted, np.r_[node_gradient, edge_gradient]


def fit(
    graphs: list[TrainingGraph], *, memory: bool, penalty: float = 10.0
) -> tuple[Parameters, dict]:
    first = graphs[0]
    if not all(g.names == first.names and g.links == first.links for g in graphs):
        raise ValueError("Model feature mismatch between training scenes")
    size = len(first.names)
    initial = np.zeros(size + len(first.links))
    scale_u = np.sqrt(
        np.mean(
            [np.einsum("nqk,nqk->k", g.x, g.x) / np.prod(g.x.shape[:2]) for g in graphs], axis=0
        )
    )
    scale_e = np.sqrt(
        np.mean(
            [
                np.einsum("tijk,tijk->k", g.edges, g.edges) / np.prod(g.edges.shape[:-1])
                for g in graphs
            ],
            axis=0,
        )
    )
    scale = np.maximum(0.10, np.r_[scale_u, scale_e])
    calls = 0
    start = monotonic()

    def fun(beta: np.ndarray) -> tuple[float, np.ndarray]:
        nonlocal calls
        theta = beta / scale
        loss = 0.5 * penalty * float(theta @ theta)
        grad = penalty * theta
        for graph in graphs:
            value, change = graph.loss(theta)
            loss += value
            grad += change
        calls += 1
        if calls == 1 or calls % 10 == 0:
            print("Evaluation", calls, round(loss, 3), round(monotonic() - start, 1), flush=True)
        return loss, grad / scale

    result = minimize(
        fun,
        initial,
        method="L-BFGS-B",
        jac=True,
        options=dict(maxiter=600, ftol=1e-10, maxcor=60, maxls=30),
    )
    if not np.isfinite(result.fun):
        raise ValueError("Non-finite sequence objective")
    w = result.x / scale
    model = Parameters(
        dict(zip(first.names, w[:size].tolist(), strict=True)),
        dict(zip(first.links, w[size:].tolist(), strict=True)),
        memory,
    )
    info = dict(
        steps=int(result.nit),
        evaluations=int(result.nfev),
        objective=float(result.fun),
        converged=bool(result.success),
        reason=str(result.message),
        l2=penalty,
    )
    return model, info


def train(out: Path, *, memory: bool) -> None:
    data = []
    parts = SPLITS["fit"]
    versions = {detector_kind(s, LAYOUT["seven"]) for s in parts}
    if len(versions) != 1:
        raise ValueError("Inconsistent detectors")
    for s in parts:
        for layout in LAYOUT:
            d = Dataset.read(s, layout, vision=False)
            batch = TrainingGraph.build(d, memory=memory)
            print("Training", s, layout, batch.x.shape, batch.edges.shape, flush=True)
            data.append(batch)
            del d
    model, info = fit(data, memory=memory)
    out.mkdir(exist_ok=True, parents=True)
    fit_topology(parts).save(out / "topology.npz")
    store_json(
        out / "sequence.json",
        dict(parameters=model.export(), fit=info, detector=versions.pop(), recordings=parts),
    )
    print("Fitted", out, info, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=WORK / "sequence")
    parser.add_argument("--single-unknown", action="store_true", help="Remove latent camera states")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        train(args.out, memory=not args.single_unknown)


if __name__ == "__main__":
    main()

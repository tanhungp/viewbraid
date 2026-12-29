"""Fit the retrieval and graph models on complete synchronized recordings."""

import argparse
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from time import monotonic

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from mtmc.appearance import Attachment, Columns, Features, Probe, matrix
from mtmc.association import Estimator, association_fields
from mtmc.dino import aligned
from mtmc.fusion import Motion
from mtmc.graph import DIST
from mtmc.links import Links, edge_features, nearby
from mtmc.model_io import export
from mtmc.runtime import LAYOUT, WORK, store_json
from mtmc.scene import Scene, Seed
from mtmc.search import detector_kind
from mtmc.topology import Topology

from .corpus import SPLITS
from .draw_features import draws
from .topology import fit_topology


@dataclass
class Dataset:
    """Only this benchmark adapter can pair inference inputs with target labels."""

    recording: str
    layout: str
    x: Features
    ids: np.ndarray
    starts: list[tuple[int, Probe]]

    @classmethod
    def read(cls, s: str, layout: str, *, vision: bool) -> "Dataset":
        if s not in SPLITS["fit"]:
            raise ValueError("Model fitting requires training recordings")
        cams = LAYOUT[layout]
        sc = Scene(s, cams)
        motion = Motion(s, cams, sc.obs, 10)
        vectors = aligned(s, sc.obs, cams) if vision else None
        x = Features(sc.obs, motion, Attachment.read(s, cams), vectors)
        starts = [
            (pid, Probe(seed, frame, vec))
            for pid, frame, seed, vec in draws(s, vision=vision)
            if seed.t < sc.T
        ]
        return cls(s, layout, x, sc.who[sc.obs.good], starts)

    def probes(self, samples: int = 6) -> Iterator[tuple[int, Probe]]:
        """Rough starts plus measured crops uniformly spread over each training trajectory."""
        yield from self.starts
        x = self.x
        for pid in np.unique(self.ids[self.ids >= 0]):
            matched = np.flatnonzero(self.ids == pid)
            locations = np.rint(np.linspace(0, len(matched) - 1, samples)).astype(int)
            for k in matched[np.unique(locations)]:
                seed = Seed(
                    int(x.time[k]), int(x.cam[k]), x.box[k], x.emb["intel"][k], x.emb["colour"][k]
                )
                vector = None if x.vision is None else x.vision[k]
                yield int(pid), Probe(seed, 30 * seed.t + 1, vector)


@dataclass
class Rows:
    names: tuple[str, ...] = ()
    values: list[np.ndarray] = field(default_factory=list)
    labels: list[np.ndarray] = field(default_factory=list)

    def add(self, fields: Columns, labels: np.ndarray, use: np.ndarray | None = None) -> None:
        if self.names and tuple(fields) != self.names:
            raise ValueError("Incompatible training sets")
        self.names = tuple(fields)
        x = matrix(fields)
        self.values.append(x if use is None else x[use])
        self.labels.append(labels if use is None else labels[use])

    def fit(self, role: str, out: Path | None = None) -> Estimator:
        x, y = np.concatenate(self.values), np.concatenate(self.labels)
        if not np.any(y) or np.all(y):
            raise ValueError("Training requires both matching and competing observations")
        print("Fitting", role, x.shape, int(y.sum()), flush=True)
        model = HistGradientBoostingClassifier(
            learning_rate=0.085,
            max_iter=80,
            max_leaf_nodes=11,
            min_samples_leaf=128,
            l2_regularization=12.0,
            early_stopping=False,
            random_state=1207,
        ).fit(x, y)
        if out is not None:
            export(model, out / f"{role}.npz", x, schema=self.names)
        return Estimator(self.names, model)


@dataclass
class Base:
    direct: Estimator
    edge: Estimator
    topology: Topology


def add_edges(d: Dataset, edges: Rows, generic: Rows | None = None) -> None:
    if d.recording not in SPLITS["fit"] or d.layout != "seven":
        raise ValueError("Edge fitting requires a complete training recording")
    x = d.x
    # Each labelled pair once. Missing annotations are unknown for the identity-link task.
    i, j = nearby(x.time)
    ok = (d.ids[i] >= 0) & (d.ids[j] >= 0)
    i, j = i[ok], j[ok]
    fields = edge_features(x, i, j)
    labels = d.ids[i] == d.ids[j]
    if generic is not None:
        generic.add(fields, labels)
    fields["distance"] = DIST[x.cam[i], x.cam[j]]
    edges.add(fields, labels)


def fit_base(sessions: tuple[str, ...], data: list[Dataset], *, dest: Path | None = None) -> Base:
    if not sessions or not set(sessions) <= set(SPLITS["fit"]):
        raise ValueError("Unregistered training recording")
    direct, edges, generic = Rows(), Rows(), Rows()
    for d in data:
        if d.recording not in sessions:
            continue
        x = d.x
        for pid, probe in d.probes():
            direct.add(x.query(probe), d.ids == pid, x.time != probe.seed.t)
        if d.layout == "seven":
            add_edges(d, edges, generic if dest is not None else None)
    topology = fit_topology(sessions)
    if dest is not None:
        generic.fit("generic", dest)
        topology.save(dest / "topology.npz")
        fit_topology(sessions, shifted=True).save(dest / "shifted.npz")
    return Base(direct.fit("direct", dest), edges.fit("edge", dest), topology)


def cross_fit(data: list[Dataset]) -> Rows:
    rows = Rows()
    for held in SPLITS["fit"]:
        fold = tuple(s for s in SPLITS["fit"] if s != held)
        print("Building out-of-recording predictions", fold, "->", held, flush=True)
        base = fit_base(fold, data)
        for d in data:
            if d.recording != held:
                continue
            x = d.x
            links = Links.build(x, base.edge, base.topology)
            for pid, probe in d.probes():
                fields = x.query(probe)
                scores = association_fields(x, fields, base.direct.score(fields), links)
                rows.add(scores, d.ids == pid, x.time != probe.seed.t)
    return rows


def train(out: Path, *, vision: bool) -> None:
    start = monotonic()
    out.mkdir(parents=True, exist_ok=True)
    parts = SPLITS["fit"]
    detectors = {detector_kind(s, LAYOUT["seven"]) for s in parts}
    if len(detectors) != 1:
        raise ValueError("Inconsistent training detectors")
    data = [Dataset.read(s, layout, vision=vision) for s in parts for layout in LAYOUT]
    counts = {
        f"{d.recording}_{d.layout}": dict(
            starts=sum(1 for _ in d.probes()),
            rough=len(d.starts),
            candidates=len(d.ids),
            labelled=int((d.ids >= 0).sum()),
        )
        for d in data
    }
    print(counts, flush=True)
    head = cross_fit(data)
    head.fit("head", out)
    del head
    fit_base(parts, data, dest=out)
    store_json(
        out / "fit.json",
        dict(training=parts, vision=vision, counts=counts, detector=detectors.pop()),
    )
    print("Completed", out, "in", round(monotonic() - start, 1), "seconds", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=WORK / "association")
    ap.add_argument("--vision", action="store_true", help="Also use cached DINOv2 features")
    args = ap.parse_args()
    with threadpool_limits(limits=1):
        train(args.out, vision=args.vision)


if __name__ == "__main__":
    main()

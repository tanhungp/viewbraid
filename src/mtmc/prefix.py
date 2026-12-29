"""Prefix-only graph retrieval on a recording, including its unlabelled pre-selection history."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import softmax

from .appearance import Attachment, Columns, Features, Probe, dot
from .diffusion import Diffusion, Ranker, Settings, competing_mass
from .download import R
from .graph import DIST
from .links import History, Predictor, edge_features, nearby, reciprocal
from .scene import Obs, norm
from .topology import Topology
from .tracks import solve


@dataclass
class LocalTracks:
    token: np.ndarray
    confidence: np.ndarray


def index(recording: str, cameras: tuple[int, ...], obs: Obs, end: int | None = None) -> Features:
    """Rebuild local tracks after cutting off all detections beyond the last available tick."""
    count = obs.shape[0] if end is None else end
    if not 1 <= count <= obs.shape[0]:
        raise ValueError("Invalid observation prefix")
    width = max(1, int(obs.good[:count].sum(1).max()))
    observed = obs.slice((slice(None, count), slice(None, width)))
    if not observed.good.any():
        raise ValueError("No observations in prefix")
    motion = LocalTracks(np.full(observed.shape, -1, int), np.zeros(observed.shape))
    attachment = Attachment({}, {})
    stop = 10 * (count - 1) + 1
    for cam in cameras:
        with np.load(R / f"{recording}_{cam}.obs.npz", allow_pickle=False) as f:
            rows = f["dense"]
        rows = rows[rows[:, 0] < stop]
        tracks = solve(rows, stop, 10)
        tokens = np.where(tracks["ids"] >= 0, tracks["ids"] * 10 + cam, -1)
        attachment.rows[cam] = rows
        attachment.tokens[cam] = tokens
        report = (rows[:, 0] % 10 == 0) & (rows[:, 1] >= 0.35)
        slots = observed.cam == cam
        np.testing.assert_array_equal(rows[report, 2:6], observed.box[slots])
        motion.token[slots] = tokens[report]
        motion.confidence[slots] = tracks["link"][report]
    return Features(observed, motion, attachment)


def running(values: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the running sum and observation count per group in chronological order."""
    order = np.argsort(groups, kind="stable")
    out = np.empty(values.shape, dtype=float)
    count = np.empty(len(order), int)
    # Accumulate each group independently. Even the rounding of an earlier
    # camera's sum must not depend on future observations of another camera.
    for indices in np.split(order, np.flatnonzero(np.diff(groups[order])) + 1):
        out[indices] = np.cumsum(values[indices], axis=0, dtype=float)
        count[indices] = np.arange(1, len(indices) + 1)
    return out, count


def by_time(values: np.ndarray, time: np.ndarray, length: int) -> np.ndarray:
    """Include simultaneous measurements together, regardless of their slot order."""
    ends = np.searchsorted(time, np.arange(length), side="right")
    sums = np.vstack((np.zeros(values.shape[1]), np.cumsum(values, axis=0, dtype=float)))
    return sums[ends]


def descriptors(x: Features) -> tuple[History, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Only raw appearance, geometry and prefix-local Kalman tokens enter here."""
    centered, pooled = {}, {}
    for key in ("intel", "colour"):
        features = x.emb[key]
        group_sum, _ = running(features, x.group)
        pooled[key] = norm(group_sum)
        cam_sum, cam_count = running(features, x.cam)
        # The last row in a simultaneous camera block includes all alternatives.
        same = x.time * (int(x.cam.max()) + 1) + x.cam
        last = np.zeros(int(same.max()) + 1, dtype=int)
        np.maximum.at(last, same, np.arange(len(same)))
        rows = last[same]
        centered[key] = norm(features - cam_sum[rows] / cam_count[rows, None])
    coherence = dot(x.emb["intel"], pooled["intel"])
    length = x.obs.shape[0]
    count = np.cumsum(np.bincount(x.time, minlength=length))
    avg = by_time(x.emb["intel"], x.time, length) / np.maximum(1, count[:, None])
    f = norm(x.emb["intel"] - avg[x.time])
    track, size = running(f, x.group)
    tracks = norm(track)
    return History(centered, pooled, coherence), avg, tracks, size, norm(f + tracks)


def directed_retrieval(
    vectors: np.ndarray,
    group: np.ndarray,
    time: np.ndarray,
    count: np.ndarray,
    settings: Settings,
    *,
    batch: int = 128,
) -> csr_matrix:
    """Top-k rows in the current prefix. Future observations never enter even a tied vote."""
    if batch < 1 or not len(group) or np.any(np.diff(time) < 0) or np.any(count < 1):
        raise ValueError("Expected nonempty chronological prefixes")
    n = len(group)
    k = min(settings.neighbors, n)
    indices = np.zeros((n, k), dtype=np.int32)
    weights = np.zeros((n, k), dtype=float)
    for start in range(0, n, batch):
        end = min(n, start + batch)
        stop = int(np.searchsorted(time, time[end - 1], side="right"))
        block = vectors[start:end] @ vectors[:stop].T
        for row, u in enumerate(range(start, end)):
            limit = int(np.searchsorted(time, time[u], side="right"))
            eligible = np.flatnonzero(group[:limit] != group[u])
            if not len(eligible):
                continue
            scores = block[row, eligible]
            if len(eligible) > k:
                chosen = np.argpartition(-scores, k - 1)[:k]
                # Fixed slot order at a tie, including a future change in matrix width.
                last = scores[chosen].min()
                higher = np.flatnonzero(scores > last)
                equal = np.flatnonzero(scores == last)
                eligible = eligible[np.r_[higher, equal[: k - len(higher)]]]
            logits = settings.temperature * block[row, eligible] - 0.5 * np.log(count[eligible])
            indices[u, : len(eligible)] = eligible
            weights[u, : len(eligible)] = softmax(logits)
    graph = csr_matrix(
        (weights.ravel(), indices.ravel(), np.arange(0, weights.size + 1, k)), shape=(n, n)
    )
    graph.eliminate_zeros()
    graph.sort_indices()
    return graph


def directed_links(
    x: Features, history: History, edge: Predictor, topology: Topology | None
) -> csr_matrix:
    i, j = nearby(x.time)
    f = edge_features(x, i, j, history=history)
    if topology is not None:
        f["distance"] = DIST[x.cam[i], x.cam[j]]
    z = edge.logits(f) if len(i) else np.empty(0)
    if topology is not None:
        z = z + topology.adjustment(i, j, x.time[j] - x.time[i], x.cam, x.box)
    # Reciprocal denominators are grouped by exact time, source node and camera.
    # Discard future destinations before computing the outgoing mass of any row.
    u = reciprocal(i, j, x.time, x.cam, z).tocoo()
    keep = x.time[u.col] <= x.time[u.row]
    weights = csr_matrix((u.data[keep], (u.row[keep], u.col[keep])), shape=u.shape)
    total = np.ravel(weights.sum(axis=1))
    return weights.multiply((1 / np.maximum(1.0, total))[:, None]).tocsr()


@dataclass
class Prefix:
    x: Features
    settings: Settings
    offsets: np.ndarray
    tracks: np.ndarray
    mixed: np.ndarray
    layers: tuple[np.ndarray, ...]
    temporal: csr_matrix

    @classmethod
    def build(
        cls, x: Features, edge: Predictor, topology: Topology | None, settings: Settings
    ) -> "Prefix":
        history, avg, tracks, count, mixed = descriptors(x)
        temporal = directed_links(x, history, edge, topology)
        remote = directed_retrieval(mixed, x.group, x.time, count, settings)
        previous = mixed
        layers = []
        for walk in (remote, temporal, remote):
            previous = norm(previous + walk @ previous)
            layers.append(previous)
        return cls(x, settings, avg, tracks, mixed, tuple(layers), temporal)

    def anchor(self, probe: Probe) -> np.ndarray:
        x = self.x
        support = x.attachment.weights(probe.seed, probe.frame, x.tracks)
        end = np.searchsorted(x.time, probe.seed.t, side="right")
        last = np.full(len(x.tracks), -1)
        np.maximum.at(last, x.group[:end], np.arange(end))
        have = last >= 0
        a = norm(probe.seed.feat - self.offsets[probe.seed.t])
        return norm(a + support[have] @ self.tracks[last[have]])

    def fields(self, probe: Probe) -> Columns:
        """Each query vector depends on its original seed and a running sum up to that tick."""
        x = self.x
        t = x.time
        length = x.obs.shape[0]
        anchor = self.anchor(probe)
        beta = self.settings.temperature
        out = {"crop": x.emb["intel"] @ probe.seed.feat, "mixed": self.mixed @ anchor}
        q = np.broadcast_to(anchor, (length, len(anchor)))
        for index, nodes in enumerate(self.layers, 1):
            z = dot(nodes, q[t])
            w = np.exp(beta * (z - 1))
            mass = by_time(w[:, None], t, length)
            reference = by_time(nodes * w[:, None], t, length) / np.maximum(
                mass, np.finfo(float).tiny
            )
            q = norm(q + reference)
            out[f"layer_{index}"] = dot(nodes, q[t])
        final = self.layers[-1]
        score = out["layer_3"]
        out["reference"] = final @ anchor
        out["local"] = self.temporal @ score
        out["detector"] = x.conf
        out["overlap"] = x.static["overlap"]
        out["colour"] = x.emb["colour"] @ probe.seed.col
        negative = competing_mass(x, np.exp(beta * (score - 1)))
        other = norm(by_time(negative[:, None] * final, t, length))
        out["distractor"] = dot(final, other[t])
        return out

    def scores(self, probe: Probe, ranker: Ranker) -> Columns:
        data = self.fields(probe)
        out = {
            "prefix_diffusion": self.x.expand(Diffusion.fixed(data)),
            "prefix_listwise": self.x.expand(ranker.score(data)),
        }
        # The seed may be up to half a second beyond its rounded report. Only
        # subsequent whole-second reports can be produced without seeing ahead.
        for value in out.values():
            value[: probe.seed.t + 1] = -1e6
        return out

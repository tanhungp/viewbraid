"""Linear-chain conditional random field with uncertain, unreported camera states."""

from dataclasses import dataclass

import numpy as np
from scipy.special import logit

from .appearance import Columns, Features, Probe, matrix
from .graph import DIST, center, grid
from .links import edge_features
from .topology import Topology


def log_odds(p: np.ndarray) -> np.ndarray:
    eps = np.finfo(np.float32).eps
    return logit(p.astype(float).clip(eps, 1 - eps))


def observations(fields: Columns) -> Columns:
    """A low-dimensional alternative to separately classifying individual boxes."""
    out = {
        "measurement": np.ones_like(fields["conf"]),
        "quality": log_odds(fields["conf"]),
        "height": np.log(fields["height"]),
        "proportion": np.log(fields["aspect"]),
        "overlap": fields["overlap"],
        "track_length": np.log(fields["local_count"]),
        "coherence": fields["coherence"],
        "track_support": fields["track_support"],
        "same_camera": fields["same_camera"],
        "scale_change": np.abs(fields["relative_height"]),
        "elapsed": np.log1p(fields["elapsed"]),
        "competition": fields["competing_seed"],
    }
    for name in ("intel", "colour"):
        for suffix in ("", "_lead", "_pooled", "_pooled_lead", "_joint", "_seed_mix", "_centered"):
            out[name + suffix] = fields[name + suffix]
    return out


def transitions(
    x: Features, topology: Topology, *, memory: bool, variant: str = "real"
) -> tuple[tuple[str, ...], np.ndarray]:
    """Every measured step is allowed, as are arbitrary periods with no measurement.

    State zero represents the absence of a camera hypothesis. In the memory
    model, states 1 to 7 retain a latent camera while the output remains unknown.
    The remaining states denote the current frame's actual measurement slots.
    """
    if variant not in ("real", "generic", "permuted"):
        raise ValueError("Unknown map intervention")
    o = x.obs
    length, width = o.shape
    h = 8 if memory else 1
    camera = np.column_stack((np.tile(np.arange(h), (length, 1)), o.cam))
    a, b = camera[:-1, :, None], camera[1:, None, :]
    both = (a != 0) & (b != 0)
    map_ids = np.arange(8)
    if variant == "permuted":
        map_ids[1:] = np.random.default_rng(77).permutation(np.arange(1, 8))
    u, v = map_ids[a], map_ids[b]
    different = both & (a != b)
    cross = different & (variant != "generic")
    pair = topology.camera[1, u, v]
    prior = topology.distance[1, u, v]
    edge: Columns = {
        "same_camera": (a == b) & both,
        "distance": np.where(cross, DIST[u, v], 0),
        "pair_evidence": np.where(cross, log_odds(pair) - log_odds(prior), 0),
    }
    if memory:
        edge["outside_stay"] = (a == 0) & (b == 0)
        hidden = np.zeros(width + h, bool)
        hidden[1:h] = True
        edge["camera_stay"] = np.broadcast_to(hidden[:, None] & hidden, both.shape)
        edge["camera_to_measurement"] = np.broadcast_to(
            hidden[:, None] & (np.arange(width + h) >= h), both.shape
        )
        edge["measurement_to_camera"] = edge["camera_to_measurement"].transpose(0, 2, 1)

    # Compute high-dimensional appearance comparisons only at real measurement pairs.
    location = np.full(o.shape, -1, int)
    location[x.time, x.slot] = np.arange(len(x.time))
    t, k, dest_slot = np.nonzero(o.good[:-1, :, None] & o.good[1:, None, :])
    i, j = location[t, k], location[t + 1, dest_slot]
    f = edge_features(x, i, j)
    src = map_ids[x.cam[i]]
    dest = map_ids[x.cam[j]]
    cells = grid(center(x.box))
    spatial = topology.spatial[1, src, dest, cells[i], cells[j]]
    base = topology.camera[1, src, dest]
    measured = {
        "two_measurements": np.ones(len(i)),
        "same_view": f["same_camera"],
        "same_token": f["track"],
        "displacement": np.log1p(f["displacement"]),
        "size_change": f["scale"],
        "visual": f["intel"],
        "track_visual": f["intel_track"],
        "colour": f["colour"],
        "crowding": f["overlap"],
        "spatial_evidence": np.where(
            (src != dest) & (variant != "generic"), log_odds(spatial) - log_odds(base), 0
        ),
    }
    for key, value in measured.items():
        edge[key] = np.zeros(both.shape, dtype=float)
        edge[key][t, h + k, h + dest_slot] = value
    return tuple(edge), np.stack(list(edge.values()), axis=-1)


def marginalize(
    unary: np.ndarray, edges: np.ndarray, mask: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact scaled forward/backward algorithm for many queries sharing one graph.

    Returns the sum of log partitions, per-query state marginals and transition
    counts summed over queries. A mask restricts states, never associations.
    """
    if unary.ndim != 3 or unary.shape != mask.shape or not mask.any(axis=2).all():
        raise ValueError("Every query-time cell requires at least one feasible state")
    t, n, s = unary.shape
    if edges.shape != (t - 1, s, s) or t < 1:
        raise ValueError("Expected one transition matrix between adjacent times")
    peak = np.max(unary, axis=2, keepdims=True, where=mask, initial=-np.inf)
    emit = np.exp(np.where(mask, unary - peak, -np.inf))
    level = edges.max(axis=(1, 2), keepdims=True)
    move = np.exp(edges - level)
    alpha = np.empty_like(emit)
    alpha[0] = emit[0]
    mass = np.empty((t, n, 1))
    for k in range(t):
        if k:
            alpha[k] = (alpha[k - 1] @ move[k - 1]) * emit[k]
        mass[k] = alpha[k].sum(axis=1, keepdims=True)
        alpha[k] /= mass[k]
    z = float(np.log(mass).sum() + peak.sum() + n * level.sum())
    if not np.isfinite(z):
        raise FloatingPointError("Numerically singular sequence model")
    marginal = np.empty_like(emit)
    pairs = np.empty_like(move)
    back = np.ones((n, s))
    for k in range(t - 1, 0, -1):
        marginal[k] = alpha[k] * back
        message = emit[k] * back / mass[k]
        pairs[k - 1] = (alpha[k - 1].T @ message) * move[k - 1]
        back = message @ move[k - 1].T
    marginal[0] = alpha[0] * back
    return z, marginal, pairs


def allowed(x: Features, probes: list[Probe], hidden: int) -> np.ndarray:
    length, width = x.obs.shape
    valid = np.ones((length, len(probes), width + hidden), bool)
    valid[:, :, hidden:] = x.obs.good[:, None]
    for j, probe in enumerate(probes):
        t = probe.seed.t
        valid[t, j] = False
        valid[t, j, probe.seed.c if hidden > 1 else 0] = True
    return valid


@dataclass(frozen=True)
class Parameters:
    node: dict[str, float]
    edge: dict[str, float]
    memory: bool

    def export(self) -> dict:
        return dict(node=self.node, edge=self.edge, memory=self.memory)

    def scores(self, x: Features, fields: Columns, moves: np.ndarray, probe: Probe) -> np.ndarray:
        return self.infer(x, observations(fields), moves, probe)

    def infer(self, x: Features, data: Columns, moves: np.ndarray, probe: Probe) -> np.ndarray:
        if data.keys() != self.node.keys():
            raise ValueError("Wrong state feature set")
        h = 8 if self.memory else 1
        mask = allowed(x, [probe], h)
        values = np.zeros(mask.shape, float)
        weights = np.array([self.node[k] for k in data])
        values[x.time, 0, x.slot + h] = matrix(data) @ weights
        _, posterior, _ = marginalize(values, moves, mask)
        return posterior[:, 0, h:].clip(0, 1)

    def moves(self, x: Features, topology: Topology, variant: str = "real") -> np.ndarray:
        names, grid_values = transitions(x, topology, memory=self.memory, variant=variant)
        if set(names) != self.edge.keys():
            raise ValueError("Wrong transition feature set")
        return grid_values @ np.array([self.edge[k] for k in names])

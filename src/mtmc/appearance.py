"""One immutable probe, a soft attachment to local tracks, and competing observations."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .download import R
from .scene import Obs, Seed, iou, norm
from .tracks import cache

type Columns = dict[str, np.ndarray]


def matrix(fields: Mapping[str, np.ndarray], names: tuple[str, ...] | None = None) -> np.ndarray:
    order = tuple(fields) if names is None else names
    values = np.column_stack([fields[name] for name in order]).astype(np.float32, copy=False)
    if values.shape[1] != len(order) or not np.isfinite(values).all():
        raise ValueError("Expected one finite measurement per feature and candidate")
    return values


def group_mean(values: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Dense group numbers or camera IDs, without dependence on observation order."""
    mass = np.bincount(groups)
    summed = np.zeros((len(mass), values.shape[1]), dtype=np.float32)
    np.add.at(summed, groups, values)
    return summed / np.maximum(1, mass[:, None]).astype("f")


def dot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.einsum("ij,ij->i", a, b)


def lead(values: np.ndarray, seconds: np.ndarray) -> np.ndarray:
    """Signed lead over the best other observation. A singleton has no rival."""
    best = np.full(int(seconds.max()) + 1, -np.inf)
    np.maximum.at(best, seconds, values)
    top = values == best[seconds]
    ties = np.bincount(seconds, weights=top)
    second = best.copy()
    second[ties == 1] = -np.inf
    np.maximum.at(second, seconds[~top], values[~top])
    other = np.where(top, second[seconds], best[seconds])
    return np.where(np.isfinite(other), values - other, 0.0)


@dataclass(frozen=True)
class Attachment:
    """Candidate track support indexed by the actual 10 Hz clock, no label IDs."""

    rows: dict[int, np.ndarray]
    tokens: dict[int, np.ndarray]

    @classmethod
    def read(cls, recording: str, cameras: tuple[int, ...]) -> "Attachment":
        rows = {}
        tokens = {}
        for cam in cameras:
            with np.load(R / f"{recording}_{cam}.obs.npz", allow_pickle=False) as archive:
                rows[cam] = archive["dense"]
            ids = cache(recording, cam, 10)["ids"]
            if len(ids) != len(rows[cam]):
                raise ValueError("Stale tracking cache")
            tokens[cam] = np.where(ids >= 0, ids * 10 + cam, -1)
        return cls(rows, tokens)

    def weights(self, seed: Seed, frame: int, tracks: np.ndarray) -> np.ndarray:
        """Soft overlap weights preserve ambiguity and unused mass when no track fits."""
        rows = self.rows[seed.c]
        tokens = self.tokens[seed.c]
        # Presentation frame 1 is tick zero. Round to the nearest 3-frame sample.
        tick = frame // 3
        selected = (rows[:, 0] == tick) & (tokens >= 0)
        if not selected.any():
            return np.zeros(len(tracks), np.float32)
        overlap = iou(seed.box[None], rows[selected, 2:6])[0]
        weights = overlap / max(1.0, float(overlap.sum()))
        return ((tracks[:, None] == tokens[selected]) @ weights).astype("f")


@dataclass
class Probe:
    seed: Seed
    frame: int
    dino: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.frame < 1 or (self.frame - 1 + 15) // 30 != self.seed.t:
            raise ValueError("Probe frame and report time disagree")


class MotionIndex(Protocol):
    token: np.ndarray
    confidence: np.ndarray


class Features:
    """Compact node arrays in stable time/camera/slot order, independent of labels."""

    def __init__(
        self,
        obs: Obs,
        motion: MotionIndex,
        attachment: Attachment,
        vision: np.ndarray | None = None,
    ):
        self.obs = obs
        self.attachment = attachment
        good = obs.good
        self.time, self.slot = np.nonzero(good)
        if not len(self.time):
            raise ValueError("Empty observation set")
        self.box = obs.box[good]
        self.cam = obs.cam[good]
        self.conf = obs.conf[good]
        self.token = motion.token[good]
        if (self.token < 0).any():
            raise ValueError("A report candidate has no local detection token")
        self.tracks, self.group = np.unique(self.token, return_inverse=True)
        self.count = np.bincount(self.group)
        self.height = self.box[:, 3] - self.box[:, 1]
        self.width = self.box[:, 2] - self.box[:, 0]
        self.center = (self.box[:, 2:] + self.box[:, :2]) * 0.5
        self.emb: Columns = {"intel": obs.feat[good], "colour": obs.col[good]}
        self.stripes = norm(obs.col[good].reshape(len(self.time), 4, -1))
        self.vision = None
        if vision is not None:
            self.vision = vision[good]
            self.emb["cls"] = self.vision[:, 0]
            self.emb["parts"] = norm(self.vision[:, 1:].mean(1))
        self.means = {name: group_mean(x, self.cam) for name, x in self.emb.items()}
        self.pooled = {name: norm(group_mean(x, self.group)) for name, x in self.emb.items()}
        self.centered = {name: norm(x - self.means[name][self.cam]) for name, x in self.emb.items()}
        self.center_pooled = {
            name: norm(group_mean(x, self.group)) for name, x in self.centered.items()
        }
        self.static = self._static(motion)

    def _static(self, motion: MotionIndex) -> Columns:
        obs = self.obs
        a = obs.box
        wh = (
            np.minimum(a[:, :, None, 2:], a[:, None, :, 2:])
            - np.maximum(a[:, :, None, :2], a[:, None, :, :2])
        ).clip(min=0)
        crowd = (
            wh.prod(-1)
            * (obs.cam[:, :, None] == obs.cam[:, None, :])
            * (~np.eye(obs.shape[1], dtype=bool))
        )
        edge = np.minimum.reduce(
            [self.box[:, 0], self.box[:, 1], 1080 - self.box[:, 2], 720 - self.box[:, 3]]
        )
        features = {
            "conf": self.conf,
            "aspect": self.width / self.height,
            "height": self.height / 720,
            "edge_proximity": edge / self.height,
            "overlap": crowd.max(2)[obs.good] / (self.width * self.height),
            "local_count": self.count[self.group],
            "link": motion.confidence[obs.good],
            "coherence": dot(self.emb["intel"], self.pooled["intel"][self.group]),
            "candidates": np.bincount(self.time)[self.time],
        }
        return features

    def expand(self, values: np.ndarray, fill: float = -1e6) -> np.ndarray:
        scores = np.full(self.obs.shape, fill, dtype=float)
        scores[self.time, self.slot] = values
        return scores

    def query(self, probe: Probe) -> Columns:
        """No greedy gallery updates. The seed, context and alternatives stay separate."""
        a = probe.seed
        if not 0 <= a.t < self.obs.shape[0]:
            raise ValueError("Selection outside the shared clock")
        support = self.attachment.weights(a, probe.frame, self.tracks)
        source = {"intel": a.feat, "colour": a.col}
        if self.vision is not None:
            if probe.dino is None:
                raise ValueError("Missing probe descriptor")
            source.update(cls=probe.dino[0], parts=norm(probe.dino[1:].mean(0)))
        fields = self.static.copy()
        near = (self.time == a.t) & (self.cam == a.c)
        overlap = iou(a.box[None], self.box[near])[0]
        height = a.box[3] - a.box[1]
        fields.update(
            elapsed=np.abs((probe.frame - 1) / 30 - self.time),
            same_camera=self.cam == a.c,
            relative_height=np.log(self.height / height),
            probe_height=np.full(len(self.time), height / 720),
            probe_aspect=np.full(len(self.time), (a.box[2] - a.box[0]) / height),
            track_support=support[self.group],
            attachment=np.full(len(self.time), support.sum()),
        )
        stripes = np.einsum("nkd,kd->nk", self.stripes, norm(a.col.reshape(4, -1)))
        fields["colour_max"] = stripes.max(1)
        fields["colour_min"] = stripes.min(1)
        if self.vision is not None and probe.dino is not None:
            patches = np.einsum("nkd,kd->nk", self.vision[:, 1:], probe.dino[1:])
            fields["part_agreement"] = patches.mean(1)
            fields["part_min"] = patches.min(1)
        for key, query in source.items():
            x = self.emb[key]
            mean = self.means[key]
            offset = mean[a.c] if a.c < len(mean) else np.zeros_like(query)
            tracks = self.pooled[key]
            base = x @ query
            centered = self.centered[key] @ norm(query - offset)
            mixed = norm(query + support @ tracks)
            bank = (tracks @ mixed)[self.group]
            adapted = self.center_pooled[key] @ norm(
                norm(query - offset) + support @ self.center_pooled[key]
            )
            fields[key] = base
            fields[key + "_lead"] = lead(base, self.time)
            fields[key + "_centered"] = centered
            fields[key + "_pooled"] = bank
            fields[key + "_pooled_lead"] = lead(bank, self.time)
            fields[key + "_joint"] = adapted[self.group]
            fields[key + "_seed_mix"] = x @ mixed
            if key == "intel":
                # A different box in the clicked camera is evidence for a distractor.
                rivals = x @ x[near].T
                fields["competing_seed"] = (rivals * (1 - overlap)).max(1, initial=0)
                fields["versus_competitor"] = base - fields["competing_seed"]
        return fields

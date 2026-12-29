"""Replay data boundary. Only Observations and a single Seed enter inference."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from .ann import Z
from .download import R

FOUR = (3, 4, 6, 7)
SEVEN = tuple(Z)


def norm(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


@dataclass
class Obs:
    cam: np.ndarray
    box: np.ndarray
    conf: np.ndarray
    feat: np.ndarray
    col: np.ndarray

    @property
    def good(self):
        return self.cam > 0

    @property
    def shape(self):
        return self.cam.shape

    def slice(self, key):
        return Obs(*(getattr(self, k)[key] for k in ("cam", "box", "conf", "feat", "col")))


@dataclass
class Seed:
    t: int
    c: int
    box: np.ndarray
    feat: np.ndarray
    col: np.ndarray


def iou(a, b):
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    overlap = np.maximum(rb - lt, 0).prod(-1)
    union = (
        np.prod(a[:, 2:] - a[:, :2], axis=1)[:, None]
        + np.prod(b[:, 2:] - b[:, :2], axis=1)[None]
        - overlap
    )
    return overlap / np.maximum(union, 1)


def match(a, b, ids):
    out = np.full(len(a), -1, int)
    if len(b) and len(a):
        mat = iou(a, b)
        # Maximise number above IoU threshold first. Break ties by sum IoU.
        ii, jj = linear_sum_assignment(-(mat + (mat >= 0.5) * 100))
        g = mat[ii, jj] >= 0.5
        out[ii[g]] = ids[jj[g]]
    return out


class Scene:
    def __init__(self, s, cams=FOUR, threshold=0.35, root=R):
        self.s = s
        self.cams = cams
        streams = {}
        for c in cams:
            with np.load(root / f"{s}_{c}.obs.npz") as f:
                streams[c] = {k: f[k] for k in f.files}
        nt = min(int(z["n"]) for z in streams.values())
        self.T = nt
        self.labels: list[list[tuple[int, int, np.ndarray, np.ndarray]]] = [[] for k in range(nt)]
        observations: list[list[tuple[int, np.ndarray, float, np.ndarray, int]]] = [
            [] for k in range(nt)
        ]
        for c, z in streams.items():
            rows = z["labels"]
            ds = z["actual"]
            for t in range(nt):
                ix = np.flatnonzero(rows[:, 0] == t)
                labels = rows[ix]
                ids = labels[:, 1].astype(int)
                for h, (_, pid, *bb) in zip(ix, labels):
                    self.labels[t].append((int(pid), c, np.array(bb), z["lv"][h]))
                sel = np.flatnonzero((ds[:, 0] == t) & (ds[:, 1] >= threshold))
                who = match(ds[sel, 2:], labels[:, 2:], ids)
                for j, pid in zip(sel, who):
                    observations[t].append((c, ds[j, 2:], ds[j, 1], z["dv"][j], pid))
        m = max(map(len, observations))
        cam = np.zeros((nt, m), int)
        box = np.zeros((nt, m, 4), np.float32)
        vec = np.zeros((nt, m, 512), np.float32)
        conf = np.zeros((nt, m), np.float32)
        who = np.full((nt, m), -2, int)
        for t, group in enumerate(observations):
            for j, (c, b, q, v, p) in enumerate(group):
                cam[t, j] = c
                box[t, j] = b
                conf[t, j] = q
                vec[t, j] = v
                who[t, j] = p
        self.obs = Obs(cam, box, conf, vec[:, :, :256].copy(), vec[:, :, 256:].copy())
        self.who = who
        self.people = sorted({x[0] for group in self.labels for x in group})

    def truth(self, p):
        views = np.zeros((self.T, 8), bool)
        for t, row in enumerate(self.labels):
            for pid, c, *_ in row:
                if p == pid:
                    views[t, c] = True
        return views

    def anchor(self, p, kind):
        vis = np.flatnonzero(self.truth(p).any(1))
        if kind == "first":
            t = vis[0]
        elif kind == "mid":
            t = vis[np.argmin(abs(vis - (self.T - 1) / 2))]
        else:
            t = int(kind)
        candidates = [(c, b, v) for pid, c, b, v in self.labels[t] if pid == p]
        c, b, v = max(candidates, key=lambda e: np.prod(e[1][2:] - e[1][:2]))
        return Seed(int(t), c, b, v[:256], v[256:])

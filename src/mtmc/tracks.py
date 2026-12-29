"""Per-camera motion-only tracker with independent (position, velocity) filters.
State = centre x/y, log width/height and their velocities. No test identities
or annotation inputs. The scoring layer never sees the raw detector arrays.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from .download import R
from .scene import iou


def measure(box):
    return np.column_stack(
        [
            0.5 * (box[:, :2] + box[:, 2:]),
            np.log(np.maximum(2, box[:, 2:] - box[:, :2])),
        ]
    )


def decode(x):
    half = 0.5 * np.exp(np.clip(x[:, 2:], 0.69, 7.2))
    return np.column_stack([x[:, :2] - half, x[:, :2] + half])


def limit(box):
    return np.clip(box, [0, 0, 0, 0], [1080, 720, 1080, 720])


@dataclass
class State:
    x: np.ndarray
    v: np.ndarray
    a: np.ndarray
    b: np.ndarray
    d: np.ndarray
    tick: int
    last: int
    track: int
    count: int = 1

    def step(self, t):
        dt = (t - self.tick) / 10
        h = np.exp(self.x[3])
        noise = np.array([h * 0.94, h * 0.71, 1.05, 0.68]) ** 2
        # Integrated white acceleration, plus small position diffusion.
        self.x += self.v * dt
        self.x[2:] = np.clip(self.x[2:], np.log([4, 9]), np.log([1000, 960]))
        self.a += (
            2 * dt * self.b
            + dt**2 * self.d
            + noise * (dt**3 / 3)
            + dt * np.array([h * 0.038, h * 0.034, 0.09, 0.06]) ** 2
        )
        self.b += dt * self.d + noise * (dt**2 / 2)
        self.d += noise * dt
        self.tick = t

    def update(self, z, r, t):
        residual = z - self.x
        denom = self.a + r
        k = self.a / denom
        kv = self.b / denom
        self.x += k * residual
        self.v += kv * residual
        self.d -= self.b * kv
        self.b *= 1 - k
        self.a *= 1 - k
        self.last = t
        self.count += 1


def variances(box, score):
    h = box[:, 3] - box[:, 1]
    base = np.column_stack(
        [2 + 0.046 * h, 2 + 0.043 * h, np.full(len(h), 0.175), np.full(len(h), 0.113)]
    )
    return (base * (1 + 0.63 * (1 - score[:, None]))) ** 2


def solve(ds, nframes, rate, kind="kf", *, project_size=True, posterior=None):
    """Returns per-detection local id and link strength. Frames are in 0.1 s.
    Also returns pre-update forecasts for very short missed detections.
    For diagnostics, posterior collects snapshots at strong whole-second
    updates. project_size=False removes only the size-velocity contribution
    to the forecast mean. Measurements can still resize the track.
    """
    assert rate in (1, 5, 10) and kind in ("kf", "overlap")
    step = 10 // rate
    times = ds[:, 0].astype(int)
    ids = np.full(len(ds), -1, int)
    link = np.zeros(len(ds))
    nis = np.full(len(ds), np.nan)
    sd = np.full((len(ds), 4), np.nan)
    states: list[State] = []
    counter = 0
    forecasts = []
    for t in range(0, nframes, step):
        left, right = np.searchsorted(times, [t, t + 1])
        idx = np.arange(left, right)
        if kind == "overlap":
            idx = idx[ds[idx, 1] >= 0.35]
        states = [u for u in states if t - u.last <= (step if kind == "overlap" else 10)]
        boxes = ds[idx, 2:6]
        q = ds[idx, 1]
        z = measure(boxes)
        r = variances(boxes, q)
        for u in states:
            u.step(t)
            if kind == "kf" and u.count >= 3 and t - u.last <= 5:
                forecasts.append(
                    [
                        t,
                        u.track,
                        t - u.last,
                        *limit(decode(u.x[None])[0]),
                        *np.sqrt(u.a),
                    ]
                )
        if states and len(idx):
            x = np.stack([u.x for u in states])
            a = np.stack([u.a for u in states])
            dt = (t - np.array([u.last for u in states])) / 10
            ious = iou(decode(x), boxes)
            dist = (((z[None] - x[:, None]) ** 2) / (a[:, None] + r[None])).sum(2)
            if kind == "overlap":
                cost = 1 - ious
                gate = ious > 0.04
            else:
                # Comparably sized positions are required even when the covariance is very large.
                # A low scoring detection may bridge a confirmed track but cannot start one.
                displacement = np.linalg.norm(z[None, :, :2] - x[:, None, :2], axis=-1) / np.exp(
                    x[:, 3, None]
                )
                ratio = np.abs(z[None, :, 3] - x[:, None, 3])
                gate = (
                    (dist < 19.0)
                    & (displacement < (0.27 + 1.05 * dt[:, None]))
                    & (ratio < (0.49 + 0.79 * dt[:, None]))
                )
                gate &= (q[None, :] >= 0.35) | (
                    (ious > 0.18) & (dist < 7) & (np.array([u.count for u in states])[:, None] >= 2)
                )
                cost = (
                    0.54 * (1 - ious)
                    + 0.29 * np.minimum(dist / 12, 1.5)
                    + 0.10 * (1 - q[None])
                    + 0.11 * np.minimum(1.0, dt[:, None])
                )
                cost += 0.12 * (q[None] < 0.35)
            cut = 0.96 if kind == "overlap" else 0.9
            cost = np.where(gate, cost, 1e4)
            # One dummy per track permits an unmatched state at every step.
            ii, jj = linear_sum_assignment(np.c_[cost, np.full((len(x), len(x)), cut)])
            for i, j in zip(ii, jj):
                if j >= len(idx) or cost[i, j] >= cut:
                    continue
                u = states[i]
                k = idx[j]
                ids[k] = u.track
                nis[k] = dist[i, j]
                sd[k] = np.sqrt(a[i])
                margin = (
                    min(
                        np.min(np.delete(cost[:, j], i), initial=cut),
                        np.min(np.delete(cost[i], j), initial=cut),
                    )
                    - cost[i, j]
                )
                link[k] = np.clip(
                    0.98
                    - 0.23 * min(1, dist[i, j] / 10)
                    - 0.37 * max(0, 1 - max(0, margin) / 0.20)
                    - 0.12 * (q[j] < 0.35),
                    0.15,
                    0.98,
                )
                if kind == "kf":
                    u.update(z[j], r[j], t)
                    if not project_size:
                        u.v[2:] = 0.0
                    if posterior is not None and t % 10 == 0 and q[j] >= 0.35:
                        posterior[k] = (u.x.copy(), u.v.copy(), u.count)
                else:
                    u.x = z[j].copy()
                    u.last = t
        for j in np.flatnonzero((ids[idx] < 0) & (q >= 0.35)):
            height = boxes[j, 3] - boxes[j, 1]
            states.append(
                State(
                    z[j].copy(),
                    np.zeros(4),
                    r[j].copy(),
                    np.zeros(4),
                    np.array([height * 0.57, height * 0.4, 0.66, 0.42]) ** 2,
                    t,
                    t,
                    counter,
                )
            )
            ids[idx[j]] = counter
            counter += 1
    return dict(ids=ids, link=link, nis=nis, sd=sd, pred=np.array(forecasts).reshape(-1, 11))


def cache(s, c, rate, kind="kf"):
    dest = R / f"{s}_{c}.{kind}{rate}.npz"
    if not dest.exists():
        with np.load(R / f"{s}_{c}.obs.npz") as f:
            assert f["hz"] == 10
            res = solve(f["dense"], int(f["frames"]), rate, kind)
        tmp = dest.with_suffix(f".{__import__('os').getpid()}.tmp.npz")
        np.savez(tmp, **res)
        tmp.replace(dest)
    with np.load(dest) as f:
        return {k: f[k] for k in f.files}

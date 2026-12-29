"""Unlabelled retrospective search from one rectangle, with frozen scoring models."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from . import dense
from .appearance import Attachment, Features, Probe
from .association import Association
from .confidence import STATES, Confidence
from .confidence import evidence as confidence_evidence
from .download import R
from .fusion import Motion
from .graph import Graph
from .manual import attach, decode_frame
from .model_io import MODELS, FrozenTrees
from .runtime import LAYOUT
from .scene import Obs, Seed
from .scoring import FINAL, METHODS, Search, propose_review, rescore_confirmed, top
from .vision import crop, verify


def detector_kind(recording: str, cameras: tuple[int, ...], root: Path = R) -> str:
    versions = set()
    for c in cameras:
        with np.load(root / f"{recording}_{c}.obs.npz", allow_pickle=False) as f:
            versions.add(str(f["version"]) if "version" in f else "intel")
    if len(versions) != 1:
        raise ValueError("Camera streams use different report detectors")
    return versions.pop()


def read_obs(recording, cameras, root=R):
    """Never read labels, reference IDs or reference crops."""
    streams = []
    for cam in cameras:
        with np.load(root / f"{recording}_{cam}.obs.npz", allow_pickle=False) as f:
            if int(f["hz"]) != 10:
                raise ValueError("Dense detections required for both motion rates")
            streams.append((cam, int(f["n"]), f["actual"], f["dv"]))
    nt = min(n for _, n, _, _ in streams)
    counts = np.zeros(nt, dtype=int)
    rows = []
    for c, _, d, v in streams:
        good = (d[:, 0] < nt) & (d[:, 1] >= 0.35)
        if len(d) != len(v) or v.shape[1] != 512 or np.any(d[:, 0] < 0):
            raise ValueError("Invalid detection cache dimensions or times")
        t = d[good, 0].astype(int)
        counts += np.bincount(t, minlength=nt)
        rows.append((c, t, d[good], v[good]))
    if nt < 2 or not counts.any():
        raise ValueError("No searchable observations in shared range")
    shape = (nt, counts.max())
    cams = np.zeros(shape, dtype=int)
    boxes = np.zeros((*shape, 4), dtype="f")
    scores = np.zeros(shape, dtype="f")
    feat = np.zeros((*shape, 512), dtype="f")
    slot = np.zeros(nt, dtype=int)
    for c, t, d, v in rows:
        for sec, det, vec in zip(t, d, v, strict=True):
            j = slot[sec]
            cams[sec, j] = c
            boxes[sec, j] = det[2:]
            scores[sec, j] = det[1]
            feat[sec, j] = vec
            slot[sec] += 1
    return Obs(cams, boxes, scores, feat[:, :, :256].copy(), feat[:, :, 256:].copy())


def frozen_index(recording, layout, models=MODELS, rate=None):
    cameras = LAYOUT[layout]
    o = read_obs(recording, cameras)
    with np.load(models / f"routes_{layout}.npz", allow_pickle=False) as f:
        if tuple(f["cameras"]) != cameras:
            raise ValueError("Unexpected camera order")
        routes = f["table"]
    app = FrozenTrees(models / "appearance.npz")
    if rate is not None:
        single = SimpleNamespace(
            o=o,
            graph=Graph(o, cameras, table=routes),
            motion=Motion(recording, cameras, o, rate),
            appearance=app,
        )
        return single, None, json.loads((models / "cutoffs.json").read_text())
    index = Search(recording, cameras, o, app, route=routes)
    return (
        index,
        FrozenTrees(models / "reranker.npz"),
        json.loads((models / "cutoffs.json").read_text()),
    )


def select(recording, camera, frame, box, index):
    return select_seed(recording, camera, frame, box, index.graph.cams, index.o.shape[0])


def select_seed(recording, camera, frame, box, cameras, length):
    if camera not in cameras or frame < 1:
        raise ValueError("Camera or frame outside index")
    x, y, r, b = box
    if not (0 <= x < r <= 1080 and 0 <= y < b <= 720):
        raise ValueError("Expected in-frame xyxy rectangle")
    t = (frame - 1 + 15) // 30
    if t >= length:
        raise ValueError("Time outside shared range")
    verify(f"{recording}_{camera}.avi")
    for k in ("pd.bin", "pd.xml", "pr.bin", "pr.xml"):
        verify(k)
    if not hasattr(dense, "pr"):
        dense.worker()
    image = decode_frame(recording, camera, frame)
    v = crop(dense.pr, image, box)
    return Seed(t, camera, np.array(box), v[:256], v[256:])


def query(
    recording,
    layout,
    cam,
    frame,
    box,
    method=FINAL,
    policy="balanced",
    models=MODELS,
    with_paths=False,
    confirm=None,
):
    if (confirm is not None or with_paths) and (
        policy != "balanced" or method not in ("all", FINAL)
    ):
        raise ValueError("Paths and review require the balanced R2 model")
    review = None
    probabilities = None
    if method == "association":
        cameras = LAYOUT[layout]
        detector = detector_kind(recording, cameras)
        directory = Path(models)
        if directory.resolve() == MODELS.resolve():
            directory = MODELS / ("association" if detector == "intel" else "association-rtdetr")
        params = json.loads((directory / "policy.json").read_text())
        if detector != params["detector"]:
            raise ValueError("Detector and model inputs do not agree")
        config = params["layouts"][layout]
        for key in ("direct.npz", "edge.npz", "head.npz", "topology.npz"):
            with (directory / key).open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != params["files"][key]:
                    raise ValueError(f"Model has changed since calibration: {key}")
        o = read_obs(recording, cameras)
        seed = select_seed(recording, cam, frame, box, cameras, o.shape[0])
        motion = Motion(recording, cameras, o, 10)
        x = Features(o, motion, Attachment.read(recording, cameras))
        association = Association.read(x, directory)
        scores = association.score(Probe(seed, frame))
        active = o.good.copy()
        active[seed.t] = False
        probabilities = Confidence.load(config["confidence"]).predict(
            confidence_evidence(scores[method], active)
        )
        cutoffs = {method: config["cutoffs"]}
    else:
        rate = {"gallery5": 5, "gallery10": 10}.get(method)
        index, reranker, cutoffs = frozen_index(recording, layout, models, rate)
        seed = select(recording, cam, frame, box, index)
        o = index.o
        if rate is None:
            evidence = index.evidence(seed, frame)
            scores = evidence.rank(reranker)
            active = evidence.active
            if method in ("all", FINAL) and policy == "balanced":
                review = propose_review(scores, active, seed.t)
        else:
            selected = attach(seed, frame, recording, index.motion) if (frame - 1) % 30 else seed
            score = index.motion.run(index.graph, index.appearance, selected, "multi")[1]
            active = o.good.copy()
            active[seed.t] = False
            scores = {method: score}
    methods = METHODS if method == "all" else (method,)
    order = {m: top(scores[m], active) for m in methods}
    if probabilities is not None:
        order[method] = (order[method][0], probabilities[:, 0])
    thresholds = {m: cutoffs[m][policy] for m in methods}
    if confirm is not None:
        t, c, *bb = confirm
        if t != review:
            raise ValueError("Confirmation does not match the requested review second")
        valid = [
            j
            for j in order[FINAL][0][t]
            if j >= 0 and o.cam[t, j] == c and o.box[t, j].tolist() == bb
        ]
        if len(valid) != 1:
            raise ValueError("Confirmation must identify exactly one displayed candidate")
        scores["assisted"] = rescore_confirmed(index, reranker, scores, active, t, valid[0])
        assisted_active = active.copy()
        assisted_active[t] = False
        order["assisted"] = top(scores["assisted"], assisted_active)
        thresholds["assisted"] = cutoffs[FINAL][policy]
    res = {
        "mode": "retrospective",
        "recording": recording,
        "cameras": list(LAYOUT[layout]),
        "policy": policy,
        "cutoffs": thresholds,
        "seed": dict(camera=cam, frame=frame, xyxy=list(box), second=seed.t),
        "ticks": [],
    }
    for t in range(o.shape[0]):
        row: dict[str, Any] = dict(second=t, frame=30 * t + 1)
        if t == seed.t:
            row["seed"] = True
        else:
            for m, (ix, conf) in order.items():
                if m == "assisted" and t == review:
                    row[m] = dict(state="reviewed", suggestions=[])
                    continue
                accepted = bool(ix[t, 0] >= 0 and conf[t] >= thresholds[m])
                suggestions = [
                    dict(
                        camera=int(o.cam[t, j]),
                        xyxy=o.box[t, j].astype(int).tolist(),
                        score=float(scores[m][t, j]),
                    )
                    for j in ix[t]
                    if j >= 0
                ]
                row[m] = dict(state="returned" if accepted else "unknown", suggestions=suggestions)
                if probabilities is not None:
                    row[m]["decision"] = dict(zip(STATES, probabilities[t].tolist(), strict=True))
        res["ticks"].append(row)
    if review is not None:
        items = res["ticks"][review][FINAL]["suggestions"]
        res["review_request"] = dict(
            second=review,
            frame=review * 30 + 1,
            confirm_options=[[review, v["camera"], *v["xyxy"]] for v in items],
            confirmed=list(confirm) if confirm is not None else None,
        )
    if with_paths:
        from .routes import describe, paths

        if policy != "balanced":
            raise ValueError("Paths were evaluated with the balanced R2 policy only")
        res["paths"] = describe(
            o, *paths(index, seed, active, scores[FINAL], cutoffs[FINAL]["balanced"])
        )
    return res


def private_write(dest, data):
    import os

    encoded = json.dumps(data, allow_nan=False, separators=(",", ":"))
    with os.fdopen(os.open(Path(dest), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
        f.write(encoded + "\n")

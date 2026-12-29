"""Retrospective challenge initialized from verified pre-interruption boxes."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from mtmc import dense
from mtmc.appearance import Probe
from mtmc.benchmark import Trial
from mtmc.download import R
from mtmc.manual import decode_frame
from mtmc.runtime import WORK, store_json
from mtmc.scene import SEVEN, Scene, Seed
from mtmc.vision import crop, verify

from . import policy
from .metrics import Case, decisions
from .occlusions import Interruption, episodes
from .study import PANELS, Index, bundle_digest, score_case, store_private


def event_features(s: str, events: list[Interruption]) -> tuple[np.ndarray, np.ndarray]:
    """Only initial boxes are encoded. The ending label is kept on the evaluator side."""
    path = R / f"{s}.interruptions.npz"
    rows = np.asarray([(e.camera, e.before, *e.initial) for e in events], dtype=int)
    rows[:, 2:] = np.clip(rows[:, 2:], 0, [1080, 720, 1080, 720])
    if ((rows[:, 4:] - rows[:, 2:4]) <= 0).any():
        raise ValueError("Invalid event selection")
    if not path.exists():
        for c in np.unique(rows[:, 0]):
            verify(f"{s}_{c}.avi")
        for key in ("pd.xml", "pd.bin", "pr.xml", "pr.bin"):
            verify(key)
        if not hasattr(dense, "pr"):
            dense.worker()
        vectors = [crop(dense.pr, decode_frame(s, int(c), int(f)), box) for c, f, *box in rows]
        store_private(path, dict(rows=rows, vectors=np.stack(vectors)))
    with np.load(path, allow_pickle=False) as z:
        np.testing.assert_array_equal(rows, z["rows"])
        vectors_out = z["vectors"]
    if vectors_out.shape != (len(rows), 512) or not np.isfinite(vectors_out).all():
        raise ValueError("Invalid event descriptors")
    return rows, vectors_out


def kinds(e: Interruption) -> list[str]:
    groups = ["all", "subsecond" if e.missing < 30 else "one_second_plus"]
    groups.append(
        "other_view_entire"
        if e.other_frames == e.missing
        else "other_view_partial"
        if e.other_frames
        else "no_other_view"
    )
    if e.multiple:
        groups.append("multiple_people")
    return groups


def outcomes(
    q: Case, slots: np.ndarray, camera: int, sc: Scene, method: str, cutoff: float
) -> dict:
    active, visible, possible = q["truth"][:3, slots]
    rank, _, first, rival = q[method][:, slots]
    if len(slots) != 5 or not active.all():
        raise ValueError("Need a full non-seed interval")
    hit = rank == 1
    claims = decisions(q, method, cutoff)[slots]
    good = hit & claims
    same = sc.obs.cam[slots, first.astype(int)] == camera
    measured = (sc.who[slots] == int(q["meta"][0])) & (sc.obs.cam[slots] == camera)
    return {
        k: int(v)
        for k, v in dict(
            n=1,
            visible=visible.any(),
            possible=possible.any(),
            same_camera_visible=q["views"][slots, camera].any(),
            same_camera_possible=measured.any(),
            first=hit[0],
            top1_5=hit.any(),
            top5_5=(rank <= 5).any(),
            same_camera_5=(hit & same).any(),
            accepted_5=good.any(),
            stable_2=(good[1:] & good[:-1]).any(),
            elapsed=len(slots),
            visible_seconds=visible.sum(),
            possible_seconds=possible.sum(),
            claims=claims.sum(),
            correct=good.sum(),
            wrong=(claims & ~hit).sum(),
            rival=(claims & (rival > 0)).sum(),
        ).items()
    }


def evaluate(
    parts: tuple[str, ...], models: Path, params: dict, *, diffusion: Path | None = None
) -> dict:
    if params["settings"]["models"] != bundle_digest(models):
        raise ValueError("Interruption analysis must use the calibrated measurement models")
    if diffusion and params["settings"]["diffusion"] != bundle_digest(diffusion):
        raise ValueError("Interruption model does not match calibration")
    if params["layout"] != "seven":
        raise ValueError("Use the frozen seven-camera policy")
    counts: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    status: dict[str, Counter] = defaultdict(Counter)
    people: dict[str, set[int]] = defaultdict(set)
    for s in parts:
        events = episodes(s)
        rows, v = event_features(s, events)
        system = Index(s, "seven", models, diffusion=diffusion, ablations=False)
        sc = Scene(s, SEVEN)
        np.testing.assert_array_equal(sc.obs.box, system.obs.box)
        for e, row, vector in zip(events, rows, v, strict=True):
            status[s]["source"] += 1
            slots = e.window(sc.T)
            if slots is None:
                status[s]["excluded_clock"] += 1
                continue
            seed = Seed(e.seed_second, e.camera, row[2:], vector[:256], vector[256:])
            # Score choices without seeing the event's return time, identity or label box.
            scores = system.scores(Probe(seed, e.before))
            q = score_case(sc, Trial("event", e.person, seed, e.before), scores)
            policy.apply([q], scores, params["confidence"])
            status[s]["eligible"] += 1
            for group in [*kinds(e), s]:
                people[group].add(e.person)
                for name in scores:
                    cut = params["cutoffs"][name]["balanced"]
                    counts[group][name].update(outcomes(q, slots, e.camera, sc, name, cut))
        print("Finished", s, dict(status[s]), flush=True)
    return dict(sessions=status, participants={k: len(v) for k, v in people.items()}, groups=counts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panels", nargs="+", choices=tuple(PANELS), required=True)
    parser.add_argument("--features-only", action="store_true")
    parser.add_argument("--models", type=Path, default=WORK / "association")
    parser.add_argument("--diffusion", type=Path)
    parser.add_argument("--policy", type=Path, default=WORK / "policy")
    parser.add_argument("--out", type=Path, default=WORK / "reports")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        for panel in args.panels:
            parts = PANELS[panel]
            if args.features_only:
                for s in parts:
                    rows, _ = event_features(s, episodes(s))
                    print("Indexed", s, len(rows), flush=True)
                continue
            params = json.loads((args.policy / "seven.json").read_text())
            result = evaluate(parts, args.models, params, diffusion=args.diffusion)
            store_json(args.out / f"events_{panel}.json", result)
            print(panel, result["groups"].get("all"), flush=True)


if __name__ == "__main__":
    main()

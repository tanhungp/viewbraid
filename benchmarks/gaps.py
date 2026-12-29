"""Replay exact selections and controlled outages of real measurements in an unlabelled process."""

import argparse
import json
import os
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

from mtmc.appearance import Attachment, Features, Probe
from mtmc.association import Association, Estimator
from mtmc.benchmark import Trial, trial_output
from mtmc.confidence import evidence
from mtmc.diffusion import Diffusion, Gallery
from mtmc.download import R
from mtmc.draws import get_clicks
from mtmc.evaluate import compare, paired, stats
from mtmc.links import Links
from mtmc.manual import attach
from mtmc.runtime import LAYOUT, WORK, store_json
from mtmc.scene import Scene, Seed
from mtmc.search import detector_kind, frozen_index
from mtmc.topology import Topology
from mtmc.trajectory import Models

from . import policy
from .metrics import Case, decisions
from .study import PANELS, bundle_digest, load_cases

METHODS = (
    "gallery10",
    "diffusion",
    "listwise",
    "listwise_generic",
    "association",
    "association_generic",
)
WIDTHS = (0, 5, 20)


def intervals(length: int, width: int) -> list[tuple[int, int]]:
    if width == 0:
        return []
    starts = [(length * i) // 4 - width // 2 for i in (1, 2, 3)]
    if (
        width < 0
        or length - starts[2] - width < 5
        or min(np.diff(starts)) < width + 5
        or starts[0] < 5
    ):
        raise ValueError("Recording too short for the interruption protocol")
    return [(int(i), int(i + width)) for i in starts]


def outage(length: int, blocks: list[tuple[int, int]]) -> np.ndarray:
    missing = np.zeros(length, dtype=bool)
    for a, b in blocks:
        missing[a:b] = True
    return missing


def crossings(t: int, blocks: list[tuple[int, int]]) -> list[np.ndarray]:
    """Five real report instants beyond the nearest outage in each direction."""
    if any(a <= t < b for a, b in blocks):
        raise ValueError("The selection must remain visible to the algorithm")
    before = [a for a, b in blocks if b <= t]
    after = [b for a, b in blocks if a > t]
    out = []
    if before:
        out.append(max(before) - 1 - np.arange(5))
    if after:
        out.append(min(after) + np.arange(5))
    return out


def strip(data: dict, blocks: list[tuple[int, int]]) -> dict:
    """Remove every candidate and motion sample within the intervals. Keep the clock."""
    if int(data["hz"]) != 10:
        raise ValueError("Need 10 Hz observations")
    cut = outage(int(data["n"]), blocks)
    actual = data["actual"]
    keep = ~cut[actual[:, 0].astype(int)]
    mapping = np.full(len(keep), -1)
    mapping[keep] = np.arange(keep.sum())
    dense = data["dense"]
    dense = dense[~cut[dense[:, 0].astype(int) // 10]].copy()
    base = dense[:, 6] >= 0
    dense[base, 6] = mapping[dense[base, 6].astype(int)]
    np.testing.assert_array_equal(dense[base, 6], np.arange(keep.sum()))
    np.testing.assert_array_equal(dense[base, 2:6], actual[keep, 2:6])
    return {k: data[k] for k in ("hz", "n", "frames", "version") if k in data} | dict(
        actual=actual[keep], dv=data["dv"][keep], dense=dense
    )


def run_private(s: str, models: Path, diffusion: Path) -> None:
    """Worker input has no label arrays, track IDs, expected rankings or annotated crops."""
    cams = LAYOUT["seven"]
    control, _, _ = frozen_index(s, "seven", rate=10)
    obs = control.o
    model = Models.read(diffusion, detector_kind(s, cams))
    x = Features(obs, control.motion, Attachment.read(s, cams))
    topology = Topology.load(models / "topology.npz")
    links = Links.build(x, Estimator.load(models / "edge.npz"), topology)
    generic = Links.build(x, Estimator.load(models / "generic.npz"), None, known_distance=False)
    bank = Gallery.build(x, model.settings)
    net = Diffusion.build(bank, links.walk)
    neutral = Diffusion.build(bank, generic.walk)
    stack = Association(
        x,
        Estimator.load(models / "direct.npz"),
        Estimator.load(models / "head.npz"),
        {"association": links, "association_generic": generic},
    )
    with np.load(R / "seeds.npz", allow_pickle=False) as data:
        rows, boxes, vectors = data["clock"], data["boxes"], data["vectors"]
    np.savez(R / "alignment.npz", cam=obs.cam, box=obs.box, allow_pickle=False)
    for k, ((t, c, frame), box, v) in enumerate(zip(rows, boxes, vectors, strict=True)):
        seed = Seed(int(t), int(c), box, v[:256], v[256:])
        timed = attach(seed, int(frame), s, control.motion)
        gallery = control.motion.run(control.graph, control.appearance, timed, "multi")[1]
        probe = Probe(seed, int(frame))
        fields = net.fields(probe)
        result = dict(
            gallery10=gallery,
            diffusion=x.expand(net.fixed(fields)),
            listwise=x.expand(model.ranker.score(fields)),
            listwise_generic=x.expand(model.ranker.score(neutral.fields(probe))),
            **stack.score(probe),
        )
        np.savez(R / f"output_{k}.npz", allow_pickle=False, **result)


def experiment(
    sc: Scene, blocks: list[tuple[int, int]], starts: list[Trial], models: Path, diffusion: Path
) -> list[Case]:
    if not starts:
        return []
    mask = outage(sc.T, blocks)
    with TemporaryDirectory(dir=WORK) as temporary:
        folder = Path(temporary)
        for c in sc.cams:
            name = f"{sc.s}_{c}.obs.npz"
            with np.load(R / name, allow_pickle=False) as source:
                np.savez(folder / name, allow_pickle=False, **strip(source, blocks))
        np.savez(
            folder / "seeds.npz",
            clock=np.array([[q.seed.t, q.seed.c, q.frame] for q in starts]),
            boxes=np.stack([q.seed.box for q in starts]),
            vectors=np.stack([np.r_[q.seed.feat, q.seed.col] for q in starts]),
            allow_pickle=False,
        )
        subprocess.run(
            [
                sys.executable,
                "-m",
                "benchmarks.gaps",
                "--worker",
                sc.s,
                "--models",
                str(models),
                "--diffusion",
                str(diffusion),
            ],
            check=True,
            env=dict(os.environ, MTMC_CACHE=str(folder.resolve())),
        )
        with np.load(folder / "alignment.npz", allow_pickle=False) as f:
            length, width = f["cam"].shape
            assert length == sc.T and width <= sc.obs.shape[1]
            for name in ("cam", "box"):
                np.testing.assert_array_equal(f[name][~mask], getattr(sc.obs, name)[~mask, :width])
                np.testing.assert_array_equal(f[name][mask], 0)
        rows = []
        for k, q in enumerate(starts):
            with np.load(folder / f"output_{k}.npz", allow_pickle=False) as f:
                values = {
                    name: np.pad(
                        f[name], ((0, 0), (0, sc.obs.shape[1] - width)), constant_values=-1e6
                    )
                    for name in METHODS
                }
            valid = sc.obs.good & ~mask[:, None]
            valid[q.seed.t] = False
            row = trial_output(sc, q, values, valid)
            row["truth"][2, mask] = False
            for name, score in values.items():
                winner = row[name][2].astype(int)
                row["rival_" + name] = np.where(
                    row[name][3] > 0, sc.who[np.arange(sc.T), winner], -1
                )
                if name != "gallery10":
                    row["evidence_" + name] = evidence(score, valid)
                assert (winner[mask] < 0).all()
            rows.append(row)
        return rows


def summarize_crossings(
    grouped: list[tuple[Case, Case, list[np.ndarray]]], name: str, cut: float
) -> dict:
    stats_by_condition: dict[str, Counter] = defaultdict(Counter)
    pairs = []
    for before, after, windows in grouped:
        np.testing.assert_array_equal(before["meta"], after["meta"])
        np.testing.assert_array_equal(before["box"], after["box"])
        pid = before["meta"][0]
        for slots in windows:
            np.testing.assert_array_equal(before["truth"][:, slots], after["truth"][:, slots])
            _, visible, measured = before["truth"][:3, slots]
            hit = []
            for key, row in (("continuous", before), ("removed", after)):
                selected = decisions(row, name, cut)[slots]
                first = row[name][0, slots] == 1
                ok = selected & first
                hit.append(int(first.sum()))
                stats_by_condition[key].update(
                    {
                        field: int(value)
                        for field, value in dict(
                            episodes=1,
                            visible=visible.any(),
                            possible=measured.any(),
                            first=first[0],
                            top1_5=first.any(),
                            top5_5=(row[name][0, slots] <= 5).any(),
                            accepted_5=ok.any(),
                            stable_2=(ok[1:] & ok[:-1]).any(),
                            visible_seconds=visible.sum(),
                            possible_seconds=measured.sum(),
                            hits=first.sum(),
                            claims=selected.sum(),
                            correct=ok.sum(),
                            wrong=(selected & ~first).sum(),
                            rival=(selected & (row["rival_" + name][slots] >= 0)).sum(),
                        ).items()
                    }
                )
            pairs.append((pid, int(visible.sum()), *hit))
    for counts in stats_by_condition.values():
        counts["elapsed"] = 5 * counts["episodes"]
    return dict(**stats_by_condition, removed_minus_continuous=paired(pairs))


def panel(
    sessions: tuple[str, ...],
    reference: Path,
    models: Path,
    diffusion: Path,
    config: dict,
    width: int,
) -> dict:
    base = []
    changed = []
    groups = []
    cohort = {}
    for s in sessions:
        meta, rows = load_cases(reference, s, "seven")
        if config["settings"] != meta["settings"]:
            raise ValueError("Reference is from a different measurement set")
        sc = Scene(s, LAYOUT["seven"])
        blocks = intervals(sc.T, width)
        missing = outage(sc.T, blocks)
        pairs = [(kind, Trial(kind, p, a, f)) for kind, p, f, a, _ in get_clicks(s) if a.t < sc.T]
        rough = [q for kind, q in pairs if kind == "rough"]
        exact = [q for kind, q in pairs if kind == "exact"]
        current = []
        kept = []
        for source, matched, case in zip(rough, exact, rows, strict=True):
            t = source.seed.t
            if missing[t] or missing[(source.frame - 1) // 30]:
                continue
            np.testing.assert_array_equal(case["box"], source.seed.box)
            assert (source.pid, source.frame, source.seed.c) == (
                matched.pid,
                matched.frame,
                matched.seed.c,
            )
            current.append(source)
            kept.append(case)
        # At width zero run the rough controls as an independent parity check.
        work = current + exact if width == 0 else current
        output = experiment(sc, blocks, work, models, diffusion)
        if width == 0:
            for new, old in zip(output[: len(kept)], kept, strict=True):
                for name in METHODS:
                    np.testing.assert_array_equal(new[name][[0, 2, 3]], old[name][[0, 2, 3]])
                    np.testing.assert_allclose(new[name][1], old[name][1], atol=1e-7)
            output = output[len(kept) :]
        for items in (kept, output):
            policy.apply(items, METHODS, config["confidence"])
        group = [
            (a, b, crossings(int(a["meta"][2]), blocks)) for a, b in zip(kept, output, strict=True)
        ]
        cohort[s] = dict(
            intervals=blocks,
            starts=len(kept),
            excluded=len(rough) - len(kept),
            events=sum(len(g[2]) for g in group),
            unlabelled_cache_parity=width == 0,
        )
        base.extend(kept)
        changed.extend(output)
        groups.extend(group)
        print("Checked", s, width, cohort[s], flush=True)
    comparisons = {}
    for name in METHODS:
        cuts = config["cutoffs"][name]
        combined = [dict(a, changed=b[name]) for a, b, _ in groups]
        row = dict(
            complete=stats(base, name, cuts),
            modified=stats(changed, name, cuts),
            delta=compare(combined, name, "changed"),
        )
        if width:
            row["crossing"] = summarize_crossings(groups, name, cuts["balanced"])
        comparisons[name] = row
    return dict(sessions=cohort, methods=comparisons)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panels", choices=tuple(PANELS), nargs="+")
    p.add_argument("--widths", nargs="+", type=int, choices=WIDTHS, default=WIDTHS)
    p.add_argument("--worker")
    p.add_argument("--models", type=Path, default=WORK / "association")
    p.add_argument("--diffusion", type=Path, default=WORK / "diffusion")
    p.add_argument("--policy", type=Path, default=WORK / "policy")
    p.add_argument("--reference", type=Path, default=WORK / "study")
    p.add_argument("--out", type=Path, default=WORK / "outages")
    a = p.parse_args()
    with threadpool_limits(limits=1):
        if a.worker:
            run_private(a.worker, a.models, a.diffusion)
            return
        if not a.panels:
            p.error("Specify evaluation panels")
        cfg = json.loads((a.policy / "seven.json").read_text())
        if cfg["settings"]["models"] != bundle_digest(a.models) or cfg["settings"][
            "diffusion"
        ] != bundle_digest(a.diffusion):
            raise ValueError("Scoring parameters do not match calibration")
        WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
        for name in a.panels:
            for width in a.widths:
                result = panel(PANELS[name], a.reference, a.models, a.diffusion, cfg, width)
                label = "exact" if width == 0 else f"outage_{width}"
                store_json(a.out / f"{name}_{label}.json", result)


if __name__ == "__main__":
    main()

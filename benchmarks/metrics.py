"""Paired one-seed metrics. Only grading and research simulation can see identity labels."""

from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass

import numpy as np

from mtmc.benchmark import Trial, threshold, trial_output
from mtmc.evaluate import compare, pct, runs, stats
from mtmc.scene import Scene, iou
from mtmc.scoring import BASE

type Case = dict[str, np.ndarray]
type Cutoffs = dict[str, dict[str, float]]


def grade(
    sc: Scene,
    trial: Trial,
    scores: dict[str, np.ndarray],
    *,
    full_views: np.ndarray | None = None,
    exposed: set[int] | None = None,
) -> Case:
    """Grade once after receiving every method's score for the same observations."""
    mask = sc.obs.good.copy()
    mask[trial.seed.t] = False
    for method, values in scores.items():
        if values.shape != mask.shape or not np.isfinite(values[mask]).all():
            raise ValueError(f"Unexpected candidate set or non-finite scores for {method}")
    case = trial_output(sc, trial, scores, mask)
    case["recording"] = np.asarray(sc.s)
    case["views"] = sc.truth(trial.pid)
    case["unseen"] = np.asarray(exposed is not None and trial.pid not in exposed)
    case["omitted"] = np.zeros(sc.T, bool)
    if full_views is not None:
        n = min(sc.T, len(full_views))
        case["omitted"][:n] = full_views[:n].any(1) & ~case["views"][:n].any(1)
    for method in scores:
        rank, _, index, rival = case[method]
        ids = sc.who[np.arange(sc.T), index.astype(int)]
        case["rival_" + method] = np.where(rival > 0, ids, -1)
        if not np.array_equal(index >= 0, mask.any(1)):
            raise ValueError("Method silently changed the eligible seconds")
        assert not np.any((rank == 1) & ~case["truth"][2])
    return case


def overlaps(sc: Scene, person: int) -> np.ndarray:
    """Target label overlaps a different label in every available view at this tick."""
    result = np.zeros(sc.T, bool)
    for t, labels in enumerate(sc.labels):
        any_overlap = []
        for pid, cam, box, _ in labels:
            if pid != person:
                continue
            other = [b for p, c, b, _ in labels if c == cam and p != person]
            any_overlap.append(bool(other and np.any(iou(box[None], np.stack(other)) > 0)))
        result[t] = bool(any_overlap and all(any_overlap))
    return result


def calibrate(qs: Sequence[Case], methods: Iterable[str]) -> Cutoffs:
    """Fit F1 operating points on the nominated development panel, preserving ties."""
    if not qs or any(str(q["recording"]) != "020" for q in qs):
        raise ValueError("Cutoff selection belongs to recording 020")
    result: Cutoffs = {}
    for name in methods:
        rows = []
        for q in qs:
            active, visible = q["truth"][:2]
            rows.append(np.stack((q[name][0], q[name][1], visible))[:, active])
        result[name] = threshold(*np.concatenate(rows, axis=1))
    return result


def same_identity_runs(ids: np.ndarray) -> np.ndarray:
    """Contiguous runs of one competitor. Every negative value breaks a run."""
    if len(ids) == 0:
        return np.empty(0, int)
    edges = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1, len(ids)]
    return np.diff(edges)[ids[edges[:-1]] >= 0]


def decisions(q: Case, method: str, cutoff: float) -> np.ndarray:
    _, score, index, _ = q[method]
    return q["truth"][0] & (index >= 0) & (score >= cutoff)


def costs(qs: Sequence[Case], method: str, masks: Sequence[np.ndarray]) -> dict:
    counts: Counter[str] = Counter()
    durations: list[int] = []
    for q, returned in zip(qs, masks, strict=True):
        active, visible = q["truth"][:2]
        if np.any(returned & ~active):
            raise ValueError("A matched volume included the seed")
        hit = q[method][0] == 1
        ids = q["rival_" + method]
        competing = returned & (ids >= 0)
        error = returned & ~hit
        for key, z in {
            "elapsed": active,
            "visible": active & visible,
            "claims": returned,
            "correct": returned & hit,
            "wrong": error,
            "rival": competing,
            "unmatched": error & ~competing,
            "unlabelled_claims": returned & ~visible,
            "omitted_claims": returned & q["omitted"],
        }.items():
            counts[key] += int(z.sum())
        durations.extend(same_identity_runs(np.where(returned, ids, -1)).tolist())
        a, b = runs(error)
        counts["longest_wrong"] = max(counts["longest_wrong"], int((b - a).max(initial=0)))
        counts["wrong_5s_seconds"] += int(sum(k for k in b - a if k >= 5))
    assert counts["unmatched"] + counts["rival"] == counts["wrong"]
    assert sum(durations) == counts["rival"]
    return dict(
        **counts,
        coverage_pct=pct(counts["claims"], counts["elapsed"]),
        precision_pct=pct(counts["correct"], counts["claims"]),
        rival_elapsed_pct=pct(counts["rival"], counts["elapsed"]),
        f1_pct=pct(2 * counts["correct"], counts["claims"] + counts["visible"]),
        same_rival_runs=len(durations),
        longest_same_rival=max(durations, default=0),
        same_rival_runs_5s=sum(n >= 5 for n in durations),
        same_rival_5s_seconds=sum(n for n in durations if n >= 5),
    )


def matched_volume(qs: Sequence[Case], method: str, wanted: int) -> dict:
    """Retrospective diagnostic. Select by score alone, with stable ordering for ties."""
    pieces = []
    for q in qs:
        _, conf, ix, _ = q[method]
        pieces.append(np.where(q["truth"][0] & (ix >= 0), conf, -np.inf))
    scores = np.concatenate(pieces)
    n = min(wanted, int(np.isfinite(scores).sum()))
    keep = np.zeros(len(scores), bool)
    keep[np.argsort(-scores, kind="stable")[:n]] = True
    masks = np.split(keep, np.cumsum([len(p) for p in pieces])[:-1])
    return dict(wanted=wanted, **costs(qs, method, masks))


def matched_per_query(qs: Sequence[Case], method: str, reference: str, cutoff: float) -> dict:
    """Do not move the gallery's budget from difficult starts to easier starts."""
    masks = []
    wanted = 0
    for q in qs:
        n = int(decisions(q, reference, cutoff).sum())
        wanted += n
        _, score, index, _ = q[method]
        eligible = np.flatnonzero(q["truth"][0] & (index >= 0))
        ranked = eligible[np.argsort(-score[eligible], kind="stable")]
        if n > len(ranked):
            raise ValueError("Candidate coverage differs from the reference")
        keep = np.zeros_like(score, dtype=bool)
        keep[ranked[:n]] = True
        masks.append(keep)
    return dict(wanted=wanted, **costs(qs, method, masks))


def by_start(qs: Sequence[Case], method: str, masks: Sequence[np.ndarray]) -> dict:
    rates = []
    zero_first = zero_return = no_claims = empty = 0
    for q, mask in zip(qs, masks, strict=True):
        active, visible, possible = q["truth"][:3]
        count = int((active & visible).sum())
        if not count:
            empty += 1
            continue
        hit = active & (q[method][0] == 1)
        rates.append(100 * float(hit.sum()) / count)
        if (active & possible).any():
            zero_first += int(not hit.any())
            zero_return += int(not (hit & mask).any())
        no_claims += int(not mask.any())
    return dict(
        visible_starts=len(rates),
        empty=empty,
        top1_percentiles={
            str(i): round(float(np.percentile(rates, i)), 3) for i in (0, 10, 25, 50, 75, 90, 100)
        }
        if rates
        else {},
        no_top1_despite_candidate=zero_first,
        no_correct_claim_despite_candidate=zero_return,
        no_claims=no_claims,
    )


@dataclass(frozen=True)
class Episode:
    kind: str
    slots: np.ndarray
    gap: int = 0


def windows(q: Case, reference: str, cutoff: float) -> Iterator[Episode]:
    """Walk each direction from the seed. Never span it or pad incomplete windows."""
    seed = int(q["meta"][2])
    visible, possible = q["truth"][1:3]
    views = q["views"]
    errors = decisions(q, reference, cutoff) & (q["rival_" + reference] >= 0)
    for order in (np.arange(seed - 1, -1, -1), np.arange(seed + 1, len(visible))):
        v = np.r_[True, visible[order]]
        for a, b in zip(*runs(~v), strict=True):
            size = int(b - a)
            if size < 2 or b + 5 > len(v):
                continue
            slots = order[b - 1 : b + 4]
            yield Episode("gap", slots, size)
            hidden = order[a - 1 : b - 1]
            if q["omitted"][hidden].any():
                yield Episode("omitted_gap", slots, size)
        for i in runs(errors[order])[0]:
            slots = order[i + 1 : i + 6]
            if len(slots) == 5:
                yield Episode("mistake", slots)
        present = np.r_[True, possible[order]]
        for a, b in zip(*runs(~present), strict=True):
            if b - a >= 2 and b + 5 <= len(present) and visible[order[a - 1 : b - 1]].all():
                yield Episode("detector_miss", order[b - 1 : b + 4], int(b - a))
        previous = views[seed].copy()
        if not previous.any():
            previous[int(q["meta"][3])] = True
        for i in np.flatnonzero(visible[order]):
            here = views[order[i]]
            if i + 5 <= len(order) and not np.any(here & previous):
                yield Episode("camera_change", order[i : i + 5])
            previous = here


def recovery(
    qs: Sequence[Case], method: str, cfg: Cutoffs, *, reference: str = BASE
) -> dict[str, dict]:
    """Expose both all-follow-up and visible-follow-up error denominators."""
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for q in qs:
        ret = decisions(q, method, cfg[method]["balanced"])
        rank = q[method][0]
        visible, detectable = q["truth"][1:3]
        events = list(windows(q, reference, cfg[reference]["balanced"]))
        if method == reference:
            own = events.copy()
        else:
            own = list(windows(q, method, cfg[method]["balanced"]))
        events.extend(Episode("own_mistake", e.slots) for e in own if e.kind == "mistake")
        for event in events:
            ix = event.slots
            hit = rank[ix] == 1
            ok = hit & ret[ix]
            values = {
                "episodes": 1,
                "visible": visible[ix].any(),
                "possible": detectable[ix].any(),
                "first": hit[0],
                "top1_5": hit.any(),
                "top5_5": (rank[ix] <= 5).any(),
                "accepted_5": ok.any(),
                "stable_2": (ok[1:] & ok[:-1]).any(),
                "claim_seconds": ret[ix].sum(),
                "wrong_seconds": (ret[ix] & ~hit).sum(),
                "rival_seconds": (ret[ix] & (q["rival_" + method][ix] >= 0)).sum(),
            }
            groups = [event.kind]
            if event.kind.endswith("mistake") and visible[ix].any():
                groups.append(event.kind + "_visible")
            if event.kind == "gap":
                groups.append(
                    "gap_2_4" if event.gap < 5 else "gap_5_9" if event.gap < 10 else "gap_10_plus"
                )
            for group in groups:
                counts[group].update({k: int(value) for k, value in values.items()})
    return {k: dict(v) for k, v in sorted(counts.items())}


def subject_rates(qs: Sequence[Case], name: str) -> dict:
    by_person: dict[int, np.ndarray] = defaultdict(lambda: np.zeros(2, dtype=np.int64))
    for q in qs:
        active, visible = q["truth"][:2]
        by_person[int(q["meta"][0])] += [
            (active & (q[name][0] == 1)).sum(),
            (active & visible).sum(),
        ]
    rates = [100 * h / n for h, n in by_person.values() if n]
    return dict(
        participants=len(rates),
        mean_pct=round(float(np.mean(rates)), 3) if rates else None,
        minimum_pct=round(float(min(rates)), 3) if rates else None,
    )


def summarize(
    qs: Sequence[Case], cfg: Cutoffs, *, reference: str = BASE, full: bool = True
) -> dict:
    if not qs:
        raise ValueError("Empty comparison panel")
    result: dict = {}
    reference_n = sum(int(decisions(q, reference, cfg[reference]["balanced"]).sum()) for q in qs)
    for name, cut in cfg.items():
        summary = stats(qs, name, cut)
        masks = [decisions(q, name, cut["balanced"]) for q in qs]
        served = costs(qs, name, masks)
        assert served["claims"] == summary["accepted"] and served["rival"] == summary["rival"]
        row = dict(
            all=summary,
            paired=compare(qs, reference, name),
            policy=served,
            participant=subject_rates(qs, name),
            matched=matched_volume(qs, name, reference_n),
        )
        if full:
            row["events"] = recovery(qs, name, cfg, reference=reference)
            row["matched_half"] = matched_volume(qs, name, summary["elapsed"] // 2)
            row["matched_per_query"] = matched_per_query(
                qs, name, reference, cfg[reference]["balanced"]
            )
            row["by_start"] = by_start(qs, name, masks)
            row["strict_policy"] = costs(qs, name, [decisions(q, name, cut["strict"]) for q in qs])
            for subset in ("other", "distant", "detected"):
                row[subset] = compare(qs, reference, name, subset)
            for group, subset_q in {
                "unseen": [q for q in qs if q["unseen"]],
                "recurring": [q for q in qs if not q["unseen"]],
            }.items():
                if subset_q:
                    row[group] = dict(
                        all=stats(subset_q, name, cut), paired=compare(subset_q, reference, name)
                    )
            if all("overlap" in q for q in qs):
                overlaps_q = [
                    dict(q, truth=np.stack([q["truth"][0] & q["overlap"], *q["truth"][1:]]))
                    for q in qs
                ]
                row["overlap"] = stats(overlaps_q, name, cut)
        result[name] = row
    return result

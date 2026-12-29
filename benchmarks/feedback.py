"""Retrospective value of one response on previously inspected historical recordings."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from mtmc.appearance import Probe
from mtmc.benchmark import Trial
from mtmc.confidence import evidence
from mtmc.feedback import Offer, combine, propose, second_probe
from mtmc.retrieval import Prepared
from mtmc.runtime import store_json
from mtmc.scene import SEVEN, Scene
from mtmc.search import SearchSession, detector_kind

from .draw_features import draws
from .metrics import Case, grade, matched_per_query, summarize
from .study import PANELS, load_cases

METHODS = ("original", "trust_first", "confirmed", "replace", "adverse")
STRATEGIES = ("uncertainty", "random")
SEEN = ("historical", "stress")


def simulate(
    index: Prepared,
    original: np.ndarray,
    offer: Offer | None,
    truth: np.ndarray,
    pid: int,
) -> tuple[dict[str, np.ndarray], Counter]:
    """The reviewer alone sees grading IDs. No missing confirmation is invented."""
    scores = {k: original for k in METHODS}
    counts: Counter[str] = Counter(queries=1)
    if offer is None:
        return scores, counts
    counts.update(requests=1, suggestions=len(offer.slots))
    matches = [j for j in offer.slots if truth[offer.tick, j] == pid]
    incorrect = [j for j in offer.slots if truth[offer.tick, j] != pid]
    first = offer.slots[0]
    counts.update(
        eligible=int(np.any(truth[offer.tick] == pid)),
        confirmations=int(bool(matches)),
        declines=int(not matches),
        first_correct=int(first in matches),
        corrected_first=int(bool(matches) and first not in matches),
        adverse_wrong=int(bool(incorrect)),
    )
    choices = {"trust_first": first, "adverse": incorrect[0] if incorrect else first}
    if matches:
        choices["confirmed"] = matches[0]
    restarts = {j: second_probe(index, offer, j) for j in sorted(set(choices.values()))}
    for k, j in choices.items():
        scores[k] = combine(original, restarts[j], index.obs.good)
    if matches:
        scores["replace"] = restarts[matches[0]]
    return scores, counts


def restrict(q: Case, width: int) -> Case:
    """Remove the requested tick from every method, even after a reviewer decline."""
    truth = q["truth"].copy()
    tick = int(q["requested"])
    if tick >= 0:
        truth[0] &= abs(np.arange(len(truth[0])) - tick) > width
    return dict(q, truth=truth)


def evaluate(rows: list[Case], cutoff: dict, width: int) -> dict:
    common = [restrict(q, width) for q in rows]
    cuts = {k: cutoff for k in METHODS}
    out = summarize(common, cuts, reference="original", full=False)
    for name, item in out.items():
        item["matched_per_query"] = matched_per_query(common, name, "original", cutoff["balanced"])
    return out


def cases(recording: str, original_run: Path) -> tuple[dict, dict, dict]:
    session = SearchSession(recording, "seven", "listwise")
    index = session.learned
    if index is None:
        raise ValueError("Missing listwise model")
    sc = Scene(recording, SEVEN)
    np.testing.assert_array_equal(sc.obs.box, index.obs.box)
    np.testing.assert_array_equal(sc.obs.cam, index.obs.cam)
    out: dict[str, list[Case]] = defaultdict(list)
    counts: dict[str, Counter] = {k: Counter() for k in STRATEGIES}
    _, original = load_cases(original_run, recording, "seven")
    seeds = [a for a in draws(recording, vision=False) if a[2].t < sc.T]
    for k, ((pid, frame, seed, _), ref) in enumerate(zip(seeds, original, strict=True)):
        first, active, post, _ = index.score(Probe(seed, frame))
        trial = Trial("draw", pid, seed, frame)
        # Choose both reports without requesting any reference label.
        offered = {
            "uncertainty": propose(first, active, post),
            "random": propose(
                first, active, post, random=np.random.default_rng([94, int(recording), k])
            ),
        }
        for key, offer in offered.items():
            rankings, stat = simulate(index, first, offer, sc.who, pid)
            counts[key].update(stat)
            q = grade(sc, trial, rankings)
            np.testing.assert_array_equal(q["meta"], ref["meta"])
            np.testing.assert_array_equal(q["truth"], ref["truth"])
            np.testing.assert_array_equal(q["original"][[0, 2, 3]], ref["listwise"][[0, 2, 3]])
            np.testing.assert_allclose(q["original"][1], ref["listwise"][1], atol=1e-7)
            q["requested"] = np.asarray(-1 if offer is None else offer.tick)
            for name, rank in rankings.items():
                confidence = index.confidence.predict(evidence(rank, active))[:, 0]
                q[name][1] = np.where(q[name][2] >= 0, confidence, -1e6)
            out[key].append(q)
    print("Verified unassisted rankings", recording, len(seeds), flush=True)
    return out, counts, index.cutoffs


def panel(label: str, root: Path, rt: bool) -> dict:
    if label not in SEEN:
        raise ValueError("No held-out recording enters this exploratory experiment")
    rows: dict[str, list[Case]] = defaultdict(list)
    counts: dict[str, Counter] = {k: Counter() for k in STRATEGIES}
    run = root / ("study-rt" if rt else "study")
    cut = None
    for s in PANELS[label]:
        if (detector_kind(s, SEVEN) != "intel") != rt:
            raise ValueError("Wrong report detector")
        group, totals, current = cases(s, run)
        if cut is not None and cut != current:
            raise ValueError("Decision model changed")
        cut = current
        for k in STRATEGIES:
            rows[k].extend(group[k])
            counts[k].update(totals[k])
    if cut is None:
        raise ValueError("Empty panel")
    return {
        k: dict(
            reviews=dict(counts[k]),
            exclude_tick=evaluate(rows[k], cut, 0),
            exclude_nearby=evaluate(rows[k], cut, 5),
        )
        for k in STRATEGIES
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panels", nargs="+", choices=SEEN, required=True)
    p.add_argument("--root", type=Path, default=Path(".local"))
    p.add_argument("--out", type=Path)
    p.add_argument("--detector", choices=("intel", "rtdetr"), default="intel")
    args = p.parse_args()
    target = args.out or args.root / "reports" / args.detector / "feedback"
    with threadpool_limits(limits=1):
        for label in args.panels:
            data = panel(label, args.root, args.detector == "rtdetr")
            store_json(target / f"{label}.json", data)
            print(label, json.dumps({k: v["reviews"] for k, v in data.items()}), flush=True)


if __name__ == "__main__":
    main()

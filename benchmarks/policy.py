"""Freeze operating points on 020 and audit how uncertainty transfers."""

from collections.abc import Iterable, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression

from mtmc.confidence import Confidence
from mtmc.trajectory import METHODS as DIFFUSION_METHODS

from .metrics import Case, Cutoffs, calibrate

# These interventions retain the entire decision policy of their immediate reference.
MATCHED = {
    "generic": "gallery10",
    "no_refresh": "gallery10",
    "generic_no_refresh": "gallery10",
    "association_generic": "association",
    "distance_only": "association",
    "shifted": "association",
    "permuted": "association",
    "projection_same": "projection",
    "projection_permuted": "projection",
    "arrival_generic": "arrival",
    "competition_generic": "competition",
    "arrival_permuted": "arrival",
    "starts_only": "arrival",
    "bridge_generic": "bridge",
    "bridge_permuted": "bridge",
    "sequence_generic": "sequence",
    "sequence_permuted": "sequence",
    **{
        k + suffix: k
        for k in DIFFUSION_METHODS
        for suffix in ("_generic", "_permuted", "_no_remote")
    },
}


def states(q: Case, method: str) -> np.ndarray:
    return np.where(q[method][0] == 1, 0, np.where(q["truth"][2], 1, 2))


def train_confidence(qs: Sequence[Case], method: str) -> Confidence:
    if not qs or any(str(q["recording"]) != "020" for q in qs):
        raise ValueError("Decision calibration requires recording 020")
    rows, targets = [], []
    for q in qs:
        eligible = q["truth"][0] & (q[method][2] >= 0)
        rows.append(q["evidence_" + method][eligible])
        targets.append(states(q, method)[eligible])
    x, y = np.concatenate(rows), np.concatenate(targets)
    if not np.array_equal(np.unique(y), np.arange(3)):
        raise ValueError("Missing calibration outcome")
    fit = LogisticRegression(max_iter=1000, random_state=75).fit(x, y)
    model = Confidence(fit.coef_, fit.intercept_)
    np.testing.assert_allclose(model.predict(x), fit.predict_proba(x), atol=1e-10)
    return model


def apply(qs: Sequence[Case], methods: Iterable[str], parameters: dict) -> None:
    """Replace only the decision statistic. Ranking and candidate list cannot change."""
    for name in methods:
        source = MATCHED.get(name, name)
        if source not in parameters:
            continue
        model = Confidence.load(parameters[source])
        for q in qs:
            x = q["evidence_" + name]
            post = model.predict(x)
            q["post_" + name] = post
            q[name][1] = np.where(q[name][2] >= 0, post[:, 0], -1e6)


def fit(qs: Sequence[Case], methods: Sequence[str], frozen: Cutoffs) -> dict:
    # Preserve both historical operating points and matched topology interventions.
    learned = {
        name: train_confidence(qs, name).export()
        for name in methods
        if "evidence_" + name in qs[0] and name not in MATCHED
    }
    apply(qs, methods, learned)
    cuts = calibrate(qs, methods)
    for name in methods:
        source = MATCHED.get(name, name)
        cuts[name] = frozen.get(source, cuts[source]).copy()
    return dict(calibration="020", confidence=learned, cutoffs=cuts)


def reliability(truth: np.ndarray, probability: np.ndarray) -> dict:
    if len(truth) != len(probability) or not len(truth):
        raise ValueError("Expected aligned, non-empty outcomes")
    bins = np.minimum((probability * 10).astype(int), 9)
    rows = []
    for k in range(10):
        take = bins == k
        if take.any():
            rows.append(
                dict(
                    bin=k,
                    n=int(take.sum()),
                    correct=int(truth[take].sum()),
                    forecast=float(probability[take].mean()),
                    rate=float(truth[take].mean()),
                )
            )
    ece = sum(v["n"] * abs(v["forecast"] - v["rate"]) for v in rows) / len(truth)
    return dict(n=len(truth), brier=float(np.mean((truth - probability) ** 2)), ece=ece, bins=rows)


def audit(qs: Sequence[Case], method: str) -> dict:
    eligible = [q["truth"][0] & (q[method][2] >= 0) for q in qs]
    prob = np.concatenate([q[method][1, m] for q, m in zip(qs, eligible, strict=True)])
    y = np.concatenate([states(q, method)[m] for q, m in zip(qs, eligible, strict=True)])
    if not len(y) or (prob < 0).any() or (prob > 1).any():
        return {}
    result: dict = dict(winner=reliability(y == 0, prob))
    if "post_" + method in qs[0]:
        post = np.concatenate([q["post_" + method][m] for q, m in zip(qs, eligible, strict=True)])
        before = np.concatenate(
            [q["evidence_" + method][m, 0] for q, m in zip(qs, eligible, strict=True)]
        )
        result.update(
            unscaled=reliability(y == 0, before),
            missing=reliability(y == 2, post[:, 2]),
            multiclass_brier=float(((np.eye(3)[y] - post) ** 2).sum(1).mean()),
        )
    return result

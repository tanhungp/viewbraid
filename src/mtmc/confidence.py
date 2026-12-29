"""Estimate evidence for returning the highest-ranked detection or reporting unknown."""

from dataclasses import dataclass

import numpy as np
from scipy.special import logit, softmax

STATES = ("first_correct", "other_eligible", "no_eligible")
FIELDS = ("top", "log_odds", "second", "margin", "remaining_mass", "log_count")
QUALITY_FIELDS = (*FIELDS, "measurement", "measurement_log_odds")


def evidence(scores: np.ndarray, active: np.ndarray) -> np.ndarray:
    """A second visible view can be another correct box. Preserve score and margin."""
    if scores.shape != active.shape or scores.ndim != 2 or scores.shape[1] == 0:
        raise ValueError("Expected aligned candidate rows")
    values = np.where(active, scores, 0.0).astype(float)
    if not np.isfinite(values).all() or np.any(values < 0) or np.any(values > 1):
        raise ValueError("Expected probability-like scores at active slots")
    ordered = np.sort(values, axis=1)
    first = ordered[:, -1]
    second = ordered[:, -2] if ordered.shape[1] > 1 else np.zeros_like(first)
    eps = np.finfo(np.float32).eps
    return np.column_stack(
        (
            first,
            logit(first.clip(eps, 1 - eps)),
            second,
            first - second,
            values.sum(1) - first,
            np.log1p(active.sum(1)),
        )
    )


def quality_evidence(values: np.ndarray, slot: np.ndarray, validity: np.ndarray) -> np.ndarray:
    """Score the box already chosen. A poor measurement can reduce the claim probability."""
    if values.shape != (len(slot), len(FIELDS)) or validity.ndim != 2 or len(validity) != len(slot):
        raise ValueError("Misaligned quality measurements")
    use = slot >= 0
    if np.any(slot[use] >= validity.shape[1]) or np.any(slot[use] != slot[use].astype(int)):
        raise ValueError("Invalid winning slot")
    p = np.zeros(len(slot))
    p[use] = validity[np.flatnonzero(use), slot[use].astype(int)]
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Invalid quality probabilities")
    eps = np.finfo(np.float32).eps
    return np.column_stack((values, p, logit(p.clip(eps, 1 - eps))))


@dataclass(frozen=True)
class Confidence:
    coef: np.ndarray
    intercept: np.ndarray

    def __post_init__(self) -> None:
        if self.coef.shape not in (
            (len(STATES), len(FIELDS)),
            (len(STATES), len(QUALITY_FIELDS)),
        ) or self.intercept.shape != (len(STATES),):
            raise ValueError("Incorrect confidence model dimensions")
        if not (np.isfinite(self.coef).all() and np.isfinite(self.intercept).all()):
            raise ValueError("Invalid confidence model")

    def predict(self, x: np.ndarray) -> np.ndarray:
        if x.ndim != 2 or x.shape[1] != self.coef.shape[1] or not np.isfinite(x).all():
            raise ValueError("Invalid evidence")
        post = softmax(x @ self.coef.T + self.intercept, axis=1)
        post[x[:, FIELDS.index("log_count")] == 0] = (0, 0, 1)
        return post

    def export(self) -> dict:
        return dict(
            fields=list(FIELDS if self.coef.shape[1] == len(FIELDS) else QUALITY_FIELDS),
            states=list(STATES),
            coef=self.coef.tolist(),
            intercept=self.intercept.tolist(),
        )

    @classmethod
    def load(cls, value: dict) -> "Confidence":
        model = cls(np.asarray(value["coef"], float), np.asarray(value["intercept"], float))
        fields = FIELDS if model.coef.shape[1] == len(FIELDS) else QUALITY_FIELDS
        if tuple(value["fields"]) != fields or tuple(value["states"]) != STATES:
            raise ValueError("Confidence schema mismatch")
        return model

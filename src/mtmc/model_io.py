"""Numeric-only export of fitted binary HistGradientBoosting trees for replay.

The exporter is tested against the pinned sklearn implementation. The reader
executes a finite number of vectorised comparisons and accepts no pickles.
"""

from pathlib import Path

import numpy as np
from scipy.special import expit

from .scoring import COLUMNS

MODELS = Path(__file__).parent / "models"


def export(model, dest, check_x, *, schema=COLUMNS):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    trees = [r[0].nodes for r in model._predictors]
    if any(n["is_categorical"].any() for n in trees):
        raise ValueError("Categorical input unsupported")
    keys = ["feature_idx", "num_threshold", "left", "right", "value", "is_leaf"]
    table = np.zeros((len(trees), max(map(len, trees)), len(keys)))
    for i, nodes in enumerate(trees):
        for j, key in enumerate(keys):
            table[i, : len(nodes), j] = nodes[key]
    tmp = dest.with_suffix(".writing.npz")
    np.savez_compressed(
        tmp,
        intercept=model._baseline_prediction.item(),
        features=model.n_features_in_,
        tree=table,
        schema=np.asarray(schema),
    )
    loaded = FrozenTrees(tmp, schema=schema)
    sample = check_x[:8192]
    np.testing.assert_allclose(
        loaded.decision_function(sample),
        model.decision_function(sample),
        atol=1e-8,
        rtol=1e-8,
    )
    tmp.replace(dest)


class FrozenTrees:
    def __init__(self, path, *, schema=COLUMNS):
        with np.load(path, allow_pickle=False) as z:
            self.schema = tuple(str(name) for name in z["schema"])
            if schema is not None and self.schema != schema:
                raise ValueError("Model schema mismatch")
            self.intercept = float(z["intercept"])
            self.features = int(z["features"])
            self.tree = z["tree"]
        if self.tree.ndim != 3 or self.tree.shape[-1] != 6:
            raise ValueError("Bad tree array")

    def decision_function(self, x):
        if x.ndim != 2 or x.shape[1] != self.features or not np.isfinite(x).all():
            raise ValueError("Expected finite rows with the fitted feature dimension")
        score = np.full(len(x), self.intercept)
        row = np.arange(len(x))
        for nodes in self.tree:
            # Index only the needed column per branch. Repeating all six columns
            # per edge and tree level dominated memory traffic on dense graphs.
            feature = nodes[:, 0].astype(int)
            threshold = nodes[:, 1]
            leaf = nodes[:, 5] > 0
            index = np.arange(len(nodes))
            left = np.where(leaf, index, nodes[:, 2].astype(int))
            right = np.where(leaf, index, nodes[:, 3].astype(int))
            idx = np.zeros(len(x), int)
            for _ in range(len(nodes) + 1):
                if leaf[idx].all():
                    break
                test = x[row, feature[idx]] <= threshold[idx]
                idx = np.where(test, left[idx], right[idx])
            else:
                raise ValueError("Cycle in tree")
            score += nodes[idx, 4]
        return score

    def predict_proba(self, x):
        q = expit(self.decision_function(x))
        return np.stack([1 - q, q], axis=1)

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.feedback import panel, restrict, simulate
from mtmc.feedback import Offer, combine, propose, second_probe

from .test_association import fake_index
from .test_metrics import fixture


def test_review_selection_uses_only_uncertainty_at_report_with_suggestions():
    scores = np.array([[0.1, 0.9], [0.4, 0.5], [0.6, 0.7], [0.7, 0.6]])
    active = np.ones_like(scores, bool)
    active[1] = False
    posterior = np.array([[0.6, 0.3, 0.1], [0, 1, 0], [0.3, 0.5, 0.2], [0, 0.5, 0.5]])
    picked = propose(scores, active, posterior)
    assert picked == Offer(2, (1, 0))
    assert propose(scores, active & False, posterior) is None
    assert propose(scores, active, posterior, random=np.random.default_rng(12)).tick != 1


def test_logarithmic_pool_symmetry_and_no_hidden_candidates():
    valid = np.array([True, True, True, False])
    a = np.array([0.9, 0.2, 0.5, -1.0e6])
    b = np.array([0.1, 0.2, 0.5, -1.0e6])
    actual = combine(a, b, valid)
    np.testing.assert_allclose(actual, [0.5, 0.2, 0.5, -1.0e6])
    np.testing.assert_array_equal(actual, combine(b, a, valid))
    with pytest.raises(ValueError):
        combine(a, b, ~valid)


def test_only_an_offered_box_can_be_selected_and_declines_keep_the_original():
    x, _ = fake_index()
    seed_scores = np.full(x.obs.shape, 0.5)

    def rerank(z):
        assert z.frame == 1
        return np.full(x.obs.shape, 0.8 if z.seed.box[0] == 10 else 0.3)

    engine = SimpleNamespace(obs=x.obs, rank=rerank)
    offer = Offer(0, (0, 1))
    with pytest.raises(ValueError):
        second_probe(engine, Offer(0, (1,)), 0)
    truth = np.full(x.obs.shape, -1)
    truth[0, 1] = 7
    scores, counts = simulate(engine, seed_scores, offer, truth, 7)
    assert counts["confirmations"] == 1 and counts["corrected_first"] == 1
    np.testing.assert_array_equal(scores["adverse"], scores["trust_first"])
    assert scores["confirmed"][0, 0] < 0.5 < scores["adverse"][0, 0]
    assert scores["replace"][0, 0] == 0.3
    scores, counts = simulate(engine, seed_scores, offer, truth, 8)
    assert counts["declines"] == 1
    np.testing.assert_array_equal(scores["confirmed"], seed_scores)
    np.testing.assert_array_equal(scores["original"], seed_scores)


def test_even_declined_requests_are_masked_against_the_same_original_timeline():
    q = fixture()
    q["requested"] = np.asarray(4)
    before = q["truth"].copy()
    assert restrict(q, 0)["truth"][0].sum() == 15
    assert restrict(q, 5)["truth"][0].sum() == 7
    np.testing.assert_array_equal(before, q["truth"])
    with pytest.raises(ValueError, match="held-out"):
        panel("primary", Path("missing"), False)

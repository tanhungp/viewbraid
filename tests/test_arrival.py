from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import check_grad

from benchmarks.arrival import Risk, evaluate_links, score_session, subsequent
from mtmc.arrival import Forecast, log_probabilities, predict, propagation_controls, visual
from mtmc.bridge import Endpoints, path_sums

from .test_association import fake_index


class Neutral:
    def at_boxes(self, cam, entry, exit, i, j, *, permute=False):
        return dict(distance=np.zeros(len(i)), handoff=np.zeros(len(i)))


def test_first_measurement_law_competes_with_waiting_across_blanks():
    time = np.array([0, 1, 1, 105])
    lp, none = log_probabilities(
        time, np.array([0, 0, 0, 1]), np.array([1, 2, 3, 3]), np.log([1, 2, 3, 4]), 3
    )
    np.testing.assert_allclose(np.exp(lp), [0.25, 0.5, 3 / 16, 0.8])
    np.testing.assert_allclose(np.exp(none), [1 / 16, 0.2, 1])
    a, b = log_probabilities(
        time, np.array([0, 0, 0]), np.array([1, 2, 3]), np.array([-500.0, 1000.0, 2000.0]), 1
    )
    assert np.isfinite(a).all() and np.isfinite(b).all()
    np.testing.assert_allclose(np.exp(a).sum() + np.exp(b).sum(), 1)
    empty = np.empty(0, int)
    a, b = log_probabilities(time, empty, empty, np.empty(0), 2)
    assert not len(a)
    np.testing.assert_array_equal(b, np.zeros(2))


def test_risk_sets_drop_ungraded_sources_keep_censoring_and_split_simultaneous_answers():
    x, _ = fake_index()
    # Local tracks end at 2, 3, 0. Two measured boxes at 2 are equally correct.
    e = Endpoints.build(x)
    ids = np.array([-1, 4, 4, 4, -1])
    np.testing.assert_array_equal(subsequent(e, x.time, ids), [-1, -1, 2])
    sample = Risk.example(x, ids, Neutral())
    np.testing.assert_allclose(sample.target, [0.0, 0.5, 0.5])
    weights = np.linspace(-0.5, 0.5, len(sample.fields))
    assert check_grad(lambda v: sample.loss(v)[0], lambda v: sample.loss(v)[1], weights) < 1e-5


def test_ongoing_destination_survives_overlap_and_candidate_control_does_not_get_credit():
    x, _ = fake_index()
    e = Endpoints.build(x)
    i, j = np.nonzero(e.end[:, None] < x.time)
    fields = visual(x, e, i, j)
    generic = {k: 0.0 for k in fields}
    coefficients = generic | {"distance": 0.0, "handoff": 0.0}
    a = predict(x, e, Neutral(), coefficients, generic, batch=1)
    b = predict(x, e, Neutral(), coefficients, generic, batch=19)
    for k in a:
        np.testing.assert_array_equal(a[k].best, b[k].best)
        np.testing.assert_allclose(a[k].links, b[k].links)
    # A source at t=2 and a simultaneous destination track continues to t=3.
    source = np.flatnonzero(e.end == 2).item()
    assert a["arrival"].best[source, 0] == 4
    assert a["starts_only"].best[source, 0] == -1
    assert a["arrival"].links[source].sum() == pytest.approx(0.5)
    assert a["starts_only"].absent[source] == 1
    labels = np.array([1, 2, 1, 8, 1])
    for key, hits in (("arrival", 1), ("starts_only", 0)):
        r = evaluate_links(e, x.time, x.cam, labels, a[key])
        assert r["groups"]["ongoing_only"]["ends"] == 1
        assert r["groups"]["other_camera"]["top1"] == hits
        assert r["groups"]["all"]["top1"] == hits


def test_links_cannot_return_to_a_track_ending_earlier_or_an_unobserved_source():
    x, _ = fake_index()
    e = Endpoints.build(x)
    f = Forecast.empty(len(e.end))
    f.links[1, 0] = 1
    f.absent[1] = 0
    with pytest.raises(ValueError, match="later"):
        f.check(e)
    with pytest.raises(ValueError, match="clock"):
        path_sums(e.end, f.links, np.ones((3, 2)))
    with pytest.raises(ValueError, match="unplanned"):
        score_session("006", Path("."), "", {}, None)


def test_source_weight_interpolates_between_waiting_and_one_or_many_steps():
    x, _ = fake_index()
    e = Endpoints.build(x)
    f = Forecast.empty(len(e.first))
    # Track 2 ends at 0, track 0 at 2 and track 1 at 3.
    f.links[2, 0] = 0.75
    f.links[0, 1] = 0.8
    f.absent = 1 - f.links.sum(1)
    f.check(e)
    basis = np.eye(len(e.first))
    values = propagation_controls(e, f, basis, np.ones(len(e.first)))
    np.testing.assert_allclose(values["arrival_local"], values["arrival_local_weighted"])
    assert values["arrival_weighted"][2, 1] == pytest.approx(0.6)
    assert values["arrival_local"][2, 1] == 0
    empty = propagation_controls(e, f, basis, np.zeros(len(e.first)))
    for k in ["arrival_weighted", "arrival_local_weighted"]:
        np.testing.assert_array_equal(empty[k], basis)
    with pytest.raises(ValueError, match="probability"):
        propagation_controls(e, f, basis, np.full(len(e.first), np.nan))

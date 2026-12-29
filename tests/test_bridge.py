import numpy as np
import pytest
from scipy.optimize import check_grad

from benchmarks.bridge import Example, targets
from mtmc.bridge import Assignment, Endpoints, features, propagate

from .test_association import fake_index


def test_one_edge_matches_the_analytic_solution_and_has_finite_unmatched_mass():
    estimate = Assignment.solve(np.zeros((1, 1)), tolerance=1e-12)
    # p=(1-p)^2 has exactly one feasible solution.
    np.testing.assert_allclose(estimate.links, [[0.5 * (3 - np.sqrt(5))]])
    np.testing.assert_allclose(estimate.links.sum(1) + estimate.exit_slack, 1)
    empty = Assignment.solve(np.full((3, 2), -np.inf))
    np.testing.assert_array_equal(empty.links, 0)
    np.testing.assert_array_equal(empty.entry_slack, 1)
    np.testing.assert_array_equal(empty.exit_slack, 1)
    assert empty.value == 0


def test_transport_two_sided_competition_and_gradient():
    s = np.array([[1.0, 2.0, -np.inf], [-np.inf, 3.0, 2.0]])
    a = Assignment.solve(s, tolerance=1e-12)
    assert a.links[0, 2] == 0 and a.links[1, 0] == 0
    np.testing.assert_allclose(a.links.sum(0) + a.entry_slack, 1)
    np.testing.assert_allclose(a.links.sum(1) + a.exit_slack, 1)
    np.testing.assert_allclose(Assignment.solve(s.T).links.T, a.links)
    fewer = Assignment.solve(s[:1])
    assert a.links[0, 1] < fewer.links[0, 1]
    for i, j in zip(*np.nonzero(np.isfinite(s)), strict=True):
        d = np.zeros_like(s)
        d[i, j] = 1e-5
        y = (Assignment.solve(s + d, 1e-12).value - Assignment.solve(s - d, 1e-12).value) / 2e-5
        assert y == pytest.approx(a.links[i, j], abs=1e-7)


def test_endpoint_features_and_structured_training_gradient():
    x, _ = fake_index()
    e = Endpoints.build(x)
    i, j = e.pairs()
    v = features(x, e, i, j)
    assert (e.start[j] > e.end[i]).all()
    assert "distance" not in v
    ex = Example(len(e.first), i, j, tuple(v), np.column_stack(list(v.values())), np.ones(len(i)))
    z = np.zeros(len(v))
    err = check_grad(lambda a: ex.loss(a)[0], lambda a: ex.loss(a)[1], z, epsilon=1e-6)
    assert err < 5e-5


def make_ends(t):
    i = np.arange(len(t))
    box = np.zeros((len(t), 4))
    return Endpoints(i, i, np.array(t), np.array(t), np.ones(len(i), int), box, box)


def test_trajectory_sum_is_exact_across_long_gaps_in_arbitrary_storage_order():
    t = [114, 1000, 2, 3]
    ends = make_ends(t)
    p = np.zeros((4, 4))
    p[2, 3] = 0.7
    p[3, 0] = 0.4
    p[0, 1] = 0.9
    p[2, 1] = 0.1
    full = p + p @ p + p @ p @ p
    v = np.arange(8).reshape(4, 2)
    np.testing.assert_allclose(propagate(ends, p, v), (np.eye(4) + full + full.T) @ v)
    p[1, 0] = 0.01
    with pytest.raises(ValueError):
        propagate(ends, p, v)


def test_simultaneous_targets_split_mass_and_unknown_has_no_label():
    t = np.array([0, 2, 2, 5, 5, 12, 14, 114])
    ends = make_ends(t)
    y = targets(ends, t, np.array([1, 1, 1, 1, 1, -1, -1, 1]))
    np.testing.assert_allclose(y[0, [1, 2]], 0.5)
    np.testing.assert_allclose(y[1:3, 3:5], 0.5)
    np.testing.assert_allclose(y[3:5, 7], 0.5)
    assert y[0, 7] == 0 and y[5, 6] == 0
    assert y.sum() == 4

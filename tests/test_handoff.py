from dataclasses import replace

import numpy as np
import pytest
from scipy.optimize import check_grad

from benchmarks.handoff import Choice, credit, predict, trace
from mtmc.handoff import CUES, Forecast, design, route_classes

CAMS = (3, 4, 6, 7)


def sample():
    box = np.array([70, 10, 120, 100])
    return {
        0: {3: box},
        1: {3: box + 4, 4: box},
        2: {6: box + 3},
        3: {6: box + 10},
        7: {6: box, 7: box + 25},
        9: {3: box},
    }


def test_handoff_counts_reports_once_and_uses_no_future_motion():
    rows = trace("000", 1, sample(), CAMS, False)
    assert [(e.lag, e.changed, len(e.sources)) for e in rows] == [
        (1, True, 2),
        (4, False, 1),
        (2, True, 2),
    ]
    np.testing.assert_array_equal(rows[1].target, [0, 0, 0.5, 0.5])
    np.testing.assert_array_equal(rows[0].x[:, 7], [1, 0])
    reverse = trace("000", 1, sample(), CAMS, True)
    assert [(e.lag, e.changed) for e in reverse] == [(2, True), (4, False), (1, True)]
    np.testing.assert_array_equal(reverse[-1].target, [0.5, 0.5, 0, 0])
    later = sample()
    later[2][6] += 30
    np.testing.assert_array_equal(rows[0].x, trace("000", 1, later, CAMS, False)[0].x)


def test_uniform_ties_do_not_reward_a_camera_number():
    p = np.full((2, 4), 0.25)
    y = np.array([[1, 0, 0, 0], [0, 0.5, 0.5, 0]])
    np.testing.assert_allclose(credit(p, y, 1), [0.25, 0.5])
    np.testing.assert_allclose(credit(p, y, 2), [0.5, 5 / 6])
    partial = np.array([[0.4, 0.25, 0.25, 0.1], [0.1, 0.3, 0.2, 0.4]])
    np.testing.assert_allclose(credit(partial, y, 1), [1, 0])
    np.testing.assert_allclose(credit(partial, y, 2), [1, 1])


@pytest.mark.parametrize("mode", tuple(CUES))
def test_all_endpoint_likelihood_gradients_and_serialization(mode):
    rows = trace("004", 7, sample(), CAMS, False)
    task = Choice.make(rows, CAMS, mode)
    assert task.weight.sum() == pytest.approx(len(rows))
    rng = np.random.default_rng(2026)
    v = rng.normal(0, 0.01, task.size)
    delta = check_grad(lambda z: task.loss(z, 1)[0], lambda z: task.loss(z, 1)[1], v)
    assert delta < 1e-5
    net = task.fit(1.0)
    prob = predict(net, rows)
    assert (prob > 0).all()
    np.testing.assert_allclose(prob.sum(1), 1)
    np.testing.assert_allclose(predict(Forecast.load(net.export()), rows), prob)
    if not mode.startswith("timed"):
        x = rows[0].x.copy()
        x[:, -1] += 4
        other = replace(rows[0], x=x)
        np.testing.assert_array_equal(predict(net, [other]), predict(net, [rows[0]]))


def test_training_rejects_other_recordings_and_impossible_geometry():
    rows = trace("020", 1, sample(), CAMS, False)
    with pytest.raises(ValueError):
        Choice.make(rows, CAMS, "pair")
    with pytest.raises(ValueError):
        design(np.array([[5, 4, 4, 5]]), np.zeros((1, 4)), np.array([1]))
    layout = route_classes((2, 3, 4))
    assert layout[0, 0] == 0 and layout[0, 1] == 1 and layout[0, 2] > 1


def test_packaged_next_camera_estimate_handles_simultaneous_endpoints():
    import json

    from mtmc.handoff import next_view
    from mtmc.model_io import MODELS

    config = json.loads((MODELS / "handoffs.json").read_text())
    model = Forecast.load(config["layouts"]["four"])
    boxes = np.array([[3, 10, 150, 66, 320], [4, 140, 190, 200, 350]])
    output = next_view(model, boxes)
    assert output["known_departure_required"]
    ranked = output["destinations"]
    assert {row["camera"] for row in ranked} == set(CAMS)
    probabilities = [row["probability"] for row in ranked]
    assert probabilities == sorted(probabilities, reverse=True)
    assert np.isclose(sum(probabilities), 1)
    assert min(probabilities) > 0
    with pytest.raises(ValueError):
        next_view(model, np.repeat(boxes[:1], 2, axis=0))
    with pytest.raises(ValueError):
        next_view(model, np.array([[1, 10, 20, 90, 150]]))

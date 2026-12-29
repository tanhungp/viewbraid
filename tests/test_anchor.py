import numpy as np

from mtmc.anchor import Nearby, local_fields
from mtmc.appearance import Probe

from .test_association import fake_index


class Neutral:
    def logits(self, fields):
        return np.zeros_like(fields["near"])


def test_ambiguous_selection_allows_multiple_hypotheses_and_no_match():
    x, a = fake_index()
    probe = Probe(a, 4)
    _, fields = local_fields(x, probe)
    assert fields["near"][0] == 0.1
    assert fields["probe_covered"][0] == 1
    assert fields["probe_covered"][1] == 0
    assert fields["support"][0] == fields["support"][1] == 0.5
    scores = Nearby.score(x, probe, Neutral(), None)
    np.testing.assert_allclose(scores.weights, [1 / 3, 1 / 3, 0.5, 0.5, 0.5])


def test_empty_interval_never_creates_a_match():
    x, a = fake_index()
    a.t = 100
    scores = Nearby.score(x, Probe(a, 3001), Neutral(), None)
    assert not len(scores.indices) and not len(scores.weights)

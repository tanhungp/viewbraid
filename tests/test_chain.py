"""Small brute force check of ranked paths, normalisers and marginal probabilities."""

from itertools import product

import numpy as np
from scipy.special import logsumexp

from mtmc.chain import kbest, marginals, viterbi


def brute(u, e, c):
    total = []
    for actions in product(range(-1, u.shape[1]), repeat=len(u)):
        prev = -1
        cost = 0.0
        for t, j in enumerate(actions):
            if j < 0:
                continue
            cost += u[t, j]
            if t - prev <= e.shape[1]:
                cost += c[t, j] if prev < 0 else e[t, t - prev - 1, actions[prev], j]
            prev = t
        total.append((cost, actions))
    total.sort(reverse=True)
    x = np.array([a for a, b in total])
    z = np.array([b for a, b in total])
    p = np.exp(x - logsumexp(x))
    marg = np.stack([(p[:, None] * (z == j)).sum(0) for j in range(u.shape[1])], axis=1)
    return z, x, marg


def test():
    rng = np.random.default_rng(53)
    for n, L in [(5, 2), (5, 7), (6, 1), (4, 3)]:
        u = rng.normal(size=(n, 3))
        e = rng.normal(size=(n, L, 3, 3))
        init = rng.normal(size=(L, 3))
        z, x, m = brute(u, e, init)
        p, v = kbest(u, e, init)
        np.testing.assert_array_equal(p, z[:5])
        np.testing.assert_allclose(v, x[:5])
        np.testing.assert_array_equal(viterbi(u, e, init)[0], z[0])
        filtered, sm = marginals(u, e, init)
        np.testing.assert_allclose(sm, m, atol=1e-10)
        for t in range(n):
            np.testing.assert_allclose(
                filtered[t], brute(u[: t + 1], e[: t + 1], init)[2][-1], atol=1.0e-9
            )
    print("Exact paths, scores, filtered and smoothed marginals pass brute force checks.")


if __name__ == "__main__":
    test()

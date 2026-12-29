"""A conditional model over sequences of boxes. Skipped ticks are unknown.
Each ordered subset of observation times is one path. Long gaps have a constant
edge, so a rolling prefix sum accounts exactly for all distant predecessors.
"""

import numpy as np

NEG = -1.0e12


def prefixes(u, e, origin):
    # u[t,j] is evidence for box j. e[t,h-1,i,j] ends at tick t.
    # origin[t,j] is the edge from the fixed click if there is no earlier link.
    n, m = u.shape
    L = e.shape[1]
    alpha = np.full((n, m), NEG)
    part = np.zeros(n + 1)
    for t in range(n):
        h = min(t, L)
        # Empty prefix or earlier than memory L. The seed itself must use origin until L elapses.
        prior = origin[t] if t < L else np.full(m, part[t - L])
        if h:
            incoming = alpha[t - h : t][::-1, :, None] + e[t, :h]
            prior = np.logaddexp(prior, np.logaddexp.reduce(incoming.reshape(-1, m), axis=0))
        alpha[t] = u[t] + prior
        part[t + 1] = np.logaddexp(part[t], np.logaddexp.reduce(alpha[t]))
    return alpha, part


def marginals(u, e, origin):
    n, m = u.shape
    L = e.shape[1]
    a, z = prefixes(u, e, origin)
    online = np.exp(np.minimum(0.0, a - z[1:, None]))
    suffix = np.full((n, m), NEG)
    tail = np.zeros(n + 1)
    for t in reversed(range(n)):
        h = min(n - t - 1, L)
        rest = tail[t + 1 + h]
        if h:
            ix = np.arange(h)
            x = e[t + 1 + ix, ix] + suffix[t + 1 : t + 1 + h, None, :]
            rest = np.logaddexp(
                rest, np.logaddexp.reduce(x.transpose(1, 0, 2).reshape(m, -1), axis=-1)
            )
        suffix[t] = u[t] + rest
        tail[t] = np.logaddexp(tail[t + 1], np.logaddexp.reduce(suffix[t]))
    post = np.exp(np.minimum(0.0, a + suffix - u - z[-1]))
    post[u < NEG / 2] = 0
    assert (post.sum(1) < 1 + 1.0e-5).all()
    return online, post


def viterbi(u, e, origin):
    # Exact maximum-score chain, including the all-unknown option.
    n, m = u.shape
    L = e.shape[1]
    dp = np.full((n, m), NEG)
    back = np.full((n, m), -1, int)
    best = np.zeros(n + 1)
    end = np.full(n + 1, -1, int)
    js = np.arange(m)
    for t in range(n):
        h = min(L, t)
        prior = origin[t].copy() if t < L else np.full(m, best[t - L])
        if t >= L:
            back[t] = end[t - L]
        if h:
            v = (dp[t - h : t][::-1, :, None] + e[t, :h]).reshape(-1, m)
            k = v.argmax(0)
            win = v[k, js] > prior
            prior[win] = v[k[win], js[win]]
            back[t, win] = (t - 1 - k[win] // m) * m + k[win] % m
        dp[t] = u[t] + prior
        j = dp[t].argmax()
        if dp[t, j] > best[t]:
            best[t + 1] = dp[t, j]
            end[t + 1] = t * m + j
        else:
            best[t + 1] = best[t]
            end[t + 1] = end[t]
    path = np.full(n, -1, int)
    b = end[n]
    while b >= 0:
        t, j = divmod(b, m)
        path[t] = j
        b = back[t, j]
    return path, best[n]


def diverse(u, e, origin, k=5, weight=2.0):
    # Greedy diversity penalty for repeated decisions. Reward a new observation at a previously skipped tick.
    # These are intentionally distinct suggestions, not the k highest posterior masses.
    paths = []
    work = u.copy()
    for i in range(k):
        p, _ = viterbi(work, e, origin)
        paths.append(p)
        rows = np.flatnonzero(p >= 0)
        work[rows, p[rows]] -= weight
        work[p < 0] += 0.70 * weight
    return np.array(paths)


def kbest(u, e, origin, k=5):
    """Exact k-best distinct global observation subsequences, including gaps.
    Packed predecessor indices are ((t*M + j)*K + rank). -1 is the empty prefix."""
    n, m = u.shape
    L = e.shape[1]
    scores = np.full((n, m, k), NEG)
    ptr = np.full((n, m, k), -1, int)
    bp = np.full((n + 1, k), NEG)
    bp[0, 0] = 0.0
    end = np.full((n + 1, k), -1, int)
    for t in range(n):
        h = min(L, t)
        if t < L:
            prior = np.full((k, m), NEG)
            prior[0] = origin[t]
            idx = np.full(k, -1, int)
        else:
            prior = np.broadcast_to(bp[t - L, :, None], (k, m))
            idx = end[t - L]
        z = (scores[t - h : t][::-1, :, :, None] + e[t, :h, :, None, :]).reshape(-1, m)
        both = np.concatenate([prior, z], axis=0).T.copy()
        take = np.argpartition(-both, k - 1, axis=1)[:, :k]
        v = np.take_along_axis(both, take, axis=1)
        order = np.argsort(-v, axis=1, kind="stable")
        take = np.take_along_axis(take, order, axis=1)
        scores[t] = np.take_along_axis(v, order, axis=1) + u[t, :, None]
        a = take - k
        ptr[t] = np.where(
            take < k,
            idx[np.minimum(take, k - 1)],
            (t - 1 - a // (m * k)) * (m * k) + a % (m * k),
        )
        zz = np.r_[bp[t], scores[t].ravel()]
        ii = np.argsort(-zz, kind="stable")[:k]
        bp[t + 1] = zz[ii]
        end[t + 1] = np.where(ii < k, end[t, np.minimum(ii, k - 1)], t * m * k + ii - k)
    paths = np.full((k, n), -1, int)
    for rank, point in enumerate(end[n]):
        if bp[n, rank] < NEG / 2:
            continue
        while point >= 0:
            flat, r = divmod(point, k)
            t, j = divmod(flat, m)
            paths[rank, t] = j
            point = ptr[t, j, r]
    return paths, bp[-1]


def complete_paths(g, a, u, k=5):
    # Conditional on the seed, the two sides are independent. Rank their Cartesian product.
    sides = []
    alternative = np.full((k, len(u)), -1, int)
    for sign in [1, -1]:
        ts, e, init = g.half(a, sign)
        best, scores = kbest(u[ts], e, init, k)
        sides.append((ts, best, scores))
        if len(ts):
            alternative[:, ts] = diverse(u[ts], e, init, k, weight=1.4)
            assert abs(viterbi(u[ts], e, init)[1] - scores[0]) < 1.0e-6
    mix = sides[0][2][:, None] + sides[1][2][None, :]
    ix = np.argsort(-mix.ravel(), kind="stable")[:k]
    out = np.full((k, len(u)), -1, int)
    for d, (ts, p, _) in enumerate(sides):
        out[:, ts] = p[ix // k if d == 0 else ix % k]
    return out, alternative, mix.ravel()[ix]

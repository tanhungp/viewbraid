"""Synthetic causality, missed detection, growth, and association regression tests."""

import numpy as np

from mtmc.tracks import decode, measure, solve


def test():
    rows = []
    for t in range(40):
        x = 100 + 4 * t
        y = 120
        h = 80 * np.exp(0.032 * t)
        w = 0.4 * h
        if t not in (19, 20, 21):
            rows.append([t, 0.94, x - w / 2, y, x + w / 2, y + h, -1])
        if t < 35:
            rows.append([t, 0.88, 690 - 4 * t, 50, 740 - 4 * t, 160, -1])
    ds = np.array(rows)
    np.testing.assert_allclose(decode(measure(ds[:, 2:6])), ds[:, 2:6])
    for hz in [1, 5, 10]:
        out = solve(ds, 40, hz)
        a = (ds[:, 1] == 0.94) & (ds[:, 0] % (10 // hz) == 0)
        b = (ds[:, 1] == 0.88) & (ds[:, 0] % (10 // hz) == 0)
        if hz > 1:
            assert len(set(out["ids"][a])) == 1
        assert not (set(out["ids"][a]) & set(out["ids"][b]))
        new = solve(ds[ds[:, 0] < 17], 17, hz)
        for k in ["ids", "link", "nis", "sd"]:
            np.testing.assert_allclose(new[k], out[k][ds[:, 0] < 17], equal_nan=True)
    q = solve(ds, 40, 10)
    r = q["pred"]
    missing = r[(r[:, 1] == 0) & np.isin(r[:, 0], [19, 20, 21])]
    assert len(missing) == 3 and np.all(np.diff(missing[:, 7]) > 0)
    assert missing[0, 6] < missing[-1, 6]
    assert not np.any(q["ids"] < 0)
    print(
        "Passed growth through occlusion, increasing uncertainty, independent tracks and prefix tests."
    )


if __name__ == "__main__":
    test()

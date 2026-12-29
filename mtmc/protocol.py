"""Fixed query rules and the list of frozen variants.
Only the click construction and evaluators may look at the reference labels.
"""

import numpy as np

from .scene import Seed


def selections(sc):
    o = sc.obs
    for p in sc.people:
        yield "mid", p, sc.anchor(p, "mid"), True
        yield "first", p, sc.anchor(p, "first"), True
        vis = np.flatnonzero(sc.truth(p).any(1))
        # One time from each third of the labelled timeline. No image quality filters.
        rng = np.random.default_rng(np.random.SeedSequence([811, int(sc.s), int(p)]))
        for b, block in enumerate(np.array_split(vis, 3)):
            if not len(block):
                continue
            t = int(rng.choice(block))
            a = sc.anchor(p, t)
            places = np.flatnonzero((sc.who[t] == p) & (o.cam[t] == a.c))
            if len(places):
                j = places[0]
                a = Seed(t, a.c, o.box[t, j], o.feat[t, j], o.col[t, j])
            yield "random" + str(b), p, a, bool(len(places))

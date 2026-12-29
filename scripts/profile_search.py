"""Compare fresh and reused searches on the same cached, off-grid selections."""

import argparse
from itertools import islice
from pathlib import Path
from time import perf_counter

from threadpoolctl import threadpool_limits

from benchmarks.draw_features import draws
from mtmc.retrieval import METHODS
from mtmc.runtime import LAYOUT, store_json
from mtmc.search import SearchSession, detector_kind, query


def compare(recording: str, layout: str, method: str, count: int) -> dict:
    requests = [
        (probe.c, frame, probe.box.astype(int).tolist())
        for _, frame, probe, _ in islice(draws(recording, vision=False), count)
    ]
    if len(requests) != count or count < 2:
        raise ValueError("Choose at least two available selections")
    # Interleave fresh and shared searches to reduce sensitivity to system load.
    start = perf_counter()
    shared = SearchSession(recording, layout, method)
    prepare = perf_counter() - start
    fresh = 0.0
    reused = 0.0
    first = None
    for i, request in enumerate(requests):
        results = {}
        for cached in (bool(i % 2), not bool(i % 2)):
            begin = perf_counter()
            if cached:
                result = shared.search(*request)
                reused += perf_counter() - begin
            else:
                result = query(recording, layout, *request, method)
                fresh += perf_counter() - begin
            results[cached] = result
        if results[False] != results[True]:
            raise ValueError("The shared index changed a score, decision, or displayed measurement")
        if i == 0:
            first = results[True]
        print("Verified request", i + 1, method, flush=True)
    if first != shared.search(*requests[0]):
        raise ValueError("Another search changed the first result")
    return dict(
        recording=recording,
        layout=layout,
        method=method,
        queries=count,
        detector=detector_kind(recording, LAYOUT[layout]),
        equal_documents=count,
        repeat_unchanged=True,
        prepare_seconds=round(prepare, 4),
        fresh_total_seconds=round(fresh, 4),
        reuse_total_seconds=round(prepare + reused, 4),
        reuse_query_mean_seconds=round(reused / count, 4),
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--recording", default="025")
    p.add_argument("--layout", choices=LAYOUT, default="seven")
    p.add_argument("--method", choices=(*METHODS, "gallery10", "gallery5"), default="listwise")
    p.add_argument("--count", type=int, default=3)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    with threadpool_limits(limits=1):
        report = compare(a.recording, a.layout, a.method, a.count)
    if a.out:
        store_json(a.out, report)
    print(report, flush=True)


if __name__ == "__main__":
    main()

from copy import deepcopy

import pytest

from benchmarks.archive import check_feedback, check_panel, expected, tables, validate
from benchmarks.feedback import METHODS, evaluate
from benchmarks.metrics import summarize

from .test_metrics import CUTS, competing, fixture


def sample():
    a, b = fixture(), fixture()
    competing(a, "gallery10", 8, 0)
    competing(b, "new", 10, 1)
    b["new"][1, 10] = 0
    return {"methods": summarize([a, b], CUTS)}


def test_aggregate_checks_and_export_do_not_reveal_query_metadata():
    panel = sample()
    check_panel(panel)
    result = tables({"intel/main/historical_seven": panel})
    assert len(result["rankings"]) == 2 and len(result["claims"]) == 8
    assert all("meta" not in row and "pid" not in row for rows in result.values() for row in rows)
    assert len(expected()) == len(set(expected())) and all(".." not in p for p in expected())
    with pytest.raises(ValueError, match="aggregate reports"):
        validate({})


def test_impossible_denominators_and_changed_recovery_windows_are_detected():
    panel = sample()
    mismatch = deepcopy(panel)
    mismatch["methods"]["new"]["all"]["visible"] += 1
    with pytest.raises(ValueError, match="population"):
        check_panel(mismatch)
    mismatch = deepcopy(panel)
    mismatch["methods"]["new"]["matched"]["rival"] += 1
    with pytest.raises(ValueError, match="costs"):
        check_panel(mismatch)
    mismatch = deepcopy(panel)
    mismatch["methods"]["new"]["events"]["mistake"]["episodes"] += 1
    with pytest.raises(ValueError, match="windows"):
        check_panel(mismatch)


def test_review_budget_same_population_and_tidy_table():
    q = fixture()
    for name in METHODS:
        q[name] = q["gallery10"]
        q["rival_" + name] = q["rival_gallery10"]
    q["requested"] = 4
    meta = dict(
        queries=1,
        requests=1,
        confirmations=0,
        declines=1,
        first_correct=0,
        corrected_first=0,
        eligible=0,
        suggestions=3,
    )
    data = {
        s: dict(
            reviews=meta.copy(),
            exclude_tick=evaluate([q], CUTS["gallery10"], 0),
            exclude_nearby=evaluate([q], CUTS["gallery10"], 5),
        )
        for s in ("uncertainty", "random")
    }
    full = dict(queries=1, elapsed=16)
    check_feedback(data, full)
    result = tables({"intel/feedback/historical": data})
    assert len(result["feedback"]) == 20
    assert {r["visible"] for r in result["feedback"]} == {15, 7}
    data["random"]["reviews"]["declines"] = 0
    with pytest.raises(ValueError, match="review counts"):
        check_feedback(data, full)


def test_gap_windows_check_label_and_candidate_exposure():
    from benchmarks.archive import check_outages
    from benchmarks.gaps import METHODS, summarize_crossings

    a = fixture()
    a["box"] = [1, 2, 4, 6]
    result = sample()["methods"]["gallery10"]["all"]
    interval = summarize_crossings([(a, a, [list(range(5))])], "gallery10", 0.5)
    method = dict(complete=result, modified=result, crossing=interval)
    report = dict(
        sessions={"001": dict(starts=2, events=1)}, methods={k: deepcopy(method) for k in METHODS}
    )
    check_outages(report, exact=False)
    report["methods"]["association"]["crossing"]["removed"]["visible"] = 0
    with pytest.raises(ValueError, match="follow-up"):
        check_outages(report, exact=False)


def test_endpoint_link_coverage_is_compared_on_all_later_matches():
    from benchmarks.archive import check_arrivals
    from mtmc.arrival import VARIANTS

    row = dict(ends=1, top1=0, top5=0, claims=0, correct=0)
    groups = dict(all=dict(row, ends=2), fresh=row.copy(), ongoing_only=row.copy())
    sample = dict(
        tracks=4, observed=3, terminal=1, ungraded_links=0, terminal_links=0, groups=groups
    )
    panel = {"025": {k: deepcopy(sample) for k in VARIANTS}}
    fragments = {"025": {"bridge": dict(tracks=4, observed=3, later_match=2, eligible=1)}}
    check_arrivals(panel, fragments)
    panel["025"]["starts_only"]["groups"]["ongoing_only"]["top5"] = 1
    with pytest.raises(ValueError, match="eligibility"):
        check_arrivals(panel, fragments)


def test_first_return_source_validity_uses_all_endpoints():
    from benchmarks.archive import check_sources

    scores = dict(
        matched=dict(count=1, mean_probability=0.62), unmatched=dict(count=0, mean_probability=None)
    )
    panel = dict(
        endpoints={"025": dict(arrival=dict(observed=1, tracks=1))}, source_validity={"025": scores}
    )
    check_sources(panel)
    scores["unmatched"]["mean_probability"] = 0.0
    with pytest.raises(ValueError, match="source validity"):
        check_sources(panel)
    scores["unmatched"]["mean_probability"] = None
    scores["matched"]["count"] = 2
    with pytest.raises(ValueError, match="source validity"):
        check_sources(panel)
    scores["matched"]["count"] = 1
    scores["matched"]["mean_probability"] = -0.01
    with pytest.raises(ValueError, match="source validity"):
        check_sources(panel)


def test_all_competing_queries_have_a_paired_reference_and_an_accounted_source():
    import numpy as np

    from benchmarks.archive import check_competition
    from benchmarks.competition import METHODS, REFERENCES, diagnostics
    from benchmarks.drift import spanned
    from benchmarks.metrics import summarize

    q = fixture()
    cuts = {k: CUTS["gallery10"] for k in (*METHODS, *REFERENCES)}
    for k in cuts:
        q[k] = q["gallery10"]
        q["rival_" + k] = q["rival_gallery10"]
    q["source_boxes"] = np.asarray(2)
    q["peers"] = np.array([4])
    q["messages"] = np.array([[5, 1e-8, True], [3, 1e-7, True]])
    panel = dict(
        methods=summarize([q], cuts),
        diagnostics=diagnostics([q], cuts),
        longest_rival={k: spanned([q], cuts, k, True) for k in cuts},
    )
    reference = deepcopy(panel)
    check_competition(panel, reference)
    panel["diagnostics"]["sources"]["with_other"]["starts"] = 2
    with pytest.raises(ValueError, match="partition"):
        check_competition(panel, reference)
    panel["methods"]["association"]["policy"]["claims"] += 1
    with pytest.raises(ValueError, match="reference"):
        check_competition(panel, reference)

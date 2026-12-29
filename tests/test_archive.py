from copy import deepcopy

import pytest

from benchmarks.archive import check_panel, expected, tables, validate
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

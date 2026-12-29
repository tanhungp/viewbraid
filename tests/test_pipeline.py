from pathlib import Path

import pytest

from benchmarks.pipeline import execute


def collect(stage, detector="intel", panels=None):
    commands = []
    execute(
        stage,
        Path("runs"),
        detector,
        panels or [],
        lambda *cmd: commands.append([str(x) for x in cmd]),
    )
    return commands


def test_pipeline_never_refits_held_out_panels():
    with pytest.raises(ValueError):
        collect("fit", panels=["primary"])
    with pytest.raises(ValueError):
        collect("calibrate", panels=["same_day"])
    observed = collect("calibrate")
    assert [x.count("020") for x in observed if "score" in x and "study" in x] == [1, 1]
    assert all("development" in cmd for cmd in observed if cmd[0] not in ("study", "continuity"))
    assert [cmd[1] for cmd in observed if cmd[0] == "continuity"] == ["fit"]
    extra = collect("continuity", panels=["primary"])
    assert [cmd[:2] for cmd in extra] == [["continuity", "score"], ["continuity", "report"]]
    assert all("primary" in cmd and "fit" not in cmd for cmd in extra)
    variants = collect("variants", panels=["development", "primary"])
    assert len(variants) == 6 and all("--keep-calibration" in cmd for cmd in variants)
    assert all(cmd[1] == "score" for cmd in variants)


def test_alternative_detector_uses_separate_models_and_keeps_reference_days():
    main = collect("score", panels=["primary"])
    alt = collect("score", "rtdetr", panels=["primary"])
    assert len(main) == len(alt) == 2
    for a, b in zip(main, alt, strict=True):
        assert all(s in a and s in b for s in ("006", "007", "--full-baseline"))
        assert "runs/models-dino" in a and "--vision" not in b
        for k in ("--models", "--diffusion", "--policy", "--run", "--sequence"):
            assert a[a.index(k) + 1] != b[b.index(k) + 1]
    with pytest.raises(ValueError):
        collect("paired", "rtdetr", ["primary"])


def test_feedback_uses_only_previously_inspected_sessions():
    assert collect("feedback", "rtdetr", ["historical", "stress"]) == [
        [
            "feedback",
            "--root",
            "runs",
            "--detector",
            "rtdetr",
            "--panels",
            "historical",
            "stress",
            "--out",
            "runs/reports/rtdetr/feedback",
        ]
    ]
    with pytest.raises(ValueError, match="seen"):
        collect("feedback", panels=["primary", "historical"])


def test_post_hoc_followup_reuses_source_draws_and_has_a_separate_destination():
    (cmd,) = collect("source_robustness", panels=["stress"])
    assert cmd[:2] == ["source_views", "extend"]
    assert cmd[-1] == "runs/reports/intel/source_robustness"
    with pytest.raises(ValueError, match="Source views"):
        collect("source_robustness", panels=["development"])


def test_first_returns_use_only_the_earlier_exploratory_sessions():
    (fit,) = collect("arrival_fit")
    (report,) = collect("arrival", "rtdetr", ["historical", "stress"])
    assert fit[:2] == ["arrival", "fit"]
    assert report[:2] == ["arrival", "report"]
    assert "runs/reports/rtdetr/arrival" in report
    with pytest.raises(ValueError, match="historical"):
        collect("arrival", panels=["primary"])
    with pytest.raises(ValueError, match="Fitting"):
        collect("arrival_fit", panels=["stress"])


def test_competition_scores_original_and_expanded_seen_recordings_only():
    fit, calibration = collect("competition_fit")
    assert fit[:2] == ["competition", "fit"]
    assert calibration[:2] == ["competition", "calibrate"]
    (report,) = collect("competition", "rtdetr", ["historical", "stress"])
    assert report[:2] == ["competition", "report"]
    assert report[-2:] == ["historical", "stress"]
    assert "runs/reports/rtdetr" in report
    with pytest.raises(ValueError, match="previously seen"):
        collect("competition", panels=["same_day"])
    with pytest.raises(ValueError, match="Fitting"):
        collect("competition_fit", panels=["historical"])

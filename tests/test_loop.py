"""Offline geometry, grading and split checks. No study cache or network."""

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from benchmarks import loop
from benchmarks.smartspaces import Gap, Labels, Simulation


def panel() -> Labels:
    # Target in camera 0, then an all-view gap, then camera 1.
    # The other identity remains in camera 0 throughout.
    views = np.zeros((2, 420), dtype=np.uint32)
    views[0, :30] = 1
    views[0, 90:] = 2
    views[1] = 1
    ticks = np.arange(0, 420, 30)
    person = np.tile([1, 0], (len(ticks), 1))
    person[1:3, 1] = -1
    camera = np.tile([0, 1], (len(ticks), 1))
    camera[0, 1] = 0
    camera[1:3, 1] = -1
    xy = np.zeros((*camera.shape, 2), dtype=float)
    xy[:, 0, 0] = 10
    height = np.where(person >= 0, 100, -1)
    height[3, 1] = 95
    return Labels(views, ticks, person, camera, height * 10, height, xy, dict(cameras=2))


def test_loss_and_gaps_are_scored_without_resets() -> None:
    data = panel()
    r = loop.evaluate(data)
    assert (r["starts"], r["elapsed"], r["labelled"], r["with_proposal"]) == (2, 26, 24, 23)
    assert r["only_other_views"] == 11
    assert r["ten_second_windows"] == 6
    assert r["returns"] == r["never_covisible_returns"]
    assert r["returns"]["episodes"] == 1
    assert r["paired_top1"]["interval_pp"] == [0, 0]
    for method, score in r["methods"].items():
        assert score["top1"] == 23 and score["other_view_top1"] == 10
        assert score["top1_given_proposal_pct"] == 100
        assert score["lost_labelled"] == 1 and score["missed_despite_proposal"] == 0
        assert score["policy"]["rival"] == 0
        assert score["matched_per_query"]["claims"] == 23
        assert score["intact10"] == score["accepted_intact10"] == 5
        assert r["returns"][method + "_stable2"] == 1
    data.height[3:8, 1] = 0
    z = loop.evaluate(data)
    assert z["returns"]["episodes"] == z["returns"]["visible"] == 1
    assert z["returns"]["possible"] == z["returns"]["rolling_accepted"] == 0
    assert z["methods"]["rolling"]["lost_labelled"] == 5


def test_forced_rank_is_not_an_accepted_claim() -> None:
    data = panel()
    data.xy[3:, 1, 0] = 4
    r = loop.evaluate(data)
    assert r["returns"]["fixed_top1"] == 1
    assert r["returns"]["fixed_accepted"] == 0
    assert r["methods"]["fixed"]["missed_despite_proposal"] == 10
    assert r["methods"]["fixed"]["policy"]["claims"] == 13


def test_prefix_invariance_and_drift() -> None:
    xy = np.array([[[1.0, 0], [15, 0]], [[3, 0], [0, 0]], [[4, 0], [0, 0]], [[8, 0], [5, 0]]])
    valid = np.array([[True, True], [True, False], [True, False], [True, True]])
    seed = np.zeros(2)
    scores = loop.controls(xy, valid, seed)
    assert scores["rolling"][1, 0] == loop.CUTOFF
    assert scores["rolling"][3, 1] > loop.CUTOFF > scores["fixed"][3, 1]
    for stop in range(1, len(xy)):
        prefix = loop.controls(xy[:stop], valid[:stop], seed)
        for method in scores:
            np.testing.assert_array_equal(prefix[method], scores[method][:stop])

    data = panel()
    data.xy[:, 0, 0] = 1
    r = loop.evaluate(data)
    assert r["methods"]["fixed"]["policy"]["unlabelled_claims"] == 2
    assert r["methods"]["fixed"]["policy"]["longest_same_rival"] == 3
    assert r["methods"]["rolling"]["policy"]["longest_same_rival"] == 13
    assert r["returns"]["fixed_accepted"] == 1 and r["returns"]["rolling_accepted"] == 0
    assert r["returns"]["accepted_delta_pp"] == -100


def test_missing_start_empty_time_and_invalid_scoring() -> None:
    data = panel()
    data.views[0] = 0
    data.views[0, -1] = 2
    data.person[:, 1] = -1
    data.height[:] = -1
    r = loop.evaluate(data)
    assert r["no_start"] == 1
    assert r["returns"]["episodes"] == 0 and r["returns"]["interval_pp"] is None
    assert r["methods"]["fixed"]["top1_given_proposal_pct"] is None
    assert r["methods"]["rolling"]["policy"]["claims"] == 0
    with patch.object(loop, "controls", return_value={"fixed": np.zeros((1, 1))}):
        with pytest.raises(ValueError, match="Invalid scores"):
            loop.queries(data)


def test_no_followup_padding_and_preseed_exclusion() -> None:
    data = panel()
    trials = loop.queries(data)
    assert not trials[0]["truth"][0, 0]
    assert loop.returns(trials, data.ticks, [Gap(0, -1, 65, True)])["episodes"] == 0
    with pytest.raises(ValueError, match="Incomplete"):
        loop.returns(trials, data.ticks, [Gap(0, 270, 365, True)])


def test_holdout_refuses_before_input_access(tmp_path: Path) -> None:
    with patch.object(Simulation, "inputs") as get:
        for lock, dirty in [(None, b""), ("other", b""), ("head", b" M code")]:
            with patch("benchmarks.loop.subprocess.check_output", side_effect=["head", dirty]):
                with pytest.raises(ValueError, match="clean checkout"):
                    loop.run("holdout", True, lock, tmp_path)
        get.assert_not_called()


def test_dev_and_reserved_are_independent(tmp_path: Path) -> None:
    head = "a" * 40
    with (
        patch.object(
            Simulation, "inputs", autospec=True, return_value=(Path("a"), Path("b"))
        ) as get,
        patch.object(loop, "load", return_value=panel()),
    ):

        def invoke(split: str, commit: str) -> dict:
            with patch("benchmarks.loop.subprocess.check_output", side_effect=[commit, b""]):
                return loop.run(split, False, commit if split == "holdout" else None, tmp_path)

        dev = invoke("dev", head)
        assert [call.args[0] for call in get.call_args_list] == list(loop.DEV)
        receipt = tmp_path / "holdout.commit"
        assert not receipt.exists()
        assert "person" not in json.dumps(dev)
        reserved = invoke("holdout", head)
        assert not dev["scenes"].keys() & reserved["scenes"].keys()
        assert receipt.read_text().strip() == head
        assert invoke("holdout", head) == reserved
        get.reset_mock()
        with pytest.raises(ValueError, match="already been opened"):
            invoke("holdout", "b" * 40)
        get.assert_not_called()


def test_dev_cli_writes_only_an_aggregate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["benchmarks.loop", "dev"])
    with (
        patch.object(Simulation, "inputs", return_value=(Path("test"), Path("cal"))) as fetch,
        patch.object(loop, "load", return_value=panel()),
        patch("benchmarks.loop.subprocess.check_output", side_effect=["head", b""]),
    ):
        loop.main()
        assert all(call.args[1] is False for call in fetch.call_args_list)
    path = tmp_path / loop.ROOT / "dev.json"
    assert list(path.parent.iterdir()) == [path]
    report = json.loads(path.read_text())
    assert set(report["scenes"]) == {"070", "073"}
    assert "xy" not in report["scenes"]["070"]


def test_measured_cli_keeps_reserved_inputs_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["benchmarks.loop", "measured", "--download"])
    with pytest.raises(SystemExit) as error:
        loop.main()
    assert error.value.code == 2
    monkeypatch.setattr("sys.argv", ["benchmarks.loop", "measured"])
    monkeypatch.setenv("MTMC_CACHE", str(tmp_path / "missing"))
    with patch.object(Simulation, "inputs") as get, patch("benchmarks.loop.subprocess.run") as run:
        with pytest.raises(SystemExit):
            loop.main()
        get.assert_not_called()
        run.assert_not_called()

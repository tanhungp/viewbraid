import pytest

from benchmarks.corpus import SPLITS
from benchmarks.primary import METHODS, agree
from mtmc.download import manifest, selected_videos

from .test_metrics import fixture


def test_video_subset_retains_models_and_reference_annotations():
    full = manifest(study=True)
    subset = selected_videos(full, list(SPLITS["primary"]))
    assert {k for k in subset if k.endswith(".avi")} == {
        f"{s}_{c}.avi" for s in ("006", "007") for c in range(1, 8)
    }
    assert all(k in subset for k in full if not k.endswith(".avi"))
    assert selected_videos(full, None) == full
    with pytest.raises(ValueError):
        selected_videos(full, ["999"])


def test_compact_reference_checks_all_winners_even_when_not_accepted():
    a = fixture()
    a["box"] = a["meta"][:4]
    for name in METHODS:
        a[name] = a["new"].copy()
    b = {k: v.copy() for k, v in a.items()}
    agree([a], [b])
    b["listwise_generic"][2, 5] = 4
    with pytest.raises(AssertionError):
        agree([a], [b])

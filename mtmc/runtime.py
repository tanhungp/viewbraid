"""File-backed CHIRLA adapter for the benchmark. Single-query scoring lives separately."""

import json
import os
from pathlib import Path

from .download import R
from .learn import train
from .scene import FOUR, SEVEN, Scene
from .scoring import Search

JOBS = (
    ("020", "four"),
    ("025", "four"),
    ("026", "four"),
    ("025", "seven"),
    ("026", "seven"),
    ("024", "four"),
)
LAYOUT = {"four": FOUR, "seven": SEVEN}
WORK = Path(os.environ.get("MTMC_RUN", R / "experiments_v2"))


def store_json(dest, obj):
    dest = Path(dest)
    dest.parent.mkdir(exist_ok=True, parents=True)
    tmp = dest.with_suffix(f".{os.getpid()}.new")
    tmp.write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n")
    tmp.replace(dest)


def fit_appearance():
    return train([Scene("004", FOUR), Scene("004", SEVEN)])


def build_index(recording, layout, clf):
    sc = Scene(recording, LAYOUT[layout])
    return sc, Search(recording, sc.cams, sc.obs, clf)

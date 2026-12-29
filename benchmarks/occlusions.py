"""Authenticate the authors' V2 interruption endpoints against all source labels."""

import argparse
import csv
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np

from mtmc.ann import annotations
from mtmc.download import ROOT, R, download
from mtmc.runtime import WORK, store_json
from mtmc.vision import verify

from .corpus import CAMERAS, RECORDINGS, inventory, metadata

PATTERN = re.compile(
    r"/V2/CHIRLA_dataset/benchmark/tracking/(brief|multiple_people)_occlusions/"
    r"(train|test)/seq_(\d{3})/(camera_([1-7])_[\d:-]+)\.json"
)
BRIEF = "brief"
MULTIPLE = "multiple_people"
type Key = tuple[int, int, int, int]
type Endpoint = tuple[str, int, int, int]


@dataclass(frozen=True)
class Interruption:
    camera: int
    person: int
    before: int
    after: int
    initial: tuple[int, ...]
    final: tuple[int, ...]
    multiple: bool
    other_frames: int

    @property
    def missing(self) -> int:
        return self.after - self.before - 1

    @property
    def seed_second(self) -> int:
        return (self.before - 1 + 15) // 30

    def window(self, length: int) -> np.ndarray | None:
        first = max(self.seed_second + 1, (self.after - 1 + 29) // 30)
        return np.arange(first, first + 5) if first + 5 <= length else None


def input_files(*, online: bool = False) -> dict[str, dict]:
    cameras, paths = inventory()
    metadata(cameras, paths, online=online)
    files = json.loads((ROOT / "manifests/occlusions.json").read_text())
    (R / "occlusion").mkdir(exist_ok=True, mode=0o700)
    found = set()
    for url in (R / "CHIRLA_urls.txt").read_text().splitlines():
        match = PATTERN.fullmatch(parse_qs(urlsplit(url).query)["path"][0])
        if match is None:
            continue
        kind, split, s, stem, c = match.groups()
        key = f"occlusion/{kind}_{split}_{s}_{c}.json"
        if key in found or stem != cameras[s, int(c)] or key not in files:
            raise ValueError("Unexpected camera event source")
        download(key, url, files, online)
        found.add(key)
    if found != files.keys():
        raise ValueError("Incomplete author interruption inventory")
    return files


def read_pairs(s: str) -> dict[str, dict[Key, tuple]]:
    verify("CHIRLA_urls.txt")
    files = json.loads((ROOT / "manifests/occlusions.json").read_text())
    pairs: dict[str, dict[Key, tuple]] = {BRIEF: {}, MULTIPLE: {}}
    for name in files:
        task, _, seq, c = Path(name).stem.rsplit("_", 3)
        if seq != s:
            continue
        download(name, "", files, False)
        for p, entries in json.loads((R / name).read_text()).items():
            for e in entries:
                key = (int(c), int(p), e["frame_init"], e["frame_end"])
                if key in pairs[task] or key[3] <= key[2] + 1:
                    raise ValueError("Duplicate or empty interval")
                pairs[task][key] = tuple(e["bbox_init"]), tuple(e["bbox_end"])
    if not pairs[BRIEF] or not pairs[MULTIPLE].items() <= pairs[BRIEF].items():
        raise ValueError("Expected the multiple-person subset of brief interruptions")
    return pairs


def episodes(s: str) -> list[Interruption]:
    """Pair via the authors' JSON, never by consecutive CSV rows."""
    pairs = read_pairs(s)
    streams = {c: annotations(s, c) for c in CAMERAS}
    out = []
    for key, (box, finish) in sorted(pairs[BRIEF].items()):
        c, p, a, b = key
        labels = streams[c]
        if (p, *box) not in labels[a] or (p, *finish) not in labels[b]:
            raise ValueError("Interruption endpoint, label and box disagree")
        hidden = range(a + 1, b)
        if any(pid == p for t in hidden for pid, *_ in labels[t]):
            raise ValueError("An interruption contains a target label")
        other = sum(
            any(pid == p for cam in CAMERAS if cam != c for pid, *_ in streams[cam].get(t, ()))
            for t in hidden
        )
        out.append(Interruption(c, p, a, b, box, finish, key in pairs[MULTIPLE], other))
    return out


def audit(*, online: bool = False) -> dict:
    files = input_files(online=online)
    results: dict = {}
    anchors: dict[str, set[Endpoint]] = {BRIEF: set(), MULTIPLE: set()}
    per_task: dict[str, Counter] = {BRIEF: Counter(), MULTIPLE: Counter()}
    for s in RECORDINGS:
        events = episodes(s)
        results[s] = {}
        for task in (BRIEF, MULTIPLE):
            keep = [e for e in events if task == BRIEF or e.multiple]
            counts = dict(
                events=len(keep),
                subsecond=sum(e.missing < 30 for e in keep),
                one_to_five_seconds=sum(30 <= e.missing <= 150 for e in keep),
                longer=sum(e.missing > 150 for e in keep),
                other_camera_any=sum(e.other_frames > 0 for e in keep),
                other_camera_entire=sum(e.other_frames == e.missing for e in keep),
            )
            per_task[task].update(counts)
            results[s][task] = dict(
                **counts,
                min_frames=min((e.missing for e in keep), default=None),
                max_frames=max((e.missing for e in keep), default=None),
            )
            for e in keep:
                for t in (e.before, e.after):
                    anchors[task].add((s, e.camera, e.person, t))
        print("Endpoint validation", s, len(events), flush=True)
    for task in (BRIEF, MULTIPLE):
        rows: set[Endpoint] = set()
        for split in ("train", "test"):
            with (R / f"metadata/tracking_{task}_occlusions_{split}.csv").open(newline="") as f:
                for row in csv.DictReader(f):
                    rows.add(
                        (
                            row["sequence"][-3:],
                            int(row["camera"].split("_")[1]),
                            int(row["id"]),
                            int(Path(row["image_path"]).stem.removeprefix("frame_")),
                        )
                    )
        if not rows <= anchors[task]:
            raise ValueError("CSV reference outside event source")
        per_task[task].update(unique_endpoints=len(anchors[task]), csv_endpoints=len(rows))
    return dict(
        files=len(files),
        bytes=sum(z["bytes"] for z in files.values()),
        totals=per_task,
        recordings=results,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--out", type=Path, default=WORK / "occlusions.json")
    args = parser.parse_args()
    result = audit(online=args.download)
    store_json(args.out, result)
    print(result["totals"])


if __name__ == "__main__":
    main()

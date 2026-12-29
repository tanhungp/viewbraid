"""Validate source clocks, author metadata and recording-level research partitions."""

import argparse
import csv
import hashlib
import json
import re
import subprocess
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from mtmc.ann import annotations
from mtmc.download import ROOT, SOURCE, R, download, manifest
from mtmc.runtime import WORK, store_json
from mtmc.vision import verify

SPLITS = {
    "fit": ("000", "004"),
    "calibrate": ("020",),
    "historical": ("024", "025", "026"),
    "same_day": ("001", "002"),
    "primary": ("006", "007"),
}
RECORDINGS = tuple(s for recordings in SPLITS.values() for s in recordings)
CAMERAS = tuple(range(1, 8))
CAPTURE = re.compile(
    r"/V2/CHIRLA_dataset/(annotations|videos)/seq_(\d{3})/(camera_([1-7])_([\d:-]+))\.(avi|json)"
)
STAMP = "%Y-%m-%d-%H:%M:%S"
KEYS = {(s, c) for s in RECORDINGS for c in CAMERAS}
type Stream = tuple[str, int]


def inventory() -> tuple[dict[Stream, str], set[str]]:
    verify("CHIRLA_urls.txt")
    files: dict[str, dict[Stream, str]] = {"annotations": {}, "videos": {}}
    tracking = set()
    for line in (R / "CHIRLA_urls.txt").read_text().splitlines():
        path = parse_qs(urlsplit(line).query)["path"][0]
        if "/benchmark/tracking/" in path and path.endswith(".png"):
            tracking.add(path.split("/benchmark/")[1])
        match = CAPTURE.fullmatch(path)
        if match is None:
            continue
        kind, recording, stem, camera, _, ext = match.groups()
        key = (recording, int(camera))
        if (kind == "videos") != (ext == "avi") or key in files[kind]:
            raise ValueError(f"Unexpected duplicate or extension for {key}")
        files[kind][key] = stem
    if files["videos"] != files["annotations"] or files["videos"].keys() != KEYS:
        raise ValueError("Recording, camera and timestamp must match one video to one label file")
    return files["videos"], tracking


def metadata(
    cameras: dict[Stream, str], paths: set[str], *, online: bool = False
) -> tuple[dict[str, dict], dict[Stream, list[tuple[int, int]]]]:
    """Validate each author's tracking row without treating those files as our split."""
    entries = json.loads((ROOT / "manifests/metadata.json").read_text())
    (R / "metadata").mkdir(mode=0o700, exist_ok=True, parents=True)
    base = SOURCE.split("/data/CHIRLA_urls.txt")[0] + "/benchmark/"
    checks: dict[Stream, list[tuple[int, int]]] = defaultdict(list)
    summary = {}
    for key in entries:
        download(key, base + key, entries, online)
        counts: Counter[str] = Counter()
        with (R / key).open(newline="") as f:
            for row in csv.DictReader(f):
                path = row["image_path"]
                seq = row["sequence"].removeprefix("seq_")
                camera = int(row["camera"].split("_")[1])
                stream = (seq, camera)
                parent = Path(path)
                frame = int(parent.stem.removeprefix("frame_"))
                if (
                    path not in paths
                    or row["camera"] != cameras[stream]
                    or parent.parts[3] != row["sequence"]
                    or parent.parts[5] != row["camera"]
                    or parent.parts[6] != row["id"]
                    or frame < 1
                ):
                    raise ValueError(f"Metadata path mismatch in {key}")
                checks[stream].append((frame, int(row["id"])))
                counts[seq] += 1
        summary[Path(key).stem] = dict(rows=counts.total(), recordings=dict(counts))
    return summary, checks


def probe(video: Path) -> int:
    fields = "width,height,nb_frames,avg_frame_rate,r_frame_rate,time_base,start_pts"
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        f"stream={fields}",
        "-of",
        "json",
        str(video),
    ]
    (stream,) = json.loads(subprocess.check_output(cmd))["streams"]
    n = int(stream.pop("nb_frames"))
    if stream != dict(
        width=1080,
        height=720,
        avg_frame_rate="30/1",
        r_frame_rate="30/1",
        time_base="1/30",
        start_pts=0,
    ):
        raise ValueError(f"Unexpected source clock or geometry on {video.name}")
    return n


def inspect_session(s: str, checks: dict[Stream, list[tuple[int, int]]]) -> tuple[dict, set[int]]:
    lengths = []
    keys: set[int] = set()
    counts: Counter[str] = Counter()
    by_person: dict[tuple[int, int], set[int]] = defaultdict(set)
    for c in CAMERAS:
        name = f"{s}_{c}"
        verify(name + ".avi")
        verify(name + ".json")
        n = probe(R / (name + ".avi"))
        gt = annotations(s, c)
        if set(gt) != set(range(1, n + 1)):
            raise ValueError(f"Missing frame keys or wrong source length on {name}")
        lengths.append(n)
        for frame, people in gt.items():
            counts["duplicate_ids"] += len(people) - len({p for p, *_ in people})
            counts["boxes"] += len(people)
            for person, x, y, right, bottom in people:
                keys.add(person)
                counts["degenerate_clipped"] += int(
                    min(right, 1080) <= max(x, 0) or min(bottom, 720) <= max(y, 0)
                )
                if (frame - 1) % 30 == 0:
                    by_person[frame, person].add(c)
        for frame, person in checks.get((s, c), []):
            for offset in [-1, 0, 1]:
                counts[f"metadata_labels_{offset:+d}"] += int(
                    any(p == person for p, *_ in gt.get(frame + offset, []))
                )
            counts["metadata_rows"] += 1
    reports = [views for (frame, _), views in by_person.items() if frame <= min(lengths)]
    return dict(
        cameras=len(lengths),
        total_frames=sum(lengths),
        min_frames=min(lengths),
        max_frames=max(lengths),
        common_seconds=(min(lengths) + 29) // 30,
        people=len(keys),
        labelled_person_seconds=len(reports),
        simultaneous_views=sum(len(v) > 1 for v in reports),
        only_in_omitted_views=sum(v.isdisjoint({3, 4, 6, 7}) for v in reports),
        **counts,
    ), keys


def audit(online: bool = False, inventory_only: bool = False) -> dict:
    cameras, paths = inventory()
    author, checks = metadata(cameras, paths, online=online)
    stamps = {}
    for s in RECORDINGS:
        times = [datetime.strptime(cameras[s, c].split("_")[2], STAMP) for c in CAMERAS]
        stamps[s] = dict(
            origin=min(times).isoformat(),
            start_spread_s=int((max(times) - min(times)).total_seconds()),
        )
    out: dict = dict(
        split=SPLITS,
        source_inventory=manifest()["CHIRLA_urls.txt"]["sha256"],
        metadata=author,
        starts=stamps,
        matched_video_label_pairs=len(cameras),
    )
    if inventory_only:
        return out
    index = manifest(study=True)
    out["manifest_sha256"] = hashlib.sha256(
        json.dumps(index, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    records, people = {}, {}
    for s in RECORDINGS:
        records[s], people[s] = inspect_session(s, checks)
        print("Checked", s, records[s]["total_frames"], "frames", flush=True)
    out["records"] = records
    fitted = set.union(*(people[s] for s in SPLITS["fit"]))
    exposed = fitted | people["020"]
    out["overlap"] = {}
    for name, split in SPLITS.items():
        members = set.union(*(people[s] for s in split))
        out["overlap"][name] = dict(
            people=len(members),
            also_in_fit=len(members & fitted),
            unseen_in_fit_and_calibration=len(members - exposed),
        )
    out["distinct_people"] = len(set.union(*people.values()))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-metadata", action="store_true")
    parser.add_argument("--inventory-only", action="store_true")
    parser.add_argument("--out", type=Path, default=WORK / "corpus.json")
    args = parser.parse_args()
    report = audit(args.download_metadata, args.inventory_only)
    store_json(args.out, report)
    print("Matched camera streams:", report["matched_video_label_pairs"])
    print("Tracking CSV rows:", sum(a["rows"] for a in report["metadata"].values()))


if __name__ == "__main__":
    main()

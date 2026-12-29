"""Audit decoded frame counts, actual camera activity and simultaneous label support."""

import argparse
import json
import re
import subprocess
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from mtmc.ann import annotations
from mtmc.download import R, manifest
from mtmc.runtime import LAYOUT, WORK, store_json
from mtmc.vision import verify

from .corpus import CAMERAS, RECORDINGS


def decoder_counts(stem: str, cache: Path) -> dict:
    """Full independent decode. Memoize counts by source checksum and FFprobe version."""
    verify(stem + ".avi")
    expected = manifest(study=True)[stem + ".avi"]["sha256"]
    version = subprocess.check_output(["ffprobe", "-version"], text=True).splitlines()[0].split()[2]
    path = cache / f"{stem}.json"
    if path.is_file():
        previous = json.loads(path.read_text())
        if previous["sha256"] == expected and previous["version"] == version:
            return previous
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-threads",
            "1",
            "-count_frames",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_frames,nb_read_frames",
            "-of",
            "json",
            str(R / (stem + ".avi")),
        ],
        capture_output=True,
        check=True,
        text=True,
    )
    (info,) = json.loads(result.stdout)["streams"]
    errors = sorted(
        {
            re.sub(r"^\[[^]]+\] ", "", line.strip())
            for line in result.stderr.splitlines()
            if line.strip() and "Last message repeated" not in line
        }
    )
    if any("/" in line or "\\" in line for line in errors):
        raise ValueError("Check diagnostic paths before exporting a decoder message")
    data = dict(
        header=int(info["nb_frames"]),
        decoded=int(info["nb_read_frames"]),
        errors=errors,
        version=version,
        sha256=expected,
    )
    store_json(path, data)
    return data


def describe(ticks: dict[tuple[int, int], set[int]], cameras: tuple[int, ...], length: int) -> dict:
    """Count each person once at each report regardless of simultaneous views."""
    counts: Counter[int] = Counter()
    pairs: Counter[str] = Counter()
    sizes: Counter[int] = Counter()
    times = set()
    seen = set()
    for (second, person), views in ticks.items():
        visible = sorted(views.intersection(cameras))
        if second >= length or not visible:
            continue
        sizes[len(visible)] += 1
        times.add(second)
        seen.add(person)
        counts.update(visible)
        pairs.update(f"{a}-{b}" for a, b in combinations(visible, 2))
    return dict(
        seconds=length,
        ticks_with_label=len(times),
        participants=len(seen),
        participant_seconds=sum(sizes.values()),
        camera_count_per_sighting=dict(sizes),
        labelled_cameras=sorted(counts),
        labels_by_camera={c: counts[c] for c in cameras},
        simultaneous_pairs=dict(pairs),
    )


def audit(recording: str, cache: Path | None = None) -> dict:
    streams = {}
    ticks: dict[tuple[int, int], set[int]] = defaultdict(set)
    for c in CAMERAS:
        name = f"{recording}_{c}"
        verify(name + ".json")
        rows = annotations(recording, c)
        stats: dict = dict(
            frames=len(rows),
            labelled_frames=sum(bool(group) for group in rows.values()),
            boxes=sum(len(group) for group in rows.values()),
        )
        if cache:
            data = decoder_counts(name, cache)
            if data["header"] != len(rows) or data["decoded"] != len(rows):
                raise ValueError(f"Frame count mismatch on {name}")
            stats["decode"] = data
        streams[c] = stats
        for frame, group in rows.items():
            if (frame - 1) % 30 == 0:
                for pid, *_ in group:
                    ticks[((frame - 1) // 30, pid)].add(c)
        print("Checked", name, stats.get("decode", {}).get("errors", []), flush=True)
    result = {}
    for layout, cams in LAYOUT.items():
        n = min((streams[c]["frames"] + 29) // 30 for c in cams)
        result[layout] = describe(ticks, cams, n)
    return dict(streams=streams, reports=result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--decode", action="store_true", help="Also read every frame through FFprobe"
    )
    parser.add_argument("--cache", type=Path, default=WORK / "decode")
    parser.add_argument("--out", type=Path, default=WORK / "coverage.json")
    parser.add_argument("--recordings", choices=RECORDINGS, nargs="+", default=RECORDINGS)
    args = parser.parse_args()
    data = {s: audit(s, args.cache if args.decode else None) for s in args.recordings}
    store_json(args.out, data)


if __name__ == "__main__":
    main()

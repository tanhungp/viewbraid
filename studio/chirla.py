"""Prepare private excerpts, full 025 review or playback-only 026 from pinned CHIRLA inputs.

Never serves the result. Open the folder in Studio or build a local viewer.
The zero-based benchmark clock has no reliable wall-time mapping.
"""

import argparse
import json
import os
import subprocess
from pathlib import Path

from mtmc.download import R, check, manifest
from mtmc.runtime import LAYOUT
from mtmc.search import private_write

from .sources import command


def interval(result: dict, start: int | None, seconds: int) -> tuple[int, int]:
    """Default to a short window around the selected report, preserving elapsed time."""
    length = len(result["ticks"])
    t = result["seed"]["second"]
    if not 1 <= seconds <= 30 or type(t) is not int or not 0 <= t < length:
        raise ValueError("Expected a valid seed and a 1–30 second excerpt")
    if start is None:
        start = max(0, min(length - seconds, t - seconds // 2))
    if not 0 <= start < length:
        raise ValueError("Start is outside the search")
    return start, min(length - start, seconds)


def encoded_frames(progress: str, reports: int) -> int:
    """Check the completed transcode covers the expected elapsed clock."""
    frames = [int(s[6:]) for s in progress.splitlines() if s.startswith("frame=")]
    if (
        not frames
        or "progress=end" not in progress.splitlines()
        or not (reports - 1) * 30 < frames[-1] <= (reports + 1) * 30
    ):
        raise ValueError("The encoded track does not cover the expected report clock")
    return frames[-1]


def prepare(
    search: Path,
    dest: Path,
    *,
    start: int | None = None,
    seconds: int | None = None,
    full_025: bool = False,
) -> None:
    if search.stat().st_size > 16 * 1024 * 1024 or dest.exists():
        raise ValueError("Use a search up to 16 MiB and a new output directory")
    if not dest.resolve().is_relative_to(Path(".local").resolve()):
        raise ValueError("Keep the private benchmark excerpt under .local/")
    result = json.loads(search.read_text(encoding="utf-8"))
    recording = result["recording"]
    cameras = result["cameras"]
    if not isinstance(recording, str) or len(recording) != 3 or not recording.isdecimal():
        raise ValueError("Expected a CHIRLA recording ID")
    if (
        not isinstance(cameras, list)
        or not all(type(c) is int for c in cameras)
        or tuple(cameras) not in LAYOUT.values()
    ):
        raise ValueError("Use a supported CHIRLA camera layout")
    if full_025:
        if (
            recording != "025"
            or tuple(cameras) != LAYOUT["seven"]
            or len(result["ticks"]) != 269
            or start is not None
            or seconds is not None
        ):
            raise ValueError("Full replay requires all seven views of 025 and no trimming options")
        begin, duration = 0, len(result["ticks"])
        filters = "setpts=PTS-STARTPTS"
    else:
        begin, duration = interval(result, start, 12 if seconds is None else seconds)
        filters = (
            f"trim=start_frame={30 * begin}:end_frame={30 * (begin + duration)},setpts=PTS-STARTPTS"
        )
    _transcode(dest, recording, cameras, begin, duration, filters, full_025, result)


def playback_026(dest: Path) -> None:
    """Local seven-camera development session. No query, detector or inferred time axis."""
    if (
        dest.name != "session-026"
        or dest.exists()
        or not dest.resolve().is_relative_to(Path(".local").resolve())
    ):
        raise ValueError("Use a new private .local/.../session-026 directory")
    _transcode(dest, "026", list(LAYOUT["seven"]), 0, 258, "setpts=PTS-STARTPTS", True, None)


def _transcode(
    dest: Path,
    recording: str,
    cameras: list[int],
    begin: int,
    duration: int,
    filters: str,
    whole: bool,
    result: dict | None,
) -> None:
    sources = {str(c): f"{recording}_{c}.avi" for c in cameras}
    audit = {}
    if whole:
        coverage = Path(__file__).resolve().parents[1] / "benchmarks/results/coverage.json"
        audit = json.loads(coverage.read_text())[recording]["streams"]
    pins = manifest(study=True)
    for filename in sources.values():
        if filename not in pins or not check(R / filename, pins[filename]):
            raise ValueError("Missing or unverified CHIRLA input. Check MTMC_CACHE.")

    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    segments = []
    for cam, filename in sources.items():
        name = f"view-{cam}.mp4"
        # Decode from the origin. Select a contiguous 30 Hz source frame interval,
        # then reset only the output PTS. Drop audio and other streams entirely.
        print(f"Preparing camera {cam}…", flush=True)
        job = subprocess.run(
            command(
                "-progress",
                "pipe:1",
                "-xerror",
                "-protocol_whitelist",
                "file",
                "-threads",
                "2",
                "-i",
                str(R / filename),
                "-an",
                "-sn",
                "-dn",
                "-map_metadata",
                "-1",
                "-map",
                "0:v:0",
                "-vf",
                filters,
                "-fps_mode",
                "passthrough",
                "-c:v",
                "libx264",
                "-g",
                "30",
                "-bf",
                "0",
                "-threads",
                "2",
                "-pix_fmt",
                "yuv420p",
                "-preset",
                "veryfast",
                "-crf",
                "18",
                "-movflags",
                "+faststart",
                str(dest / name),
            ),
            check=True,
            timeout=600 if whole else 180,
            stdout=subprocess.PIPE,
            text=True,
        )
        count = encoded_frames(job.stdout, duration)
        if whole and count != audit[cam]["decode"]["decoded"]:
            raise ValueError("Encoded frame count differs from the historical source audit")
        if not whole and count != 30 * duration:
            raise ValueError("The requested excerpt extends beyond the source")
        segments.append(
            dict(
                camera=cam,
                path=name,
                startMs=begin * 1000,
                durationMs=round(count * 1000 / 30),
                frameCount=count,
            )
        )
    if result is not None:
        private_write(dest / "search.json", result)
    private_write(
        dest / "archive.json",
        dict(
            version=1,
            clock="elapsed",
            recording=recording,
            segments=segments,
            **({"search": "search.json"} if result is not None else {}),
            extent=f"full-{recording}" if whole else "excerpt",
            credit="CHIRLA • Dominguez-Dager et al. • https://doi.org/10.57760/sciencedb.20543 • CC BY 4.0 • silent H.264 "
            + ("full recording" if whole else "excerpt"),
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--search", type=Path)
    mode.add_argument(
        "--playback-026",
        action="store_true",
        help="Add only the existing 026 recordings without a search",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--start", type=int, help="Elapsed whole second, defaults to centering the seed"
    )
    parser.add_argument("--seconds", type=int, help="Excerpt length, default 12 seconds")
    parser.add_argument(
        "--full-025",
        action="store_true",
        help="Preserve each complete source in the previously evaluated seven-camera 025 recording",
    )
    args = parser.parse_args()
    os.umask(0o077)
    if args.playback_026:
        if args.full_025 or args.start is not None or args.seconds is not None:
            parser.error("Playback 026 takes no 025 or excerpt options")
        playback_026(args.out)
    else:
        prepare(
            args.search, args.out, start=args.start, seconds=args.seconds, full_025=args.full_025
        )
    print("Open this private folder in Archive:", args.out)


if __name__ == "__main__":
    main()

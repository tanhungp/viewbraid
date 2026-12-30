"""Verify local CHIRLA videos or build a private seven-camera viewer for 025 and/or 026.

Playback reads only verified AVIs, never downloads data and requires no search.
Run from the checkout root. See docs/chirla.md for the supported cache layouts.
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

ROOT = Path(__file__).resolve().parents[1]
SESSIONS = {"025": 269, "026": 258}
CHOICES = [*SESSIONS, "both"]


def _private_destination(dest: Path) -> None:
    root = Path.cwd() / ".local"
    if (
        root.is_symlink()
        or dest.resolve() == root
        or not dest.resolve().is_relative_to(root)
        or dest.exists()
        or dest.is_symlink()
    ):
        raise ValueError("Choose a new private output directory under .local/")


def _inputs(recording: str, cameras: list[int]) -> dict[str, Path]:
    """Resolve the verified cache or the original release tree without renaming anything."""
    pins = manifest(study=True)
    sources = {}
    errors = []
    for cam in cameras:
        name = f"{recording}_{cam}.avi"
        source = R / name
        if not source.exists() and not source.is_symlink():
            folder = R / "videos" / f"seq_{recording}"
            matches = list(folder.glob(f"camera_{cam}_*.avi"))
            if len(matches) != 1:
                problem = "missing" if not matches else "multiple originals"
                errors.append(f"{name} ({problem})")
                continue
            source = matches[0]
        if not source.is_file() or name not in pins or not check(source, pins[name]):
            errors.append(f"{name} (size or SHA-256 mismatch)")
            continue
        sources[str(cam)] = source
    if errors:
        raise ValueError("Check MTMC_CACHE and original CHIRLA V2 files: " + ", ".join(errors))
    return sources


def _check_tools() -> None:
    try:
        subprocess.run(
            [
                "node",
                "--input-type=module",
                "-e",
                'import {offlineShell} from "./offline.mjs"; await offlineShell()',
            ],
            cwd=ROOT / "studio",
            check=True,
            capture_output=True,
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError("Use Node 22 and run npm --prefix studio ci --ignore-scripts") from exc
    try:
        for flag, codec in [("-decoders", "mpeg4"), ("-encoders", "libx264")]:
            result = subprocess.run(
                command("-hide_banner", flag),
                check=True,
                capture_output=True,
                text=True,
                timeout=30,
            )
            if not any(row.split()[1:2] == [codec] for row in result.stdout.splitlines()):
                raise ValueError(f"FFmpeg lacks {codec} support")
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        raise ValueError("Use uv run --frozen --with imageio-ffmpeg==0.8.2 for CHIRLA") from exc


def playback(choice: str, dest: Path | None) -> None:
    """Check the entire selection before writing the first clip. None means check only."""
    if choice not in CHOICES:
        raise ValueError("Choose 025, 026 or both")
    if Path.cwd() != ROOT:
        raise ValueError("Run from the ViewBraid checkout root")
    if dest is not None:
        _private_destination(dest)
    _check_tools()
    cameras = list(LAYOUT["seven"])
    requested = list(SESSIONS) if choice == "both" else [choice]
    verified = {}
    for recording in requested:
        sources = _inputs(recording, cameras)
        verified[recording] = sources
        size = sum(p.stat().st_size for p in sources.values())
        print(f"{recording} · 7 AVIs verified · {size:,} bytes · playback only", flush=True)
    if dest is None:
        print("Viewer build and FFmpeg checks passed. No clips written.")
        return
    for recording, sources in verified.items():
        folder = dest if recording == requested[0] else dest / "session-026"
        _transcode(
            folder,
            recording,
            cameras,
            0,
            SESSIONS[recording],
            "setpts=PTS-STARTPTS",
            True,
            None,
            verified=sources,
        )
    try:
        subprocess.run(["node", "studio/replay.mjs", str(dest)], check=True, timeout=60)
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError(
            f"Video export complete. Check the Node setup and run node studio/replay.mjs {dest}"
        ) from exc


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
    _private_destination(dest)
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
    _private_destination(dest)
    if dest.name != "session-026":
        raise ValueError("Use a new private .local/.../session-026 directory")
    _transcode(
        dest, "026", list(LAYOUT["seven"]), 0, SESSIONS["026"], "setpts=PTS-STARTPTS", True, None
    )


def _transcode(
    dest: Path,
    recording: str,
    cameras: list[int],
    begin: int,
    duration: int,
    filters: str,
    whole: bool,
    result: dict | None,
    *,
    verified: dict[str, Path] | None = None,
) -> None:
    sources = verified if verified is not None else _inputs(recording, cameras)
    audit = {}
    if whole:
        coverage = ROOT / "benchmarks/results/coverage.json"
        audit = json.loads(coverage.read_text())[recording]["streams"]

    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    segments = []
    for cam, source in sources.items():
        name = f"view-{cam}.mp4"
        # Decode from the origin. Select a contiguous 30 Hz source frame interval,
        # then reset only the output PTS. Drop audio and other streams entirely.
        print(f"Preparing {recording} camera {cam}…", flush=True)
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
                str(source),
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
            credit=(
                "CHIRLA • Domínguez-Dager, Escalona, Gómez-Donoso and Cazorla • "
                "University of Alicante • https://doi.org/10.57760/sciencedb.20543 • "
                "CC BY 4.0 • https://creativecommons.org/licenses/by/4.0/ • silent H.264 "
                + ("full recording" if whole else "excerpt")
            ),
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--check", choices=CHOICES, help="Check Node, FFmpeg and AVI sizes and SHA-256"
    )
    mode.add_argument("--playback", choices=CHOICES, help="Build a video-only viewer and exit")
    mode.add_argument("--search", type=Path, help="Existing local report for a separate review")
    mode.add_argument(
        "--playback-026",
        action="store_true",
        help="Add only the existing 026 recordings without a search",
    )
    parser.add_argument(
        "--out", type=Path, help="New .local/ folder. Playback defaults to .local/chirla-CHOICE"
    )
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
    try:
        if not args.search and (
            args.full_025 or args.start is not None or args.seconds is not None
        ):
            parser.error("Only --search accepts --full-025, --start or --seconds")
        if args.check:
            if args.out:
                parser.error("--check does not write an archive. Omit --out")
            playback(args.check, None)
            return
        if args.playback:
            playback(args.playback, args.out or Path(f".local/chirla-{args.playback}"))
            return
        if not args.out:
            parser.error("Provide --out with --search or --playback-026")
        if args.playback_026:
            playback_026(args.out)
        else:
            prepare(
                args.search,
                args.out,
                start=args.start,
                seconds=args.seconds,
                full_025=args.full_025,
            )
    except (
        OSError,
        RuntimeError,
        KeyError,
        ValueError,
        TypeError,
        subprocess.SubprocessError,
    ) as exc:
        parser.error(str(exc))
    print("Open this private folder in Archive:", args.out)


if __name__ == "__main__":
    main()

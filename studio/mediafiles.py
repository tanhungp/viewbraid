"""Offline video IO. Preserve presentation times, never derive frames from average FPS."""

import subprocess
import tempfile
from bisect import bisect_right
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import IO

from .sources import command

# A normal source file, never a playlist, network protocol or device.
FORMATS = "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi"
MAX_FRAMES = 1_000_000


@dataclass(frozen=True)
class Timing:
    width: int
    height: int
    duration_ms: int
    pts_us: tuple[int, ...]

    def samples(self, offset_ms: int, duration_ms: int) -> dict[int, int]:
        """One-based presentation ordinal → source second. Only the frame covering t."""
        start = -(-offset_ms // 1000)
        end = -(-(offset_ms + duration_ms) // 1000)
        indices = {}
        for second in range(start, end):
            time = (second * 1000 - offset_ms) * 1000
            frame = bisect_right(self.pts_us, time)
            if not frame or frame in indices:
                raise ValueError("Ambiguous or sub-1 fps samples. Use --analysis none.")
            indices[frame] = second
        return indices


@contextmanager
def media(path: Path, *args: str) -> Iterator[IO[bytes]]:
    cmd = command(
        "-xerror",
        "-protocol_whitelist",
        "file",
        "-format_whitelist",
        FORMATS,
        "-threads",
        "2",
        "-i",
        str(path.resolve()),
        "-map",
        "0:v:0",
        "-an",
        "-sn",
        "-dn",
        *args,
    )
    with (
        tempfile.TemporaryFile() as errors,
        subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=errors, stdin=subprocess.DEVNULL
        ) as job,
    ):
        assert job.stdout is not None
        try:
            yield job.stdout
            if job.wait() != 0:
                errors.seek(0)
                why = errors.read(800).decode("utf8", "replace").strip().splitlines()
                detail = " ".join(why[-2:]) or "no readable video"
                raise ValueError(
                    f"Cannot process {path.name}. Check the format or file integrity. {detail}"
                )
        finally:
            if job.poll() is None:
                job.kill()
                job.wait()


def timing(path: Path) -> Timing:
    # Packet timestamps and final duration from the same FFmpeg used for conversion.
    # Sort by PTS (presentation), since input with B frames arrives in decode order.
    scale = Fraction(0)
    w = h = 0
    packets: list[tuple[int, int]] = []
    with media(
        path,
        "-c:v",
        "copy",
        "-avoid_negative_ts",
        "disabled",
        "-frames:v",
        str(MAX_FRAMES + 1),
        "-f",
        "framecrc",
        "pipe:1",
    ) as stream:
        for raw in stream:
            line = raw.decode("ascii", "replace").strip()
            if line.startswith("#tb 0:"):
                scale = Fraction(line.split()[-1]) * 1_000_000
            elif line.startswith("#dimensions 0:"):
                w, h = map(int, line.split()[-1].split("x"))
            elif line.startswith("0,"):
                _, _, pts, duration, *_ = line.split(",")
                packets.append((int(pts), int(duration)))
    if not (packets and scale > 0 and 1 <= w <= 16384 and 1 <= h <= 16384):
        raise ValueError(f"{path.name} has no usable video clock or dimensions")
    if len(packets) > MAX_FRAMES:
        raise ValueError(f"Split {path.name} into files of at most {MAX_FRAMES:,} frames")
    packets.sort()
    first = packets[0][0]
    pts_us = tuple(round((p - first) * scale) for p, _ in packets)
    if any(a >= b for a, b in zip(pts_us, pts_us[1:], strict=False)) or packets[-1][1] <= 0:
        raise ValueError(
            f"{path.name} needs distinct timestamps and an explicit final frame duration"
        )
    end = round((packets[-1][0] + packets[-1][1] - first) * scale / 1000)
    if not 1 <= end <= 86_400_000:
        raise ValueError(f"Split {path.name} into non-empty clips of at most one day")
    return Timing(w, h, end, pts_us)


def proxy(source: Path, output: Path, before: Timing) -> Timing:
    """Silent, browser-friendly, timestamp-preserving copy. Validate the result before indexing."""
    with media(
        source,
        "-map_metadata",
        "-1",
        "-map_chapters",
        "-1",
        "-vf",
        "setpts=PTS-STARTPTS,pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-fps_mode",
        "passthrough",
        "-enc_time_base",
        "demux",
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-bf",
        "0",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-progress",
        "pipe:1",
        "-stats_period",
        "4",
        str(output),
    ) as stream:
        for line in stream:
            if line.startswith(b"out_time_us=") and before.duration_ms > 30000:
                value = line.split(b"=", 1)[1].strip()
                if value.isdigit():
                    print(
                        f"  Converted {int(value) / 1e6:.1f} of {before.duration_ms / 1000:.1f} seconds",
                        flush=True,
                    )
    after = timing(output)
    if (
        len(after.pts_us) != len(before.pts_us)
        or any(abs(a - b) > 1 for a, b in zip(after.pts_us, before.pts_us, strict=True))
        or abs(after.duration_ms - before.duration_ms) > 100
    ):
        raise ValueError(
            f"{source.name} changed timestamps or frame count during conversion. Remux the source and retry."
        )
    return after


def pixels(
    path: Path, times: Timing, indices: dict[int, int], detector: bool
) -> Iterator[tuple[int, int, bytes]]:
    """Decode in display order. Yield only frames chosen from actual presentation times."""
    if not indices:
        return
    width, height, fmt, channels = (544, 320, "rgb24", 3) if detector else (192, 108, "gray", 1)
    size = width * height * channels
    with media(
        path,
        "-vf",
        f"scale={width}:{height}:flags=bilinear",
        "-fps_mode",
        "passthrough",
        "-pix_fmt",
        fmt,
        "-f",
        "rawvideo",
        "pipe:1",
    ) as stream:
        for frame in range(1, len(times.pts_us) + 1):
            data = stream.read(size)
            if len(data) != size:
                raise ValueError(f"Incomplete decode of {path.name} at frame {frame}")
            if frame in indices:
                yield frame, indices[frame], data
        if stream.read(1):
            raise ValueError(f"Extra decoded frames in {path.name}")

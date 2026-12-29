"""A finite local source contract. The RTSP fixture can only publish generated pixels."""

import socket
import subprocess
import time
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Protocol

from PIL import Image

from .scene import FPS, H, W, frames

EPOCH = datetime(2026, 5, 14, 9, 42, 0, tzinfo=UTC)
type Segment = dict[str, str | int]


def ffmpeg() -> str:
    try:
        from importlib import import_module

        get_ffmpeg_exe = import_module("imageio_ffmpeg").get_ffmpeg_exe
    except ImportError as exc:
        raise RuntimeError(
            "Generating the sample requires uv run --with imageio-ffmpeg==0.8.2"
        ) from exc
    return str(get_ffmpeg_exe())


def iso(dt: datetime) -> str:
    if dt.utcoffset() != timedelta(0):
        raise ValueError("A UTC instant is required")
    return dt.isoformat(timespec="milliseconds").replace("+00:00", "Z")


@dataclass(frozen=True)
class Window:
    camera: int
    start: int
    end: int

    def __post_init__(self):
        if self.camera not in range(1, 5) or not 0 <= self.start < self.end <= 24:
            raise ValueError("Outside the synthetic scene")

    def segment(self) -> Segment:
        dt = EPOCH + timedelta(seconds=self.start)
        duration = (self.end - self.start) * 1000
        rel = f"{dt:%Y/%m/%d}/{self.camera}/{dt:%Y%m%dT%H%M%S}.000Z_{duration}ms.mp4"
        return dict(camera=str(self.camera), startUtc=iso(dt), durationMs=duration, path=rel)


class Source(Protocol):
    def record(self, window: Window, path: Path) -> None:
        """Finalize one video-only segment or fail without publishing an index."""
        ...


def command(*args: str) -> list[str]:
    return [ffmpeg(), "-nostdin", "-v", "error", "-n", *args]


def encode(stream: Iterator[Image.Image], output: Path) -> None:
    cmd = command(
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{H}",
        "-r",
        str(FPS),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-bf",
        "0",
        "-threads",
        "2",
        "-preset",
        "veryfast",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-g",
        str(FPS),
        "-movflags",
        "+faststart",
        str(output),
    )
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
        assert process.stdin is not None
        with process.stdin as pipe:
            for image in stream:
                pipe.write(image.tobytes())
        if process.wait():
            raise RuntimeError("The synthetic video encoder failed")


class Generated:
    def record(self, window: Window, path: Path) -> None:
        encode(frames(window.camera, window.start, window.end), path)


def decoded(path: Path, seconds: int) -> Iterator[Image.Image]:
    """Sample exact whole seconds from a *generated* 30 Hz file, without seeking."""
    cmd = command(
        "-threads",
        "2",
        "-i",
        str(path),
        "-vf",
        rf"select=not(mod(n\,{FPS}))+gte(n\,{seconds * FPS - 1})",
        "-fps_mode",
        "passthrough",
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "pipe:1",
    )
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as process:
        assert process.stdout is not None
        with process.stdout as pipe:
            for _ in range(seconds):
                rgb = pipe.read(W * H * 3)
                if len(rgb) != W * H * 3:
                    raise ValueError("Truncated synthetic segment")
                yield Image.frombytes("RGB", (W, H), rgb)
            if len(pipe.read(W * H * 3)) != W * H * 3:
                raise ValueError("Incomplete final second")
            if pipe.read(1):
                raise ValueError("Extra synthetic frames")
        if process.wait():
            raise ValueError("Could not decode the synthetic segment")


class Loopback:
    """Opt-in one-shot RTSP/TCP test. No user URL, microphone or device access."""

    def record(self, window: Window, path: Path) -> None:
        from tempfile import TemporaryDirectory

        if window.end - window.start > 6:
            raise ValueError("RTSP test is limited to six seconds")
        with TemporaryDirectory() as temp:
            clip = Path(temp) / "sender.mp4"
            Generated().record(window, clip)
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            address = f"rtsp://127.0.0.1:{port}/generated"
            receive = command(
                "-rtsp_transport",
                "tcp",
                "-rtsp_flags",
                "listen",
                "-listen_timeout",
                "5",
                "-i",
                address,
                "-an",
                "-c:v",
                "copy",
                # Our sender is CFR with no B frames. RTSP can omit the first PTS,
                # so rebuild *only this fixture's* 90 kHz H.264 clock by packet.
                "-bsf:v",
                "setts=pts=N*3000:dts=N*3000:duration=3000:time_base=1/90000",
                "-frames:v",
                str(FPS * (window.end - window.start)),
                "-movflags",
                "+faststart",
                str(path),
            )
            publish = command(
                "-re",
                "-i",
                str(clip),
                "-an",
                "-c:v",
                "copy",
                "-f",
                "rtsp",
                "-rtsp_transport",
                "tcp",
                address,
            )
            with subprocess.Popen(receive) as receiver:
                try:
                    # A connection probe would consume the only RTSP session.
                    time.sleep(0.35)
                    if receiver.poll() is not None:
                        raise RuntimeError("RTSP listener unavailable")
                    subprocess.run(publish, check=True, timeout=12)
                    if receiver.wait(timeout=8):
                        raise RuntimeError("RTSP receive failed")
                finally:
                    if receiver.poll() is None:
                        receiver.kill()

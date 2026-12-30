"""Prepare a private Studio archive from local, authorized recording files."""

import argparse
import hashlib
import json
import os
import re
import tempfile
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

from mtmc.search import private_write

from .analysis import CHANGE, DETECTOR, detector, observations
from .mediafiles import proxy, timing
from .sources import iso

VIDEO = {".avi", ".mp4", ".mov", ".m4v", ".webm", ".mkv"}
PARTITION = re.compile(
    r"(\d{4})/(\d\d)/(\d\d)/([^/]+)/(\d{4})(\d\d)(\d\d)T(\d\d)(\d\d)(\d\d)"
    r"(\.\d{3})?Z_(\d+)(ms|s)\.(mp4|webm|m4v)",
    re.I,
)
EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


@dataclass(frozen=True)
class Clip:
    path: Path
    camera: str
    start: int
    duration: int | None = None


@dataclass(frozen=True)
class Collection:
    root: Path
    recording: str
    origin: int | None
    alignment: str
    clips: list[Clip]


def integer(value, name: str, minimum=0) -> int:
    if type(value) is not int or not minimum <= value <= 86_400_000:
        raise ValueError(f"Invalid {name}. Use integer milliseconds in a single day.")
    return value


def identifier(value) -> str:
    if (
        not isinstance(value, (int, str))
        or isinstance(value, bool)
        or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,47}", str(value))
    ):
        raise ValueError(
            "Use a 1–48 character camera or recording ID with letters, numbers, - or _"
        )
    return str(value)


def utc(value) -> int:
    if not isinstance(value, str) or not re.fullmatch(
        r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d{3})?Z", value
    ):
        raise ValueError("Use UTC times such as 2026-05-14T09:42:00.125Z")
    return (datetime.fromisoformat(value) - EPOCH) // timedelta(milliseconds=1)


def partition(path: Path, name: str) -> Clip:
    m = PARTITION.fullmatch(name)
    if not m:
        raise ValueError(
            f"No clock for {path.name}. Supply archive.json with offsets, use UTC partitions or confirm one file per synchronized view with --aligned."
        )
    if m.groups()[:3] != m.groups()[4:7]:
        raise ValueError(f"UTC directory disagrees with {path.name}")
    start = utc(f"{m[5]}-{m[6]}-{m[7]}T{m[8]}:{m[9]}:{m[10]}{m[11] or ''}Z")
    duration = integer(int(m[12]) * (1000 if m[13].lower() == "s" else 1), "filename duration", 1)
    return Clip(path, identifier(m[4]), start, duration)


def local_file(root: Path, name) -> Path:
    if (
        not isinstance(name, str)
        or "\\" in name
        or ":" in name
        or any(part in {"", ".", ".."} for part in name.split("/"))
    ):
        raise ValueError("Use relative paths inside the recording folder")
    path = root
    for part in name.split("/"):
        path /= part
        if path.is_symlink():
            raise ValueError(f"Use an actual file instead of a symbolic link ({part})")
    if not path.is_file():
        raise ValueError(f"Missing local recording {name}")
    if path.suffix.lower() not in VIDEO:
        raise ValueError(f"Unsupported video {name}. Use AVI, MOV, MKV, MP4, M4V or WebM.")
    return path


def document(path: Path) -> dict:
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 16 * 1024**2:
        raise ValueError(f"Expected a regular JSON file up to 16 MiB ({path.name})")
    doc = json.loads(path.read_bytes())
    if not isinstance(doc, dict):
        raise ValueError(f"Expected a JSON object in {path.name}")
    return doc


def manifest(path: Path) -> Collection:
    doc = document(path)
    if doc.get("version") != 1 or doc.get("clock", "utc") not in {"elapsed", "utc"}:
        raise ValueError("Expected a version 1 elapsed or UTC source manifest")
    if any(key in doc for key in ("extent", "measurements", "analysis", "search")):
        raise ValueError(
            "Open this prepared archive directly in Studio. For new analysis supply a separate source manifest with only recordings and times."
        )
    elapsed = doc.get("clock") == "elapsed"
    if elapsed and "originUtc" in doc:
        raise ValueError("Elapsed recordings cannot specify originUtc")
    origin = None if elapsed else utc(doc.get("originUtc"))
    clips = []
    if not isinstance(doc.get("segments"), list):
        raise ValueError("Expected a segments array in the source manifest")
    for s in doc["segments"]:
        if not isinstance(s, dict) or ("startUtc" if elapsed else "startMs") in s:
            raise ValueError("Use one clock for all recording segments")
        name = s.get("path")
        if not isinstance(name, str):
            raise ValueError("Every segment needs a relative path")
        file = local_file(path.parent, name)
        start = integer(s.get("startMs"), "startMs") if elapsed else utc(s.get("startUtc"))
        duration = integer(s["durationMs"], "durationMs", 1) if "durationMs" in s else None
        clip = Clip(file, identifier(s.get("camera")), start, duration)
        if PARTITION.fullmatch(name):
            expected = partition(file, name)
            if elapsed or replace(clip, duration=duration or expected.duration) != expected:
                raise ValueError(f"UTC filename disagrees with manifest for {name}")
            clip = expected
        clips.append(clip)
    return Collection(path.parent, identifier(doc.get("recording")), origin, "manifest", clips)


def discover(source: Path, aligned: bool, recording: str | None) -> Collection:
    if source.is_symlink() or not source.exists():
        raise ValueError("Select an existing local folder, manifest or recording file")
    source = source.resolve()
    info = source / "archive.json" if source.is_dir() else source
    if info.suffix.lower() == ".json" and (info.exists() or info.is_symlink()):
        if aligned or recording is not None:
            raise ValueError(
                "The manifest defines camera offsets and recording ID. Omit --aligned and --recording."
            )
        return manifest(info)
    name = identifier(recording or "local")
    if not source.is_dir():
        return Collection(
            source.parent,
            name,
            None,
            "single",
            [Clip(local_file(source.parent, source.name), "1", 0)],
        )
    names = sorted(
        p.relative_to(source).as_posix()
        for p in source.rglob("*")
        if p.suffix.lower() in VIDEO
        and not any(part.startswith(".") for part in p.relative_to(source).parts)
    )
    if not names:
        raise ValueError("No local videos found. Use AVI, MOV, MKV, MP4, M4V or WebM.")
    clips = []
    for rel in names:
        path = local_file(source, rel)
        if not aligned:
            clips.append(partition(path, rel))
        else:
            if PARTITION.fullmatch(rel):
                raise ValueError("Omit --aligned to preserve the UTC times in partition filenames.")
            camera = identifier(re.sub("[^A-Za-z0-9_-]+", "-", path.stem).strip("-_"))
            if any(c.camera == camera for c in clips):
                raise ValueError(
                    f"Duplicate derived camera ID {camera}. Supply an explicit manifest."
                )
            clips.append(Clip(path, camera, 0))
    return Collection(
        source,
        name,
        None if aligned else min(c.start for c in clips),
        "aligned" if aligned else "partition",
        clips,
    )


def inspect(data: Collection, analyze: bool) -> Collection:
    if not 1 <= len(data.clips) <= 50000 or len({c.camera for c in data.clips}) > 128:
        raise ValueError("Use 1–50,000 clips from up to 128 cameras")
    if len(set(c.path for c in data.clips)) != len(data.clips):
        raise ValueError("Duplicate source path. Each clip may appear only once.")
    print(
        f"Session {data.recording} · {data.alignment} · "
        + ("elapsed" if data.origin is None else "UTC")
        + " · offsets in ms",
        flush=True,
    )
    clips: list[Clip] = []
    ends: dict[str, int] = {}
    samples = 0
    for c in sorted(data.clips, key=lambda c: (c.camera, c.start)):
        times = timing(c.path)
        if c.duration is not None and abs(c.duration - times.duration_ms) > 1:
            raise ValueError(
                f"{c.path.name} declares {c.duration} ms but its video covers {times.duration_ms} ms. Correct the clock or omit durationMs."
            )
        duration = c.duration or times.duration_ms
        start = c.start - (data.origin or 0)
        gap = c.start - ends.get(c.camera, data.origin or 0)
        if start < 0 or start + duration > 86400000:
            raise ValueError("Clips must fit a single day from the specified clock origin")
        if gap < 0:
            raise ValueError(f"Overlapping recordings for {c.camera}. Check offsets and durations.")
        ends[c.camera] = c.start + duration
        if analyze:
            samples += len(times.samples(start, duration))
            if samples > 100000:
                raise ValueError(
                    "Split the session into fewer than 100,000 camera seconds, or use --analysis none"
                )
        print(
            f"  {c.camera}  [{start}, {start + duration})  {times.width}x{times.height}  {len(times.pts_us)} frames  gap before {gap} ms  {c.path.name}",
            flush=True,
        )
        clips.append(replace(c, duration=duration))
    return replace(data, clips=clips)


def checksum(path: Path) -> str:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a local regular file for {path.name}")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_clip(root: Path, slot: str, c: Clip, info: dict, model) -> dict:
    """A finished directory is the resume boundary. No files in it are ever replaced."""
    dest = root / slot
    signature = {**info, "sourceSha256": checksum(c.path), "path": f"{slot}/video.mp4"}
    if dest.is_symlink():
        raise ValueError("Unsafe checkpoint directory")
    if dest.exists():
        check = document(dest / "complete.json")
        metadata = dest / "observations.json"
        if check.get("sha256") == checksum(metadata):
            saved = document(metadata)
            if all(saved.get(k) == v for k, v in signature.items()) and saved.get(
                "videoSha256"
            ) == checksum(dest / "video.mp4"):
                print("  Verified checkpoint", flush=True)
                return saved
        raise ValueError(
            f"Source or output changed for {slot}. Preserve this folder and use a new --out."
        )
    with tempfile.TemporaryDirectory(prefix=".preparing-", dir=root) as tmp:
        folder = Path(tmp)
        output = folder / "video.mp4"
        before = timing(c.path)
        times = proxy(c.path, output, before)
        assert c.duration is not None
        duration = min(c.duration, times.duration_ms)
        if abs(duration - c.duration) > 1:
            raise ValueError(
                f"Encoded tail shortened for {c.path.name}. Check the source duration."
            )
        samples = []
        if info["method"] != "none":
            samples = observations(output, times, info["offsetMs"], duration, model)
        if checksum(c.path) != signature["sourceSha256"]:
            raise ValueError(f"{c.path.name} changed during conversion")
        saved = {
            **signature,
            "frameCount": len(times.pts_us),
            "resolution": [times.width, times.height],
            "durationMs": duration,
            "samples": samples,
            "videoSha256": checksum(output),
        }
        metadata = folder / "observations.json"
        private_write(metadata, saved)
        if metadata.stat().st_size > 16 * 1024**2:
            raise ValueError(
                "Per-file measurements exceed 16 MiB. Split the source into shorter segments."
            )
        private_write(folder / "complete.json", {"sha256": checksum(metadata)})
        folder.rename(dest)
    return saved


def prepare(data: Collection, out: Path, mode: str, resume: bool, model=None) -> None:
    method = {"none": "none", "motion": CHANGE, "detector": DETECTOR}[mode]
    common = {"version": 1, "recording": data.recording, "method": method}
    plan = {
        **common,
        "origin": data.origin,
        "alignment": data.alignment,
        "sources": [
            [str(c.path.relative_to(data.root)), c.camera, c.start, c.duration] for c in data.clips
        ],
    }
    if out.is_symlink() or (out.exists() and not resume):
        raise ValueError("Use a new output folder. For an interrupted conversion, add --resume.")
    if resume:
        if (
            not out.is_dir()
            or (out / "archive.json").exists()
            or document(out / "prepare.json") != plan
        ):
            raise ValueError(
                "Resume requires a matching incomplete export. Use a new --out for a fresh run."
            )
    else:
        out.mkdir(parents=True, mode=0o700)
        private_write(out / "prepare.json", plan)
    doc: dict = {
        "version": 1,
        "recording": data.recording,
        "alignment": data.alignment,
        "segments": [],
    }
    if data.origin is None:
        doc["clock"] = "elapsed"
    else:
        doc["originUtc"] = iso(EPOCH + timedelta(milliseconds=data.origin))
    files = []
    bytes_used = 0
    for n, c in enumerate(data.clips, 1):
        print(f"[{n}/{len(data.clips)}] {c.camera} · silent proxy · {mode}", flush=True)
        slot = f"clip-{n:05d}"
        offset = c.start - (data.origin or 0)
        identity = {**common, "camera": c.camera, "offsetMs": offset}
        result = write_clip(out, slot, c, identity, model)
        segment = {key: result[key] for key in ("camera", "path", "durationMs", "frameCount")}
        if data.origin is None:
            segment["startMs"] = c.start
        else:
            segment["startUtc"] = iso(EPOCH + timedelta(milliseconds=c.start))
        if method != "none":
            files.append(f"{slot}/observations.json")
            bytes_used += (out / files[-1]).stat().st_size
            if bytes_used > 64 * 1024**2:
                raise ValueError(
                    "Measurements exceed 64 MiB. Split this collection into smaller sessions."
                )
            print(f"  {len(result['samples'])} samples", flush=True)
        doc["segments"].append(segment)
    if files:
        doc["analysis"] = {"version": 1, "method": method, "files": files}
    with tempfile.TemporaryDirectory(prefix=".finishing-", dir=out) as temp:
        index = Path(temp) / "archive.json"
        private_write(index, doc)
        os.link(index, out / "archive.json")  # Atomic, no clobber.
    print(
        f"Ready. In Studio choose Archive → Open folder → {out}\nKeep this folder and its local measurements private.",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path, help="Local file, source manifest, UTC partitions or aligned folder"
    )
    parser.add_argument(
        "--aligned",
        action="store_true",
        help="Confirm one file per camera, all starting at elapsed zero",
    )
    parser.add_argument(
        "--recording", help="Session ID for files without a manifest (default local)"
    )
    parser.add_argument(
        "--analysis",
        choices=("motion", "detector", "none"),
        default="motion",
        help="Luma change (default), verified Intel detector, or playback only",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Inspect video packet clocks and prerequisites without writing",
    )
    parser.add_argument(
        "--out", type=Path, help="New private output directory outside the input folder"
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Verify and reuse clips from a matching incomplete output",
    )
    args = parser.parse_args()
    os.umask(0o077)
    if not args.check and not args.out:
        parser.error("Choose --out or run --check first")
    if args.check and args.resume:
        parser.error("Use --resume only when writing an archive")
    try:
        if (
            args.out
            and args.source.is_dir()
            and args.out.resolve().is_relative_to(args.source.resolve())
        ):
            raise ValueError("Keep the output outside the recording folder")
        data = discover(args.source, args.aligned, args.recording)
        if not args.check and not args.resume and args.out.exists():
            raise ValueError("Use a new --out, or add --resume for a matching incomplete output.")
        data = inspect(data, args.analysis != "none")
        model = detector() if args.analysis == "detector" else None
        if args.check:
            print(
                "Checked packet clocks only. Conversion will validate decoding and presentation times."
            )
        else:
            prepare(data, args.out, args.analysis, args.resume, model)
    except KeyboardInterrupt:
        parser.exit(130, "Cancelled. Re-run with --resume for a matching incomplete output.\n")
    except (ValueError, RuntimeError, OSError, OverflowError) as exc:
        parser.exit(2, f"Cannot prepare collection. {exc}\n")


if __name__ == "__main__":
    main()

"""Compare one measured region with saved boxes in an authorized offline collection."""

import argparse
import hashlib
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from mtmc.appearance import dot
from mtmc.scoring import top
from mtmc.search import private_write
from mtmc.vision import colour_stripes

from .analysis import CHANGE, DETECTOR
from .collection import checksum, document, identifier, integer, local_file, utc
from .mediafiles import Timing, pixels, timing

SUFFIX = ".viewbraid-query.json"


@dataclass(frozen=True)
class Region:
    camera: str
    second: int
    xyxy: tuple[int, ...]
    frame: int
    pts_us: int

    def fields(self) -> dict:
        return dict(
            camera=self.camera,
            second=self.second,
            xyxy=list(self.xyxy),
            frame=self.frame,
            ptsUs=self.pts_us,
        )


@dataclass
class Inputs:
    recording: str
    digest: str
    rows: list[list[Region]]
    clips: list[tuple[Path, Timing, list[Region]]]


def regions(data: dict, times: Timing, camera: str, offset: int, duration: int) -> list[Region]:
    chosen = times.samples(offset, duration)
    result = []
    previous = -1
    for row in data["samples"]:
        frame = integer(row["frame"], "file frame", 1)
        sec = integer(row["second"], "report second")
        pts = row["ptsUs"]
        if (
            chosen.get(frame) != sec
            or sec <= previous
            or type(pts) is not int
            or times.pts_us[frame - 1] != pts
            or not 0 <= (sec * 1000 - offset) * 1000 - pts < 1_000_000
        ):
            raise ValueError("Sample does not match the decoded frame and clock")
        boxes = row["boxes"]
        baseline = row.get("baseline", False)
        change = data["method"] == CHANGE
        if ("baseline" in row and (not change or baseline is not True)) or (
            change and not baseline and (previous < 0 or sec != previous + 1)
        ):
            raise ValueError("Expected a change baseline or adjacent samples within each clip")
        limit = 1 if change else 256
        if not isinstance(boxes, list) or len(boxes) > limit or (row.get("baseline") and boxes):
            raise ValueError("Invalid box count for measurement")
        seen = set()
        for box in boxes:
            xy = tuple(box["xyxy"])
            x, y, right, bottom = xy
            if (
                any(type(v) is not int for v in xy)
                or not (0 <= x < right <= times.width and 0 <= y < bottom <= times.height)
                or xy in seen
                or type(box["score"]) not in (int, float)
                or not 0 <= box["score"] <= 1
            ):
                raise ValueError("Duplicate or invalid local measurement")
            seen.add(xy)
            result.append(Region(camera, sec, xy, frame, pts))
        previous = sec
    return result


def load(root: Path) -> Inputs:
    """Only consume a completed studio.collection export. Do not read paths from prepare.json."""
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Choose a local folder made with studio.collection")
    info = root / "archive.json"
    doc = document(info)
    analysis = doc.get("analysis")
    if (
        doc.get("version") != 1
        or doc.get("clock", "utc") not in ("utc", "elapsed")
        or not isinstance(analysis, dict)
        or analysis.get("version") != 1
        or analysis.get("method") not in (DETECTOR, CHANGE)
        or any(k in doc for k in ("search", "extent", "measurements"))
    ):
        raise ValueError("Use studio.collection with --analysis motion or detector first")
    recording = identifier(doc["recording"])
    elapsed = doc.get("clock", "utc") == "elapsed"
    if elapsed and "originUtc" in doc:
        raise ValueError("An elapsed archive cannot have a UTC origin")
    origin = 0 if elapsed else utc(doc["originUtc"])
    if not 1 <= len(doc["segments"]) <= 64:
        raise ValueError("Use 1–64 clips for a local comparison")
    if len(analysis["files"]) != len(doc["segments"]):
        raise ValueError("Each clip needs exactly one observations file")
    digests = [checksum(info)]
    clips = []
    ends: dict[str, int] = {}
    total = 0
    count = 0
    for n, (seg, meta) in enumerate(zip(doc["segments"], analysis["files"], strict=True), 1):
        folder = f"clip-{n:05d}"
        if seg["path"] != folder + "/video.mp4" or meta != folder + "/observations.json":
            raise ValueError("Expected the clip paths and order written by studio.collection")
        path = local_file(root, seg["path"])
        total += path.stat().st_size
        if path.stat().st_size > 256 * 1024**2 or total > 1024**3:
            raise ValueError("Split large sessions. Limit 256 MiB per proxy, 1 GiB total.")
        observed = path.parent / "observations.json"
        data = document(observed)
        digest = checksum(observed)
        if document(path.parent / "complete.json").get("sha256") != digest:
            raise ValueError(f"Measurement checksum differs for {folder}")
        video = checksum(path)
        if data["videoSha256"] != video:
            raise ValueError(f"Video checksum differs for {folder}")
        digests.extend([digest, video])
        camera = identifier(seg["camera"])
        offset = integer(seg["startMs"], "start") if elapsed else utc(seg["startUtc"]) - origin
        duration = integer(seg["durationMs"], "duration", 1)
        if offset < ends.get(camera, 0) or offset + duration > 1_800_000:
            raise ValueError("Use ordered, non-overlapping clips within 30 minutes of origin")
        ends[camera] = offset + duration
        print(f"Checking {n}/{len(doc['segments'])} · {camera} at +{offset} ms", flush=True)
        times = timing(path)
        attrs = dict(
            version=1,
            recording=recording,
            method=analysis["method"],
            camera=camera,
            path=seg["path"],
            offsetMs=offset,
            durationMs=duration,
            frameCount=len(times.pts_us),
            resolution=[times.width, times.height],
        )
        if (
            any(data.get(k) != v for k, v in attrs.items())
            or seg["frameCount"] != len(times.pts_us)
            or abs(times.duration_ms - duration) > 1
        ):
            raise ValueError("Measurement, video and archive clocks or sizes differ")
        found = regions(data, times, camera, offset, duration)
        count += len(found)
        if count > 20000:
            raise ValueError("Split collections with more than 20,000 measured boxes")
        clips.append((path, times, found))
    rows: list[list[Region]] = [[] for _ in range(math.ceil(max(ends.values()) / 1000))]
    for _, _, found in clips:
        for region in found:
            rows[region.second].append(region)
    return Inputs(
        recording, hashlib.sha256("".join(digests).encode("ascii")).hexdigest(), rows, clips
    )


def choose(data: Inputs, camera: str, second: int, box=None, selection=None) -> Region:
    if selection is not None:
        if selection.get("version") != 1 or selection.get("recording") != data.recording:
            raise ValueError("Selection belongs to another recording")
        camera, second, box = selection["camera"], selection["second"], selection["xyxy"]
    camera = identifier(camera)
    second = integer(second, "reference second")
    if second >= len(data.rows):
        raise ValueError("Reference second outside the archive. Count from the recording origin.")
    choices = [
        r for r in data.rows[second] if r.camera == camera and (box is None or list(r.xyxy) == box)
    ]
    if len(choices) != 1:
        raise ValueError(
            "Choose exactly one measured region. Use --list for coordinates or --box X Y RIGHT BOTTOM to disambiguate."
        )
    seed = choices[0]
    if selection is not None:
        video = next(p for p, _, found in data.clips if seed in found)
        if selection.get("videoSha256") != checksum(video) or any(
            selection.get(k) != v for k, v in seed.fields().items()
        ):
            raise ValueError(
                "Selection does not match this source frame. Pick the measured box again."
            )
    return seed


def colours(data: Inputs) -> dict[Region, np.ndarray]:
    """Read only the silent proxies. No model, tracking or stored appearance cache."""
    vectors = {}
    for n, (path, times, found) in enumerate(data.clips, 1):
        if not found:
            continue
        print(f"Reading measured regions · clip {n}/{len(data.clips)}", flush=True)
        groups: dict[int, list[Region]] = {}
        for r in found:
            groups.setdefault(r.frame, []).append(r)
        indices = {frame: rs[0].second for frame, rs in groups.items()}
        for frame, _, rgb in pixels(path, times, indices, True):
            image = Image.frombytes("RGB", (544, 320), rgb)
            for region in groups[frame]:
                x, y, right, bottom = region.xyxy
                crop = image.crop(
                    (
                        x * 544 // times.width,
                        y * 320 // times.height,
                        math.ceil(right * 544 / times.width),
                        math.ceil(bottom * 320 / times.height),
                    )
                )
                normalized = crop.resize((128, 256), Image.Resampling.BICUBIC)
                vectors[region] = colour_stripes(np.asarray(normalized))
    return vectors


def template(data: Inputs) -> dict:
    return dict(
        version=1,
        recording=data.recording,
        inputs=data.digest,
        regions=[dict(**r.fields(), vector=None) for rows in data.rows for r in rows],
    )


def supplied(data: Inputs, doc: dict) -> dict[Region, np.ndarray]:
    if (
        doc.get("version") != 1
        or doc.get("recording") != data.recording
        or doc.get("inputs") != data.digest
    ):
        raise ValueError("Descriptors do not match this archive. Start with --template.")
    if not isinstance(doc.get("regions"), list) or len(doc["regions"]) != sum(map(len, data.rows)):
        raise ValueError("Keep all template rows. For missing descriptors use null.")
    out = {}
    size = None
    for r, row in zip((r for group in data.rows for r in group), doc["regions"], strict=True):
        if any(row.get(k) != v for k, v in r.fields().items()):
            raise ValueError("Keep the measured boxes, source frames and order from --template")
        vec = row["vector"]
        if vec is None:
            continue
        if (
            not isinstance(vec, list)
            or not 2 <= len(vec) <= 1024
            or (size and len(vec) != size)
            or any(type(n) not in (int, float) or not math.isfinite(n) for n in vec)
        ):
            raise ValueError("Use same-length arrays of 2–1024 finite numbers or null")
        size = len(vec)
        values = np.array(vec, dtype=float)
        length = np.linalg.norm(values)
        if not 0 < length < math.inf:
            raise ValueError("Use nonzero finite descriptors or null")
        out[r] = values / length
    return out


def compare(
    data: Inputs, seed: Region, vectors: dict[Region, np.ndarray], name: str, method: str
) -> dict:
    """The engine's cosine and stable top-K operations, without a fitted site cutoff."""
    if seed not in vectors:
        raise ValueError("No descriptor for the selected region. Provide it or choose another.")
    ticks: list[dict] = []
    for sec, row in enumerate(data.rows):
        if sec == seed.second:
            ticks.append(dict(second=sec, seed=True))
            continue
        available = [r for r in row if r in vectors]
        candidates = []
        if available:
            matrix = np.stack([vectors[r] for r in available])
            scores = dot(matrix, np.broadcast_to(vectors[seed], matrix.shape)).clip(-1, 1)[None, :]
            order, _ = top(scores, np.ones_like(scores, dtype=bool))
            candidates = [
                dict(**available[j].fields(), score=float(scores[0, j])) for j in order[0]
            ]
        ticks.append(
            dict(second=sec, state="unknown", compared=len(available), suggestions=candidates)
        )
    return dict(
        version=1,
        recording=data.recording,
        inputs=data.digest,
        name=name,
        method=method,
        seed=seed.fields(),
        ticks=ticks,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Complete local studio.collection folder")
    pick = parser.add_mutually_exclusive_group(required=True)
    pick.add_argument("--list", action="store_true", help="Print up to 25 measured references")
    pick.add_argument(
        "--template", type=Path, help="Write a private descriptor input template to a new JSON file"
    )
    pick.add_argument(
        "--selection", type=Path, help="Selection JSON downloaded from a verified wall box"
    )
    pick.add_argument("--camera", help="Exact camera ID at a measured report")
    parser.add_argument(
        "--second", type=int, help="Whole seconds from the archive origin, starting at 0"
    )
    parser.add_argument(
        "--box",
        nargs=4,
        type=int,
        metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
        help="Exact measured pixels if more than one proposal",
    )
    parser.add_argument("--name", default="first", help="New private query ID, default first")
    parser.add_argument(
        "--features", type=Path, help="Filled --template file instead of decoded color"
    )
    args = parser.parse_args()
    if args.camera is None and (args.box is not None or args.second is not None):
        parser.error("Use --second and --box only with --camera")
    if args.camera is not None and args.second is None:
        parser.error("--camera requires --second")
    if (args.template or args.list) and args.features:
        parser.error("--features requires a selected region")
    os.umask(0o077)
    root = args.folder
    try:
        name = identifier(args.name)
        dest = root / (name + SUFFIX)
        if not (args.list or args.template):
            if dest.is_symlink() or dest.exists():
                raise ValueError("Query exists. Choose another --name.")
            if len(list(root.glob("*" + SUFFIX))) >= 8:
                raise ValueError(
                    "Open up to eight queries per folder. Move old query files aside first."
                )
        data = load(root)
        if args.list:
            choices = [r for group in data.rows for r in group]
            print(f"{len(choices)} measured regions in {len(data.rows)} reports")
            for r in choices[:25]:
                print(
                    f"--camera {r.camera} --second {r.second} --box",
                    *r.xyxy,
                    f"  # file frame {r.frame} · PTS {r.pts_us / 1e6:.6f} s",
                )
            if not choices:
                print(
                    "No reference to select. Inspect recording coverage, detector output or change baselines."
                )
            return
        if args.template:
            if args.template.name.endswith(SUFFIX):
                raise ValueError("Reserve .viewbraid-query.json for results")
            private_write(args.template, template(data))
            print("Fill vector values locally. Keep this file private.")
            return
        selection = document(args.selection) if args.selection else None
        seed = choose(data, args.camera, args.second, args.box, selection)
        vectors = supplied(data, document(args.features)) if args.features else colours(data)
        result = compare(
            data, seed, vectors, name, "object_cosine" if args.features else "color_cosine"
        )
        with tempfile.TemporaryDirectory(dir=root, prefix=".ranking-") as tmp:
            staged = Path(tmp) / "complete.json"
            private_write(staged, result)
            os.link(staged, dest)
        n = sum(bool(t.get("suggestions")) for t in result["ticks"])
        print(
            f"Saved {dest.name} · {n} seconds with alternatives · {len(data.rows)} reports including the reference"
        )
        print(
            "Export unsaved notes, then reopen the collection folder in Studio → Review. Similarity only. No identity decision."
        )
    except KeyboardInterrupt:
        parser.exit(130, "Cancelled. Check the collection before retrying.\n")
    except (KeyError, TypeError, AttributeError, IndexError):
        parser.exit(
            2,
            "Invalid local schema. Use an intact studio.collection archive and its own selection or template.\n",
        )
    except (ValueError, OSError, RuntimeError, OverflowError) as exc:
        parser.exit(2, f"Cannot compare regions. {exc}\n")


if __name__ == "__main__":
    main()

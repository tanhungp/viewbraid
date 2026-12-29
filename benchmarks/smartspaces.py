"""Pinned synthetic MTMC Tracking 2024 inputs. No video or identity features."""

import json
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from mtmc.download import check

REVISION = "d38193be60906679124732a4be9a6516821e2bed"
SOURCE = f"https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces/resolve/{REVISION}"
ROOT = Path(".local/benchmark-loop")
FPS = 30


@dataclass(frozen=True)
class File:
    bytes: int
    sha256: str


@dataclass(frozen=True)
class Simulation:
    scene: str
    labels: File
    calibration: File

    def inputs(self, root: Path, download: bool) -> tuple[Path, Path]:
        folder = f"scene_{self.scene}"
        paths = []
        for name, spec in (
            ("ground_truth.txt", self.labels),
            ("calibration_2025_format.json", self.calibration),
        ):
            path = root / folder / name
            if not check(path, asdict(spec)):
                if not download:
                    raise FileNotFoundError(
                        f"Missing or invalid {path}. Use --download to fetch pinned annotations."
                    )
                url = f"{SOURCE}/MTMC_Tracking_2024/test/{folder}/{name}"
                path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                with TemporaryDirectory(dir=path.parent) as staging:
                    tmp = Path(staging) / name
                    subprocess.run(
                        [
                            "curl",
                            "-q",
                            "-fsSL",
                            "--proto",
                            "=https",
                            "--connect-timeout",
                            "15",
                            "--max-time",
                            "180",
                            "--retry",
                            "2",
                            "--max-filesize",
                            str(spec.bytes),
                            "-o",
                            str(tmp),
                            url,
                        ],
                        check=True,
                    )
                    if not check(tmp, asdict(spec)):
                        raise ValueError(f"Wrong size or SHA-256 for {path}")
                    tmp.chmod(0o600)
                    tmp.replace(path)
            paths.append(path)
        return paths[0], paths[1]


# Byte lengths and LFS SHA-256 from the publisher's inventory at REVISION.
DEV = (
    Simulation(
        "073",
        File(61_931_633, "82a52fb1ce29d003884632f941917d97051ee50598ce6f0079f8eac4bf649aa9"),
        File(41_899, "8832564117b1450245eb69370f27b4ba9d84d960266bb512e4612eeca4ebdf9a"),
    ),
    Simulation(
        "070",
        File(20_121_619, "c253adf574085cf0864bcdcebb51d84896e990fc4cbfa8d041f0229f61f86eb5"),
        File(26_183, "875e156c43cd2be657b2ae6eab0f44d95f98d2129090b803597b73a85b09d4b3"),
    ),
)
HOLDOUT = (
    Simulation(
        "067",
        File(27_362_414, "3f63e3147435b5301352c8cd04644d4cd49776375eb2aa41e3f4430ac5a4e67d"),
        File(26_236, "545463a17bc7013ffe4ffd604a7618aaa2e5e90f6d8798d4b68ae4dd84ee2c7f"),
    ),
    Simulation(
        "075",
        File(52_599_808, "9438f808af5e29cd96742bc01497bf494f9b19d300af1336964ed16d80dad5a3"),
        File(41_933, "5ca1f4b6ed80c827f55551f2c6739ad7996f9472706188fabae7cc088fe3879d"),
    ),
    Simulation(
        "090",
        File(34_544_443, "8a01c59a67c3186a279f6855b26384e03ac17c10c3b6a49a29abfb265bac6f09"),
        File(41_955, "5c5eb14bcb0da654bac8b5eaad92591d4b4de0573f648a478d60a6ae890a7f81"),
    ),
)


@dataclass(frozen=True)
class Labels:
    """Per-identity native visibility bitsets plus padded 1 Hz measurements for grading."""

    views: np.ndarray
    ticks: np.ndarray
    person: np.ndarray
    camera: np.ndarray
    area: np.ndarray
    height: np.ndarray
    xy: np.ndarray
    audit: dict


def calibration(path: Path) -> dict[int, np.ndarray]:
    sensors = json.loads(path.read_text())
    if sensors["calibrationType"] != "cartesian":
        raise ValueError("Expected cartesian calibration")
    matrices = {}
    for sensor in sensors["sensors"]:
        cid = int(sensor["id"].removeprefix("Camera_"))
        attrs = {
            p["name"]: int(p["value"])
            for p in sensor["attributes"]
            if p["name"] in ("fps", "frameWidth", "frameHeight")
        }
        if (
            sensor["type"] != "camera"
            or cid in matrices
            or attrs != dict(fps=FPS, frameWidth=1920, frameHeight=1080)
        ):
            raise ValueError("Unexpected camera, clock or image dimensions")
        h = np.asarray(sensor["homography"], dtype=float)
        projection = np.asarray(sensor["cameraMatrix"], dtype=float)
        if (
            h.shape != (3, 3)
            or projection.shape != (3, 4)
            or not np.isfinite(h).all()
            or np.linalg.matrix_rank(h) != 3
            or not np.allclose(h, projection[:, [0, 1, 3]])
        ):
            raise ValueError("Invalid world-to-image calibration")
        matrices[cid] = np.linalg.inv(h)
    return matrices


def load(labels: Path, sensors: Path) -> Labels:
    """Validate at 30 Hz. Only camera and box geometry determine candidate ordering."""
    matrices = calibration(sensors)
    data = np.loadtxt(labels, ndmin=2, comments=None)
    if (
        not len(data)
        or data.shape[1] != 9
        or not np.isfinite(data).all()
        or not np.equal(data[:, :7], data[:, :7].astype(int)).all()
        or (data[:, :5] < 0).any()
        or (data[:, 5:7] <= 0).any()
    ):
        raise ValueError("Expected nine fields, integer keys and positive boxes")
    # Some published widths/heights include the last boundary pixel.
    limits = np.array([1920, 1080])
    edges = data[:, 3:5] + data[:, 5:7]
    if (data[:, 3:5] >= limits).any() or (edges > limits + 1).any():
        raise ValueError("Box outside calibrated image")
    cams, cam = np.unique(data[:, 0].astype(int), return_inverse=True)
    ids, person = np.unique(data[:, 1].astype(int), return_inverse=True)
    frame = data[:, 2].astype(int)
    first, last = int(frame.min()), int(frame.max())
    if set(cams) != set(matrices) or not 2 <= len(cams) <= 32:
        raise ValueError("Missing camera labels or calibration")
    if len(np.unique(frame)) != last - first + 1:
        raise ValueError("Global hole in the label clock")
    t = frame - first
    views = np.zeros((len(ids), last - first + 1), dtype=np.uint32)
    keys = (person * views.shape[1] + t) * len(cams) + cam
    if np.unique(keys).size != len(data):
        raise ValueError("Duplicate camera, identity and frame")
    np.bitwise_or.at(views, (person, t), 1 << cam)
    # Reference world coordinates are used only for consistency diagnostics.
    world = np.zeros((*views.shape, 2))
    world[person, t] = data[:, 7:]
    if not np.array_equal(world[person, t], data[:, 7:]):
        raise ValueError("Inconsistent simultaneous world coordinates")
    adjacent = (views[:, 1:] != 0) & (views[:, :-1] != 0)
    speed = np.linalg.norm(np.diff(world, axis=1)[adjacent], axis=1) * FPS

    ticks = np.flatnonzero((np.arange(first, last + 1) % FPS) == 0)
    if len(ticks) < 2:
        raise ValueError("Too few whole seconds to score")
    keep = np.flatnonzero(frame % FPS == 0)
    # Stable ties must not disclose source order or identity to either control.
    order = keep[np.lexsort((*data[keep, 3:7].T[::-1], cam[keep], t[keep]))]
    report = np.searchsorted(ticks, t[order])
    counts = np.bincount(report, minlength=len(ticks))
    slot = np.arange(len(order)) - np.repeat(np.cumsum(counts) - counts, counts)
    shape = (len(ticks), int(counts.max()))

    def pad(x: np.ndarray) -> np.ndarray:
        out = np.full((*shape, *x.shape[1:]), -1, dtype=x.dtype)
        out[report, slot] = x
        return out

    x, y, w, h = data[order, 3:7].T
    feet = np.column_stack((x + w / 2, y + h, np.ones(len(x))))
    inverse = np.stack([matrices[c] for c in cams])
    projected = np.einsum("nij,nj->ni", inverse[cam[order]], feet)
    if np.any(np.abs(projected[:, 2]) < 1e-10):
        raise ValueError("Box foot on projection horizon")
    xy = projected[:, :2] / projected[:, 2:]
    errors = np.linalg.norm(xy - data[order, 7:], axis=1)
    audit = dict(
        first_frame=first,
        last_frame=last,
        frames=views.shape[1],
        fps=FPS,
        boxes=len(data),
        identities=len(ids),
        cameras=len(cams),
        reports=len(ticks),
        boundary_plus_one=int((edges > limits).any(axis=1).sum()),
        identity_frames=int(np.count_nonzero(views)),
        multi_view_frames=int(np.count_nonzero(views & (views - 1))),
        camera_coverage={
            int(c): dict(first=int(frames.min()), last=int(frames.max()), labelled=len(frames))
            for c in cams
            if (frames := np.unique(frame[data[:, 0] == c])).size
        },
        max_label_speed_mps=round(float(speed.max(initial=0)), 3),
        foot_error_median_p95_m=np.percentile(errors, [50, 95]).round(3).tolist(),
    )
    return Labels(
        views, ticks, pad(person[order]), pad(cam[order]), pad(w * h), pad(h), pad(xy), audit
    )


@dataclass(frozen=True)
class Gap:
    person: int
    departure: int
    arrival: int
    never_covisible: bool
    stable_5s: bool = False


def screen(views: np.ndarray, cameras: int) -> tuple[dict, list[Gap]]:
    """Count each forward transition once. A local dropout can span several global gaps."""
    bits = 1 << np.arange(cameras)
    observed = np.unique(views)
    # A camera pair is supported if any identity ever has simultaneous labels there.
    support = np.array([np.bitwise_or.reduce(observed[(observed & b) != 0]) for b in bits])
    complete: list[Gap] = []
    disjoint: list[int] = []
    shared: list[int] = []
    local: list[int] = []
    immediate = terminal = stable = 0
    pairs = set()
    for pid, row in enumerate(views):
        positions = np.flatnonzero(row)
        if not len(positions):
            continue
        a, b = positions[:-1], positions[1:]
        changed = (row[a] & row[b]) == 0
        blank = b - a - 1
        immediate += int(((blank == 0) & changed).sum())
        terminal += int(len(row) - 1 - positions[-1] >= 2 * FPS)
        disjoint.extend(blank[changed & (blank > 0)])
        shared.extend(blank[~changed & (blank > 0)])
        for i in np.flatnonzero(changed & (blank >= 2 * FPS) & (b + 5 * FPS <= len(row))):
            start, end = int(a[i]), int(b[i])
            sources, targets = row[start], row[end]
            overlap = np.bitwise_or.reduce(support[(bits & sources) != 0]) & targets
            # Sensitivity to fleeting detections at either endpoint.
            stable_5s = (
                start >= 5 * FPS - 1
                and row[start - 5 * FPS + 1 : start + 1].all()
                and row[end : end + 5 * FPS].all()
            )
            complete.append(Gap(pid, start, end, not bool(overlap), bool(stable_5s)))
            pairs.add((sources, targets))
            stable += int(
                start >= FPS - 1
                and row[start - FPS + 1 : start + 1].all()
                and row[end : end + FPS].all()
            )

        # Number of globally labelled frames in each bounded, camera-local gap.
        total = np.r_[0, np.cumsum(row != 0)]
        for bit in bits:
            where = np.flatnonzero(row & bit)
            left, right = where[:-1] + 1, where[1:]
            take = right - left >= 2 * FPS
            n = total[right[take]] - total[left[take]]
            local.extend(np.where(n == 0, 0, np.where(n == (right - left)[take], 2, 1)))

    def bins(lengths: list[int]) -> dict:
        counts = np.histogram(lengths, bins=[1, 2 * FPS, 5 * FPS, 10 * FPS, np.inf])[0]
        return dict(
            zip(("under_2s", "2_to_5s", "5_to_10s", "10s_plus"), counts.tolist(), strict=True)
        )

    return dict(
        single_camera_gaps_2s=dict(
            total=len(local), none=local.count(0), partial=local.count(1), continuous=local.count(2)
        ),
        immediate_disjoint=immediate,
        shared_return=bins(shared),
        disjoint_return=bins(disjoint),
        censored_tails_2s=terminal,
        complete_disjoint_2s=len(complete),
        identities=len({g.person for g in complete}),
        endpoint_set_pairs=len(pairs),
        never_covisible=sum(g.never_covisible for g in complete),
        stable_1s_both_sides=stable,
        stable_5s_both_sides=sum(g.stable_5s for g in complete),
    ), complete

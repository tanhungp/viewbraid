"""Fetch CHIRLA V2 files from author inventory and official Open Model Zoo IR weights.
All files are pinned. Existing inputs verified every time. Only --download enables retrieval."""

import argparse
import hashlib
import json
import os
import re
import subprocess as sp
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

R = Path(os.environ.get("MTMC_CACHE", "raw"))
ROOT = Path(__file__).resolve().parent
SOURCE = "https://raw.githubusercontent.com/bdager/CHIRLA/ae4534fed8ac28cd7068d66f10e53aa4c672e8e5/data/CHIRLA_urls.txt"
BASE = "https://storage.openvinotoolkit.org/repositories/open_model_zoo/2023.0/models_bin/1/"
MODELS = {
    "pr": "person-reidentification-retail-0286",
    "pd": "person-detection-retail-0013",
}


def check(p, info):
    if not p.exists() or info["bytes"] != p.stat().st_size:
        return False
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == info["sha256"]


def download(k, u, m, online):
    p = R / k
    if check(p, m[k]):
        return True
    if not online:
        raise FileNotFoundError("Missing or unverified " + k)
    if urlsplit(u).scheme != "https" or urlsplit(u).hostname not in {
        "raw.githubusercontent.com",
        "storage.openvinotoolkit.org",
        "download.scidb.cn",
    }:
        raise ValueError(k)
    tmp = R / (k + "." + str(os.getpid()) + ".part")
    for wait in [0, 12, 25, 35, 55, 75, 120]:
        if wait:
            time.sleep(wait)
        if check(p, m[k]):
            tmp.unlink(missing_ok=True)
            return True
        if tmp.exists() and tmp.stat().st_size >= m[k]["bytes"]:
            tmp.unlink()
        if tmp.exists() and tmp.stat().st_size < 512:
            tmp.unlink()
        n = tmp.stat().st_size if tmp.exists() else 0
        r = sp.run(
            [
                "curl",
                "--silent",
                "--show-error",
                "-fL",
                "--proto",
                "=https",
                "--connect-timeout",
                "30",
                "--max-time",
                "550",
                "--speed-limit",
                "300",
                "--speed-time",
                "80",
                "--output",
                str(tmp),
                "-w",
                "%{http_code}",
                *(["-C", "-"] if n else []),
                u,
            ],
            stdout=sp.PIPE,
        )
        if check(tmp, m[k]):
            tmp.replace(p)
            print("ok", k, flush=True)
            return True
        if r.returncode == 33:
            tmp.unlink(missing_ok=True)
        print(
            "retry",
            k,
            r.returncode,
            r.stdout,
            tmp.stat().st_size if tmp.exists() else 0,
            flush=True,
        )
    raise RuntimeError(k)


def manifest(study: bool = False) -> dict[str, dict]:
    """The baseline remains independently reproducible without the new sessions."""
    folder = ROOT / "manifests"
    items = json.loads((folder / "baseline.json").read_text())
    if study:
        extra = json.loads((folder / "study.json").read_text())
        if items.keys() & extra.keys():
            raise ValueError("A study entry would replace a frozen input")
        items.update(extra)
    return items


def selected_videos(m: dict, videos: list[str] | None) -> dict:
    """Restrict large video downloads while keeping every label and model file."""
    if videos is None:
        return m
    available = {k[:3] for k in m if k.endswith(".avi")}
    if not videos or not set(videos) <= available:
        raise ValueError(f"Choose video recordings from {sorted(available)}")
    return {k: v for k, v in m.items() if not k.endswith(".avi") or k[:3] in videos}


def fetch(which, online=False, workers=2, *, videos=None):
    R.mkdir(parents=True, mode=0o700, exist_ok=True)
    if videos is not None and which != "study":
        raise ValueError("A video subset requires --which study")
    m = selected_videos(manifest(study=which == "study"), videos)
    download("CHIRLA_urls.txt", SOURCE, m, online)
    urls = {}
    for u in (R / "CHIRLA_urls.txt").read_text().splitlines():
        t = re.search(r"/(?:annotations|videos)/seq_(...)/camera_(.)_.*?\.(avi|json)&", u)
        if t:
            urls[f"{t[1]}_{t[2]}.{t[3]}"] = u
    for k, model in MODELS.items():
        for ext in ["xml", "bin"]:
            urls[k + "." + ext] = BASE + f"{model}/FP32/{model}.{ext}"
    files = [
        k
        for k in m
        if k != "CHIRLA_urls.txt"
        and (
            which in ("all", "study")
            or (
                which == "example"
                and (k.startswith(("pd.", "pr.")) or k[:5] in {"025_3", "025_4", "025_6", "025_7"})
            )
            or (which == "video" and k.endswith("avi"))
            or (which == "small" and not k.endswith("avi"))
        )
    ]

    def order(k):
        if k.startswith(("pr", "pd")):
            return (-2, k)
        if k.endswith("json"):
            return (-1, k)
        if which == "study":
            return (0, k)
        return (
            ["020", "025", "026", "004", "024"].index(k[:3]) + (4 if k[4] in "125" else 0),
            "3467125".index(k[4]),
        )

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(lambda k: download(k, urls[k], m, online), sorted(files, key=order)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--which", choices=["all", "small", "video", "study"], default="all")
    ap.add_argument("--workers", default=2, type=int)
    a = ap.parse_args()
    fetch(a.which, a.download, a.workers)

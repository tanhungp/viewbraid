"""Build a private, browser-only developer kit from code and a fresh generated depot."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
WEB = """analysis app archive benchmark clock compare connections data drawing editor evidence
filters fixtures graph layout library media plan playback reference review rooms search ui workspace""".split()
FILES = [
    "LICENSE",
    "NOTICE",
    "THIRD_PARTY.md",
    "assets/brand/mark-light.svg",
    "studio/.prettierrc",
    "studio/package-lock.json",
    "studio/tsconfig.json",
    "studio/tsconfig.spec.json",
    "studio/example.mjs",
    "studio/offline.mjs",
    "studio/viewer.mjs",
    "studio/spec/access.ts",
    "studio/spec/contracts.test.js",
    "studio/spec/format.test.js",
    "studio/spec/portable.spec.ts",
    "studio/spec/viewer.spec.ts",
    "studio/web/index.html",
    "studio/web/style.css",
    *(f"studio/web/{name}.ts" for name in WEB),
]
# Nothing is collected by walking a workspace, cache, data folder or git history.
SOURCES = {
    **{name: name for name in FILES},
    "studio/playwright.config.ts": "studio/standalone.config.ts",
    "README.md": "studio/README.md",
    "DEVELOPMENT.md": "studio/DEVELOPMENT.md",
    "FORMAT.md": "studio/FORMAT.md",
    "RELEASE.md": "studio/RELEASE.md",
}

SENSITIVE = re.compile(
    rb"/(?:Users|home|var/folders)/|[A-Za-z]:\\Users\\|"
    rb"-----BEGIN [A-Z ]*PRIVATE KEY-----|(?:ghp_|github_pat_|sk-proj-)[a-zA-Z0-9_]{20,}|"
    rb"(?:https?|rtsp)://[^\s/]+:[^\s/]+@|<script id=\"private-replay\""
)


def source(name: str) -> bytes:
    path = ROOT / name
    if path.resolve() != path or not path.is_file() or path.stat().st_size > 1_000_000:
        raise ValueError(f"Expected a small regular source file: {name}")
    return path.read_bytes()


def sources() -> dict[str, bytes]:
    parts = {key: source(name) for key, name in SOURCES.items()}
    package = json.loads(source("studio/package.json"))
    scripts = package["scripts"]
    package["scripts"] = {
        key: scripts[key]
        for key in ("build", "check", "format", "viewer", "example", "test", "e2e")
    }
    if not package["private"] or package.get("dependencies"):
        raise ValueError("Reassess package rights before adding runtime dependencies")
    parts["studio/package.json"] = (json.dumps(package, indent=2) + "\n").encode()
    return parts


def check_shell(html: bytes, demo: bool) -> None:
    marker = b'<script id="depot" type="application/json">'
    if (
        b"connect-src 'none'" not in html
        or b"media-src blob:;" not in html
        or html.count(marker) != int(demo)
        or html.count(b'<script id="') != int(demo)
        or b'<script src="' in html
    ):
        raise ValueError("Expected a local-only viewer")
    if not demo:
        return
    doc = json.loads(html.split(marker, 1)[1].split(b"</script>", 1)[0])
    archive = doc["archive"]
    if (
        set(doc) != {"archive", "media", "queries", "measurements", "scenes", "search"}
        or archive["source"] != "synthetic"
        or archive["recording"] != "depot"
        or len(archive["segments"]) != 6
        or set(doc["media"]) != {s["path"] for s in archive["segments"]}
        or set(doc["scenes"]) != {"1", "2", "3", "4"}
        or len(doc["measurements"]["samples"]) != 91
        or len(doc["queries"]) != 72
        or any(
            q["recording"] != "depot" or q["policy"] != "synthetic" or len(q["ticks"]) != 24
            for q in (doc["search"], *doc["queries"].values())
        )
    ):
        raise ValueError("Unexpected depot contents")


def write_zip(output: Path, parts: dict[str, bytes]) -> None:
    for name, data in parts.items():
        if SENSITIVE.search(data):
            raise ValueError(f"Review possible private material in {name}")
    digest = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in sorted(parts.items())
    )
    with ZipFile(output, "x") as archive:
        for name, data in sorted({**parts, "SHA256SUMS": digest.encode()}.items()):
            entry = ZipInfo("ViewBraid-Studio/" + name)
            entry.external_attr = 0o100600 << 16
            archive.writestr(entry, data, compress_type=ZIP_DEFLATED)
    with ZipFile(output) as check:
        if check.testzip() is not None:
            raise ValueError("Kit failed CRC verification")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / ".local/ViewBraid-Studio-kit.zip")
    output = parser.parse_args().out.absolute()
    if output.exists() or output.suffix != ".zip":
        parser.error("Choose a new .zip path")
    os.umask(0o077)
    output.parent.mkdir(parents=True, exist_ok=True)
    parts = sources()
    with tempfile.TemporaryDirectory(prefix="studio-kit-") as temp:
        for script, name in (
            ("viewer", "ViewBraid-Viewer.html"),
            ("portable", "ViewBraid-Studio.html"),
        ):
            path = Path(temp) / name
            subprocess.run(["node", f"{script}.mjs", path], cwd=ROOT / "studio", check=True)
            html = path.read_bytes()
            check_shell(html, demo=script == "portable")
            parts[name] = html
        write_zip(output, parts)
    print(f"Verified {len(parts)} files and checksums at {output}")


if __name__ == "__main__":
    main()

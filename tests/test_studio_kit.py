"""Private release boundaries, independent of a browser or media generation."""

import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from studio.kit import ROOT, check_shell, sources, write_zip


def test_kit_includes_all_ui_modules_but_no_private_inputs():
    files = sources()
    assert {str(f.relative_to(ROOT)) for f in (ROOT / "studio/web").glob("*.ts")} == {
        key for key in files if key.startswith("studio/web/") and key.endswith(".ts")
    }
    for name in ("LICENSE", "NOTICE", "THIRD_PARTY.md"):
        assert files[name] == (ROOT / name).read_bytes()
    assert all(
        Path(key).suffix in {".html", ".ts", ".js", ".css", ".mjs", ".svg", ".md", ".json"}
        or key in {"studio/.prettierrc", "LICENSE", "NOTICE"}
        for key in files
    )
    assert {k for k in files if k.endswith(".json")} == {
        "studio/package.json",
        "studio/package-lock.json",
        "studio/tsconfig.json",
        "studio/tsconfig.spec.json",
    }
    assert "studio/replay.mjs" not in files
    assert "studio/spec/replay.spec.ts" not in files
    assert b"webServer" not in files["studio/playwright.config.ts"]
    package = json.loads(files["studio/package.json"])
    assert package["private"] is True
    assert "portable" not in package["scripts"]
    packages = json.loads(files["studio/package-lock.json"])["packages"]
    root = packages.pop("")
    assert package["license"] == root["license"] == "Apache-2.0"
    assert package["devDependencies"] == root["devDependencies"]
    for dep in packages.values():
        assert dep["dev"]
        assert dep["resolved"].startswith("https://registry.npmjs.org/")
        assert dep["integrity"].startswith("sha512-")
        assert dep["license"] in {"MIT", "Apache-2.0", "MPL-2.0"}


def test_release_checksum_and_no_overwrite(tmp_path):
    path = tmp_path / "kit.zip"
    files = sources()
    write_zip(path, files)
    with ZipFile(path) as archive:
        sums = archive.read("ViewBraid-Studio/SHA256SUMS").decode().splitlines()
        assert len(sums) == len(files)
        for line in sums:
            digest, name = line.split("  ", 1)
            assert digest == hashlib.sha256(archive.read("ViewBraid-Studio/" + name)).hexdigest()
    with pytest.raises(FileExistsError):
        write_zip(path, files)


def test_refuse_adjacent_file_replays_or_unexpected_data():
    sample = b"connect-src 'none'; media-src blob:;"
    check_shell(sample, False)
    for data in [
        sample.replace(b"blob:", b"blob: file:"),
        sample + b'<script id="private-replay"></script>',
        sample + b'<script id="depot" type="application/json">{}</script>',
        sample + b'<script src="other.js"></script>',
    ]:
        with pytest.raises(ValueError):
            check_shell(data, False)


@pytest.mark.parametrize(
    "text",
    [b"/Users/" + b"example", b"-----BEGIN PRIVATE KEY-----", b'<script id="private-replay"'],
)
def test_private_material_fails_before_any_zip_is_created(tmp_path, text):
    output = tmp_path / "kit.zip"
    with pytest.raises(ValueError, match="private material"):
        write_zip(output, {"test.txt": text})
    assert not output.exists()

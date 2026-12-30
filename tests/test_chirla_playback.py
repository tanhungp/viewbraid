"""Offline contract tests. These bytes exercise the local resolver without research media."""

import hashlib
import sys
from pathlib import Path

import pytest

from studio import chirla


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(chirla, "ROOT", tmp_path)
    base = tmp_path / "cache"
    monkeypatch.setattr(chirla, "R", base)
    monkeypatch.setattr(chirla, "_check_tools", lambda: None)
    pins = {}
    for rec in ["025", "026"]:
        for n in range(1, 8):
            key = f"{rec}_{n}.avi"
            blob = f"generated fixture {rec} {n}".encode()
            pins[key] = {"bytes": len(blob), "sha256": hashlib.sha256(blob).hexdigest()}
            path = (
                base / key if rec == "025" else base / "videos/seq_026" / f"camera_{n}_example.avi"
            )
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(blob)
    monkeypatch.setattr(chirla, "manifest", lambda *, study: pins)
    return base


def test_check_both_cache_layouts_without_export(cache, capsys):
    chirla.playback("both", None)
    out = capsys.readouterr().out
    for rec in ["025", "026"]:
        assert f"{rec} · 7 AVIs verified" in out
    assert not Path(".local").exists()


@pytest.mark.parametrize("problem", ["missing", "ambiguous", "truncated", "bad_digest"])
def test_check_all_selected_inputs_before_any_conversion(cache, problem):
    src = cache / "videos/seq_026/camera_7_example.avi"
    if problem == "missing":
        src.unlink()
    elif problem == "ambiguous":
        src.with_name("camera_7_duplicate.avi").write_bytes(src.read_bytes())
    elif problem == "truncated":
        src.write_bytes(b"partial")
    else:
        src.write_bytes(b"X" * src.stat().st_size)
    with pytest.raises(ValueError, match="026_7.avi"):
        chirla.playback("both", Path(".local/replay"))
    assert not Path(".local").exists()
    chirla.playback("025", None)


@pytest.mark.parametrize("choice", ["025", "026", "both"])
def test_cli_video_only_and_independent_sessions(cache, choice, monkeypatch):
    calls = []
    viewer = []
    out = Path(".local") / f"chirla-{choice}"

    def convert(folder, recording, cameras, start, duration, filters, whole, result, *, verified):
        assert whole and start == 0 and duration == chirla.SESSIONS[recording]
        assert filters == "setpts=PTS-STARTPTS"
        assert result is None and list(verified) == list(map(str, cameras))
        assert len(verified) == 7 and all(p.is_relative_to(cache) for p in verified.values())
        calls.append((folder, recording))

    monkeypatch.setattr(chirla, "_transcode", convert)
    monkeypatch.setattr(chirla.subprocess, "run", lambda cmd, **kwargs: viewer.append(cmd))
    monkeypatch.setattr(sys, "argv", ["studio.chirla", "--playback", choice])
    monkeypatch.setattr(chirla.os, "umask", lambda n: None)
    chirla.main()
    assert calls == (
        [(out, "025"), (out / "session-026", "026")] if choice == "both" else [(out, choice)]
    )
    assert viewer == [["node", "studio/replay.mjs", str(out)]]


def test_private_output_only_no_replacement_or_symlink_escape(cache):
    local = Path(".local")
    local.mkdir()
    (local / "alias").symlink_to(cache, target_is_directory=True)
    for out in [cache / "out", local, local / "alias" / "output", local / ".." / "elsewhere"]:
        with pytest.raises(ValueError, match="private"):
            chirla.playback("025", out)
    with pytest.raises(ValueError, match="Choose 025"):
        chirla.playback("unknown", None)


@pytest.mark.parametrize(
    "args",
    [
        ["--playback", "025", "--seconds", "2"],
        ["--playback", "026", "--full-025"],
        ["--playback", "both", "--search", "query.json"],
        ["--check", "025", "--out", ".local/check"],
        ["--playback", "000"],
        ["--search", "query.json"],
    ],
)
def test_reject_mixed_modes_and_unsupported_recordings(args, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["studio.chirla", *args])
    monkeypatch.setattr(chirla.os, "umask", lambda n: None)
    with pytest.raises(SystemExit) as error:
        chirla.main()
    assert error.value.code == 2

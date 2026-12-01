"""Lifecycle guarantees for Remotion's per-render props and staged media.

1. A public dir named only after the output stem is shared by every render of
   that output — concurrent renders overwrite each other's staged media, the
   first to finish deletes the other's inputs, and cleanup can erase a
   pre-existing directory that happens to match the name.
2. Staging that runs *before* the try/finally leaves staged user media on disk
   when setup fails after the directory was created but before the render.
3. A shared props file can be overwritten or removed by a sibling render.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from tools.video.video_compose import VideoCompose


def _mp4(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x00\x00\x00\x18ftypmp42")
    return path


def _inputs(tmp_path: Path, source: Path) -> dict:
    return {
        "output_path": str(tmp_path / "renders" / "final.mp4"),
        "composition_data": {
            "renderer_family": "explainer-data",
            "cuts": [
                {"id": "c1", "source": str(source), "in_seconds": 0, "out_seconds": 2}
            ],
        },
    }


@pytest.fixture
def render(monkeypatch):
    """Drive _remotion_render with the Remotion CLI stubbed out.

    Returns (tool, calls) where calls collects each argv the render would run.
    """
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
    tool = VideoCompose()
    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append(list(cmd))

    monkeypatch.setattr(tool, "run_command", fake_run)
    return tool, calls


def _public_dir_arg(argv: list[str]) -> str | None:
    for arg in argv:
        if arg.startswith("--public-dir="):
            return arg.split("=", 1)[1]
    return None


def _staging_dirs(tmp_path: Path) -> list[Path]:
    return list((tmp_path / "renders").glob(".remotion-public-*"))


def test_public_dir_is_unique_per_render(tmp_path, render):
    """Two renders of the same output must not share a staging dir."""
    tool, calls = render
    source = _mp4(tmp_path / "assets" / "clip.mp4")

    tool._remotion_render(_inputs(tmp_path, source))
    tool._remotion_render(_inputs(tmp_path, source))

    dirs = [_public_dir_arg(c) for c in calls]
    assert len(calls) == 2
    assert all(d is not None for d in dirs), "staged media but no --public-dir passed"
    assert dirs[0] != dirs[1], f"concurrent renders would collide on {dirs[0]}"


def test_overlapping_renders_keep_their_own_props(tmp_path, render, monkeypatch):
    tool, _ = render

    def render_title(title):
        return tool.execute({
            "operation": "remotion_render",
            "output_path": str(tmp_path / f"{title}.mp4"),
            "composition_data": {
                "renderer_family": "cinematic-trailer",
                "scenes": [{"kind": "title", "text": title}],
            },
        })

    def fake_run(cmd, **kwargs):
        output = Path(cmd[5])
        props_arg = next(arg for arg in cmd if arg.startswith("--props="))
        props_path = Path(props_arg.removeprefix("--props="))
        if output.stem == "ALPHA":
            # Finish the second render while the first CLI is waiting to read its props.
            second = render_title("BRAVO")
            assert second.success, second.error
        props = json.loads(props_path.read_text(encoding="utf-8"))
        output.write_text(props["scenes"][0]["text"], encoding="utf-8")

    monkeypatch.setattr(tool, "run_command", fake_run)
    first = render_title("ALPHA")

    assert first.success, first.error
    assert {path.name: path.read_text(encoding="utf-8") for path in tmp_path.iterdir()} == {
        "ALPHA.mp4": "ALPHA",
        "BRAVO.mp4": "BRAVO",
    }


def test_staged_media_cleaned_up_after_render(tmp_path, render):
    tool, _ = render
    source = _mp4(tmp_path / "assets" / "clip.mp4")

    tool._remotion_render(_inputs(tmp_path, source))

    assert _staging_dirs(tmp_path) == []
    assert source.is_file(), "cleanup must not touch the original media"


def test_pre_render_failure_still_cleans_staged_media(tmp_path, monkeypatch, render):
    """The regression: failure *after* staging but *before* the render.

    Staging created the directory and copied user media into it; if the guard
    only wraps run_command, that media is left behind.
    """
    tool, calls = render
    source = _mp4(tmp_path / "assets" / "clip.mp4")

    def fail_write(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(json, "dump", fail_write)

    result = tool._remotion_render(_inputs(tmp_path, source))

    assert not result.success
    assert "disk full" in result.error
    assert calls == []
    assert list((tmp_path / "renders").iterdir()) == []


def test_cleanup_leaves_preexisting_dirs_alone(tmp_path, render):
    """A dir matching the old stem-only name is not ours to delete."""
    tool, _ = render
    source = _mp4(tmp_path / "assets" / "clip.mp4")
    squatter = tmp_path / "renders" / ".remotion-public-final"
    squatter.mkdir(parents=True)
    (squatter / "keep.txt").write_text("not ours")

    tool._remotion_render(_inputs(tmp_path, source))

    assert (squatter / "keep.txt").read_text() == "not ours"

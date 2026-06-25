"""Tests for the opt-in TwelveLabs Pegasus footage-analysis backend.

Covers :func:`src.tools.analyze.analyze_footage_pegasus`:

* A no-network unit test that monkeypatches the ``twelvelabs.TwelveLabs``
  client so the request wiring (model name, base64 video context, JSON-schema
  response format) and the response decoding are exercised without hitting the
  API. This is the fast, always-run path and mirrors the monkeypatch strategy
  used in :mod:`tests.test_web_render`.

* A live integration test, skipped unless ``TWELVELABS_API_KEY`` is set, that
  analyzes a short public sample clip end-to-end and asserts the returned
  scenes match the same dict contract :func:`analyze_footage` produces.

The key parity guarantee under test: ``analyze_footage_pegasus`` returns the
exact same scene dict shape as ``analyze_footage`` so the Director can use the
two interchangeably.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest

from src.tools import analyze as analyze_module
from src.tools.analyze import analyze_footage_pegasus

_SCENE_KEYS = {
    "start_time",
    "end_time",
    "description",
    "energy_level",
    "visual_quality",
    "relevance_to_brief",
    "key_quote",
}

# A short, public, Pegasus-compatible sample clip (≥4s) for the live test.
_SAMPLE_VIDEO_URL = (
    "https://test-videos.co.uk/vids/bigbuckbunny/mp4/h264/360/"
    "Big_Buck_Bunny_360_10s_1MB.mp4"
)


class _FakeAnalyzeResponse:
    def __init__(self, data: str) -> None:
        self.data = data
        self.id = "fake-id"
        self.finish_reason = "stop"


class _FakeClient:
    """Records the analyze() kwargs and returns a canned scene payload."""

    last_kwargs: dict | None = None

    def __init__(self, *, api_key: str) -> None:
        assert api_key  # mirror the real client's keyword-only api_key
        self.api_key = api_key

    def analyze(self, **kwargs):
        type(self).last_kwargs = kwargs
        return _FakeAnalyzeResponse(
            '{"scenes": [{"start_time": 0.0, "end_time": 3.5, '
            '"description": "A creature emerges from a hole.", '
            '"energy_level": 2, "visual_quality": 5, '
            '"relevance_to_brief": 4, "key_quote": ""}]}'
        )


def _write_dummy_video() -> str:
    """Write a tiny dummy file with a video extension (bytes never inspected)."""
    fd, name = tempfile.mkstemp(suffix=".mp4")
    os.write(fd, b"\x00\x00\x00\x18ftypmp42dummy")
    os.close(fd)
    return name


def test_analyze_footage_pegasus_wiring_no_network(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pegasus wiring + decode work without touching the network."""
    monkeypatch.setenv("TWELVELABS_API_KEY", "test-key")
    monkeypatch.setattr("twelvelabs.TwelveLabs", _FakeClient)

    video_path = _write_dummy_video()
    try:
        scenes = analyze_footage_pegasus(video_path, brief="energetic product ad")
    finally:
        Path(video_path).unlink(missing_ok=True)

    # Return shape matches analyze_footage exactly.
    assert isinstance(scenes, list) and len(scenes) == 1
    assert set(scenes[0].keys()) == _SCENE_KEYS
    assert scenes[0]["description"] == "A creature emerges from a hole."

    # Request was wired correctly: Pegasus model, base64 video context, and a
    # json_schema response format.
    kwargs = _FakeClient.last_kwargs
    assert kwargs is not None
    assert kwargs["model_name"] == analyze_module._PEGASUS_MODEL
    # Raw base64 (no data: URI prefix) — that is what Pegasus accepts.
    import base64

    assert base64.b64decode(kwargs["video"].base_64_string)  # decodes cleanly
    assert kwargs["response_format"].type == "json_schema"
    assert "scenes" in kwargs["response_format"].json_schema["properties"]


def test_analyze_footage_pegasus_requires_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A clear error is raised when TWELVELABS_API_KEY is unset."""
    monkeypatch.delenv("TWELVELABS_API_KEY", raising=False)
    video_path = _write_dummy_video()
    try:
        with pytest.raises(RuntimeError, match="TWELVELABS_API_KEY"):
            analyze_footage_pegasus(video_path, brief="x")
    finally:
        Path(video_path).unlink(missing_ok=True)


@pytest.mark.skipif(
    not os.environ.get("TWELVELABS_API_KEY"),
    reason="TWELVELABS_API_KEY not set; skipping live Pegasus integration test",
)
def test_analyze_footage_pegasus_live(tmp_path: Path) -> None:
    """End-to-end: analyze a short public clip and validate the scene contract."""
    import urllib.request

    video_path = tmp_path / "sample.mp4"
    req = urllib.request.Request(
        _SAMPLE_VIDEO_URL, headers={"User-Agent": "agentic-video-editor-tests"}
    )
    with urllib.request.urlopen(req) as resp:
        video_path.write_bytes(resp.read())

    scenes = analyze_footage_pegasus(
        str(video_path), brief="A calm nature clip for a relaxing ad."
    )

    assert isinstance(scenes, list) and scenes
    for scene in scenes:
        assert set(scene.keys()) == _SCENE_KEYS
        assert 1 <= scene["energy_level"] <= 5
        assert 1 <= scene["visual_quality"] <= 5
        assert 1 <= scene["relevance_to_brief"] <= 5
        assert scene["end_time"] >= scene["start_time"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

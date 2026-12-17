"""Shared pytest fixtures and plugin loader for Hermes Gemini Studio tests.

Loads ``hermes_gemini_studio`` from the repository root using
``importlib.util.spec_from_file_location(..., submodule_search_locations=[...])``
matching Hermes's ``plugin_host_child.py`` / ``plugins_loader.py`` behavior.
"""

from __future__ import annotations

import base64
import importlib
import importlib.util
import sys
from pathlib import Path
from typing import Any

import hermes_yaml as yaml
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
PACKAGE_NAME = "hermes_gemini_studio"


def _load_plugin_package():
    if PACKAGE_NAME in sys.modules:
        return sys.modules[PACKAGE_NAME]
    spec = importlib.util.spec_from_file_location(
        PACKAGE_NAME,
        REPO_ROOT / "__init__.py",
        submodule_search_locations=[str(REPO_ROOT)],
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    module.__package__ = PACKAGE_NAME
    module.__path__ = [str(REPO_ROOT)]
    sys.modules[PACKAGE_NAME] = module
    spec.loader.exec_module(module)
    return module


studio_plugin = _load_plugin_package()
studio_client = importlib.import_module(f"{PACKAGE_NAME}._client")
studio_media = importlib.import_module(f"{PACKAGE_NAME}._media")
studio_image = importlib.import_module(f"{PACKAGE_NAME}.image_provider")
studio_video = importlib.import_module(f"{PACKAGE_NAME}.video_provider")
studio_music = importlib.import_module(f"{PACKAGE_NAME}.music_tool")

# 1x1 transparent PNG
PNG_HEX = (
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c4"
    "890000000d49444154789c6300010000000500010d0a2db40000000049454e44"
    "ae426082"
)
# Distinct 1x1 white JPEG
JPG_HEX = (
    "ffd8ffe000104a46494600010100000100010000ffdb00430003020203020203"
    "03030304030304050805050404050a070706080c0a0c0c0b0a0b0b0d0e12100d"
    "0e110e0b0b1016101113141515150c0f171816141812141514ffc0000b080001"
    "000101011100ffc40014000100000000000000000000000000000009ffc40014"
    "100100000000000000000000000000000000ffda0008010100003f00d2cf20ffd9"
)


def png_bytes() -> bytes:
    return bytes.fromhex(PNG_HEX)


def jpg_bytes() -> bytes:
    return bytes.fromhex(JPG_HEX)


def b64_png() -> str:
    return base64.b64encode(png_bytes()).decode("ascii")


def b64_jpg() -> str:
    return base64.b64encode(jpg_bytes()).decode("ascii")


def mp4_bytes() -> bytes:
    return b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isommp42"


def b64_mp4() -> str:
    return base64.b64encode(mp4_bytes()).decode("ascii")


def wav_bytes() -> bytes:
    return b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00data\x04\x00\x00\x00\x00\x00\x00\x00"


def b64_wav() -> str:
    return base64.b64encode(wav_bytes()).decode("ascii")


def mp3_bytes() -> bytes:
    return b"ID3\x04\x00\x00\x00\x00\x00\x00\xff\xfb\x90\x64\x00\x00\x00\x00"


def b64_mp3() -> str:
    return base64.b64encode(mp3_bytes()).decode("ascii")


def write_config(hermes_home: Path, cfg: dict[str, Any]) -> None:
    (hermes_home / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")


def steps_body(
    *,
    b64: str | None = None,
    mime_type: str = "image/png",
    media_type: str = "image",
    text: str | None = None,
    thought_text: str | None = None,
    thought_b64: str | None = None,
    extra_media: list[tuple[str, str, str]] | None = None,
    status: str = "completed",
    error: dict[str, Any] | str | None = None,
) -> dict[str, Any]:
    steps: list[dict[str, Any]] = []
    if thought_text or thought_b64:
        thought_content: list[dict[str, Any]] = []
        if thought_text:
            thought_content.append({"type": "thought", "text": thought_text})
        if thought_b64:
            thought_content.append({"type": "image", "mime_type": "image/png", "data": thought_b64})
        steps.append({"type": "thought", "content": thought_content})

    model_content: list[dict[str, Any]] = []
    if text is not None:
        model_content.append({"type": "text", "text": text})
    if b64 is not None:
        model_content.append({"type": media_type, "mime_type": mime_type, "data": b64})
    for mtype, m_b64, m_mime in extra_media or []:
        model_content.append({"type": mtype, "mime_type": m_mime, "data": m_b64})
    if model_content:
        steps.append({"type": "model_output", "content": model_content})

    body: dict[str, Any] = {"id": "int_test_1", "status": status, "steps": steps}
    if error is not None:
        body["error"] = error
    return body


@pytest.fixture(autouse=True)
def _tmp_hermes_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    for env in (
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "GEMINI_BASE_URL",
        "GEMINI_IMAGE_MODEL",
        "GEMINI_VIDEO_MODEL",
        "GEMINI_MUSIC_MODEL",
    ):
        monkeypatch.delenv(env, raising=False)
    yield tmp_path


@pytest.fixture
def provider(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    return studio_plugin.GeminiImageGenProvider()


@pytest.fixture
def video_provider(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    return studio_plugin.GeminiVideoGenProvider()

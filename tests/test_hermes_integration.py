"""Real Hermes runtime integration tests for Hermes Gemini Studio.

Exercises Hermes's actual ``video_generate`` and ``image_generate`` tool layers
(dynamic schema building, ``check_media_request`` enforcement, and provider
dispatch) against the real ``GeminiImageGenProvider``, ``GeminiVideoGenProvider``,
and ``gemini_music_generate`` tool registrations.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest
from conftest import (
    b64_mp4,
    b64_png,
    mp4_bytes,
    png_bytes,
    steps_body,
    studio_client,
    studio_music,
    studio_plugin,
    write_config,
)


class TestHermesToolLayerIntegration:
    def test_video_generate_dynamic_schema_and_dispatch(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        from tools import video_generation_tool as vgt

        monkeypatch.setenv("GEMINI_API_KEY", "int-test-key")
        write_config(
            tmp_path,
            {
                "video_gen": {"provider": "gemini"},
                "plugins": {"gemini-studio": {"video_resolution": "1080p"}},
            },
        )
        vid_provider = studio_plugin.GeminiVideoGenProvider()
        caps = vid_provider.capabilities()
        assert caps["video_input"]["operation"] == "edit"
        model_entry = vid_provider.list_models()[0]
        assert model_entry["supports_end_image"] is True
        assert model_entry["max_reference_images"] == 6
        assert model_entry["max_reference_videos"] == 3
        assert model_entry["audio_always_on"] is True
        assert model_entry["resolutions"] == ["360p", "720p", "1080p", "4k"]
        assert model_entry["aspect_ratios"] == ["16:9", "9:16"]

        with patch.object(vgt, "_resolve_active_provider", return_value=vid_provider):
            schema = vgt._build_dynamic_video_schema()
            props = schema["parameters"]["properties"]
            assert props["aspect_ratio"]["enum"] == ["16:9", "9:16"]
            assert props["resolution"]["enum"] == ["360p", "720p", "1080p", "4k"]
            assert props["resolution"]["default"] == "1080p"
            assert props["duration"]["minimum"] == 3
            assert props["duration"]["maximum"] == 15
            assert "end_image_url" in props
            assert props["reference_image_urls"]["maxItems"] == 6
            assert props["reference_video_urls"]["maxItems"] == 3
            assert "video_url" in props
            assert "source_request_id" in props
            assert "audio" not in props
            assert "native stereo audio is generated with every video" in schema["description"]

            # Hermes tool layer rejects aspect_ratio on video_url edits (never silently dropped)
            clip = tmp_path / "clip.mp4"
            clip.write_bytes(mp4_bytes())
            bad_edit = json.loads(
                vgt._handle_video_generate(
                    {"prompt": "Make it noir", "video_url": str(clip), "aspect_ratio": "9:16"}
                )
            )
            assert "error" in bad_edit
            assert "aspect_ratio not supported with video_url" in bad_edit["error"]

            # Valid video_url edit dispatches end-to-end through _handle_video_generate -> GeminiVideoGenProvider
            body = steps_body(b64=b64_mp4(), media_type="video", mime_type="video/mp4")
            with patch.object(studio_client, "post_interaction", return_value=(body, None)) as mock_post:
                ok_edit = json.loads(
                    vgt._handle_video_generate(
                        {"prompt": "Make it noir", "video_url": str(clip), "duration": 7, "resolution": "720p"}
                    )
                )
            assert ok_edit["success"] is True
            assert Path(ok_edit["video"]).read_bytes() == mp4_bytes()
            assert mock_post.call_args.args[0]["response_format"] == {
                "type": "video",
                "resolution": "720p",
                "duration": "7s",
            }

    def test_image_generate_dynamic_schema_integration(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        from tools import image_generation_tool as igt

        monkeypatch.setenv("GEMINI_API_KEY", "int-test-key")
        write_config(tmp_path, {"image_gen": {"provider": "gemini"}})
        img_provider = studio_plugin.GeminiImageGenProvider()

        with patch.object(igt, "_get_plugin_provider", return_value=img_provider):
            schema = igt._build_dynamic_image_schema()
            props = schema["parameters"]["properties"]
            assert "image_url" in props
            assert "reference_image_urls" in props
            assert "resolution" in props
            assert "thinking" in props

            body = steps_body(b64=b64_png(), media_type="image", mime_type="image/png")
            with patch.object(studio_client, "post_interaction", return_value=(body, None)):
                res = img_provider.generate("A pixel banana", aspect_ratio="square")
            assert res["success"] is True
            assert Path(res["image"]).read_bytes() == png_bytes()

    def test_music_tool_schema_contract_and_check_fn(self, monkeypatch: pytest.MonkeyPatch):
        schema = studio_music.MUSIC_TOOL_SCHEMA
        assert schema["name"] == "gemini_music_generate"
        params = schema["parameters"]
        assert params["type"] == "object"
        assert params["required"] == ["prompt"]
        for key in ("prompt", "model", "output_format", "audio_url", "image_urls", "previous_interaction_id"):
            assert key in params["properties"]

        assert studio_music.TOOLSET_NAME == "music_generation"
        assert studio_music.TOOLSET_NAME.replace("_", " ").title() == "Music Generation"
        assert studio_music.is_music_available() is False
        monkeypatch.setenv("GEMINI_API_KEY", "music-int-key")
        assert studio_music.is_music_available() is True

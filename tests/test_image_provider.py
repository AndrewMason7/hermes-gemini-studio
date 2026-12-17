"""Tests for GeminiImageGenProvider and plugin registration in Hermes Gemini Studio."""

from __future__ import annotations

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

try:
    from hypothesis import given
    from hypothesis import strategies as st
except ImportError:  # pragma: no cover - optional dev dependency
    given = None  # type: ignore[assignment]
    st = None  # type: ignore[assignment]

from conftest import (
    b64_jpg,
    b64_png,
    jpg_bytes,
    png_bytes,
    steps_body,
    studio_client,
    studio_image,
    studio_media,
    studio_plugin,
    write_config,
)


class TestMetadata:
    def test_identity_and_default_model(self, provider):
        assert provider.name == "gemini"
        assert provider.display_name == "Google Gemini (Nano Banana)"
        assert provider.default_model() == "gemini-nano-banana-2.1"

    def test_catalog_contains_nb3_and_no_deprecated_models(self, provider):
        models = provider.list_models()
        ids = {entry["id"] for entry in models}
        assert "gemini-nano-banana-3" in ids
        assert "gemini-nano-banana-2.1" in ids
        assert "gemini-3-pro-image" in ids
        assert "gemini-3.1-flash-image" in ids
        assert "gemini-3.1-flash-lite-image" in ids
        for model_id in ids:
            assert not model_id.startswith(("gemini-2.5-", "gemini-2.0-", "gemini-1.5-", "imagen-", "veo-"))
        for entry in models:
            assert entry["display"]
            assert entry["speed"]
            assert entry["strengths"]
            assert entry["price"]

    def test_setup_schema_and_capabilities(self, provider, monkeypatch: pytest.MonkeyPatch):
        schema = provider.get_setup_schema()
        env_var = schema["env_vars"][0]
        assert env_var["key"] == "GEMINI_API_KEY"
        assert "GOOGLE_API_KEY" in env_var["aliases"]

        caps = provider.capabilities()
        assert caps["max_reference_images"] == 14
        assert caps["max_source_images"] == 14
        assert caps["creative_controls"] == ["resolution", "thinking"]

        monkeypatch.setenv("GEMINI_IMAGE_MODEL", "gemini-3.1-flash-lite-image")
        lite_caps = provider.capabilities()
        assert lite_caps["max_reference_images"] == 4
        assert lite_caps["creative_controls"] == ["thinking"]

        # Custom/future Gemini models advertise both controls consistently with resolvers
        monkeypatch.setenv("GEMINI_IMAGE_MODEL", "gemini-nano-banana-4-preview")
        future_caps = provider.capabilities()
        assert future_caps["creative_controls"] == ["resolution", "thinking"]


class TestAvailabilityAndModelResolution:
    def test_availability(self, monkeypatch: pytest.MonkeyPatch):
        assert studio_plugin.GeminiImageGenProvider().is_available() is False
        monkeypatch.setenv("GOOGLE_API_KEY", "g-key")
        assert studio_plugin.GeminiImageGenProvider().is_available() is True

    def test_model_resolution_plugin_config_legacy_fallback_and_isolation(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        # Cross-provider top-level image_gen.model is ignored
        write_config(tmp_path, {"image_gen": {"provider": "gemini", "model": "gpt-image-2-medium"}})
        assert studio_image.resolve_image_model()[0] == studio_image.DEFAULT_MODEL

        # New plugins.gemini-studio.image_model takes precedence over legacy image_gen.gemini.model
        write_config(
            tmp_path,
            {
                "plugins": {"gemini-studio": {"image_model": "gemini-nano-banana-3"}},
                "image_gen": {"provider": "gemini", "gemini": {"model": "gemini-3-pro-image"}},
            },
        )
        assert studio_image.resolve_image_model()[0] == "gemini-nano-banana-3"

        # Backwards-compatible plugins.gemini-studio.model fallback
        write_config(tmp_path, {"plugins": {"gemini-studio": {"model": "gemini-3.1-flash-image"}}})
        assert studio_image.resolve_image_model()[0] == "gemini-3.1-flash-image"

        # Backwards-compatible image_gen.gemini.model fallback
        write_config(tmp_path, {"image_gen": {"provider": "gemini", "gemini": {"model": "gemini-nano-banana-3"}}})
        assert studio_image.resolve_image_model()[0] == "gemini-nano-banana-3"

        # Passthrough for custom/future Gemini models via env var
        write_config(tmp_path, {"image_gen": {"provider": "gemini"}})
        monkeypatch.setenv("GEMINI_IMAGE_MODEL", "gemini-future-preview")
        model_id, meta = studio_image.resolve_image_model()
        assert model_id == "gemini-future-preview"
        assert meta["api_model"] == "gemini-future-preview"

        # Caller-supplied explicit gemini-* model passes through, while foreign provider models are ignored
        monkeypatch.delenv("GEMINI_IMAGE_MODEL", raising=False)
        caller_id, caller_meta = studio_image.resolve_image_model("gemini-nano-banana-4-preview")
        assert caller_id == "gemini-nano-banana-4-preview"
        assert caller_meta["api_model"] == "gemini-nano-banana-4-preview"
        assert studio_image.resolve_image_model("gpt-image-2")[0] == studio_image.DEFAULT_MODEL

    def test_model_env_honors_secret_scope_isolation(self, monkeypatch: pytest.MonkeyPatch):
        from agent.secret_scope import (
            reset_secret_scope,
            set_multiplex_active,
            set_secret_scope,
        )

        monkeypatch.setenv("GEMINI_IMAGE_MODEL", "gemini-3-pro-image")
        set_multiplex_active(True)
        try:
            tok = set_secret_scope({"GEMINI_IMAGE_MODEL": "gemini-nano-banana-3"})
            try:
                assert studio_image.resolve_image_model()[0] == "gemini-nano-banana-3"
            finally:
                reset_secret_scope(tok)

            tok = set_secret_scope({})
            try:
                assert studio_image.resolve_image_model()[0] == studio_image.DEFAULT_MODEL
            finally:
                reset_secret_scope(tok)
        finally:
            set_multiplex_active(False)


class TestGenerationContracts:
    def test_steps_schema_picks_last_model_output_and_ignores_thoughts(self, provider):
        body = steps_body(
            thought_text="Internal scratchpad",
            thought_b64=b64_png(),
            b64=b64_png(),
            extra_media=[("image", b64_jpg(), "image/jpeg")],
            text="Final caption.",
        )
        with patch.object(studio_client, "post_interaction", return_value=(body, None)) as mock_post:
            res = provider.generate("A neon nano banana", aspect_ratio="portrait", resolution="2K", thinking="high")

        assert res["success"] is True
        assert res["interaction_id"] == "int_test_1"
        assert res["gemini_aspect_ratio"] == "9:16"
        assert res["image_size"] == "2K"
        assert res["thinking_level"] == "high"
        assert res["text"] == "Final caption."
        saved = Path(res["image"])
        assert saved.suffix == ".jpg"
        assert saved.read_bytes() == jpg_bytes()

        kwargs = mock_post.call_args.kwargs
        payload = mock_post.call_args.args[0]
        assert kwargs["api_key"] == "test-gemini-key"
        assert kwargs["use_beta"] is False
        assert kwargs["timeout"] == (20, 120)
        assert "max_output_tokens" not in payload.get("generation_config", {})

    def test_nb3_8k_opts_into_v1beta_and_300s_timeout_via_plugin_config(self, provider, tmp_path: Path):
        write_config(
            tmp_path,
            {
                "plugins": {
                    "gemini-studio": {
                        "image_model": "gemini-nano-banana-3",
                        "image_size": "8K",
                        "thinking_level": "low",
                        "store": False,
                    }
                }
            },
        )
        with patch.object(studio_client, "post_interaction", return_value=(steps_body(b64=b64_png()), None)) as mock_post:
            res = provider.generate("Ultra-detailed blueprint", thinking="fast")

        assert res["success"] is True
        payload = mock_post.call_args.args[0]
        kwargs = mock_post.call_args.kwargs
        assert kwargs["use_beta"] is True
        assert kwargs["timeout"] == (20, 300)
        assert payload["generation_config"] == {"thinking_level": "minimal"}
        assert payload["store"] is False

    def test_legacy_outputs_fallback(self, provider):
        legacy = {"outputs": [{"type": "image", "mime_type": "image/png", "data": b64_png()}]}
        with patch.object(studio_client, "post_interaction", return_value=(legacy, None)):
            res = provider.generate("Legacy proxy")
        assert res["success"] is True

    def test_missing_prompt_and_missing_api_key(self, monkeypatch: pytest.MonkeyPatch):
        p = studio_plugin.GeminiImageGenProvider()
        blank = p.generate("   ")
        assert blank["success"] is False
        assert blank["error_type"] == "invalid_argument"

        non_str = p.generate(123)  # type: ignore[arg-type]
        assert non_str["success"] is False
        assert non_str["error_type"] == "invalid_argument"

        no_key = p.generate("A sunset")
        assert no_key["success"] is False
        assert no_key["error_type"] == "auth_required"


class TestImageEditingAndSecurity:
    def test_edit_with_local_file_and_data_url(self, provider, tmp_path: Path):
        local_img = tmp_path / "cat.png"
        local_img.write_bytes(png_bytes())
        data_url = f"data:image/png;base64,{b64_png()}"
        with patch.object(studio_client, "post_interaction", return_value=(steps_body(b64=b64_png()), None)) as mock_post:
            res = provider.generate("Add sunglasses", image_url=str(local_img), reference_image_urls=[data_url])
        assert res["success"] is True
        assert res["modality"] == "image"
        assert len(mock_post.call_args.args[0]["input"]) == 3

    def test_oversize_local_file_rejected_before_read(self, provider, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        big_img = tmp_path / "big.png"
        big_img.write_bytes(png_bytes())
        monkeypatch.setattr(studio_media, "DEFAULT_MAX_MEDIA_BYTES", 4)
        with patch.object(os, "read", side_effect=AssertionError("os.read must not be called")):
            res = provider.generate("Edit", image_url=str(big_img))
        assert res["success"] is False
        assert res["error_type"] == "invalid_image_input"

    def test_oversize_remote_stream_aborted_early(self, provider, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(studio_media, "DEFAULT_MAX_MEDIA_BYTES", 32)
        chunks_yielded = 0

        def _huge_chunks(chunk_size=65536):
            nonlocal chunks_yielded
            for _ in range(100):
                chunks_yielded += 1
                yield b"x" * 20

        fake_resp = SimpleNamespace(headers={}, raise_for_status=lambda: None, iter_bytes=_huge_chunks)
        fake_stream = MagicMock()
        fake_stream.__enter__.return_value = fake_resp
        fake_client = MagicMock()
        fake_client.__enter__.return_value = fake_client
        fake_client.stream.return_value = fake_stream

        with (
            patch.object(studio_media, "is_safe_url", return_value=True),
            patch.object(studio_media, "create_ssrf_safe_client", return_value=fake_client),
        ):
            res = provider.generate("Edit", image_url="https://example.com/huge.png")

        assert res["success"] is False
        assert res["error_type"] == "invalid_image_input"
        assert chunks_yielded == 2

    def test_ssrf_file_safety_bad_data_url_and_non_image_media(self, provider, tmp_path: Path):
        with patch.object(studio_media, "is_safe_url", return_value=False):
            res = provider.generate("Edit", image_url="http://169.254.169.254/latest/meta-data/")
        assert res["error_type"] == "invalid_image_input"

        with patch.object(studio_media, "get_read_block_error", return_value="Access denied"):
            res = provider.generate("Edit", image_url="/etc/passwd")
        assert res["error_type"] == "invalid_image_input"

        res = provider.generate("Edit", image_url="data:image/png;base64,!!!corrupt!!!")
        assert res["error_type"] == "invalid_image_input"

        wav_file = tmp_path / "sound.wav"
        wav_file.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00")
        res = provider.generate("Edit", image_url=str(wav_file))
        assert res["error_type"] == "invalid_image_input"


class TestErrorsAndLiveHTTP:
    def test_uri_image_output_downloads_and_saves(self, provider):
        uri_only = {
            "id": "int_uri_1",
            "status": "completed",
            "steps": [
                {
                    "type": "model_output",
                    "content": [{"type": "image", "mime_type": "image/png", "uri": "https://example.test/files/1"}],
                }
            ],
        }
        with (
            patch.object(studio_client, "post_interaction", return_value=(uri_only, None)),
            patch.object(studio_media, "download_output_media_bytes", return_value=png_bytes()) as mock_dl,
        ):
            res = provider.generate("A sunset")
        assert res["success"] is True
        assert Path(res["image"]).read_bytes() == png_bytes()
        assert mock_dl.call_args.args == ("https://example.test/files/1",)

    def test_failed_status_returns_api_error(self, provider):
        body = steps_body(status="failed", error={"code": "safety", "message": "Blocked"})
        with patch.object(studio_client, "post_interaction", return_value=(body, None)):
            res = provider.generate("A cat")
        assert res["success"] is False
        assert res["error_type"] == "api_error"
        assert "Blocked" in res["error"]

    def test_transport_failure_text_only_io_error_and_thinking_gating(self, provider, tmp_path: Path):
        # Transport timeout propagated cleanly
        fail = studio_client.HttpFailure("Gemini image generation timed out (120s)", "timeout")
        with patch.object(studio_client, "post_interaction", return_value=(None, fail)):
            res_timeout = provider.generate("A cat")
        assert res_timeout["success"] is False
        assert res_timeout["error_type"] == "timeout"

        # Text-only response returns empty_response with model text
        text_only = steps_body(text="I cannot generate that image.")
        with patch.object(studio_client, "post_interaction", return_value=(text_only, None)):
            res_text = provider.generate("A cat")
        assert res_text["success"] is False
        assert res_text["error_type"] == "empty_response"
        assert "I cannot generate" in res_text["error"]

        # Cache write failure returns io_error
        with (
            patch.object(studio_client, "post_interaction", return_value=(steps_body(b64=b64_png()), None)),
            patch.object(studio_image, "save_b64_image", side_effect=OSError("disk full")),
        ):
            res_io = provider.generate("A cat")
        assert res_io["success"] is False
        assert res_io["error_type"] == "io_error"
        assert "disk full" in res_io["error"]

        # Unsupported thinking_level='medium' on gemini-3.1-flash-image is omitted (never 400s)
        write_config(
            tmp_path,
            {"plugins": {"gemini-studio": {"image_model": "gemini-3.1-flash-image", "thinking_level": "medium"}}},
        )
        with patch.object(studio_client, "post_interaction", return_value=(steps_body(b64=b64_png()), None)) as mock_post:
            res_gate = provider.generate("A cat")
        assert res_gate["success"] is True
        assert "generation_config" not in mock_post.call_args.args[0]

    def test_real_localhost_http_roundtrip(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        captured: dict[str, Any] = {}

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                captured["path"] = self.path
                captured["api_key"] = self.headers.get("x-goog-api-key")
                captured["api_revision"] = self.headers.get("Api-Revision")
                captured["body"] = json.loads(self.rfile.read(length).decode("utf-8"))
                resp = json.dumps(steps_body(b64=b64_png(), text="Rendered!")).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

            def log_message(self, format, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            port = server.server_address[1]
            write_config(
                tmp_path,
                {
                    "plugins": {
                        "gemini-studio": {
                            "image_model": "gemini-nano-banana-3",
                            "image_size": "2K",
                        }
                    }
                },
            )
            monkeypatch.setenv("GEMINI_API_KEY", "e2e-key")
            monkeypatch.setenv("GEMINI_BASE_URL", f"http://127.0.0.1:{port}")

            p = studio_plugin.GeminiImageGenProvider()
            res = p.generate("A corgi astronaut", aspect_ratio="square", thinking="high")
            assert res["success"] is True
            assert Path(res["image"]).read_bytes() == png_bytes()
            assert captured["path"] == "/v1/interactions"
            assert captured["api_key"] == "e2e-key"
            assert captured["api_revision"] == studio_client.API_REVISION
            assert captured["body"]["model"] == "gemini-nano-banana-3"
            assert captured["body"]["generation_config"] == {"thinking_level": "high"}
        finally:
            server.shutdown()
            server.server_close()


if given is not None and st is not None:

    @given(raw=st.text(max_size=24))
    def test_thinking_level_never_emits_low(raw: str):
        level = studio_image.normalize_thinking_level(raw)
        assert level != "low"
        assert level in (None, "minimal", "medium", "high")


def test_register_wires_all_multimedia_capabilities():
    ctx = MagicMock()
    studio_plugin.register(ctx)
    ctx.register_image_gen_provider.assert_called_once()
    assert isinstance(ctx.register_image_gen_provider.call_args.args[0], studio_plugin.GeminiImageGenProvider)
    ctx.register_video_gen_provider.assert_called_once()
    assert isinstance(ctx.register_video_gen_provider.call_args.args[0], studio_plugin.GeminiVideoGenProvider)
    ctx.register_tool.assert_called_once()
    assert ctx.register_tool.call_args.kwargs["name"] == "gemini_music_generate"

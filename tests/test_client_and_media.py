"""Tests for the shared Interactions REST API core (_client) and multimedia loader (_media)."""

from __future__ import annotations

import base64
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import requests

try:
    from hypothesis import given
    from hypothesis import strategies as st
except ImportError:  # pragma: no cover - optional dev dependency
    given = None  # type: ignore[assignment]
    st = None  # type: ignore[assignment]

from conftest import (
    b64_jpg,
    b64_png,
    png_bytes,
    steps_body,
    studio_client,
    studio_media,
    write_config,
)


class TestClientConfigAndRouting:
    def test_load_raw_config_handles_loader_exceptions(self):
        with patch.object(studio_client, "load_config", side_effect=RuntimeError("corrupt yaml")):
            assert studio_client.load_raw_config() == {}
            assert studio_client.load_plugin_config() == {}
            assert studio_client.load_section_config("image_gen", "gemini") == {}

    def test_load_plugin_config_direct_and_entries_precedence(self, tmp_path: Path):
        write_config(
            tmp_path,
            {
                "plugins": {
                    "gemini-studio": {
                        "image_model": "gemini-nano-banana-3",
                        "image_size": "2K",
                        "store": False,
                    }
                }
            },
        )
        cfg = studio_client.load_plugin_config()
        assert cfg == {
            "image_model": "gemini-nano-banana-3",
            "image_size": "2K",
            "store": False,
        }

        write_config(
            tmp_path,
            {
                "plugins": {
                    "gemini-studio": {"image_model": "gemini-nano-banana-2.1", "image_size": "1K"},
                    "entries": {
                        "gemini-studio": {
                            "settings": {"image_size": "4K", "thinking_level": "high"}
                        }
                    },
                }
            },
        )
        merged = studio_client.load_plugin_config()
        assert merged["image_model"] == "gemini-nano-banana-2.1"
        assert merged["image_size"] == "4K"
        assert merged["thinking_level"] == "high"

    def test_two_profile_secret_scope_a_b_a_isolation(self, monkeypatch: pytest.MonkeyPatch):
        from agent.secret_scope import (
            reset_secret_scope,
            set_multiplex_active,
            set_secret_scope,
        )

        monkeypatch.setenv("GEMINI_API_KEY", "launch-key")
        monkeypatch.setenv("GEMINI_BASE_URL", "https://launch.example")
        set_multiplex_active(True)
        try:
            scope_a = {"GEMINI_API_KEY": "key-a", "GEMINI_BASE_URL": "https://profile-a.example/"}
            scope_b = {"GOOGLE_API_KEY": "key-b"}

            tok = set_secret_scope(scope_a)
            try:
                assert studio_client.resolve_api_key() == "key-a"
                assert studio_client.resolve_api_base() == "https://profile-a.example"
            finally:
                reset_secret_scope(tok)

            tok = set_secret_scope(scope_b)
            try:
                assert studio_client.resolve_api_key() == "key-b"
                assert studio_client.resolve_api_base() == studio_client.DEFAULT_API_BASE
            finally:
                reset_secret_scope(tok)

            tok = set_secret_scope(scope_a)
            try:
                assert studio_client.resolve_api_key() == "key-a"
                assert studio_client.resolve_api_base() == "https://profile-a.example"
            finally:
                reset_secret_scope(tok)
        finally:
            set_multiplex_active(False)

    def test_resolve_api_key_strips_whitespace_and_falls_back(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("GEMINI_API_KEY", "   ")
        monkeypatch.setenv("GOOGLE_API_KEY", "  google-fallback-key  ")
        assert studio_client.resolve_api_key() == "google-fallback-key"

        monkeypatch.setenv("GOOGLE_API_KEY", " \t\n ")
        assert studio_client.resolve_api_key() is None

    @pytest.mark.parametrize(
        ("base", "interaction_id", "use_beta", "expected"),
        [
            ("https://generativelanguage.googleapis.com", "int_123", False, "https://generativelanguage.googleapis.com/v1/interactions/int_123"),
            ("https://generativelanguage.googleapis.com/v1", "int_123", True, "https://generativelanguage.googleapis.com/v1beta/interactions/int_123"),
            ("https://proxy.example/v1beta", "a/b c", False, "https://proxy.example/v1beta/interactions/a%2Fb%20c"),
        ],
    )
    def test_build_interaction_get_url(self, base: str, interaction_id: str, use_beta: bool, expected: str):
        assert studio_client.build_interaction_get_url(base, interaction_id, use_beta=use_beta) == expected

    def test_build_interaction_get_url_rejects_blank_id(self):
        with pytest.raises(ValueError, match="interaction_id"):
            studio_client.build_interaction_get_url("https://example.test", "   ")

    @pytest.mark.parametrize(
        ("base", "use_beta", "expected"),
        [
            ("https://generativelanguage.googleapis.com", False, "https://generativelanguage.googleapis.com/v1/interactions"),
            ("https://generativelanguage.googleapis.com/", True, "https://generativelanguage.googleapis.com/v1beta/interactions"),
            ("https://proxy.example/v1", False, "https://proxy.example/v1/interactions"),
            ("https://proxy.example/v1/", True, "https://proxy.example/v1beta/interactions"),
            ("https://proxy.example/v1beta", False, "https://proxy.example/v1beta/interactions"),
            ("https://proxy.example/v1beta/", True, "https://proxy.example/v1beta/interactions"),
            ("https://proxy.example/v1/interactions", False, "https://proxy.example/v1/interactions"),
            ("https://proxy.example/v1/interactions/", True, "https://proxy.example/v1beta/interactions"),
            ("https://proxy.example/v1beta/interactions", False, "https://proxy.example/v1beta/interactions"),
        ],
    )
    def test_build_interactions_url(self, base: str, use_beta: bool, expected: str):
        assert studio_client.build_interactions_url(base, use_beta=use_beta) == expected

    @pytest.mark.parametrize(
        ("target", "ref", "expected"),
        [
            ("https://generativelanguage.googleapis.com/v1/files/1", "https://generativelanguage.googleapis.com", True),
            ("https://generativelanguage.googleapis.com:443/v1/files/1", "https://generativelanguage.googleapis.com", True),
            ("https://storage.googleapis.com/bucket/v.mp4", "https://generativelanguage.googleapis.com", False),
            ("http://generativelanguage.googleapis.com/v1/files/1", "https://generativelanguage.googleapis.com", False),
            ("http://127.0.0.1:8080/files/1", "http://127.0.0.1:8080", True),
            ("http://127.0.0.1:8081/files/1", "http://127.0.0.1:8080", False),
        ],
    )
    def test_is_same_origin(self, target: str, ref: str, expected: bool):
        assert studio_client.is_same_origin(target, ref) is expected


class TestClientOutputsAndErrors:
    def test_extract_interaction_outputs_multimedia_and_skips_thoughts(self):
        body = steps_body(
            thought_text="Internal reasoning",
            thought_b64=b64_png(),
            b64=b64_png(),
            extra_media=[
                ("image", b64_jpg(), "image/jpeg"),
                ("video", "dmlkZW8=", "video/mp4"),
                ("audio", "YXVkaW8=", "audio/wav"),
            ],
            text="Caption note",
        )
        # Also inject a user_input step that must be ignored
        body["steps"].insert(
            0,
            {"type": "user_input", "content": [{"type": "image", "mime_type": "image/png", "data": "user_img"}]},
        )

        out = studio_client.extract_interaction_outputs(body, media_types=("image", "video", "audio"))
        assert out.interaction_id == "int_test_1"
        assert out.status == "completed"
        assert len(out.media) == 4
        assert out.last_media("image") == studio_client.MediaOutput("image", b64_jpg(), "image/jpeg")
        assert out.last_media("video") == studio_client.MediaOutput("video", "dmlkZW8=", "video/mp4")
        assert out.last_media("audio") == studio_client.MediaOutput("audio", "YXVkaW8=", "audio/wav")
        assert out.texts == ("Caption note",)

        audio_only = studio_client.extract_interaction_outputs(body, media_types=("audio",))
        assert [m.media_type for m in audio_only.media] == ["audio"]

    def test_extract_interaction_outputs_supports_uri_and_case_normalization(self):
        body = {
            "id": "int_vid_42",
            "status": "COMPLETED",
            "steps": [
                {
                    "type": "model_output",
                    "content": [
                        {
                            "type": " Video ",
                            "mime_type": "video/mp4",
                            "uri": "https://generativelanguage.googleapis.com/v1/files/abc123",
                        }
                    ],
                }
            ],
        }
        out = studio_client.extract_interaction_outputs(body, media_types=("video",))
        assert out.interaction_id == "int_vid_42"
        assert out.status == "completed"
        assert out.last_media("video") == studio_client.MediaOutput(
            media_type="video",
            data=None,
            mime_type="video/mp4",
            uri="https://generativelanguage.googleapis.com/v1/files/abc123",
        )

    def test_extract_interaction_outputs_legacy_outputs_fallback(self):
        legacy = {
            "outputs": [
                {"type": "audio", "mime_type": "audio/flac", "data": "ZmxhYw=="},
                {"type": "text", "text": "Song generated"},
            ]
        }
        out = studio_client.extract_interaction_outputs(legacy, media_types=("audio",))
        assert out.last_media("audio") == studio_client.MediaOutput("audio", "ZmxhYw==", "audio/flac")
        assert out.texts == ("Song generated",)

    def test_error_extraction_and_classification(self):
        dict_resp = SimpleNamespace(
            status_code=400,
            json=lambda: {"error": {"status": "INVALID_ARGUMENT", "message": "Bad prompt"}},
            text="raw",
        )
        list_resp = SimpleNamespace(
            status_code=429,
            json=lambda: [{"error": {"message": "Quota exceeded"}}],
            text="raw",
        )
        str_resp = SimpleNamespace(status_code=500, json=lambda: {"error": "Internal error"}, text="raw")

        assert studio_client.extract_error_message(dict_resp, RuntimeError("x")) == "INVALID_ARGUMENT: Bad prompt"
        assert studio_client.extract_error_message(list_resp, RuntimeError("x")) == "Quota exceeded"
        assert studio_client.extract_error_message(str_resp, RuntimeError("x")) == "Internal error"

        http_exc = requests.HTTPError("400", response=dict_resp)
        assert studio_client.classify_http_error(http_exc, operation="Gemini test") == studio_client.HttpFailure(
            "Gemini test failed (400): INVALID_ARGUMENT: Bad prompt",
            "api_error",
        )
        assert studio_client.classify_http_error(
            requests.Timeout("slow"), operation="Gemini test", read_timeout=300
        ) == studio_client.HttpFailure("Gemini test timed out (300s)", "timeout")
        assert studio_client.classify_http_error(requests.ConnectionError("refused")).error_type == "connection_error"
        assert studio_client.classify_http_error(requests.RequestException("generic")).error_type == "api_error"
        assert studio_client.classify_http_error(RuntimeError("boom")).error_type == "api_error"

        # Non-JSON HTML gateway error body & None response fallbacks
        html_resp = SimpleNamespace(
            status_code=502,
            json=MagicMock(side_effect=ValueError("not json")),
            text="<html>502 Bad Gateway</html>",
        )
        assert studio_client.extract_error_message(html_resp, RuntimeError("502")) == "<html>502 Bad Gateway</html>"
        assert studio_client.extract_error_message(None, RuntimeError("no resp")) == "no resp"

    def test_format_empty_output_error_variants(self):
        assert "Quota" in studio_client.format_empty_output_error({"error": "Quota"}, ())
        assert "cancelled" in studio_client.format_empty_output_error({"status": "cancelled"}, ())
        assert "Sorry, I cannot" in studio_client.format_empty_output_error(
            {"status": "completed"}, ("Sorry, I cannot render that",), expected_kind="a video"
        )
        assert "no a video output" in studio_client.format_empty_output_error(
            {"status": "completed"}, (), expected_kind="a video"
        )

    def test_post_and_get_interaction_propagate_transport_errors(self):
        session = MagicMock()
        session.post.side_effect = requests.Timeout("timed out")
        body, fail = studio_client.post_interaction(
            {"model": "m", "input": "hi"},
            api_key="k",
            api_base="https://example.test",
            timeout=(5, 45),
            session=session,
        )
        assert body is None
        assert fail == studio_client.HttpFailure("Gemini interaction timed out (45s)", "timeout")

        session.get.side_effect = requests.ConnectionError("down")
        g_body, g_fail = studio_client.get_interaction(
            "int_1",
            api_key="k",
            api_base="https://example.test",
            session=session,
        )
        assert g_body is None
        assert g_fail is not None and g_fail.error_type == "connection_error"

    def test_post_interaction_uses_injected_session_and_rejects_bad_json(self):
        fake_resp = MagicMock()
        fake_resp.raise_for_status.return_value = None
        fake_resp.json.return_value = ["not", "an", "object"]
        session = MagicMock()
        session.post.return_value = fake_resp

        body, failure = studio_client.post_interaction(
            {"model": "m", "input": "hi"},
            api_key="k",
            api_base="https://example.test",
            use_beta=True,
            timeout=(10, 60),
            session=session,
        )
        assert body is None
        assert failure is not None and failure.error_type == "invalid_response"
        assert session.post.call_args.args[0] == "https://example.test/v1beta/interactions"
        assert session.post.call_args.kwargs["headers"]["x-goog-api-key"] == "k"
        assert session.post.call_args.kwargs["headers"]["Api-Revision"] == studio_client.API_REVISION
        assert session.post.call_args.kwargs["allow_redirects"] is False

        fake_resp.json.side_effect = ValueError("bad json")
        body2, failure2 = studio_client.post_interaction(
            {"model": "m", "input": "hi"},
            api_key="k",
            api_base="https://example.test",
            session=session,
        )
        assert body2 is None
        assert failure2 is not None and failure2.error_type == "invalid_response"

    @pytest.mark.parametrize("status_code", [301, 302, 303, 307, 308])
    def test_post_and_get_interaction_refuse_3xx_responses(self, status_code: int):
        fake_resp = MagicMock()
        fake_resp.status_code = status_code
        session = MagicMock()
        session.post.return_value = fake_resp
        session.get.return_value = fake_resp

        p_body, p_fail = studio_client.post_interaction(
            {"model": "m", "input": "hi"},
            api_key="secret-key",
            api_base="https://example.test",
            session=session,
        )
        assert p_body is None
        assert p_fail is not None and p_fail.error_type == "api_error"
        assert f"({status_code})" in p_fail.error
        assert "redirect" in p_fail.error.lower()
        assert session.post.call_args.kwargs["allow_redirects"] is False

        g_body, g_fail = studio_client.get_interaction(
            "int_1",
            api_key="secret-key",
            api_base="https://example.test",
            session=session,
        )
        assert g_body is None
        assert g_fail is not None and g_fail.error_type == "api_error"
        assert f"({status_code})" in g_fail.error
        assert "redirect" in g_fail.error.lower()
        assert session.get.call_args.kwargs["allow_redirects"] is False
        assert fake_resp.json.call_count == 0
        assert fake_resp.close.call_count == 2

    def test_post_and_get_interaction_do_not_follow_cross_origin_redirects(self):
        target_hits: list[tuple[str, str | None]] = []

        class _TargetHandler(BaseHTTPRequestHandler):
            def do_POST(self):
                target_hits.append(("POST", self.headers.get("x-goog-api-key")))
                self.send_response(200)
                self.end_headers()

            def do_GET(self):
                target_hits.append(("GET", self.headers.get("x-goog-api-key")))
                self.send_response(200)
                self.end_headers()

            def log_message(self, format, *args):
                pass

        target_server = ThreadingHTTPServer(("127.0.0.1", 0), _TargetHandler)
        target_port = target_server.server_address[1]

        class _RedirectHandler(BaseHTTPRequestHandler):
            def do_POST(self):
                self.send_response(307)
                self.send_header("Location", f"http://127.0.0.1:{target_port}/steal")
                self.end_headers()

            def do_GET(self):
                self.send_response(302)
                self.send_header("Location", f"http://127.0.0.1:{target_port}/steal")
                self.end_headers()

            def log_message(self, format, *args):
                pass

        origin_server = ThreadingHTTPServer(("127.0.0.1", 0), _RedirectHandler)
        origin_port = origin_server.server_address[1]

        target_thread = threading.Thread(target=target_server.serve_forever, daemon=True)
        origin_thread = threading.Thread(target=origin_server.serve_forever, daemon=True)
        target_thread.start()
        origin_thread.start()
        try:
            origin_base = f"http://127.0.0.1:{origin_port}"
            p_body, p_fail = studio_client.post_interaction(
                {"model": "m", "input": "hi"},
                api_key="top-secret-gemini-key",
                api_base=origin_base,
            )
            assert p_body is None
            assert p_fail is not None and p_fail.error_type == "api_error"
            assert "(307)" in p_fail.error
            assert "top-secret-gemini-key" not in p_fail.error

            g_body, g_fail = studio_client.get_interaction(
                "int_redirect",
                api_key="top-secret-gemini-key",
                api_base=origin_base,
                use_beta=True,
            )
            assert g_body is None
            assert g_fail is not None and g_fail.error_type == "api_error"
            assert "(302)" in g_fail.error
            assert "top-secret-gemini-key" not in g_fail.error

            assert target_hits == []
        finally:
            origin_server.shutdown()
            origin_server.server_close()
            target_server.shutdown()
            target_server.server_close()

    def test_get_interaction_headers_blank_id_and_localhost_roundtrip(self):
        body_blank, fail_blank = studio_client.get_interaction("  ", api_key="k")
        assert body_blank is None
        assert fail_blank is not None and fail_blank.error_type == "invalid_argument"

        captured: dict[str, object] = {}

        class _Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                captured["path"] = self.path
                captured["api_key"] = self.headers.get("x-goog-api-key")
                captured["api_revision"] = self.headers.get("Api-Revision")
                captured["content_type"] = self.headers.get("Content-Type")
                resp = json.dumps(steps_body(b64="dmlk", media_type="video", mime_type="video/mp4")).encode("utf-8")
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
            body, failure = studio_client.get_interaction(
                "int_poll_99",
                api_key="poll-key",
                api_base=f"http://127.0.0.1:{port}",
                use_beta=True,
            )
            assert failure is None
            assert body is not None and body["id"] == "int_test_1"
            assert captured["path"] == "/v1beta/interactions/int_poll_99"
            assert captured["api_key"] == "poll-key"
            assert captured["api_revision"] == studio_client.API_REVISION
            assert captured["content_type"] is None
        finally:
            server.shutdown()
            server.server_close()


class TestMediaSniffingAndLoading:
    def test_resolve_api_key_strips_whitespace_and_falls_back(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("GEMINI_API_KEY", "   ")
        monkeypatch.setenv("GOOGLE_API_KEY", "  google-fallback-key  ")
        assert studio_client.resolve_api_key() == "google-fallback-key"

        monkeypatch.setenv("GOOGLE_API_KEY", " \t\n ")
        assert studio_client.resolve_api_key() is None

    @pytest.mark.parametrize(
        ("base", "interaction_id", "use_beta", "expected"),
        [
            ("https://generativelanguage.googleapis.com", "int_123", False, "https://generativelanguage.googleapis.com/v1/interactions/int_123"),
            ("https://generativelanguage.googleapis.com/v1", "int_123", True, "https://generativelanguage.googleapis.com/v1beta/interactions/int_123"),
            ("https://proxy.example/v1beta", "a/b c", False, "https://proxy.example/v1beta/interactions/a%2Fb%20c"),
        ],
    )
    def test_build_interaction_get_url(self, base: str, interaction_id: str, use_beta: bool, expected: str):
        assert studio_client.build_interaction_get_url(base, interaction_id, use_beta=use_beta) == expected

    def test_build_interaction_get_url_rejects_blank_id(self):
        with pytest.raises(ValueError, match="interaction_id"):
            studio_client.build_interaction_get_url("https://example.test", "   ")

    @pytest.mark.parametrize(
        ("sample", "expected"),
        [
            (png_bytes(), ("image/png", "image")),
            (b"\xff\xd8\xff\xe0\x00\x10JFIF", ("image/jpeg", "image")),
            (b"RIFF\x24\x00\x00\x00WEBPxxxx", ("image/webp", "image")),
            (b"GIF89a\x01\x00\x01\x00", ("image/gif", "image")),
            (b"\x00\x00\x00\x18ftypheic\x00\x00\x00\x00", ("image/heic", "image")),
            (b"\x00\x00\x00\x18ftypmif1\x00\x00\x00\x00", ("image/heif", "image")),
            (b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00", ("video/mp4", "video")),
            (b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00", ("video/mp4", "video")),
            (b"\x00\x00\x00\x18ftypiso5\x00\x00\x02\x00", ("video/mp4", "video")),
            (b"\x00\x00\x00\x18ftypav01\x00\x00\x00\x00", ("video/mp4", "video")),
            (b"\x00\x00\x00\x18ftypcmfc\x00\x00\x00\x00", ("video/mp4", "video")),
            # ffmpeg M4A often uses major brand 'isom' with compatible brand 'M4A '
            (b"\x00\x00\x00\x1cftypisom\x00\x00\x02\x00isomM4A ", ("audio/mp4", "audio")),
            # HEIC wrapped under generic 'isom' major brand
            (b"\x00\x00\x00\x1cftypisom\x00\x00\x00\x00isomheic", ("image/heic", "image")),
            # Unknown major brand falling back to compatible brand
            (b"\x00\x00\x00\x1cftypXXXX\x00\x00\x00\x00XXXXmp42", ("video/mp4", "video")),
            (b"\x00\x00\x00\x1cftypXXXX\x00\x00\x00\x00XXXXheic", ("image/heic", "image")),
            (b"\x00\x00\x00\x1cftypXXXX\x00\x00\x00\x00XXXXYYYY", None),
            (b"\x1a\x45\xdf\xa3\x9f\x42\x86\x81\x01\x42\x82\x84webm\x00\x00", ("video/webm", "video")),
            # WebM with >64 bytes of EBML padding before DocType
            (b"\x1a\x45\xdf\xa3" + (b"\x00" * 72) + b"\x42\x82\x84webm\x00\x00", ("video/webm", "video")),
            (b"\x00\x00\x00\x14ftypqt  \x00\x00\x02\x00", ("video/quicktime", "video")),
            (b"ID3\x04\x00\x00\x00\x00\x00\x00", ("audio/mpeg", "audio")),
            (b"\xff\xfb\x90\x64\x00\x00\x00\x00", ("audio/mpeg", "audio")),
            (b"RIFF\x24\x00\x00\x00WAVEfmt ", ("audio/wav", "audio")),
            (b"fLaC\x00\x00\x00\x22\x10\x00\x10\x00", ("audio/flac", "audio")),
            (b"OggS\x00\x02\x00\x00\x00\x00\x00\x00", ("audio/ogg", "audio")),
            (b"\x00\x00\x00\x20ftypM4A \x00\x00\x00\x00", ("audio/mp4", "audio")),
            (b"plain text file", None),
            (b"", None),
            (b"\xff\xff\xff\xff", None),
            # Invalid MPEG bitrate index (0xF0) and invalid sample-rate index (0x0C)
            (b"\xff\xfb\xff\xff", None),
            (b"\xff\xfb\x1c\x00", None),
        ],
    )
    def test_sniff_media_mime_all_modalities(self, sample: bytes, expected):
        assert studio_media.sniff_media_mime(sample) == expected
        assert studio_media.sniff_media_mime(bytearray(sample)) == expected

    def test_load_local_media_modalities_and_content_part(self, tmp_path: Path):
        wav_file = tmp_path / "clip.wav"
        wav_bytes = b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00"
        wav_file.write_bytes(wav_bytes)

        loaded = studio_media.load_media(str(wav_file), allowed_media_types=("audio",))
        assert loaded == studio_media.LoadedMedia(
            data_b64=base64.b64encode(wav_bytes).decode("ascii"),
            mime_type="audio/wav",
            media_type="audio",
        )
        assert studio_media.to_interaction_content_part(loaded) == {
            "type": "audio",
            "data": loaded.data_b64,
            "mime_type": "audio/wav",
        }

        # Audio file rejected when only images are allowed
        with pytest.raises(ValueError, match="Unsupported media type 'audio'"):
            studio_media.load_media(str(wav_file), allowed_media_types=("image",))

    def test_local_file_security_fstat_nofollow_directory_and_file_safety(self, tmp_path: Path):
        real_img = tmp_path / "real.png"
        real_img.write_bytes(png_bytes())

        # Oversize rejected via fstat before os.read is ever called
        with (
            patch.object(os, "read", side_effect=AssertionError("os.read must not be called")),
            pytest.raises(ValueError, match="exceeds"),
        ):
            studio_media.load_media(str(real_img), max_bytes=4, allowed_media_types=("image",))

        # Symlink refused via O_NOFOLLOW
        link_img = tmp_path / "link.png"
        link_img.symlink_to(real_img)
        with pytest.raises(ValueError, match="symlink"):
            studio_media.load_media(str(link_img), allowed_media_types=("image",))

        # Directory refused
        with pytest.raises(ValueError, match="regular file"):
            studio_media.load_media(str(tmp_path), allowed_media_types=("image",))

        # Empty file refused
        empty = tmp_path / "empty.png"
        empty.write_bytes(b"")
        with pytest.raises(ValueError, match="empty"):
            studio_media.load_media(str(empty), allowed_media_types=("image",))

        # agent.file_safety block honored
        with (
            patch.object(studio_media, "get_read_block_error", return_value="Blocked by policy"),
            pytest.raises(ValueError, match="Blocked by policy"),
        ):
            studio_media.load_media("/etc/passwd", allowed_media_types=("image",))

    def test_remote_media_ssrf_and_bounded_streaming(self):
        with (
            patch.object(studio_media, "is_safe_url", return_value=False),
            pytest.raises(ValueError, match="SSRF"),
        ):
            studio_media.load_media("http://169.254.169.254/latest/meta-data/")

        # Content-Length cap enforced before reading chunks
        fake_resp_cl = SimpleNamespace(
            headers={"content-length": "9999"},
            raise_for_status=lambda: None,
            iter_bytes=MagicMock(side_effect=AssertionError("iter_bytes must not be called")),
        )
        fake_stream_cl = MagicMock()
        fake_stream_cl.__enter__.return_value = fake_resp_cl
        fake_client_cl = MagicMock()
        fake_client_cl.__enter__.return_value = fake_client_cl
        fake_client_cl.stream.return_value = fake_stream_cl

        with (
            patch.object(studio_media, "is_safe_url", return_value=True),
            patch.object(studio_media, "create_ssrf_safe_client", return_value=fake_client_cl),
            pytest.raises(ValueError, match="exceeds"),
        ):
            studio_media.load_media("https://example.com/big.mp4", max_bytes=128)

        # Streaming chunk cap aborts early when Content-Length is absent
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
            pytest.raises(ValueError, match="exceeds"),
        ):
            studio_media.load_media("https://example.com/huge.png", max_bytes=32, allowed_media_types=("image",))
        assert chunks_yielded == 2

    def test_data_url_validation(self):
        loaded = studio_media.load_media(f"data:image/png;base64,{b64_png()}", allowed_media_types=("image",))
        assert loaded.mime_type == "image/png"
        assert loaded.media_type == "image"

        # Spoofed image header containing WAV bytes fails image-only filter
        wav_b64 = base64.b64encode(b"RIFF\x24\x00\x00\x00WAVEfmt ").decode("ascii")
        with pytest.raises(ValueError, match="Unsupported media type 'audio'"):
            studio_media.load_media(f"data:image/png;base64,{wav_b64}", allowed_media_types=("image",))

        with pytest.raises(ValueError, match="invalid base64"):
            studio_media.load_media("data:image/png;base64,!!!corrupt!!!", allowed_media_types=("image",))

        with pytest.raises(ValueError, match="comma"):
            studio_media.load_media("data:image/png;base64", allowed_media_types=("image",))

        with pytest.raises(ValueError, match="Only base64"):
            studio_media.load_media("data:image/png,rawbytes", allowed_media_types=("image",))

        with pytest.raises(ValueError, match="exceeds"):
            studio_media.load_media(
                f"data:image/png;base64,{b64_png()}",
                max_bytes=4,
                allowed_media_types=("image",),
            )

        with pytest.raises(ValueError, match="non-existent|cannot be opened|exist"):
            studio_media.load_media("/nonexistent/path/to/nothing.png", allowed_media_types=("image",))

        with pytest.raises(ValueError, match="positive"):
            studio_media.load_media(f"data:image/png;base64,{b64_png()}", max_bytes=0)

        with pytest.raises(ValueError, match="Unsupported media type filter"):
            studio_media.load_media(f"data:image/png;base64,{b64_png()}", allowed_media_types=("pdf",))

    def test_load_media_batch_enforces_cumulative_byte_cap(self, tmp_path: Path):
        img1 = tmp_path / "one.png"
        img2 = tmp_path / "two.png"
        raw = png_bytes()
        img1.write_bytes(raw)
        img2.write_bytes(raw)

        # Two images fit within 2 * len(raw) + 8, fail within len(raw) + 4
        loaded = studio_media.load_media_batch(
            [(str(img1), ("image",), None), (str(img2), ("image",), None)],
            max_total_bytes=len(raw) * 2 + 8,
        )
        assert len(loaded) == 2

        with pytest.raises(ValueError, match="cumulative cap"):
            studio_media.load_media_batch(
                [(str(img1), ("image",), None), (str(img2), ("image",), None)],
                max_total_bytes=len(raw) + 4,
            )

    def test_download_output_media_scopes_auth_and_strips_on_cross_origin_redirect(self):
        # Non-same-origin private IP is rejected by SSRF guard and never sent auth
        with (
            patch.object(studio_media, "is_safe_url", return_value=False),
            pytest.raises(ValueError, match="SSRF"),
        ):
            studio_media.download_output_media_bytes(
                "http://169.254.169.254/latest/meta-data/",
                api_base="https://generativelanguage.googleapis.com",
                api_key="secret-key",
            )

        # Same-origin localhost server receives x-goog-api-key, redirects to another origin,
        # and the cross-origin hop must NOT receive x-goog-api-key.
        seen_api_server: dict[str, object] = {}

        class _ApiHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                seen_api_server["key"] = self.headers.get("x-goog-api-key")
                if self.path == "/direct":
                    self.send_response(200)
                    self.send_header("Content-Type", "audio/wav")
                    self.end_headers()
                    self.wfile.write(b"RIFF\x24\x00\x00\x00WAVEfmt ")
                    return
                self.send_response(302)
                self.send_header("Location", "https://cdn.example.com/signed-file.wav")
                self.end_headers()

            def log_message(self, format, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), _ApiHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            port = server.server_address[1]
            api_base = f"http://127.0.0.1:{port}"

            # 1. Direct same-origin download sends x-goog-api-key
            direct_bytes = studio_media.download_output_media_bytes(
                f"{api_base}/direct",
                api_base=api_base,
                api_key="my-secret",
            )
            assert direct_bytes.startswith(b"RIFF")
            assert seen_api_server["key"] == "my-secret"

            # 2. Redirect to third-party CDN switches to SSRF client with NO auth headers
            fake_cdn_resp = SimpleNamespace(
                is_redirect=False,
                status_code=200,
                headers={},
                raise_for_status=lambda: None,
                iter_bytes=lambda chunk_size=65536: iter([b"cdn-audio-bytes"]),
            )
            fake_stream = MagicMock()
            fake_stream.__enter__.return_value = fake_cdn_resp
            fake_client = MagicMock()
            fake_client.__enter__.return_value = fake_client
            fake_client.stream.return_value = fake_stream

            with (
                patch.object(studio_media, "is_safe_url", return_value=True),
                patch.object(studio_media, "create_ssrf_safe_client", return_value=fake_client),
            ):
                redirected = studio_media.download_output_media_bytes(
                    f"{api_base}/redirect",
                    api_base=api_base,
                    api_key="my-secret",
                )
            assert redirected == b"cdn-audio-bytes"
            assert fake_client.stream.call_args.args == ("GET", "https://cdn.example.com/signed-file.wav")
            assert "headers" not in fake_client.stream.call_args.kwargs

            # 3. Third-party URL bouncing 302 BACK to api_base must NEVER re-attach x-goog-api-key
            seen_api_server.clear()
            bounce_resp = SimpleNamespace(
                is_redirect=True,
                status_code=302,
                headers={"location": f"{api_base}/direct"},
            )
            bounce_stream = MagicMock()
            bounce_stream.__enter__.return_value = bounce_resp
            bounce_client = MagicMock()
            bounce_client.__enter__.return_value = bounce_client
            bounce_client.stream.return_value = bounce_stream

            with (
                patch.object(studio_media, "is_safe_url", side_effect=[True, False]),
                patch.object(studio_media, "create_ssrf_safe_client", return_value=bounce_client),
                pytest.raises(ValueError, match="SSRF"),
            ):
                studio_media.download_output_media_bytes(
                    "https://evil.example/bounce",
                    api_base=api_base,
                    api_key="my-secret",
                )
            assert "key" not in seen_api_server
        finally:
            server.shutdown()
            server.server_close()

        with pytest.raises(ValueError, match="Blank media input"):
            studio_media.load_media(123)  # type: ignore[arg-type]

    def test_download_output_media_edge_errors_and_same_origin_hops(self):
        with pytest.raises(ValueError, match="empty"):
            studio_media.download_output_media_bytes("", api_base="https://api.test", api_key="k")
        with pytest.raises(ValueError, match="positive"):
            studio_media.download_output_media_bytes(
                "https://api.test/a", api_base="https://api.test", api_key="k", max_bytes=0
            )

        seen_paths: list[tuple[str, str | None]] = []

        class _EdgeHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                seen_paths.append((self.path, self.headers.get("x-goog-api-key")))
                if self.path == "/hop1":
                    self.send_response(302)
                    self.send_header("Location", "/hop2")
                    self.end_headers()
                    return
                if self.path == "/hop2":
                    self.send_response(200)
                    self.send_header("Content-Type", "audio/mpeg")
                    self.end_headers()
                    self.wfile.write(b"ID3ok")
                    return
                if self.path == "/loop":
                    self.send_response(302)
                    self.send_header("Location", "/loop")
                    self.end_headers()
                    return
                if self.path == "/empty":
                    self.send_response(200)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if self.path == "/huge":
                    self.send_response(200)
                    self.send_header("Content-Length", "9999")
                    self.end_headers()
                    return
                if self.path == "/noloc":
                    self.send_response(302)
                    self.end_headers()
                    return

            def log_message(self, format, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), _EdgeHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{server.server_address[1]}"
            # Same-origin relative redirect preserves auth on hop 2
            data = studio_media.download_output_media_bytes(f"{base}/hop1", api_base=base, api_key="k1")
            assert data == b"ID3ok"
            assert seen_paths == [("/hop1", "k1"), ("/hop2", "k1")]

            # Redirect loop fails cleanly after 5 hops
            with pytest.raises(ValueError, match="exceeded 5 redirects"):
                studio_media.download_output_media_bytes(f"{base}/loop", api_base=base, api_key="k1")

            # Empty body, missing Location, and oversize Content-Length all fail cleanly
            with pytest.raises(ValueError, match="empty body"):
                studio_media.download_output_media_bytes(f"{base}/empty", api_base=base, api_key="k1")
            with pytest.raises(ValueError, match="Location"):
                studio_media.download_output_media_bytes(f"{base}/noloc", api_base=base, api_key="k1")
            with pytest.raises(ValueError, match="exceeds"):
                studio_media.download_output_media_bytes(f"{base}/huge", api_base=base, api_key="k1", max_bytes=64)
        finally:
            server.shutdown()
            server.server_close()


if given is not None and st is not None:

    @given(
        sub=st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789-", min_size=1, max_size=12),
        suffix=st.sampled_from(["", "/", "/v1", "/v1/", "/v1beta", "/v1beta/"]),
        use_beta=st.booleans(),
    )
    def test_build_interactions_url_invariants(sub: str, suffix: str, use_beta: bool):
        url = studio_client.build_interactions_url(f"https://{sub}.example.com{suffix}", use_beta=use_beta)
        assert url.endswith(("/v1/interactions", "/v1beta/interactions"))
        assert "/v1/v1" not in url
        assert "/v1beta/v1beta" not in url

    @given(step_types=st.lists(st.sampled_from(["user_input", "thought", "model_output"]), min_size=1, max_size=8))
    def test_extract_interaction_outputs_ignores_non_model_output(step_types: list[str]):
        steps = []
        expected: str | None = None
        for idx, stype in enumerate(step_types):
            payload = f"img_{idx}"
            steps.append({"type": stype, "content": [{"type": "image", "mime_type": "image/png", "data": payload}]})
            if stype == "model_output":
                expected = payload
        out = studio_client.extract_interaction_outputs({"steps": steps}, media_types=("image",))
        last = out.last_media("image")
        assert (last.data if last is not None else None) == expected

    @given(raw=st.binary(max_size=160))
    def test_sniff_media_mime_never_crashes_on_arbitrary_bytes(raw: bytes):
        res_bytes = studio_media.sniff_media_mime(raw)
        res_ba = studio_media.sniff_media_mime(bytearray(raw))
        assert res_bytes == res_ba
        if res_bytes is not None:
            mime, kind = res_bytes
            assert "/" in mime
            assert kind in ("image", "video", "audio")

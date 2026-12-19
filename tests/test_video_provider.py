"""Tests for GeminiVideoGenProvider (Gemini Omni 1.2 Flash) in Hermes Gemini Studio."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

try:
    from hypothesis import given
    from hypothesis import strategies as st
except ImportError:  # pragma: no cover - optional dev dependency
    given = None  # type: ignore[assignment]
    st = None  # type: ignore[assignment]

from conftest import (
    b64_mp4,
    mp4_bytes,
    png_bytes,
    steps_body,
    studio_client,
    studio_media,
    studio_plugin,
    studio_video,
    write_config,
)


class TestVideoMetadataAndCapabilities:
    def test_identity_catalog_and_no_deprecated_models(self, video_provider):
        assert video_provider.name == "gemini"
        assert video_provider.display_name == "Google Gemini (Omni 1.2 Flash)"
        assert video_provider.default_model() == "gemini-omni-1.2-flash"

        models = video_provider.list_models()
        ids = {entry["id"] for entry in models}
        assert ids == {"gemini-omni-1.2-flash"}
        for model_id in ids:
            assert not model_id.startswith(("gemini-omni-1.1", "gemini-omni-flash-preview", "veo-"))

        caps = video_provider.capabilities()
        assert caps["aspect_ratios"] == ["16:9", "9:16"]
        assert caps["resolutions"] == ["360p", "720p", "1080p", "4k"]
        assert caps["min_duration"] == 3
        assert caps["max_duration"] == 15
        assert caps["audio_always_on"] is True
        assert caps["supports_audio"] is False
        assert caps["supports_end_image"] is True
        assert caps["max_reference_images"] == 6
        assert caps["max_reference_videos"] == 3
        assert isinstance(caps["video_input"], dict)
        assert caps["video_input"]["params"] == ["duration", "resolution"]
        assert "aspect_ratio" not in caps["video_input"]["params"]

    def test_capabilities_default_resolution_reflects_config(self, video_provider, tmp_path: Path):
        write_config(tmp_path, {"plugins": {"gemini-studio": {"video_resolution": "1080p"}}})
        assert video_provider.capabilities()["default_resolution"] == "1080p"

        schema = video_provider.get_setup_schema()
        assert schema["env_vars"][0]["key"] == "GEMINI_API_KEY"
        assert "GOOGLE_API_KEY" in schema["env_vars"][0]["aliases"]
        assert video_provider.is_available() is True

    def test_normalizers_handle_aliases_strings_and_booleans(self):
        assert studio_video.normalize_video_aspect_ratio("landscape") == "16:9"
        assert studio_video.normalize_video_aspect_ratio("PORTRAIT") == "9:16"
        assert studio_video.normalize_video_aspect_ratio("1:1") is None
        assert studio_video.normalize_video_duration("12s") == 12
        assert studio_video.normalize_video_duration("7") == 7
        assert studio_video.normalize_video_duration(True) is None
        assert studio_video.normalize_video_duration("abc") is None

    def test_video_model_resolution_and_isolation(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        # Foreign provider top-level video_gen.model is ignored
        write_config(tmp_path, {"video_gen": {"provider": "gemini", "model": "sora-2"}})
        assert studio_video.resolve_video_model()[0] == "gemini-omni-1.2-flash"

        # Plugin config takes precedence over legacy video_gen.gemini.model
        write_config(
            tmp_path,
            {
                "plugins": {"gemini-studio": {"video_model": "gemini-omni-1.5-flash"}},
                "video_gen": {"provider": "gemini", "gemini": {"model": "gemini-omni-1.2-flash"}},
            },
        )
        assert studio_video.resolve_video_model()[0] == "gemini-omni-1.5-flash"

        # Caller explicit gemini-* model passes through, foreign model ignored
        assert studio_video.resolve_video_model("gemini-omni-2.0-flash")[0] == "gemini-omni-2.0-flash"
        write_config(tmp_path, {})
        assert studio_video.resolve_video_model("kling-o3")[0] == "gemini-omni-1.2-flash"

        # Secret scope isolation for GEMINI_VIDEO_MODEL
        from agent.secret_scope import (
            reset_secret_scope,
            set_multiplex_active,
            set_secret_scope,
        )

        monkeypatch.setenv("GEMINI_VIDEO_MODEL", "gemini-omni-env")
        set_multiplex_active(True)
        try:
            tok = set_secret_scope({"GEMINI_VIDEO_MODEL": "gemini-omni-profile-a"})
            try:
                assert studio_video.resolve_video_model()[0] == "gemini-omni-profile-a"
            finally:
                reset_secret_scope(tok)

            tok = set_secret_scope({})
            try:
                assert studio_video.resolve_video_model()[0] == "gemini-omni-1.2-flash"
            finally:
                reset_secret_scope(tok)
        finally:
            set_multiplex_active(False)


class TestVideoGenerationWorkflows:
    def test_text_to_video_payload_and_response(self, video_provider):
        body = steps_body(b64=b64_mp4(), media_type="video", mime_type="video/mp4", text="Rendered clip")
        with patch.object(studio_client, "post_interaction", return_value=(body, None)) as mock_post:
            res = video_provider.generate(
                "A marble rolling down a glowing glass track",
                duration=12,
                aspect_ratio="9:16",
                resolution="1080p",
            )

        assert res["success"] is True
        assert res["modality"] == "text"
        assert res["duration"] == 12
        assert res["aspect_ratio"] == "9:16"
        assert res["resolution"] == "1080p"
        assert res["interaction_id"] == "int_test_1"
        assert res["request_id"] == "int_test_1"
        assert Path(res["video"]).read_bytes() == mp4_bytes()

        payload = mock_post.call_args.args[0]
        kwargs = mock_post.call_args.kwargs
        assert payload["model"] == "gemini-omni-1.2-flash"
        assert payload["background"] is True
        assert payload["input"] == "A marble rolling down a glowing glass track"
        assert payload["response_format"] == {
            "type": "video",
            "aspect_ratio": "9:16",
            "resolution": "1080p",
            "duration": "12s",
        }
        assert "generation_config" not in payload
        assert kwargs["use_beta"] is True
        assert kwargs["timeout"] == studio_video.VIDEO_EXTENDED_TIMEOUT

    def test_first_and_last_frame_transition_and_10s_cap(self, video_provider, tmp_path: Path):
        first = tmp_path / "start.png"
        last = tmp_path / "end.png"
        first.write_bytes(png_bytes())
        last.write_bytes(png_bytes())

        # >10s rejected before any API call
        too_long = video_provider.generate(
            "Transition from dawn to dusk",
            image_url=str(first),
            end_image_url=str(last),
            duration=12,
        )
        assert too_long["success"] is False
        assert too_long["error_type"] == "invalid_argument"
        assert "3–10s" in too_long["error"]

        # end_image_url without image_url rejected
        orphan_end = video_provider.generate("Transition", end_image_url=str(last))
        assert orphan_end["success"] is False
        assert orphan_end["error_type"] == "invalid_argument"

        # Valid 8s keyframe transition places [first, last, text] in input with no deprecated tags
        body = steps_body(b64=b64_mp4(), media_type="video", mime_type="video/mp4")
        with patch.object(studio_client, "post_interaction", return_value=(body, None)) as mock_post:
            res = video_provider.generate(
                "Smooth timelapse transition",
                image_url=str(first),
                end_image_url=str(last),
                duration=8,
            )

        assert res["success"] is True
        assert res["modality"] == "image"
        inp = mock_post.call_args.args[0]["input"]
        assert [part["type"] for part in inp] == ["image", "image", "text"]
        assert "<FIRST_FRAME>" not in inp[2]["text"]

    def test_reference_to_video_image_and_video_limits(self, video_provider, tmp_path: Path):
        img = tmp_path / "char.png"
        vid1 = tmp_path / "ref1.mp4"
        vid2 = tmp_path / "ref2.mp4"
        img.write_bytes(png_bytes())
        vid1.write_bytes(mp4_bytes())
        vid2.write_bytes(mp4_bytes())

        # >1 reference video on 11-15s rejected
        bad_r2v = video_provider.generate(
            "Cellist on stage",
            reference_video_urls=[str(vid1), str(vid2)],
            duration=12,
        )
        assert bad_r2v["success"] is False
        assert bad_r2v["error_type"] == "invalid_argument"
        assert "at most 1 reference video" in bad_r2v["error"]

        # Valid 10s R2V with image + 2 reference videos
        body = steps_body(b64=b64_mp4(), media_type="video", mime_type="video/mp4")
        with patch.object(studio_client, "post_interaction", return_value=(body, None)) as mock_post:
            res = video_provider.generate(
                "Cellist with reference camera movement",
                reference_image_urls=[str(img)],
                reference_video_urls=[str(vid1), str(vid2)],
                duration=10,
            )

        assert res["success"] is True
        inp = mock_post.call_args.args[0]["input"]
        assert [part["type"] for part in inp] == ["image", "video", "video", "text"]

    def test_video_edit_and_multi_turn_source_request_id(self, video_provider, tmp_path: Path):
        clip = tmp_path / "source.mp4"
        clip.write_bytes(mp4_bytes())

        body = steps_body(b64=b64_mp4(), media_type="video", mime_type="video/mp4")

        # Direct video_url edit uploads inline video bytes and does NOT force T2V config defaults
        write_config(
            tmp_path,
            {"plugins": {"gemini-studio": {"video_aspect_ratio": "9:16", "video_duration": 6, "video_resolution": "4k"}}},
        )
        with patch.object(studio_client, "post_interaction", return_value=(body, None)) as mock_post:
            res = video_provider.generate(
                "Make this video anime. Keep everything else the same.",
                video_url=str(clip),
            )
        assert res["success"] is True
        assert res["modality"] == "video"
        payload1 = mock_post.call_args.args[0]
        assert [part["type"] for part in payload1["input"]] == ["video", "text"]
        assert payload1["response_format"] == {"type": "video"}

        # Multi-turn edit with source_request_id uses previous_interaction_id without re-uploading bytes
        with (
            patch.object(studio_media, "load_media", side_effect=AssertionError("should not reload video")),
            patch.object(studio_client, "post_interaction", return_value=(body, None)) as mock_post,
        ):
            res2 = video_provider.generate(
                "Extend this video as snow starts falling.",
                video_url=str(clip),
                source_request_id="int_prev_77",
                duration=8,
            )
        assert res2["success"] is True
        payload2 = mock_post.call_args.args[0]
        assert payload2["previous_interaction_id"] == "int_prev_77"
        assert payload2["input"] == "Extend this video as snow starts falling."
        assert payload2["response_format"]["duration"] == "8s"

    def test_empty_video_edit_response_adds_regional_hint(self, video_provider, tmp_path: Path):
        clip = tmp_path / "source.mp4"
        clip.write_bytes(mp4_bytes())
        empty_body = {"id": "int_empty", "status": "completed", "steps": []}
        with patch.object(studio_client, "post_interaction", return_value=(empty_body, None)):
            res = video_provider.generate("Make it noir", video_url=str(clip))
        assert res["success"] is False
        assert res["error_type"] == "empty_response"
        assert "EEA" in res["error"]

    def test_uri_delivery_uses_origin_scoped_downloader(self, video_provider):
        uri_body = {
            "id": "int_uri_vid",
            "status": "completed",
            "steps": [
                {
                    "type": "model_output",
                    "content": [{"type": "video", "mime_type": "video/mp4", "uri": "https://example.test/v.mp4"}],
                }
            ],
        }
        with (
            patch.object(studio_client, "post_interaction", return_value=(uri_body, None)),
            patch.object(studio_media, "download_output_media_bytes", return_value=mp4_bytes()) as mock_dl,
        ):
            res = video_provider.generate("Ocean waves")
        assert res["success"] is True
        assert Path(res["video"]).read_bytes() == mp4_bytes()
        assert mock_dl.call_args.args == ("https://example.test/v.mp4",)
        assert mock_dl.call_args.kwargs["api_key"] == "test-gemini-key"
        assert mock_dl.call_args.kwargs["api_base"] == studio_client.DEFAULT_API_BASE

    def test_boundary_limits_and_error_paths(self, video_provider, tmp_path: Path):
        img = tmp_path / "img.png"
        vid = tmp_path / "vid.mp4"
        img.write_bytes(png_bytes())
        vid.write_bytes(mp4_bytes())

        # Out-of-bounds explicit durations rejected before billing
        assert video_provider.generate("Short", duration=2)["error_type"] == "invalid_argument"
        assert video_provider.generate("Long", duration=16)["error_type"] == "invalid_argument"

        # Exceeding max reference images (7 > 6) and reference videos (4 > 3) rejected
        assert video_provider.generate("Refs", reference_image_urls=[str(img)] * 7)["error_type"] == "invalid_argument"
        assert video_provider.generate("Refs", reference_video_urls=[str(vid)] * 4)["error_type"] == "invalid_argument"

        # Combining image_url with reference_image_urls rejected
        combo = video_provider.generate("Bad combo", image_url=str(img), reference_image_urls=[str(img)])
        assert combo["error_type"] == "invalid_argument"

        # Config-clamped duration (>15 -> 15; >10 on first+last frame -> 10)
        write_config(tmp_path, {"plugins": {"gemini-studio": {"video_duration": 25}}})
        body = steps_body(b64=b64_mp4(), media_type="video", mime_type="video/mp4")
        with patch.object(studio_client, "post_interaction", return_value=(body, None)) as mock_post:
            res_t2v = video_provider.generate("Clamped T2V")
            assert res_t2v["success"] is True
            assert mock_post.call_args.args[0]["response_format"]["duration"] == "15s"

            res_kf = video_provider.generate("Clamped KF", image_url=str(img), end_image_url=str(img))
            assert res_kf["success"] is True
            assert mock_post.call_args.args[0]["response_format"]["duration"] == "10s"

        # Uppercase "4K" on video_url edit normalizes cleanly to "4k"
        with patch.object(studio_client, "post_interaction", return_value=(body, None)) as mock_post:
            res_edit_4k = video_provider.generate("Upscale edit", video_url=str(vid), resolution="4K", duration=8)
            assert res_edit_4k["success"] is True
            assert mock_post.call_args.args[0]["response_format"] == {
                "type": "video",
                "resolution": "4k",
                "duration": "8s",
            }

        # Transport error, failed status, and disk IO error all surface cleanly
        fail = studio_client.HttpFailure("Gemini video generation timed out (600s)", "timeout")
        with patch.object(studio_client, "post_interaction", return_value=(None, fail)):
            assert video_provider.generate("Slow")["error_type"] == "timeout"

        failed_body = steps_body(status="failed", error={"message": "Policy block"})
        with patch.object(studio_client, "post_interaction", return_value=(failed_body, None)):
            res_failed = video_provider.generate("Blocked")
            assert res_failed["error_type"] == "api_error"
            assert "Policy block" in res_failed["error"]

        with (
            patch.object(studio_client, "post_interaction", return_value=(body, None)),
            patch.object(studio_video, "save_b64_video", side_effect=OSError("no space")),
        ):
            res_io = video_provider.generate("Disk full")
            assert res_io["error_type"] == "io_error"
            assert "no space" in res_io["error"]

    def test_missing_prompt_non_string_and_auth(self):
        p = studio_plugin.GeminiVideoGenProvider()
        assert p.generate("   ")["error_type"] == "invalid_argument"
        assert p.generate(123)["error_type"] == "invalid_argument"  # type: ignore[arg-type]
        assert p.generate("A sunset")["error_type"] == "auth_required"

    def test_real_localhost_http_roundtrip(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        captured: dict[str, Any] = {}

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                captured["path"] = self.path
                captured["api_key"] = self.headers.get("x-goog-api-key")
                captured["api_revision"] = self.headers.get("Api-Revision")
                captured["body"] = json.loads(self.rfile.read(length).decode("utf-8"))
                resp = json.dumps(steps_body(b64=b64_mp4(), media_type="video", mime_type="video/mp4")).encode("utf-8")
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
                            "video_resolution": "4k",
                            "video_aspect_ratio": "9:16",
                            "video_duration": 6,
                        }
                    }
                },
            )
            monkeypatch.setenv("GEMINI_API_KEY", "vid-e2e-key")
            monkeypatch.setenv("GEMINI_BASE_URL", f"http://127.0.0.1:{port}")

            p = studio_plugin.GeminiVideoGenProvider()
            res = p.generate("A macro dewdrop on a fern leaf")
            assert res["success"] is True
            assert Path(res["video"]).read_bytes() == mp4_bytes()
            assert captured["path"] == "/v1beta/interactions"
            assert captured["api_key"] == "vid-e2e-key"
            assert captured["body"]["model"] == "gemini-omni-1.2-flash"
            assert captured["body"]["background"] is True
            assert captured["body"]["response_format"] == {
                "type": "video",
                "aspect_ratio": "9:16",
                "resolution": "4k",
                "duration": "6s",
            }
        finally:
            server.shutdown()
            server.server_close()

    def test_store_opt_out_omits_background_flag(self, video_provider, tmp_path: Path):
        write_config(tmp_path, {"plugins": {"gemini-studio": {"store": False}}})
        body = steps_body(b64=b64_mp4(), media_type="video", mime_type="video/mp4")
        with patch.object(studio_client, "post_interaction", return_value=(body, None)) as mock_post:
            res = video_provider.generate("Privacy opt-out clip")
        assert res["success"] is True
        payload = mock_post.call_args.args[0]
        assert payload["store"] is False
        assert "background" not in payload

    def test_store_opt_out_refuses_source_request_id_before_network(
        self, video_provider, tmp_path: Path
    ):
        clip = tmp_path / "source.mp4"
        clip.write_bytes(mp4_bytes())
        write_config(tmp_path, {"plugins": {"gemini-studio": {"store": False}}})

        with (
            patch.object(
                studio_media,
                "load_media",
                side_effect=AssertionError("must not load media when continuation is refused"),
            ),
            patch.object(
                studio_client,
                "post_interaction",
                side_effect=AssertionError("must not call API when store=false and continuation requested"),
            ),
        ):
            res = video_provider.generate(
                "Extend this video by 5 seconds",
                video_url=str(clip),
                source_request_id="int_prev_77",
                duration=5,
            )

        assert res["success"] is False
        assert res["error_type"] == "invalid_argument"
        assert "store=false" in res["error"]
        assert "55 days" in res["error"]

        with pytest.raises(ValueError, match="store=False"):
            studio_video._build_video_request_payload(
                model_id="gemini-omni-1.2-flash",
                prompt="Extend",
                media_parts=[],
                aspect_ratio=None,
                resolution=None,
                duration=5,
                previous_interaction_id="int_prev_77",
                store_opt_out=True,
            )

    def test_background_polling_localhost_http_e2e(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        events: list[tuple[str, str]] = []
        poll_count = {"n": 0}

        class _PollingHandler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                req_body = json.loads(self.rfile.read(length).decode("utf-8"))
                events.append(("POST", self.path))
                assert req_body["background"] is True
                resp = json.dumps({"id": "int_bg_42", "status": "in_progress"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

            def do_GET(self):
                events.append(("GET", self.path))
                assert self.headers.get("x-goog-api-key") == "vid-poll-key"
                poll_count["n"] += 1
                if poll_count["n"] == 1:
                    payload = {"id": "int_bg_42", "status": "in_progress"}
                else:
                    payload = steps_body(
                        b64=b64_mp4(),
                        media_type="video",
                        mime_type="video/mp4",
                    )
                    payload["id"] = "int_bg_42"
                resp = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

            def log_message(self, format, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), _PollingHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            port = server.server_address[1]
            monkeypatch.setenv("GEMINI_API_KEY", "vid-poll-key")
            monkeypatch.setenv("GEMINI_BASE_URL", f"http://127.0.0.1:{port}")
            monkeypatch.setattr(studio_video, "VIDEO_POLL_INTERVAL", 0.0)

            p = studio_plugin.GeminiVideoGenProvider()
            res = p.generate("Async 1080p studio shot", resolution="1080p", duration=8)
            assert res["success"] is True
            assert res["interaction_id"] == "int_bg_42"
            assert Path(res["video"]).read_bytes() == mp4_bytes()
            assert events == [
                ("POST", "/v1beta/interactions"),
                ("GET", "/v1beta/interactions/int_bg_42"),
                ("GET", "/v1beta/interactions/int_bg_42"),
            ]
        finally:
            server.shutdown()
            server.server_close()

    def test_background_polling_error_and_timeout_paths(self, video_provider, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(studio_video, "VIDEO_POLL_INTERVAL", 0.0)

        # Missing interaction id while in_progress
        with patch.object(studio_client, "post_interaction", return_value=({"status": "in_progress"}, None)):
            res_no_id = video_provider.generate("Missing id")
        assert res_no_id["success"] is False
        assert res_no_id["error_type"] == "invalid_response"

        # Poll returns failed status
        with (
            patch.object(
                studio_client,
                "post_interaction",
                return_value=({"id": "int_fail_1", "status": "queued"}, None),
            ),
            patch.object(
                studio_client,
                "get_interaction",
                return_value=(steps_body(status="failed", error={"message": "Render aborted"}), None),
            ),
        ):
            res_failed = video_provider.generate("Fails mid-render")
        assert res_failed["success"] is False
        assert res_failed["error_type"] == "api_error"
        assert "Render aborted" in res_failed["error"]

        # Poll transport error surfaces cleanly
        poll_err = studio_client.HttpFailure("Poll network reset", "network_error")
        with (
            patch.object(
                studio_client,
                "post_interaction",
                return_value=({"id": "int_err_1", "status": "in_progress"}, None),
            ),
            patch.object(studio_client, "get_interaction", return_value=(None, poll_err)),
        ):
            res_err = video_provider.generate("Poll fails")
        assert res_err["success"] is False
        assert res_err["error_type"] == "network_error"

        # Deadline timeout stops polling cleanly
        monkeypatch.setattr(studio_video, "VIDEO_TIMEOUT", (20, 0))
        with patch.object(
            studio_client,
            "post_interaction",
            return_value=({"id": "int_slow_1", "status": "in_progress"}, None),
        ):
            res_to = video_provider.generate("Never completes")
        assert res_to["success"] is False
        assert res_to["error_type"] == "timeout"
        assert "int_slow_1" in res_to["error"]


if given is not None and st is not None:

    @given(raw=st.text(max_size=16))
    def test_normalize_video_resolution_invariants(raw: str):
        res = studio_video.normalize_video_resolution(raw)
        assert res in (None, "360p", "720p", "1080p", "4k")

    @given(raw=st.one_of(st.integers(min_value=-50, max_value=100), st.text(max_size=8), st.booleans()))
    def test_normalize_video_duration_never_accepts_booleans(raw):
        parsed = studio_video.normalize_video_duration(raw)
        if isinstance(raw, bool):
            assert parsed is None
        else:
            assert parsed is None or isinstance(parsed, int)

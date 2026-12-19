"""Tests for gemini_music_generate (Lyria 4, Lyria 3.5, Lyria 3 Clip) in Hermes Gemini Studio."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from conftest import (
    b64_mp3,
    b64_wav,
    mp3_bytes,
    png_bytes,
    steps_body,
    studio_client,
    studio_media,
    studio_music,
    wav_bytes,
    write_config,
)


class TestMusicAvailabilityAndResolution:
    def test_availability_and_no_deprecated_models(self, monkeypatch: pytest.MonkeyPatch):
        assert studio_music.is_music_available() is False
        monkeypatch.setenv("GOOGLE_API_KEY", "g-music-key")
        assert studio_music.is_music_available() is True

        for model_id in studio_music._MODELS:
            assert model_id not in ("lyria-realtime-exp", "lyria-3-pro-preview")

    def test_music_model_resolution_precedence(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        assert studio_music.resolve_music_model()[0] == "lyria-4"

        write_config(tmp_path, {"plugins": {"gemini-studio": {"music_model": "lyria-3.5"}}})
        assert studio_music.resolve_music_model()[0] == "lyria-3.5"

        monkeypatch.setenv("GEMINI_MUSIC_MODEL", "lyria-3-clip-preview")
        assert studio_music.resolve_music_model()[0] == "lyria-3-clip-preview"

        model_id, _meta, explicit = studio_music.resolve_music_model("lyria-4")
        assert model_id == "lyria-4"
        assert explicit is True

        future_id, _fmeta, future_explicit = studio_music.resolve_music_model("lyria-5-preview")
        assert future_id == "lyria-5-preview"
        assert future_explicit is True


class TestMusicGenerationAndRouting:
    def test_lyria4_default_mp3_uses_v1beta_and_300s_timeout(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("GEMINI_API_KEY", "music-key")
        body = steps_body(
            b64=b64_mp3(),
            media_type="audio",
            mime_type="audio/mpeg",
            text="[Verse 1]\nNeon skyline glowing bright",
        )
        with patch.object(studio_client, "post_interaction", return_value=(body, None)) as mock_post:
            res = studio_music.generate_music("Nostalgic 112 BPM synthwave pop track")

        assert res["success"] is True
        assert res["model"] == "lyria-4"
        assert res["format"] == "mp3"
        assert res["interaction_id"] == "int_test_1"
        assert "Neon skyline" in res["lyrics"]
        saved = Path(res["audio"])
        assert saved.suffix == ".mp3"
        assert saved.read_bytes() == mp3_bytes()
        assert "cache/generated/music" in saved.as_posix()

        payload = mock_post.call_args.args[0]
        kwargs = mock_post.call_args.kwargs
        assert kwargs["use_beta"] is True
        assert kwargs["timeout"] == (20, 300)
        assert payload == {
            "model": "lyria-4",
            "input": "Nostalgic 112 BPM synthwave pop track",
        }
        # Never attach unsupported fields to Lyria requests
        assert "system_instruction" not in payload
        assert "generation_config" not in payload
        assert "tools" not in payload

    def test_lyria4_wav_and_multi_turn_previous_interaction_id(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setenv("GEMINI_API_KEY", "music-key")
        body = steps_body(b64=b64_wav(), media_type="audio", mime_type="audio/wav")

        with patch.object(studio_client, "post_interaction", return_value=(body, None)) as mock_post:
            res = studio_music.generate_music(
                "Replace synth lead between 0:40 and 0:55 with an electric guitar solo",
                output_format="wav",
                previous_interaction_id="int_song_1",
            )

        assert res["success"] is True
        assert res["format"] == "wav"
        assert Path(res["audio"]).read_bytes() == wav_bytes()
        payload = mock_post.call_args.args[0]
        assert payload["response_format"] == {"type": "audio", "mime_type": "audio/wav"}
        assert payload["previous_interaction_id"] == "int_song_1"
        assert "store" not in payload

    def test_store_opt_out_refuses_previous_interaction_id_before_network(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setenv("GEMINI_API_KEY", "music-key")
        write_config(tmp_path, {"plugins": {"gemini-studio": {"store": False}}})

        with patch.object(
            studio_client,
            "post_interaction",
            side_effect=AssertionError("must not call API when store=false and continuation requested"),
        ):
            res = studio_music.generate_music(
                "Replace synth lead with acoustic guitar",
                output_format="wav",
                previous_interaction_id="int_song_1",
            )

        assert res["success"] is False
        assert res["error_type"] == "invalid_argument"
        assert "store=false" in res["error"]
        assert "55 days" in res["error"]

        with pytest.raises(ValueError, match="store=False"):
            studio_music._build_music_request_payload(
                model_id="lyria-4",
                prompt="Edit",
                media_parts=[],
                output_format="mp3",
                previous_interaction_id="int_song_1",
                store_opt_out=True,
            )

    def test_image_to_music_auto_routes_from_lyria4_and_rejects_explicit_lyria4(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setenv("GEMINI_API_KEY", "music-key")
        img = tmp_path / "album_cover.png"
        img.write_bytes(png_bytes())

        # Explicit model="lyria-4" + image_urls fails fast
        rejected = studio_music.generate_music("Score this painting", model="lyria-4", image_urls=[str(img)])
        assert rejected["success"] is False
        assert rejected["error_type"] == "invalid_argument"
        assert "lyria-3.5" in rejected["error"]

        # Default (implicit lyria-4) auto-routes to lyria-3.5 cleanly
        body = steps_body(b64=b64_mp3(), media_type="audio", mime_type="audio/mpeg")
        with patch.object(studio_client, "post_interaction", return_value=(body, None)) as mock_post:
            res = studio_music.generate_music("Score this painting", image_urls=[str(img)])
        assert res["success"] is True
        assert res["model"] == "lyria-3.5"
        assert res["routed_from"] == "lyria-4"
        payload = mock_post.call_args.args[0]
        assert payload["model"] == "lyria-3.5"
        assert [p["type"] for p in payload["input"]] == ["text", "image"]

    def test_instrumental_audio_ref_validation_and_format_guards(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setenv("GEMINI_API_KEY", "music-key")
        wav_ref = tmp_path / "riff.wav"
        wav_ref.write_bytes(wav_bytes())
        flac_ref = tmp_path / "riff.flac"
        flac_ref.write_bytes(b"fLaC\x00\x00\x00\x22\x10\x00\x10\x00")
        img = tmp_path / "cover.png"
        img.write_bytes(png_bytes())

        # Combining audio_url and image_urls rejected
        combo = studio_music.generate_music("Remix", audio_url=str(wav_ref), image_urls=[str(img)])
        assert combo["success"] is False
        assert combo["error_type"] == "invalid_argument"

        # Non-WAV/MP3 audio (FLAC) rejected for Lyria 4
        bad_mime = studio_music.generate_music("Arrange this riff", audio_url=str(flac_ref))
        assert bad_mime["success"] is False
        assert bad_mime["error_type"] == "invalid_audio_input"
        assert "WAV or MP3" in bad_mime["error"]

        # audio_url rejected on lyria-3.5
        bad_model = studio_music.generate_music("Arrange", model="lyria-3.5", audio_url=str(wav_ref))
        assert bad_model["success"] is False
        assert bad_model["error_type"] == "invalid_argument"

        # WAV output rejected on lyria-3-clip-preview
        bad_wav = studio_music.generate_music("8-bit loop", model="lyria-3-clip-preview", output_format="wav")
        assert bad_wav["success"] is False
        assert bad_wav["error_type"] == "invalid_argument"

        # Valid Lyria 4 instrumental WAV reference succeeds
        body = steps_body(b64=b64_mp3(), media_type="audio", mime_type="audio/mpeg")
        with patch.object(studio_client, "post_interaction", return_value=(body, None)) as mock_post:
            res = studio_music.generate_music("Build a cinematic orchestra around this motif", audio_url=str(wav_ref))
        assert res["success"] is True
        inp = mock_post.call_args.args[0]["input"]
        assert [p["type"] for p in inp] == ["text", "audio"]
        assert inp[1]["mime_type"] == "audio/wav"

    def test_handler_json_and_localhost_v1beta_roundtrip(self, monkeypatch: pytest.MonkeyPatch):
        captured: dict[str, Any] = {}

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                captured["path"] = self.path
                captured["api_key"] = self.headers.get("x-goog-api-key")
                captured["api_revision"] = self.headers.get("Api-Revision")
                captured["body"] = json.loads(self.rfile.read(length).decode("utf-8"))
                resp = json.dumps(
                    steps_body(
                        b64=b64_wav(),
                        media_type="audio",
                        mime_type="audio/wav",
                        text="Instrumental acoustic ballad",
                    )
                ).encode("utf-8")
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
            monkeypatch.setenv("GEMINI_API_KEY", "lyria-e2e-key")
            monkeypatch.setenv("GEMINI_BASE_URL", f"http://127.0.0.1:{port}")

            raw_json = studio_music.handle_music_generate(
                {"prompt": "Warm acoustic guitar ballad", "output_format": "wav"}
            )
            parsed = json.loads(raw_json)
            assert parsed["success"] is True
            assert parsed["format"] == "wav"
            assert Path(parsed["audio"]).read_bytes() == wav_bytes()
            assert captured["path"] == "/v1beta/interactions"
            assert captured["api_key"] == "lyria-e2e-key"
            assert captured["api_revision"] == studio_client.API_REVISION
            assert captured["body"]["model"] == "lyria-4"
            assert captured["body"]["response_format"] == {"type": "audio", "mime_type": "audio/wav"}
        finally:
            server.shutdown()
            server.server_close()

    def test_config_default_wav_downgrades_on_clip_model_and_non_string_format_rejected(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setenv("GEMINI_API_KEY", "music-key")
        write_config(tmp_path, {"plugins": {"gemini-studio": {"music_format": "wav"}}})

        # Non-string output_format fails fast instead of falling back
        bad_type = studio_music.generate_music("Ambient drone", output_format=123)  # type: ignore[arg-type]
        assert bad_type["success"] is False
        assert bad_type["error_type"] == "invalid_argument"

        # Config default 'wav' gracefully downgrades to 'mp3' on lyria-3-clip-preview
        body = steps_body(b64=b64_mp3(), media_type="audio", mime_type="audio/mpeg")
        with patch.object(studio_client, "post_interaction", return_value=(body, None)) as mock_post:
            res = studio_music.generate_music("30s lo-fi loop", model="lyria-3-clip-preview")
        assert res["success"] is True
        assert res["format"] == "mp3"
        assert "response_format" not in mock_post.call_args.args[0]

    def test_uri_audio_output_downloads_and_saves_atomically(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("GEMINI_API_KEY", "music-key")
        uri_body = {
            "id": "int_audio_uri",
            "status": "completed",
            "steps": [
                {
                    "type": "model_output",
                    "content": [{"type": "audio", "mime_type": "audio/wav", "uri": "https://example.test/song.wav"}],
                }
            ],
        }
        with (
            patch.object(studio_client, "post_interaction", return_value=(uri_body, None)),
            patch.object(studio_media, "download_output_media_bytes", return_value=wav_bytes()) as mock_dl,
        ):
            res = studio_music.generate_music("5-minute orchestral symphony", output_format="wav")
        assert res["success"] is True
        assert res["format"] == "wav"
        assert Path(res["audio"]).read_bytes() == wav_bytes()
        assert mock_dl.call_args.args == ("https://example.test/song.wav",)

    def test_deprecated_and_malformed_arguments_fail_fast(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("GEMINI_API_KEY", "music-key")
        img = tmp_path / "art.png"
        img.write_bytes(png_bytes())

        for retired in ("lyria-realtime-exp", "lyria-3-pro-preview"):
            res = studio_music.generate_music("Techno beat", model=retired)
            assert res["success"] is False
            assert res["error_type"] == "invalid_argument"
            assert "retired/deprecated" in res["error"]

        # Retired models configured via env var or config.yaml also fail fast before any network call
        monkeypatch.setenv("GEMINI_MUSIC_MODEL", "lyria-3-pro-preview")
        env_retired = studio_music.generate_music("Techno beat")
        assert env_retired["success"] is False
        assert env_retired["error_type"] == "invalid_argument"
        assert "retired/deprecated" in env_retired["error"]
        monkeypatch.delenv("GEMINI_MUSIC_MODEL")

        write_config(tmp_path, {"plugins": {"gemini-studio": {"music_model": "lyria-realtime-exp"}}})
        cfg_retired = studio_music.generate_music("Techno beat")
        assert cfg_retired["success"] is False
        assert cfg_retired["error_type"] == "invalid_argument"
        assert "retired/deprecated" in cfg_retired["error"]
        write_config(tmp_path, {})

        assert studio_music.generate_music("Jazz", model="gpt-4")["error_type"] == "invalid_argument"
        assert studio_music.generate_music("Jazz", model=123)["error_type"] == "invalid_argument"  # type: ignore[arg-type]
        assert studio_music.generate_music("Jazz", audio_url="   ")["error_type"] == "invalid_argument"
        assert studio_music.generate_music("Jazz", previous_interaction_id=" ")["error_type"] == "invalid_argument"

        combo_prev = studio_music.generate_music(
            "Edit with cover art",
            image_urls=[str(img)],
            previous_interaction_id="int_prev_1",
        )
        assert combo_prev["success"] is False
        assert combo_prev["error_type"] == "invalid_argument"
        assert "previous_interaction_id" in combo_prev["error"]

    def test_atomic_save_cleanup_error_paths_and_image_list_limits(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setenv("GEMINI_API_KEY", "music-key")
        img = tmp_path / "c.png"
        img.write_bytes(png_bytes())

        # >10 images, blank item, and non-list image_urls rejected fast
        assert studio_music.generate_music("Score", image_urls=[str(img)] * 11)["error_type"] == "invalid_argument"
        assert studio_music.generate_music("Score", image_urls=[""])["error_type"] == "invalid_argument"
        assert studio_music.generate_music("Score", image_urls=123)["error_type"] == "invalid_argument"  # type: ignore[arg-type]

        # store: false is forwarded on fresh song generation
        write_config(tmp_path, {"plugins": {"gemini-studio": {"store": False}}})
        body = steps_body(b64=b64_mp3(), media_type="audio", mime_type="audio/mpeg")
        with patch.object(studio_client, "post_interaction", return_value=(body, None)) as mock_post:
            res_no_store = studio_music.generate_music("Fresh track")
        assert res_no_store["success"] is True
        assert mock_post.call_args.args[0]["store"] is False

        # Atomic temp file is cleaned up if os.replace raises OSError
        music_dir = tmp_path / "cache" / "generated" / "music"
        with (
            patch.object(studio_client, "post_interaction", return_value=(body, None)),
            patch("os.replace", side_effect=OSError("rename failed")),
        ):
            res_io = studio_music.generate_music("Failing write")
        assert res_io["success"] is False
        assert res_io["error_type"] == "io_error"
        assert list(music_dir.glob(".gemini_music_*")) == []

        # Transport error, failed status, text-only response, and non-dict handler args
        fail = studio_client.HttpFailure("Gemini music generation timed out (300s)", "timeout")
        with patch.object(studio_client, "post_interaction", return_value=(None, fail)):
            assert studio_music.generate_music("Timeout track")["error_type"] == "timeout"

        failed_body = steps_body(status="failed", error={"message": "PROHIBITED_CONTENT"})
        with patch.object(studio_client, "post_interaction", return_value=(failed_body, None)):
            res_failed = studio_music.generate_music("Vocal upload fail")
            assert res_failed["error_type"] == "api_error"
            assert "PROHIBITED_CONTENT" in res_failed["error"]

        with patch.object(studio_client, "post_interaction", return_value=(steps_body(text="No audio"), None)):
            assert studio_music.generate_music("Empty")["error_type"] == "empty_response"

        parsed_non_dict = json.loads(studio_music.handle_music_generate(None))  # type: ignore[arg-type]
        assert parsed_non_dict["success"] is False
        assert parsed_non_dict["error_type"] == "invalid_argument"

    def test_missing_prompt_non_string_and_auth(self):
        assert studio_music.generate_music("  ")["error_type"] == "invalid_argument"
        assert studio_music.generate_music(123)["error_type"] == "invalid_argument"  # type: ignore[arg-type]
        assert studio_music.generate_music("Jazz trio")["error_type"] == "auth_required"

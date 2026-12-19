"""Google Gemini (Lyria 4, Lyria 3.5, Lyria 3 Clip) music generation tool for Hermes Gemini Studio.

Uses the shared Interactions API core (:mod:`._client`) and bounded multimedia
loader (:mod:`._media`) on ``POST /v1beta/interactions`` (all Lyria models are
``v1beta``-only; ``/v1/interactions`` returns HTTP 404).

Key capabilities & guardrails:
- ``lyria-4`` (default, paid tier): 48 kHz stereo full-length songs (~45s–5 min),
  MP3 default or uncompressed WAV (``response_format={"type": "audio", "mime_type": "audio/wav"}``),
  purely instrumental WAV/MP3 audio reference (``audio_url``), and multi-turn editing
  (inpainting, outpainting, lyric & single-stem edits) via ``previous_interaction_id``.
- ``lyria-3.5``: 44.1 kHz stereo full-length songs (up to ~3 min), MP3 or WAV,
  image-to-music (up to 10 images). Automatically selected when ``image_urls`` are
  provided and no model was explicitly forced.
- ``lyria-3-clip-preview``: 30-second 44.1 kHz stereo clips/loops (MP3), text or images.
- Zero deprecated models (``lyria-realtime-exp`` and ``lyria-3-pro-preview`` are never used).
"""

from __future__ import annotations

import base64
import binascii
import contextlib
import json
import logging
import os
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, NamedTuple

from hermes_constants import get_hermes_home

from . import _client, _media

logger = logging.getLogger(__name__)

TOOL_NAME = "gemini_music_generate"
TOOLSET_NAME = "music_generation"
MODEL_ENV = "GEMINI_MUSIC_MODEL"

DEFAULT_MODEL = "lyria-4"
IMAGE_TO_MUSIC_MODEL = "lyria-3.5"
CLIP_MODEL = "lyria-3-clip-preview"

MUSIC_TIMEOUT: tuple[int, int] = (20, 300)
MAX_AUDIO_REF_BYTES = 20 * 1024 * 1024
MAX_IMAGE_REFS = 10

_VALID_OUTPUT_FORMATS = frozenset({"mp3", "wav"})
_LYRIA4_AUDIO_REF_MIMES = frozenset({"audio/mpeg", "audio/wav", "audio/x-wav"})
_DEPRECATED_MODELS = frozenset({"lyria-realtime-exp", "lyria-3-pro-preview"})

_MODELS: dict[str, dict[str, Any]] = {
    "lyria-4": {
        "display": "Lyria 4 (Paid Tier)",
        "supports_images": False,
        "supports_audio_ref": True,
        "supports_wav": True,
        "supports_multi_turn": True,
    },
    "lyria-3.5": {
        "display": "Lyria 3.5",
        "supports_images": True,
        "supports_audio_ref": False,
        "supports_wav": True,
        "supports_multi_turn": False,
    },
    "lyria-3-clip-preview": {
        "display": "Lyria 3 Clip Preview (30s)",
        "supports_images": True,
        "supports_audio_ref": False,
        "supports_wav": False,
        "supports_multi_turn": False,
    },
}

MUSIC_TOOL_DESCRIPTION = (
    "Generate or edit music tracks with Google Gemini Lyria (Lyria 4 flagship 48 kHz stereo "
    "songs ~45s–5 min, Lyria 3.5 for image-to-music, or Lyria 3 Clip for 30s loops) via the "
    "Gemini Interactions API. Generation blocks for ~30–120s until ready. Returns the saved "
    "absolute file path in the `audio` field (.mp3 or .wav) — reference or attach it in your "
    "response using the current platform's file-delivery convention — along with generated "
    "lyrics/song plan and `interaction_id` for multi-turn Lyria 4 edits (inpainting, "
    "outpainting, lyric updates, or single-stem edits via previous_interaction_id). Write the "
    "prompt in the target language for non-English vocals, or specify 'instrumental only, no "
    "vocals'. Audio references (audio_url) on Lyria 4 must be purely instrumental WAV or MP3 "
    "clips (>=3s, <=5 min); vocals/speech in audio_url are rejected by the API."
)

MUSIC_TOOL_SCHEMA: dict[str, Any] = {
    "name": TOOL_NAME,
    "description": MUSIC_TOOL_DESCRIPTION,
    "parameters": {
        "type": "object",
        "properties": {
            "prompt": {
                "type": "string",
                "description": (
                    "Musical description: genre, mood, BPM, key, instruments, duration/structure, "
                    "vocals/lyrics (write in the target language, or 'instrumental only, no "
                    "vocals'), or edit instruction when passing previous_interaction_id."
                ),
            },
            "model": {
                "type": "string",
                "enum": ["lyria-4", "lyria-3.5", "lyria-3-clip-preview"],
                "description": (
                    "Optional Lyria model override — omit unless the user specifically requests "
                    "another model so the configured default (lyria-4) is respected. Automatically "
                    "routes to lyria-3.5 when image_urls are passed and model is omitted."
                ),
            },
            "output_format": {
                "type": "string",
                "enum": ["mp3", "wav"],
                "description": (
                    "Output audio format: 'mp3' (default) or uncompressed 'wav' "
                    "(supported on lyria-4 and lyria-3.5)."
                ),
            },
            "audio_url": {
                "type": "string",
                "description": (
                    "Optional purely instrumental WAV or MP3 reference clip (>=3s, <=5 min, "
                    "<=20MB) for Lyria 4 style conditioning or arrangement: local file path, "
                    "HTTPS URL, or base64 data: URL. Do not upload vocal tracks. Cannot be "
                    "combined with image_urls."
                ),
            },
            "image_urls": {
                "type": "array",
                "items": {"type": "string"},
                "maxItems": MAX_IMAGE_REFS,
                "description": (
                    "Optional reference images (up to 10; local paths, HTTPS URLs, or data: "
                    "URLs) for image-to-music on lyria-3.5 or lyria-3-clip-preview "
                    "(not supported on lyria-4). Cannot be combined with audio_url or "
                    "previous_interaction_id."
                ),
            },
            "previous_interaction_id": {
                "type": "string",
                "description": (
                    "Previous Lyria 4 interaction_id for multi-turn localized inpainting, "
                    "outpainting, lyric edits, or single-stem edits. Cannot be combined with "
                    "image_urls."
                ),
            },
        },
        "required": ["prompt"],
    },
}


def is_music_available() -> bool:
    """Return True when a Gemini API key is available in the active secret scope."""
    return bool(_client.resolve_api_key())


def resolve_music_model(caller_model: str | None = None) -> tuple[str, dict[str, Any], bool]:
    """Resolve ``(model_id, meta, explicit_caller)`` for Lyria music generation.

    Precedence:
    1. ``caller_model`` argument (known catalog model, or explicit ``lyria-*`` passthrough)
    2. ``GEMINI_MUSIC_MODEL`` env var from active secret scope
    3. ``plugins.gemini-studio.music_model`` in ``config.yaml``
    4. :data:`DEFAULT_MODEL` (``"lyria-4"``)
    """
    if isinstance(caller_model, str) and caller_model.strip():
        chosen = caller_model.strip()
        if chosen in _MODELS:
            return chosen, _MODELS[chosen], True
        if chosen.startswith("lyria-"):
            return (
                chosen,
                {
                    "display": chosen,
                    "supports_images": True,
                    "supports_audio_ref": True,
                    "supports_wav": True,
                    "supports_multi_turn": True,
                },
                True,
            )

    env_override = _client.get_secret_str(MODEL_ENV).strip()
    if env_override:
        if env_override in _MODELS:
            return env_override, _MODELS[env_override], False
        if env_override.startswith("lyria-"):
            return (
                env_override,
                {
                    "display": env_override,
                    "supports_images": True,
                    "supports_audio_ref": True,
                    "supports_wav": True,
                    "supports_multi_turn": True,
                },
                False,
            )

    plugin_cfg = _client.load_plugin_config()
    cfg_model = plugin_cfg.get("music_model")
    if isinstance(cfg_model, str) and cfg_model.strip():
        chosen = cfg_model.strip()
        if chosen in _MODELS:
            return chosen, _MODELS[chosen], False
        if chosen.startswith("lyria-"):
            return (
                chosen,
                {
                    "display": chosen,
                    "supports_images": True,
                    "supports_audio_ref": True,
                    "supports_wav": True,
                    "supports_multi_turn": True,
                },
                False,
            )

    return DEFAULT_MODEL, _MODELS[DEFAULT_MODEL], False


def _normalize_output_format(
    value: Any,
    plugin_cfg: dict[str, Any],
) -> tuple[str, bool, str | None]:
    """Resolve ``(format, is_explicit, error)`` for music output format."""
    if value is not None:
        if not isinstance(value, str) or not value.strip():
            return "mp3", True, "output_format must be 'mp3' or 'wav'"
        cleaned = value.strip().lower()
        if cleaned not in _VALID_OUTPUT_FORMATS:
            return "mp3", True, "output_format must be 'mp3' or 'wav'"
        return cleaned, True, None

    cfg_fmt = plugin_cfg.get("music_format")
    if isinstance(cfg_fmt, str) and cfg_fmt.strip().lower() in _VALID_OUTPUT_FORMATS:
        return cfg_fmt.strip().lower(), False, None
    return "mp3", False, None


def _normalize_image_urls(value: Any) -> tuple[list[str], str | None]:
    if value is None:
        return [], None
    if isinstance(value, str):
        cleaned = value.strip()
        return ([cleaned] if cleaned else []), (None if cleaned else "image_urls entries must be non-empty strings")
    if not isinstance(value, (list, tuple)):
        return [], f"image_urls must be a list of URLs or file paths, not {type(value).__name__}"
    items: list[str] = []
    for idx, entry in enumerate(value):
        if not isinstance(entry, str) or not entry.strip():
            return [], f"image_urls[{idx}] must be a non-empty string"
        items.append(entry.strip())
    if len(items) > MAX_IMAGE_REFS:
        return [], f"Lyria supports at most {MAX_IMAGE_REFS} reference images (got {len(items)})"
    return items, None


def _save_raw_audio(raw: bytes, *, extension: str = "mp3") -> Path:
    """Write raw audio bytes atomically into ``$HERMES_HOME/cache/generated/music/``."""
    if not raw:
        raise ValueError("Audio payload is empty")

    out_dir = Path(get_hermes_home()) / "cache" / "generated" / "music"
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_ext = (extension or "mp3").strip().lower().lstrip(".") or "mp3"
    filename = f"gemini_music_{int(time.time())}_{uuid.uuid4().hex[:8]}.{safe_ext}"
    dest = out_dir / filename

    fd, tmp_path = tempfile.mkstemp(prefix=".gemini_music_", suffix=f".{safe_ext}", dir=str(out_dir))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(raw)
        os.replace(tmp_path, dest)
    except Exception:
        with contextlib.suppress(OSError):
            os.unlink(tmp_path)
        raise
    return dest


def _save_b64_audio(b64_data: str, *, extension: str = "mp3") -> Path:
    """Decode base64 audio bytes atomically into ``$HERMES_HOME/cache/generated/music/``."""
    try:
        raw = base64.b64decode(b64_data, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"Invalid base64 audio payload: {exc}") from exc
    return _save_raw_audio(raw, extension=extension)


def _music_error(
    *,
    error: str,
    error_type: str,
    model: str = "",
    prompt: str = "",
) -> dict[str, Any]:
    return {
        "success": False,
        "audio": None,
        "error": error,
        "error_type": error_type,
        "model": model,
        "prompt": prompt,
        "provider": "gemini",
    }


def _build_music_request_payload(
    *,
    model_id: str,
    prompt: str,
    media_parts: list[dict[str, str]],
    output_format: str,
    previous_interaction_id: str | None,
    store_opt_out: bool,
) -> dict[str, Any]:
    """Build a Lyria Interactions API payload (``v1beta`` only; no unsupported fields)."""
    input_payload: Any = (
        [{"type": "text", "text": prompt}, *media_parts] if media_parts else prompt
    )
    payload: dict[str, Any] = {
        "model": model_id,
        "input": input_payload,
    }
    if output_format == "wav":
        payload["response_format"] = {"type": "audio", "mime_type": "audio/wav"}
    if previous_interaction_id:
        payload["previous_interaction_id"] = previous_interaction_id
    if store_opt_out and previous_interaction_id:
        raise ValueError(
            "Cannot send previous_interaction_id when store=False (server-side storage opt-out is active)."
        )
    if store_opt_out:
        payload["store"] = False
    return payload


class _ResolvedMusicRequest(NamedTuple):
    """Validated, routed parameters for a Lyria music generation call."""

    model_id: str
    output_format: str
    audio_ref: str | None
    images: list[str]
    prev_id: str | None
    routed_from: str | None


def _deprecated_model_error(model_id: str) -> str:
    return (
        f"{model_id} is retired/deprecated and no longer supported. "
        f"Use '{DEFAULT_MODEL}' (flagship), '{IMAGE_TO_MUSIC_MODEL}' (image-to-music), "
        f"or '{CLIP_MODEL}' (30s clips)."
    )


def _validate_requested_model(model: Any) -> tuple[str | None, str]:
    """Validate an explicit caller ``model`` override; returns ``(error, model_id)``."""
    if model is None:
        return None, ""
    if not isinstance(model, str) or not model.strip():
        return (
            "model must be a non-empty Lyria model ID (lyria-4, lyria-3.5, or lyria-3-clip-preview)",
            "",
        )
    req_model = model.strip()
    if req_model in _DEPRECATED_MODELS:
        return (_deprecated_model_error(req_model), req_model)
    if req_model not in _MODELS and not req_model.startswith("lyria-"):
        return (
            (
                f"Unsupported music model '{req_model}'. Use '{DEFAULT_MODEL}', "
                f"'{IMAGE_TO_MUSIC_MODEL}', or '{CLIP_MODEL}'."
            ),
            req_model,
        )
    return None, req_model


def _normalize_optional_str_arg(value: Any, error_message: str) -> tuple[str | None, str | None]:
    if value is None:
        return None, None
    if not isinstance(value, str) or not value.strip():
        return None, error_message
    return value.strip(), None


def _resolve_and_validate_music_request(
    *,
    model: str | None,
    output_format: str | None,
    audio_url: str | None,
    image_urls: list[str] | None,
    previous_interaction_id: str | None,
    plugin_cfg: dict[str, Any],
) -> tuple[_ResolvedMusicRequest | None, str | None, str]:
    """Validate inputs, route ``image_urls`` away from ``lyria-4``, and resolve output format."""
    model_err, bad_model = _validate_requested_model(model)
    if model_err is not None:
        return None, model_err, bad_model

    model_id, meta, explicit_model = resolve_music_model(model)
    if model_id in _DEPRECATED_MODELS:
        return None, _deprecated_model_error(model_id), model_id
    routed_from: str | None = None

    images, img_err = _normalize_image_urls(image_urls)
    if img_err:
        return None, img_err, model_id

    audio_ref, audio_err = _normalize_optional_str_arg(
        audio_url,
        "audio_url must be a non-empty file path, HTTPS URL, or data: URL; omit it if unused",
    )
    if audio_err:
        return None, audio_err, model_id

    prev_id, prev_err = _normalize_optional_str_arg(
        previous_interaction_id,
        "previous_interaction_id must be a non-empty interaction ID; omit it for a new song",
    )
    if prev_err:
        return None, prev_err, model_id

    if prev_id and plugin_cfg.get("store") is False:
        return (
            None,
            (
                "Multi-turn music editing via previous_interaction_id requires server-side "
                "interaction storage, which is disabled because store=false is configured. "
                "Set plugins.gemini-studio.store to true (note: Google AI Studio retains stored "
                "interactions by default for 55 days on Paid Tier or 1 day on Free Tier) to allow "
                "continuations, or omit previous_interaction_id to generate a new track."
            ),
            model_id,
        )

    if images and audio_ref:
        return (
            None,
            (
                "Cannot combine image_urls and audio_url in one call: use lyria-4 for "
                "instrumental audio references or lyria-3.5 for image-to-music."
            ),
            model_id,
        )
    if images and prev_id:
        return (
            None,
            (
                "Cannot combine image_urls with previous_interaction_id: Lyria 4 multi-turn "
                "editing does not accept image inputs."
            ),
            model_id,
        )

    # Smart routing: lyria-4 rejects image inputs with 400 INVALID_ARGUMENT.
    if images and not meta.get("supports_images", False):
        if explicit_model:
            return (
                None,
                (
                    f"{model_id} does not support image inputs. Use '{IMAGE_TO_MUSIC_MODEL}' "
                    f"for full-length image-to-music or '{CLIP_MODEL}' for 30s clips."
                ),
                model_id,
            )
        routed_from = model_id
        model_id = IMAGE_TO_MUSIC_MODEL
        meta = _MODELS[model_id]

    if audio_ref and not meta.get("supports_audio_ref", False):
        return (
            None,
            (
                f"{model_id} does not support instrumental audio references (audio_url). "
                f"Use '{DEFAULT_MODEL}'."
            ),
            model_id,
        )
    if prev_id and not meta.get("supports_multi_turn", False):
        return (
            None,
            (
                f"{model_id} does not support multi-turn editing via previous_interaction_id. "
                f"Use '{DEFAULT_MODEL}'."
            ),
            model_id,
        )

    fmt, explicit_fmt, fmt_err = _normalize_output_format(output_format, plugin_cfg)
    if fmt_err is not None:
        return None, fmt_err, model_id
    if fmt == "wav" and not meta.get("supports_wav", False):
        if explicit_fmt:
            return (
                None,
                (
                    f"{model_id} returns MP3 audio only (WAV output is supported on "
                    f"'{DEFAULT_MODEL}' and '{IMAGE_TO_MUSIC_MODEL}')."
                ),
                model_id,
            )
        fmt = "mp3"

    return (
        _ResolvedMusicRequest(
            model_id=model_id,
            output_format=fmt,
            audio_ref=audio_ref,
            images=images,
            prev_id=prev_id,
            routed_from=routed_from,
        ),
        None,
        model_id,
    )


def _load_music_media_parts(
    req: _ResolvedMusicRequest,
) -> tuple[list[dict[str, str]] | None, str | None, str | None]:
    """Load optional audio/image references; returns ``(parts, error, error_type)``."""
    try:
        if req.audio_ref:
            loaded_audio = _media.load_media(
                req.audio_ref,
                max_bytes=MAX_AUDIO_REF_BYTES,
                allowed_media_types=("audio",),
            )
            if req.model_id == "lyria-4" and loaded_audio.mime_type not in _LYRIA4_AUDIO_REF_MIMES:
                return (
                    None,
                    (
                        f"Lyria 4 audio_url accepts purely instrumental WAV or MP3 files "
                        f"(got {loaded_audio.mime_type})."
                    ),
                    "invalid_audio_input",
                )
            return [_media.to_interaction_content_part(loaded_audio)], None, None
        if req.images:
            batch = [(img, ("image",), None) for img in req.images]
            loaded_images = _media.load_media_batch(batch)
            return [_media.to_interaction_content_part(img) for img in loaded_images], None, None
        return [], None, None
    except Exception as exc:
        logger.debug("Invalid media input for Gemini music generation", exc_info=True)
        return None, f"Invalid media input for Gemini music generation: {exc}", "invalid_media_input"


def _extract_and_save_music(
    body: dict[str, Any],
    *,
    default_format: str,
    api_base: str,
    api_key: str,
) -> tuple[str | None, str, _client.MediaOutput | None, _client.InteractionOutputs | None, str | None, str | None]:
    """Extract and atomically save generated audio."""
    if body.get("status") in ("failed", "cancelled"):
        return (
            None,
            default_format,
            None,
            None,
            _client.format_empty_output_error(
                body,
                (),
                operation="Gemini music generation",
                expected_kind="music audio",
            ),
            "api_error",
        )

    outputs = _client.extract_interaction_outputs(body, media_types=("audio",))
    last_audio = outputs.last_media("audio")
    if last_audio is None:
        return (
            None,
            default_format,
            None,
            outputs,
            _client.format_empty_output_error(
                body,
                outputs.texts,
                operation="Gemini music generation",
                expected_kind="music audio",
            ),
            "empty_response",
        )

    ext = _media.extension_for_mime(last_audio.mime_type, default=default_format)
    try:
        if last_audio.data:
            audio_path = str(_save_b64_audio(last_audio.data, extension=ext))
        elif last_audio.uri:
            raw_audio = _media.download_output_media_bytes(
                last_audio.uri,
                api_base=api_base,
                api_key=api_key,
                max_bytes=_media.MAX_OUTPUT_AUDIO_BYTES,
            )
            audio_path = str(_save_raw_audio(raw_audio, extension=ext))
        else:
            return (
                None,
                ext,
                last_audio,
                outputs,
                "Gemini audio output contained neither base64 data nor a download URI",
                "invalid_response",
            )
    except Exception as exc:
        logger.debug("Could not save Gemini music audio to cache", exc_info=True)
        return None, ext, last_audio, outputs, f"Could not save Gemini music audio to cache: {exc}", "io_error"

    return audio_path, ext, last_audio, outputs, None, None


def _build_music_success_result(
    *,
    audio_path: str,
    ext: str,
    last_audio: _client.MediaOutput,
    outputs: _client.InteractionOutputs,
    req: _ResolvedMusicRequest,
    prompt: str,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "success": True,
        "audio": audio_path,
        "mime_type": last_audio.mime_type,
        "format": ext,
        "model": req.model_id,
        "prompt": prompt,
        "provider": "gemini",
    }
    if outputs.interaction_id:
        result["interaction_id"] = outputs.interaction_id
    if outputs.texts:
        result["lyrics"] = "\n".join(outputs.texts)
    if req.routed_from:
        result["routed_from"] = req.routed_from
    return result


def generate_music(
    prompt: str,
    *,
    model: str | None = None,
    output_format: str | None = None,
    audio_url: str | None = None,
    image_urls: list[str] | None = None,
    previous_interaction_id: str | None = None,
) -> dict[str, Any]:
    """Generate or edit music via Google Gemini Lyria on ``POST /v1beta/interactions``."""
    cleaned_prompt = _client.normalize_prompt(prompt)
    if not cleaned_prompt:
        return _music_error(
            error="Prompt is required and must be a non-empty string",
            error_type="invalid_argument",
        )

    api_key = _client.resolve_api_key()
    if not api_key:
        return _music_error(
            error=(
                f"{_client.API_KEY_ENV} not set. Set GEMINI_API_KEY (or GOOGLE_API_KEY) "
                "in Hermes secrets to use gemini_music_generate."
            ),
            error_type="auth_required",
            prompt=cleaned_prompt,
        )

    plugin_cfg = _client.load_plugin_config()
    req, req_err, err_model = _resolve_and_validate_music_request(
        model=model,
        output_format=output_format,
        audio_url=audio_url,
        image_urls=image_urls,
        previous_interaction_id=previous_interaction_id,
        plugin_cfg=plugin_cfg,
    )
    if req_err is not None or req is None:
        return _music_error(
            error=req_err or "Invalid music generation request",
            error_type="invalid_argument",
            model=err_model,
            prompt=cleaned_prompt,
        )

    media_parts, media_err, media_err_type = _load_music_media_parts(req)
    if media_err is not None or media_parts is None:
        return _music_error(
            error=media_err or "Invalid media input",
            error_type=media_err_type or "invalid_media_input",
            model=req.model_id,
            prompt=cleaned_prompt,
        )

    payload = _build_music_request_payload(
        model_id=req.model_id,
        prompt=cleaned_prompt,
        media_parts=media_parts,
        output_format=req.output_format,
        previous_interaction_id=req.prev_id,
        store_opt_out=(plugin_cfg.get("store") is False),
    )

    # All Lyria models require /v1beta/interactions (/v1 returns 404).
    api_base = _client.resolve_api_base()
    body, failure = _client.post_interaction(
        payload,
        api_key=api_key,
        api_base=api_base,
        use_beta=True,
        timeout=MUSIC_TIMEOUT,
        operation="Gemini music generation",
    )
    if failure is not None:
        return _music_error(
            error=failure.error,
            error_type=failure.error_type,
            model=req.model_id,
            prompt=cleaned_prompt,
        )
    if body is None:
        return _music_error(
            error="Gemini returned an unexpected empty response",
            error_type="invalid_response",
            model=req.model_id,
            prompt=cleaned_prompt,
        )

    audio_path, ext, last_audio, outputs, save_err, save_err_type = _extract_and_save_music(
        body,
        default_format=req.output_format,
        api_base=api_base,
        api_key=api_key,
    )
    if save_err is not None or audio_path is None or last_audio is None or outputs is None:
        return _music_error(
            error=save_err or "Gemini music generation failed",
            error_type=save_err_type or "api_error",
            model=req.model_id,
            prompt=cleaned_prompt,
        )

    return _build_music_success_result(
        audio_path=audio_path,
        ext=ext,
        last_audio=last_audio,
        outputs=outputs,
        req=req,
        prompt=cleaned_prompt,
    )


def handle_music_generate(args: dict[str, Any], **_kwargs: Any) -> str:
    """Hermes tool handler for ``gemini_music_generate``."""
    raw = args if isinstance(args, dict) else {}
    result = generate_music(
        prompt=raw.get("prompt", ""),
        model=raw.get("model"),
        output_format=raw.get("output_format"),
        audio_url=raw.get("audio_url"),
        image_urls=raw.get("image_urls"),
        previous_interaction_id=raw.get("previous_interaction_id"),
    )
    return json.dumps(result)


def register_music_tool(ctx: Any) -> None:
    """Register ``gemini_music_generate`` on a Hermes ``PluginContext``."""
    ctx.register_tool(
        name=TOOL_NAME,
        toolset=TOOLSET_NAME,
        schema=MUSIC_TOOL_SCHEMA,
        handler=handle_music_generate,
        check_fn=is_music_available,
        requires_env=[],
        is_async=False,
        description=MUSIC_TOOL_DESCRIPTION,
        emoji="🎵",
    )

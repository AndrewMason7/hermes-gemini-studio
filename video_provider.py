"""Google Gemini (Omni 1.2 Flash) video generation & editing provider for Hermes Gemini Studio.

Uses the shared Interactions API core (:mod:`._client`) and bounded multimedia
loader (:mod:`._media`) to expose ``gemini-omni-1.2-flash`` under Hermes's
``video_generate`` provider name ``"gemini"``.

Supported workflows (all on ``POST /v1beta/interactions`` with ``steps`` schema):
- Text-to-video (3–15s, 10s default, 360p / 720p / 1080p / 4k, 16:9 / 9:16, native stereo audio)
- First-frame image-to-video (3–15s)
- First-and-last-frame keyframe interpolation (3–10s)
- Reference-to-video (up to 6 reference images; up to 3 reference videos for 3–10s or 1 for 11–15s)
- Video editing & extension via ``video_url`` or multi-turn ``source_request_id``
  (mapped to ``previous_interaction_id``)
"""

from __future__ import annotations

import logging
import time
from typing import Any, NamedTuple

from agent.video_gen_provider import (
    DEFAULT_ASPECT_RATIO,
    DEFAULT_RESOLUTION,
    MediaArgumentError,
    VideoGenProvider,
    check_media_request,
    checked_media_list,
    checked_media_str,
    error_response,
    save_b64_video,
    save_bytes_video,
    success_response,
)

from . import _client, _media

logger = logging.getLogger(__name__)

MODEL_ENV = "GEMINI_VIDEO_MODEL"

DEFAULT_MODEL = "gemini-omni-1.2-flash"
DEFAULT_DURATION = 10
MIN_DURATION = 3
MAX_DURATION = 15
MAX_KEYFRAME_DURATION = 10
MAX_REFERENCE_IMAGES = 6
MAX_REFERENCE_VIDEOS_SHORT = 3
MAX_REFERENCE_VIDEOS_LONG = 1
MAX_INLINE_VIDEO_BYTES = 20 * 1024 * 1024

VIDEO_TIMEOUT: tuple[int, int] = (20, 600)
VIDEO_EXTENDED_TIMEOUT: tuple[int, int] = (20, 900)
VIDEO_POLL_INTERVAL: float = 5.0
VIDEO_POLL_REQUEST_TIMEOUT: tuple[int, int] = (20, 60)
_PENDING_INTERACTION_STATUSES: frozenset[str] = frozenset(
    {"in_progress", "queued", "pending", "running"}
)

_VALID_ASPECT_RATIOS: tuple[str, ...] = ("16:9", "9:16")
_VALID_RESOLUTIONS: tuple[str, ...] = ("360p", "720p", "1080p", "4k")
_ASPECT_ALIASES: dict[str, str] = {
    "landscape": "16:9",
    "portrait": "9:16",
}

_MODELS: dict[str, dict[str, Any]] = {
    "gemini-omni-1.2-flash": {
        "display": "Gemini Omni 1.2 Flash",
        "speed": "~45s–3m",
        "strengths": (
            "3–15s video + synchronized native audio; T2V, I2V, first+last frame, "
            "up to 6 ref images, up to 3 ref videos, clip editing & extension"
        ),
        "price": "~$0.10–0.40/s",
        "modalities": ["text", "image"],
        "min_duration": MIN_DURATION,
        "max_duration": MAX_DURATION,
        "resolutions": _VALID_RESOLUTIONS,
        "aspect_ratios": _VALID_ASPECT_RATIOS,
    },
}


def _load_effective_video_config() -> dict[str, Any]:
    """Merge legacy ``video_gen.gemini`` settings with ``plugins.gemini-studio`` settings.

    ``plugins.gemini-studio`` (and ``plugins.entries.gemini-studio.settings``)
    takes precedence over legacy ``video_gen.gemini``.
    """
    return {
        **_client.load_section_config("video_gen", "gemini"),
        **_client.load_plugin_config(),
    }


def resolve_video_model(caller_model: str | None = None) -> tuple[str, dict[str, Any]]:
    """Resolve ``(model_id, meta)`` with passthrough for custom/future Gemini video models.

    Precedence:
    1. ``caller_model`` kwarg (known catalog model, or explicit ``gemini-*`` passthrough)
    2. ``GEMINI_VIDEO_MODEL`` env var from active secret scope
    3. ``plugins.gemini-studio.video_model`` → ``video_gen.gemini.video_model`` →
       ``video_gen.gemini.model`` → ``video_gen.model`` (known catalog model)
    4. Custom/future model passthrough from ``GEMINI_VIDEO_MODEL``,
       ``plugins.gemini-studio.video_model``, or ``video_gen.gemini`` (never top-level
       ``video_gen.model``, which may belong to another provider)
    5. :data:`DEFAULT_MODEL`
    """
    if isinstance(caller_model, str):
        caller_clean = caller_model.strip()
        if caller_clean in _MODELS:
            return caller_clean, _MODELS[caller_clean]
        if caller_clean.startswith("gemini-"):
            return caller_clean, {"display": caller_clean, "api_model": caller_clean}

    env_override = _client.get_secret_str(MODEL_ENV).strip()
    plugin_cfg = _client.load_plugin_config()
    video_gen_cfg = _client.load_section_config("video_gen")
    legacy_gemini = video_gen_cfg.get("gemini")
    legacy_cfg = legacy_gemini if isinstance(legacy_gemini, dict) else {}

    scoped_candidates = (
        env_override,
        plugin_cfg.get("video_model"),
        legacy_cfg.get("video_model"),
        legacy_cfg.get("model"),
    )

    for candidate in scoped_candidates:
        if isinstance(candidate, str) and candidate.strip():
            chosen = candidate.strip()
            if chosen in _MODELS:
                return chosen, _MODELS[chosen]
            return chosen, {"display": chosen, "api_model": chosen}

    top_level = video_gen_cfg.get("model")
    if isinstance(top_level, str) and top_level.strip() in _MODELS:
        chosen = top_level.strip()
        return chosen, _MODELS[chosen]

    return DEFAULT_MODEL, _MODELS[DEFAULT_MODEL]


def normalize_video_aspect_ratio(value: Any) -> str | None:
    """Normalize a video aspect ratio to ``"16:9"`` or ``"9:16"``."""
    if not isinstance(value, str):
        return None
    cleaned = value.strip().lower()
    mapped = _ASPECT_ALIASES.get(cleaned, cleaned)
    return mapped if mapped in _VALID_ASPECT_RATIOS else None


def normalize_video_resolution(value: Any) -> str | None:
    """Normalize a video resolution to ``"360p"``, ``"720p"``, ``"1080p"``, or ``"4k"``."""
    if not isinstance(value, str):
        return None
    cleaned = value.strip().lower()
    return cleaned if cleaned in _VALID_RESOLUTIONS else None


def normalize_video_duration(value: Any) -> int | None:
    """Parse an integer video duration (accepting ``"10"`` or ``"10s"``)."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        cleaned = value.strip().lower().removesuffix("s").strip()
        if cleaned.lstrip("-").isdigit():
            return int(cleaned)
    return None


def _clamp_duration(value: int, *, max_seconds: int = MAX_DURATION) -> int:
    return max(MIN_DURATION, min(max_seconds, value))


def _resolve_video_settings(
    *,
    aspect_ratio: Any,
    resolution: Any,
    duration: Any,
    video_cfg: dict[str, Any],
    explicit_aspect: bool,
    explicit_resolution: bool,
    explicit_duration: bool,
) -> tuple[str | None, str | None, int | None]:
    """Resolve effective ``(aspect_ratio, resolution, duration)`` from caller args + plugin config."""
    cfg_aspect = normalize_video_aspect_ratio(
        video_cfg.get("video_aspect_ratio") or video_cfg.get("aspect_ratio")
    )
    cfg_res = normalize_video_resolution(
        video_cfg.get("video_resolution") or video_cfg.get("resolution")
    )
    cfg_dur = normalize_video_duration(
        video_cfg.get("video_duration") or video_cfg.get("duration")
    )

    caller_aspect = normalize_video_aspect_ratio(aspect_ratio) if explicit_aspect else None
    caller_res = normalize_video_resolution(resolution) if explicit_resolution else None
    caller_dur = normalize_video_duration(duration) if explicit_duration else None

    final_aspect = caller_aspect or cfg_aspect or normalize_video_aspect_ratio(aspect_ratio)
    final_res = caller_res or cfg_res or normalize_video_resolution(resolution)
    final_dur = caller_dur if caller_dur is not None else cfg_dur
    return final_aspect, final_res, final_dur


def _build_video_request_payload(
    *,
    model_id: str,
    prompt: str,
    media_parts: list[dict[str, str]],
    aspect_ratio: str | None,
    resolution: str | None,
    duration: int | None,
    previous_interaction_id: str | None,
    store_opt_out: bool,
) -> dict[str, Any]:
    """Build a Gemini Omni Interactions API payload.

    Follows ``omni.md`` rules:
    - Places media inputs before the natural-language text instruction in ``input``
      (no deprecated ``<FIRST_FRAME>`` / ``<IMAGE_REF_N>`` tags).
    - Leaves ``generation_config.video_config.task`` unset so natural-language
      prompting works across generation, editing, and reference-guided extension.
    - Configures output via polymorphic ``response_format``.
    """
    response_format: dict[str, Any] = {"type": "video"}
    if aspect_ratio:
        response_format["aspect_ratio"] = aspect_ratio
    if resolution:
        response_format["resolution"] = resolution
    if duration is not None:
        response_format["duration"] = f"{duration}s"

    input_payload: Any = (
        [*media_parts, {"type": "text", "text": prompt}] if media_parts else prompt
    )

    payload: dict[str, Any] = {
        "model": model_id,
        "input": input_payload,
        "response_format": response_format,
    }
    if previous_interaction_id:
        payload["previous_interaction_id"] = previous_interaction_id
    if store_opt_out and previous_interaction_id:
        raise ValueError(
            "Cannot send previous_interaction_id when store=False (server-side storage opt-out is active)."
        )
    if store_opt_out:
        payload["store"] = False
    else:
        # Background execution avoids 60s HTTP proxy disconnects on 1080p/4K renders.
        # Requires store=True (API default), so omit when store opt-out is active.
        payload["background"] = True
    return payload


class _ValidatedVideoInputs(NamedTuple):
    """Normalized, pre-validated media inputs for a Gemini Omni video call."""

    first_image: str | None
    end_image_url: str | None
    ref_images: list[str]
    ref_videos: list[str]
    source_media: dict[str, Any]
    is_video_edit: bool
    previous_interaction_id: str | None


def _build_media_check_args(
    *,
    first_image: str | None,
    end_image_url: str | None,
    ref_images: list[str],
    ref_videos: list[str],
    video_url_raw: Any,
    source_request_id_raw: Any,
    duration: int | None,
    resolution: str | None,
    aspect_ratio: str | None,
) -> dict[str, Any]:
    args: dict[str, Any] = {
        "video_url": video_url_raw,
        "source_request_id": source_request_id_raw,
        "image_url": first_image,
        "end_image_url": end_image_url,
        "reference_image_urls": ref_images or None,
        "reference_video_urls": ref_videos or None,
    }
    if video_url_raw is None:
        return args
    if duration is not None:
        args["duration"] = duration
    if resolution is not None:
        norm_res = normalize_video_resolution(resolution)
        args["resolution"] = norm_res if norm_res is not None else resolution
    if aspect_ratio is not None:
        args["aspect_ratio"] = aspect_ratio
    return args


def _validate_video_inputs(
    caps: dict[str, Any],
    *,
    image_url: str | None,
    end_image_raw: Any,
    reference_image_urls: list[str] | None,
    reference_video_urls_raw: Any,
    video_url_raw: Any,
    source_request_id_raw: Any,
    duration: int | None,
    resolution: str | None,
    aspect_ratio: str | None,
) -> tuple[_ValidatedVideoInputs | None, str | None]:
    """Validate all media inputs via Hermes's shared validator and Omni constraints."""
    try:
        ref_images = checked_media_list("reference_image_urls", reference_image_urls) or []
        ref_videos = checked_media_list("reference_video_urls", reference_video_urls_raw) or []
        end_image_url = checked_media_str("end_image_url", end_image_raw)
    except MediaArgumentError as exc:
        return None, str(exc)

    first_image = image_url.strip() if isinstance(image_url, str) and image_url.strip() else None
    media_check_args = _build_media_check_args(
        first_image=first_image,
        end_image_url=end_image_url,
        ref_images=ref_images,
        ref_videos=ref_videos,
        video_url_raw=video_url_raw,
        source_request_id_raw=source_request_id_raw,
        duration=duration,
        resolution=resolution,
        aspect_ratio=aspect_ratio,
    )

    source_media, media_err = check_media_request(caps, media_check_args)
    if media_err is not None:
        return None, media_err
    if end_image_url and not first_image:
        return None, "end_image_url requires image_url (the starting frame) for keyframe interpolation"
    if (first_image or end_image_url) and (ref_images or ref_videos):
        return None, "reference_image_urls / reference_video_urls cannot be combined with image_url or end_image_url"
    if len(ref_images) > MAX_REFERENCE_IMAGES:
        return None, (
            f"Gemini Omni 1.2 Flash supports at most {MAX_REFERENCE_IMAGES} reference images "
            f"(got {len(ref_images)})"
        )
    if len(ref_videos) > MAX_REFERENCE_VIDEOS_SHORT:
        return None, (
            f"Gemini Omni 1.2 Flash supports at most {MAX_REFERENCE_VIDEOS_SHORT} reference videos "
            f"(got {len(ref_videos)})"
        )

    return (
        _ValidatedVideoInputs(
            first_image=first_image,
            end_image_url=end_image_url,
            ref_images=ref_images,
            ref_videos=ref_videos,
            source_media=source_media,
            is_video_edit=bool(source_media.get("video_url")),
            previous_interaction_id=source_media.get("source_request_id"),
        ),
        None,
    )


def _resolve_and_validate_video_params(
    validated: _ValidatedVideoInputs,
    *,
    duration: int | None,
    aspect_ratio: str | None,
    resolution: str | None,
    video_cfg: dict[str, Any],
) -> tuple[str | None, str | None, int | None, str | None]:
    """Resolve effective ``(aspect_ratio, resolution, duration)`` and enforce Omni limits."""
    if validated.is_video_edit:
        effective_aspect: str | None = None
        effective_res = normalize_video_resolution(validated.source_media.get("resolution"))
        raw_duration = normalize_video_duration(validated.source_media.get("duration"))
    else:
        effective_aspect, effective_res, raw_duration = _resolve_video_settings(
            aspect_ratio=aspect_ratio or DEFAULT_ASPECT_RATIO,
            resolution=resolution or DEFAULT_RESOLUTION,
            duration=duration,
            video_cfg=video_cfg,
            explicit_aspect=(aspect_ratio is not None and aspect_ratio != DEFAULT_ASPECT_RATIO),
            explicit_resolution=(resolution is not None and resolution != DEFAULT_RESOLUTION),
            explicit_duration=(duration is not None),
        )

    effective_duration: int | None = raw_duration
    if raw_duration is not None and not (MIN_DURATION <= raw_duration <= MAX_DURATION):
        if duration is not None:
            return (
                effective_aspect,
                effective_res,
                None,
                (
                    f"duration must be between {MIN_DURATION} and {MAX_DURATION} seconds "
                    f"for Gemini Omni 1.2 Flash (got {raw_duration})"
                ),
            )
        effective_duration = _clamp_duration(raw_duration)

    if (
        validated.first_image
        and validated.end_image_url
        and effective_duration is not None
        and effective_duration > MAX_KEYFRAME_DURATION
    ):
        if duration is not None:
            return (
                effective_aspect,
                effective_res,
                None,
                (
                    f"First-and-last-frame interpolation supports {MIN_DURATION}–{MAX_KEYFRAME_DURATION}s "
                    f"duration (got {effective_duration}s)"
                ),
            )
        effective_duration = MAX_KEYFRAME_DURATION

    if (
        len(validated.ref_videos) > MAX_REFERENCE_VIDEOS_LONG
        and effective_duration is not None
        and effective_duration > MAX_KEYFRAME_DURATION
    ):
        return (
            effective_aspect,
            effective_res,
            None,
            (
                f"11–15s videos support at most {MAX_REFERENCE_VIDEOS_LONG} reference video "
                f"(got {len(validated.ref_videos)}); use 3–10s for up to {MAX_REFERENCE_VIDEOS_SHORT} reference videos"
            ),
        )

    return effective_aspect, effective_res, effective_duration, None


def _load_video_media_parts(validated: _ValidatedVideoInputs) -> tuple[list[dict[str, str]], str]:
    """Load validated image/video inputs under the cumulative inline media budget."""
    batch: list[tuple[str, tuple[str, ...], int | None]] = []
    modality = "text"
    if validated.is_video_edit:
        modality = "video"
        if not validated.previous_interaction_id:
            batch.append((validated.source_media["video_url"], ("video",), MAX_INLINE_VIDEO_BYTES))
    elif validated.first_image:
        modality = "image"
        batch.append((validated.first_image, ("image",), None))
        if validated.end_image_url:
            batch.append((validated.end_image_url, ("image",), None))
    elif validated.ref_images or validated.ref_videos:
        modality = "image" if validated.ref_images and not validated.ref_videos else "video"
        batch.extend((ref_img, ("image",), None) for ref_img in validated.ref_images)
        batch.extend(
            (ref_vid, ("video",), MAX_INLINE_VIDEO_BYTES) for ref_vid in validated.ref_videos
        )

    if not batch:
        return [], modality
    loaded_items = _media.load_media_batch(batch)
    return [_media.to_interaction_content_part(item) for item in loaded_items], modality


def _poll_video_interaction(
    body: dict[str, Any],
    *,
    api_key: str,
    api_base: str,
    max_wait_seconds: int,
    poll_interval: float = VIDEO_POLL_INTERVAL,
) -> tuple[dict[str, Any] | None, _client.HttpFailure | None]:
    """Poll ``GET /v1beta/interactions/{id}`` until a background video render settles."""
    current = body
    deadline = time.monotonic() + max(0, max_wait_seconds)

    while True:
        raw_status = current.get("status")
        status = raw_status.strip().lower() if isinstance(raw_status, str) else ""
        if status not in _PENDING_INTERACTION_STATUSES:
            return current, None

        raw_id = current.get("id")
        interaction_id = raw_id.strip() if isinstance(raw_id, str) else ""
        if not interaction_id:
            return None, _client.HttpFailure(
                "Gemini returned an in-progress video interaction without an id",
                "invalid_response",
            )

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None, _client.HttpFailure(
                f"Gemini video generation timed out after {max_wait_seconds}s "
                f"while waiting for interaction {interaction_id}",
                "timeout",
            )

        sleep_s = min(max(0.0, poll_interval), remaining)
        if sleep_s > 0:
            time.sleep(sleep_s)

        polled, failure = _client.get_interaction(
            interaction_id,
            api_key=api_key,
            api_base=api_base,
            use_beta=True,
            timeout=VIDEO_POLL_REQUEST_TIMEOUT,
            operation="Gemini video generation poll",
        )
        if failure is not None:
            return None, failure
        if polled is None:
            return None, _client.HttpFailure(
                "Gemini returned an unexpected empty poll response",
                "invalid_response",
            )
        current = polled


def _extract_and_save_video(
    body: dict[str, Any],
    *,
    api_base: str,
    api_key: str,
    is_video_edit: bool,
    previous_interaction_id: str | None,
) -> tuple[str | None, _client.InteractionOutputs | None, str | None, str | None]:
    """Extract and persist the generated video; returns ``(video_ref, outputs, error, error_type)``."""
    if body.get("status") in ("failed", "cancelled"):
        return (
            None,
            None,
            _client.format_empty_output_error(
                body,
                (),
                operation="Gemini video generation",
                expected_kind="a video",
            ),
            "api_error",
        )

    outputs = _client.extract_interaction_outputs(body, media_types=("video",))
    last_video = outputs.last_media("video")
    if last_video is None:
        err_msg = _client.format_empty_output_error(
            body,
            outputs.texts,
            operation="Gemini video generation",
            expected_kind="a video",
        )
        if is_video_edit and not previous_interaction_id:
            err_msg += (
                " (Note: uploading videos for editing/extension is restricted in the EEA, "
                "Switzerland, UK, and some US states.)"
            )
        return None, outputs, err_msg, "empty_response"

    ext = _media.extension_for_mime(last_video.mime_type, default="mp4")
    try:
        if last_video.data:
            video_ref = str(save_b64_video(last_video.data, prefix="gemini", extension=ext))
        elif last_video.uri:
            raw_video = _media.download_output_media_bytes(
                last_video.uri,
                api_base=api_base,
                api_key=api_key,
                max_bytes=_media.MAX_OUTPUT_VIDEO_BYTES,
            )
            video_ref = str(save_bytes_video(raw_video, prefix="gemini", extension=ext))
        else:
            return (
                None,
                outputs,
                "Gemini video output contained neither base64 data nor a download URI",
                "invalid_response",
            )
    except Exception as exc:
        logger.debug("Could not save Gemini video to cache", exc_info=True)
        return None, outputs, f"Could not save Gemini video to cache: {exc}", "io_error"

    return video_ref, outputs, None, None


def _build_video_success_result(
    *,
    video_ref: str,
    model_id: str,
    prompt: str,
    modality: str,
    aspect_ratio: str,
    duration: int | None,
    resolution: str | None,
    provider_name: str,
    outputs: _client.InteractionOutputs,
) -> dict[str, Any]:
    extra: dict[str, Any] = {
        "resolution": resolution or DEFAULT_RESOLUTION,
    }
    if outputs.interaction_id:
        extra["interaction_id"] = outputs.interaction_id
        extra["request_id"] = outputs.interaction_id
    if outputs.texts:
        extra["text"] = "\n".join(outputs.texts)

    return success_response(
        video=video_ref,
        model=model_id,
        prompt=prompt,
        modality=modality,
        aspect_ratio=aspect_ratio,
        duration=duration or DEFAULT_DURATION,
        provider=provider_name,
        extra=extra,
    )


def _select_video_timeout(resolution: str | None, duration: int | None) -> tuple[int, int]:
    if resolution == "4k" or (duration is not None and duration >= 12):
        return VIDEO_EXTENDED_TIMEOUT
    return VIDEO_TIMEOUT


class GeminiVideoGenProvider(VideoGenProvider):
    """Google Gemini Omni 1.2 Flash Interactions API video generation & editing backend."""

    @property
    def name(self) -> str:
        return "gemini"

    @property
    def display_name(self) -> str:
        return "Google Gemini (Omni 1.2 Flash)"

    def is_available(self) -> bool:
        return bool(_client.resolve_api_key())

    def list_models(self) -> list[dict[str, Any]]:
        return [
            {
                "id": model_id,
                "display": meta["display"],
                "speed": meta["speed"],
                "strengths": meta["strengths"],
                "price": meta["price"],
                "modalities": list(meta["modalities"]),
                "min_duration": meta["min_duration"],
                "max_duration": meta["max_duration"],
                "resolutions": list(meta["resolutions"]),
                "aspect_ratios": list(meta["aspect_ratios"]),
                "audio_always_on": True,
                "supports_end_image": True,
                "max_reference_images": MAX_REFERENCE_IMAGES,
                "max_reference_videos": MAX_REFERENCE_VIDEOS_SHORT,
            }
            for model_id, meta in _MODELS.items()
        ]

    def default_model(self) -> str | None:
        return DEFAULT_MODEL

    def get_setup_schema(self) -> dict[str, Any]:
        return {
            "name": "Google Gemini (Omni 1.2 Flash)",
            "badge": "paid",
            "tag": "Gemini Omni 1.2 Flash (3–15s video + native audio, editing & R2V) via GEMINI_API_KEY",
            "env_vars": [
                {
                    "key": _client.API_KEY_ENV,
                    "prompt": "Google Gemini API key",
                    "url": "https://aistudio.google.com/apikey",
                    "aliases": list(_client.API_KEY_ENVS),
                }
            ],
        }

    def capabilities(self) -> dict[str, Any]:
        video_cfg = _load_effective_video_config()
        cfg_res = normalize_video_resolution(
            video_cfg.get("video_resolution") or video_cfg.get("resolution")
        )
        return {
            "modalities": ["text", "image"],
            "aspect_ratios": list(_VALID_ASPECT_RATIOS),
            "resolutions": list(_VALID_RESOLUTIONS),
            "default_resolution": cfg_res or DEFAULT_RESOLUTION,
            "min_duration": MIN_DURATION,
            "max_duration": MAX_DURATION,
            "supports_audio": False,
            "audio_always_on": True,
            "supports_negative_prompt": False,
            "supports_seed": False,
            "supports_upscale": False,
            "supports_end_image": True,
            "max_reference_images": MAX_REFERENCE_IMAGES,
            "max_reference_videos": MAX_REFERENCE_VIDEOS_SHORT,
            "video_input": {
                "operation": "edit",
                "note": (
                    "Edit or extend a source clip (<=15s, <=20MB inline) via video_url; "
                    "describe the edit or 'Extend this video...' in the prompt "
                    "(extensions: 3–10s per turn, up to 30s total). For targeted edits, append "
                    "'Keep everything else the same' (editing preserves source audio). Pass an "
                    "earlier Gemini request_id/interaction_id as source_request_id for "
                    "multi-turn edits or extensions without re-uploading."
                ),
                "params": ["duration", "resolution"],
                "resolutions": list(_VALID_RESOLUTIONS),
                "min_duration": MIN_DURATION,
                "max_duration": MAX_DURATION,
            },
            "description_notes": [
                (
                    "First + last frame (image_url + end_image_url) supports 3–10s duration "
                    "(11–15s requires text-to-video, single image_url, or R2V)."
                ),
                (
                    "Reference videos (reference_video_urls) support up to 3 clips for 3–10s "
                    "videos and at most 1 clip for 11–15s videos (new generation only; ~3s clips ideal)."
                ),
                (
                    "For a single unbroken shot with no scene cuts, state 'single continuous shot, "
                    "no scene cuts' explicitly in the prompt."
                ),
            ],
        }

    def generate(
        self,
        prompt: str,
        *,
        model: str | None = None,
        image_url: str | None = None,
        reference_image_urls: list[str] | None = None,
        duration: int | None = None,
        aspect_ratio: str | None = None,
        resolution: str | None = None,
        negative_prompt: str | None = None,
        audio: bool | None = None,
        seed: int | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        del negative_prompt, audio, seed  # Omni 1.2 Flash has always-on audio & no seed/negative_prompt

        aspect_fallback = aspect_ratio or DEFAULT_ASPECT_RATIO
        cleaned_prompt = _client.normalize_prompt(prompt)
        if not cleaned_prompt:
            return error_response(
                error="Prompt is required and must be a non-empty string",
                error_type="invalid_argument",
                provider=self.name,
                aspect_ratio=aspect_fallback,
            )

        api_key = _client.resolve_api_key()
        if not api_key:
            return error_response(
                error=(
                    f"{_client.API_KEY_ENV} not set. Run `hermes tools` -> Video "
                    "Generation -> Google Gemini (Omni 1.2 Flash) to configure."
                ),
                error_type="auth_required",
                provider=self.name,
                aspect_ratio=aspect_fallback,
            )

        model_id, _meta = resolve_video_model(model)

        def fail(error: str, error_type: str, *, aspect: str = aspect_fallback) -> dict[str, Any]:
            return error_response(
                error=error,
                error_type=error_type,
                provider=self.name,
                model=model_id,
                prompt=cleaned_prompt,
                aspect_ratio=aspect,
            )

        validated, input_err = _validate_video_inputs(
            self.capabilities(),
            image_url=image_url,
            end_image_raw=kwargs.get("end_image_url"),
            reference_image_urls=reference_image_urls,
            reference_video_urls_raw=kwargs.get("reference_video_urls"),
            video_url_raw=kwargs.get("video_url"),
            source_request_id_raw=kwargs.get("source_request_id"),
            duration=duration,
            resolution=resolution,
            aspect_ratio=aspect_ratio,
        )
        if input_err is not None or validated is None:
            return fail(input_err or "Invalid video input", "invalid_argument")

        video_cfg = _load_effective_video_config()
        store_opt_out = video_cfg.get("store") is False
        if store_opt_out and validated.previous_interaction_id:
            return fail(
                "Multi-turn video editing/extension via source_request_id requires server-side "
                "interaction storage, which is disabled because store=false is configured. "
                "Set plugins.gemini-studio.store to true (note: Google AI Studio retains stored "
                "interactions by default for 55 days on Paid Tier or 1 day on Free Tier) to allow "
                "continuations, or pass video_url directly as a new request instead.",
                "invalid_argument",
            )
        effective_aspect, effective_res, effective_duration, param_err = (
            _resolve_and_validate_video_params(
                validated,
                duration=duration,
                aspect_ratio=aspect_ratio,
                resolution=resolution,
                video_cfg=video_cfg,
            )
        )
        resolved_aspect = effective_aspect or DEFAULT_ASPECT_RATIO
        if param_err is not None:
            return fail(param_err, "invalid_argument", aspect=resolved_aspect)

        try:
            media_parts, modality = _load_video_media_parts(validated)
        except Exception as exc:
            logger.debug("Invalid media input for Gemini video generation", exc_info=True)
            return fail(
                f"Invalid media input for Gemini video generation: {exc}",
                "invalid_media_input",
                aspect=resolved_aspect,
            )

        payload = _build_video_request_payload(
            model_id=model_id,
            prompt=cleaned_prompt,
            media_parts=media_parts,
            aspect_ratio=effective_aspect,
            resolution=effective_res,
            duration=effective_duration,
            previous_interaction_id=validated.previous_interaction_id,
            store_opt_out=store_opt_out,
        )

        timeout = _select_video_timeout(effective_res, effective_duration)
        api_base = _client.resolve_api_base()
        # Gemini Omni 1.2 Flash currently requires /v1beta/interactions (/v1 returns 404).
        body, failure = _client.post_interaction(
            payload,
            api_key=api_key,
            api_base=api_base,
            use_beta=True,
            timeout=timeout,
            operation="Gemini video generation",
        )
        if failure is not None:
            return fail(failure.error, failure.error_type, aspect=resolved_aspect)
        if body is None:
            return fail(
                "Gemini returned an unexpected empty response",
                "invalid_response",
                aspect=resolved_aspect,
            )

        body, poll_failure = _poll_video_interaction(
            body,
            api_key=api_key,
            api_base=api_base,
            max_wait_seconds=timeout[1],
        )
        if poll_failure is not None:
            return fail(poll_failure.error, poll_failure.error_type, aspect=resolved_aspect)
        if body is None:
            return fail(
                "Gemini returned an unexpected empty poll response",
                "invalid_response",
                aspect=resolved_aspect,
            )

        video_ref, outputs, save_err, save_err_type = _extract_and_save_video(
            body,
            api_base=api_base,
            api_key=api_key,
            is_video_edit=validated.is_video_edit,
            previous_interaction_id=validated.previous_interaction_id,
        )
        if save_err is not None or video_ref is None or outputs is None:
            return fail(
                save_err or "Gemini video generation failed",
                save_err_type or "api_error",
                aspect=resolved_aspect,
            )

        return _build_video_success_result(
            video_ref=video_ref,
            model_id=model_id,
            prompt=cleaned_prompt,
            modality=modality,
            aspect_ratio=resolved_aspect,
            duration=effective_duration,
            resolution=effective_res,
            provider_name=self.name,
            outputs=outputs,
        )

"""Google Gemini (Nano Banana) image generation & editing provider for Hermes Gemini Studio.

Uses the shared Interactions API core (:mod:`._client`) and bounded multimedia
loader (:mod:`._media`) to expose Nano Banana 3, 2.1, Pro, 2, and 2 Lite under
Hermes's ``image_generate`` provider name ``"gemini"``.
"""

from __future__ import annotations

import base64
import logging
from typing import Any

from agent.image_gen_provider import (
    DEFAULT_ASPECT_RATIO,
    ImageGenProvider,
    error_response,
    normalize_reference_images,
    resolve_aspect_ratio,
    save_b64_image,
    success_response,
)

from . import _client, _media

logger = logging.getLogger(__name__)

MODEL_ENV = "GEMINI_IMAGE_MODEL"

_HIGH_RES_SIZES = frozenset({"4K", "8K"})
_BETA_ONLY_SIZES = frozenset({"8K"})
_DEFAULT_MAX_REFS = 14

_ASPECT_RATIOS: dict[str, str] = {
    "landscape": "16:9",
    "square": "1:1",
    "portrait": "9:16",
}
_VALID_IMAGE_SIZES = frozenset({"512", "1K", "2K", "4K", "8K"})
# Nano Banana models reject thinking_level="low" (400 INVALID_ARGUMENT).
_VALID_THINKING_LEVELS = frozenset({"minimal", "medium", "high"})
_HERMES_THINKING_MAP: dict[str, str] = {"fast": "minimal", "high": "high"}

_MODELS: dict[str, dict[str, Any]] = {
    "gemini-nano-banana-3": {
        "display": "Nano Banana 3 (Paid Tier)",
        "speed": "~15s",
        "strengths": "Flagship precision generation & multi-ref editing; 1K/2K/4K/8K, thinking",
        "price": "~$0.05–0.24/image",
        "max_refs": 14,
        "resolutions": ("1K", "2K", "4K", "8K"),
        "thinking_levels": ("minimal", "medium", "high"),
    },
    "gemini-nano-banana-2.1": {
        "display": "Nano Banana 2.1",
        "speed": "~5s",
        "strengths": "High-efficiency workhorse: strong quality, text rendering, 14 refs, 1K/2K/4K",
        "price": "~$0.04–0.12/image",
        "max_refs": 14,
        "resolutions": ("1K", "2K", "4K"),
        "thinking_levels": ("minimal", "medium", "high"),
    },
    "gemini-3-pro-image": {
        "display": "Nano Banana Pro (Gemini 3 Pro Image)",
        "speed": "~10s",
        "strengths": "Complex prompts, reasoning depth, brand & text fidelity, 1K/2K/4K",
        "price": "~$0.13/image",
        "max_refs": 14,
        "resolutions": ("1K", "2K", "4K"),
        "thinking_levels": (),
    },
    "gemini-3.1-flash-image": {
        "display": "Nano Banana 2 (Gemini 3.1 Flash Image)",
        "speed": "~4s",
        "strengths": "Fast generation, 512/1K/2K/4K output, multi-reference consistency",
        "price": "~$0.04/image",
        "max_refs": 14,
        "resolutions": ("512", "1K", "2K", "4K"),
        "thinking_levels": ("minimal", "high"),
    },
    "gemini-3.1-flash-lite-image": {
        "display": "Nano Banana 2 Lite (Gemini 3.1 Flash Lite Image)",
        "speed": "<2s",
        "strengths": "Fastest & lowest-cost Gemini image model",
        "price": "~$0.02/image",
        "max_refs": 4,
        "resolutions": ("1K",),
        "thinking_levels": ("minimal", "high"),
    },
}
DEFAULT_MODEL = "gemini-nano-banana-2.1"


def _load_effective_image_config() -> dict[str, Any]:
    """Merge legacy ``image_gen.gemini`` settings with ``plugins.gemini-studio`` settings.

    ``plugins.gemini-studio`` (and ``plugins.entries.gemini-studio.settings``)
    takes precedence over legacy ``image_gen.gemini``.
    """
    return {
        **_client.load_section_config("image_gen", "gemini"),
        **_client.load_plugin_config(),
    }


def resolve_image_model(caller_model: str | None = None) -> tuple[str, dict[str, Any]]:
    """Resolve ``(model_id, meta)`` with passthrough for custom/future Gemini models.

    Precedence:
    1. ``caller_model`` kwarg (known catalog model, or explicit ``gemini-*`` passthrough)
    2. ``GEMINI_IMAGE_MODEL`` env var from active secret scope (known catalog model)
    3. ``plugins.gemini-studio.image_model`` → ``plugins.gemini-studio.model`` →
       ``image_gen.gemini.image_model`` → ``image_gen.gemini.model`` →
       ``image_gen.model`` (known catalog model)
    4. Custom/future model passthrough from ``GEMINI_IMAGE_MODEL``,
       ``plugins.gemini-studio`` (``image_model`` / ``model``), or
       ``image_gen.gemini`` (``image_model`` / ``model``) — never top-level
       ``image_gen.model``, which may belong to another provider.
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
    image_gen_cfg = _client.load_section_config("image_gen")
    legacy_gemini = image_gen_cfg.get("gemini")
    legacy_cfg = legacy_gemini if isinstance(legacy_gemini, dict) else {}

    scoped_candidates = (
        env_override,
        plugin_cfg.get("image_model"),
        plugin_cfg.get("model"),
        legacy_cfg.get("image_model"),
        legacy_cfg.get("model"),
    )

    for candidate in scoped_candidates:
        if isinstance(candidate, str) and candidate.strip():
            chosen = candidate.strip()
            if chosen in _MODELS:
                return chosen, _MODELS[chosen]
            return chosen, {"display": chosen, "api_model": chosen}

    top_level = image_gen_cfg.get("model")
    if isinstance(top_level, str) and top_level.strip() in _MODELS:
        chosen = top_level.strip()
        return chosen, _MODELS[chosen]

    return DEFAULT_MODEL, _MODELS[DEFAULT_MODEL]


def normalize_image_size(value: Any) -> str | None:
    """Normalize an image size tier string (``512``, ``1K``, ``2K``, ``4K``, ``8K``)."""
    if not isinstance(value, str):
        return None
    cleaned = value.strip().upper()
    return cleaned if cleaned in _VALID_IMAGE_SIZES else None


def resolve_image_size(
    caller_resolution: Any,
    meta: dict[str, Any],
    *,
    image_cfg: dict[str, Any] | None = None,
) -> str | None:
    """Resolve ``image_size`` from tool arg → config, gated by model support."""
    cfg = _load_effective_image_config() if image_cfg is None else image_cfg
    candidates = (caller_resolution, cfg.get("image_size"), cfg.get("resolution"))
    chosen = next((norm for c in candidates if (norm := normalize_image_size(c))), None)
    if not chosen:
        return None
    if "resolutions" in meta:
        allowed = meta["resolutions"]
        return chosen if allowed and chosen in allowed else None
    return chosen


def normalize_thinking_level(value: Any) -> str | None:
    """Normalize ``thinking_level`` (never emits ``low``)."""
    if not isinstance(value, str):
        return None
    cleaned = value.strip().lower()
    mapped = _HERMES_THINKING_MAP.get(cleaned, cleaned)
    return mapped if mapped in _VALID_THINKING_LEVELS else None


def resolve_thinking_level(
    caller_thinking: Any,
    meta: dict[str, Any],
    *,
    image_cfg: dict[str, Any] | None = None,
) -> str | None:
    """Resolve ``generation_config.thinking_level`` from tool arg → config, gated by model."""
    cfg = _load_effective_image_config() if image_cfg is None else image_cfg
    candidates = (caller_thinking, cfg.get("thinking_level"))
    chosen = next((norm for c in candidates if (norm := normalize_thinking_level(c))), None)
    if not chosen:
        return None
    if "thinking_levels" in meta:
        allowed = meta["thinking_levels"]
        return chosen if allowed and chosen in allowed else None
    return chosen


def _collect_source_images(
    image_url: str | None,
    reference_image_urls: list[str] | None,
    *,
    limit: int,
) -> list[str]:
    sources: list[str] = []
    if isinstance(image_url, str) and image_url.strip():
        sources.append(image_url.strip())
    sources.extend(normalize_reference_images(reference_image_urls) or [])
    return sources[:limit]


def _load_input_image_parts(
    image_url: str | None,
    reference_image_urls: list[str] | None,
    *,
    limit: int,
) -> list[dict[str, str]]:
    values = _collect_source_images(image_url, reference_image_urls, limit=limit)
    batch = [(value, ("image",), None) for value in values]
    loaded_items = _media.load_media_batch(batch)
    return [_media.to_interaction_content_part(loaded) for loaded in loaded_items]


def _build_request_payload(
    *,
    model_id: str,
    prompt: str,
    image_parts: list[dict[str, str]],
    gemini_aspect: str,
    image_size: str | None,
    thinking_level: str | None,
    store_opt_out: bool,
) -> dict[str, Any]:
    response_format: dict[str, Any] = {"type": "image", "aspect_ratio": gemini_aspect}
    if image_size:
        response_format["image_size"] = image_size

    input_payload: Any = (
        [{"type": "text", "text": prompt}, *image_parts] if image_parts else prompt
    )
    payload: dict[str, Any] = {
        "model": model_id,
        "input": input_payload,
        "response_format": response_format,
    }
    if thinking_level:
        payload["generation_config"] = {"thinking_level": thinking_level}
    if store_opt_out:
        payload["store"] = False
    return payload


class GeminiImageGenProvider(ImageGenProvider):
    """Google Gemini (Nano Banana) Interactions API image generation backend."""

    @property
    def name(self) -> str:
        return "gemini"

    @property
    def display_name(self) -> str:
        return "Google Gemini (Nano Banana)"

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
            }
            for model_id, meta in _MODELS.items()
        ]

    def default_model(self) -> str | None:
        return DEFAULT_MODEL

    def get_setup_schema(self) -> dict[str, Any]:
        return {
            "name": "Google Gemini (Nano Banana)",
            "badge": "paid",
            "tag": "Nano Banana 3, 2.1, Pro, 2 & 2 Lite natively via GEMINI_API_KEY",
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
        _model_id, meta = resolve_image_model()
        max_refs = meta.get("max_refs", _DEFAULT_MAX_REFS)
        caps: dict[str, Any] = {
            "modalities": ["text", "image"],
            "max_reference_images": max_refs,
            "max_source_images": max_refs,
        }
        controls: list[str] = []
        if "resolutions" not in meta or "2K" in meta.get("resolutions", ()):
            controls.append("resolution")
        if "thinking_levels" not in meta or meta.get("thinking_levels"):
            controls.append("thinking")
        if controls:
            caps["creative_controls"] = controls
        return caps

    def generate(
        self,
        prompt: str,
        aspect_ratio: str = DEFAULT_ASPECT_RATIO,
        *,
        image_url: str | None = None,
        reference_image_urls: list[str] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        prompt = _client.normalize_prompt(prompt)
        aspect = resolve_aspect_ratio(aspect_ratio)
        if not prompt:
            return error_response(
                error="Prompt is required and must be a non-empty string",
                error_type="invalid_argument",
                provider="gemini",
                aspect_ratio=aspect,
            )

        api_key = _client.resolve_api_key()
        if not api_key:
            return error_response(
                error=(
                    f"{_client.API_KEY_ENV} not set. Run `hermes tools` -> Image "
                    "Generation -> Google Gemini (Nano Banana) to configure."
                ),
                error_type="auth_required",
                provider="gemini",
                aspect_ratio=aspect,
            )

        model_id, meta = resolve_image_model(kwargs.get("model"))
        max_refs = meta.get("max_refs", _DEFAULT_MAX_REFS)

        def fail(error: str, error_type: str) -> dict[str, Any]:
            return error_response(
                error=error,
                error_type=error_type,
                provider="gemini",
                model=model_id,
                prompt=prompt,
                aspect_ratio=aspect,
            )

        try:
            image_parts = _load_input_image_parts(image_url, reference_image_urls, limit=max_refs)
        except Exception as exc:
            logger.debug("Invalid image input for Gemini image editing", exc_info=True)
            return fail(
                f"Invalid image input for Gemini image editing: {exc}",
                "invalid_image_input",
            )

        image_cfg = _load_effective_image_config()
        gemini_aspect = _ASPECT_RATIOS.get(aspect, "16:9")
        image_size = resolve_image_size(kwargs.get("resolution"), meta, image_cfg=image_cfg)
        thinking_level = resolve_thinking_level(kwargs.get("thinking"), meta, image_cfg=image_cfg)
        payload = _build_request_payload(
            model_id=model_id,
            prompt=prompt,
            image_parts=image_parts,
            gemini_aspect=gemini_aspect,
            image_size=image_size,
            thinking_level=thinking_level,
            store_opt_out=(image_cfg.get("store") is False),
        )

        use_beta = image_size in _BETA_ONLY_SIZES
        timeout = _client.HIGH_RES_TIMEOUT if image_size in _HIGH_RES_SIZES else _client.DEFAULT_TIMEOUT

        api_base = _client.resolve_api_base()
        body, failure = _client.post_interaction(
            payload,
            api_key=api_key,
            api_base=api_base,
            use_beta=use_beta,
            timeout=timeout,
            operation="Gemini image generation",
        )
        if failure is not None:
            return fail(failure.error, failure.error_type)
        if body is None:
            return fail("Gemini returned an unexpected empty response", "invalid_response")

        if body.get("status") in ("failed", "cancelled"):
            return fail(
                _client.format_empty_output_error(
                    body,
                    (),
                    operation="Gemini image generation",
                    expected_kind="an image",
                ),
                "api_error",
            )

        outputs = _client.extract_interaction_outputs(body, media_types=("image",))
        last_image = outputs.last_media("image")
        if last_image is None:
            return fail(
                _client.format_empty_output_error(
                    body,
                    outputs.texts,
                    operation="Gemini image generation",
                    expected_kind="an image",
                ),
                "empty_response",
            )
        ext = _media.extension_for_mime(last_image.mime_type, default="png")
        try:
            if last_image.data:
                image_b64 = last_image.data
            elif last_image.uri:
                raw_img = _media.download_output_media_bytes(
                    last_image.uri,
                    api_base=api_base,
                    api_key=api_key,
                    max_bytes=_media.MAX_OUTPUT_IMAGE_BYTES,
                )
                image_b64 = base64.b64encode(raw_img).decode("ascii")
            else:
                return fail(
                    "Gemini image output contained neither base64 data nor a download URI",
                    "invalid_response",
                )
            image_ref = str(save_b64_image(image_b64, prefix="gemini", extension=ext))
        except Exception as exc:
            logger.debug("Could not save Gemini image to cache", exc_info=True)
            return fail(f"Could not save Gemini image to cache: {exc}", "io_error")

        extra: dict[str, Any] = {"gemini_aspect_ratio": gemini_aspect}
        if outputs.interaction_id:
            extra["interaction_id"] = outputs.interaction_id
        if image_size:
            extra["image_size"] = image_size
        if thinking_level:
            extra["thinking_level"] = thinking_level
        if outputs.texts:
            extra["text"] = "\n".join(outputs.texts)

        return success_response(
            image=image_ref,
            model=model_id,
            prompt=prompt,
            aspect_ratio=aspect,
            provider="gemini",
            modality="image" if image_parts else "text",
            extra=extra,
        )

"""Shared Google Gemini Interactions REST API core for Hermes Gemini Studio.

Provides configuration loading, profile-scoped credential resolution via
``agent.secret_scope``, ``v1`` / ``v1beta`` endpoint routing, HTTP transport
with structured error classification, and ``steps`` output parsing for image,
video, audio, and text modalities.

Uses only published Hermes plugin APIs from ``plugin_api.json`` and
``requests`` (zero extra SDK dependencies).
"""

from __future__ import annotations

import logging
from collections.abc import Collection
from typing import Any, NamedTuple
from urllib.parse import quote, urlsplit

import requests
from agent.secret_scope import get_secret, get_secret_str
from hermes_cli.config import load_config
from hermes_cli.version_info import hermes_user_agent

logger = logging.getLogger(__name__)

PLUGIN_NAME = "gemini-studio"
DEFAULT_API_BASE = "https://generativelanguage.googleapis.com"
API_REVISION = "2026-05-20"

API_KEY_ENV = "GEMINI_API_KEY"
API_KEY_ENVS = ("GEMINI_API_KEY", "GOOGLE_API_KEY")
BASE_URL_ENV = "GEMINI_BASE_URL"

DEFAULT_TIMEOUT: tuple[int, int] = (20, 120)
HIGH_RES_TIMEOUT: tuple[int, int] = (20, 300)

_DEFAULT_MIME_BY_TYPE: dict[str, str] = {
    "image": "image/png",
    "video": "video/mp4",
    "audio": "audio/mpeg",
}


class HttpFailure(NamedTuple):
    """Structured HTTP or transport error from a Gemini Interactions call."""

    error: str
    error_type: str


class MediaOutput(NamedTuple):
    """Single media item extracted from an Interactions ``model_output`` step."""

    media_type: str
    data: str | None
    mime_type: str
    uri: str | None = None


class InteractionOutputs(NamedTuple):
    """Parsed multimedia and text outputs from a Gemini Interaction response."""

    media: tuple[MediaOutput, ...]
    texts: tuple[str, ...]
    interaction_id: str | None = None
    status: str | None = None

    def last_media(self, media_type: str | None = None) -> MediaOutput | None:
        """Return the last extracted media item (optionally filtered by type)."""
        for item in reversed(self.media):
            if media_type is None or item.media_type == media_type:
                return item
        return None


def load_raw_config() -> dict[str, Any]:
    """Load Hermes ``config.yaml`` as a mapping; returns ``{}`` on failure."""
    try:
        cfg = load_config()
        return cfg if isinstance(cfg, dict) else {}
    except Exception:
        logger.debug("Could not load Hermes config", exc_info=True)
        return {}


def load_section_config(*keys: str) -> dict[str, Any]:
    """Traverse nested mapping keys inside Hermes ``config.yaml`` safely."""
    current: Any = load_raw_config()
    for key in keys:
        if not isinstance(current, dict):
            return {}
        current = current.get(key)
    return current if isinstance(current, dict) else {}


def load_plugin_config(plugin_name: str = PLUGIN_NAME) -> dict[str, Any]:
    """Read plugin settings for ``plugins.<plugin_name>`` from ``config.yaml``.

    Supports both direct ``plugins.<plugin_name>`` mappings and Hermes's
    managed settings path ``plugins.entries.<plugin_name>.settings`` (the
    latter taking precedence when both are present).
    """
    cfg = load_raw_config()
    plugins_cfg = cfg.get("plugins")
    if not isinstance(plugins_cfg, dict):
        return {}

    merged: dict[str, Any] = {}
    direct = plugins_cfg.get(plugin_name)
    if isinstance(direct, dict):
        merged.update(direct)

    entries = plugins_cfg.get("entries")
    if isinstance(entries, dict):
        entry = entries.get(plugin_name)
        if isinstance(entry, dict):
            settings = entry.get("settings")
            if isinstance(settings, dict):
                merged.update(settings)

    return merged


def resolve_api_key() -> str | None:
    """Return the first non-empty Gemini API key from the active secret scope."""
    for env_name in API_KEY_ENVS:
        raw = get_secret(env_name)
        if isinstance(raw, str):
            cleaned = raw.strip()
            if cleaned:
                return cleaned
    return None


def resolve_api_base() -> str:
    """Resolve the Gemini API base URL from the active secret scope."""
    raw = get_secret_str(BASE_URL_ENV).strip().rstrip("/")
    return raw or DEFAULT_API_BASE


def normalize_prompt(prompt: Any) -> str:
    """Safely normalize a prompt input; non-string inputs normalize to ``""``."""
    return prompt.strip() if isinstance(prompt, str) else ""


def is_same_origin(url: str, reference_base: str) -> bool:
    """Return True when ``url`` and ``reference_base`` share exact scheme, host, and port."""
    try:
        target = urlsplit(url)
        ref = urlsplit(reference_base)
    except ValueError:
        return False
    t_scheme = (target.scheme or "").lower()
    r_scheme = (ref.scheme or "").lower()
    if t_scheme not in ("http", "https") or t_scheme != r_scheme:
        return False
    t_host = (target.hostname or "").lower()
    r_host = (ref.hostname or "").lower()
    if not t_host or t_host != r_host:
        return False
    default_port = 443 if t_scheme == "https" else 80
    try:
        t_port = target.port or default_port
        r_port = ref.port or default_port
    except ValueError:
        return False
    return t_port == r_port


def build_interactions_url(api_base: str, *, use_beta: bool = False) -> str:
    """Build the ``/v1/interactions`` or ``/v1beta/interactions`` endpoint URL.

    Strips accidental trailing ``/interactions`` suffixes, preserves an explicit
    ``/v1beta`` suffix on ``api_base``, and upgrades ``/v1`` to ``/v1beta`` when
    ``use_beta`` is True.
    """
    base = (api_base or DEFAULT_API_BASE).strip().rstrip("/")
    if not base:
        base = DEFAULT_API_BASE
    if base.endswith("/interactions"):
        base = base.removesuffix("/interactions").rstrip("/")
    if base.endswith("/v1beta"):
        return f"{base}/interactions"
    if base.endswith("/v1"):
        base = base.removesuffix("/v1")
    version = "v1beta" if use_beta else "v1"
    return f"{base}/{version}/interactions"


def build_interaction_get_url(
    api_base: str,
    interaction_id: str,
    *,
    use_beta: bool = False,
) -> str:
    """Build the ``GET /v1[beta]/interactions/{interaction_id}`` polling URL."""
    cleaned_id = (interaction_id or "").strip()
    if not cleaned_id:
        raise ValueError("interaction_id must be a non-empty string")
    base_url = build_interactions_url(api_base, use_beta=use_beta)
    return f"{base_url}/{quote(cleaned_id, safe='')}"


def build_headers(api_key: str, *, include_content_type: bool = True) -> dict[str, str]:
    """Build standard HTTP headers for the Gemini Interactions REST API."""
    headers = {
        "x-goog-api-key": api_key,
        "Api-Revision": API_REVISION,
        "User-Agent": hermes_user_agent("Hermes-Agent"),
    }
    if include_content_type:
        headers["Content-Type"] = "application/json"
    return headers


def extract_error_message(response: Any, exc: Exception) -> str:
    """Extract a concise error message from Google REST dict or list error bodies."""
    if response is None:
        return str(exc)
    try:
        parsed = response.json()
    except (ValueError, TypeError, AttributeError):
        return (getattr(response, "text", "") or str(exc))[:300]
    if isinstance(parsed, list) and parsed:
        parsed = parsed[0]
    if isinstance(parsed, dict):
        err = parsed.get("error")
        if isinstance(err, dict):
            msg = err.get("message")
            status = err.get("status")
            if msg and status:
                return f"{status}: {msg}"
            if msg:
                return str(msg)
        elif isinstance(err, str) and err.strip():
            return err.strip()
    return (getattr(response, "text", "") or str(exc))[:300]


def classify_http_error(
    exc: Exception,
    *,
    operation: str = "Gemini interaction",
    read_timeout: float = DEFAULT_TIMEOUT[1],
) -> HttpFailure:
    """Classify a ``requests`` exception into a structured :class:`HttpFailure`."""
    if isinstance(exc, requests.HTTPError):
        resp = exc.response
        status = resp.status_code if resp is not None else 0
        message = extract_error_message(resp, exc)
        return HttpFailure(f"{operation} failed ({status}): {message}", "api_error")
    if isinstance(exc, requests.Timeout):
        return HttpFailure(f"{operation} timed out ({int(read_timeout)}s)", "timeout")
    if isinstance(exc, requests.ConnectionError):
        return HttpFailure(f"Gemini connection error: {exc}", "connection_error")
    if isinstance(exc, requests.RequestException):
        return HttpFailure(f"Gemini request failed: {exc}", "api_error")
    return HttpFailure(f"{operation} failed: {exc}", "api_error")


def _reject_redirect_response(
    response: Any,
    *,
    operation: str,
) -> HttpFailure | None:
    """Reject 3xx replies so ``x-goog-api-key`` never follows a redirect off-host."""
    status = getattr(response, "status_code", None)
    if isinstance(status, int) and not isinstance(status, bool) and 300 <= status < 400:
        close = getattr(response, "close", None)
        if callable(close):
            close()
        return HttpFailure(
            f"{operation} failed ({status}): unexpected redirect refused to keep API key on the configured host",
            "api_error",
        )
    return None


def _parse_json_object_response(
    response: Any,
    *,
    operation: str,
) -> tuple[dict[str, Any] | None, HttpFailure | None]:
    try:
        parsed = response.json()
    except ValueError as exc:
        logger.debug("%s returned invalid JSON", operation, exc_info=True)
        return None, HttpFailure(f"Gemini returned invalid JSON: {exc}", "invalid_response")

    if not isinstance(parsed, dict):
        return None, HttpFailure("Gemini returned an unexpected non-object response", "invalid_response")

    return parsed, None


def post_interaction(
    payload: dict[str, Any],
    *,
    api_key: str,
    api_base: str | None = None,
    use_beta: bool = False,
    timeout: tuple[int, int] = DEFAULT_TIMEOUT,
    session: requests.Session | None = None,
    operation: str = "Gemini interaction",
) -> tuple[dict[str, Any] | None, HttpFailure | None]:
    """POST a JSON payload to the Gemini Interactions API and parse the object response."""
    url = build_interactions_url(api_base or resolve_api_base(), use_beta=use_beta)
    headers = build_headers(api_key, include_content_type=True)
    read_timeout = timeout[1]
    requester = session if session is not None else requests

    try:
        response = requester.post(
            url,
            headers=headers,
            json=payload,
            timeout=timeout,
            allow_redirects=False,
        )
        if failure := _reject_redirect_response(response, operation=operation):
            return None, failure
        response.raise_for_status()
    except requests.RequestException as exc:
        logger.debug("%s HTTP request failed", operation, exc_info=True)
        return None, classify_http_error(exc, operation=operation, read_timeout=read_timeout)

    return _parse_json_object_response(response, operation=operation)


def get_interaction(
    interaction_id: str,
    *,
    api_key: str,
    api_base: str | None = None,
    use_beta: bool = False,
    timeout: tuple[int, int] = DEFAULT_TIMEOUT,
    session: requests.Session | None = None,
    operation: str = "Gemini interaction poll",
) -> tuple[dict[str, Any] | None, HttpFailure | None]:
    """GET an existing Gemini Interaction by ID (e.g. for ``background=True`` polling)."""
    try:
        url = build_interaction_get_url(api_base or resolve_api_base(), interaction_id, use_beta=use_beta)
    except ValueError as exc:
        return None, HttpFailure(str(exc), "invalid_argument")

    headers = build_headers(api_key, include_content_type=False)
    read_timeout = timeout[1]
    requester = session if session is not None else requests

    try:
        response = requester.get(
            url,
            headers=headers,
            timeout=timeout,
            allow_redirects=False,
        )
        if failure := _reject_redirect_response(response, operation=operation):
            return None, failure
        response.raise_for_status()
    except requests.RequestException as exc:
        logger.debug("%s HTTP request failed", operation, exc_info=True)
        return None, classify_http_error(exc, operation=operation, read_timeout=read_timeout)

    return _parse_json_object_response(response, operation=operation)


def _collect_output_blocks(
    blocks: Any,
    *,
    allowed_media: frozenset[str],
    interaction_id: str | None = None,
    status: str | None = None,
) -> InteractionOutputs:
    """Scan Interactions content blocks for matching media types and text notes."""
    media: list[MediaOutput] = []
    texts: list[str] = []
    if not isinstance(blocks, list):
        return InteractionOutputs(media=(), texts=(), interaction_id=interaction_id, status=status)

    for entry in blocks:
        if not isinstance(entry, dict):
            continue
        raw_kind = entry.get("type")
        if not isinstance(raw_kind, str):
            continue
        kind = raw_kind.strip().lower()
        if kind in allowed_media:
            raw_data = entry.get("data")
            raw_uri = entry.get("uri")
            data = raw_data.strip() if isinstance(raw_data, str) and raw_data.strip() else None
            uri = raw_uri.strip() if isinstance(raw_uri, str) and raw_uri.strip() else None
            if data is not None or uri is not None:
                raw_mime = entry.get("mime_type")
                default_mime = _DEFAULT_MIME_BY_TYPE.get(kind, "application/octet-stream")
                mime_type = (
                    raw_mime.strip().lower()
                    if isinstance(raw_mime, str) and raw_mime.strip()
                    else default_mime
                )
                media.append(MediaOutput(media_type=kind, data=data, mime_type=mime_type, uri=uri))
        elif kind == "text":
            text = entry.get("text")
            if isinstance(text, str) and text.strip():
                texts.append(text.strip())

    return InteractionOutputs(
        media=tuple(media),
        texts=tuple(texts),
        interaction_id=interaction_id,
        status=status,
    )


def extract_interaction_outputs(
    payload: dict[str, Any],
    *,
    media_types: Collection[str] = ("image",),
) -> InteractionOutputs:
    """Extract media, text, and metadata from Interactions ``steps`` (or legacy ``outputs``).

    Follows the Interactions ``steps`` schema (``Api-Revision: 2026-05-20``):
    reads only ``type == "model_output"`` steps, skipping ``thought`` and
    ``user_input`` steps. Falls back to legacy flat ``outputs`` only when
    ``steps`` is absent.
    """
    allowed = frozenset(t.strip().lower() for t in media_types if isinstance(t, str) and t.strip())
    raw_id = payload.get("id")
    interaction_id = raw_id.strip() if isinstance(raw_id, str) and raw_id.strip() else None
    raw_status = payload.get("status")
    status = raw_status.strip().lower() if isinstance(raw_status, str) and raw_status.strip() else None

    steps = payload.get("steps")
    if isinstance(steps, list):
        model_blocks: list[Any] = []
        for step in steps:
            if isinstance(step, dict) and step.get("type") == "model_output":
                content = step.get("content")
                if isinstance(content, list):
                    model_blocks.extend(content)
        return _collect_output_blocks(
            model_blocks,
            allowed_media=allowed,
            interaction_id=interaction_id,
            status=status,
        )
    return _collect_output_blocks(
        payload.get("outputs"),
        allowed_media=allowed,
        interaction_id=interaction_id,
        status=status,
    )


def format_empty_output_error(
    body: dict[str, Any],
    texts: Collection[str],
    *,
    operation: str = "Gemini interaction",
    expected_kind: str = "output",
) -> str:
    """Format a user-facing error message when an Interaction yields no expected media."""
    err = body.get("error")
    if isinstance(err, dict):
        msg = err.get("message") or err.get("code")
        if msg:
            return f"{operation} failed: {msg}"
    elif isinstance(err, str) and err.strip():
        return f"{operation} failed: {err.strip()}"
    status = body.get("status")
    if isinstance(status, str) and status in ("failed", "cancelled"):
        return f"Gemini interaction ended with status '{status}'"
    text_list = list(texts)
    if text_list:
        return f"Gemini returned text instead of {expected_kind}: {text_list[0][:300]}"
    return f"Gemini response contained no {expected_kind} output"

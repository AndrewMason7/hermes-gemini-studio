"""Shared bounded multimedia loader and magic-byte MIME sniffer for Hermes Gemini Studio.

Supports loading image, video, and audio inputs from:
- Base64 ``data:`` URIs (validated against magic bytes and byte caps)
- Remote ``http(s)://`` URLs (SSRF-checked via ``tools.url_safety`` and streamed
  with a hard byte cap)
- Local file paths (checked via ``agent.file_safety``, opened with
  ``os.O_NOFOLLOW`` and bounded via ``os.fstat`` before reading)

Uses strictly published Hermes plugin APIs from ``plugin_api.json``.
"""

from __future__ import annotations

import base64
import binascii
import errno
import os
import stat
from collections.abc import Collection, Sequence
from typing import Any, NamedTuple
from urllib.parse import urljoin

import requests
from agent.file_safety import get_read_block_error
from tools.url_safety import create_ssrf_safe_client, is_safe_url

from . import _client

DEFAULT_MAX_MEDIA_BYTES = 20 * 1024 * 1024
DEFAULT_MAX_TOTAL_MEDIA_BYTES = 40 * 1024 * 1024
MAX_OUTPUT_IMAGE_BYTES = 100 * 1024 * 1024
MAX_OUTPUT_AUDIO_BYTES = 100 * 1024 * 1024
MAX_OUTPUT_VIDEO_BYTES = 200 * 1024 * 1024
STREAM_CHUNK_BYTES = 64 * 1024
_MAX_DOWNLOAD_REDIRECTS = 5
ALL_MEDIA_TYPES = frozenset({"image", "video", "audio"})

MIME_TO_EXTENSION: dict[str, str] = {
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/jpg": "jpg",
    "image/webp": "webp",
    "image/gif": "gif",
    "image/heic": "heic",
    "image/heif": "heif",
    "video/mp4": "mp4",
    "video/webm": "webm",
    "video/quicktime": "mov",
    "audio/mpeg": "mp3",
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/flac": "flac",
    "audio/ogg": "ogg",
    "audio/mp4": "m4a",
    "audio/x-m4a": "m4a",
}

_HEIC_BRANDS = frozenset({b"heic", b"heix", b"hevc", b"hevx"})
_HEIF_BRANDS = frozenset({b"mif1", b"msf1", b"heif"})
_M4A_BRANDS = frozenset({b"M4A ", b"M4B ", b"M4P "})
_GENERIC_ISO_BRANDS = frozenset({b"isom", b"iso2", b"iso5", b"iso6", b"mp41", b"mp42"})
_MP4_BRANDS = _GENERIC_ISO_BRANDS | frozenset(
    {
        b"avc1",
        b"av01",
        b"M4V ",
        b"dash",
        b"cmfc",
        b"f4v ",
        b"3gp4",
        b"3gp5",
        b"3gp6",
    }
)


class LoadedMedia(NamedTuple):
    """Validated, base64-encoded multimedia payload ready for Gemini Interactions."""

    data_b64: str
    mime_type: str
    media_type: str  # "image" | "video" | "audio"


def extension_for_mime(mime_type: str, default: str = "bin") -> str:
    """Return a clean filename extension for a MIME type."""
    cleaned = (mime_type or "").strip().lower()
    return MIME_TO_EXTENSION.get(cleaned, default)


def _format_cap(max_bytes: int) -> str:
    if max_bytes >= 1024 * 1024 and max_bytes % (1024 * 1024) == 0:
        return f"{max_bytes // (1024 * 1024)}MB"
    return f"{max_bytes}B"


def _max_b64_chars(max_bytes: int) -> int:
    return (max_bytes * 4 // 3) + 64


def _classify_specific_ftyp_brand(brand: bytes) -> tuple[str, str] | None:
    """Classify non-generic ISO BMFF brands (HEIC/HEIF, QuickTime MOV, M4A)."""
    if brand in _HEIC_BRANDS:
        return ("image/heic", "image")
    if brand in _HEIF_BRANDS:
        return ("image/heif", "image")
    if brand == b"qt  ":
        return ("video/quicktime", "video")
    if brand in _M4A_BRANDS:
        return ("audio/mp4", "audio")
    return None


def _sniff_ftyp_brands(raw: bytes | bytearray) -> tuple[str, str] | None:
    """Classify ISO BMFF ``ftyp`` containers using major + compatible brands."""
    major = bytes(raw[8:12])
    specific = _classify_specific_ftyp_brand(major)
    if specific is not None:
        return specific

    box_size = int.from_bytes(raw[0:4], "big")
    scan_end = min(box_size if box_size >= 16 else len(raw), len(raw), 64)
    compat_brands = [bytes(raw[offset : offset + 4]) for offset in range(16, scan_end - 3, 4)]

    # Generic ISO major brands (e.g. ffmpeg M4A with major 'isom' and compat 'M4A ')
    # should defer to more specific compatible brands before defaulting to video/mp4.
    if major in _GENERIC_ISO_BRANDS:
        for compat in compat_brands:
            matched = _classify_specific_ftyp_brand(compat)
            if matched is not None:
                return matched
        return ("video/mp4", "video")

    if major in _MP4_BRANDS:
        return ("video/mp4", "video")

    for compat in compat_brands:
        matched = _classify_specific_ftyp_brand(compat)
        if matched is not None:
            return matched
    for compat in compat_brands:
        if compat in _MP4_BRANDS:
            return ("video/mp4", "video")

    return None


def _sniff_image_or_riff_mime(raw: bytes | bytearray) -> tuple[str, str] | None:
    if len(raw) >= 8 and raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return ("image/png", "image")
    if raw.startswith(b"\xff\xd8\xff"):
        return ("image/jpeg", "image")
    if len(raw) >= 6 and raw[:6] in (b"GIF87a", b"GIF89a"):
        return ("image/gif", "image")
    if len(raw) >= 12 and raw[:4] == b"RIFF":
        riff_type = raw[8:12]
        if riff_type == b"WEBP":
            return ("image/webp", "image")
        if riff_type == b"WAVE":
            return ("audio/wav", "audio")
    return None


def _is_mpeg_layer3_sync(raw: bytes | bytearray) -> bool:
    # 11-bit sync, valid version != 01, layer == 01, bitrate != 1111, sample rate != 11
    return (
        len(raw) >= 4
        and raw[0] == 0xFF
        and (raw[1] & 0xE0) == 0xE0
        and (raw[1] & 0x18) != 0x08
        and (raw[1] & 0x06) == 0x02
        and (raw[2] & 0xF0) != 0xF0
        and (raw[2] & 0x0C) != 0x0C
    )


def _sniff_audio_mime(raw: bytes | bytearray) -> tuple[str, str] | None:
    if len(raw) >= 4 and raw.startswith(b"fLaC"):
        return ("audio/flac", "audio")
    if len(raw) >= 4 and raw.startswith(b"OggS"):
        return ("audio/ogg", "audio")
    if raw.startswith(b"ID3") or _is_mpeg_layer3_sync(raw):
        return ("audio/mpeg", "audio")
    return None


def sniff_media_mime(raw: bytes | bytearray) -> tuple[str, str] | None:
    """Detect ``(mime_type, media_type)`` strictly from file magic bytes.

    Covers:
    - Images: PNG, JPEG, WebP, GIF, HEIC, HEIF
    - Videos: MP4, WebM, MOV (QuickTime)
    - Audio: MP3 (ID3 or MPEG Layer III frame sync), WAV, FLAC, OGG, M4A
    """
    if len(raw) < 3:
        return None
    if matched := _sniff_image_or_riff_mime(raw):
        return matched
    if len(raw) >= 12 and raw[4:8] == b"ftyp":
        return _sniff_ftyp_brands(raw)
    # EBML / WebM video (wider scan handles EBML header Void padding)
    if len(raw) >= 4 and raw.startswith(b"\x1a\x45\xdf\xa3") and b"webm" in raw[:128].lower():
        return ("video/webm", "video")
    return _sniff_audio_mime(raw)


def _normalize_allowed_types(allowed_media_types: Collection[str]) -> frozenset[str]:
    normalized = frozenset(
        t.strip().lower() for t in allowed_media_types if isinstance(t, str) and t.strip()
    )
    if not normalized:
        raise ValueError("At least one allowed media type must be specified")
    invalid = normalized - ALL_MEDIA_TYPES
    if invalid:
        raise ValueError(f"Unsupported media type filter(s): {', '.join(sorted(invalid))}")
    return normalized


def _encode_loaded_media(
    raw: bytes | bytearray,
    *,
    max_bytes: int,
    allowed_media_types: frozenset[str],
    too_big: str,
    unsupported: str,
) -> LoadedMedia:
    if not raw:
        raise ValueError(unsupported)
    if len(raw) > max_bytes:
        raise ValueError(too_big)
    detected = sniff_media_mime(raw)
    if detected is None:
        raise ValueError(unsupported)
    mime_type, media_type = detected
    if media_type not in allowed_media_types:
        allowed_label = ", ".join(sorted(allowed_media_types))
        raise ValueError(
            f"Unsupported media type '{media_type}' ({mime_type}); expected {allowed_label}"
        )
    return LoadedMedia(
        data_b64=base64.b64encode(raw).decode("ascii"),
        mime_type=mime_type,
        media_type=media_type,
    )


def _load_data_url(
    value: str,
    *,
    max_bytes: int,
    allowed_media_types: frozenset[str],
) -> LoadedMedia:
    if "," not in value:
        raise ValueError("Media data URL is missing a comma separator")
    header, data = value.split(",", 1)
    header_lc = header.lower()
    allowed_prefixes = tuple(f"data:{kind}/" for kind in sorted(allowed_media_types))
    if not header_lc.startswith(allowed_prefixes) or ";base64" not in header_lc:
        allowed_label = "/".join(sorted(allowed_media_types))
        raise ValueError(
            f"Only base64 data:{allowed_label} URLs are supported as Gemini media inputs"
        )
    stripped = data.strip()
    cap_label = _format_cap(max_bytes)
    if len(stripped) > _max_b64_chars(max_bytes):
        raise ValueError(f"Media data URL exceeds {cap_label} cap")
    try:
        raw = base64.b64decode(stripped, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"Media data URL contains invalid base64: {exc}") from exc
    return _encode_loaded_media(
        raw,
        max_bytes=max_bytes,
        allowed_media_types=allowed_media_types,
        too_big=f"Media data URL exceeds {cap_label} cap",
        unsupported="Media data URL does not contain supported media bytes",
    )


def _read_bounded_response(response: Any, url: str, *, max_bytes: int) -> bytearray:
    """Stream HTTP response bytes up to ``max_bytes`` to prevent unbounded memory use."""
    cap_label = _format_cap(max_bytes)
    content_length = response.headers.get("content-length") if hasattr(response, "headers") else None
    if content_length is not None:
        try:
            declared = int(content_length)
        except (TypeError, ValueError):
            declared = None
        if declared is not None and declared > max_bytes:
            raise ValueError(f"Media URL exceeds {cap_label} cap: {url}")

    buf = bytearray()
    for chunk in response.iter_bytes(chunk_size=STREAM_CHUNK_BYTES):
        if not chunk:
            continue
        if len(buf) + len(chunk) > max_bytes:
            raise ValueError(f"Media URL exceeds {cap_label} cap: {url}")
        buf.extend(chunk)
    return buf


def _load_remote_url(
    value: str,
    *,
    max_bytes: int,
    allowed_media_types: frozenset[str],
    timeout: float,
) -> LoadedMedia:
    if not is_safe_url(value):
        raise ValueError(f"Media URL failed the SSRF safety check: {value}")
    with (
        create_ssrf_safe_client(timeout=timeout, follow_redirects=True) as client,
        client.stream("GET", value) as response,
    ):
        response.raise_for_status()
        raw = _read_bounded_response(response, value, max_bytes=max_bytes)
    cap_label = _format_cap(max_bytes)
    return _encode_loaded_media(
        raw,
        max_bytes=max_bytes,
        allowed_media_types=allowed_media_types,
        too_big=f"Media URL exceeds {cap_label} cap: {value}",
        unsupported=f"Media URL did not return supported media bytes: {value}",
    )


def _load_local_file(
    value: str,
    *,
    max_bytes: int,
    allowed_media_types: frozenset[str],
) -> LoadedMedia:
    blocked = get_read_block_error(value)
    if blocked:
        raise ValueError(blocked)

    expanded = os.path.expanduser(value)
    if expanded != value:
        blocked = get_read_block_error(expanded)
        if blocked:
            raise ValueError(blocked)

    cap_label = _format_cap(max_bytes)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(expanded, flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError(f"Media input path must not be a symlink: {value}") from exc
        if exc.errno == errno.EISDIR:
            raise ValueError(f"Media input path is not a regular file: {value}") from exc
        raise ValueError(f"Media input path does not exist or cannot be opened: {value}") from exc

    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Media input path is not a regular file: {value}")
        if st.st_size <= 0:
            raise ValueError(f"Media input path is empty: {value}")
        if st.st_size > max_bytes:
            raise ValueError(f"Media input path exceeds {cap_label} cap: {value}")

        buf = bytearray()
        while True:
            chunk = os.read(fd, STREAM_CHUNK_BYTES)
            if not chunk:
                break
            if len(buf) + len(chunk) > max_bytes:
                raise ValueError(f"Media input path exceeds {cap_label} cap: {value}")
            buf.extend(chunk)
    finally:
        os.close(fd)

    return _encode_loaded_media(
        buf,
        max_bytes=max_bytes,
        allowed_media_types=allowed_media_types,
        too_big=f"Media input path exceeds {cap_label} cap: {value}",
        unsupported=f"Media input path does not contain supported media bytes: {value}",
    )


def load_media(
    source: str,
    *,
    max_bytes: int | None = None,
    allowed_media_types: Collection[str] = ALL_MEDIA_TYPES,
    timeout: float = 60.0,
) -> LoadedMedia:
    """Load and validate a media input from a ``data:`` URI, remote URL, or local file."""
    candidate = source.strip() if isinstance(source, str) else ""
    if not candidate:
        raise ValueError("Blank media input")
    effective_max = DEFAULT_MAX_MEDIA_BYTES if max_bytes is None else max_bytes
    if effective_max <= 0:
        raise ValueError("max_bytes must be positive")

    allowed = _normalize_allowed_types(allowed_media_types)
    lowered = candidate.lower()
    if lowered.startswith(("http://", "https://")):
        return _load_remote_url(
            candidate,
            max_bytes=effective_max,
            allowed_media_types=allowed,
            timeout=timeout,
        )
    if lowered.startswith("data:"):
        return _load_data_url(
            candidate,
            max_bytes=effective_max,
            allowed_media_types=allowed,
        )
    return _load_local_file(
        candidate,
        max_bytes=effective_max,
        allowed_media_types=allowed,
    )


def _estimated_raw_bytes(loaded: LoadedMedia) -> int:
    b64_len = len(loaded.data_b64)
    padding = 2 if loaded.data_b64.endswith("==") else (1 if loaded.data_b64.endswith("=") else 0)
    return max(0, (b64_len * 3) // 4 - padding)


def load_media_batch(
    items: Sequence[tuple[str, Collection[str], int | None]],
    *,
    max_total_bytes: int = DEFAULT_MAX_TOTAL_MEDIA_BYTES,
    timeout: float = 60.0,
) -> list[LoadedMedia]:
    """Load multiple media inputs while enforcing a strict cumulative raw-byte cap.

    Each entry in ``items`` is ``(source, allowed_media_types, per_item_max_bytes)``.
    The remaining cumulative budget is passed into each :func:`load_media` call so
    oversized batches fail fast before buffering excess bytes in RAM.
    """
    if max_total_bytes <= 0:
        raise ValueError("max_total_bytes must be positive")
    cap_label = _format_cap(max_total_bytes)
    remaining = max_total_bytes
    loaded_items: list[LoadedMedia] = []
    for source, allowed_types, per_item_cap in items:
        if remaining <= 0:
            raise ValueError(f"Total inline media inputs exceed {cap_label} cumulative cap")
        effective_cap = DEFAULT_MAX_MEDIA_BYTES if per_item_cap is None else per_item_cap
        bounded_cap = min(effective_cap, remaining)
        try:
            loaded = load_media(
                source,
                max_bytes=bounded_cap,
                allowed_media_types=allowed_types,
                timeout=timeout,
            )
        except ValueError as exc:
            if bounded_cap < effective_cap and "exceeds" in str(exc):
                raise ValueError(
                    f"Total inline media inputs exceed {cap_label} cumulative cap"
                ) from exc
            raise
        remaining -= _estimated_raw_bytes(loaded)
        loaded_items.append(loaded)
    return loaded_items


def _read_requests_bounded(response: Any, url: str, *, max_bytes: int) -> bytes:
    cap_label = _format_cap(max_bytes)
    content_length = response.headers.get("content-length") if hasattr(response, "headers") else None
    if content_length is not None:
        try:
            declared = int(content_length)
        except (TypeError, ValueError):
            declared = None
        if declared is not None and declared > max_bytes:
            raise ValueError(f"Output media URL exceeds {cap_label} cap: {url}")
    buf = bytearray()
    for chunk in response.iter_content(chunk_size=STREAM_CHUNK_BYTES):
        if not chunk:
            continue
        if len(buf) + len(chunk) > max_bytes:
            raise ValueError(f"Output media URL exceeds {cap_label} cap: {url}")
        buf.extend(chunk)
    return bytes(buf)


_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})


def _redirect_location(resp: Any, current_url: str) -> str | None:
    if not (resp.is_redirect or resp.status_code in _REDIRECT_STATUSES):
        return None
    location = resp.headers.get("location")
    if not location:
        raise ValueError(f"Redirect without Location header from {current_url}")
    return urljoin(current_url, location)


def _fetch_same_origin_hop(
    current_url: str,
    *,
    api_key: str,
    max_bytes: int,
    timeout: float,
) -> tuple[bytes | None, str | None]:
    headers = _client.build_headers(api_key, include_content_type=False) if api_key else {}
    with requests.get(
        current_url,
        headers=headers,
        timeout=(20, timeout),
        stream=True,
        allow_redirects=False,
    ) as resp:
        if next_url := _redirect_location(resp, current_url):
            return None, next_url
        resp.raise_for_status()
        raw = _read_requests_bounded(resp, current_url, max_bytes=max_bytes)
        if not raw:
            raise ValueError(f"Output media URL returned empty body: {current_url}")
        return raw, None


def _fetch_ssrf_safe_hop(
    current_url: str,
    *,
    max_bytes: int,
    timeout: float,
) -> tuple[bytes | None, str | None]:
    if not is_safe_url(current_url):
        raise ValueError(f"Output media URL failed the SSRF safety check: {current_url}")
    with (
        create_ssrf_safe_client(timeout=timeout, follow_redirects=False) as client,
        client.stream("GET", current_url) as resp,
    ):
        if next_url := _redirect_location(resp, current_url):
            return None, next_url
        resp.raise_for_status()
        buf = _read_bounded_response(resp, current_url, max_bytes=max_bytes)
        if not buf:
            raise ValueError(f"Output media URL returned empty body: {current_url}")
        return bytes(buf), None


def download_output_media_bytes(
    url: str,
    *,
    api_base: str,
    api_key: str,
    max_bytes: int = MAX_OUTPUT_AUDIO_BYTES,
    timeout: float = 120.0,
) -> bytes:
    """Download a URI-delivered Gemini output with origin-scoped auth and SSRF safety.

    - Sends ``x-goog-api-key`` ONLY when the current hop shares the exact origin
      ``(scheme, host, port)`` of the operator-configured ``api_base``.
    - Follows redirects manually (up to 5 hops) so ``x-goog-api-key`` is NEVER
      forwarded across a redirect to a third-party/GCS/CDN host.
    - Non-same-origin hops are strictly validated with ``is_safe_url`` +
      ``create_ssrf_safe_client``. Same-origin hops on a custom operator
      ``api_base`` (e.g. local proxy) use bounded streaming via ``requests``.
    """
    current_url = url.strip() if isinstance(url, str) else ""
    if not current_url:
        raise ValueError("Output media URL is empty")
    if max_bytes <= 0:
        raise ValueError("max_bytes must be positive")

    # Once any hop leaves api_base, auth is permanently disabled for the rest of the
    # redirect chain so a third-party redirect can never bounce back into api_base with credentials.
    can_send_auth = True
    for _ in range(_MAX_DOWNLOAD_REDIRECTS + 1):
        same_origin = _client.is_same_origin(current_url, api_base)
        if not same_origin:
            can_send_auth = False

        if can_send_auth and same_origin:
            raw, next_url = _fetch_same_origin_hop(
                current_url, api_key=api_key, max_bytes=max_bytes, timeout=timeout
            )
        else:
            raw, next_url = _fetch_ssrf_safe_hop(
                current_url, max_bytes=max_bytes, timeout=timeout
            )

        if next_url is not None:
            current_url = next_url
            continue
        assert raw is not None
        return raw

    raise ValueError(f"Output media URL exceeded {_MAX_DOWNLOAD_REDIRECTS} redirects: {url}")


def to_interaction_content_part(loaded: LoadedMedia) -> dict[str, str]:
    """Convert :class:`LoadedMedia` into a Gemini Interactions API content part."""
    return {
        "type": loaded.media_type,
        "data": loaded.data_b64,
        "mime_type": loaded.mime_type,
    }

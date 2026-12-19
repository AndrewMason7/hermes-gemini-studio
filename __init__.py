"""Hermes Gemini Studio: unified lightweight Google Gemini multimedia plugin.

Built on a shared Google Gemini Interactions REST API core (:mod:`._client`)
and bounded multimedia input pipeline (:mod:`._media`), using strictly
published Hermes plugin APIs from ``plugin_api.json`` and only ``requests``
as an external dependency (no Google/Gemini SDK).

Registers:
- :class:`GeminiImageGenProvider` (``provider="gemini"`` on ``image_generate``)
  for Nano Banana 3, 2.1, Pro, 2, and 2 Lite image generation & editing.
- :class:`GeminiVideoGenProvider` (``provider="gemini"`` on ``video_generate``)
  for Gemini Omni 1.2 Flash video generation, transitions, R2V, editing & extension.
- ``gemini_music_generate`` tool (gated by API key presence) for Lyria 4,
  Lyria 3.5, and Lyria 3 Clip music generation & multi-turn editing.
"""

from __future__ import annotations

from .image_provider import GeminiImageGenProvider
from .music_tool import TOOL_NAME as MUSIC_TOOL_NAME
from .music_tool import generate_music, register_music_tool
from .video_provider import GeminiVideoGenProvider

__all__ = [
    "MUSIC_TOOL_NAME",
    "GeminiImageGenProvider",
    "GeminiVideoGenProvider",
    "generate_music",
    "register",
    "register_music_tool",
]


def register(ctx) -> None:
    """Plugin entry point — register Gemini Studio image, video, and music capabilities."""
    ctx.register_image_gen_provider(GeminiImageGenProvider())
    ctx.register_video_gen_provider(GeminiVideoGenProvider())
    register_music_tool(ctx)

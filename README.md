# Hermes Gemini Studio (`hermes-gemini-studio`)

<p align="center">
  <img src="docs/banner.jpg" alt="Hermes Gemini Studio — Image · Video · Music" width="100%">
  <br>
  <em>Generated live with <code>hermes-gemini-studio</code> (<code>gemini-nano-banana-3</code>, 2K 16:9).</em>
</p>

Unified, lightweight **Google Gemini Creative Suite** plugin for [Hermes Agent](https://github.com/NousResearch/hermes-agent) bringing native **Image** (Nano Banana), **Video** (Gemini Omni 1.2 Flash), and **Music** (Lyria 4 / 3.5 / 3 Clip) generation and editing to Hermes using your own `GEMINI_API_KEY` (with `GOOGLE_API_KEY` fallback). Its only external Python dependency is `requests` (no Google/Gemini SDK required).

## Capabilities at a Glance

| Modality | Hermes Surface | Gemini Models | Key Features |
| --- | --- | --- | --- |
| **Image** | `image_generate` (`provider: gemini`) | **Nano Banana 3**, **2.1** *(default)*, **Pro**, **2**, **2 Lite** | Text-to-image & multi-reference editing (up to 14 refs), `512`–`8K` (`8K` auto-routes to `v1beta`), `thinking_level` (`minimal`/`medium`/`high`), `300s` high-res timeout |
| **Video** | `video_generate` (`provider: gemini`) | **Gemini Omni 1.2 Flash** (`gemini-omni-1.2-flash`) | `3s`–`15s` video + synchronized native stereo audio, `360p`/`720p`/`1080p`/`4k`, `16:9`/`9:16`, first+last frame transitions (`3s`–`10s`), up to 6 ref images & 3 ref videos, clip editing & extension (`video_url` + multi-turn `source_request_id`) |
| **Music** | `gemini_music_generate` (`music_generation` toolset / **Music Generation**, hidden unless API key is set) | **Lyria 4** *(default)*, **Lyria 3.5**, **Lyria 3 Clip** | 48 kHz stereo full-length songs (~45s–5 min) on `v1beta`, MP3 or uncompressed WAV, purely instrumental WAV/MP3 references, multi-turn stem/inpaint/lyric edits (`previous_interaction_id`), automatic image-to-music routing to `lyria-3.5` |

## Installation

### From the Hermes Plugin Catalog *(once listed)*

```bash
hermes plugins install gemini-studio
```

### Direct from GitHub

```bash
hermes plugins install https://github.com/AndrewMason7/hermes-gemini-studio --enable
```

### Configure Your API Key & Active Providers

1. Add your Google AI Studio API key (`GEMINI_API_KEY`, or `GOOGLE_API_KEY` fallback) via `hermes setup`, Desktop **Settings → Keys**, or `~/.hermes/.env`.
2. Select Gemini as your image and/or video provider:

```bash
hermes config set image_gen.provider gemini
hermes config set video_gen.provider gemini
```

Or configure interactively via `hermes tools` (or Hermes Desktop **Tools**):
- **Image Generation** → `Google Gemini (Nano Banana)`
- **Video Generation** → `Google Gemini (Omni 1.2 Flash)`
- **Music Generation** → enabled automatically once `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) is configured

## Configuration

Settings live in `~/.hermes/config.yaml` under `plugins.gemini-studio` (or via Hermes's plugin settings UI under `plugins.entries.gemini-studio.settings`, which takes precedence). Legacy `image_gen.gemini` and `video_gen.gemini` blocks remain supported as fallbacks.

```yaml
image_gen:
  provider: gemini
video_gen:
  provider: gemini

plugins:
  gemini-studio:
    # Image (Nano Banana)
    image_model: gemini-nano-banana-2.1   # or gemini-nano-banana-3 (paid tier)
    image_size: 1K                        # 512, 1K, 2K, 4K, or 8K (model-dependent)
    thinking_level: medium                # minimal, medium, or high

    # Video (Gemini Omni 1.2 Flash)
    video_model: gemini-omni-1.2-flash
    video_resolution: 720p                # 360p, 720p, 1080p, or 4k
    video_aspect_ratio: "16:9"            # 16:9 or 9:16
    video_duration: 10                    # 3–15s (3–10s for transitions/extensions)

    # Music (Lyria)
    music_model: lyria-4                  # lyria-4, lyria-3.5, or lyria-3-clip-preview
    music_format: mp3                     # mp3 or wav (wav on lyria-4 / lyria-3.5)

    # Shared Interactions API setting
    store: true                           # default true (55d paid / 1d free retention on AI Studio); false opts out and refuses multi-turn continuations
```

### Optional Environment Overrides

Read through Hermes's profile-scoped secret store (`agent.secret_scope`):

| Variable | Purpose |
| --- | --- |
| `GEMINI_API_KEY` | Primary Google Gemini API key (`GOOGLE_API_KEY` used as fallback) |
| `GEMINI_BASE_URL` | Custom Gemini API base URL (defaults to `https://generativelanguage.googleapis.com`) |
| `GEMINI_IMAGE_MODEL` | Override image model (supports custom/future `gemini-*` passthrough) |
| `GEMINI_VIDEO_MODEL` | Override video model (supports custom/future `gemini-*` passthrough) |
| `GEMINI_MUSIC_MODEL` | Override music model (supports custom/future `lyria-*` passthrough) |

## Architecture

Built with strict separation of concerns on a shared Gemini Interactions REST API core (`Api-Revision: 2026-05-20`, `steps` schema) using **only published Hermes plugin APIs** from `plugin_api.json` (`agent.image_gen_provider`, `agent.video_gen_provider`, `agent.secret_scope`, `agent.file_safety`, `hermes_cli.config`, `hermes_cli.version_info`, `hermes_constants`, `tools.url_safety`):

| Module | Responsibility |
| --- | --- |
| [`__init__.py`](__init__.py) | Thin plugin entry point (`register(ctx)`) registering the image provider, video provider, and music tool |
| [`_client.py`](_client.py) | Shared config/secret resolution, `v1`/`v1beta` endpoint routing, `POST`/`GET` Interactions transport, structured HTTP error classification, and `steps` output parsing |
| [`_media.py`](_media.py) | Bounded multimedia input loader (`data:` URIs, SSRF-safe remote URLs, `O_NOFOLLOW` local files), magic-byte MIME sniffer (PNG/JPEG/WebP/GIF/HEIC/HEIF/MP4/WebM/MOV/MP3/WAV/FLAC/OGG/M4A), and origin-scoped output URI downloader |
| [`image_provider.py`](image_provider.py) | `GeminiImageGenProvider` (`provider="gemini"`) for Nano Banana 3, 2.1, Pro, 2, and 2 Lite |
| [`video_provider.py`](video_provider.py) | `GeminiVideoGenProvider` (`provider="gemini"`) for Gemini Omni 1.2 Flash generation, keyframe transitions, R2V, editing, and extension |
| [`music_tool.py`](music_tool.py) | `gemini_music_generate` tool (`toolset="music_generation"`) for Lyria 4, Lyria 3.5, and Lyria 3 Clip |

Zero deprecated Gemini models (`gemini-2.5-*`, `imagen-*`, `veo-*`, `gemini-omni-1.1-flash`, `lyria-realtime-exp`, `lyria-3-pro-preview`) are ever used; retired Lyria IDs are rejected loudly before any network call.

## Security & Behavior Disclosure

- **Network calls:** Sends image, video, and music prompts, optional reference media (images, videos, or instrumental audio clips), and the user's `GEMINI_API_KEY` (or `GOOGLE_API_KEY` fallback, read exclusively via `agent.secret_scope`) in the `x-goog-api-key` HTTP header to `https://generativelanguage.googleapis.com` (or the user-configured `GEMINI_BASE_URL`), with HTTP redirects disabled on API calls so the key is never forwarded to another host. Uses `/v1/interactions` for standard Nano Banana image calls, and `/v1beta/interactions` (including `GET /v1beta/interactions/{id}` polling for background video renders) for `v1beta`-only surfaces (`8K` Nano Banana 3, Gemini Omni 1.2 Flash video, and all Lyria music calls). API keys are never placed in URL query strings.
- **Data storage & retention (`store`):** Defaults to `store: true` (matching Google's Interactions API default). On Google AI Studio (`generativelanguage.googleapis.com`), stored interactions are retained server-side for **55 days on the Paid Tier** (configurable in [AI Studio Logs](https://aistudio.google.com/logs) to 7, 14, 28, or 55 days) and **1 day on the Free Tier**. Setting `plugins.gemini-studio.store: false` sends `store: false` to opt out of server-side storage. While `store: false` is active, this plugin **refuses** multi-turn continuations (`source_request_id` for video and `previous_interaction_id` for music) with `invalid_argument` before any network call instead of silently overriding your opt-out, and omits `background: true` on video requests (so long 1080p/4K renders run synchronously and may hit proxy timeouts). If you route `GEMINI_BASE_URL` to a different backend, follow that backend's own retention policy.
- **Input & output media safety:** Remote `http(s)://` input URLs are verified with Hermes's SSRF guard (`tools.url_safety.is_safe_url` + `create_ssrf_safe_client`) and streamed with a strict 20 MB per-item cap and 40 MB cumulative batch cap (`load_media_batch`). Local file paths are checked with `agent.file_safety.get_read_block_error`, opened with `os.O_NOFOLLOW` (refusing symlinks), verified as regular files and bounded to 20 MB via `os.fstat` before reading, and validated strictly via magic-byte MIME sniffing matching each modality. URI-delivered outputs are fetched via `download_output_media_bytes` with exact same-origin auth scoping, manual redirect handling (up to 5 hops with an irreversible auth-drop latch whenever any hop leaves `api_base`), SSRF protection on non-same-origin hops, and bounded streaming caps (100 MB images/audio, 200 MB video).
- **Local writes:** Generated images are written under `$HERMES_HOME/cache/generated/images/` (`save_b64_image`), generated videos under `$HERMES_HOME/cache/generated/videos/` (`save_b64_video` / `save_bytes_video`), and generated music tracks atomically under `$HERMES_HOME/cache/generated/music/`.
- **Billing & regional notes:** Requests are billed directly to the Google AI Studio / Google Cloud project associated with your API key (`gemini-nano-banana-3` and `lyria-4` require a paid tier). Uploading videos for video editing or extension on Gemini Omni 1.2 Flash is restricted by Google in the EEA, Switzerland, the UK, and some US states; Lyria 4 `audio_url` references must be purely instrumental WAV or MP3 clips (≥3s, ≤5 min).
- **No hidden behavior:** No telemetry, no shell commands, no background daemons, no self-updating code, no credential-store file reads, and no core runtime overrides.

## Development & Testing

Run the full Hermes catalog validation, plugin doctor, linter, and test suite locally:

```bash
hermes plugins validate . --install-deps
hermes plugins doctor . --ci
ruff check .
pytest -c tests/pytest.ini tests/ -v
```

## License

MIT — see [`LICENSE`](LICENSE).

# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Development Commands

```bash
# Install in editable mode
pip install -e .

# Install with dev dependencies
pip install -e ".[dev]"

# Run the CLI
gemini-imagegen "prompt"

# Run tests
pytest

# Lint
ruff check .
```

## Environment

Authentication, in order of precedence (see `create_client()` in `client.py`):
1. `GOOGLE_GENERATIVE_AI_API_KEY` - environment variable or `.env` file
   (auto-loaded via python-dotenv). Get a key from https://aistudio.google.com/apikey
2. Application Default Credentials via the Vertex AI backend
   (`gcloud auth application-default login`). Uses `GOOGLE_CLOUD_PROJECT`
   (falls back to the ADC default project) and `GOOGLE_CLOUD_LOCATION`
   (defaults to `global`).

Set `GOOGLE_GENAI_USE_VERTEXAI=true` to force ADC/Vertex even when an API key is set.

## Architecture

This is a CLI tool for generating images using Google's Gemini image models, via the `google-genai` SDK.

- `gemini_imagegen/core.py` - `generate_image()`: builds an `ImageRequest`, validates it, creates the client and calls `_generate_gemini()`, which turns the request into SDK config (`_build_config()`) and contents (`_build_contents()`) and calls `generate_content`. Re-exports the other modules' names for existing callers
- `gemini_imagegen/models.py` - `ModelSpec` and the `MODEL_SPECS` table, `DEFAULT_MODEL`, and the unions the CLI uses for choices
- `gemini_imagegen/request.py` - `ImageRequest`, a frozen dataclass holding every option of one run. `validated()` checks it against the model's spec and returns the request to send; it creates no client and writes nothing. Also input classification (`input_kind()`) and `_validate_mask()`
- `gemini_imagegen/client.py` - `create_client()` (authentication); loads `.env` on import
- `gemini_imagegen/output.py` - saving responses: `save_response_parts()`, PNG metadata, JPEG passthrough, the WebP size fallback
- `gemini_imagegen/cli.py` - Argument parsing and CLI entry point (`gemini-imagegen` command)
- `gemini_imagegen/info.py` - Utility CLI (`gemini-imageinfo`) for reading PNG metadata
- `gemini_imagegen/__init__.py` - Package exports, exposes `generate_image` and `__version__`

All models support text-to-image and image editing (reference images, up to 14). Multiple images are produced by looping one `generate_content` call per image.

Every per-model capability lives in the `MODEL_SPECS` table in `models.py` (a `ModelSpec` per alias: model ID, aspect ratios, image sizes, thinking levels, Google Search grounding, transparent/SVG output, custom dimensions, mask editing, upscaling, video inputs, max reference images, temperature). `ImageRequest.validated()` validates purely against that table, and the CLI derives its `--model`, `--aspect`, `--image-size`, `--thinking`, `--search`, `--transparent`, `--svg`, `--mask`, `--upscale` and video-input choices/help from it. To add a model, add one entry (use the `_gemini3()` helper if it shares that family's capabilities) and a README row. To add an option, add a field to `ImageRequest`, a check in `request.py`, its translation in `_build_config()` or `_build_contents()`, and the CLI flag; nothing else passes options around. Gemini 3 models accept `--image-size` 1K/2K/4K (`nb3` also 8K) and `--thinking` (levels vary by model: `nb21` and `nb3` support `minimal`/`medium`/`high`, `pro` supports `low`/`high`, `flash2`/`flash-lite` support `minimal`/`high`). Google Search grounding (`--search`) is supported by `nb21`, `nb3`, `pro`, and `flash2` (not `flash` or `flash-lite`). The panoramic ratios 1:4, 4:1, 1:8, 8:1 are accepted by `flash2`, `flash-lite`, `nb21` and `nb3` but rejected by the API for `flash` and `pro` (verified October 2026). The original `flash` model accepts none of size, panoramic ratios, thinking, or search.
`--transparent` (`ImageConfig.background`) and `--svg` (`ImageConfig.task = SVG_LAYERING`) are `nb3` only and need `google-genai` 3.8.0+. With an API key the Gemini Developer API accepts those two fields only on API version `v1alpha` (the default version returns 400 "Unknown name"), so `_build_config()` sets that version per request; Vertex AI needs no override (verified December 2026). An SVG response carries an `image/svg+xml` part followed by a raster preview; both are saved under one file number. `--svg` is rejected with `--search` and with sizes above 2K.
`--image-size` also accepts custom `WIDTHxHEIGHT` pixel dimensions on models with `ModelSpec.supports_custom_dimensions` (`nb3` only; each side 512-2048, verified December 2026). The API rejects them together with an aspect ratio, so `aspect_ratio` defaults to `None` in both `generate_image()` and the CLI: it becomes `1:1` for named sizes and stays unset for custom dimensions. Custom dimensions are rejected with `--svg`.
`--format jpeg` is produced locally: JPEG bytes returned by the model are written unchanged, anything else is converted with Pillow (`JPEG_QUALITY`), saved as `.jpg`. Native JPEG output (`ImageConfig.image_output_options`) is unavailable with an API key (verified December 2026). JPEG is rejected with `--transparent`; only PNG output carries prompt metadata.
`-i` inputs are classified by `input_kind()`: images go to the SDK as PIL images, local videos and PDFs as inline bytes, and YouTube URLs (any `youtube.com`/`youtu.be` address) as `file_data`; other URLs are rejected. No inline size limit is enforced: inline videos up to 210 MB were accepted. Video works on `flash2`, `flash-lite`, `nb21` and `nb3` (`ModelSpec.supports_video`), though `flash-lite`'s 65,536-token input limit rules out videos of several minutes; `flash` and `pro` answer 400 "Audio input modality is not enabled". PDFs work on every model, so there is no spec flag for them (verified December 2026).
`--mask` (`Part.image_metadata` with `BASE_IMAGE`/`MASK`) and `--upscale` (`ImageConfig.task = UPSCALE`, no text part) are `nb3` only and, like `--transparent`/`--svg`, need `v1alpha` with an API key. The base image and mask are sent as raw file bytes so their dimensions match; `_validate_mask()` checks PNG format, matching size, at least one white pixel and an opaque base image before any API call. The API rejects `--mask` with `--svg` and `--upscale` with `--transparent`, so both are rejected locally; `--mask` with `--transparent` works. Neither option has been tried on Vertex AI. Both leave `aspect_ratio` unset so the output keeps the input's shape. Sketch-guided edits and layer decomposition are prompt-driven and need no code.
`tests/conftest.py` blocks `genai.Client` in every test, because `client.py` loads `.env` on import and an unmocked `generate_image()` call would otherwise reach the real API.
`ModelSpec.response_modalities` controls what each `generate_content` call requests; `nb21` requests `IMAGE` only because with `TEXT` it returns every image twice (same pixels, re-encoded; verified October 2026). `nb3` does not have that problem and requests the default `TEXT`+`IMAGE` (verified December 2026).

## Models

- `flash` → `gemini-2.5-flash-image` (Nano Banana) - deprecated; Google shutdown March 15, 2027
- `flash2` → `gemini-3.1-flash-image` (Nano Banana 2) - deprecated by Google October 6, 2026, no shutdown date yet; migrate to `nb21` or `nb3`
- `flash-lite` → `gemini-3.1-flash-lite-image` (Nano Banana 2 Lite)
- `pro` → `gemini-3-pro-image` (Nano Banana Pro) - higher quality
- `nb21` → `gemini-nano-banana-2.1` (Nano Banana 2.1) - GA, supports `--image-size` up to 4K
- `nb3` → `gemini-nano-banana-3` (Nano Banana 3) - **default**, latest (released December 8, 2026), Gemini API paid tier only, supports `--image-size` up to 8K

The default is `DEFAULT_MODEL` in `models.py`; the CLI and `generate_image()` both read it. A `ModelSpec.deprecated` note surfaces in `--help` and as a stderr warning at generation time; set it when Google deprecates a model, and remove the entry once the model is shut down.

Imagen 4 support was removed in October 2026 after Google discontinued those models on both Vertex AI and the Gemini API.

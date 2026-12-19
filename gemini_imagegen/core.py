"""Image generation with Gemini image models (generate_content).

generate() sends an ImageRequest; generate_image() builds the request from
keyword arguments first. The rest lives in models.py (the MODEL_SPECS table),
request.py (ImageRequest and its checks), client.py (authentication) and
output.py (saving results).

Progress and warnings go to the 'gemini_imagegen' logger; nothing is printed.
"""

import logging
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from google.genai import types
from PIL import Image

from .client import GENERATION_ERRORS, create_client
from .output import OutputFiles
from .request import ImageRequest, YouTubeVideo

__all__ = ["GenerationInterrupted", "generate", "generate_image"]

log = logging.getLogger(__name__)


class GenerationInterrupted(Exception):
    """A run failed after some of its images were already saved.

    saved_files lists what is on disk; __cause__ is the error that stopped
    the run. A run that fails before saving anything raises that error as is.
    """

    def __init__(self, saved_files: list[Path], cause: BaseException) -> None:
        super().__init__(str(cause))
        self.saved_files = saved_files


# The Gemini Developer API (API key) only accepts ImageConfig.background,
# ImageConfig.task and Part.image_metadata (mask editing) on this API version;
# the default version answers HTTP 400 "Unknown name" (verified December
# 2026). Vertex AI accepted background and task without an override when
# --transparent and --svg were added; mask editing and upscaling have not
# been tried on Vertex AI.
_NEW_IMAGE_FIELDS_API_VERSION = "v1alpha"


def generate(request: ImageRequest, output_dir: Path | str = "output") -> list[Path]:
    """Send request and save the images it returns into output_dir.

    Returns:
        The paths saved (with svg, the .svg files and their previews); empty
        if the model returned no image.

    Raises:
        ValueError: an input file is missing or unusable, or no credentials
            were found; nothing was sent.
        GenerationInterrupted: the run failed after saving some images; its
            saved_files lists them and __cause__ is the failure.
    """
    request.check_files()
    client = create_client()

    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)

    if request.spec.deprecated:
        log.warning(
            "Model %s is deprecated by Google (%s).", request.label, request.spec.deprecated
        )
    log.info(_summary(request))

    files = OutputFiles(directory, request.output_format, request.metadata(), svg=request.svg)
    config = _build_config(request, vertexai=bool(client.vertexai))
    with ExitStack() as stack:
        contents = _build_contents(request, stack)
        try:
            for i in range(request.number):
                if request.number > 1:
                    log.info("Generating image %d/%d...", i + 1, request.number)
                response = client.models.generate_content(
                    model=request.model_id, contents=contents, config=config
                )
                files.save_parts(response.parts)
        except GENERATION_ERRORS as e:
            # Keep what was already saved reachable by the caller.
            if not files.saved:
                raise
            raise GenerationInterrupted(files.saved, e) from e

    if not files.saved:
        log.warning("No images were generated. The model may have declined the request.")
    return files.saved


def generate_image(prompt: str, *, output_dir: Path | str = "output", **options: Any) -> list[Path]:
    """Generate images from a text prompt: generate(ImageRequest(prompt, **options), output_dir).

    options are the fields of ImageRequest, which documents them. Raises
    ValueError if one is invalid for the model, and whatever generate() raises.
    """
    return generate(ImageRequest(prompt=prompt, **options), output_dir)


def _summary(request: ImageRequest) -> str:
    """What is about to be sent, one option per line."""
    if request.upscale:
        lines = [f"Upscaling {len(request.inputs)} image(s)..."]
    else:
        prompt = request.prompt
        lines = [
            f"Generating {request.number} image(s)...",
            f"  Prompt: {prompt[:80]}{'...' if len(prompt) > 80 else ''}",
        ]
    lines.append(f"  Model: {request.model_id}")
    if request.effective_aspect_ratio is not None:
        lines.append(f"  Aspect ratio: {request.effective_aspect_ratio}")
    if request.temperature is not None:
        lines.append(f"  Temperature: {request.temperature}")
    if request.image_size is not None:
        lines.append(f"  Image size: {request.image_size}")
    if request.thinking_level is not None:
        lines.append(f"  Thinking level: {request.thinking_level}")
    if request.google_search:
        lines.append("  Google Search grounding: enabled")
    if request.transparent:
        lines.append("  Background: transparent")
    if request.svg:
        lines.append("  Output: layered SVG with raster preview")
    if request.mask is not None:
        lines.append(f"  Mask: {request.mask} (edits limited to its white area)")
    if request.inputs:
        lines.append(f"  Inputs: {len(request.inputs)}")
    return "\n".join(lines)


def _build_config(request: ImageRequest, *, vertexai: bool) -> types.GenerateContentConfig:
    """Translate a request into the SDK's generation config."""
    task = None
    if request.svg:
        task = types.ImageTask.SVG_LAYERING
    elif request.upscale:
        task = types.ImageTask.UPSCALE
    config = types.GenerateContentConfig(
        response_modalities=list(request.spec.response_modalities),
        image_config=types.ImageConfig(
            aspect_ratio=request.effective_aspect_ratio,
            image_size=request.image_size,
            background=types.Background.TRANSPARENT if request.transparent else None,
            task=task,
        ),
        temperature=request.temperature,
    )
    needs_new_fields = (
        request.transparent or request.svg or request.upscale or request.mask is not None
    )
    if needs_new_fields and not vertexai:
        config.http_options = types.HttpOptions(api_version=_NEW_IMAGE_FIELDS_API_VERSION)
    if request.thinking_level is not None:
        config.thinking_config = types.ThinkingConfig(
            thinking_level=types.ThinkingLevel[request.thinking_level.upper()]
        )
    if request.google_search:
        config.tools = [types.Tool(google_search=types.GoogleSearch())]
    return config


def _build_contents(request: ImageRequest, stack: ExitStack) -> list[types.PartUnionDict]:
    """The prompt (none when upscaling) followed by the inputs.

    Reference images are opened on stack, which closes them when it exits.
    """
    contents: list[types.PartUnionDict] = [] if request.upscale else [request.prompt]
    inputs = request.inputs
    if request.mask_edit is not None:
        contents.extend(_mask_edit_parts(*request.mask_edit))
        inputs = inputs[1:]
    for item in inputs:
        if isinstance(item, YouTubeVideo):
            file_data = types.FileData(file_uri=item.url, mime_type=item.mime_type)
            contents.append(types.Part(file_data=file_data))
        elif item.kind == "image":
            contents.append(stack.enter_context(Image.open(item.path)))
        else:
            blob = types.Blob(data=item.path.read_bytes(), mime_type=item.mime_type)
            contents.append(types.Part(inline_data=blob))
    return contents


def _mask_edit_parts(base: Path, mask: Path) -> list[types.Part]:
    """The base image and its mask, labelled as such.

    Both go as raw bytes so their pixel dimensions reach the API unchanged.
    """
    with Image.open(base) as base_image:
        base_mime = Image.MIME.get(base_image.format or "", "image/png")
    return [
        types.Part(
            inline_data=types.Blob(data=base.read_bytes(), mime_type=base_mime),
            image_metadata=types.ImageMetadata(reference_type=types.ImageReferenceType.BASE_IMAGE),
        ),
        types.Part(
            inline_data=types.Blob(data=mask.read_bytes(), mime_type="image/png"),
            image_metadata=types.ImageMetadata(reference_type=types.ImageReferenceType.MASK),
        ),
    ]

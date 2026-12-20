# Changelog

## 0.2.0 (unreleased)

### Fixed

- Reference images are sent as the file's own bytes (PNG, JPEG, WebP) instead of being re-encoded, which dropped the EXIF orientation and sent phone photos sideways. Images in other formats are converted to PNG, turned the way they are displayed.
- A failure that carries no message, such as a network timeout, is reported by its type instead of as an empty error.
- An unreadable mask or base image is named in the error.
- An input image in a mode PNG cannot hold (a CMYK or floating-point TIFF) is converted instead of failing the run after the checks had passed.
- WebP and JPEG output keep the colour profile of the image the model returned. JPEG output shows transparent areas on white.
- Text given for an on/off option (`svg="no"`) is rejected instead of switching the option on.

### Changed

- `gemini-imagegen` exits with status 2, not 1, when the request cannot be sent as written: an option the model does not support, an invalid combination, or an unusable input file.
- Inputs are classified by a fixed list of file extensions rather than the machine's MIME database. `.pdf` is a PDF, eleven extensions are videos, and every other file is opened as an image. A name such as `notes.txt` is now rejected when the file is opened, not when the request is built.
- Messages list choices in plain words (`Choose from: png, webp, jpeg`).
- `ImageRequest.prompt` defaults to `""`, so an upscale request names no prompt; `None` is no longer accepted as a prompt.
- `ImageRequest.inputs` accepts any iterable.
- A custom image size must be written in ASCII digits.
- `ModelSpec.max_inputs` and `ModelSpec.supports_temperature` are gone: every model had the same value. `MAX_INPUTS` and `TEMPERATURE_RANGE` remain.
- `OUTPUT_FORMATS`, `ASPECT_RATIOS`, `IMAGE_SIZES` and `THINKING_LEVELS` are tuples.
- `output.encode_image` is gone; `OutputFiles` is the way to save an image.
- `google-genai` is capped below version 4.
- Every input file is read once, before a client is created, and a file that cannot be used is a `RequestError` (exit status 2), never a `GenerationError`. `ImageRequest.check_files()` is gone: `generate()` does the reading.
- The input types moved to `gemini_imagegen.inputs`: `ImageFile`, `PdfFile`, `VideoFile` and `YouTubeVideo` replace `LocalFile` and its `kind`.
- Any `scheme://` input other than a YouTube URL is refused as an unsupported URL, not looked for as a file.
- An image size that upscaling does not offer is named in the error.
- `gemini-imageinfo` exits with status 2, not 1, for a file that is missing or not an image.

### Added

- HEIC and HEIF photos are accepted as inputs and sent as they are. A camera's multi-picture JPEG (MPO) is sent as the JPEG it is, not converted to PNG.
- `generate()` and `generate_image()` take `client=`, a `google.genai.Client` to send with. Without one they create a client and, now, close it.
- An API key is also read from `GOOGLE_API_KEY` and `GEMINI_API_KEY`, after `GOOGLE_GENERATIVE_AI_API_KEY`.
- `DEFAULT_MODEL`, `ASPECT_RATIOS`, `IMAGE_SIZES` and `THINKING_LEVELS` can be imported from `gemini_imagegen`.
- `MODEL_SPECS`, `ModelSpec`, `OUTPUT_FORMATS`, `TEMPERATURE_RANGE`, `MAX_INPUTS`, `SVG_IMAGE_SIZES` and `UPSCALE_IMAGE_SIZES` can be imported from `gemini_imagegen`.

## 0.1.0

Everything before this file was started; see the git history.

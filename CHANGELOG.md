# Changelog

## 0.3.0 (2026-12-26)

What changed since 0.2.0.

### Breaking changes

On the command line:

- **A request that fails no longer stops those after it.** With `-n 4`, a second request that was refused used to end the run after one image. Now only the requests that would fail for the same reason are not sent: all of them if the key is not valid or a file cannot be written, and those to the same model if the model is not available or its quota is used up. The command still exits with status 1.
- **A `.env` file sets only an API key.** It used to set every variable in it, among them the ones that say where requests are sent and which credentials file to load. Set `GOOGLE_GENAI_USE_VERTEXAI`, `GOOGLE_CLOUD_PROJECT` and `GOOGLE_CLOUD_LOCATION` in the environment itself. A reference in the file (`GEMINI_API_KEY=${OTHER}`) is no longer replaced by the value it names, because a file from someone else could have sent any variable's value to Google.
- **A PNG saved with `--format png` records its options in a new layout**: one JSON object, in the text entry `gemini-imagegen-record`, where there was one entry for each option. `gemini-imageinfo` and `--like` read both. With Pillow, `json.loads(Image.open(path).text["gemini-imagegen-record"])` reads the new one.
- A shortened option that now fits two names (`--out`, `--asp`, `--think`) is refused as ambiguous. Write it in full.

In Python:

- **`GenerationResult.responses` is `outcomes`**, with a `RequestOutcome` for each request, whether it was answered, failed or was never sent. It has the `images` saved, those `unsaved`, the `text`, the number of `attempts`, the `error`, and `no_image` in place of `no_image_reason`. `ResponseOutcome` is gone. `GenerationResult.files` still lists every image file.
- **`number` is an argument of `generate()`**, not a field of `ImageRequest`. `generate_image(number=4)` works as before.
- **An upscale is an `UpscaleRequest(inputs, image_size)`**, passed to `generate()`, in place of `ImageRequest(upscale=True)`. `ImageRequest` and `generate_image()` always need a prompt.
- **`generate()` raises its `GenerationError` once every request has been sent or given up**, not at the first failure. The SDK's own error is now the `__cause__` of the `GenerationError`'s `__cause__`.
- **A keyword that `ImageRequest` or `generate_image()` does not take is a `TypeError`**, as for any function. It was a `RequestError`.
- `METADATA_KEYS` and `ImageRequest`'s `metadata()`, `label` and `custom_dimensions` are gone.

### Added

- `--sidecar` (`sidecar=True` in Python) writes a `.json` file beside each image with the prompt, every option, and each input by its full path. An image saved as the model returned it can now keep its Content Credentials and still have a record of what made it. `gemini-imageinfo` shows the record.
- `--like IMAGE` asks again for what made an image, from its sidecar or from a PNG saved with `--format png`. Anything given on the command line replaces what is recorded. It says which recorded input files it is about to send, and refuses a sidecar written for another file or for an image that was edited since.
- `--unset OPTION` leaves an option at its default, whatever the config file and the `--like` record say of it.
- `--sweep OPTION=VALUE,VALUE` runs the request once for each value, and for every combination when repeated, with each run's files named for its values. Every run is checked, and its inputs read, before the first request is sent.
- A config file, `~/.config/gemini-imagegen/config.toml` or the one `GEMINI_IMAGEGEN_CONFIG` names, sets standing choices for the command line: the model, the output directory, sidecars and six more.
- `--json` prints one JSON document describing the command: the files saved, and what came of each request. `--quiet` prints only the path of each file, as it is saved.
- `--list-models` shows what each model can do.
- `--name` (`name=` in Python) says what the files are called: `--name sunset` saves `sunset_1.jpg`. A name that is taken gains a suffix, so nothing is overwritten.
- A prompt of `-` is read from standard input.
- `--upscale` can be combined with `-n`, which sends the same upscale several times.
- A HEIC or HEIF photo can be the base image of a mask edit. Whether the mask fits it is left to the API, since its size cannot be read here.
- `--output-dir`, `--prompt-file`, `--aspect-ratio`, `--thinking-level` and `--google-search` are new names for `--output`, `--file`, `--aspect`, `--thinking` and `--search`, which still work.
- Python: `generate()` and `generate_image()` take `on_saved=`, called with the path of each image once the files of its response are saved. An exception that it raises is logged, and the run goes on.
- Python: a run that is interrupted raises `GenerationInterrupted`, a `KeyboardInterrupt` that has the `result` so far.
- Python: a `SavedImage` says where the image stood in its response (`position`), which input an upscaled one came from (`source`), whether it was `converted`, and where its `preview` and `sidecar` are. `NoImage` gives the `kind` and the `reason` of a response without an image, and `RequestError.options` names the options at fault.

### Changed

- What format a returned image is in is read from its first bytes, not from what the API calls it: a PNG called a JPEG is saved as `.png`. What is called an image and is not one (an error page, say) is reported as unsaved, where it was saved under an image's name.
- An image that cannot be saved costs no other image of its response, and is reported with the reason.
- An image that fell back to PNG, because WebP could not hold it or its format was not known, no longer holds the prompt. Only one that `--format png` asked for does.
- An API error is shown as its status and message (`The API answered HTTP 400 INVALID_ARGUMENT: API key not valid.`), without the raw answer around them.
- A command ended by `SIGTERM`, or by its terminal closing, stops as an interrupted one does and reports what it saved. The status is 143 or 129.
- A run holds its name with an empty `.NAME.claimed` file while it is going, so two runs started at the same moment cannot share one. Names that differ only in case, or in how an accented letter is encoded, count as one name.
- `--help` lists the options under four headings, says for each which others it cannot be combined with, and no longer says that an upscale leaves the content of an image unchanged: the model redraws fine detail, and can make some up where the input is blurred.
- `--help`, `gemini-imageinfo` and `import gemini_imagegen` no longer load the Google SDK, which took most of their quarter of a second.
- The summary printed before a run names the format asked for, and lists each input by its path.

### Fixed

Images:

- An image that is converted is turned the way its EXIF orientation says to show it. A photo stored on its side came out on its side.
- `--format webp` keeps a PNG's single transparent colour transparent, and `--format jpeg` shows it on white. Both showed the colour itself.
- A 16-bit grey image keeps its brightness when it is converted to WebP or JPEG, and so does a 16-bit grey TIFF in big-endian order given as an input. Both came out almost entirely white.
- 16-bit masks and grey base images are checked for white and for transparent pixels as 8-bit ones are. A nearly black mask passed, and the API refused it.
- A returned image in another colour space (a CMYK TIFF) is converted to PNG instead of being dropped, and a converted copy no longer carries the colour profile of the space it left.
- An image the model returned empty is skipped with a warning, where an empty file was saved.
- A PNG with a text entry called `transparency` can be the base image or the mask of a mask edit. It gave a traceback.
- A file whose writing is interrupted (Ctrl-C) is removed, so no partial image is left behind.

Answers from the API:

- An answer that is not JSON (a proxy's error page), that is JSON of the wrong shape, or that holds an image which is not valid base64 is a failed request like any other. It gave a traceback.
- An answer with nothing in it, neither a response nor the reason a prompt was blocked, is a failed request. A run that had saved an image before one was reported as a success.
- If the API splits an answer over several responses and a later one fails or is interrupted, the images that came before are saved. An answer that goes round in a circle is an error, where it was asked for without end.
- An image in any candidate of a response but the first is kept. It was dropped.
- A response whose only image was among the model's thoughts, or that holds something other than text and images, says so.

Credentials:

- An API key in the environment is used instead of any key in a `.env` file. A `GOOGLE_GENERATIVE_AI_API_KEY` in the file replaced a `GEMINI_API_KEY` or `GOOGLE_API_KEY` that was exported, so a run could be billed to the wrong key.
- An API key with a line break, an accented letter or any other character that is not printable ASCII is reported as a mistake, without showing the key. A line break in the middle put the whole key into the error message.
- `GOOGLE_GENAI_USE_ENTERPRISE`, the newer name in Google's SDK for `GOOGLE_GENAI_USE_VERTEXAI`, means the same here. With an API key set, it sent that key to Vertex AI.
- A Google Cloud credentials file that is missing, that cannot be read or that Google's library cannot load is reported as that. The message was "No credentials found", or a traceback.
- A service account's credentials ask for the Google Cloud scope that Vertex AI needs. They asked for none.

Mistakes in a command:

- These are reported as errors, where they gave a traceback: some damaged input images, a null character in a path, and a prompt holding half of a surrogate pair.
- A byte order mark at the start of a prompt file, which some editors for Windows write, is no longer sent as part of the prompt.
- An empty string as an input is refused as one. It was taken for the working directory.
- `gemini-imageinfo` finds nothing recorded in a PNG from another program, such as ComfyUI, unless it names a Gemini or Imagen model. It took any prompt that the file held for one of this tool's. It prints an escape for a character that the terminal cannot show, where it gave a traceback.

## 0.2.0 (2026-12-20)

What changed since 0.1.0.

### Added

- Models `flash-lite`, `nb21` and `nb3`. `nb3` is the default; it needs a paid-tier API key.
- `--image-size` (`1K` to `8K`, or exact `WIDTHxHEIGHT` pixels with `nb3`) and `--thinking`, `--search`, `--transparent`, `--svg`, `--mask` and `--upscale`, and the panoramic aspect ratios `1:4`, `4:1`, `1:8` and `8:1`. Which models take which is in the README.
- `--format jpeg`, beside `png` and `webp`.
- `--model`, `--format`, `--image-size` and `--thinking` take their values in any case (`--format PNG`, `--image-size 4k`).
- A request the API refuses as overloaded (HTTP 503) or as coming too fast (429) is sent again, after 2 seconds and once more after 8, with a warning for each wait.
- Inputs other than images: PDFs, local videos and YouTube URLs. `--input` is the option's name now; `--image` still works.
- HEIC and HEIF photos are accepted as inputs.
- Authentication with Application Default Credentials through Vertex AI. An API key is also read from `GOOGLE_API_KEY` and `GEMINI_API_KEY`, after `GOOGLE_GENERATIVE_AI_API_KEY`.
- `gemini-imageinfo` prints the options embedded in a saved PNG, and `python -m gemini_imagegen` runs the main command.
- Python API: `ImageRequest` holds and checks the options of one run, and `generate(request)` sends it. Both it and `generate_image()` take `client=`, a `google.genai.Client` to send with. The keywords of `generate_image()` and `ImageRequest` are typed (`ImageOptions`).
- The model table and the option lists can be imported from `gemini_imagegen`: `MODEL_SPECS`, `ModelSpec`, `DEFAULT_MODEL`, `ASPECT_RATIOS`, `IMAGE_SIZES`, `THINKING_LEVELS`, `OUTPUT_FORMATS`, `TEMPERATURE_RANGE`, `UPSCALE_IMAGE_SIZES`, `CUSTOM_DIMENSION_MIN`, `CUSTOM_DIMENSION_MAX`, `STANDARD_ASPECT_RATIOS`, `PANORAMIC_ASPECT_RATIOS`, `DEFAULT_ASPECT_RATIO`, `DEFAULT_OUTPUT_DIR`, `METADATA_KEYS` and `API_KEY_VARIABLES`. So can `create_client()`, which builds the client `generate()` uses, its `REQUEST_TIMEOUT_SECONDS`, and the classes a request stores its inputs as (`ImageFile`, `PdfFile`, `VideoFile`, `YouTubeVideo`), with `parse_input()`, which classifies a name as one of them. The package is typed (`py.typed`), and `gemini_imagegen` itself is its interface: the modules inside it can change between releases.
- A response that yields no image is warned about, one warning per response, with the reason the API gives: why the prompt was blocked, why the model stopped, or that it answered in words alone. A run that saves nothing ends with `No image was saved.`

### Changed

- **An image is saved as the model returned it** unless `--format` (`output_format`) asks for another format: a JPEG, or a PNG for a transparent background. It used to be converted to PNG, which removed the Content Credentials (C2PA) Google embeds and made a file several times the size with no more detail. Pass `--format png` to have the prompt and options recorded in the file as before; a converted file carries no Content Credentials. `--format jpeg` leaves a JPEG as it came.
- **`generate()` and `generate_image()` return a `GenerationResult`**, not a list of paths: its `files` are the paths, and its `responses` say for each request sent which files it gave, what the model said, and why it gave no image if it gave none.
- `gemini-imagegen` prints what the request asks for (`Request: 2 images`) and then a line as each request is sent, so a request that is refused before anything is sent no longer reads as one under way.
- `gemini-imageinfo` shows only the entries `gemini-imagegen` writes, not every text entry a PNG holds.
- `ModelSpec.description` is `ModelSpec.name`.
- A returned image that cannot be converted to the format asked for is saved as it came, with a warning, and the run goes on.
- The `flash` model (`gemini-2.5-flash-image`) is gone: Google shuts it down on March 15, 2027. Use `flash-lite`, `nb21` or `nb3`. The default model is `nb3`, not `flash`.
- `pro` is `gemini-3-pro-image`, no longer the preview model.
- Python 3.11 or later is needed, and `google-genai` 3.9 or later, below 4.
- `generate_image()` takes everything but the prompt by keyword, as `ImageRequest` does, and `images` is now `inputs`. A keyword they do not know is a `RequestError`.
- The library raises its own errors, all derived from `ImagegenError`: `RequestError` (still a `ValueError`) for an option or input file that cannot be used, `CredentialsError` for missing credentials, and `GenerationError` for a run that failed, whose `result` is what the run came to before the failure, the files it saved among it.
- The library prints nothing: progress and warnings go to the `gemini_imagegen` logger. It no longer loads a `.env` file either; the command line does, from the working directory or one above it.
- `gemini-imagegen` exits with status 2 when the request cannot be sent as written (an unsupported option, an invalid combination, a missing prompt, an unusable input file, an output directory that cannot be written to) and 130 when interrupted. A failed run still exits with 1.
- Every input file is read once, before credentials are looked for and before anything is sent.
- An input is classified by its file name: `.pdf` is a PDF, eleven extensions are videos, any other file is opened as an image, and any URL but a YouTube one is refused.
- A request fails after ten minutes instead of waiting for ever on a stalled connection.
- A run never overwrites a file: two runs started in the same second get different names.
- The output directory is created, and checked for being writable, once credentials are found and before anything is sent, so an image is not generated only to have nowhere to go. One that cannot be written to is a `RequestError`.
- The number of inputs is no longer limited to 14: the API accepts more.
- A wrong value for `--model`, `--aspect` or `--format` is reported like every other mistake in a request: one `Error:` line saying what the choices are, without the usage text.
- `--file` is read as UTF-8.
- `MODELS` is replaced by `MODEL_SPECS`, a read-only mapping, and `ASPECT_RATIOS` and `OUTPUT_FORMATS` are tuples.
- `GOOGLE_GENAI_USE_VERTEXAI` forces Vertex AI when it is `true` or `1`, the values the SDK itself takes.

### Fixed

- A PNG, JPEG or WebP input of any size is sent: it is no longer opened first, which refused very large images.
- Reference images are sent as the file's own bytes (PNG, JPEG, WebP) instead of being re-encoded, which dropped the EXIF orientation and sent phone photos sideways. Images in other formats are converted to PNG, turned the way they are displayed.
- WebP output keeps the colour profile of the image the model returned.
- A failure that carries no message, such as a network timeout, is reported by its type instead of as an empty error.
- A returned image whose MIME type is written in capitals or with parameters is recognised.
- A file that cannot be written in full, on a full disk for one, is removed instead of being left behind truncated.

## 0.1.0

The first release: `flash` and `pro`, PNG and WebP output, reference images.

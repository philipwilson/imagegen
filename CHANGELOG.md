# Changelog

## Unreleased

### Added

- `--quiet` prints only the path of each file, as it is saved, and `--json` one JSON document describing the command, so that a script can read the result; both have said what was saved by the time a run is interrupted. Progress lines are flushed as they are printed, so they keep their place among the warnings when piped.
- `--sidecar` (`sidecar=True` in Python) writes a `.json` file beside each image with the prompt, every option, and each input by its kind and full path. The file says that it is such a record and which version of the layout it has. An image saved as the model returned it can now keep both its Content Credentials and a record of what made it. `gemini-imageinfo` shows a sidecar's contents for an image that has one.
- `--like IMAGE` asks again for what made an image, reading its sidecar or what a PNG holds; anything on the command line replaces what is recorded, and it finds a sidecar's inputs from any directory, saying which files it is about to send. The image it names has to exist; a sidecar on its own is used only when it is the file named.
- A PNG saved with `--format png` holds the same record as a sidecar, without the paths of the inputs. It was one text entry for each option, which 0.2.0 and earlier wrote and which is still read. An option that is recorded as being at its default stays there with `--like`, whatever the config file sets.
- A sidecar says which file it was written for: its name, size and SHA-256, its position in its response, the input an upscaled image came from, whether it was converted, and an SVG's preview. `--like IMAGE` refuses a sidecar that was written for some other file, or for this one before it was edited, and asks again for one image of a multi-input upscale from that image's own input alone. A PNG says whether a request had inputs or a mask, and they must be given again or left out with `--unset`.
- `--sweep OPTION=VALUE,VALUE` runs the request once for each value, and for every combination when repeated, with each run's files named for its values.
- A config file, `~/.config/gemini-imagegen/config.toml` or the one `GEMINI_IMAGEGEN_CONFIG` names, sets standing choices for the command line: the model, the output directory, sidecars and six more. A value from the file or from a record gives way to one from a higher place that leaves it no room (an aspect ratio to `--upscale`), and an error about a value from either names where it came from. Only the values that are used are checked, so a wrong one can be replaced or unset for one command, and `gemini-imageinfo` shows one recorded with an image.
- `--unset OPTION` leaves an option at its default, whatever the config file and the `--like` record say of it.
- `--list-models` shows what each model can do.
- A response that held no image says why as one of a few kinds, for a program to test: `no_image.kind` in `--json`, and in Python `RequestOutcome.no_image`, a `NoImage` with its `kind` and `reason`.
- Python: `generate()` and `generate_image()` take `on_saved=`, called with the path of each image file once the files of its response are saved. A run that is interrupted raises `GenerationInterrupted`, a `KeyboardInterrupt` that has the `result` so far. `RequestError.options` names the options at fault.
- An image says where it stood among the images its response returned (`position`), and an upscaled one which input it is the enlarged copy of (`source`). A returned image that could not be saved is reported with its position and the reason, in `unsaved` beside `images`, in `--json` and on `RequestOutcome` (as `UnsavedImage`). An upscale that lost the second of three images used to save the third as `_2` with nothing to say so. A file that cannot be written costs no other image of its response.
- `SavedImage.converted`, and `converted` in `--json`, says whether a file was re-encoded here or saved as it came.
- Every request has an outcome, in `--json` and in `GenerationResult.outcomes`, whether it was answered, failed or was never sent. It says how many times the request was sent (`attempts`) and why it failed (`error`).
- `--name` (`name=` in Python) says what the files are called: `--name sunset` saves `sunset_1.jpg`. A name that is taken gains a suffix, so nothing is overwritten.
- A prompt of `-` is read from standard input.
- `--aspect-ratio`, `--thinking-level` and `--google-search` are accepted beside `--aspect`, `--thinking` and `--search`, matching the Python names.

### Changed

- `--output` is `--output-dir`, since it names a directory, and `--file` is `--prompt-file`. The older names and `-o` and `-f` still work. A shortened option that now fits two spellings (`--out`, `--asp`, `--think`) is refused as ambiguous; write it in full.
- A HEIC or HEIF photo can be the base image of a mask edit. It is sent as it is, and whether the mask fits it is left to the API, since its size cannot be read here.
- The summary `gemini-imagegen` prints names the format asked for with `--format`.
- **Python: `GenerationResult.responses` is `outcomes`**, with a `RequestOutcome` for each request, sent or not, in place of a `ResponseOutcome` for each response. Its `images` are `SavedImage`s, each with its `path`, the `preview` of an SVG and the `sidecar` that was written for it, and its `no_image` replaces `no_image_reason`. `files` still lists every image file, and `GenerationResult.sidecars` the sidecars.
- **Python: `number` is an argument of `generate()`**, not a field of `ImageRequest`, because it says how often to send a request and not what to ask for. `generate_image(number=4)` works as before.
- **A request that fails no longer stops those after it.** With `-n 4`, a second request that was refused used to end the run after one image. Only the requests that would fail for the same reason are not sent: all of them if the key is not valid or a file cannot be written, and those to the same model if the model is not available or its quota is used up. The command still exits with status 1, and `generate()` still raises a `GenerationError`, once every request has been sent or given up.
- **Python: an upscale is an `UpscaleRequest(inputs, image_size)`**, passed to `generate()`, in place of `ImageRequest(upscale=True)`. It has only the options that an upscale takes. `generate_image()` always needs a prompt.
- **Python: `METADATA_KEYS` and `ImageRequest.metadata()` are gone**, because a record is no longer one text entry for each option. It is a JSON object: a sidecar holds nothing else, and in a PNG it is the text entry `gemini-imagegen-record`, which `json.loads(Image.open(path).text["gemini-imagegen-record"])` reads with Pillow. `gemini-imageinfo` shows either.
- `--upscale` can be combined with `-n`, which sends the same upscale several times.
- `--help` and the README no longer say that an upscale leaves the content of an image unchanged. The model redraws fine detail, and can make some up where the input is blurred.
- A `.env` file sets only an API key. It used to set every variable in it, among them the ones that say where requests are sent and which credentials file to load; set `GOOGLE_GENAI_USE_VERTEXAI`, `GOOGLE_CLOUD_PROJECT` and `GOOGLE_CLOUD_LOCATION` in the environment itself. A `.env` that cannot be read is reported as a mistake.
- A run holds its name with an empty `.NAME.claimed` file while it is going. Two runs started at the same moment could share a name when they saved different kinds of file, and one's sidecar could end up beside the other's image. Names that differ only in case, or in how an accented letter is written (as one code point or as two), count as one name.
- Only a PNG that `--format png` asked for holds the prompt: an image that fell back to PNG, because WebP could not hold it or its format was not known, no longer does.
- The summary lists each input by its path, where it gave a count.
- **Python: a keyword that `ImageRequest` or `generate_image()` does not take is a `TypeError`**, as for any function; it was a `RequestError`. `ImageRequest` now has an ordinary signature, which an editor can show.
- A sweep says how many runs and requests it will make before it sends the first, and its runs share one client.
- `--help` lists the options under four headings, and says for each option which others it cannot be combined with.
- `--help`, `--list-models`, `gemini-imageinfo` and `import gemini_imagegen` no longer load the Google SDK, which took most of their quarter of a second; it is loaded when something is sent.
- Finding a free name in a directory that holds many runs of the same name takes two listings of the directory, where it took one for every name tried.
- Every run of a sweep is made ready before the first is sent. Each input file is read once, so all the runs send the same bytes even if the file changes meanwhile, and every run's name is claimed, with room for the name of its last image, so a name too long for the disk is a mistake that costs nothing; it used to stop the sweep after the runs before it had been paid for. An input that cannot be read is now reported before the request's summary is printed.
- What format a returned image is in is read from its first bytes, not from what the API calls it: a PNG called a JPEG is saved as `.png`. What is called an image and is not one (an error page, say) is no longer saved under an image's name; the response reports it as unsaved. An SVG is an XML document whose root element is `svg`, and a raster that follows one is its preview whatever it is called.
- **Python: an exception `on_saved` raises is logged as a warning and the run goes on.** It used to end the run, as a `GenerationError` if it was an `OSError` and with the result lost otherwise. An interrupt it raises still stops the run.
- Python: `sidecar` must be `True` or `False`, `on_saved` a function and `output_dir` a path; anything else is a `RequestError` before a request is sent. `sidecar="false"` used to write a sidecar, prompt and all.
- A file is announced (`on_saved`, `--quiet`) once every file of its response is written, sidecars included, so whatever acts on the path finds the record there. (If the record could not be written, the image is announced all the same, and the run ends with an error.) An interrupt waits until those files are written. They are in the result and in `--json`, but are not announced.

### Fixed

- `--json` is printed in ASCII, with other characters escaped, so a name the terminal's encoding cannot spell no longer fails the command after the images are saved. A `--quiet` path that cannot be printed stops the command with status 1, and a command started with no standard output at all stops before it sends anything.
- A relative output directory is the one it was when the run was made ready. If the working directory changed during a run (in `on_saved`, or in another thread), later files went to the new place and the run could remove another run's claim there.
- An answer from the API that is JSON of the wrong shape is a failed request like any other; it used to escape as a `TypeError` from inside the SDK, without the result. Any other unexpected error now notes the files saved before it.
- An image returned in another colour space (a CMYK TIFF) is converted to PNG instead of being dropped as unreadable, and a converted copy no longer carries the colour profile of the space it left. The same holds for such an image sent as an input.
- Python: an interrupt while `generate()` closes its client, after a run that finished, or one that failed, raises `GenerationInterrupted` with the result; it used to raise a bare `KeyboardInterrupt`.
- An option given on the command line is no longer dropped without a word when a swept one cannot be combined with it (`--aspect 16:9 --sweep image-size=1280x720,4K`); it is an error, as it is without the sweep.
- `--json` prints its document for a command line that cannot be parsed and for a prompt that cannot be read; it used to print nothing. Its `error` is the first error, as documented.
- A response that was received is in the result even when its first image could not be saved, with what the model said, and so is every response before an interrupt.
- An answer from the API that is not JSON, such as a proxy's error page, or that holds an image which is not valid base64, is a failed request like any other; it gave a traceback.
- An answer from the API with nothing in it, neither a response nor the reason a prompt was blocked, is a failed request, and the command exits with status 1. That includes an error sent with HTTP status 200, a response whose candidates are all empty, and a blank reason. A run that had saved an image before one was reported as a success.
- What every candidate in a response holds is kept. An image in any but the first was dropped, though only one is asked for and more have not been seen.
- A file that fails as it is closed, when the last of it is written to a full disk, is removed like one that fails sooner.
- `gemini-imageinfo` shows a recorded temperature of 0.
- An image the model returned empty is skipped with a warning, where an empty file used to be saved.
- A response whose only image was among the model's thoughts is said to hold no image, not to be "an image part that was not readable".
- `--format jpeg` shows a PNG's single transparent colour on white, like any other transparency.
- `--like` no longer takes another program's `.json` file for a sidecar because it has a `version`, reads only a PNG's text as a record (a GIF's `background` is not one), keeps a recorded 1:1 aspect ratio, and reports `--like .` as a mistake where it gave a traceback. An empty prompt given with it is no longer replaced by the recorded one.
- An input's kind and MIME type come back from a sidecar as they were recorded.
- A config file under a `~user` that does not exist, and an input path with a null in it, are reported as mistakes where they gave a traceback. So are an output directory with a null in its name, which a config file can spell, and a prompt holding half of a surrogate pair, which a sidecar can.
- `--format webp` keeps a PNG's single transparent colour transparent; it came out opaque.
- An image that is converted is turned the way its EXIF orientation says to show it. The copy has no EXIF data, so a photo stored on its side used to come out on its side.
- A client that fails as it is closed no longer replaces what the run returned or raised; the failure is a warning.
- `--like` on a PNG from a mask edit or an upscale that named no aspect ratio no longer takes one from the config file: the shape was left to the input, and still is.
- A run whose output directory cannot be listed gives up the name it had claimed.
- A damaged input image is reported as an error about that file (a `RequestError`) however the image library reports it; some gave a traceback.
- A returned image that cannot be converted is saved as it came in those cases too, as promised, where the run used to stop with a traceback.
- A file whose writing is interrupted (Ctrl-C) is removed, like one whose writing fails, so no partial image is left behind.
- An empty string as an input is refused; it was taken for the working directory.
- An API key in the environment is used instead of any key in a `.env` file. A `GOOGLE_GENERATIVE_AI_API_KEY` in the file used to replace a `GEMINI_API_KEY` or `GOOGLE_API_KEY` that was exported, so a run could be billed to the wrong key. The file is not read when the environment holds a key or asks for Vertex AI, and its key is no longer put into the environment.
- A reference in a `.env` file (`GEMINI_API_KEY=${OTHER}`) is no longer replaced by the value it names. The file can come from someone else, and could have sent any variable's value to Google as the API key. Write the key itself in the file, or export it.
- An API key with a line break, an accented letter or any other character that is not printable ASCII is reported as a mistake, without showing the key. A line break in the middle put the whole key into the error message, and an accented letter gave a traceback. A temporary token for the Live API, which cannot generate images, is refused the same way; it gave a traceback too.
- A Google Cloud credentials file that is missing, that cannot be read or that Google's library cannot load is reported as that. The message was "No credentials found", or a traceback. An access token, a quota project or scopes that could not be sent are now found before the output directory is created; they gave a traceback, or an error that showed the token.
- `GOOGLE_GENAI_USE_ENTERPRISE`, the newer name in Google's SDK for `GOOGLE_GENAI_USE_VERTEXAI`, means the same here: Application Default Credentials are used. With an API key set, it used to send that key to Vertex AI.
- A service account's credentials ask for the Google Cloud scope that Vertex AI needs. They asked for none.
- An SVG whose preview could not be saved says so, with the reason: `no_preview_reason` in `--json` and on `SavedImage`. Only a warning did, and not if the disk was full or the run was interrupted.
- A command ended by `SIGTERM`, or by its terminal closing, stops as an interrupted one does: it reports what it saved and gives up the name it held. It left `.<name>.claimed` in the output directory, so later runs of that name got a suffix. The status is 143 or 129.
- An interrupt that comes just as a file is written, or just as a run ends, no longer leaves files out of the report. One that comes just as a name is claimed no longer leaves the claim behind.
- `--like` and `gemini-imageinfo` find nothing recorded in a PNG from another program, such as ComfyUI, unless it names a Gemini or Imagen model as this tool's do. They took any prompt it held for one of this tool's.
- A sidecar or a config file that is nested too deeply to read is reported as unusable, and `gemini-imageinfo` prints an escape for a character that the terminal cannot show. Both gave a traceback.
- A 16-bit grey image keeps its brightness when it is converted to WebP or JPEG, and so does a 16-bit grey TIFF in big-endian order given as an input. Both came out almost entirely white. With Pillow 13, a 16-bit PGM input is accepted again.
- A 16-bit mask with nothing brighter than mid-grey is refused before it is sent, by the rule that 8-bit masks have. A nearly black one passed the check, and the API refused it.
- A 16-bit grey base image for a mask edit is refused if it has pixels of the colour that it marks as transparent, as the API does, and only then. One with such pixels could pass the check, and one without could fail it.
- An API error is shown as its status and message (`The API answered HTTP 400 INVALID_ARGUMENT: API key not valid.`), without the raw answer around them. In Python, the SDK's error with the whole answer is the `__cause__` of the `GenerationError`'s own `__cause__`.
- A byte order mark at the start of a prompt file, which some editors for Windows write, is no longer sent as part of the prompt.
- A PNG with a text entry called `transparency` can be the base image or the mask of a mask edit; it gave a traceback.
- If the API splits an answer over several responses and a later one fails or is interrupted, what came before is kept: the images are saved, and are reported beside the error. An answer that goes round in a circle is an error, where it was asked for without end.
- A response that holds something other than text and images says so, and names it, where the reason was "the model gave no reason".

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

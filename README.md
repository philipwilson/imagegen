# gemini-imagegen

Generate images using Google's Gemini (Nano Banana) image models, from the command line or from Python.

## Installation

```bash
pip install -e .
```

## Setup

Authenticate with either an API key or Google Cloud Application Default
Credentials. An API key takes precedence if both are available.

### Option 1: API key

Get an API key from https://aistudio.google.com/apikey

Set it via environment variable:
```bash
export GOOGLE_GENERATIVE_AI_API_KEY="your-api-key"
```

Or create a `.env` file in the directory you run `gemini-imagegen` from, or in any directory above it (the nearest one is used):
```
GOOGLE_GENERATIVE_AI_API_KEY=your-api-key
```

`GOOGLE_API_KEY` and `GEMINI_API_KEY`, the names Google's own SDK reads, are used if `GOOGLE_GENERATIVE_AI_API_KEY` is not set, in that order. A key in the environment is used instead of any key in a `.env` file, whichever of the three names each has.

Only the command-line tool reads `.env`, and only if the environment neither holds an API key nor asks for Vertex AI. It takes only an API key from the file, under one of the three names above, and takes it as it is written: a reference such as `${OTHER}` is not replaced by the value of `OTHER`. Anything else in the file is ignored, the settings for Vertex AI below among them: the file is found in whatever directory the command runs in, so it is not trusted to say which credentials file to load or where requests go. A variable the environment already sets, even to nothing, keeps its value, and `PYTHON_DOTENV_DISABLED=1` keeps the file from being read at all. The Python API reads the environment as it is.

### Option 2: Application Default Credentials (Vertex AI)

Requires a Google Cloud project with the Vertex AI API enabled.

```bash
gcloud auth application-default login
export GOOGLE_CLOUD_PROJECT="your-project-id"   # optional if ADC has a default project
export GOOGLE_CLOUD_LOCATION="global"           # optional, defaults to global
```

To use ADC even when an API key is set, set `GOOGLE_GENAI_USE_VERTEXAI=true`, or `GOOGLE_GENAI_USE_ENTERPRISE=true`, which is the newer name in Google's SDK. If both are set, the newer one decides.

## Usage

```bash
# Basic text-to-image
gemini-imagegen "A cat wearing a top hat"

# Use the fast, inexpensive Nano Banana 2 Lite
gemini-imagegen --model flash-lite "A cat wearing a top hat"

# Use Nano Banana Pro for higher quality
gemini-imagegen --model pro "A serene Japanese garden"

# Custom aspect ratio
gemini-imagegen --aspect 16:9 "Mountain landscape at sunset"

# Read prompt from file
gemini-imagegen -f prompt.txt
echo "A heron at dusk" | gemini-imagegen -

# Edit/transform an existing image
gemini-imagegen -i photo.jpg "Convert to watercolor painting"

# Multiple reference images
gemini-imagegen -i ref1.jpg -i ref2.jpg "Combine these styles"

# Generate multiple images
gemini-imagegen -n 4 "A whimsical steampunk teapot"

# Adjust creativity with temperature
gemini-imagegen -t 1.5 "An abstract painting"

# Convert to WebP
gemini-imagegen --format webp "A crystal ball"

# Nano Banana 2.1 with 4K output
gemini-imagegen --model nb21 --image-size 4K "A detailed botanical poster"

# Panoramic banner (not pro; pair with 2K or 4K for usable height)
gemini-imagegen --model nb21 --aspect 8:1 --image-size 2K "City skyline at dusk"

# Use higher thinking effort for complex layouts or typography
gemini-imagegen --thinking high "Detailed infographic explaining solar eclipses"

# Ground generation in live Google Search results
gemini-imagegen --search "5-day weather forecast poster for Tokyo"

# Nano Banana 3 with 8K output (Gemini API paid tier only)
gemini-imagegen --model nb3 --image-size 8K "Print-resolution botanical poster"

# Transparent background (nb3 only): stickers, icons, cut-outs
gemini-imagegen --transparent "Die-cut sticker of a smiling red apple"

# Layered SVG with editable text (nb3 only); saves an .svg plus a raster preview
gemini-imagegen --svg "Flat coffee shop logo with the text HELLO BREW"

# Convert to PNG, which records the prompt and options in the file
gemini-imagegen --format png "Photo of a lighthouse at dusk"

# Exact pixel dimensions (nb3 only); do not pass --aspect
gemini-imagegen --image-size 1280x720 "Video thumbnail of a rocket launch"

# Masked edit (nb3 only): change only the white area of a PNG mask
gemini-imagegen -i photo.jpg --mask sky.png "Add a hot air balloon"

# Upscale images unchanged (nb3 only); no prompt
gemini-imagegen --upscale -i photo.jpg --image-size 4K

# Video input: a local file or a YouTube URL (not pro)
gemini-imagegen -i talk.mp4 "Poster summarising this video"
gemini-imagegen -i "https://www.youtube.com/watch?v=VIDEO_ID" "Poster summarising this video"

# PDF input (all models)
gemini-imagegen -i report.pdf "Infographic of the key figures"
```

## Models

All models support text-to-image and image editing with reference images.

| Flag | Model ID | Name |
|------|----------|------|
| `--model flash-lite` | `gemini-3.1-flash-lite-image` | Nano Banana 2 Lite |
| `--model pro` | `gemini-3-pro-image` | Nano Banana Pro |
| `--model nb21` | `gemini-nano-banana-2.1` | Nano Banana 2.1 |
| `--model nb3` | `gemini-nano-banana-3` | Nano Banana 3 |

`nb3` is the default. Google released it on December 8, 2026, to the Gemini API's paid tier only.

What each model accepts:

| Model | Image sizes | Thinking levels | Panoramic ratios | Search | Video | Transparent | SVG | Custom size | Mask | Upscale |
|-------|-------------|-----------------|------------------|--------|-------|-------------|-----|-------------|------|---------|
| `flash-lite` | 1K, 2K, 4K | minimal, high | yes | no | yes | no | no | no | no | no |
| `pro` | 1K, 2K, 4K | low, high | no | yes | no | no | no | no | no | no |
| `nb21` | 1K, 2K, 4K | minimal, medium, high | yes | yes | yes | no | no | no | no | no |
| `nb3` | 1K, 2K, 4K, 8K | minimal, medium, high | yes | yes | yes | yes | yes | yes | yes | yes |

Both tables are checked against `MODEL_SPECS` in `gemini_imagegen/models.py`, the one place a model's capabilities are defined.

A model that Google deprecates is removed from this table once its replacement is in it. `flash` (`gemini-2.5-flash-image`, which Google shuts down on March 15, 2027) went that way in 0.2.0: use `flash-lite`, `nb21` or `nb3`.

## Options

| Option | Short | Description |
|--------|-------|-------------|
| `--model` | `-m` | Model to use (see above). Like `--format`, `--image-size` and `--thinking`, it takes its value in any case |
| `--aspect` | `-a` | Aspect ratio (see below; allowed values depend on the model). Default `1:1`. Cannot be combined with a custom `WIDTHxHEIGHT` `--image-size`. Also spelt `--aspect-ratio`, as in Python |
| `--prompt-file` | `-f` | Read the prompt from a UTF-8 text file. `--file` is an older name for the same option. A prompt of `-` reads it from standard input instead |
| `--input` | `-i` | Input(s), one per `-i`: reference images for editing, PDF files, and video files or YouTube URLs (see Inputs below). `--image` is an older name for the same option |
| `--number` | `-n` | Number of images to generate |
| `--temperature` | `-t` | Creativity 0.0-2.0 |
| `--format` | | Save each image as `png`, `webp` or `jpeg` (saved as `.jpg`), converting it unless it came in that format. Without it an image is saved as the model returned it (see Output files below). An image with a side over 16383 px (8K panoramas) is saved as PNG, since WebP cannot hold it. `jpeg` cannot be combined with `--transparent`. Only PNG files record the prompt and options |
| `--output-dir` | `-o` | Directory to save the files in (default: `output/`). It is created, and checked for being writable, once credentials are found and before anything is sent. `--output` is an older name for the same option |
| `--name` | | What to call the files: `--name sunset` saves `sunset_1.jpg`, `sunset_2.jpg` (see Output files below). Default: `gemini_<date>_<time>` |
| `--sidecar` | | Record the prompt, the options and the paths of the inputs in a `.json` file beside each image (see Records below). `--no-sidecar` turns off one the config file asked for |
| `--like` | | Ask again for what made an image: `--like IMAGE` reads the prompt and options recorded with it, and anything else on the command line replaces what is recorded (see Records below) |
| `--unset` | | Leave an option at its default, whatever the config file and the `--like` record say of it: `--unset temperature`. Repeatable |
| `--sweep` | | Run once for each value of an option: `--sweep model=pro,nb3`. Repeatable, for every combination (see Sweeps below) |
| `--quiet` | `-q` | Print only the path of each file, as it is saved, one to a line |
| `--json` | | Print one JSON document when the command ends, and nothing else (see Scripting below) |
| `--list-models` | | Show what each model can do, and exit |
| `--image-size` | | Output size `1K`, `2K`, `4K` or `8K`, or with `nb3` custom pixel dimensions as `WIDTHxHEIGHT` (each side 512-2048, e.g. `1280x720`); these cannot be combined with `--aspect`. The sizes each model accepts are in the table above. |
| `--thinking` | | Reasoning depth: `minimal`, `low`, `medium` or `high`. The levels each model accepts are in the table above. Also spelt `--thinking-level` |
| `--search` | | Enable Google Search grounding for real-world/current facts (not `flash-lite`). Also spelt `--google-search` |
| `--transparent` | | Generate on a transparent background, saved with an alpha channel (`nb3` only). |
| `--mask` | | Binary PNG mask for the first `--input`: only its white area is edited (`nb3` only). See Inputs below. |
| `--upscale` | | Enlarge the `--input` image(s) to `--image-size` `2K`, `4K` or `8K` without changing their content (`nb3` only). Takes no prompt; cannot be combined with `--aspect`, `--search`, `--svg`, `--transparent`, `--mask` or `-n`. |
| `--svg` | | Generate a layered SVG with editable text (`nb3` only). Each image is saved as `.svg` plus a flattened raster preview with the same number. Cannot be combined with `--search` or `--image-size 8K`; `4K` is accepted, but the preview still comes back 2048 px wide. |

The command exits with status 0 if every request was answered and at least one file was saved, 1 if a request failed or nothing was saved (it then says `No image was saved.`), 2 if the command could not be run as written (a mistake on the command line or in the config file, an unusable input file or an output directory that cannot be written to) and 130 if interrupted. A command that is told to end, by `SIGTERM` or by its terminal closing (`SIGHUP`), stops as an interrupted one does: it reports what it saved, gives up the name it held, and exits with status 143 or 129. A prompt that was blocked and a model that returned no image are answers, reported with their reason; an answer with nothing in it, neither a response nor a reason, is a failed request, whatever its HTTP status. `python -m gemini_imagegen` runs the same command.

Without `--quiet` or `--json`, the command first prints what the request asks for, then a line for each request as it is sent and each file as it is saved. When a response yields no image, a warning says why as far as the API does: the reason a prompt was blocked, the reason the model stopped, or that it answered in words alone. A request the API refuses because it is overloaded (HTTP 503) or because requests are coming too fast (429) is sent again after 2 seconds and, if need be, once more after another 8, each wait announced by a warning; any other refusal ends the run. A request that takes more than ten minutes fails.

### Scripting

Standard output carries the progress of the run; warnings and errors always go to standard error. Two options make the output something a program can read:

- `--quiet` prints only the path of each file, as soon as it and its sidecar are saved, one to a line: `gemini-imagegen -q "A tin robot" | xargs open`. If a path cannot be printed (the disk behind a redirection is full, or the stream's encoding cannot spell the name), the command stops there with status 1 and sends nothing more. With `--sidecar` a path is printed once its sidecar is there, so a run that is interrupted between the two has saved an image it did not print; `--json` accounts for everything a run saved, however it ended.
- `--json` prints one JSON document when the command ends. Its `files` are the paths saved; `runs` has one entry for the request (one for each combination of a sweep), with that run's `files`, the `sidecars` that were written beside them, the values its `sweep` gave it, whether it was `sent` (the API was asked at least once) and how many `requests` it made of it, its `responses`, each with its `images` (the `path` of each, with its `preview` and its `sidecar`, or `null`, the `no_preview_reason` if a preview came with it and was not saved, its `position` among the images the response returned, the `source` input it is the enlarged copy of when upscaling, and whether it was `converted`), the returned images that were `unsaved` (each with its `position`, the `reason` and its `source`), the `text` the model said, and the `no_image_reason` if it held no image with its `no_image_kind` (`blocked`, `stopped`, `text_only`, `unreadable` or `unexplained`), which is the one for a program to test, and its `error`, the message if it failed and `null` if not; the document's own `error` is the first error there was, or `null`. It is printed for a command that failed or was interrupted too, with what was saved and said before that, and for a command line that could not be understood, with no runs.

### Sweeps

`--sweep OPTION=VALUE,VALUE` sends the request once for each value, and several of them send it for every combination:

```bash
gemini-imagegen --sweep model=pro,nb3 --sweep temperature=0.5,1.5 --name boat "A paper boat"
# boat_pro_0.5_1.jpg  boat_pro_1.5_1.jpg  boat_nb3_0.5_1.jpg  boat_nb3_1.5_1.jpg
```

`OPTION` is `model`, `aspect`, `format`, `image-size`, `thinking` or `temperature`. Each run's files are named for its values, after `--name` or after one `gemini_<date>_<time>` for the whole sweep. Every combination is checked before any request is sent, so one the model cannot do costs nothing; so is a value listed twice, and an option that is both swept and given. The sweep then says how much it is about to ask for (`Sweep: 4 runs, 4 requests`) before it sends the first. Each input file is read once, before the first request, so every run sends the same bytes. Every run's file name is claimed then too, and the directory is asked whether it has room for the name of the last image the run asks for; a response that holds more images than were asked for can still run past that. A run that fails does not stop the ones after it: each failure is reported, and the command exits with status 1. The exception is a run that fails because a file cannot be written, on a full disk for one: the runs after it would write to the same place, so they are not sent, and `--json` lists each with `"sent": false`, as it does the runs a Ctrl-C came before.

### Config file

Standing choices go in `~/.config/gemini-imagegen/config.toml` (under `$XDG_CONFIG_HOME` if that is set), or in the file `GEMINI_IMAGEGEN_CONFIG` names:

```toml
model = "pro"
output-dir = "~/Pictures/generated"
sidecar = true
```

It can set `model`, `aspect`, `format`, `image-size`, `thinking`, `temperature`, `number`, `output-dir` and `sidecar`. An option's value is the one given on the command line, else the one `--like` finds recorded, else the config file's, else the default. A value `--sweep` gives counts as given on the command line. The Python API reads no config file.

A value from the config file or a record gives way where one from a higher place leaves it no room: an aspect ratio and a number to `--upscale`, an aspect ratio to an `--image-size` in pixels (and such a size to an aspect ratio), and a format without transparency to `--transparent`. Two options given on the same command line that cannot be combined are an error, swept or not. For anything else, `--unset OPTION` leaves the option at its default for one command, and an error about a value the command line did not give says which file it came from. A value that does not suit its option is an error only if it is used: one that is replaced, gives way or is unset does no harm. The file itself always has to be readable and to set only what it can.

### Aspect ratios

- **`flash-lite`, `nb21`, `nb3`**: `1:1`, `2:3`, `3:2`, `3:4`, `4:3`, `4:5`, `5:4`, `9:16`, `16:9`, `21:9`, plus the panoramic ratios `1:4`, `4:1`, `1:8`, `8:1`
- **`pro`**: the ten standard ratios above only. The API rejects panoramic ratios for this model.

At the default `1K` size a panoramic image is short on its narrow side (an `8:1` image is roughly 2928×352). Use `--image-size 2K` or `4K` for panoramas you intend to display at full width.

### Inputs

`-i` accepts more than reference images:

- **Video** (`flash-lite`, `nb21`, `nb3`): a local video file or a YouTube URL. Other URLs are not fetched. `flash-lite` has a 65,536-token input limit: a 3-second clip works, a several-minute video does not.
- **PDF** (all models): a local `.pdf` file.
- An input is classified by its file name: `.pdf` is a PDF; `.mp4`, `.m4v`, `.mov`, `.webm`, `.mkv`, `.avi`, `.mpeg`, `.mpg`, `.wmv`, `.flv` and `.3gp` are videos; any other file is opened as an image.
- PNG, JPEG, WebP and HEIC/HEIF images are sent as they are, so a photo keeps its EXIF orientation. An image in another format is converted to PNG first (an animation as its first frame).
- Every input file is read before anything is sent, so a missing or unreadable one costs nothing.
- Local videos and PDFs are sent inline in the request, so large files make for slow uploads.

**Masked editing** (`--mask`, `nb3` only) restricts an edit to part of an image. The first `-i` is the base image; the mask is a PNG with exactly the same pixel dimensions, white where the model may paint and black where the image must stay as it is. Pixels along the mask boundary can still shift slightly for blending. Further `-i` images act as ordinary references. The output keeps the base image's shape unless you pass `--aspect`. The base image must be opaque, and `--mask` cannot be combined with `--svg`; it does work with `--transparent`.

**Upscaling** (`--upscale`, `nb3` only) returns one enlarged image per `-i` input, in order. `8K` needs an input of at least 2K. If one of them comes back empty or unreadable, the files are still numbered without a gap, so go by `--json` and not by the numbers: each image there names the input it is of (`source`), and the one that is missing is among `unsaved`. If the response holds more or fewer images than there were inputs, which is of which is not known: a warning says so, and `source` is `null`. The same goes for images that come as more than one candidate answer.

With an API key, `--mask` and `--upscale` are sent to the `v1alpha` API version, like `--transparent` and `--svg` below.

Two more `nb3` editing styles need no option, only a prompt:

- **Sketch-guided edits**: draw arrows, boxes or doodles on a copy of the image and pass it with `-i` alongside a prompt describing the change.
- **Layer decomposition**: `gemini-imagegen -i poster.png "Decompose the layers in this image."` returns 3 to 6 full-canvas PNG layers.

### Transparent and SVG output

`--transparent` and `--svg` work with both an API key and Vertex AI. With an
API key the request is sent to the `v1alpha` API version, the only one where
the Gemini Developer API currently accepts these fields.

SVG files reference web fonts by URL, so text renders with the intended font
only when the viewer can load it. The options cannot be recorded in an
`.svg`; with `--format png` they are written to the preview image instead.

## Output files

Files are named `gemini_<date>_<time>_<number>`, or `<name>_<number>` with `--name`, and a run never overwrites one: if files of that name are there already, the run's name gains a suffix (`sunset-2_1.jpg`). Names that differ only in the case of their letters, or in how Unicode writes an accented one, count as one, since on many disks they are (`Sunset` after `sunset` becomes `Sunset-2`). While it is going, a run holds its name with an empty file, `.sunset.claimed`, so that two runs started at the same moment cannot share one and mix their files; it is removed when the run ends, unless the process is killed outright. A file that cannot be written in full, on a full disk for one, is removed again.

Without `--format`, each image is saved byte for byte as the model returned it, under the extension of the format its first bytes say it is in, whatever the API called it. Only those first bytes are checked: such a file has not been decoded, and one that is cut short further in is saved all the same. What is not in a known format is read as an image and saved as PNG, and what cannot be read as one is not saved: a warning says so, and the response reports it (`unsaved`). Every model returns a JPEG, and `nb3` a PNG with `--transparent`. Those files carry Google's Content Credentials, a signed C2PA record saying that the image was made by Google's AI, which tools such as [Content Credentials Verify](https://contentcredentials.org/verify) can read.

`--format` names the format to save in, and an image that did not come in it is converted. A converted file has no Content Credentials: they do not survive re-encoding, and anything written into a file afterwards would invalidate them. Which files that leaves them in:

| | Image returned as JPEG | Image returned as PNG (`--transparent`) |
|---|---|---|
| no `--format` | saved as it came, with credentials | saved as it came, with credentials |
| `--format jpeg` | saved as it came, with credentials | refused: JPEG cannot be transparent |
| `--format webp` | converted, no credentials | converted, no credentials |
| `--format png` | converted, no credentials, options recorded | rewritten, no credentials, options recorded |

So the two things a file can carry exclude each other: Google's credentials, or with `--format png` your prompt and options (below). `--format png` also makes a much larger file with no more detail in it, since what it holds was a JPEG, unless the image is transparent.

A returned image that cannot be converted is saved as it came, with a warning.

## Records

An image saved as the model returned it holds no trace of the prompt that made it. `--sidecar` writes one beside it: `gemini_<date>_<time>_1.json` next to `gemini_<date>_<time>_1.jpg`, holding the prompt and every option, in use or not, under its Python name (`aspect_ratio`, `google_search`), each of the `inputs` with its kind and its full path or URL, the `mask` by its full path, the model's alias and its `model_id`, and the `format` and `version` that say what the file is. Under `image` it says which file it was written for: its name (`file`), its size (`bytes`) and its `sha256`, its `position` among the images its response `returned`, the input an upscaled image is the enlarged copy of (`source`, or `null` where that is not known), whether it was `converted` here, and the same name, size and digest for the `preview` of an SVG. An SVG and its preview share one, which is written before the preview is: if the preview then cannot be written, the sidecar names a file that is not there. The image itself is untouched, so it keeps its Content Credentials.

`--like IMAGE` asks again for what made an image. It reads the image's sidecar or, if it has none, what a PNG saved with `--format png` holds, and uses that prompt and those options unless the command line gives others. The image has to be there: a sidecar whose image has gone is not used in its place, though `--like` takes the sidecar itself (`--like output/sunset_1.json`). A sidecar knows its image by size and digest, so one left beside a different image of the same name is refused, as is one whose image has been edited since, and one that names no image (`"image": null`); an image and its sidecar can be renamed together. To use a sidecar whatever is beside it, name the sidecar. A sidecar written before version 2 says nothing of its file, and is read as the record of whatever image has its name.

An image that was one of several an upscale enlarged is asked for again from its own input alone, which the command says before sending it; give the inputs with `-i` to send others. Where the sidecar does not say which input the image came from, all the recorded inputs are sent:

```bash
# The same request again
gemini-imagegen --like output/gemini_20261219_123456_1.jpg

# The same, but four images from pro
gemini-imagegen --like output/gemini_20261219_123456_1.jpg --model pro -n 4
```

A sidecar names the inputs and the mask by their full paths, so `--like` finds them from any directory. Those files are read and sent again, so the command says which they are before it sends anything: use `--like` on a record you trust, as you would run a script. A PNG says only how many inputs there were, and whether there was a mask, so a request that had some needs them given again with `-i` and `--mask`, or left out with `--unset input` and `--unset mask`; it does not record `--format`, and its aspect ratio is the one that was sent, asked for or not. What a PNG leaves unsaid of the temperature, the image size and the thinking level was left to the model, and is again, whatever the config file sets. A PNG saved by an earlier version cannot say so: there the config file's value is used, and the command says which values it took from it before sending anything; `--unset temperature` leaves one out. A PNG is taken to hold nothing if its text has neither a `record_version` nor the name of a Gemini or Imagen model, as when ComfyUI made it. One that names such a model beside a prompt is read, whichever program made it, because earlier versions of this one wrote nothing more to tell them by. Neither records `--number`. `--unset` leaves out something recorded: `--like IMAGE --unset search` asks again without Google Search. A `.json` file that has a sidecar's name but does not say it is one is passed over; one that says so but cannot be read as this version writes them is an error.

## PNG Metadata

Files saved with `--format png` record the options that produced them, as text entries. No other file does.

| Key | Present |
|-----|---------|
| `record_version` | always: `2`. What the text can say and does not was left at its default. A PNG saved before this has no version |
| `prompt` | always, except for an upscale |
| `model` | always (the model ID) |
| `aspect_ratio` | unless the size was a custom `WIDTHxHEIGHT`, or a mask edit or upscale kept the input's shape |
| `temperature`, `image_size`, `thinking_level` | when set |
| `google_search`, `upscale`, `mask_edit`, `svg_preview` | `true` when used |
| `background` | `transparent` with `--transparent` |
| `inputs` | how many inputs there were, when there were any |

View them with:

```bash
gemini-imageinfo output/gemini_20261219_123456_1.png
```

For a PNG it shows only the entries listed above, whatever else the file holds, and says that it found none for a file saved without `--format png` or made by another program. A character that the terminal cannot show is printed as an escape (`\xe9`). For an image with a sidecar it shows what the sidecar holds, whatever the image's format.

Or via Python:
```python
from PIL import Image

with Image.open("output/gemini_20261219_123456_1.png") as img:
    print(img.info)  # {'prompt': '...', 'model': '...', ...}
```

## Python API

`generate_image(prompt, *, output_dir="output", name=None, sidecar=False, client=None, on_saved=None, **options)` takes the options below as keyword arguments, and so does `ImageRequest(prompt, **options)`. They are the fields of `ImageRequest`, whose docstring describes each one, and are typed (`ImageOptions`), so a type checker catches a misspelt one; at run time a keyword that is not a field is a `TypeError`, as it is for any function. The values it refers to (`MODEL_SPECS`, `DEFAULT_MODEL`, `ASPECT_RATIOS`, `IMAGE_SIZES`, `THINKING_LEVELS`, `OUTPUT_FORMATS`, `TEMPERATURE_RANGE`, `UPSCALE_IMAGE_SIZES`, `CUSTOM_DIMENSION_MIN`, `CUSTOM_DIMENSION_MAX`) can be imported from `gemini_imagegen`, as can everything else named in this section.

The package itself is the interface: import from `gemini_imagegen`, not from the modules inside it, which can change between releases.

```python
from gemini_imagegen import generate_image

result = generate_image(
    prompt="A cyberpunk cityscape",
    model="pro",
    aspect_ratio="16:9",
    number=2,
    temperature=1.2,
)
result.files  # every image file saved, in order; empty if no response held an image

# One outcome for each request sent (number of them): its images, what the
# model said, and why it held no image if it held none
for outcome in result.responses:
    for image in outcome.images:  # each a SavedImage
        print(image.path, image.preview, image.sidecar)  # the last two are None if there is none
    if not outcome.images:
        print(outcome.no_image_reason)  # e.g. "the prompt was blocked (PROHIBITED_CONTENT)"
        print(outcome.no_image_kind)  # NoImageKind.BLOCKED: the same, for a program to test

# Be told of each file as it is saved, rather than when the run ends, by its
# absolute path. An exception on_saved raises is logged as a warning, and
# the run goes on.
result = generate_image(prompt="A tin robot", number=4, on_saved=print)

# Transparent sticker and layered SVG logo (nb3)
result = generate_image(prompt="A die-cut sticker of a red apple", transparent=True)
result = generate_image(prompt="A flat logo with the text HELLO", svg=True)  # .svg and preview

# Build the request yourself to check options without generating, or to reuse one
from gemini_imagegen import ImageRequest, generate

request = ImageRequest(prompt="A lighthouse at dusk", model="nb21", aspect_ratio="16:9")
result = generate(request, "output")

# Pass a client to reuse it across requests; otherwise each call creates one and
# closes it. create_client() makes the same client: it reads the environment as
# described under Setup and sets a ten-minute timeout (REQUEST_TIMEOUT_SECONDS).
# A google.genai.Client of your own works too, with whatever timeout you give it.
from contextlib import closing

from gemini_imagegen import create_client

with closing(create_client()) as client:
    for prompt in ("A lighthouse at dawn", "A lighthouse at dusk"):
        generate_image(prompt=prompt, client=client)

# A request stores its inputs classified by name
from pathlib import Path

from gemini_imagegen import ImageFile, VideoFile

request = ImageRequest(prompt="A poster", inputs=["photo.jpg", "talk.mp4"])
request.inputs  # (ImageFile(Path("photo.jpg")), VideoFile(Path("talk.mp4"), "video/mp4"))
# One built by hand is taken as it is, which is how to send a video under another name
ImageRequest(prompt="A poster", inputs=[VideoFile(Path("talk.bin"), "video/mp4")])

# Progress and warnings go to the "gemini_imagegen" logger; nothing is printed
import logging

logging.basicConfig(level=logging.INFO)

# Masked edit, upscale, and video/PDF inputs
result = generate_image(prompt="Add a hot air balloon", inputs=["photo.jpg"], mask="sky.png")
result = generate_image(inputs=["photo.jpg"], upscale=True, image_size="4K")  # no prompt
result = generate_image(prompt="Poster summarising this video", inputs=["talk.mp4"])

# Saved as it came, with the request recorded in a .json file beside it
result = generate_image(prompt="A fox in fresh snow", name="fox", sidecar=True)

# Converted to PNG with the options recorded in it, and exact pixel dimensions
# (nb3; leave aspect_ratio unset)
result = generate_image(prompt="A lighthouse at dusk", output_format="png")
result = generate_image(prompt="A rocket launch thumbnail", image_size="1280x720")

# Nano Banana 2.1 panorama at 4K with high thinking and Google Search grounding
result = generate_image(
    prompt="A mountain range at dawn",
    model="nb21",
    aspect_ratio="8:1",
    image_size="4K",
    thinking_level="high",
    google_search=True,
)
```

### Errors

Everything the package raises on purpose derives from `ImagegenError`:

| Error | Meaning |
|-------|---------|
| `RequestError` | An option, an input file or the output directory cannot be used. Also a `ValueError`. Nothing was sent. `options` names the fields of `ImageRequest` at fault, if it was options |
| `CredentialsError` | No usable credentials were found. Nothing was sent |
| `GenerationError` | The run stopped: the API refused or failed a request, the network failed, or a file could not be written. `result` is what the run came to before the failure, as `generate()` would have returned it (its `files` are any images saved, and a response that was cut short is there with what it had), and `__cause__` is the underlying error |
| `OutputError` | The `GenerationError` for a file that could not be written. A later run into the same directory is no likelier to go well |

A run that is interrupted (Ctrl-C) raises `GenerationInterrupted`, which is a `KeyboardInterrupt` and not an `ImagegenError`, so that code which does not catch it stops as it would have; it has the same `result`.

```python
from gemini_imagegen import GenerationError, generate_image

try:
    saved_files = generate_image(prompt="A whimsical teapot", number=4).files
except GenerationError as e:
    saved_files = e.result.files
```

## Development

```bash
pip install -e ".[dev]"
pytest && ruff check . && ruff format --check . && mypy
```

The tests never contact the API. `CHANGELOG.md` lists what changed in each version.

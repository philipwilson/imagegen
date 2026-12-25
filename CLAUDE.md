# gemini-imagegen

CLI and Python API for Google's Gemini image models. `README.md` documents every option and model for users, and the docstring at the top of `gemini_imagegen/core.py` maps the modules; neither is repeated here.

## Checks

`pytest` (which measures coverage), `ruff check .`, `ruff format --check .` and `mypy` must all pass before a commit (`pip install -e ".[dev]"` provides them). `.github/workflows/checks.yml` runs the same four on pull requests. mypy also checks the bodies of the tests. A change users can see gets a line in `CHANGELOG.md`.

## Capabilities come from the live API

The capability flags in `MODEL_SPECS` (`models.py`) and the local rejections in `request.py` record what the Gemini API actually did, with the month in a comment beside them. Google's docs have disagreed with the API's behaviour for these models, so:

- Before adding or changing a capability flag, a limit, or an "X cannot be combined with Y" check, run the case against the API and date the comment.
- Reject locally only what the API was seen to reject; leave unverified combinations to the API.
- Live calls are billed, and `nb3` needs a paid-tier key.
- Verification runs on the API-key path. The Vertex AI path is rarely exercised: treat it as unverified unless a comment says otherwise.

## Tests stay off the API

The repo's `.env` holds a real key, and the CLI loads it. `tests/conftest.py` blocks `genai.Client`, `google.auth.default` and the CLI's `.env` loading, so a test that stops raising fails instead of making a billed call. New tests that call `generate()` take the `fake_api` fixture, which installs a fake client. What the SDK itself does with a request or an answer is tested in `tests/test_sdk.py`, through the real client over a transport that answers locally. `tests/conftest.py` also points the CLI at an empty config directory, so the developer's own config file cannot change a test; a test that wants one writes it at the path the `config_home` fixture returns.

## Changing things

- **Add a model:** one `MODEL_SPECS` entry, which states everything the model can do, and a row in each of the README's two model tables (`tests/test_docs.py` checks both against the entry). The CLI's choices and help derive from the table.
- **Add an option:** a field on `ImageRequest`, a keyword with its default in its `__init__`, which stores it through a check of its type, and the same line in `ImageOptions` (a test compares the three), its check in `request.py`, its translation in `_config()` in `api.py`, the CLI flag, in the list one of `_request_arguments()` or `_file_arguments()` returns (`arguments.py`), its line in `_summary()` (`reporting.py`), its line in a sidecar (`record_of()` and `_PLAIN_OPTIONS` in `records.py`, whose layout is written out field by field; a test fails until it is there), the option names in each `RequestError` about it, and the README. The config file, `--sweep` and `--unset` take their option names from the parser, so they need no line. A sidecar gaining a field is a change an older reader gets wrong, so it takes the next `RECORD_VERSION`. Where two options clash and an inherited one should give way to an explicit one, the pair goes in `_clashes()` in `settings.py`, which is the only place precedence is decided. Checks on options run when an `ImageRequest` is built, which reads nothing from disk. `parts.py` reads each input file once, into the part that is sent, and checks it there. Both run before a client exists or a file is written, and raise `RequestError`. `execute()` in `execution.py` owns that order for all jobs of a command: all inputs read, then the client, then every name claimed, then the first request.
- **Comments and docstrings** are short, literal sentences that make sense on first reading. Say what a function returns and raises, and give the reasons that the code cannot show, with the dated evidence for them. Leave out what the code and the names already say.
- **Error messages in the library name the feature, not the CLI flag** ("Upscaling takes no prompt", not "--upscale takes no prompt"): Python callers read them too.
- **Errors:** what callers see is in `errors.py`. `api.py` turns whatever a call can fail with for reasons outside this program (`_CALL_FAILURES`) into an `ApiError`, `output.py` a file that cannot be written into a `WriteError`, and `execute()` puts both into its report. Anything else is a bug and must keep its traceback, so do not widen an `except`. An `ApiError` has a `Reach`, which says which later requests would fail for the same reason and are not sent: raise it only for a failure that the API was seen to repeat, or that its docs say it repeats. The caller's `on_saved` is the one place an `Exception` is caught whole, and it is logged.
- **Add an output format:** one entry in `_FORMATS` in `formats.py`, which holds everything known about a format (name, extension, encoder, how a file in it starts, what it is sent as, alpha, size limit). Validation and the CLI's choices derive from it; no other code names a format. Whether a returned image is kept or converted is decided in `output.py`.
- **Layers:** `tests/test_layers.py` lists the modules that hold rules and what each may import. They touch neither a file, the network nor the SDK, and log nothing. Reading and writing belong in `parts.py`, `output.py`, `reservation.py`, `record_files.py` and `execution.py`. Only `api.py` and `client.py` use the SDK (`core.py` and `execution.py` name its client's type): the rest hands `api.py` a request with its `InputPart`s and gets an `Answer`. The package and the CLI import them only when something is sent (a test fails if `--help` loads the SDK). The CLI tells the user what happens through an `Observer` (`reporting.py`), never by reading the log. `gemini_imagegen/__init__.py` is the public interface.
- **Remove a model:** delete its entry when Google deprecates it and its replacement is in the table, and name the replacement in `CHANGELOG.md` and the README. Nothing marks a model as deprecated in between.

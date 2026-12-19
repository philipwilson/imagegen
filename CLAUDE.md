# gemini-imagegen

CLI and Python API for Google's Gemini image models. `README.md` documents every option and model for users, and the docstring at the top of `gemini_imagegen/core.py` maps the modules; neither is repeated here.

## Checks

`pytest`, `ruff check .` and `mypy` must all pass before a commit (`pip install -e ".[dev]"` provides them). There is no CI, so nothing else will run them.

## Capabilities come from the live API

The capability flags in `MODEL_SPECS` (`models.py`) and the local rejections in `request.py` record what the Gemini API actually did, with the month in a comment beside them. Google's docs have disagreed with the API's behaviour for these models, so:

- Before adding or changing a capability flag, a limit, or an "X cannot be combined with Y" check, run the case against the API and date the comment.
- Reject locally only what the API was seen to reject; leave unverified combinations to the API.
- Live calls are billed, and `nb3` needs a paid-tier key.
- Verification runs on the API-key path. The Vertex AI path is rarely exercised: treat it as unverified unless a comment says otherwise.

## Tests stay off the API

The repo's `.env` holds a real key, and the CLI loads it. `tests/conftest.py` blocks `genai.Client` and the CLI's `.env` loading, so a test that stops raising fails instead of making a billed call. New tests take `fake_client` from `tests/helpers.py` and patch `core.create_client` with it.

## Changing things

- **Add a model:** one `MODEL_SPECS` entry (`_gemini3()` if it shares that family's capabilities) and a README table row. The CLI's choices and help derive from the table.
- **Add an option:** a field on `ImageRequest`, its check in `request.py`, its translation in `_build_config()` or `_build_contents()` in `core.py`, the CLI flag, and the README. Checks on options run when an `ImageRequest` is built, which reads nothing from disk; checks on input files belong in `check_files()`. Both run before a client exists or a file is written.
- **Add an output format:** one entry in `_FORMATS` in `output.py` (extension and encoder). Validation and the CLI's choices derive from it.
- **Deprecate a model:** set `ModelSpec.deprecated` when Google deprecates it; delete the entry once the model is shut down.

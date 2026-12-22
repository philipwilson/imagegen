"""Resolves the command line's options into the requests to send.

Each option's value comes from the highest layer that has one. From lowest to
highest, the layers are:

1. the defaults
2. the config file
3. the record of the image that --like names
4. explicit values, from the command line and --sweep

--unset removes an option from layers 2 and 3. If two values cannot be combined, an
inherited one can be dropped in favour of one from a higher layer, but only for the
pairs in _clashes(). Any other conflict is an error, and so is one between two values
from the same layer.

Config files and records must be readable and follow their required formats, whatever
--unset removes. Only the option values that are left after these steps are checked
against the rules for requests.
"""

import itertools
import os
import re
import tomllib
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from .errors import RequestError
from .formats import OUTPUT_FORMATS, stores_alpha
from .inputs import ImageFile, Input, location_of
from .naming import DEFAULT_OUTPUT_DIR, check_name, timed_name
from .records import read_record
from .request import ImageOptions, ImageRequest, custom_dimensions_of

__all__ = [
    "CONFIG_VARIABLE",
    "STANDING",
    "SWEPT",
    "UNSETTABLE",
    "Layer",
    "Option",
    "Plan",
    "Run",
    "build_plan",
    "listed",
    "load_plan",
    "names_of",
]

# This variable can name the config file, which must then exist. The default is
# gemini-imagegen/config.toml in $XDG_CONFIG_HOME, or in ~/.config if that is unset.
CONFIG_VARIABLE = "GEMINI_IMAGEGEN_CONFIG"
_CONFIG_FILE = Path("gemini-imagegen", "config.toml")
# The options that --sweep can vary, named by the field that they set.
SWEPT = ("model", "aspect_ratio", "output_format", "image_size", "thinking_level", "temperature")
# The options that the config file can set.
STANDING = (*SWEPT, "number", "output_dir", "sidecar")
# The options that --unset can clear. This is everything that the config file or a
# record can set, except the prompt.
UNSETTABLE = (*STANDING, *(name for name in ImageOptions.__annotations__ if name not in STANDING))
_REQUEST_FIELDS = frozenset({"prompt", *ImageOptions.__annotations__})


@dataclass(frozen=True)
class Option:
    """An option that the config file, --sweep or --unset can name.

    Attributes:
        field: The field that it sets.
        names: Its long names, without dashes. Messages use the first.
        parse: Converts the text of a value, as the parser does. None if the value
            is the text itself.
    """

    field: str
    names: tuple[str, ...]
    parse: Callable[[str], object] | None = None


@dataclass(frozen=True)
class Layer:
    """Option values from one source, by field.

    Attributes:
        origin: Where they came from, for messages. Empty for explicit values.
        unrecorded_options: Options that the source may or may not have set (see
            Record). The user is told if another layer supplies one of these.
    """

    values: Mapping[str, object]
    origin: str = ""
    unrecorded_options: tuple[str, ...] = ()


@dataclass(frozen=True)
class _Chosen:
    """The value chosen for an option, and the layer that it came from."""

    value: object
    rank: int
    origin: str


@dataclass(frozen=True)
class Run:
    """One request of the command, and the name for its files."""

    request: ImageRequest
    name: str | None  # None uses the default name
    swept: Mapping[str, str]  # its --sweep values, by option name

    @property
    def sweep(self) -> str:
        """The --sweep values, for display: 'model=pro, aspect=16:9'."""
        return _sweep_text(self.swept)


@dataclass(frozen=True)
class Plan:
    """Everything that the command will do.

    Attributes:
        runs: The requests, in order.
        output_dir: The directory for their files.
        sidecar: Whether to write a sidecar for each image.
        notices: Messages to show before anything is sent.
    """

    runs: tuple[Run, ...]
    output_dir: Path
    sidecar: bool
    notices: tuple[str, ...] = ()


def names_of(options: Iterable[Option], fields: Iterable[str]) -> dict[str, Option]:
    """Return the options that set one of fields, by each of their names, in field order."""
    by_field = {option.field: option for option in options}
    return {
        name: by_field[field]
        for field in fields
        if field in by_field
        for name in by_field[field].names
    }


def load_plan(given: Mapping[str, object], options: Sequence[Option]) -> Plan:
    """Read the config file and the record that --like names, and call build_plan().

    given holds the values from the command line by field, including the prompt.
    options are the ones that parser_and_options() returns. Raises RequestError if
    a file cannot be used, and whatever build_plan() raises.
    """
    unset = _unset(given, names_of(options, UNSETTABLE))
    config = _config(names_of(options, STANDING))
    inherited = [
        Layer(
            {name: value for name, value in layer.values.items() if name not in unset},
            layer.origin,
            layer.unrecorded_options,
        )
        for layer in (config, *_recorded(given, unset))
    ]
    return build_plan(given, inherited, options, sweep_name=timed_name())


def build_plan(
    given: Mapping[str, object],
    inherited: Sequence[Layer],
    options: Sequence[Option],
    *,
    sweep_name: str,
) -> Plan:
    """Resolve and validate every run. Does not read any files.

    given holds the explicit values, and inherited the config file's and record's
    layers, lowest first. sweep_name is the default name for a sweep's files.
    Raises RequestError for an invalid sweep or request. The message names the
    source of an inherited value that is at fault.
    """
    name = given.get("name")
    if name is not None:
        check_name(name)
    layers = [Layer({"output_dir": Path(DEFAULT_OUTPUT_DIR), "sidecar": False}), *inherited]
    explicit = {
        field: value
        for field, value in given.items()
        if field in _REQUEST_FIELDS or field in STANDING
    }
    shown = {option.field: f"--{option.names[0]}" for option in options}
    swept = names_of(options, SWEPT)
    values = _swept_values(cast("Iterable[str]", given.get("sweep", ())), swept, explicit)

    # These two are the same for every run of a sweep.
    unswept = _resolved([*layers, Layer(explicit)])
    output_dir, sidecar = _output_dir(unswept, shown), _sidecar(unswept, shown)

    runs: list[Run] = []
    notices: list[str] = []
    seen: set[ImageRequest] = set()
    # Without a sweep, there is one empty combination and therefore one run.
    for texts in itertools.product(*values.values()):
        combination = dict(zip(values, texts, strict=True))
        varied = {swept[key].field: _parsed(swept[key], text) for key, text in combination.items()}
        chosen = _resolved([*layers, Layer({**explicit, **varied})])
        where = f" (in the sweep: {_sweep_text(combination)})" if combination else ""
        request = _request(chosen, shown, where)
        notices += _inherited_option_notices(chosen, inherited, shown)
        if request in seen:
            raise RequestError(
                f"--sweep asks for the same request twice: {_sweep_text(combination)}"
            )
        seen.add(request)
        run_name = cast("str | None", name)
        if combination:
            stem = run_name if run_name is not None else sweep_name
            suffix = "_".join(_filename_part(text) for text in combination.values())
            run_name = f"{stem}_{suffix}"
        runs.append(Run(request, run_name, combination))

    return Plan(
        tuple(runs),
        output_dir,
        sidecar,
        # Show each notice once, even if it applies to several runs.
        (*_file_notices(unswept), *dict.fromkeys(notices)),
    )


def _resolved(layers: Sequence[Layer]) -> dict[str, _Chosen]:
    """Return each option's value from the highest layer that has it.

    layers are lowest first. For each pair in _clashes(), the option to drop is
    dropped if it comes from a lower layer than the option to keep. ImageRequest
    reports any other conflict.
    """
    chosen: dict[str, _Chosen] = {}
    for rank, layer in enumerate(layers):
        for name, value in layer.values.items():
            chosen[name] = _Chosen(value, rank, layer.origin)
    for preferred, conflicting in _clashes({name: choice.value for name, choice in chosen.items()}):
        if (
            preferred in chosen
            and conflicting in chosen
            and chosen[conflicting].rank < chosen[preferred].rank
        ):
            del chosen[conflicting]
    return chosen


def _clashes(values: Mapping[str, object]) -> list[tuple[str, str]]:
    """Return (option to keep, option to drop) for each pair of values that clash.

    Only pairs that ImageRequest rejects, and where dropping one is what the user
    means, are included:

    - An aspect ratio and a size in pixels both set the shape, so either replaces
      the other.
    - An upscale takes neither an aspect ratio nor a number. The upscale is never
      dropped.
    - A transparent image cannot be saved in a format without alpha. The
      transparency is never dropped.
    """
    clashes = []
    size = values.get("image_size")
    if (
        isinstance(size, str)
        and custom_dimensions_of(size)
        and values.get("aspect_ratio") is not None
    ):
        clashes += [("image_size", "aspect_ratio"), ("aspect_ratio", "image_size")]
    if values.get("upscale") is True:
        clashes += [("upscale", "aspect_ratio"), ("upscale", "number")]
    if values.get("transparent") is True and _stores_no_alpha(values.get("output_format")):
        clashes.append(("transparent", "output_format"))
    return clashes


def _stores_no_alpha(output_format: object) -> bool:
    known = isinstance(output_format, str) and output_format.lower() in OUTPUT_FORMATS
    return known and not stores_alpha(str(output_format).lower())


def _request(chosen: Mapping[str, _Chosen], shown: Mapping[str, str], where: str) -> ImageRequest:
    """Build the ImageRequest from the chosen values.

    If that raises a RequestError, where and the origin of each inherited value at
    fault are added to its message.
    """
    # Values from files can have any type. ImageRequest checks them.
    options: dict[str, Any] = {
        name: choice.value for name, choice in chosen.items() if name in _REQUEST_FIELDS
    }
    try:
        return ImageRequest(**options)
    except RequestError as e:
        raise RequestError(f"{e}{where}{_origins(e.options, chosen, shown)}", e.options) from e


def _output_dir(chosen: Mapping[str, _Chosen], shown: Mapping[str, str]) -> Path:
    """Return the output directory. Raises RequestError if the value is not a usable path."""
    value = chosen["output_dir"].value
    if isinstance(value, Path):
        return value
    # Text comes from the config file, so no shell has expanded a '~'.
    problem = f"it must be a path, not {type(value).__name__}"
    if isinstance(value, str) and "\0" in value:
        # Check this first, because expanduser() raises ValueError for it.
        problem = "its name cannot hold a null character"
    elif isinstance(value, str):
        try:
            return Path(value).expanduser()
        except RuntimeError as e:  # an unknown ~user
            problem = str(e)
    origins = _origins(("output_dir",), chosen, shown)
    raise RequestError(f"Cannot use the output directory: {problem}{origins}", ("output_dir",))


def _sidecar(chosen: Mapping[str, _Chosen], shown: Mapping[str, str]) -> bool:
    """Return whether to write sidecars. Raises RequestError if the value is not a bool."""
    value = chosen["sidecar"].value
    if not isinstance(value, bool):
        origins = _origins(("sidecar",), chosen, shown)
        # The value itself could be too deeply nested to print.
        found = type(value).__name__
        raise RequestError(f"sidecar must be true or false, not {found}{origins}", ("sidecar",))
    return value


def _origins(names: Iterable[str], chosen: Mapping[str, _Chosen], shown: Mapping[str, str]) -> str:
    """Return a line for each inherited value among names, saying where it came from."""
    return "".join(
        f"\n  {shown.get(name, name)} comes from {chosen[name].origin}"
        for name in names
        if name in chosen and chosen[name].origin
    )


def _file_notices(chosen: Mapping[str, _Chosen]) -> tuple[str, ...]:
    """Return a notice for the files that a record names, which are sent again."""
    notices = []
    for name in ("inputs", "mask"):
        choice = chosen.get(name)
        if choice is None or not choice.origin or not choice.value:
            continue
        files = choice.value if isinstance(choice.value, tuple) else (choice.value,)
        locations = ", ".join(location_of(item) for item in files)
        notices.append(f"Using the {name} named by {choice.origin}: {locations}")
    return tuple(notices)


def _inherited_option_notices(
    chosen: Mapping[str, _Chosen],
    inherited: Sequence[Layer],
    shown: Mapping[str, str],
) -> list[str]:
    """Return a notice for each inherited value that a record does not confirm.

    The record cannot say whether its request had that option, so the new request
    may differ from the recorded one. chosen holds the values of one run. Explicit
    values get no notice, and neither do values that were dropped.
    """
    notices = []
    for layer in inherited:
        for name in layer.unrecorded_options:
            choice = chosen.get(name)
            if choice is None or not choice.origin:
                continue
            notices.append(
                f"{layer.origin[:1].upper()}{layer.origin[1:]} does not say whether "
                f"{shown.get(name, name)} was set: using {choice.value} from {choice.origin}"
            )
    return notices


def _unset(given: Mapping[str, object], unsettable: Mapping[str, Option]) -> set[str]:
    """Return the fields that --unset names. Raises RequestError for an unknown option."""
    fields = set()
    for name in cast("Iterable[str]", given.get("unset", ())):
        if name.strip() not in unsettable:
            raise RequestError(f"--unset takes one of: {listed(unsettable)}; '{name}' is not one")
        fields.add(unsettable[name.strip()].field)
    return fields


def listed(named: Mapping[str, Option]) -> str:
    """Return the options as a list for messages, each by its first name."""
    return ", ".join(dict.fromkeys(option.names[0] for option in named.values()))


def _config_file() -> Path | None:
    """Return the config file to read, if any. Raises RequestError if a named one is missing."""
    named = os.environ.get(CONFIG_VARIABLE)
    try:
        if named:
            path = Path(named).expanduser()
            if not path.is_file():
                raise RequestError(f"The config file {CONFIG_VARIABLE} names is not there: {path}")
            return path
        path = Path(os.environ.get("XDG_CONFIG_HOME") or "~/.config").expanduser() / _CONFIG_FILE
    except RuntimeError as e:  # an unknown ~user
        raise RequestError(f"Cannot find the config file: {e}") from e
    return path if path.is_file() else None


def _config(standing: Mapping[str, Option]) -> Layer:
    """Read the config file into a layer.

    build_plan() validates the values that are used. Raises RequestError if the
    file cannot be read, or if it has an unknown or repeated setting.
    """
    path = _config_file()
    if path is None:
        return Layer({})
    try:
        written = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError) as e:
        # ValueError: not UTF-8, or not TOML. RecursionError: nested too deeply.
        raise RequestError(f"Cannot read the config file {path}: {e}") from e
    config: dict[str, object] = {}
    for key, value in written.items():
        option = standing.get(key.replace("_", "-"))
        if option is None:
            raise RequestError(
                f"Unknown setting '{key}' in the config file {path}. "
                f"Choose from: {listed(standing)}"
            )
        if option.field in config:
            raise RequestError(
                f"The config file {path} sets --{option.names[0]} twice, the second time as '{key}'"
            )
        config[option.field] = value
    return Layer(config, f"the config file {path}")


def _recorded(given: Mapping[str, object], unset: Iterable[str]) -> list[Layer]:
    """Return the layers for the record of the image that --like names, lowest first.

    If an upscale enlarged several images, a second layer replaces the inputs with
    the one that this image came from, provided that the record names it.

    Raises RequestError if nothing was recorded. Also raises it if the request had
    files that the record does not name, unless they are given or unset.
    """
    image = given.get("like")
    if not isinstance(image, Path):
        return []
    record = read_record(image)
    if not record.entries:
        raise RequestError(
            f"No recorded options found for {image}: a sidecar (--sidecar) or a PNG "
            "saved with --format png holds them"
        )
    unnamed = [name for name in record.lacks if name not in given and name not in unset]
    if unnamed:
        flags = " and ".join({"inputs": "--input", "mask": "--mask"}[name] for name in unnamed)
        raise RequestError(
            f"{image} was made from files its record does not name: give them again with "
            f"{flags}, or leave them out with --unset"
        )
    layers = [Layer(record.options, f"the record of {image}", record.unrecorded_options)]
    inputs = cast("tuple[Input, ...]", record.options.get("inputs", ()))
    source = None if record.image is None else record.image.source
    if source is not None and len(inputs) > 1:
        layers.append(
            Layer(
                {"inputs": (ImageFile(source),)},
                f"the record of {image}, as the one of its {len(inputs)} inputs "
                "this image was enlarged from",
            )
        )
    return layers


def _swept_values(
    sweeps: Iterable[str], swept: Mapping[str, Option], explicit: Mapping[str, object]
) -> dict[str, list[str]]:
    """Parse each --sweep OPTION=VALUE,VALUE. Returns the values by option name, in order.

    Raises RequestError for a malformed sweep, and for an option that is swept
    twice or also given.
    """
    values: dict[str, list[str]] = {}
    for sweep in sweeps:
        name, _, after = sweep.partition("=")
        name = name.strip()
        texts = [value.strip() for value in after.split(",")]
        if name not in swept or not all(texts):
            raise RequestError(
                f"--sweep takes OPTION=VALUE,VALUE, not '{sweep}'. "
                f"OPTION is one of: {listed(swept)}"
            )
        field = swept[name].field
        if any(swept[other].field == field for other in values):
            raise RequestError(f"--sweep was given '{name}' twice")
        if field in explicit:
            raise RequestError(
                f"--{swept[name].names[0]} is given and swept: which value is meant?"
            )
        values[name] = texts
    return values


def _parsed(option: Option, text: str) -> object:
    """Convert text to a value of option, as the parser would."""
    if option.parse is None:
        return text
    try:
        return option.parse(text)
    except ValueError as e:
        raise RequestError(f"--sweep: '{text}' is not a value --{option.names[0]} takes") from e


def _sweep_text(swept: Mapping[str, str]) -> str:
    return ", ".join(f"{name}={value}" for name, value in swept.items())


def _filename_part(value: str) -> str:
    """Return a swept value in a form for file names: '16-9' for '16:9'."""
    return re.sub(r"[^A-Za-z0-9.]+", "-", value).strip("-")

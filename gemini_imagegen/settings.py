"""Where the command line's options get their values, and the requests they make.

Each option's value comes from the highest of four layers that names it: the
defaults, the config file, the record of the image --like names, and what
was given explicitly, which is the command line together with the values of
a --sweep. --unset keeps the config file and the record from naming an
option.

The explicit layer is never altered. Where an explicit value and an
inherited one cannot be combined, the inherited one gives way, for the few
pairs listed in _clashes(); two explicit values that cannot be combined are
an error, as they are to ImageRequest.

A file has to be one that can be read, and that holds what it may. Whether
a value in it suits its option is asked only of the values that are used:
one that was replaced, gave way or was unset is never at fault.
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

# The config file is the one this variable names, which must exist, or else
# gemini-imagegen/config.toml under $XDG_CONFIG_HOME (~/.config if unset).
CONFIG_VARIABLE = "GEMINI_IMAGEGEN_CONFIG"
_CONFIG_FILE = Path("gemini-imagegen", "config.toml")
# Options are named below by the field they set: for an option of the
# request, the field of ImageRequest.
# The ones --sweep can vary.
SWEPT = ("model", "aspect_ratio", "output_format", "image_size", "thinking_level", "temperature")
# The ones the config file can set: those, and three that make sense as a
# standing choice.
STANDING = (*SWEPT, "number", "output_dir", "sidecar")
# The ones --unset can clear: whatever the config file or a record can set,
# but the prompt.
UNSETTABLE = (*STANDING, *(name for name in ImageOptions.__annotations__ if name not in STANDING))
_REQUEST_FIELDS = frozenset({"prompt", *ImageOptions.__annotations__})


@dataclass(frozen=True)
class Option:
    """An option of the command line that has a value to set.

    Attributes:
        field: The field it sets.
        names: Its long names without their dashes, the one to show first.
        parse: Turns its value from text, as the parser does; None if the
            value is the text.
    """

    field: str
    names: tuple[str, ...]
    parse: Callable[[str], object] | None = None


@dataclass(frozen=True)
class Layer:
    """Values for some of the options, by field, and where they came from.

    origin is said in an error about one of the values; it is empty for
    values the user gave explicitly, who knows where those came from.
    unrecorded_options names the fields the layer's source is silent about
    without that meaning they were left alone (see the same field of
    Record): a value a lower layer gives one of them is used, and the user
    is told.
    """

    values: Mapping[str, object]
    origin: str = ""
    unrecorded_options: tuple[str, ...] = ()


@dataclass(frozen=True)
class _Chosen:
    """The value an option ends up with, and the layer that gave it."""

    value: object
    rank: int
    origin: str


@dataclass(frozen=True)
class Run:
    """One request of the command, and what its files are to be called."""

    request: ImageRequest
    name: str | None  # None leaves the name to generate()
    swept: Mapping[str, str]  # the values --sweep gave it, by option name; empty without a sweep

    @property
    def sweep(self) -> str:
        """The values --sweep gave it, as they are shown: 'model=pro, aspect=16:9'."""
        return _sweep_text(self.swept)


@dataclass(frozen=True)
class Plan:
    """What the command is to do.

    Attributes:
        runs: Its requests, in order.
        output_dir: Where their files go.
        sidecar: Whether each image gets one.
        notices: What the user should be told before anything is sent.
    """

    runs: tuple[Run, ...]
    output_dir: Path
    sidecar: bool
    notices: tuple[str, ...] = ()


def names_of(options: Iterable[Option], fields: Iterable[str]) -> dict[str, Option]:
    """The options that set one of fields, under each of their names, in the order of fields."""
    by_field = {option.field: option for option in options}
    return {
        name: by_field[field]
        for field in fields
        if field in by_field
        for name in by_field[field].names
    }


def load_plan(given: Mapping[str, object], options: Sequence[Option]) -> Plan:
    """Read the config file and the record a command names, then build_plan().

    given holds what the command line gave, by field, and the prompt if
    there is one; options are the parser's options that have a value to set.
    Raises RequestError for a config file or a record that cannot be used,
    and what build_plan() raises.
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
    """Resolve and check every run before any is sent.

    What the config file and the record hold is given; neither is read here.

    given holds the explicit values, which win over the inherited layers,
    lowest first. sweep_name names a sweep's files when given has no name.
    Raises RequestError for a sweep or a request that cannot be used; the
    message says which inherited layer a value at fault came from.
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

    # No sweep varies where the files go or whether they get a sidecar.
    unswept = _resolved([*layers, Layer(explicit)])
    output_dir, sidecar = _output_dir(unswept, shown), _sidecar(unswept, shown)

    runs: list[Run] = []
    notices: list[str] = []
    seen: set[ImageRequest] = set()
    # With no sweep there is one combination, of nothing, and so one run.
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
        # Once each, however many runs of a sweep it is true of.
        (*_file_notices(unswept), *dict.fromkeys(notices)),
    )


def _resolved(layers: Sequence[Layer]) -> dict[str, _Chosen]:
    """Each option's value, from the highest layer that names it; layers are lowest first.

    Then, of two values that clash, the one from the lower layer is dropped.
    Values from one layer are left as they are, clash or not.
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
    """(the option that stays, the one that gives way) for each clash among values.

    These are the pairs ImageRequest refuses where giving way is what the
    user means: an aspect ratio and a size in pixels both say the shape, so
    the later word wins; an upscale has no use for an aspect ratio or a
    number; and a transparent image cannot be saved in a format without alpha.
    Everything else ImageRequest refuses stays an error.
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
    """The request the chosen values make.

    where is added to the message of the RequestError it raises, and so is
    the origin of each value the error is about that the user did not give.
    """
    # The values come from the command line and from files, so their types
    # are for ImageRequest to check, which it does.
    options: dict[str, Any] = {
        name: choice.value for name, choice in chosen.items() if name in _REQUEST_FIELDS
    }
    try:
        return ImageRequest(**options)
    except RequestError as e:
        raise RequestError(f"{e}{where}{_origins(e.options, chosen, shown)}", e.options) from e


def _output_dir(chosen: Mapping[str, _Chosen], shown: Mapping[str, str]) -> Path:
    """The directory chosen. Raises RequestError if the value is not one."""
    value = chosen["output_dir"].value
    if isinstance(value, Path):
        return value
    # Text is from a file, where no shell has been at it.
    problem = f"it must be a path, not {type(value).__name__}"
    if isinstance(value, str) and "\0" in value:
        # Looking up a ~user with one in the name would fail as a bug does.
        problem = "its name cannot hold a null character"
    elif isinstance(value, str):
        try:
            return Path(value).expanduser()
        except RuntimeError as e:  # a ~user that is nobody
            problem = str(e)
    origins = _origins(("output_dir",), chosen, shown)
    raise RequestError(f"Cannot use the output directory: {problem}{origins}", ("output_dir",))


def _sidecar(chosen: Mapping[str, _Chosen], shown: Mapping[str, str]) -> bool:
    """Whether a sidecar was chosen. Raises RequestError if the value does not say."""
    value = chosen["sidecar"].value
    if not isinstance(value, bool):
        origins = _origins(("sidecar",), chosen, shown)
        raise RequestError(f"sidecar must be true or false, not {value!r}{origins}", ("sidecar",))
    return value


def _origins(names: Iterable[str], chosen: Mapping[str, _Chosen], shown: Mapping[str, str]) -> str:
    """A line for each of the options named whose value the user did not give: where it is from."""
    return "".join(
        f"\n  {shown.get(name, name)} comes from {chosen[name].origin}"
        for name in names
        if name in chosen and chosen[name].origin
    )


def _file_notices(chosen: Mapping[str, _Chosen]) -> tuple[str, ...]:
    """A notice for the files a record names, which are read and sent without being given."""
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
    """A notice for each value used where a record could not say what the request had.

    The request made again is then not known to be the one recorded: the
    value may be one it never had. chosen is what one run resolved to, so
    a value the user gave, a sweep's included, and one that gave way to
    another get no notice.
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
    """The field of each option --unset named. Raises RequestError for another."""
    fields = set()
    for name in cast("Iterable[str]", given.get("unset", ())):
        if name.strip() not in unsettable:
            raise RequestError(f"--unset takes one of: {listed(unsettable)}; '{name}' is not one")
        fields.add(unsettable[name.strip()].field)
    return fields


def listed(named: Mapping[str, Option]) -> str:
    """The options in named, each by the first of its names."""
    return ", ".join(dict.fromkeys(option.names[0] for option in named.values()))


def _config_file() -> Path | None:
    """The config file to read, if there is one. Raises RequestError if a named one is missing."""
    named = os.environ.get(CONFIG_VARIABLE)
    try:
        if named:
            path = Path(named).expanduser()
            if not path.is_file():
                raise RequestError(f"The config file {CONFIG_VARIABLE} names is not there: {path}")
            return path
        path = Path(os.environ.get("XDG_CONFIG_HOME") or "~/.config").expanduser() / _CONFIG_FILE
    except RuntimeError as e:  # a ~user that is nobody
        raise RequestError(f"Cannot find the config file: {e}") from e
    return path if path.is_file() else None


def _config(standing: Mapping[str, Option]) -> Layer:
    """The config file's settings, by field.

    Whether a value suits its option is asked in build_plan(), once it is
    known to be used. Raises RequestError for a file that cannot be
    read, or that sets something twice or something it cannot set.
    """
    path = _config_file()
    if path is None:
        return Layer({})
    try:
        written = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:  # ValueError: not UTF-8, or not TOML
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
    """The prompt and options recorded with the image --like names, lowest layer first.

    An image that was one of several an upscale enlarged is asked for
    again from its own input alone, where the record says which that was:
    it is that image which was chosen, and not the others of its batch.
    That is a layer of its own, since it is said differently.

    Raises RequestError if nothing was recorded, or if the record says the
    request had files that it does not name and that are neither given nor
    in unset.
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
    """The values that each --sweep OPTION=VALUE,VALUE gave, by option name, in the order given.

    Raises RequestError for a sweep that is not written that way, or of an
    option that is given too.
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
    """text as the value the parser would have stored for option."""
    if option.parse is None:
        return text
    try:
        return option.parse(text)
    except ValueError as e:
        raise RequestError(f"--sweep: '{text}' is not a value --{option.names[0]} takes") from e


def _sweep_text(swept: Mapping[str, str]) -> str:
    return ", ".join(f"{name}={value}" for name, value in swept.items())


def _filename_part(value: str) -> str:
    """A swept value as it goes into a file name: '16:9' as '16-9'."""
    return re.sub(r"[^A-Za-z0-9.]+", "-", value).strip("-")

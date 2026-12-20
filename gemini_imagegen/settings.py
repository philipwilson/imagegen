"""Where the command line's options get their values, and the requests they make.

An option's value is the one given on the command line, else the one recorded
with the image named by --like, else the config file's, else the default.
--unset keeps the record and the config file from setting an option, and
--sweep makes a request for each of the values it lists.

The options are told here by the parser's own actions, so a name the parser
takes is a name the config file, --sweep and --unset take.
"""

import argparse
import itertools
import os
import re
import tomllib
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from .core import DEFAULT_OUTPUT_DIR, check_name
from .errors import RequestError
from .output import timed_name
from .records import read_record
from .request import ImageOptions, ImageRequest, giving_way

__all__ = [
    "CONFIG_VARIABLE",
    "STANDING",
    "SWEPT",
    "UNSETTABLE",
    "Plan",
    "Run",
    "listed",
    "long_names",
    "planned",
]

# The config file is the one this variable names, which must exist, or else
# gemini-imagegen/config.toml under $XDG_CONFIG_HOME (~/.config if unset).
CONFIG_VARIABLE = "GEMINI_IMAGEGEN_CONFIG"
_CONFIG_FILE = Path("gemini-imagegen", "config.toml")
# Options are named below by where the parser stores them, which for an
# option of the request is the field of ImageRequest.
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
class Run:
    """One request of the command, and what its files are to be called."""

    request: ImageRequest
    name: str | None  # None leaves the name to generate()
    swept: Mapping[str, str]  # the values --sweep gave it, by option; empty without a sweep

    @property
    def sweep(self) -> str:
        """The values --sweep gave it, as they are shown: 'model=pro, aspect=16:9'."""
        return _shown(self.swept)


@dataclass(frozen=True)
class Plan:
    """What the command is to do: its requests, in order, and where their files go."""

    runs: tuple[Run, ...]
    output_dir: Path
    sidecar: bool


def _shown(swept: Mapping[str, str]) -> str:
    return ", ".join(f"{option}={value}" for option, value in swept.items())


def long_names(
    options: Iterable[argparse.Action], stored: Collection[str]
) -> dict[str, argparse.Action]:
    """Each of options that stores into one of stored, under every long name it has, dashes off.

    A flag's --no- form is not a name of its own.
    """
    return {
        name.removeprefix("--"): option
        for option in options
        if option.dest in stored
        for name in option.option_strings
        if name.startswith("--") and not name.startswith("--no-")
    }


def planned(given: Mapping[str, object], options: Sequence[argparse.Action]) -> Plan:
    """The plan for a command line that gave given, parsed with options.

    given holds what the command line gave, under the names the parser
    stores it by, and the prompt if there is one; options are the parser's
    actions for the options that have a value to set.

    Every request is built here, so that none is sent if one cannot be.
    Raises RequestError for a config file, record, sweep or request that
    cannot be used, saying which of the config file and the record a value at
    fault came from.
    """
    unset = _unset(given, long_names(options, UNSETTABLE))
    values: dict[str, object] = {"output_dir": Path(DEFAULT_OUTPUT_DIR), "sidecar": False}
    sources: dict[str, str] = {}
    for found, source in (_config(long_names(options, STANDING)), _recorded(given)):
        layer = {name: value for name, value in found.items() if name not in unset}
        values = _over(values, layer)
        sources = {name: sources[name] for name in sources if name in values}
        sources |= dict.fromkeys(layer, source)
    values = _over(values, given)
    sources = {name: sources[name] for name in sources if name in values and name not in given}

    name = given.get("name")
    if name is not None:
        check_name(name)
    builder = _Builder(sources, {option.dest: option.option_strings[0] for option in options})
    asked = {name: value for name, value in values.items() if name in _REQUEST_FIELDS}
    runs = _runs(asked, cast("str | None", name), given, long_names(options, SWEPT), builder)
    return Plan(tuple(runs), cast("Path", values["output_dir"]), bool(values["sidecar"]))


def _over(lower: Mapping[str, object], upper: Mapping[str, object]) -> dict[str, object]:
    """upper's values over lower's, less those of lower's that upper leaves no room for."""
    return {**giving_way(lower, upper), **upper}


def _unset(given: Mapping[str, object], unsettable: Mapping[str, argparse.Action]) -> set[str]:
    """Where the parser stores each option --unset named. Raises RequestError for another."""
    stored = set()
    for option in cast("Iterable[str]", given.get("unset", ())):
        name = option.strip()
        if name not in unsettable:
            raise RequestError(f"--unset takes one of: {listed(unsettable)}; '{option}' is not one")
        stored.add(unsettable[name].dest)
    return stored


def listed(named: Mapping[str, argparse.Action]) -> str:
    """The options in named, each by the first of its names."""
    first: dict[str, str] = {}
    for name, option in named.items():
        first.setdefault(option.dest, name)
    return ", ".join(first.values())


def _config_file() -> Path | None:
    """The config file to read, if there is one. Raises RequestError if a named one is missing."""
    named = os.environ.get(CONFIG_VARIABLE)
    if named:
        path = Path(named).expanduser()
        if not path.is_file():
            raise RequestError(f"The config file {CONFIG_VARIABLE} names is not there: {path}")
        return path
    home = Path(os.environ.get("XDG_CONFIG_HOME") or "~/.config").expanduser()
    path = home / _CONFIG_FILE
    return path if path.is_file() else None


def _config(standing: Mapping[str, argparse.Action]) -> tuple[dict[str, object], str]:
    """The config file's settings, each under the name the parser stores it by, and the file.

    Whether a value suits its option is for ImageRequest to say, as it is of
    one from the command line. Raises RequestError for a file that cannot be
    read, or that sets something twice or something it cannot set.
    """
    path = _config_file()
    if path is None:
        return {}, ""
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
        if option.dest in config:
            raise RequestError(
                f"The config file {path} sets {option.option_strings[0]} twice, "
                f"the second time as '{key}'"
            )
        config[option.dest] = value
    output_dir = config.get("output_dir")
    if output_dir is not None:
        if not isinstance(output_dir, str):
            raise RequestError(f"output-dir must be a path, in the config file {path}")
        # No shell has been at it.
        config["output_dir"] = Path(output_dir).expanduser()
    if not isinstance(config.get("sidecar", False), bool):
        raise RequestError(f"sidecar must be true or false, in the config file {path}")
    return config, f"the config file {path}"


def _recorded(given: Mapping[str, object]) -> tuple[dict[str, object], str]:
    """The prompt and options recorded with the image --like names, and where they were.

    Raises RequestError if nothing was recorded, or if what was cannot make
    the request again.
    """
    image = given.get("like")
    if not isinstance(image, Path):
        return {}, ""
    record = read_record(image)
    if not record.entries:
        raise RequestError(
            f"No recorded options found for {image}: a sidecar (--sidecar) or a PNG "
            "saved with --format png holds them"
        )
    # A PNG's text says that there was a mask, and not which file.
    if "mask_edit" in record.entries and "mask" not in given:
        raise RequestError(
            f"{image} was a mask edit, and its record does not name the files: "
            "give them again with --input and --mask"
        )
    return dict(record.options), f"the record of {image}"


class _Builder:
    """Builds the requests, and says where a value that one is refused for came from."""

    def __init__(self, sources: Mapping[str, str], names: Mapping[str, str]) -> None:
        self._sources = sources  # by option, for each that the command line did not give
        self._names = names  # each option as the command line names it

    def request(
        self, options: Mapping[str, Any], varied: Collection[str] = (), where: str = ""
    ) -> ImageRequest:
        """The request with these options, of which a sweep gave those in varied.

        The values come from the command line and from files, so their types
        are for ImageRequest to check, which it does. where is added to the
        message of the RequestError it raises.
        """
        try:
            return ImageRequest(**options)
        except RequestError as e:
            notes = [
                f"\n  {self._names.get(name, name)} comes from {source}"
                for name, source in self._sources.items()
                if name in options and name not in varied and _can_be_built(options, without=name)
            ]
            raise RequestError(f"{e}{where}{''.join(notes)}") from e


def _can_be_built(options: Mapping[str, Any], without: str) -> bool:
    try:
        ImageRequest(**{name: value for name, value in options.items() if name != without})
    except RequestError:
        return False
    return True


def _combinations(
    sweeps: Iterable[str], swept: Mapping[str, argparse.Action], given: Mapping[str, object]
) -> list[dict[str, str]]:
    """Each combination of the values that --sweep OPTION=VALUE,VALUE gave, by option.

    One empty combination if there was no sweep. Raises RequestError for a
    sweep that is not written that way, or of an option that is given too.
    """
    values: dict[str, list[str]] = {}
    for sweep in sweeps:
        option, _, after = sweep.partition("=")
        option = option.strip()
        chosen = [value.strip() for value in after.split(",")]
        if option not in swept or not all(chosen):
            raise RequestError(
                f"--sweep takes OPTION=VALUE,VALUE, not '{sweep}'. "
                f"OPTION is one of: {listed(swept)}"
            )
        stored = swept[option].dest
        if any(swept[other].dest == stored for other in values):
            raise RequestError(f"--sweep was given '{option}' twice")
        if stored in given:
            raise RequestError(
                f"{swept[option].option_strings[0]} is given and swept: which value is meant?"
            )
        values[option] = chosen
    return [
        dict(zip(values, combination, strict=True))
        for combination in itertools.product(*values.values())
    ]


def _value(option: argparse.Action, text: str) -> object:
    """text as the value the parser would have stored for option."""
    if not callable(option.type):
        return text
    try:
        return option.type(text)
    except ValueError as e:
        raise RequestError(
            f"--sweep: '{text}' is not a value {option.option_strings[0]} takes"
        ) from e


def _runs(
    asked: Mapping[str, object],
    name: str | None,
    given: Mapping[str, object],
    swept: Mapping[str, argparse.Action],
    builder: _Builder,
) -> list[Run]:
    """The requests the command makes: one, or one for each combination of a sweep."""
    combinations = _combinations(cast("Iterable[str]", given.get("sweep", ())), swept, given)
    if combinations == [{}]:
        return [Run(builder.request(asked), name, {})]
    # One name for the whole sweep, with each run's values after it.
    base = timed_name() if name is None else name
    runs: list[Run] = []
    for combination in combinations:
        varied = {
            swept[option].dest: _value(swept[option], text) for option, text in combination.items()
        }
        run = Run(
            builder.request(
                _over(asked, varied),
                varied,
                f" (in the sweep: {_shown(combination)})",
            ),
            f"{base}_{'_'.join(_in_a_name(text) for text in combination.values())}",
            combination,
        )
        if any(run.request == other.request for other in runs):
            raise RequestError(f"--sweep asks for the same request twice: {run.sweep}")
        runs.append(run)
    return runs


def _in_a_name(value: str) -> str:
    """A swept value as it goes into a file name: '16:9' as '16-9'."""
    return re.sub(r"[^A-Za-z0-9.]+", "-", value).strip("-")

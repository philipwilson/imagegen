"""Claims the names of files in the output directory, so that no two runs share one."""

import logging
import unicodedata
from collections.abc import Collection, Sequence
from contextlib import ExitStack, suppress
from itertools import chain, count
from pathlib import Path

from ._signals import signals_held

__all__ = ["Reservation", "reserve"]

log = logging.getLogger(__name__)


class Reservation:
    """An exclusive claim on a name in a directory.

    The claim is an empty file, .<name>.claimed. A run that is killed outright leaves it
    behind, so later runs of that name get a suffix.

    Attributes:
        directory: The output directory as an absolute path, so that changing the
            working directory does not move the files.
        display_directory: The output directory as given, for reported paths.
        name: The start of every file name, before '_'. This is the requested
            name, with -2, -3 and so on added if it was taken.
    """

    def __init__(self, directory: Path, display_directory: Path, name: str) -> None:
        self.directory = directory
        self.display_directory = display_directory
        self.name = name
        # Normalise the file's name, so that 'Sun' and 'sun' cannot both be claimed on a
        # disk that tells them apart.
        self._file = directory / f".{_normalised(name)}.claimed"

    def claim(self) -> None:
        """Claim the name. Raises FileExistsError if it is claimed already.

        The file is created exclusively, so only one of two simultaneous runs can get a
        name. Raises OSError if it cannot be created.
        """
        self._file.open("x").close()

    def release(self) -> None:
        """Give up the claim, which must be held."""
        # Only warn if the file cannot be removed. It costs later runs a suffix, which
        # is no reason to lose this run's result.
        with signals_held():
            try:
                self._file.unlink(missing_ok=True)
            except OSError as e:
                log.warning("Could not remove %s: %s.", self._file, e.strerror or e)


def reserve(
    stack: ExitStack, directory: Path, wanted: Sequence[tuple[str, str]]
) -> list[Reservation]:
    """Claim names in directory until stack unwinds. The directory is created if necessary.

    Each of wanted is a name, and the longest end that a file name will add to it, such
    as '_12.json'. A name is taken if there are files called <name>_*, or if it is
    claimed. It is then claimed with -2, -3 and so on added.

    Raises OSError if the directory cannot be created or written to, or does not accept
    a file name that long.
    """
    anchored = directory.absolute()
    anchored.mkdir(parents=True, exist_ok=True)
    taken: set[str] = set()
    held: dict[int, Reservation] = {}
    while len(held) < len(wanted):
        claimed = {
            index: _claim(stack, anchored, directory, name, taken)
            for index, (name, _) in enumerate(wanted)
            if index not in held
        }
        # List the directory after claiming, so that a run that has finished since is seen.
        # A claim on a name that turns out to be taken is kept too, which does no harm.
        taken = _starts_of_files_in(anchored)
        for index, reservation in claimed.items():
            if _start_of_files(reservation.name) not in taken:
                held[index] = reservation
    for index, (_, longest_end) in enumerate(wanted):
        _check_room_for(anchored, f"{held[index].name}{longest_end}")
    return [held[index] for index in range(len(wanted))]


def _claim(
    stack: ExitStack, directory: Path, display_directory: Path, name: str, taken: Collection[str]
) -> Reservation:
    """Claim name, or the first of name-2, name-3 and so on that is neither taken nor claimed."""
    for candidate in chain([name], (f"{name}-{number}" for number in count(2))):
        if _start_of_files(candidate) in taken:
            continue
        reservation = Reservation(directory, display_directory, candidate)
        # Held so that there is never a claim that the stack will not release.
        with suppress(FileExistsError), signals_held():
            reservation.claim()
            stack.callback(reservation.release)
            return reservation
    raise AssertionError("there is always another number")  # pragma: no cover


def _start_of_files(name: str) -> str:
    """Return the start of the names of a run's files, as _starts_of_files_in() does."""
    return _normalised(f"{name}_")


def _starts_of_files_in(directory: Path) -> set[str]:
    """Return every beginning of a file name in directory that ends in '_', normalised.

    They include the start of the files of each run that has any there.
    """
    starts = set()
    for file in directory.iterdir():
        name = _normalised(file.name)
        end = name.find("_")
        while end != -1:
            starts.add(name[: end + 1])
            end = name.find("_", end + 1)
    return starts


def _normalised(name: str) -> str:
    """Return name as a disk that ignores case and Unicode composition compares it.

    'Sun' and 'sun' give the same result, and so does 'Café' whether its é is one
    code point or two. On such a disk, Sun_1.json would also be the sidecar of
    sun_1.png. On another, the worst case is an unnecessary suffix.
    """
    decomposed = unicodedata.normalize("NFD", name).casefold()
    # Normalise again, because case folding can produce letters that decompose.
    return unicodedata.normalize("NFD", decomposed)


def _check_room_for(directory: Path, file_name: str) -> None:
    """Raise OSError unless directory accepts a file name as long as file_name.

    The limit depends on the disk, and can be in bytes or characters. So this
    creates a hidden file with a name of the same length, and removes it.
    """
    probe = directory / f".{file_name[:-1]}"
    with signals_held():
        try:
            probe.open("x").close()
        except FileExistsError:
            return  # left by a killed run, so the name fits
        probe.unlink()

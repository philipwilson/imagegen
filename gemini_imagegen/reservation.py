"""Claims a run's name in its output directory, so that no two runs share one."""

import logging
import unicodedata
from contextlib import ExitStack
from pathlib import Path

from ._signals import signals_held

__all__ = ["Reservation", "reserve"]

log = logging.getLogger(__name__)


class Reservation:
    """A run's exclusive claim on a name in a directory.

    The claim is an empty file, .<name>.claimed. A run that is killed outright leaves it
    behind, so later runs of that name get a suffix.

    Attributes:
        directory: The output directory as an absolute path, so that changing the
            working directory does not move the run's files.
        display_directory: The output directory as given, for reported paths.
        name: The start of every file name, before '_'. This is the requested
            name, with -2, -3 and so on added if it was taken.
        active: Whether the claim is held.
    """

    def __init__(self, directory: Path, display_directory: Path, name: str) -> None:
        self.directory = directory
        self.display_directory = display_directory
        self.name = name
        self.active = False
        # Normalise the file's name, so that 'Sun' and 'sun' cannot both be claimed on a
        # disk that tells them apart.
        self._file = directory / f".{normalised_name(name)}.claimed"

    def claim(self) -> None:
        """Claim the name. Raises FileExistsError if it is claimed already.

        The file is created exclusively, so only one of two simultaneous runs can get a
        name. Raises OSError if it cannot be created.
        """
        self._file.open("x").close()
        self.active = True

    def release(self) -> None:
        """Give up the claim. Does nothing if it is not held."""
        with signals_held():
            if not self.active:
                return
            self.active = False
            # Only warn if the file cannot be removed. It costs later runs a suffix, which
            # is no reason to lose this run's result.
            try:
                self._file.unlink(missing_ok=True)
            except OSError as e:
                log.warning("Could not remove %s: %s.", self._file, e.strerror or e)

    def check_active(self) -> None:
        """Raise RuntimeError if the claim is released, since another run may have the name."""
        if not self.active:
            raise RuntimeError("This run's name has been given up; nothing was written")


def reserve(
    stack: ExitStack, directory: Path, name: str, longest_expected_suffix: str = "_1"
) -> Reservation:
    """Claim name in directory until stack unwinds, adding -2, -3 and so on if it is taken.

    A name is taken if there are files called <name>_*, or if another run has
    claimed it.

    directory is created if necessary. longest_expected_suffix is the end of the
    longest file name that the run expects to write, such as '_12.json'. It is used
    to check that the disk accepts such a long name.

    Raises OSError if the directory cannot be created or written to, or if the
    name is too long.
    """
    anchored = directory.absolute()
    anchored.mkdir(parents=True, exist_ok=True)
    # The names that already have files. It is only filled in once a name turns out to
    # be taken, and saves listing the directory again for each name that follows. The
    # listing made while holding a claim still decides.
    occupied: set[str] | None = None
    attempt = 1
    while True:
        run = name if attempt == 1 else f"{name}-{attempt}"
        attempt += 1
        # Compare names as a case-insensitive disk does, where Sun_1.json would also be
        # the sidecar of sun_1.png. On other disks, the worst case is an unnecessary
        # suffix.
        prefix = normalised_name(f"{run}_")
        if occupied is not None and prefix in occupied:
            continue
        reservation = Reservation(anchored, directory, run)
        try:
            # Held so that there is never a claim that the stack will not release.
            with signals_held():
                reservation.claim()
                stack.callback(reservation.release)
        except FileExistsError:
            continue
        if not any(normalised_name(file.name).startswith(prefix) for file in anchored.iterdir()):
            _check_room_for(anchored, f"{run}{longest_expected_suffix}")
            return reservation
        reservation.release()
        occupied = occupied or _names_with_files(anchored)


def normalised_name(name: str) -> str:
    """Return name as a disk that ignores case and Unicode composition compares it.

    'Sun' and 'sun' give the same result, and so does 'Café' whether its é is one
    code point or two. Use it only for comparison: files keep their spelling.
    """
    decomposed = unicodedata.normalize("NFD", name).casefold()
    # Normalise again, because case folding can produce letters that decompose.
    return unicodedata.normalize("NFD", decomposed)


def _names_with_files(directory: Path) -> set[str]:
    """Return every prefix of a file name in directory that ends in '_', normalised.

    The prefixes include '<name>_' for each run that has files there.
    """
    beginnings = set()
    for file in directory.iterdir():
        compared = normalised_name(file.name)
        end = compared.find("_")
        while end != -1:
            beginnings.add(compared[: end + 1])
            end = compared.find("_", end + 1)
    return beginnings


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

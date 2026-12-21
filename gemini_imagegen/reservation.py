"""A run's name in its output directory: claimed before anything is sent, given up after."""

import logging
import unicodedata
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path

__all__ = ["Reservation", "reserved"]

log = logging.getLogger(__name__)


class Reservation:
    """A name that is one run's alone, in a directory that is known to be there.

    Attributes:
        directory: Where the run's files go, as an absolute path: settled
            when the name was claimed, so a change of working directory
            since does not move them.
        display_directory: The same directory as it was given, for the paths reported.
        name: What every file of the run starts with, before '_'. The name
            asked for, or with -2, -3 and so on if that was taken.
        active: Whether the name is still the run's. False after the block
            of the reserved() that made this.
    """

    def __init__(self, directory: Path, display_directory: Path, name: str) -> None:
        self.directory = directory
        self.display_directory = display_directory
        self.name = name
        self.active = True

    def check_active(self) -> None:
        """Raise RuntimeError once the name is given up: by then it may be another run's."""
        if not self.active:
            raise RuntimeError("This run's name has been given up; nothing was written")


@contextmanager
def reserved(
    directory: Path, name: str, longest_expected_suffix: str = "_1"
) -> Iterator[Reservation]:
    """name claimed in directory for the block, or name-2, name-3 and so on if it is taken.

    A run's files are <name>_<number>.<extension>. A name is taken by files
    already there under it, left by a run that has finished, or by a run in
    progress, which holds it with an empty file, .<name>.claimed. That file
    is removed after the block; a run that is killed leaves it behind,
    which costs later runs of that name a suffix and nothing else. From the
    claim on, every file the run writes has the one name, so an image, its
    preview and its sidecar belong together, and no run writes over
    another's.

    directory is created if it is not there. longest_expected_suffix is how the longest
    file name the run expects to write ends, after the name ('_12.json'):
    the directory is asked whether it takes a name that long.

    Raises OSError if the directory cannot be made or written to, or has no
    room for that name.
    """
    anchored = directory.absolute()
    anchored.mkdir(parents=True, exist_ok=True)
    claimed, claim = _claim_name(anchored, name, longest_expected_suffix)
    # From the moment there is a claim: whatever stops this, building the
    # reservation included, the claim goes.
    try:
        reservation = Reservation(anchored, directory, claimed)
        try:
            yield reservation
        finally:
            reservation.active = False
    finally:
        # A claim that cannot be removed is warned about and left: it costs a
        # later run a suffix, which is no reason to lose what this run came to.
        try:
            claim.unlink(missing_ok=True)
        except OSError as e:
            log.warning("Could not remove %s: %s.", claim, e.strerror or e)


def normalised_name(name: str) -> str:
    """name as a disk that ignores case and Unicode composition compares it.

    'Sun' and 'sun' come out the same, and so do the two ways of writing
    'Café', with one code point for the é or with two. The files themselves
    keep the spelling they were given.
    """
    decomposed = unicodedata.normalize("NFD", name).casefold()
    # Again: folding the case of some letters gives ones that decompose.
    return unicodedata.normalize("NFD", decomposed)


def _claim_name(directory: Path, name: str, longest_expected_suffix: str) -> tuple[str, Path]:
    """The first of name, name-2, name-3... that is free, and the file that claims it.

    The claim is created exclusively, so of two runs that want a name at
    the same moment only one gets it.
    """
    # Once one name has turned out to have files, the others that do are
    # passed over without being claimed and looked for one at a time, which
    # took a listing of the directory for each. A name that is free the first
    # time costs no such listing, and the one made under a claim still decides.
    occupied: set[str] | None = None
    attempt = 1
    while True:
        run = name if attempt == 1 else f"{name}-{attempt}"
        attempt += 1
        # On a volume that takes two spellings for one name, Sun_1.json is the
        # sidecar of sun_1.png too. Where it does not, this costs a suffix
        # that was not needed, and nothing else.
        prefix = normalised_name(f"{run}_")
        if occupied is not None and prefix in occupied:
            continue
        # Under the name as a disk may compare it, so that Sun and sun cannot
        # both be claimed where the disk tells them apart.
        claim = directory / f".{normalised_name(run)}.claimed"
        try:
            claim.open("x").close()
        except FileExistsError:
            continue
        try:
            in_use = any(
                normalised_name(file.name).startswith(prefix) for file in directory.iterdir()
            )
            if not in_use:
                _check_room_for(directory, f"{run}{longest_expected_suffix}")
        except BaseException:  # an interrupt too; it is raised again
            # Nothing holds the claim yet, so nothing else would give it up.
            with suppress(OSError):
                claim.unlink(missing_ok=True)
            raise
        if not in_use:
            return run, claim
        claim.unlink()
        occupied = occupied or _names_with_files(directory)


def _names_with_files(directory: Path) -> set[str]:
    """Every beginning of a file name in directory that ends in '_', as compared.

    A run's files are <name>_<number>.<extension>, so the name of each run
    with files there is among them, with its underscore.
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
    """Raise OSError unless directory takes a file name as long as file_name.

    How long a name may be, and whether in bytes or in characters, is the
    disk's to say, so it is asked: with a hidden file whose name is
    file_name's, a dot in place of its last character.
    """
    probe = directory / f".{file_name[:-1]}"
    try:
        probe.open("x").close()
    except FileExistsError:
        return  # left by a run that was killed; it fits
    probe.unlink()

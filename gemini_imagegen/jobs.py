"""The terms in which execute() is asked for work and reports it."""

from dataclasses import dataclass

from .errors import RequestError
from .naming import check_name
from .request import Request, UpscaleRequest
from .result import GenerationResult, RequestOutcome

__all__ = ["Job", "Observer", "Report"]


@dataclass(frozen=True)
class Job:
    """A request, how many times to send it, and the name for its files.

    Raises RequestError if number or name is unusable.

    Attributes:
        name: The start of the file names. None stands for the current time.
    """

    request: Request
    number: int = 1
    name: str | None = None

    def __post_init__(self) -> None:
        # bool is a subclass of int.
        if not isinstance(self.number, int) or isinstance(self.number, bool):
            raise RequestError("number must be a whole number", ("number",))
        if self.number < 1:
            raise RequestError("number must be at least 1", ("number",))
        check_name(self.name)

    @property
    def expected_images(self) -> int:
        """How many images the job should yield: one for each request, or upscaled input."""
        upscales = isinstance(self.request, UpscaleRequest)
        return self.number * (len(self.request.inputs) if upscales else 1)

    def place(self, number: int) -> str:
        """Return ' 2/3' for the second of three requests, and nothing for an only one."""
        return f" {number}/{self.number}" if self.number > 1 else ""


class Observer:
    """Is told what execute() does. Override the methods of interest.

    job is the job's index, and number counts its requests from 1. An exception that
    a method raises ends the execution.
    """

    def sending(self, job: int, number: int) -> None:
        """A request is about to be sent."""

    def finished(self, job: int, number: int, outcome: RequestOutcome) -> None:
        """A request was answered and its images are saved, or it failed."""


@dataclass(frozen=True)
class Report:
    """How an execution ended.

    Attributes:
        results: One for each job, in order.
        failure: The first error that a request or a file met, if any.
        interrupted: Whether it was cut short by a KeyboardInterrupt.
    """

    results: tuple[GenerationResult, ...]
    failure: Exception | None = None
    interrupted: bool = False

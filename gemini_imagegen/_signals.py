"""Handles the signals that interrupt a run or end the process."""

import signal
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from types import FrameType

__all__ = ["ENDING_SIGNALS", "ending_signals_interrupt", "signals_held"]

# The signals that ask the process to end. Windows has no SIGHUP.
ENDING_SIGNALS = tuple(
    getattr(signal, name) for name in ("SIGTERM", "SIGHUP") if hasattr(signal, name)
)


@contextmanager
def ending_signals_interrupt() -> Iterator[list[int]]:
    """Make a signal that asks the process to end act as Ctrl-C during the block.

    Without this, the process would end at once, leaving its claims on names behind and
    its outcome unreported. Yields a list, to which the signal's number is added. A
    signal that is ignored stays so, because nohup relies on that.
    """
    received: list[int] = []

    def interrupt(number: int, _frame: object) -> None:
        # A closing terminal can send several. Another interrupt would cut short the
        # cleaning up that the first one started.
        if not received:
            received.append(number)
            raise KeyboardInterrupt

    replaced = []
    if _in_main_thread():
        replaced = [
            number for number in ENDING_SIGNALS if signal.getsignal(number) is signal.SIG_DFL
        ]
    try:
        for number in replaced:
            signal.signal(number, interrupt)
        yield received
    finally:
        for number in replaced:
            signal.signal(number, signal.SIG_DFL)


@contextmanager
def signals_held() -> Iterator[None]:
    """Hold back an interrupt until the block ends.

    It is for quick steps that must not be separated, such as writing a file and
    recording it. The handler of a signal that arrives meanwhile is called after them.

    Only signals with a handler in Python are held, because the others cannot raise an
    exception. Nothing is held outside the main thread, where handlers never run.
    """
    if not _in_main_thread():
        yield
        return
    handlers: dict[int, Callable[[int, FrameType | None], object]] = {}
    arrived: list[tuple[int, FrameType | None]] = []
    holding = True

    def hold(number: int, frame: FrameType | None) -> None:
        if holding:
            arrived.append((number, frame))
        else:  # an interrupt kept the handler from being put back
            handlers[number](number, frame)

    for number in (signal.SIGINT, *ENDING_SIGNALS):
        handler = signal.getsignal(number)
        if callable(handler):
            handlers[number] = handler
    try:
        for number in handlers:
            signal.signal(number, hold)
        yield
    finally:
        holding = False
        for number, handler in handlers.items():
            signal.signal(number, handler)
        # Sending the signal again would tell asyncio of it twice, because its event loop
        # hears of a signal without the handler.
        for number, frame in arrived:
            handlers[number](number, frame)


def _in_main_thread() -> bool:
    """Return whether this is the main thread, the only one that may set handlers."""
    return threading.current_thread() is threading.main_thread()

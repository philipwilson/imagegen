"""Tests for holding back interrupts, and for the signals that end the process."""

import asyncio
import signal
import threading

import pytest

from gemini_imagegen._signals import ENDING_SIGNALS, signals_held


@pytest.fixture
def handled():
    """Handle SIGTERM by adding its number to the list that this returns."""
    received = []
    before = signal.signal(signal.SIGTERM, lambda number, _frame: received.append(number))
    yield received
    signal.signal(signal.SIGTERM, before)


def test_a_held_signal_arrives_after_the_block(handled):
    handler = signal.getsignal(signal.SIGTERM)
    with signals_held():
        signal.raise_signal(signal.SIGTERM)
        assert handled == []
    assert handled == [signal.SIGTERM]
    assert signal.getsignal(signal.SIGTERM) is handler


def test_a_held_interrupt_is_raised_after_the_block():
    steps = []

    def interrupted_steps():
        with signals_held():
            signal.raise_signal(signal.SIGINT)
            steps.append("after it")

    with pytest.raises(KeyboardInterrupt):
        interrupted_steps()
    assert steps == ["after it"]
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler


def test_a_held_signal_waits_for_the_outermost_block(handled):
    with signals_held():
        with signals_held():
            signal.raise_signal(signal.SIGTERM)
        assert handled == []
    assert handled == [signal.SIGTERM]


def test_an_event_loop_hears_of_a_held_signal_once():
    received: list[int] = []

    async def hold():
        loop = asyncio.get_running_loop()
        loop.add_signal_handler(signal.SIGTERM, received.append, signal.SIGTERM)
        with signals_held():
            signal.raise_signal(signal.SIGTERM)
        await asyncio.sleep(0.01)
        loop.remove_signal_handler(signal.SIGTERM)

    asyncio.run(hold())
    assert received == [signal.SIGTERM]


def test_a_handler_that_was_not_put_back_still_gets_its_signals(handled, monkeypatch):
    # As when an interrupt arrives between putting back one handler and the next.
    real_signal = signal.signal

    def interrupted(number, handler):
        if number == signal.SIGTERM:
            raise KeyboardInterrupt
        return real_signal(number, handler)

    with pytest.raises(KeyboardInterrupt), signals_held():
        monkeypatch.setattr(signal, "signal", interrupted)
    monkeypatch.undo()
    signal.raise_signal(signal.SIGTERM)
    assert handled == [signal.SIGTERM]


@pytest.mark.parametrize("effect", [signal.SIG_DFL, signal.SIG_IGN])
def test_a_signal_without_a_handler_is_left_alone(effect):
    before = {number: signal.signal(number, effect) for number in ENDING_SIGNALS}
    try:
        with signals_held():
            assert {signal.getsignal(number) for number in ENDING_SIGNALS} == {effect}
    finally:
        for number, handler in before.items():
            signal.signal(number, handler)


def test_nothing_is_held_in_another_thread():
    held = []

    def hold():
        with signals_held():
            held.append(signal.getsignal(signal.SIGINT))

    thread = threading.Thread(target=hold)
    thread.start()
    thread.join()
    assert held == [signal.default_int_handler]

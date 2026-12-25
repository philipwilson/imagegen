"""Tests of what a job accepts."""

from typing import Any

import pytest

from gemini_imagegen import ImageRequest, RequestError
from gemini_imagegen.jobs import Job


@pytest.mark.parametrize(
    ("number", "message"),
    [
        (0, "number must be at least 1"),
        (-1, "number must be at least 1"),
        (1.5, "number must be a whole number"),
        ("2", "number must be a whole number"),
        (True, "number must be a whole number"),
        (None, "number must be a whole number"),
    ],
)
def test_a_number_that_is_no_count_is_a_request_error(number: Any, message: str) -> None:
    with pytest.raises(RequestError, match=message) as raised:
        Job(ImageRequest("a cat"), number)
    assert raised.value.options == ("number",)


@pytest.mark.parametrize(
    "name",
    ["two\nlines", "a\ttab", "bell\a", "next\N{NEXT LINE}line", "a\N{LINE SEPARATOR}b", "a\0b"],
)
def test_a_name_with_a_control_character_is_refused_and_shown_escaped(name):
    with pytest.raises(RequestError, match="cannot hold a") as raised:
        Job(ImageRequest("a cat"), name=name)
    assert str(raised.value).isprintable()


def test_a_job_expects_an_image_of_every_input_it_upscales():
    inputs = ["a.png", "b.png"]
    upscale = ImageRequest(inputs=inputs, upscale=True, image_size="4K")
    assert Job(upscale, number=3).expected_images == 6
    assert Job(ImageRequest("a cat", inputs=inputs), number=3).expected_images == 3


def test_a_request_is_numbered_if_the_job_has_several():
    assert Job(ImageRequest("a cat"), 3).place(2) == " 2/3"
    assert Job(ImageRequest("a cat")).place(1) == ""

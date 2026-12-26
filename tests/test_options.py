"""Tests of the table of options, and of what is derived from it."""

import pytest

from gemini_imagegen import ImageOptions, UpscaleRequest
from gemini_imagegen.arguments import build_parser
from gemini_imagegen.options import (
    IN_CONFIG,
    IN_SWEEP,
    OPTIONS,
    UNSETTABLE,
    conflicts_of,
    flag_of,
    listed,
)
from gemini_imagegen.request import CONFLICTS

FIELDS = {option.field: option for option in OPTIONS}


def test_the_table_has_every_option_of_a_request():
    # The other four are about the command, or say which request to make.
    others = {"number", "upscale", "output_dir", "sidecar"}
    assert FIELDS.keys() == {*ImageOptions.__annotations__, *others}
    assert UpscaleRequest.__annotations__.keys() <= FIELDS.keys()
    assert len(FIELDS) == len(OPTIONS)


def test_the_options_that_can_be_named_elsewhere():
    """The README lists these. A new option belongs in one of the three on purpose."""
    assert listed(IN_SWEEP) == "model, aspect, image-size, thinking, temperature, format"
    assert listed(IN_CONFIG) == (
        "model, aspect, image-size, thinking, temperature, number, format, output-dir, sidecar"
    )
    assert set(IN_SWEEP) < set(IN_CONFIG) < set(UNSETTABLE)


@pytest.mark.parametrize("conflict", CONFLICTS, ids=lambda conflict: "-".join(conflict.options))
def test_the_help_of_both_options_names_a_conflict(conflict):
    one, other = conflict.options
    assert flag_of(other) in conflicts_of(FIELDS[one])
    assert flag_of(one) in conflicts_of(FIELDS[other])


def test_the_help_says_which_values_conflict():
    assert conflicts_of(FIELDS["image_size"]) == "WIDTHxHEIGHT with --aspect, 8K with --svg"
    assert conflicts_of(FIELDS["svg"]) == "--search, --image-size 8K, --mask"
    assert conflicts_of(FIELDS["upscale"]) == "--aspect, --search, --transparent, --svg, --mask"
    assert conflicts_of(FIELDS["model"]) == ""
    text = " ".join(build_parser().format_help().split())
    assert "Not combinable with: --search, --image-size 8K, --mask" in text

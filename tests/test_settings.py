"""Tests of where option values come from, and of the requests that a sweep makes."""

from pathlib import Path
from typing import Any

import pytest

from gemini_imagegen import ImageRequest, RequestError, UpscaleRequest
from gemini_imagegen.jobs import Job
from gemini_imagegen.request import Request
from gemini_imagegen.settings import Layer, Plan, build_plan

CONFIG = "the config file"
RECORD = "the record"


def load_plan(given: dict[str, Any], config: dict[str, Any], recorded: dict[str, Any]) -> Plan:
    given = {"prompt": "A cat", **given}
    return build_plan(given, [Layer(config, CONFIG), Layer(recorded, RECORD)], sweep_name="s")


def request_of(
    given: dict[str, Any],
    config: dict[str, Any] | None = None,
    recorded: dict[str, Any] | None = None,
) -> Request:
    (run,) = load_plan(given, config or {}, recorded or {}).runs
    return run.job.request


def test_with_nothing_given_the_request_is_the_librarys_default():
    made = load_plan({}, {}, {})
    assert [run.job for run in made.runs] == [Job(ImageRequest("A cat"))]
    assert (made.output_dir, made.sidecar, made.notices) == (Path("output"), False, ())


def test_each_layer_is_over_the_ones_before_it():
    config = {"model": "pro", "temperature": 0.2, "number": 2, "sidecar": True}
    recorded = {"prompt": "A dog", "temperature": 0.4, "number": 3}
    made = load_plan({"number": 4}, config, recorded)
    request = ImageRequest("A cat", model="pro", temperature=0.4)
    assert [run.job for run in made.runs] == [Job(request, number=4)]
    assert made.sidecar is True


@pytest.mark.parametrize(
    ("given", "config", "recorded", "expected"),
    [
        # An aspect ratio and a size in pixels both set the shape, so the higher layer wins.
        ({"image_size": "1280x720"}, {"aspect_ratio": "16:9"}, {}, {"image_size": "1280x720"}),
        ({"aspect_ratio": "16:9"}, {}, {"image_size": "1280x720"}, {"aspect_ratio": "16:9"}),
        ({}, {"aspect_ratio": "16:9"}, {"image_size": "1280x720"}, {"image_size": "1280x720"}),
        ({}, {"image_size": "1280x720"}, {"aspect_ratio": "16:9"}, {"aspect_ratio": "16:9"}),
        # A named size can be combined with an aspect ratio.
        (
            {"image_size": "4K"},
            {"aspect_ratio": "16:9"},
            {},
            {"image_size": "4K", "aspect_ratio": "16:9"},
        ),
        # A transparent image needs a format with alpha.
        ({"transparent": True}, {"output_format": "jpeg"}, {}, {"transparent": True}),
        (
            {"transparent": True},
            {"output_format": "webp"},
            {},
            {"transparent": True, "output_format": "webp"},
        ),
        # A value gives way whatever else is wrong with it.
        ({"image_size": "1280x720"}, {"aspect_ratio": 16}, {}, {"image_size": "1280x720"}),
        ({"image_size": "1280x720"}, {"aspect_ratio": 0}, {}, {"image_size": "1280x720"}),
    ],
)
def test_an_inherited_value_gives_way_to_one_it_cannot_be_combined_with(
    given, config, recorded, expected
):
    assert request_of(given, config, recorded) == ImageRequest(**{"prompt": "A cat", **expected})


@pytest.mark.parametrize(
    "given",
    [
        {"image_size": "1280x720", "aspect_ratio": "16:9"},
        {"transparent": True, "output_format": "jpeg"},
    ],
)
def test_two_explicit_values_that_cannot_be_combined_are_an_error(given):
    with pytest.raises(RequestError):
        request_of(given)


@pytest.mark.parametrize(
    ("given", "inherited", "flag"),
    [
        ({"svg": True}, {"image_size": "8K"}, "--image-size"),
        ({"mask": "m.png", "inputs": ["a.png"]}, {"svg": True}, "--svg"),
        ({"output_format": "jpeg"}, {"transparent": True}, "--transparent"),
    ],
)
def test_an_inherited_value_that_does_not_give_way_is_named_in_the_error(given, inherited, flag):
    with pytest.raises(RequestError, match=rf"\n  {flag} comes from the record$"):
        request_of(given, {}, inherited)


UPSCALE = {"upscale": True, "prompt": "", "inputs": ["a.png"], "image_size": "4K"}


def test_an_upscale_drops_an_inherited_aspect_ratio_and_number():
    (run,) = load_plan(UPSCALE, {"aspect_ratio": "16:9", "number": 3, "temperature": 0.5}, {}).runs
    assert run.job == Job(UpscaleRequest(["a.png"], "4K", temperature=0.5))
    # A number that is given is meant.
    (run,) = load_plan({**UPSCALE, "number": 2}, {}, {}).runs
    assert run.job.number == 2


@pytest.mark.parametrize(
    ("option", "message"),
    [
        ({"prompt": "Make it sharper"}, "Upscaling takes no prompt"),
        ({"aspect_ratio": "16:9"}, "--upscale cannot be combined with --aspect"),
        ({"google_search": True}, "--upscale cannot be combined with --search"),
        ({"transparent": True}, "--upscale cannot be combined with --transparent"),
        ({"svg": True}, "--upscale cannot be combined with --svg"),
        ({"mask": Path("m.png")}, "--upscale cannot be combined with --mask"),
    ],
)
def test_an_upscale_takes_no_option_for_a_new_image(option, message):
    with pytest.raises(RequestError, match=message) as raised:
        request_of({**UPSCALE, **option})
    assert raised.value.options == ("upscale", *option)


def test_a_recorded_option_for_a_new_image_is_not_dropped_by_an_upscale():
    # The user may have wanted the record's request, or only its files.
    with pytest.raises(RequestError, match=r"with --svg\n  --svg comes from the record$"):
        request_of(UPSCALE, {}, {"svg": True})


def test_an_error_about_an_upscale_says_where_the_upscale_came_from():
    with pytest.raises(RequestError, match=r"\n  --upscale comes from the record$") as raised:
        request_of({"prompt": "", "model": "pro"}, {}, UPSCALE)
    assert raised.value.options == ("model",)


def test_what_is_swept_is_as_explicit_as_what_is_given():
    # These conflicts are errors, because both values are explicit.
    with pytest.raises(RequestError, match=r"\(in the sweep: image-size=1280x720\)"):
        load_plan({"aspect_ratio": "16:9", "sweep": ["image-size=1280x720,4K"]}, {}, {})
    with pytest.raises(RequestError, match=r"\(in the sweep: aspect=1:1\)"):
        load_plan({"image_size": "1280x720", "sweep": ["aspect=1:1,4:3"]}, {}, {})


def test_a_swept_value_makes_an_inherited_one_give_way_in_its_own_run_only():
    made = load_plan({"sweep": ["image-size=1280x720,4K"]}, {"aspect_ratio": "16:9"}, {})
    assert [run.job.request for run in made.runs] == [
        ImageRequest("A cat", image_size="1280x720"),
        ImageRequest("A cat", image_size="4K", aspect_ratio="16:9"),
    ]


def test_a_sweep_makes_every_combination_and_names_each():
    made = load_plan({"sweep": ["model=pro,nb3", "aspect=16:9,1:1"], "name": "cat"}, {}, {})
    assert [(run.job.name, run.sweep) for run in made.runs] == [
        ("cat_pro_16-9", "model=pro, aspect=16:9"),
        ("cat_pro_1-1", "model=pro, aspect=1:1"),
        ("cat_nb3_16-9", "model=nb3, aspect=16:9"),
        ("cat_nb3_1-1", "model=nb3, aspect=1:1"),
    ]
    assert load_plan({"sweep": ["temperature=0.5,1"]}, {}, {}).runs[0].job.name == "s_0.5"


def test_a_sweep_that_asks_twice_for_one_request_is_an_error():
    with pytest.raises(RequestError, match=r"the same request twice: temperature=1\.0"):
        load_plan({"sweep": ["temperature=1,1.0"]}, {}, {})


def test_an_error_says_where_each_inherited_value_at_fault_came_from():
    with pytest.raises(RequestError) as raised:
        request_of(
            {"image_size": "8K"}, {"model": "pro", "temperature": 1.0}, {"aspect_ratio": "4:3"}
        )
    assert str(raised.value).endswith("\n  --model comes from the config file")
    assert raised.value.options == ("image_size", "model")


def test_an_error_names_each_inherited_value_even_when_two_are_wrong():
    with pytest.raises(RequestError, match="--model comes from the config file"):
        request_of({}, {"model": "nope", "aspect_ratio": "nope"})
    with pytest.raises(RequestError, match="--aspect comes from the record"):
        request_of({}, {"model": "pro"}, {"aspect_ratio": "nope"})


def test_files_a_record_names_are_announced_and_given_ones_are_not():
    recorded = {"inputs": (Path("/photos/a.jpg"),), "mask": Path("/photos/sky.png")}
    assert load_plan({}, {}, recorded).notices == (
        "Using the inputs named by the record: /photos/a.jpg",
        "Using the mask named by the record: /photos/sky.png",
    )
    given = {"inputs": ["b.jpg"], "mask": Path("m.png")}
    assert load_plan(given, {}, recorded).notices == ()


def test_an_empty_prompt_that_was_given_is_not_replaced_by_a_recorded_one():
    with pytest.raises(RequestError, match="prompt"):
        request_of({"prompt": ""}, {}, {"prompt": "A dog"})

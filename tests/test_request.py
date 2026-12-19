"""ImageRequest: validation returns the request to send, without side effects."""

import dataclasses

import pytest

from gemini_imagegen.request import ImageRequest


def test_validated_returns_normalised_copy():
    request = ImageRequest(prompt="a cat", model="nb21", thinking_level="HIGH")
    validated = request.validated()
    assert validated.aspect_ratio == "1:1"
    assert validated.thinking_level == "high"
    # The original is untouched.
    assert request.aspect_ratio is None
    assert request.thinking_level == "HIGH"


def test_validated_leaves_aspect_ratio_unset_for_custom_dimensions():
    validated = ImageRequest(prompt="a cat", model="nb3", image_size="1280x720").validated()
    assert validated.aspect_ratio is None


def test_validated_is_idempotent():
    validated = ImageRequest(prompt="a cat", aspect_ratio="16:9", temperature=1.0).validated()
    assert validated.validated() == validated


def test_request_is_immutable():
    request = ImageRequest(prompt="a cat")
    with pytest.raises(dataclasses.FrozenInstanceError):
        request.prompt = "a dog"


def test_model_properties():
    request = ImageRequest(prompt="a cat", model="pro")
    assert request.model_id == "gemini-3-pro-image"
    assert request.label == "'pro' (gemini-3-pro-image)"
    assert request.spec.thinking_levels == ("low", "high")


def test_unknown_model_reported_before_spec_lookup():
    with pytest.raises(ValueError, match="Unknown model 'nope'"):
        ImageRequest(prompt="a cat", model="nope").validated()

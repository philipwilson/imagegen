"""Each model requests the response modalities from its ModelSpec."""

from unittest.mock import patch

import pytest
from helpers import fake_client

from gemini_imagegen import core, models


def _run(tmp_path, model):
    """Run generate_image against a fake client; return the configs it was called with."""
    client, calls = fake_client()
    with patch.object(core, "create_client", return_value=client):
        saved = core.generate_image("prompt", model=model, output_dir=str(tmp_path))
    return [call["config"] for call in calls], saved


def test_nb21_requests_image_only(tmp_path):
    # With TEXT requested, nb21 returns every image twice (October 2026).
    configs, saved = _run(tmp_path, "nb21")
    assert [c.response_modalities for c in configs] == [["IMAGE"]]
    assert len(saved) == 1


@pytest.mark.parametrize("model", [m for m in models.MODEL_SPECS if m != "nb21"])
def test_other_models_request_text_and_image(tmp_path, model):
    configs, _ = _run(tmp_path, model)
    assert [c.response_modalities for c in configs] == [["TEXT", "IMAGE"]]

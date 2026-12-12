"""Tests for image URL decoding."""

import base64
from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pytest
import requests
from PIL import Image

from mlc_llm.protocol.error_protocol import BadRequestError
from mlc_llm.serve.data import ImageData

MODEL_CONFIG = {"model_type": "gemma3_v", "model_config": {"mm_tokens_per_image": 256}}


@pytest.fixture
def png():
    data = BytesIO()
    Image.new("RGB", (2, 1), (123, 45, 67)).save(data, format="PNG")
    return data.getvalue()


@pytest.mark.parametrize(
    "url",
    [
        "data:image/png;base64",
        "data:image/png;base64,AA!A=",
        "ftp://example.test/image.png",
        "https://",
    ],
)
def test_invalid_image_url(url):
    with pytest.raises(BadRequestError):
        ImageData.from_url(url, MODEL_CONFIG)


@pytest.mark.parametrize("scheme", ["data", "http"])
def test_image_url_decodes_rgb(monkeypatch, png, scheme):
    if scheme == "data":
        url = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
    else:
        url = "http://example.test/image.png"
        monkeypatch.setattr(requests, "get", lambda *args, **kwargs: SimpleNamespace(content=png))

    image = ImageData.from_url(url, MODEL_CONFIG)
    assert len(image) == 256
    np.testing.assert_array_equal(image.image.numpy(), [[[[123, 45, 67], [123, 45, 67]]]])


@pytest.mark.parametrize("scheme", ["data", "http"])
def test_truncated_image_returns_bad_request(monkeypatch, png, scheme):
    data = png[:41]
    if scheme == "data":
        url = "data:image/png;base64," + base64.b64encode(data).decode("ascii")
    else:
        url = "http://example.test/image.png"
        monkeypatch.setattr(requests, "get", lambda *args, **kwargs: SimpleNamespace(content=data))

    with pytest.raises(BadRequestError, match="image could not be decoded"):
        ImageData.from_url(url, MODEL_CONFIG)

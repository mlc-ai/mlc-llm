"""Tests for the wire format of OpenAI-style error responses."""

import json
from http import HTTPStatus

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mlc_llm.protocol.error_protocol import create_error_response

pytestmark = [pytest.mark.unittest]


def test_error_response_body_is_json_object():
    response = create_error_response(HTTPStatus.BAD_REQUEST, "bad input")
    assert json.loads(response.body) == {
        "object": "error",
        "message": "bad input",
        "code": 400,
    }


def test_error_response_over_http_is_json_object():
    app = FastAPI()

    @app.get("/error")
    def error():
        return create_error_response(HTTPStatus.BAD_REQUEST, "bad input")

    with TestClient(app) as client:
        response = client.get("/error")

    assert response.status_code == 400
    assert response.json() == {
        "object": "error",
        "message": "bad input",
        "code": 400,
    }

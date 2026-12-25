"""Tests for the response_format field of the OpenAI-compatible requests."""

from mlc_llm.protocol.openai_api_protocol import (
    ChatCompletionRequest,
    CompletionRequest,
)

SCHEMA = '{"type":"object","properties":{"x":{"type":"integer"}},"required":["x"]}'


def test_completion_schema_survives_the_router_round_trip():
    # The router forwards request.model_dump() to a worker, which rebuilds the request.
    request = CompletionRequest(
        model="m",
        prompt=[10, 11],
        response_format={"type": "json_object", "schema": SCHEMA},
    )

    forwarded = CompletionRequest.model_validate(request.model_dump())

    assert forwarded.response_format.json_schema == SCHEMA


def test_chat_completion_schema_survives_a_model_dump_round_trip():
    request = ChatCompletionRequest(
        messages=[{"role": "user", "content": "Hi"}],
        response_format={"type": "json_object", "schema": SCHEMA},
    )

    forwarded = ChatCompletionRequest.model_validate(request.model_dump())

    assert forwarded.response_format.json_schema == SCHEMA

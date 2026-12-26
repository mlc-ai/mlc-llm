"""Token limits accepted by the OpenAI-compatible chat endpoint."""

import json

import pytest
from pydantic import ValidationError

from mlc_llm.protocol.openai_api_protocol import ChatCompletionRequest


@pytest.mark.parametrize(
    "limits,expected",
    [
        ({}, None),
        ({"max_tokens": 17}, 17),
        ({"max_completion_tokens": 23}, 23),
        ({"max_completion_tokens": 0}, 0),
        ({"max_completion_tokens": None}, None),
        ({"max_tokens": 17, "max_completion_tokens": 23}, 17),
    ],
)
def test_chat_completion_token_limit(limits, expected):
    payload = {"messages": [{"role": "user", "content": "hello"}], **limits}
    request = ChatCompletionRequest.model_validate_json(json.dumps(payload))

    assert request.max_tokens == expected
    serialized = request.model_dump(by_alias=True)
    assert serialized["max_tokens"] == expected
    assert "max_completion_tokens" not in serialized


def test_invalid_chat_completion_token_limit():
    with pytest.raises(ValidationError):
        ChatCompletionRequest.model_validate({"messages": [], "max_completion_tokens": "invalid"})

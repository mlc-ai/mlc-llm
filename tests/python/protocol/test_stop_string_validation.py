"""Tests for rejection of empty stop strings in the OpenAI request protocols."""

import pytest
from pydantic import ValidationError

from mlc_llm.protocol.openai_api_protocol import ChatCompletionRequest, CompletionRequest
from mlc_llm.serve.engine_utils import get_generation_config

COMPLETION_REQUEST_KWARGS = {"model": "m", "prompt": [1, 2]}
CHAT_REQUEST_KWARGS = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
TEMPLATE_STOP_STR = "\n\n###"


@pytest.mark.parametrize(
    "stop",
    ["", [""], ["</s>", ""]],
    ids=["bare-empty-string", "list-with-empty-element", "empty-element-after-valid"],
)
def test_completion_rejects_empty_stop(stop):
    with pytest.raises(ValidationError) as exc_info:
        CompletionRequest(**COMPLETION_REQUEST_KWARGS, stop=stop)
    assert "Stop string cannot be empty." in str(exc_info.value)


@pytest.mark.parametrize(
    "stop",
    ["", ["</s>", ""]],
    ids=["bare-empty-string", "empty-element-after-valid"],
)
def test_chat_completion_rejects_empty_stop(stop):
    with pytest.raises(ValidationError) as exc_info:
        ChatCompletionRequest(**CHAT_REQUEST_KWARGS, stop=stop)
    assert "Stop string cannot be empty." in str(exc_info.value)


@pytest.mark.parametrize(
    "request_cls,request_kwargs",
    [
        (CompletionRequest, COMPLETION_REQUEST_KWARGS),
        (ChatCompletionRequest, CHAT_REQUEST_KWARGS),
    ],
    ids=["completion", "chat-completion"],
)
@pytest.mark.parametrize(
    "stop",
    [None, "</s>", ["</s>", "\n\n"]],
    ids=["none", "single-string", "list"],
)
def test_accepts_valid_stop(request_cls, request_kwargs, stop):
    assert request_cls(**request_kwargs, stop=stop).stop == stop


def test_generation_config_appends_template_stop_strings():
    completion_config = get_generation_config(
        CompletionRequest(**COMPLETION_REQUEST_KWARGS, stop=["</s>", "\n\n"]),
        extra_stop_str=[TEMPLATE_STOP_STR],
    )
    assert completion_config.stop_strs == ["</s>", "\n\n", TEMPLATE_STOP_STR]

    chat_config = get_generation_config(
        ChatCompletionRequest(**CHAT_REQUEST_KWARGS, stop="</s>"),
        extra_stop_str=[TEMPLATE_STOP_STR],
    )
    assert chat_config.stop_strs == ["</s>", TEMPLATE_STOP_STR]

    none_stop_config = get_generation_config(
        CompletionRequest(**COMPLETION_REQUEST_KWARGS, stop=None),
        extra_stop_str=[TEMPLATE_STOP_STR],
    )
    assert none_stop_config.stop_strs == [TEMPLATE_STOP_STR]

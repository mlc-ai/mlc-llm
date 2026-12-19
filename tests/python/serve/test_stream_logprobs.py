"""Token logprobs can arrive before the text streamer emits a complete character."""

from mlc_llm.protocol.openai_api_protocol import ChatCompletionRequest, CompletionRequest
from mlc_llm.serve.engine_base import (
    CallbackStreamOutput,
    EngineState,
    process_chat_completion_stream_output,
    process_completion_stream_output,
)


def _buffered_outputs():
    return [
        CallbackStreamOutput("", [], None, None),
        CallbackStreamOutput("", ['{"token":"<0xE4>","logprob":-0.5,"bytes":[228]}'], None, None),
    ]


def test_chat_stream_keeps_logprobs_without_decoded_text():
    request = ChatCompletionRequest(
        messages=[{"role": "user", "content": "Hello"}], n=2, stream=True, logprobs=True
    )
    response = process_chat_completion_stream_output(
        _buffered_outputs(), request, "chat", EngineState(False), False, [None, None]
    )
    assert response is not None
    (choice,) = response.choices
    assert choice.index == 1 and choice.delta.content == ""
    assert choice.logprobs.content[0].bytes == [228]
    assert choice.logprobs.content[0].logprob == -0.5


def test_completion_stream_keeps_logprobs_without_decoded_text():
    request = CompletionRequest(prompt="Hello", n=2, stream=True, logprobs=1)
    response = process_completion_stream_output(
        _buffered_outputs(), request, "completion", EngineState(False), [None, None]
    )
    assert response is not None
    (choice,) = response.choices
    assert choice.index == 1 and choice.text == ""
    assert choice.logprobs.tokens == ["<0xE4>"]
    assert choice.logprobs.token_logprobs == [-0.5]

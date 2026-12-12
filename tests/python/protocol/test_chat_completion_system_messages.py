"""Tests for system message assembly in the Python serving path."""

import pytest

from mlc_llm.conversation_template import ConvTemplateRegistry
from mlc_llm.protocol.conversation_protocol import Conversation
from mlc_llm.protocol.error_protocol import BadRequestError
from mlc_llm.protocol.openai_api_protocol import ChatCompletionRequest
from mlc_llm.serve.engine_base import EngineState, process_chat_completion_request


def _render(messages, conversation):
    request = ChatCompletionRequest(
        messages=[{"role": role, "content": content} for role, content in messages]
    )
    prompts, _, _, _ = process_chat_completion_request(
        request,
        "system-messages-test",
        EngineState(enable_tracing=False),
        {},
        lambda text: list(map(ord, text)),
        4096,
        conversation,
    )
    return "".join(chr(token) for prompt in prompts for token in prompt)


@pytest.mark.parametrize(
    "messages,expected_prompt",
    [
        ([("user", "Hello")], "[S]DEFAULTU:Hello|A"),
        ([("system", ""), ("user", "Hello")], "[S]U:Hello|A"),
        (
            [("system", "One "), ("system", "two"), ("user", "Hello")],
            "[S]One twoU:Hello|A",
        ),
        (
            [
                ("system", "One "),
                ("user", "Hello"),
                ("assistant", "Hi"),
                ("system", "two"),
                ("user", "Next"),
            ],
            "[S]One twoU:Hello|A:Hi|U:Next|A",
        ),
    ],
)
def test_render_system_messages_in_encounter_order(messages, expected_prompt):
    conversation = Conversation(
        roles={"user": "U", "assistant": "A", "tool": "T"},
        system_template="[S]{system_message}",
        system_message="DEFAULT",
        seps=["|"],
        role_content_sep=":",
    )
    assert _render(messages, conversation) == expected_prompt


@pytest.mark.parametrize("template", ["lfm3", "qwen3_6", "qwen3_8", "gemma4_large"])
def test_specialized_templates_require_a_single_leading_system_message(template):
    conversation = ConvTemplateRegistry.get_conv_template(template).model_copy(deep=True)
    with pytest.raises(BadRequestError):
        _render([("system", "One"), ("system", "two"), ("user", "Hello")], conversation)


def test_qwen_explicit_empty_system_message_is_rendered():
    conversation = ConvTemplateRegistry.get_conv_template("qwen3_6").model_copy(deep=True)
    conversation.render_empty_system_message = False
    encoded = _render([("system", ""), ("user", "Hello")], conversation)
    assert "<|im_start|>system\n<|im_end|>" in encoded


def test_nontext_system_message_is_rejected():
    request = ChatCompletionRequest(
        messages=[{"role": "system", "content": [{"type": "text", "text": "Hello"}]}]
    )
    with pytest.raises(BadRequestError, match="Non-user message having a list of content"):
        request.check_message_validity()

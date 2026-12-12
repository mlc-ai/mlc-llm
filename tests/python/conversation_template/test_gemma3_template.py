"""Gemma 3 prompts pinned to the official gemma-3-*-it chat template."""

import pytest

from mlc_llm.conversation_template import ConvTemplateRegistry

pytestmark = [pytest.mark.unittest]


def _prompt(system_message, messages):
    conversation = ConvTemplateRegistry.get_conv_template("gemma3_instruction").model_copy(
        deep=True
    )
    if system_message is not None:
        conversation.system_message = system_message
    conversation.messages.extend(messages)
    conversation.messages.append(("assistant", None))
    return conversation.as_prompt()


MULTI_TURN = [("user", "Hi"), ("assistant", "Arr!"), ("user", "Where is the treasure?")]


def test_system_message_is_prepended_to_first_user_turn():
    # HF: apply_chat_template([system, user, assistant, user], add_generation_prompt=True)
    # with "<bos>" coming from system_prefix_token_ids.
    assert _prompt("You are a pirate.", MULTI_TURN) == [
        "<start_of_turn>user\nYou are a pirate.\n\nHi<end_of_turn>\n"
        "<start_of_turn>model\nArr!<end_of_turn>\n"
        "<start_of_turn>user\nWhere is the treasure?<end_of_turn>\n"
        "<start_of_turn>model\n"
    ]


@pytest.mark.parametrize("system_message", [None, ""])
def test_no_system_message(system_message):
    assert _prompt(system_message, MULTI_TURN) == [
        "<start_of_turn>user\nHi<end_of_turn>\n"
        "<start_of_turn>model\nArr!<end_of_turn>\n"
        "<start_of_turn>user\nWhere is the treasure?<end_of_turn>\n"
        "<start_of_turn>model\n"
    ]


def test_system_message_with_content_parts():
    messages = [("user", [{"type": "text", "text": "Hi"}])]
    assert _prompt("You are a pirate.", messages) == [
        "<start_of_turn>user\nYou are a pirate.\n\nHi<end_of_turn>\n<start_of_turn>model\n"
    ]


def test_template_keeps_bos_prefix():
    conversation = ConvTemplateRegistry.get_conv_template("gemma3_instruction")
    assert conversation.system_prefix_token_ids == [2]

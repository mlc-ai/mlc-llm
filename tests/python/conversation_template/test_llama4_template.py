"""Llama 4 prompts pinned to the official Llama-4-Scout-17B-16E-Instruct chat template."""

import pytest

from mlc_llm.conversation_template import ConvTemplateRegistry

pytestmark = [pytest.mark.unittest]


def _prompt(system_message, messages):
    conversation = ConvTemplateRegistry.get_conv_template("llama-4").model_copy(deep=True)
    if system_message is not None:
        conversation.system_message = system_message
    conversation.messages.extend(messages)
    conversation.messages.append(("assistant", None))
    return conversation.as_prompt()


MULTI_TURN = [("user", "Hi"), ("assistant", "Arr!"), ("user", "Where is the treasure?")]


def test_system_message_is_rendered():
    # HF: apply_chat_template([system, user, assistant, user], add_generation_prompt=True)
    # with "<|begin_of_text|>" coming from system_prefix_token_ids.
    assert _prompt("You are a pirate.", MULTI_TURN) == [
        "<|header_start|>system<|header_end|>\n\nYou are a pirate.<|eot|>"
        "<|header_start|>user<|header_end|>\n\nHi<|eot|>"
        "<|header_start|>assistant<|header_end|>\n\nArr!<|eot|>"
        "<|header_start|>user<|header_end|>\n\nWhere is the treasure?<|eot|>"
        "<|header_start|>assistant<|header_end|>\n\n"
    ]


@pytest.mark.parametrize("system_message", [None, ""])
def test_no_system_turn_without_system_message(system_message):
    assert _prompt(system_message, MULTI_TURN) == [
        "<|header_start|>user<|header_end|>\n\nHi<|eot|>"
        "<|header_start|>assistant<|header_end|>\n\nArr!<|eot|>"
        "<|header_start|>user<|header_end|>\n\nWhere is the treasure?<|eot|>"
        "<|header_start|>assistant<|header_end|>\n\n"
    ]


def test_template_keeps_begin_of_text_prefix():
    conversation = ConvTemplateRegistry.get_conv_template("llama-4")
    assert conversation.system_prefix_token_ids == [200000]

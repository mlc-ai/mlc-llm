"""Zephyr-format prompts pinned to the official chat templates of
stabilityai/stablelm-2-zephyr-1_6b and TinyLlama/TinyLlama-1.1B-Chat-v1.0."""

import pytest

from mlc_llm.conversation_template import ConvTemplateRegistry

pytestmark = [pytest.mark.unittest]

MULTI_TURN = [("user", "Hi"), ("assistant", "Arr!"), ("user", "Where is the treasure?")]


def _prompt(name, system_message, messages):
    conversation = ConvTemplateRegistry.get_conv_template(name).model_copy(deep=True)
    if system_message is not None:
        conversation.system_message = system_message
    conversation.messages.extend(messages)
    conversation.messages.append(("assistant", None))
    return conversation.as_prompt()


@pytest.mark.parametrize("name,eos", [("stablelm-2", "<|endoftext|>"), ("tinyllama_v1_0", "</s>")])
def test_system_and_history(name, eos):
    assert _prompt(name, "You are a pirate.", MULTI_TURN) == [
        f"<|system|>\nYou are a pirate.{eos}\n"
        f"<|user|>\nHi{eos}\n"
        f"<|assistant|>\nArr!{eos}\n"
        f"<|user|>\nWhere is the treasure?{eos}\n"
        "<|assistant|>\n"
    ]


def test_stablelm2_without_system_message():
    assert _prompt("stablelm-2", None, MULTI_TURN) == [
        "<|user|>\nHi<|endoftext|>\n"
        "<|assistant|>\nArr!<|endoftext|>\n"
        "<|user|>\nWhere is the treasure?<|endoftext|>\n"
        "<|assistant|>\n"
    ]

import pytest

from mlc_llm.conversation_template import ConvTemplateRegistry

pytestmark = [pytest.mark.unittest]


def _render(system_message: str) -> str:
    conversation = ConvTemplateRegistry.get_conv_template("olmo2").model_copy(deep=True)
    conversation.system_message = system_message
    conversation.messages.extend(
        [
            ("user", "Hi"),
            ("assistant", "Hello."),
            ("user", "Bye"),
            ("assistant", None),
        ]
    )
    return conversation.as_prompt()[0]


# Matches the chat template of allenai/OLMo-2-1124-7B-Instruct: a user turn ends with "\n",
# an assistant turn with <|endoftext|>, and there is no system turn without a system message.
def test_olmo2_prompt_with_system_message():
    assert _render("You are terse.") == (
        "<|system|>\nYou are terse.\n"
        "<|user|>\nHi\n"
        "<|assistant|>\nHello.<|endoftext|>\n"
        "<|user|>\nBye\n"
        "<|assistant|>\n"
    )


def test_olmo2_prompt_without_system_message():
    assert _render("") == (
        "<|user|>\nHi\n<|assistant|>\nHello.<|endoftext|>\n<|user|>\nBye\n<|assistant|>\n"
    )


if __name__ == "__main__":
    test_olmo2_prompt_with_system_message()
    test_olmo2_prompt_without_system_message()

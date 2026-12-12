import pytest

from mlc_llm.conversation_template import ConvTemplateRegistry

pytestmark = [pytest.mark.unittest]


def _render(system_message=None) -> str:
    conversation = ConvTemplateRegistry.get_conv_template("qwen3").model_copy(deep=True)
    if system_message is not None:
        conversation.system_message = system_message
    conversation.messages.extend(
        [("user", "Hi"), ("assistant", "Hello."), ("user", "Bye"), ("assistant", None)]
    )
    return conversation.as_prompt()[0]


# Matches the chat template of Qwen/Qwen3-8B and Qwen/Qwen3-4B-Instruct-2507, which add no
# default system message.
def test_qwen3_prompt_without_system_message():
    assert _render() == (
        "<|im_start|>user\nHi<|im_end|>\n"
        "<|im_start|>assistant\nHello.<|im_end|>\n"
        "<|im_start|>user\nBye<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def test_qwen3_prompt_with_system_message():
    assert _render("You are terse.").startswith(
        "<|im_start|>system\nYou are terse.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n"
    )


if __name__ == "__main__":
    test_qwen3_prompt_without_system_message()
    test_qwen3_prompt_with_system_message()

import pytest

from mlc_llm.conversation_template import ConvTemplateRegistry


def _prompt(name: str, system_message: str) -> str:
    conversation = ConvTemplateRegistry.get_conv_template(name).model_copy(deep=True)
    conversation.system_message = system_message
    conversation.messages.extend(
        [("user", "Hi"), ("assistant", "Arr!"), ("user", "Where?"), ("assistant", None)]
    )
    return conversation.as_prompt()[0]


# The chat templates of deepseek-ai/deepseek-llm-7b-chat and
# deepseek-ai/DeepSeek-V2-Lite-Chat end the system message with a blank line.
@pytest.mark.parametrize("name", ["deepseek", "deepseek_v2"])
def test_deepseek_system_message_is_followed_by_a_blank_line(name):
    assert _prompt(name, "You are a pirate.") == (
        "You are a pirate.\n\nUser: Hi\n\nAssistant: Arr!<｜end▁of▁sentence｜>"  # noqa: RUF001
        "User: Where?\n\nAssistant:"
    )


@pytest.mark.parametrize("name", ["deepseek", "deepseek_v2"])
def test_deepseek_without_system_message(name):
    assert _prompt(name, "") == (
        "User: Hi\n\nAssistant: Arr!<｜end▁of▁sentence｜>User: Where?\n\nAssistant:"  # noqa: RUF001
    )

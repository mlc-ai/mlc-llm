import pytest

from mlc_llm.conversation_template import ConvTemplateRegistry

pytestmark = [pytest.mark.runtime_unittest]

MESSAGES = [
    ("user", "Hi"),
    ("assistant", "Arr!"),
    ("user", "Where is the treasure?"),
    ("assistant", None),
]


def _render(name: str) -> str:
    conv = ConvTemplateRegistry.get_conv_template(name)
    conv.system_message = "You are a pirate."
    conv.messages.extend(MESSAGES)
    return "".join(conv.as_prompt())


# Rendered with the chat template of microsoft/Phi-3.5-mini-instruct.
def test_phi3_prompt():
    assert _render("phi-3") == (
        "<|system|>\nYou are a pirate.<|end|>\n"
        "<|user|>\nHi<|end|>\n"
        "<|assistant|>\nArr!<|end|>\n"
        "<|user|>\nWhere is the treasure?<|end|>\n"
        "<|assistant|>\n"
    )


# Rendered with the chat template of microsoft/Phi-4-mini-instruct.
def test_phi4_prompt():
    assert _render("phi-4") == (
        "<|system|>You are a pirate.<|end|>"
        "<|user|>Hi<|end|>"
        "<|assistant|>Arr!<|end|>"
        "<|user|>Where is the treasure?<|end|>"
        "<|assistant|>"
    )
    # The system turn is already opened by the "<|system|>" text above.
    assert ConvTemplateRegistry.get_conv_template("phi-4").system_prefix_token_ids is None


if __name__ == "__main__":
    test_phi3_prompt()
    test_phi4_prompt()

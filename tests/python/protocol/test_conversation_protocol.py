"""Tests for Conversation.as_prompt() edge cases."""

from mlc_llm.protocol.conversation_protocol import Conversation, MessagePlaceholders


def _make_conversation(**kwargs) -> Conversation:
    defaults = {
        "roles": {"user": "User", "assistant": "Assistant", "tool": "Tool"},
        "seps": ["\n"],
        "role_content_sep": ": ",
    }
    defaults.update(kwargs)
    return Conversation(**defaults)


def test_as_prompt_empty_when_empty_system_message_not_rendered():
    conv = _make_conversation(
        system_template="[SYS]{system_message}",
        system_message="",
        render_empty_system_message=False,
    )
    assert conv.as_prompt() == []


def test_as_prompt_empty_when_system_template_is_empty():
    conv = _make_conversation(
        system_template="",
        system_message="",
        render_empty_system_message=True,
    )
    assert conv.as_prompt() == []


def test_as_prompt_replaces_last_function_placeholder_and_clears_earlier_ones():
    conv = _make_conversation(
        system_template="{system_message}",
        system_message="",
        render_empty_system_message=False,
        role_templates={
            "user": f"{MessagePlaceholders.FUNCTION.value}{MessagePlaceholders.USER.value}",
            "assistant": MessagePlaceholders.ASSISTANT.value,
            "tool": MessagePlaceholders.TOOL.value,
        },
        function_string="[FN]",
        messages=[("user", "first"), ("user", "second")],
    )
    assert conv.as_prompt() == ["User: first\nUser: [FN]second\n"]

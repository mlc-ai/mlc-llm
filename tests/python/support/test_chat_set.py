"""Interactive generation overrides."""

from unittest.mock import Mock, patch

from mlc_llm.interface.chat import ChatCompletionOverride, ChatState


def test_set_preserves_spaces_after_empty_command():
    state = Mock()
    state.overrides = ChatCompletionOverride()
    with patch("mlc_llm.interface.chat.get_prompt", side_effect=["/set", "/set stop=end here", "/exit"]):
        ChatState.chat(state)
    assert state.overrides.stop == ["end here"]

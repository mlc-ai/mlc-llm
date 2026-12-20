import dataclasses
from typing import Any, Optional

import pytest

from mlc_llm.support.config import ConfigBase, ConfigOverrideBase

pytestmark = [pytest.mark.unittest]


@dataclasses.dataclass
class _DummyConfig(ConfigBase):
    hidden_size: int
    context_window_size: int = 1024
    kwargs: dict[str, Any] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class _DerivedConfig(ConfigBase):
    hidden_size: int
    doubled_size: int = dataclasses.field(init=False)
    kwargs: dict[str, Any] = dataclasses.field(default_factory=dict)

    def __post_init__(self):
        self.doubled_size = self.hidden_size * 2


@dataclasses.dataclass
class _DummyOverride(ConfigOverrideBase):
    context_window_size: Optional[int] = None


def test_from_dict_handles_kwargs_key():
    cfg = _DummyConfig.from_dict(
        {
            "hidden_size": 128,
            "kwargs": {"nested": 1},
            "extra": "value",
        }
    )
    assert cfg.hidden_size == 128
    assert cfg.context_window_size == 1024
    assert cfg.kwargs == {"kwargs": {"nested": 1}, "extra": "value"}


def test_from_dict_skips_init_false_fields():
    cfg = _DerivedConfig.from_dict({"hidden_size": 64, "doubled_size": 999})
    assert cfg.hidden_size == 64
    assert cfg.doubled_size == 128
    assert cfg.kwargs == {"doubled_size": 999}


def test_override_apply_preserves_kwargs():
    cfg = _DummyConfig.from_dict(
        {
            "hidden_size": 64,
            "context_window_size": 1024,
            "vision_config": {"layers": 4},
            "rope_theta": 10000.0,
        }
    )
    overridden = _DummyOverride(context_window_size=4096).apply(cfg)
    assert overridden.hidden_size == 64
    assert overridden.context_window_size == 4096
    assert overridden.kwargs == {"vision_config": {"layers": 4}, "rope_theta": 10000.0}

    cfg.kwargs["vision_config"] = {"layers": 99}
    assert overridden.kwargs["vision_config"] == {"layers": 4}

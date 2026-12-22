"""CPU-only regression test for the MMLU text completion protocol."""

import asyncio
import json
import weakref
from unittest.mock import AsyncMock, Mock

import pytest

from mlc_llm.bench.evaluation import mmlu
from mlc_llm.protocol.openai_api_protocol import CompletionResponse
from mlc_llm.serve.engine import AsyncCompletion

pytestmark = [pytest.mark.unittest]


def test_mmlu_completion_logprobs(tmp_path, monkeypatch):
    subject = "abstract_algebra"
    (tmp_path / "test").mkdir()
    (tmp_path / "test" / f"{subject}_test.csv").write_text("2+3?,3,4,5,6,C\n", encoding="utf-8")
    (tmp_path / "subjects").mkdir()

    engine = Mock()
    engine.completions = AsyncCompletion(weakref.ref(engine))
    engine._completion = AsyncMock(
        return_value=CompletionResponse(
            id="test",
            choices=[
                {
                    "text": "A",
                    "logprobs": {
                        "text_offset": None,
                        "tokens": ["A"],
                        "token_logprobs": [-2.0],
                        "top_logprobs": [{"A": -2.0, "C": -0.2, "B": -3.0}],
                    },
                }
            ],
        )
    )
    monkeypatch.setattr(mmlu, "AsyncMLCEngine", lambda *args, **kwargs: engine)
    asyncio.run(
        mmlu.evaluate("test", "auto", tmp_path, None, [subject], asyncio.Semaphore(1), tmp_path)
    )

    assert engine._completion.await_args.kwargs["logprobs"] == 5
    logs = json.loads((tmp_path / "subjects" / f"{subject}.json").read_text(encoding="utf-8"))
    assert logs[0]["Response"] == {"pred": "C", "logprobs": [-2.0, -3.0, -0.2, -100]}
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["results"]["total"]["correct"] == 1

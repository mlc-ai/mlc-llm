"""Regression tests for --include-server-metrics on the chat endpoint."""

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from mlc_llm.bench.api_endpoint import OpenAIChatEndPoint
from mlc_llm.bench.request_record import (
    Metrics,
    RequestRecord,
    generate_metrics_summary,
    pretty_print_report,
)
from mlc_llm.protocol.openai_api_protocol import ChatCompletionRequest

pytestmark = [pytest.mark.unittest]


def _run_chat(stream, extra, include_metrics=True):
    endpoint = OpenAIChatEndPoint("localhost", 8000, include_server_metrics=include_metrics)
    endpoint.client = MagicMock()
    response = endpoint.client.post.return_value.__aenter__.return_value
    response.status = 200
    usage = {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5, "extra": extra}
    if stream:
        chunks = [
            {"choices": [{"delta": {"content": "hello"}}], "usage": None},
            {"choices": [{"delta": {"content": " world"}}], "usage": None},
            {"choices": [], "usage": usage},
        ]
        response.content.__aiter__.return_value = [
            *(f"data: {json.dumps(chunk)}\n\n".encode() for chunk in chunks),
            b"data: [DONE]\n\n",
        ]
    else:
        response.json = AsyncMock(
            return_value={"choices": [{"message": {"content": "hello world"}}], "usage": usage}
        )
    record = RequestRecord(
        chat_cmpl=ChatCompletionRequest(
            messages=[{"role": "user", "content": "hi"}], stream=stream
        ),
        metrics=Metrics(
            success=False, input_tokens=3, start_time=0, finish_time=0, end_to_end_latency_s=0
        ),
    )
    result = asyncio.run(endpoint(record))
    payload = endpoint.client.post.call_args.kwargs["json"]
    ChatCompletionRequest.model_validate(payload)
    if stream and include_metrics:
        assert payload["stream_options"]["include_usage"]
    assert result.metrics.success, result.error_msg
    assert result.output_str == "hello world"
    return result


@pytest.mark.parametrize("stream", [True, False])
def test_chat_server_metrics(stream, capsys):
    extra = {
        "prompt_tokens": 3,
        "completion_tokens": 2,
        "prefill_tokens": 3,
        "end_to_end_latency_s": 0.125,
        "prefill_tokens_per_s": 30,
        "inter_token_latency_s": 0.025,
        "decode_tokens_per_s": 40,
        "ttft_s": 0.1,
    }
    record = _run_chat(stream, extra)
    assert record.metrics.server_metrics is not None
    assert record.metrics.server_metrics.time_per_output_token_s == pytest.approx(0.025)
    assert record.first_chunk_output_str == ("hello" if stream else "")
    record.metrics.output_tokens = 2
    record.metrics.time_per_output_token_s = 0.03
    record.metrics.inter_token_latency_s = 0.03
    record.metrics.time_to_first_token_s = 0.12
    report = generate_metrics_summary([record], num_total_requests=1, num_gpus=1)
    assert report["server_metrics"]["time_to_first_token_s"]["mean"] == pytest.approx(0.1)
    pretty_print_report(report)
    assert "Benchmark Result (server side)" in capsys.readouterr().out


@pytest.mark.parametrize("stream", [True, False])
def test_no_debug_metrics(stream):
    assert _run_chat(stream, None).metrics.server_metrics is None


def test_server_metrics_opt_out():
    assert _run_chat(True, {"unused": 1}, include_metrics=False).metrics.server_metrics is None


def test_missing_server_rates():
    # RequestMetrics::AsJSON omits rates when the corresponding token count is zero.
    record = _run_chat(
        True,
        {
            "prompt_tokens": 3,
            "completion_tokens": 2,
            "prefill_tokens": 0,
            "decode_tokens": 0,
            "end_to_end_latency_s": 0.125,
            "inter_token_latency_s": 0.025,
            "ttft_s": 0.1,
        },
    )
    assert record.metrics.server_metrics.prefill_tokens_per_s is None
    assert record.metrics.server_metrics.time_per_output_token_s is None

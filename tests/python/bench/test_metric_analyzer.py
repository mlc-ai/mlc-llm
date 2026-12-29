"""Request and token accounting when a stream has no measurable decode interval."""

import math

import pytest
from tokenizers import Tokenizer
from tokenizers.models import BPE
from transformers import PreTrainedTokenizerFast

from mlc_llm.bench.request_processor import MetricAnalyzer
from mlc_llm.bench.request_record import Metrics, RequestRecord, generate_metrics_summary
from mlc_llm.protocol.openai_api_protocol import ChatCompletionRequest

pytestmark = [pytest.mark.unittest]


@pytest.fixture
def analyze():
    # Appending "c" can turn the two tokens in "ab" into the single token "abc".
    model = BPE(vocab={"a": 0, "b": 1, "c": 2, "bc": 3, "abc": 4}, merges=[("b", "c"), ("a", "bc")])
    return MetricAnalyzer(PreTrainedTokenizerFast(tokenizer_object=Tokenizer(model)))


def _record(output, first_chunk):
    return RequestRecord(
        chat_cmpl=ChatCompletionRequest(messages=[{"role": "user", "content": "a"}], stream=True),
        output_str=output,
        first_chunk_output_str=first_chunk,
        metrics=Metrics(
            success=True,
            start_time=0.0,
            finish_time=1.0,
            end_to_end_latency_s=1.0,
            time_to_first_token_s=0.25,
            input_tokens=1,
        ),
    )


@pytest.mark.parametrize(
    ("output", "first_chunk", "tokens"), [("a", "a", 1), ("ab", "ab", 2), ("abc", "ab", 1)]
)
def test_count_completion_without_decode_interval(analyze, output, first_chunk, tokens):
    short = _record(output, first_chunk)
    completed = analyze([short])
    assert short.metrics.success
    assert short.metrics.time_per_output_token_s is None
    report = generate_metrics_summary(completed, num_total_requests=1, num_gpus=1)
    assert report["num_completed_requests"] == 1
    assert report["output_token_throughput"] == tokens
    assert math.isnan(report["time_per_output_token_s"]["mean"])


def test_only_measurable_intervals_contribute_to_tpot(analyze):
    completed = analyze([_record("a", "a"), _record("aaa", "a")])
    report = generate_metrics_summary(completed, num_total_requests=2, num_gpus=1)
    assert report["total_output_tokens"] == 4
    assert report["time_per_output_token_s"]["mean"] == (1.0 - 0.25) / 2


def test_empty_output_still_fails(analyze):
    empty = _record("", "")
    assert analyze([empty]) == []
    assert not empty.metrics.success
    assert empty.error_msg

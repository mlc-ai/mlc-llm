"""Sampling and warmup for benchmarks with shared prompt prefixes."""

from argparse import Namespace
from unittest.mock import Mock

import pytest

from mlc_llm.bench.dataset import ReActDataset
from mlc_llm.bench.request_processor import (
    FixedConcurrentRequestExecutor,
    SampleRequests,
    create_pipelines,
)


@pytest.fixture
def dataset(tmp_path):
    trace = tmp_path / "trace.jsonl"
    trace.write_text(
        '{"A": [{"thought":"first","action":"ask","observation":"yes"}]}\n'
        '{"B": [{"thought":"second","action":"ask","observation":"no"}]}\n'
    )
    tokenizer = Mock(model_max_length=1024, return_value=Namespace(input_ids=[1]))
    return ReActDataset(str(trace), tokenizer)


@pytest.mark.unittest
def test_sample_groups_preserves_order_within_prefixes(dataset, monkeypatch):
    groups = dataset.generate_request_records(None, None)
    a, b = groups
    monkeypatch.setattr("mlc_llm.bench.request_processor.random.shuffle", list.reverse)
    assert SampleRequests(3)(groups) == [*b.records, a.records[0]]
    assert SampleRequests(3, take_first_x_requests=True)(groups) == [*a.records, b.records[0]]


@pytest.mark.unittest
@pytest.mark.parametrize("num_requests", [2, 4])
def test_fixed_concurrency_generates_warmup_outside_grouped_dataset(
    dataset, monkeypatch, num_requests
):
    args = Namespace(
        num_requests=num_requests,
        num_concurrent_requests=[1],
        num_warmup_requests=None,
        request_rate=None,
        replay_timestamp_scale=None,
        tokenizer="test",
        stream=False,
        temperature=0.0,
        top_p=1.0,
        ignore_eos=False,
        num_process_workers=1,
        disable_tqdm=True,
        multi_round=False,
        cuda_profile=False,
    )
    calls = []

    def run(self, records):
        calls.append([r.chat_cmpl.messages[0].content for r in records])
        return records

    monkeypatch.setattr(FixedConcurrentRequestExecutor, "__call__", run)
    (pipeline,) = create_pipelines(args, lambda: None, dataset)
    records = pipeline(dataset.generate_request_records(None, None))
    assert [r.request_id for r in records] == list(range(num_requests))
    warmup, benchmark = calls
    assert len(warmup) == 1 and warmup[0] not in benchmark
    assert len(benchmark) == num_requests

"""Regression tests for number extraction from GSM8K completions."""

import pytest

from mlc_llm.bench.evaluation.gsm8k import INVALID_ANS, strict_extract_answer


@pytest.mark.unittest
@pytest.mark.parametrize(
    "response, expected",
    [
        ("The answer is 7", "7"),
        ("The answer is 42", "42"),
        ("The answer is -123", "-123"),
        ("The answer is $1,234.50", "1234.50"),
        ("The answer is 42.", "42"),
        ("The answer is 42.\nThe answer is 99.", "42"),
        ("I got 42.", INVALID_ANS),
    ],
)
def test_strict_extract_answer(response, expected):
    assert strict_extract_answer(response) == expected

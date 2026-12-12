import numpy as np
import pytest
import tvm_tirx
from tvm import relax

from mlc_llm.compiler_pass.attach_sampler import _attach_take_sampled_probs_func


@pytest.mark.unittest
def test_sampled_probabilities_use_the_requested_rows():
    builder = relax.BlockBuilder()
    _attach_take_sampled_probs_func(builder)
    vm = relax.VirtualMachine(relax.build(builder.finalize(), target="llvm"), tvm_tirx.cpu())

    probs = np.array([[0.2, 0.3, 0.5], [0.6, 0.3, 0.1]], dtype="float32")
    rows = np.array([1, 0, 1, 0], dtype="int32")
    tokens = np.array([2, 0, 1, 2], dtype="int32")
    result = vm["sampler_take_sampled_probs"](
        *(tvm_tirx.runtime.tensor(value) for value in (probs, rows, tokens))
    )
    np.testing.assert_array_equal(result.numpy(), probs[rows, tokens])

import numpy as np
import pytest
import tvm_tirx
from tvm_tirx.script import tirx as T

from mlc_llm.op import moe_misc


@pytest.mark.parametrize("k", [1, 2, 4])
def test_gating_topk_indices(k):
    @T.function
    def topk(
        scores: T.Tensor((1, 4), "float16"),
        values: T.Tensor((k,), "float16"),
        indices: T.Tensor((k,), "int32"),
    ):
        moe_misc._gating_topk_init_local_top_k(k, "float16", values, indices)
        for j in range(4):
            moe_misc._gating_topk_process_value(k, scores, values, indices, 0, j)

    run = tvm_tirx.tirx.compile(topk, target="llvm")
    values = tvm_tirx.runtime.empty((k,), "float16")
    indices = tvm_tirx.runtime.empty((k,), "int32")
    minimum = np.finfo(np.float16).min
    for row in (
        [1, minimum, minimum, minimum],
        [1, -np.inf, -np.inf, -np.inf],
        [minimum] * 4,
        [-np.inf] * 4,
        [-np.inf, minimum, 1, 1],
    ):
        scores = np.array([row], dtype="float16")
        run(tvm_tirx.runtime.tensor(scores), values, indices)
        np.testing.assert_array_equal(indices.numpy(), np.argsort(-scores[0], kind="stable")[:k])

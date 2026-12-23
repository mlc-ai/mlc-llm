"""Unit tests for DispatchKVCacheCreation's FlashInfer/TIR dispatch.

Regression test for https://github.com/mlc-ai/mlc-llm/issues/3394:
Phi-3.5-Vision (head_dim=96) must not take the FlashInfer paged KV cache
path (its kernels do not support head_dim 96); the dispatcher should
fall back to the TIR-based cache without reaching FlashInfer kernel JIT.
"""

import unittest.mock as mock
from types import SimpleNamespace

import pytest
import tvm_tirx

from mlc_llm.compiler_pass import dispatch_kv_cache_creation as dispatch

CUDA_TARGET = tvm_tirx.target.Target(
    {
        "kind": "cuda",
        "arch": "sm_86",
        "max_threads_per_block": 1024,
        "max_num_threads": 1024,
        "max_shared_memory_per_block": 49152,
        "thread_warp_size": 32,
    }
)


def _kv_cache_kwargs(qk_head_dim: int):
    return {
        "attn_kind": "mha",
        "max_batch_size": 1,
        "max_total_seq_len": 4096,
        "prefill_chunk_size": 4096,
        "page_size": 16,
        "support_sliding_window": 0,
        "layer_sliding_window_size": 1024,
        "layer_partition": None,
        "num_hidden_layers": 32,
        "num_attention_heads": 32,
        "num_key_value_heads": 32,
        "qk_head_dim": qk_head_dim,
        "v_head_dim": qk_head_dim,
        "mla_original_qk_head_dim": qk_head_dim,
        "mla_original_v_head_dim": qk_head_dim,
        "rope_mode": 1,  # RopeMode.NORMAL
        "rope_scale": 1.0,
        "rope_theta": 10000.0,
        "rope_scaling": {},
        "rope_ext_factors": None,
        "rotary_dim": qk_head_dim,
        "enable_disaggregation": False,
        "dtype": "float16",
    }


@pytest.mark.parametrize("qk_head_dim", [64, 96, 128, 256])
def test_flashinfer_dispatch_head_dim(qk_head_dim: int):
    """head_dim 96 must not reach FlashInfer kernel generation; 64/128/256 may."""
    from tvm.relax.backend.cuda import flashinfer as flashinfer_backend

    pass_ = dispatch.DispatchKVCacheCreation(target=CUDA_TARGET, flashinfer=True, metadata={})
    bb = mock.MagicMock()

    def fake_flashinfer_kv_cache(**kwargs):
        # Mimic the kernel-generation entry point of FlashInferPagedKVCache
        # without building TIR/FlashInfer static libraries.
        flashinfer_backend.gen_flashinfer_prefill_module(
            dtype_q=kwargs["dtype"],
            dtype_kv=kwargs["dtype"],
            dtype_o=kwargs["dtype"],
            qk_head_dim=kwargs["qk_head_dim"],
            v_head_dim=kwargs["v_head_dim"],
            enable_inline_rope=False,
            return_static_libs=True,
        )
        return SimpleNamespace(extern_mods=[], _expr=None)

    with mock.patch.object(
        dispatch.kv_cache, "FlashInferPagedKVCache", side_effect=fake_flashinfer_kv_cache
    ) as mock_cache, mock.patch.object(
        flashinfer_backend, "gen_flashinfer_prefill_module", return_value=[]
    ) as mock_prefill:
        result = pass_.create_flashinfer_paged_kv_cache(bb, _kv_cache_kwargs(qk_head_dim))

    if qk_head_dim == 96:
        assert result == []
        mock_cache.assert_not_called()
        mock_prefill.assert_not_called()
    else:
        mock_cache.assert_called_once()
        mock_prefill.assert_called_once()


if __name__ == "__main__":
    for dim in (64, 96, 128, 256):
        test_flashinfer_dispatch_head_dim(dim)

"""Memory planning for packed speculative verification."""

import pytest
import tvm_tirx
from tvm import relax
from tvm_tirx import tirx

from mlc_llm.compiler_pass.attach_support_info import AttachMemoryPlanAttr, AttachVariableBounds

pytestmark = [pytest.mark.unittest]


@pytest.mark.parametrize("limit", [-1, 0, 1.5, 2049])
def test_invalid_verify_limit(limit):
    with pytest.raises(ValueError, match="max_verify_tokens"):
        AttachVariableBounds({"seq_len": 2048}, max_verify_tokens=limit)


@pytest.mark.parametrize(
    "options, verify_tokens",
    [({}, 2048), ({"max_verify_tokens": 2048}, 2048), ({"max_verify_tokens": 8}, 8)],
)
def test_verify_bounds_are_function_local(options, verify_tokens):
    verify = ("batch_verify", "batch_verify_tokens", "batch_verify_to_last_hidden_states")
    other = (
        "prefill",
        "decode",
        "batch_prefill",
        "batch_decode",
        "embed",
        "get_logits",
        "batch_verify_extra",
    )
    bb = relax.BlockBuilder()
    for name in verify + other:
        x = relax.Var("x", relax.TensorType((tirx.Var("seq_len", "int64"),), "float16"))
        with bb.function(name, [x]):
            bb.emit_func_output(x)

    bounds = {"seq_len": 2048, "batch_size": 4, "total_seq_len": 4096}
    mod = AttachVariableBounds(bounds, **options)(bb.finalize())
    for name in verify + other:
        attrs = mod[name].attrs
        expected = verify_tokens if name in verify else 2048
        assert dict(attrs["tir_var_upper_bound"]) == {**bounds, "seq_len": expected}
        assert list(attrs["tir_non_negative_var"]) == ["vocab_size"]


def test_verify_logits_storage_uses_packed_token_limit():
    seq_len = tirx.Var("seq_len", "int64")
    vocab_size = tirx.Var("vocab_size", "int64")
    shape = relax.ShapeExpr([1, seq_len, vocab_size])
    x = relax.Var("x", relax.TensorType(shape, "float16"))
    bb = relax.BlockBuilder()
    with bb.function("batch_verify", [x], pure=False):
        logits = bb.emit(relax.op.builtin.alloc_tensor(shape, "float32", 0))
        bb.emit_func_output(logits)

    mod = AttachVariableBounds({"seq_len": 2048}, max_verify_tokens=8)(bb.finalize())
    mod = relax.transform.StaticPlanBlockMemory()(AttachMemoryPlanAttr()(mod))
    func = mod["batch_verify"]
    storage = func.body.blocks[0].bindings[0].value
    assert storage.op == tvm_tirx.ir.Op.get("relax.memory.alloc_storage")
    vocab_size = func.params[0].ty.shape[2]
    assert tvm_tirx.sym.Analyzer().can_prove_equal(storage.args[0].values[0], 8 * vocab_size * 4)

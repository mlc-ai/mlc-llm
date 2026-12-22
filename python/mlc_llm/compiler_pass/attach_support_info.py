"""A couple of passes that simply supportive information onto the IRModule."""

from math import lcm
from typing import Any, Dict, List, Optional  # noqa: UP035

import tvm_tirx
from tvm import relax
from tvm.relax.expr_functor import PyExprVisitor, visitor
from tvm_tirx import IRModule, tirx
from tvm_tirx.ir import Op


@tvm_tirx.transform.module_pass(opt_level=0, name="AttachVariableBounds")
class AttachVariableBounds:
    """Attach variable bounds to each Relax function, which primarily helps with memory planning."""

    def __init__(
        self,
        variable_bounds: Dict[str, int],  # noqa: UP006
        max_verify_tokens: Optional[int] = None,
    ):
        # Specifically for RWKV workloads, which contains -1 max_seq_len
        self.variable_bounds = {k: v for k, v in variable_bounds.items() if v > 0}
        self.verify_bounds = self.variable_bounds
        if max_verify_tokens is not None:
            chunk_size = self.variable_bounds.get("seq_len", 0)
            if type(max_verify_tokens) is not int or not 1 <= max_verify_tokens <= chunk_size:
                raise ValueError(
                    f"max_verify_tokens must be an integer between 1 and prefill_chunk_size "
                    f"({chunk_size}), got {max_verify_tokens}"
                )
            self.verify_bounds = {**self.variable_bounds, "seq_len": max_verify_tokens}
        self.non_negative_var = ["vocab_size"]

    def transform_module(self, mod: IRModule, _ctx: tvm_tirx.transform.PassContext) -> IRModule:
        """Entrypoint"""
        for g_var, func in mod.functions_items():
            if isinstance(func, relax.Function):
                # Verification returns a row for every packed token, unlike chunked prefill.
                bounds = self.variable_bounds
                if g_var.name_hint in (
                    "batch_verify",
                    "batch_verify_tokens",
                    "batch_verify_to_last_hidden_states",
                ):
                    bounds = self.verify_bounds
                mod[g_var] = func.with_attr("tir_var_upper_bound", bounds).with_attr(
                    "tir_non_negative_var", self.non_negative_var
                )
        return mod


@tvm_tirx.transform.module_pass(opt_level=0, name="AttachAdditionalPrimFuncs")
class AttachAdditionalPrimFuncs:
    """Attach extra TIR PrimFuncs to the IRModule"""

    def __init__(self, functions: Dict[str, tirx.Function]):  # noqa: UP006
        self.functions = functions

    def transform_module(self, mod: IRModule, _ctx: tvm_tirx.transform.PassContext) -> IRModule:
        """Entrypoint"""
        for func_name, func in self.functions.items():
            mod[func_name] = func.with_attr("global_symbol", func_name)
        return mod


@tvm_tirx.transform.module_pass(opt_level=0, name="AttachMemoryPlanAttr")
class AttachMemoryPlanAttr:
    """Attach memory planning attribute for dynamic function output planning to Relax functions."""

    def transform_module(self, mod: IRModule, _ctx: tvm_tirx.transform.PassContext) -> IRModule:
        """Entrypoint"""
        for g_var, func in mod.functions_items():
            if isinstance(func, relax.Function):
                mod[g_var] = func.with_attr("relax.memory_plan_dynamic_func_output", True)
        return mod


@tvm_tirx.transform.module_pass(opt_level=0, name="AttachCUDAGraphCaptureHints")
class AttachCUDAGraphSymbolicCaptureHints:
    """Attach CUDA graph capture hints to the IRModule"""

    def __init__(self, hints: Dict[str, List[str]]):  # noqa: UP006
        self.hints = hints

    def transform_module(self, mod: IRModule, _ctx: tvm_tirx.transform.PassContext) -> IRModule:
        """Entrypoint"""
        for g_var, func in mod.functions_items():
            func_name = g_var.name_hint
            if isinstance(func, relax.Function):
                if func_name in self.hints:
                    mod[g_var] = func.with_attr(
                        "relax.rewrite_cuda_graph.capture_symbolic_vars",
                        self.hints[func_name],
                    )

        return mod


@tvm_tirx.transform.module_pass(opt_level=0, name="AttachPipelineParallelStages")
class AttachPipelineParallelStages:
    """Attach number of pipeline stages to relax functions."""

    def __init__(self, pipeline_parallel_shards: int):
        self.pipeline_parallel_shards = pipeline_parallel_shards

    def transform_module(self, mod: IRModule, _ctx: tvm_tirx.transform.PassContext) -> IRModule:
        """Entrypoint"""
        for g_var, func in mod.functions_items():
            func_name = g_var.name_hint
            if not isinstance(func, relax.Function) or func_name not in [
                "prefill",
                "decode",
                "prefill_to_last_hidden_states",
                "decode_to_last_hidden_states",
                "batch_prefill",
                "batch_decode",
                "batch_verify",
                "batch_prefill_to_last_hidden_states",
                "batch_decode_to_last_hidden_states",
                "batch_verify_to_last_hidden_states",
            ]:
                continue
            mod[g_var] = func.with_attr("pipeline_parallel_stages", self.pipeline_parallel_shards)

        return mod


@tvm_tirx.transform.module_pass(opt_level=0, name="AttachSequenceLengthPaddingFactor")
class AttachSequenceLengthPaddingFactor:
    """Attach sequence length padding factor to the metadata"""

    def __init__(self, target: tvm_tirx.target.Target, metadata: Dict[str, Any]):  # noqa: UP006
        self.target = target
        self.metadata = metadata

    def transform_module(self, mod: IRModule, _ctx: tvm_tirx.transform.PassContext) -> IRModule:
        """Entrypoint"""

        @visitor
        class _Visitor(PyExprVisitor):
            def __init__(self, target: tvm_tirx.target.Target) -> None:
                self.padding_factor = 1
                self.target = target
                self._op_call_dps_packed = Op.get("relax.call_dps_packed")

            def run(self, mod: IRModule) -> int:
                """Entry point of the visitor."""
                # Right now we only need padding for CUDA SM100a architecture.
                # When the target is SM100a and uses cutlass gemm function,
                # the sequence length needs to be padded to multiple of 4.
                if self.target.kind.name != "cuda" or self.target.attrs.get("arch") != "sm_100a":
                    return 1

                for _, func in mod.functions_items():
                    if isinstance(func, relax.Function):
                        self.visit_expr(func)
                return self.padding_factor

            def visit_call_(self, call: relax.Call) -> None:
                super().visit_call_(call)
                if call.op != self._op_call_dps_packed:
                    return
                func_name = str(call.args[0].global_symbol)
                if func_name in [
                    "cutlass.groupwise_scaled_gemm_e4m3fn_e4m3fn",
                    "cutlass.groupwise_scaled_bmm_e4m3fn_e4m3fn",
                ]:
                    # Find the minimum common multiple of padding factor and 4
                    self.padding_factor = lcm(self.padding_factor, 4)

        # self.metadata["sequence_length_padding"] = True
        padding_factor = _Visitor(self.target).run(mod)
        if padding_factor > 1:
            self.metadata["seqlen_padding_factor"] = padding_factor
        return mod

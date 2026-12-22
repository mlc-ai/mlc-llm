"""Mixture of Experts operators"""

from functools import reduce
from typing import Literal, Optional, Tuple, Union  # noqa: UP035

import numpy as np
from tvm import te
from tvm.relax.frontend.nn import IntExpr, Tensor, op
from tvm.s_tir import script as Ts
from tvm_tirx import tirx
from tvm_tirx.script import tirx as T
from tvm_tirx.target import Target

# mypy: disable-error-code="attr-defined,name-defined"


def _moe_num_threads() -> int:
    target = Target.current()
    if target is not None and target.kind.name == "webgpu":
        return min(256, int(target.attrs.get("max_num_threads", 256)))
    return 1024


def moe_sum(x: Tensor, dim: int) -> Tensor:
    """Compute the sum of the input tensor along the given axis. It is specialized for the MoE
    case where `x.ndim == 3` and `x.shape[1] == num_experts_per_tok (which is 2)`.
    """

    if x.shape[1] == 1:
        return x.reshape(x.shape[0], x.shape[2])

    if x.ndim == 3 and x.shape[1] == 2:
        return op.tensor_expr_op(
            lambda x: te.compute(
                (x.shape[0], x.shape[2]),
                lambda i, j: x[i, 0, j] + x[i, 1, j],
                name="sum_2",
            ),
            "sum",
            args=[x],
        )
    return op.sum(x, axis=dim)


def _gating_topk_init_local_top_k(k_val, dtype, local_top_k, local_top_k_index):
    for t in range(k_val):
        T.tensor_store(local_top_k, [t], T.min_value(ty=dtype))
    for t in range(k_val):
        T.tensor_store(local_top_k_index, [t], -1)


def _gating_topk_process_value(k_val, x, local_top_k, local_top_k_index, vi, vk):
    if_frames = [
        T.if_(T.Or(local_top_k_index[i] == -1, x[vi, vk] > local_top_k[i])) for i in range(k_val)
    ]
    then_frames = [T.then_() for _ in range(k_val)]
    else_frames = [T.else_() for _ in range(k_val - 1)]
    for i in range(k_val):
        if_frames[i].__enter__()
        with then_frames[i]:
            for j in range(k_val - 1, i, -1):
                T.tensor_store(local_top_k, [j], local_top_k[j - 1])
                T.tensor_store(local_top_k_index, [j], local_top_k_index[j - 1])
            T.tensor_store(local_top_k, [i], x[vi, vk])
            T.tensor_store(local_top_k_index, [i], vk)
        if i != k_val - 1:
            else_frames[i].__enter__()

    for i in range(k_val - 1, -1, -1):
        if i != k_val - 1:
            else_frames[i].__exit__(None, None, None)
        if_frames[i].__exit__(None, None, None)


def gating_topk(scores: Tensor, k: int) -> Tuple[Tensor, Tensor]:  # noqa: UP006
    """Compute the top-k experts and their scores.

    Parameters
    ----------
    scores : Tensor
        The input tensor with shape [batch_size, num_local_experts].

    k : int
        The number of top elements to be selected, which is `num_experts_per_tok` in MoE.

    Returns
    -------
    expert_weights: Tensor
        The top-k expert scores with shape [batch_size, k].

    expert_indices: Tensor
        The top-k expert indices with shape [batch_size, k].
    """
    (batch_size, num_local_experts), dtype = scores.shape, scores.dtype
    index_dtype = "int32"

    TX = _moe_num_threads()

    def _get_topk_func(k_val: int):
        batch_size = T.dynamic("batch_size", "int64")

        @Ts.function(private=True)
        def topk_func(
            x: T.Tensor((batch_size, num_local_experts), dtype),
            out: T.Tensor((batch_size, k_val), dtype),
            out_index: T.Tensor((batch_size, k_val), index_dtype),
        ) -> None:
            T.func_attr({"tirx.noalias": True, "tirx.is_scheduled": True})
            local_top_k = Ts.sblock_alloc_tensor((k_val,), dtype=dtype, scope="local")
            local_top_k_index = Ts.sblock_alloc_tensor((k_val,), dtype=index_dtype, scope="local")
            for io in T.parallel(
                0, T.ceildiv(batch_size, TX), annotations={"thread_binding": "blockIdx.x"}
            ):
                for ii in T.parallel(0, TX, annotations={"thread_binding": "threadIdx.x"}):
                    with Ts.sblock("top_k"):
                        vi = Ts.axis.spatial(batch_size, io * TX + ii)
                        Ts.where(io * TX + ii < batch_size)
                        with Ts.sblock("init"):
                            _gating_topk_init_local_top_k(
                                k_val, dtype, local_top_k, local_top_k_index
                            )
                        for k in range(num_local_experts):
                            with Ts.sblock("update"):
                                vk = Ts.axis.remap("S", [k])
                                _gating_topk_process_value(
                                    k_val, x, local_top_k, local_top_k_index, vi, vk
                                )
                        for j in T.unroll(k_val):
                            with Ts.sblock("output"):
                                vj = Ts.axis.remap("S", [j])
                                out[vi, vj] = local_top_k[vj]
                                out_index[vi, vj] = local_top_k_index[vj]

        return topk_func

    return op.tensor_ir_op(
        _get_topk_func(k),
        f"top{k}",
        args=[scores],
        out=(
            Tensor.placeholder([batch_size, k], dtype),
            Tensor.placeholder([batch_size, k], index_dtype),
        ),
    )


def gating_softmax_topk(x: Tensor, k: int, norm_topk_prob=True) -> Tuple[Tensor, Tensor]:  # noqa: UP006
    """Compute the softmax score, choose the top-k experts, and returns selected scores.

    Parameters
    ----------
    x : Tensor
        The input tensor with shape [batch_size, num_local_experts].

    k : int
        The number of top elements to be selected, which is `num_experts_per_tok` in MoE.

    norm_topk_prob : bool
        Whether to normalize the top-k expert scores.

    Returns
    -------
    expert_weights: Tensor
        The top-k expert scores with shape [batch_size, k].

    expert_indices: Tensor
        The top-k expert indices with shape [batch_size, k].
    """
    (batch_size, num_local_experts), dtype = x.shape, x.dtype
    index_dtype = "int32"

    TX = _moe_num_threads()

    def _get_topk_softmax_norm_func(k_val: int):
        def _nested_max(local_top_k_f32):
            expr = local_top_k_f32[0]
            for i in range(1, k_val):
                expr = T.max(expr, local_top_k_f32[i])
            return expr

        def _nested_sum(local_top_k_f32, local_top_k_max):
            expr = T.exp(local_top_k_f32[0] - local_top_k_max[0])
            for i in range(1, k_val):
                expr = expr + T.exp(local_top_k_f32[i] - local_top_k_max[0])
            return expr

        batch_size = T.dynamic("batch_size", "int64")

        @Ts.function(private=True)
        def topk_softmax_norm_func(
            x: T.Tensor((batch_size, num_local_experts), dtype),
            out: T.Tensor((batch_size, k_val), dtype),
            out_index: T.Tensor((batch_size, k_val), index_dtype),
        ) -> None:
            T.func_attr({"tirx.noalias": True, "tirx.is_scheduled": True})
            local_top_k = Ts.sblock_alloc_tensor((k_val,), dtype=dtype, scope="local")
            local_top_k_index = Ts.sblock_alloc_tensor((k_val,), dtype=index_dtype, scope="local")
            local_top_k_f32 = Ts.sblock_alloc_tensor((k_val,), dtype="float32", scope="local")
            local_top_k_max = Ts.sblock_alloc_tensor((1,), dtype="float32", scope="local")
            for io in T.parallel(
                0, T.ceildiv(batch_size, TX), annotations={"thread_binding": "blockIdx.x"}
            ):
                for ii in T.parallel(0, TX, annotations={"thread_binding": "threadIdx.x"}):
                    with Ts.sblock("top_k"):
                        vi = Ts.axis.spatial(batch_size, io * TX + ii)
                        Ts.where(io * TX + ii < batch_size)
                        with Ts.sblock("init"):
                            _gating_topk_init_local_top_k(
                                k_val, dtype, local_top_k, local_top_k_index
                            )
                        for k in range(num_local_experts):
                            with Ts.sblock("update"):
                                vk = Ts.axis.remap("S", [k])
                                _gating_topk_process_value(
                                    k_val, x, local_top_k, local_top_k_index, vi, vk
                                )
                        for j in T.unroll(k_val):
                            with Ts.sblock("cast"):
                                vj = Ts.axis.remap("S", [j])
                                local_top_k_f32[vj] = T.cast(local_top_k[vj], "float32")
                        with Ts.sblock("max"):
                            local_top_k_max[0] = _nested_max(local_top_k_f32)
                        for j in T.unroll(k_val):
                            with Ts.sblock("output"):
                                vj = Ts.axis.remap("S", [j])
                                out[vi, vj] = T.cast(
                                    T.exp(local_top_k_f32[vj] - local_top_k_max[0])
                                    / _nested_sum(local_top_k_f32, local_top_k_max),
                                    dtype,
                                )
                                out_index[vi, vj] = local_top_k_index[vj]

        return topk_softmax_norm_func

    if norm_topk_prob:
        return op.tensor_ir_op(
            _get_topk_softmax_norm_func(k),
            f"top{k}_softmax",
            args=[x],
            out=(
                Tensor.placeholder([batch_size, k], dtype),
                Tensor.placeholder([batch_size, k], index_dtype),
            ),
        )

    expert_score = op.softmax(x.astype("float32"), axis=-1).astype(dtype)
    return gating_topk(expert_score, k)


def group_limited_greedy_topk(
    scores: Tensor,  # (num_tokens, num_routed_experts)
    top_k: int,
    num_routed_experts: int,
    n_group: int,
    topk_group: int,
    topk_method: Literal["group_limited_greedy", "noaux_tc"],
    num_tokens: IntExpr,
    e_score_correction_bias: Optional[Tensor],
) -> Tuple[Tensor, Tensor]:  # noqa: UP006
    """Group-limited greedy top-k expert selection.

    Parameters
    ----------
    scores : Tensor
        The input tensor with shape [num_tokens, num_routed_experts].

    top_k : int
        The number of top elements to be selected, which is `num_experts_per_tok` in MoE.

    num_routed_experts : int
        The number of routed experts.

    n_group : int
        The number of groups.

    topk_group : int
        The number of top-k groups to be selected.

    topk_method : Literal["group_limited_greedy", "noaux_tc"]
        The method to select the top-k groups.

    num_tokens : IntExpr
        The number of tokens.

    e_score_correction_bias : Optional[Tensor]
        The bias of the expert scores. Only available for "noaux_tc".

    Returns
    -------
    expert_weights : Tensor
        The top-k expert scores with shape [num_tokens, top_k].

    expert_indices : Tensor
        The top-k expert indices with shape [num_tokens, top_k].
    """
    assert scores.dtype == "float32"
    scores_for_choice = scores
    if topk_method == "noaux_tc":
        assert e_score_correction_bias is not None
        assert e_score_correction_bias.dtype == "float32"
        scores_for_choice = scores + e_score_correction_bias
    group_size = num_routed_experts // n_group
    if topk_method == "noaux_tc":
        group_scores = op.sum(
            gating_topk(
                scores_for_choice.reshape(num_tokens * n_group, group_size),
                2,
            )[0],
            axis=-1,
        ).reshape(num_tokens, n_group)
    else:
        group_scores = op.max(
            scores_for_choice.reshape(num_tokens * n_group, group_size), axis=-1
        ).reshape(num_tokens, n_group)
    group_idx = gating_topk(group_scores, topk_group)[1]  # (num_tokens, top_k_group)

    @Ts.function(private=True)
    def group_limited_mask_scores(
        scores: T.Tensor((num_tokens, num_routed_experts), scores_for_choice.dtype),
        group_idx_tir: T.Tensor((num_tokens, topk_group), group_idx.dtype),
        output: T.Tensor((num_tokens, num_routed_experts), scores_for_choice.dtype),
    ):
        T.func_attr({"tirx.noalias": True})
        for i, j, k in T.grid(num_tokens, topk_group, group_size):
            with Ts.sblock("mask_scores"):
                vi, vj, vk = Ts.axis.remap("SSS", [i, j, k])
                output[vi, group_idx_tir[vi, vj] * group_size + vk] = scores[
                    vi, group_idx_tir[vi, vj] * group_size + vk
                ]

    tmp_scores = op.tensor_ir_inplace_op(
        group_limited_mask_scores,
        "group_limited_mask_scores",
        args=[
            scores_for_choice,
            group_idx,
            op.full(
                scores_for_choice.shape,
                float(np.finfo("float32").min),
                dtype=scores_for_choice.dtype,
            ),
        ],
        inplace_indices=[2],
        out=Tensor.placeholder(scores_for_choice.shape, scores_for_choice.dtype),
    )

    expert_weights, expert_indices = gating_topk(tmp_scores, top_k)
    if topk_method == "noaux_tc":

        @Ts.function(private=True)
        def gather_scores(
            scores: T.Tensor((num_tokens, num_routed_experts), scores_for_choice.dtype),
            expert_indices_tir: T.Tensor((num_tokens, top_k), expert_indices.dtype),
            output: T.Tensor((num_tokens, top_k), scores_for_choice.dtype),
        ):
            T.func_attr({"tirx.noalias": True})
            for i, j in T.grid(num_tokens, top_k):
                with Ts.sblock("gather_scores"):
                    vi, vj = Ts.axis.remap("SS", [i, j])
                    output[vi, vj] = scores[vi, expert_indices_tir[vi, vj]]

        expert_weights = op.tensor_ir_op(
            gather_scores,
            "gather_scores",
            args=[scores, expert_indices],
            out=Tensor.placeholder((num_tokens, top_k), scores_for_choice.dtype),
        )
    return expert_weights, expert_indices


def moe_cumsum(expert_indices: Tensor, num_local_experts: int) -> Tensor:
    """An operator that returns the cumsum array in MoE.

    The input `expert_indices` of shape [batch_size, experts_per_tok] indicates the indices of
    the activated experts for each instance in a batch. This operator first converts it to
    `expert_mask`, a boolean mask with shape [batch_size, num_local_experts], and then computes
    cumsum over the transpose-then-flattened array of `expert_mask`.

    A position `(e, b)` in the result `cumsum`, where `e` is the expert id and `b` is the batch id,
    indicates a shuffling plan that moves the `b`-th instance that ensures the inputs to the `e`-th
    expert is contiguous.

    Parameters
    ----------
    expert_indices : Tensor
        The topk indices with shape [batch_size, experts_per_tok], int32, where
        `experts_per_tok` is the number of activated experts.

    num_local_experts : int
        The number of totally experts.

    Returns
    -------
    cumsum: Tensor
        The cumsum result with shape [num_local_experts * batch_size], int32.

    Example
    -------
    Suppose `batch_size` is 4, `experts_per_tok` is 2, the total number of experts is 6, and
    `expert_indices` is the 2D tensor below:

        [
            [0, 1],
            [1, 2],
            [3, 4],
            [2, 5],
        ]

    , then the `expert_mask` is a tensor of shape [batch_size, num_local_experts] below:

        [
            [1, 1, 0, 0, 0, 0],
            [0, 1, 1, 0, 0, 0],
            [0, 0, 0, 1, 1, 0],
            [0, 0, 1, 0, 0, 1],
        ]

    . The result cumsum of the transposed `expert_mask` is a flattened version of 2D tensor below:

        [
            [1, 1, 1, 1],
            [2, 3, 3, 3],
            [3, 4, 4, 5],
            [5, 5, 6, 6],
            [6, 6, 7, 7],
            [7, 7, 7, 8],
        ]
    """
    batch_size, experts_per_tok = expert_indices.shape
    expert_mask = (
        op.tensor_expr_op(
            lambda expert_indices: te.compute(
                (batch_size, num_local_experts),
                lambda i, j: tirx.expr.Select(
                    reduce(
                        tirx.Or,
                        [expert_indices[i, k] == j for k in range(experts_per_tok)],
                    ),
                    true_value=tirx.const(1, "int32"),
                    false_value=tirx.const(0, "int32"),
                ),
            ),
            "expert_mask",
            args=[expert_indices],
        )
        .permute_dims(1, 0)
        .reshape(batch_size * num_local_experts)
    )

    return op.cumsum(expert_mask, axis=0, exclusive=False, dtype="int32")


def get_indices(cumsum: Tensor, expert_indices: Tensor) -> Tuple[Tensor, Tensor]:  # noqa: UP006
    """Returns a 1D tensor of indices that represents the shuffling plan for each instance in a
    batch, so that the inputs to each experts are contiguous and the indices for reverse permutation
    (scatter) to the original order.

    If `reverse_indices[i] = (b, j)`, it means the `b`-th instance in the batch should be moved to the
    `i`-th position in shuffling, and `j` doesn not matter only meaning `expert_indices[b, j]`
    corresponds to the expert at position `i` in the shuffling plan. We also compute
    `token_indices[i] = b` so that we can use `relax.op.take` for shuffling.

    Effectively it is equivalent to the following Python code:

    .. code-block:: python

        for b in range(batch_size):
            for j in range(experts_per_tok):
                e = expert_indices[b, j]
                reverse_indices[cumsum[e * batch_size + b] - 1] = b * experts_per_tok + j
                token_indices[cumsum[e * batch_size + b] - 1

    Parameters
    ----------
    cumsum : Tensor
        A flattened 1D tensor whose original shape is [experts_per_tok, batch_size].

    expert_indices : Tensor
        The indices of the experts with shape [batch_size, experts_per_tok].

    Returns
    -------
    reverse_indices : Tensor
        The indices for scattering with shape [batch_size * experts_per_tok].

    token_indices : Tensor
        The indices for shuffling with shape [batch_size * experts_per_tok].
    """  # noqa: E501
    TX = _moe_num_threads()
    num_tokens, experts_per_tok = expert_indices.shape

    batch_size = T.dynamic("batch_size", "int32")
    cumsum_len = T.dynamic("cumsum_len", "int32")  # [experts_per_tok * batch_size]

    @Ts.function(private=True)
    def _func(
        cumsum: T.Tensor([cumsum_len], "int32"),
        expert_indices: T.Tensor([batch_size, experts_per_tok], "int32"),
        reverse_indices: T.Tensor([batch_size * experts_per_tok], "int32"),
        token_indices: T.Tensor([batch_size * experts_per_tok], "int32"),
    ):
        T.func_attr({"tirx.is_scheduled": 1, "tirx.noalias": True})
        for bj_o in T.parallel(
            0,
            T.ceildiv(batch_size * experts_per_tok, TX),
            annotations={"thread_binding": "blockIdx.x"},
        ):
            for bj_i in T.parallel(0, TX, annotations={"thread_binding": "threadIdx.x"}):
                with Ts.sblock("indices"):
                    Ts.reads(expert_indices[:, :], cumsum[:])
                    Ts.writes(reverse_indices[:], token_indices[:])
                    if bj_o * TX + bj_i < batch_size * experts_per_tok:
                        b: T.int32 = T.floordiv(bj_o * TX + bj_i, experts_per_tok)
                        j: T.int32 = T.floormod(bj_o * TX + bj_i, experts_per_tok)
                        e: T.int32 = expert_indices[b, j]
                        reverse_indices[cumsum[e * batch_size + b] - 1] = b * experts_per_tok + j
                        token_indices[cumsum[e * batch_size + b] - 1] = b

    return op.tensor_ir_op(
        _func,
        "get_indices",
        args=[cumsum, expert_indices],
        out=[Tensor.placeholder([num_tokens * experts_per_tok], "int32") for _ in range(2)],
    )


def get_indptr(
    cumsum: Tensor,
    num_local_experts: int,
    batch_size: Union[int, tirx.Var],
    inclusive: bool,
    out_dtype: str,
) -> Tensor:
    """Extract the `indptr` array from MoE cumsum array. The MoE cumsum array is a flattened tensor
    whose original shape is [num_local_experts, batch_size], and the `indptr` array is a 1D tensor
    of length `num_local_experts + 1`. The range `[indptr[i], indptr[i + 1])` indicates instances in
    the batch that corresponds to the `i`-th expert.

    Effectively, this operator is equivalent to the following numpy code:

    .. code-block:: python

        indptr = np.zeros(num_local_experts + 1, dtype=np.int32)
        indptr[0] = 0
        for i in range(1, num_local_experts + 1):
            indptr[i] = cumsum[i * batch_size - 1]
        return indptr

    Parameters
    ----------
    cumsum : Tensor
        The prefix sum of the sparse array with shape [batch_size * num_local_experts], int32.

    num_local_experts : int
        The number of experts.

    batch_size : int | tirx.Var
        The batch size. Note that the batch size here refers to `batch_size * seq_len` in MoE,
        and we name is `batch_size` for simplicity here only because the two dimensions are fused
        in Mixtral.

    inclusive : bool
        Whether to compute inclusive or exclusive prefix sum as the indptr. If `inclusive` is False,
        the 0-th element of the `indptr` array, which always equals to 0, will be omitted.

    out_dtype : str
        The output dtype.

    Returns
    -------
    indptr : Tensor
        The `indptr` array with shape [num_local_experts + 1] if `inclusive` is True, otherwise
        [num_local_experts]. The `indptr` array is of type `out_dtype`.
    """

    out_shape = [num_local_experts if inclusive else num_local_experts + 1]

    # Declared up front so that it can be referenced by the `cumsum` shape, which precedes the
    # `batch_size` scalar parameter in the signature below.
    dyn_batch_size = T.dynamic("batch_size", "int64")

    @Ts.function(private=True)
    def _func_exclusive(
        cumsum: T.Tensor([dyn_batch_size * num_local_experts], "int32"),
        batch_size: dyn_batch_size,
        indptr: T.Tensor(out_shape, out_dtype),
    ):
        T.func_attr({"tirx.noalias": True})
        for vi in T.serial(0, out_shape[0]):
            with Ts.sblock("indptr"):
                i = Ts.axis.spatial(out_shape[0], vi)
                indptr[i] = T.Select(i > 0, cumsum[i * batch_size - 1], T.int32(0))

    @Ts.function(private=True)
    def _func_inclusive(
        cumsum: T.Tensor([dyn_batch_size * num_local_experts], "int32"),
        batch_size: dyn_batch_size,
        indptr: T.Tensor(out_shape, out_dtype),
    ):
        T.func_attr({"tirx.noalias": True})
        for vi in T.serial(0, out_shape[0]):
            with Ts.sblock("indptr"):
                i = Ts.axis.spatial(out_shape[0], vi)
                indptr[i] = cumsum[(i + 1) * batch_size - 1]

    assert cumsum.ndim == 1
    return op.tensor_ir_op(
        _func_inclusive if inclusive else _func_exclusive,
        "get_expert_instance_indptr",
        args=[cumsum, batch_size],
        out=Tensor.placeholder(out_shape, out_dtype),
    )


def scatter_output(x: Tensor, indices: Tensor) -> Tensor:
    """Scatter the output of MoE experts back to the original positions.

    Parameters
    ----------
    x : Tensor
        The output of MoE experts with shape [batch_size * num_experts_per_tok, hidden_size].

    indices : Tensor
        The indices of the experts with shape [batch_size * num_experts_per_tok].

    Returns
    -------
    out : Tensor
        The output of MoE experts with shape [batch_size * num_experts_per_tok, hidden_size].
    """
    dtype = x.dtype
    _, hidden_size = x.shape

    indices_len = T.dynamic("indices_len", "int64")

    @Ts.function(private=True)
    def _func(
        x: T.Tensor([indices_len, hidden_size], dtype),
        indices: T.Tensor([indices_len], "int32"),
        out: T.Tensor([indices_len, hidden_size], dtype),
    ):
        T.func_attr({"tirx.noalias": True})
        for i in T.serial(0, indices_len):
            for j in T.serial(0, hidden_size):
                with Ts.sblock("scatter"):
                    vi, vj = Ts.axis.remap("SS", [i, j])
                    out[indices[vi], vj] = x[vi, vj]

    return op.tensor_ir_op(
        _func,
        "scatter_output",
        args=[x, indices],
        out=Tensor.placeholder(x.shape, dtype),
    )

# Copyright (c) OpenMMLab. All rights reserved.
"""Frozen KPool selection in the same numerical domain as the LM cache.

XTuner retains packed/SP ownership. Only complete pools are visible; the final
partial pool is appended as raw token IDs. No differentiable indexer is claimed.
"""
import torch

from xtuner.v1.ops.comm import gather_for_sequence_parallel
from xtuner.v1.utils.dtensor import materialize_full

from .kpool import build_pool_index, expand_pools_and_tail, pool_causal_ranges


@torch.no_grad()
def canonical_kpool_indices(indexer, hidden, q_resid, seq_ctx, gate_weight, ape):
    from lmdeploy.pytorch.backends.cuda.kpool import (
        _get_deep_gemm,
        kpool_compress_quantize_cuda,
        kpool_rotate_query_cuda,
        kpool_select_groups_cuda,
    )
    from lmdeploy.pytorch.kernels.cuda.fixed_linear import fixed_linear
    from lmdeploy.pytorch.kernels.cuda.kpool_alignment import index_key_norm
    from lmdeploy.pytorch.nn.kpool import kpool_quantize_fp8

    def weight(module):
        return materialize_full(module.weight, name="canonical_indexer.weight")

    q = fixed_linear(q_resid, weight(indexer.wq_b).to(q_resid.dtype))
    q = q.reshape(-1, indexer.index_n_heads, indexer.index_head_dim)
    key = fixed_linear(hidden, weight(indexer.wk).to(hidden.dtype))
    key = index_key_norm(
        key, weight(indexer.k_norm),
        materialize_full(indexer.k_norm.bias, name="canonical_indexer.bias"), 1e-6,
    )
    scores = fixed_linear(hidden, gate_weight.to(hidden.dtype))
    # Like the native LM indexer, head projection is FP32, not BF16 then cast.
    head = fixed_linear(hidden.float(), weight(indexer.weights_proj).float()).squeeze(0)
    key = gather_for_sequence_parallel(key.squeeze(0), dim=0, sp_mesh=seq_ctx.sequence_parallel_mesh)
    scores = gather_for_sequence_parallel(scores.squeeze(0), dim=0, sp_mesh=seq_ctx.sequence_parallel_mesh)
    pool_index = build_pool_index(seq_ctx, key.size(0), indexer.index_kpool, key.device)
    safe = pool_index.clamp(min=0)
    # Incomplete pools are never selected. Their placeholder bytes stay finite.
    pool_key, pool_scale = kpool_compress_quantize_cuda(
        key[safe], scores[safe], ape.float(), mode="extend", round_scale=True,
    )
    q, q_scale = kpool_quantize_fp8(
        kpool_rotate_query_cuda(q), block_size=indexer.index_head_dim, round_scale=True,
    )
    query_weight = head * indexer.index_n_heads**-0.5
    query_weight = query_weight * q_scale.squeeze(-1) * indexer.index_head_dim**-0.5
    starts, ends = pool_causal_ranges(seq_ctx, pool_index, q.size(0), q.device)
    results = []
    chunk_size = indexer.topk_query_chunk_size or 1024
    for start in range(0, q.size(0), chunk_size):
        part = slice(start, start + chunk_size)
        logits = _get_deep_gemm().fp8_mqa_logits(
            q[part].contiguous(), (pool_key.contiguous(), pool_scale.flatten().contiguous()),
            query_weight[part].contiguous(), starts[part].contiguous(), ends[part].contiguous(),
            clean_logits=True,
        )
        selected = kpool_select_groups_cuda(
            logits, ends[part] - starts[part], group_topk=indexer.index_topk // indexer.index_kpool,
            row_starts=starts[part], max_group_length=pool_key.size(0),
        )
        selected = torch.where(selected >= 0, selected + starts[part, None], -1)
        results.append(selected)
    selected = torch.cat(results, dim=0).unsqueeze(1)
    return expand_pools_and_tail(
        selected, pool_index.to(torch.int32), seq_ctx, index_topk=indexer.index_topk,
        index_kpool=indexer.index_kpool, always_select_tail=indexer.always_select_tail,
        alignment=indexer.alignment,
    )

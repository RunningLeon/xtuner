# Copyright (c) OpenMMLab. All rights reserved.
"""Ordered SM90 NoPE backward using bounded disjoint-query native cuDNN work.

Canonical KPool supplies unique valid KV indices per query. Replicated KV banks
prevent cross-query atomic collisions without changing native per-query GMMA.
FP32 partials are merged in logical query order and rounded only once. Temporary
storage is O(16 * KV * 512), independent of total query length. This is a scoped
reference backend, not an approved production-throughput implementation.
"""

import os

import torch
import triton
import triton.language as tl
from torch import Tensor

from .cudnn_dsa import _compact_cudnn_topk_indices


@torch.library.custom_op("sparse_mla::ordered_cudnn_backward", mutates_args=(), device_types="cuda")
def ordered_cudnn_backward(
    q: Tensor, kv: Tensor, out: Tensor, grad: Tensor, indices: Tensor, lse: Tensor, scale: float
) -> tuple[Tensor, Tensor]:
    """Return deterministic H64/D512 BF16 gradients for canonical unique KPool indices."""
    from cudnn.deepseek_sparse_attention.sparse_attention_backward._interface_sm90 import flash_attn_bwd_sm90

    if q.shape[1:] != (64, 512) or kv.shape[1:] != (1, 512) or q.dtype != torch.bfloat16:
        raise NotImplementedError("Ordered cuDNN NoPE backward requires BF16 H64/D512, kv_group=1")
    if torch.cuda.get_device_capability(q.device)[0] != 9:
        raise NotImplementedError("Ordered cuDNN NoPE backward is validated on SM90 only")
    mode = os.getenv("XTUNER_GLM53_ORDERED_DSA_CENTER", "original")
    if mode != "original":
        if mode not in ("bmm", "gather"):
            raise ValueError(f"Unknown ordered cuDNN center mode: {mode}")
        from .centered_cudnn import joint
        return joint(q.contiguous(), kv.contiguous(), indices.contiguous(), grad.contiguous(), scale, mode)
    block = 16
    n = kv.size(0)
    rounded = triton.cdiv(n, 64) * 64
    padded = torch.nn.functional.pad(kv[:, 0], (0, 0, 0, rounded - n))
    replicated = padded.repeat(block, 1)
    partial = torch.empty((1, 1, block * rounded * 512), device=q.device, dtype=torch.float32)
    total = torch.zeros((rounded, 512), device=q.device, dtype=torch.float32)
    dq = torch.empty_like(q)
    unused = torch.empty_like(replicated)
    idx, length = _compact_cudnn_topk_indices(indices[:, 0])
    sink = torch.full((64,), float("-inf"), device=q.device, dtype=torch.float32)
    offsets = torch.arange(block, device=q.device, dtype=idx.dtype)[:, None] * rounded
    for row in range(0, q.size(0), block):
        count = min(block, q.size(0) - row)
        ids = idx[row : row + count] + offsets[:count]
        flash_attn_bwd_sm90(
            q[row : row + count], replicated, out[row : row + count], grad[row : row + count],
            lse[row : row + count], attn_sink=sink, softmax_scale=scale,
            dq=dq[row : row + count], dkv=unused, dkv_accum=partial,
            topk_idxs=ids, topk_length=length[row : row + count].clone(),
        )
        _merge_query_partials[(triton.cdiv(total.numel(), 256),)](
            partial, total, total.numel(), count, 256
        )
    dkv = torch.empty_like(kv)
    _unpack_dkv[(triton.cdiv(n * 512, 256),)](total, dkv, n * 512, 256)
    return dq, dkv


@ordered_cudnn_backward.register_fake
def _(q: Tensor, kv: Tensor, out: Tensor, grad: Tensor, indices: Tensor, lse: Tensor, scale: float) -> tuple[Tensor, Tensor]:
    return torch.empty_like(q), torch.empty_like(kv)


@triton.jit
def _merge_query_partials(P, T, SIZE: tl.constexpr, COUNT: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.load(T + i, i < SIZE, other=0)
    for query in tl.static_range(COUNT):
        acc = acc + tl.load(P + query * SIZE + i, i < SIZE, other=0)
    tl.store(T + i, acc, i < SIZE)


@triton.jit
def _unpack_dkv(T, D, SIZE: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    fake = i % 512
    real = fake // 16 * 16 + fake % 16 // 4 * 2 + fake % 4 // 2 * 8 + fake % 2
    value = tl.load(T + i, i < SIZE, other=0)
    tl.store(D + i // 512 * 512 + real, value, i < SIZE)

# Copyright (c) OpenMMLab. All rights reserved.
"""NoPE shared traversal: byte invariance and independent dense FP64 VJP."""
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _equal(a: torch.Tensor, b: torch.Tensor) -> None:
    assert a.shape == b.shape and a.dtype == b.dtype and a.numel()
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


@pytest.mark.parametrize("length", [17, 65])
def test_nope_canonical_phase_and_vjp(length: int) -> None:
    from lmdeploy.pytorch.kernels.cuda.sparse_indices import canonical_sparse_indices
    from xtuner.v1.ops.sparse_mla.flash_mla_cudnn import flash_mla_cudnn_sparse_mla

    torch.manual_seed(981)
    q = (torch.randn(length, 64, 512, device="cuda", dtype=torch.bfloat16) * .2).requires_grad_()
    kv = (torch.randn(length, 1, 512, device="cuda", dtype=torch.bfloat16) * .2).requires_grad_()
    idx = torch.arange(512, device="cuda").expand(length, 1, 512).clone().int()
    idx = torch.where(idx <= torch.arange(length, device="cuda")[:, None, None], idx, -1)
    idx = canonical_sparse_indices(idx)
    out = flash_mla_cudnn_sparse_mla(q, kv, idx, .0625, 512).raw_output
    with torch.no_grad():
        _equal(out, flash_mla_cudnn_sparse_mla(q, kv, idx, .0625, 512).raw_output)
        for prefix in (1, 2, 8, 17):
            _equal(out[:prefix], flash_mla_cudnn_sparse_mla(q[:prefix], kv[:prefix], idx[:prefix], .0625, 512).raw_output)
        _equal(out.flip(0), flash_mla_cudnn_sparse_mla(q.flip(0), kv, idx.flip(0), .0625, 512).raw_output)
        # Arbitrary physical storage permutation, paired logical->physical map.
        perm = torch.randperm(length, device="cuda")
        inverse = perm.argsort()
        mapped = torch.where(idx >= 0, inverse[idx.clamp_min(0)], -1).int()
        _equal(out, flash_mla_cudnn_sparse_mla(q, kv[perm], mapped, .0625, 512).raw_output)
    rq, rk = q.detach().double().requires_grad_(), kv.detach().double().requires_grad_()
    score = torch.einsum("shd,td->sht", rq, rk[:, 0]) * .0625
    causal = torch.arange(length, device="cuda")[None, :] <= torch.arange(length, device="cuda")[:, None]
    prob = score.masked_fill(~causal[:, None, :], float("-inf")).softmax(-1)
    ref = torch.einsum("sht,td->shd", prob, rk[:, 0])
    assert (out.double() - ref).norm() / ref.norm() < .005
    up = torch.randn_like(out)
    actual = torch.autograd.grad(out, (q, kv), up)
    expected = torch.autograd.grad(ref, (rq, rk), up.double())
    for name, g, r in zip(("q", "kv"), actual, expected):
        assert torch.isfinite(g).all() and g.abs().max() > 0
        relative = (g.double() - r).norm() / r.norm()
        assert relative < .02, (name, float(relative))

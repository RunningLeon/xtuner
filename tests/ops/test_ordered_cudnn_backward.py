# Copyright (c) OpenMMLab. All rights reserved.
"""Canonical NoPE backward: repeatability, unchanged forward and independent VJP."""
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


class TestOrderedCudnnBackward:
    @pytest.mark.parametrize("n", [17, 129])
    def test_sparse_unique_indices_repeat_and_independent_vjp(self, n: int) -> None:
        if torch.cuda.get_device_capability()[0] != 9:
            pytest.skip("Ordered cuDNN backend supports SM90")
        from xtuner.v1.ops.sparse_mla.flash_mla_cudnn import flash_mla_cudnn_sparse_mla

        torch.manual_seed(8153)
        q = (torch.randn(n, 64, 512, device="cuda", dtype=torch.bfloat16) * 0.2).requires_grad_()
        kv = (torch.randn(n, 1, 512, device="cuda", dtype=torch.bfloat16) * 0.2).requires_grad_()
        row = torch.arange(n, device="cuda")
        mask = (row[None, :] <= row[:, None]) & (torch.rand(n, n, device="cuda") > 0.3)
        mask.fill_diagonal_(True)
        ids = torch.where(mask, row[None, :], -1).int()
        ids = torch.nn.functional.pad(ids, (0, (n + 127) // 128 * 128 - n), value=-1).unsqueeze(1)
        native = flash_mla_cudnn_sparse_mla(q, kv, ids, 512**-0.5, 512)
        ordered = flash_mla_cudnn_sparse_mla(q, kv, ids, 512**-0.5, 512, deterministic_backward=True)
        assert torch.equal(native.raw_output.view(torch.uint8), ordered.raw_output.view(torch.uint8))
        up = torch.randn_like(q)
        gradients = [torch.autograd.grad(ordered.raw_output, (q, kv), up, retain_graph=True) for _ in range(3)]
        for repeat in gradients[1:]:
            for expected, actual in zip(gradients[0], repeat):
                assert torch.equal(expected.contiguous().view(torch.uint8), actual.contiguous().view(torch.uint8))
        qr = q.detach().double().requires_grad_()
        kr = kv.detach()[:, 0].double().requires_grad_()
        scores = torch.einsum("thd,kd->thk", qr, kr) * 512**-0.5
        output = torch.einsum("thk,kd->thd", scores.masked_fill(~mask[:, None, :], -torch.inf).softmax(-1), kr)
        dq, dk = torch.autograd.grad(output, (qr, kr), up.double())
        for actual, expected in zip((gradients[0][0], gradients[0][1][:, 0]), (dq, dk)):
            assert torch.isfinite(actual).all()
            assert (actual.double() - expected).norm() / expected.norm() < 0.02

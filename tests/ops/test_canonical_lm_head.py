# Copyright (c) OpenMMLab. All rights reserved.
"""Canonical head spans read-only, CE eager/chunk and native RL score paths."""
import pytest
import torch

from xtuner.v1.loss.ce_loss import CELossConfig
from xtuner.v1.loss.rl_loss import LogProbConfig, TopKLogProbConfig
from xtuner.v1.module.head.lm_head import LMHead


def equal(a: torch.Tensor, b: torch.Tensor) -> None:
    assert a.numel() and a.shape == b.shape and a.dtype == b.dtype
    assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_canonical_lm_head_contexts_and_vjp() -> None:
    torch.manual_seed(921)
    head = LMHead(128, 257, bias=False, device="cuda", dtype=torch.float32)
    head.canonical_projection = True
    x = torch.randn(1, 67, 128, device="cuda", requires_grad=True)
    labels = torch.randint(0, 257, (1, 67), device="cuda")
    _, (logits, _) = head(x)
    assert logits is not None
    for size in (1, 16, 65):
        equal(head(x[:, :size])[1][0], logits[:, :size])
    reference = x.detach().double() @ head.weight.detach().double().T
    assert (logits.double() - reference).abs().max() < 3e-6
    up = torch.randn_like(logits)
    dx, dw = torch.autograd.grad(logits, (x, head.weight), up)
    assert torch.allclose(dx.double(), up.double() @ head.weight.detach().double(), atol=1e-5, rtol=1e-4)
    assert torch.allclose(dw.double(), up.flatten(0, 1).double().T @ x.detach().flatten(0, 1).double(), atol=1e-5, rtol=1e-4)
    scores = []
    for mode in ("eager", "chunk"):
        cfg = LogProbConfig(mode=mode, chunk_size=16)
        ctx = cfg.build({"shifted_labels": labels})
        score, _ = head(x, ctx)
        assert ctx.canonical_projection
        scores.append(score)
    equal(*scores)
    gradients = []
    for mode in ("eager", "chunk"):
        cfg = CELossConfig(mode=mode, chunk_size=16)
        ctx = cfg.build({"shifted_labels": labels})
        type(ctx).build_batches([ctx])
        loss, _ = head(x, ctx)
        gradients.append(torch.autograd.grad(loss, (x, head.weight)))
    for a, b in zip(*gradients):
        assert torch.isfinite(a).all() and a.abs().max() > 0
        assert torch.allclose(a, b, atol=1e-6, rtol=1e-4)
    cfg = TopKLogProbConfig(top_k=4, mode="chunk", chunk_size=16)
    ctx = cfg.build({})
    result, (ids, _) = head(x, ctx)
    equal(ids, logits.topk(4, dim=-1).indices)
    assert torch.isfinite(result).all()
    # A context reused by a native head must not retain canonical policy.
    head.canonical_projection = False
    head(x, ctx)
    assert not ctx.canonical_projection


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("canonical", [False, True])
def test_export_preserves_fp32_head(enabled: bool, canonical: bool) -> None:
    from xtuner.v1.config import FSDPConfig
    from xtuner.v1.model.base import BaseModel, XTunerBaseModelConfig

    class HeadModel(BaseModel):
        def __init__(self) -> None:
            super().__init__(XTunerBaseModelConfig())
            self.lm_head = LMHead(4, 8, bias=True, dtype=torch.float32)
            self.lm_head.canonical_projection = canonical
            self.fsdp_config = FSDPConfig(fp32_lm_head=enabled)
            # These values demonstrably lose bits when exported through BF16.
            with torch.no_grad():
                self.lm_head.weight.fill_(1.001)
                self.lm_head.bias.fill_(0.00314159)
            self._init_load_spec()

        def _model_hf_keys(self, key: str) -> list[str]:
            return [key]

    model = HeadModel()
    result = {}
    for names, values in model._get_hf_param(model._load_spec_params(), dtype=torch.bfloat16):
        result.update(zip(names, values))
    expected_dtype = torch.float32 if enabled and canonical else torch.bfloat16
    for name, value in model.named_parameters():
        assert result[name].dtype == expected_dtype
        assert torch.equal(result[name].view(torch.uint8), value.detach().to(expected_dtype).view(torch.uint8))
    # Preserving exported head bits must not force the huge head into replicated
    # parameter ownership or change upstream's native compute-only pin policy.
    assert model.precision.param_names == frozenset()

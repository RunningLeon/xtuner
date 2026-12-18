"""Bounded same-shape FP8 scale grouping preserves each exact block scale."""
import pytest
import torch
from torch import nn

from xtuner.v1.float8 import TileWiseFloat8Linear
from xtuner.v1.float8 import fsdp_utils
from xtuner.v1.float8.triton_kernels.per_block_quant_gemm import per_block_quant_torch


@pytest.mark.gpu
@pytest.mark.parametrize("staged_bf16", [False, True])
@pytest.mark.parametrize("chunk_weights", [1, 2, 100])
def test_bounded_scale_group_matches_native_quantization(monkeypatch, staged_bf16, chunk_weights):
    class LocalDTensor:
        def __init__(self, tensor):
            self._local_tensor = tensor

    monkeypatch.setattr(fsdp_utils, "DTensor", LocalDTensor)
    monkeypatch.setenv("XTUNER_RL_FP8_QUANTIZE_IN_BF16", str(int(staged_bf16)))
    module = nn.ModuleList()
    weights = []
    for i in range(7):
        raw = torch.randn(256, 512, device="cuda") if i else torch.zeros(256, 512, device="cuda")
        weight = fsdp_utils.WeightWithDynamicTilewiseFloat8CastTensor(raw, torch.float8_e4m3fn, tuple(raw.shape))
        layer = TileWiseFloat8Linear.__new__(TileWiseFloat8Linear)
        nn.Module.__init__(layer)
        layer.weight = LocalDTensor(weight)
        module.append(layer)
        weights.append(weight)
    for version in range(2):
        if version:
            for weight in weights:
                weight._tensor.add_(0.017)
        fsdp_utils.precompute_tilewise_float8_scale_for_fsdp(
            module, {}, max_stack_bytes=chunk_weights * weights[0].numel() * 4
        )
        for weight in weights:
            master = weight._tensor.bfloat16().float() if staged_bf16 else weight._tensor
            _, expected = per_block_quant_torch(master)
            assert torch.equal(weight._precomputed_scale, expected)

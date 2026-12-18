"""Native export and runtime FP8 block scales share the same zero floor."""
import pytest
import torch

from xtuner.v1.float8.float8_linear_tile_wise import weight_to_per_block_float8_dynamic
from xtuner.v1.float8.fsdp_utils import tensor_to_per_block_fp8_scales
from xtuner.v1.float8.triton_kernels.per_block_quant_gemm import per_block_quant_torch


class TestFP8ExportScales:
    @pytest.mark.parametrize("magnitude", [0.0, 1e-15, 1e-5, 1.0])
    def test_export_runtime_scale_payload_identity(self, magnitude: float) -> None:
        torch.manual_seed(67)
        weight = torch.randn(256, 256) * magnitude
        runtime = weight_to_per_block_float8_dynamic.apply(weight, torch.float8_e4m3fn, 128)
        payload, scale = per_block_quant_torch(weight)
        fsdp_scale = tensor_to_per_block_fp8_scales(weight[None], None)[0]
        assert torch.isfinite(payload.float()).all()
        assert torch.equal(payload.view(torch.uint8), runtime._data.view(torch.uint8))
        assert torch.equal(scale.view(torch.uint8), runtime._scale.view(torch.uint8))
        assert torch.equal(scale.view(torch.uint8), fsdp_scale.view(torch.uint8))

    @pytest.mark.parametrize("quantize_in_bf16", [False, True])
    def test_native_hf_export_keeps_runtime_quantization_source(
        self, monkeypatch: pytest.MonkeyPatch, quantize_in_bf16: bool
    ) -> None:
        from xtuner.v1.float8.fsdp_utils import WeightWithDynamicTilewiseFloat8CastTensor
        from xtuner.v1.model.base import BaseModel, XTunerBaseModelConfig

        class FP8Model(BaseModel):
            def __init__(self) -> None:
                super().__init__(XTunerBaseModelConfig())
                torch.manual_seed(913)
                data = torch.randn(256, 256, dtype=torch.float32) * .031
                self.weight = torch.nn.Parameter(
                    WeightWithDynamicTilewiseFloat8CastTensor(data, torch.float8_e4m3fn, (256, 256))
                )
                self._init_load_spec()

            def _model_hf_keys(self, key: str) -> list[str]:
                return [key]

        monkeypatch.setenv("XTUNER_RL_FP8_QUANTIZE_IN_BF16", "1" if quantize_in_bf16 else "0")
        model = FP8Model()
        [(names, values)] = list(model._get_hf_param(model._load_spec_params(), dtype=torch.float8_e4m3fn))
        result = dict(zip(names, values))
        source = model.weight._tensor.detach()
        if quantize_in_bf16:
            source = source.bfloat16().float()
        expected = weight_to_per_block_float8_dynamic.apply(source, torch.float8_e4m3fn, 128)
        assert torch.equal(result["weight"].view(torch.uint8), expected._data.view(torch.uint8))
        assert torch.equal(result["weight_scale_inv"].view(torch.uint8), expected._scale.view(torch.uint8))
        if not quantize_in_bf16:
            rounded = weight_to_per_block_float8_dynamic.apply(source.bfloat16(), torch.float8_e4m3fn, 128)
            assert not torch.equal(expected._data.view(torch.uint8), rounded._data.view(torch.uint8))

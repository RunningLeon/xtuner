"""KDA precision is separate from dense/expert FFN precision."""
from unittest.mock import patch

from xtuner.v1.float8.config import Float8Config, ScalingGranularity
from xtuner.v1.model.moe.glm53.glm53 import Glm53TextMoEConfig
from xtuner.v1.module.attention.kda import KDAConfig


class TestKDAFP8Policy:
    def test_default_other_models_preserved(self) -> None:
        config = KDAConfig(num_heads=4, head_dim=128)
        recipe = Float8Config(scaling_granularity_gemm=ScalingGranularity.TILEWISE)
        with patch("xtuner.v1.module.attention.kda.KimiDeltaAttention") as constructor:
            config.build(hidden_size=512, float8_cfg=recipe)
        assert constructor.call_args.kwargs["float8_cfg"] is recipe
        assert "quantize_projections" not in constructor.call_args.kwargs

    def test_glm53_excludes_all_kda_projections(self) -> None:
        config = Glm53TextMoEConfig().linear_attention
        assert config is not None and not config.quantize_projections
        recipe = Float8Config(scaling_granularity_gemm=ScalingGranularity.TILEWISE)
        with patch("xtuner.v1.module.attention.kda.KimiDeltaAttention") as constructor:
            config.build(hidden_size=4096, float8_cfg=recipe)
        assert constructor.call_args.kwargs["float8_cfg"] is None

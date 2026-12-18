import re
from typing import Literal

import torch
from pydantic import Field, computed_field
from typing_extensions import override

from xtuner.v1.model.base import (
    DEFAULT_FLOAT8_CFG,
    TorchCompileOption,
)
from xtuner.v1.model.moe.moe import BalancingLossConfig, MoEConfig, ZLossConfig, use_moe_ep_compile_cfg
from xtuner.v1.module.attention import GatedDeltaNetConfig, MHAConfig
from xtuner.v1.module.rope import RopeParametersConfig
from xtuner.v1.module.router.greedy import GreedyRouterConfig

from .qwen3vl_text import Qwen3VLTextMoE


MOE_NON_EP_COMPILE_CFG: dict[str, TorchCompileOption] = {
    "xtuner.v1.module.decoder_layer.moe_decoder_layer.MoEBlock.forward": TorchCompileOption(fullgraph=True),
    "xtuner.v1.module.decoder_layer.moe_decoder_layer.MoEDecoderLayer.forward": TorchCompileOption(fullgraph=False),
    "xtuner.v1.module.decoder_layer.moe_decoder_layer.MoEDecoderLayer._pre_moe_forward": TorchCompileOption(
        fullgraph=False
    ),
    "xtuner.v1.module.attention.mha.MultiHeadAttention.forward": TorchCompileOption(fullgraph=True),
    # TODO: GatedDeltaNet does not currently support torch.compile(full_graph=True); support will be added in the future.
    "xtuner.v1.module.attention.gated_deltanet.GatedDeltaNet.forward": TorchCompileOption(fullgraph=True),
    "xtuner.v1.module.decoder_layer.moe_decoder_layer.MoEDecoderLayer._shared_experts_forward": TorchCompileOption(
        fullgraph=True
    ),
    "xtuner.v1.module.decoder_layer.moe_decoder_layer.MoEDecoderLayer._post_moe_forward": TorchCompileOption(
        fullgraph=True
    ),
    "xtuner.v1.module.decoder_layer.dense_decoder_layer.DenseDecoderLayer.forward": TorchCompileOption(fullgraph=True),
    **DEFAULT_FLOAT8_CFG,
}

MOE_EP_COMPILE_CFG = MOE_NON_EP_COMPILE_CFG.copy()
MOE_EP_COMPILE_CFG.pop("xtuner.v1.module.decoder_layer.moe_decoder_layer.MoEDecoderLayer.forward")


class Qwen3_5_VLTextMoE(Qwen3VLTextMoE):
    def _model_hf_keys(self, key: str) -> list[str]:
        # Handle MTP parameters
        if key.startswith("mtp_block."):
            # Remove "mtp_block." prefix
            key = key.replace("mtp_block.", "", 1)

            # Handle MTP layer-specific parameters
            # xtuner: mtp_block.layers.{idx}.decoder_layer.{param}
            # HF: mtp.layers.{idx}.{param}
            key = re.sub(r"layers\.(\d+)\.decoder_layer\.", r"layers.\1.", key)

            # Handle MTP normalization layers
            # xtuner: mtp_block.layers.{idx}.enorm -> HF: mtp.pre_fc_norm_embedding
            # xtuner: mtp_block.layers.{idx}.hnorm -> HF: mtp.pre_fc_norm_hidden
            # xtuner: mtp_block.layers.{idx}.final_layernorm -> HF: mtp.norm
            # Note: Currently assuming single MTP layer (idx=0), may need adjustment for multiple layers
            if ".enorm." in key:
                key = re.sub(r"layers\.\d+\.enorm\.", "pre_fc_norm_embedding.", key)
            elif ".hnorm." in key:
                key = re.sub(r"layers\.\d+\.hnorm\.", "pre_fc_norm_hidden.", key)
            elif ".final_layernorm." in key:
                key = re.sub(r"layers\.\d+\.final_layernorm\.", "norm.", key)

            # Handle MTP projection layer
            # xtuner: mtp_block.layers.{idx}.eh_proj -> HF: mtp.fc
            if ".eh_proj." in key:
                key = re.sub(r"layers\.\d+\.eh_proj\.", "fc.", key)

            # Handle MoE-specific transformations within MTP layers
            key = re.sub(r"layers\.(\d+)\.(experts|gate|shared_experts|shared_expert_gate)", r"layers.\1.mlp.\2", key)
            key = key.replace("shared_experts", "shared_expert")

            # Handle fused weights
            n_routed_experts = self.config.n_routed_experts
            if "fused_w1w3.weight" in key:
                w1w3_keys: list[str] = []

                for i in range(n_routed_experts):
                    w1w3_keys.append(key.replace("fused_w1w3.weight", f"{i}.gate_proj.weight"))
                    w1w3_keys.append(key.replace("fused_w1w3.weight", f"{i}.up_proj.weight"))

                return [f"mtp.{key}" for key in w1w3_keys]

            elif "fused_w2.weight" in key:
                w2_keys: list[str] = []
                for i in range(n_routed_experts):
                    w2_keys.append(key.replace("fused_w2.weight", f"{i}.down_proj.weight"))
                return [f"mtp.{key}" for key in w2_keys]
            else:
                return ["mtp." + key]

        # Handle main model parameters
        if "layers" in key or "embed_tokens" in key:
            key = "model.language_model." + key

        if "layers" in key:
            key = re.sub(r"layers\.(\d+)\.(experts|gate|shared_experts|shared_expert_gate)", r"layers.\1.mlp.\2", key)
            key = key.replace("shared_experts", "shared_expert")

            layer_idx = int(re.findall(r"layers\.(\d+)\.", key)[0])
            if self.config.layers_type[layer_idx] == "linear_attention":
                key = key.replace("self_attn", "linear_attn")

        if "fused_w1w3.weight" in key:
            key = key.replace("fused_w1w3.weight", "gate_up_proj")
        elif "fused_w2.weight" in key:
            key = key.replace("fused_w2.weight", "down_proj")
        if "fused_w1w3.bias" in key:
            key = key.replace("fused_w1w3.bias", "gate_up_proj_bias")
        elif "fused_w2.bias" in key:
            key = key.replace("fused_w2.bias", "down_proj_bias")

        if key.startswith("norm."):
            return [key.replace("norm.", "model.language_model.norm.")]
        elif key.startswith("rotary_emb."):
            # FoPE has model.rotary_emb.sin_coef and model.rotary_emb.cos_coef in the safetensors
            return [key.replace("rotary_emb.", "model.language_model.rotary_emb.")]
        else:
            return [key]

    def _to_float8(self, gathered_tensor_list, name_list, runtime_is_float8_list, dtype):
        """Preserve Qwen's expert axis on both E4M3 payloads and per-expert block scales."""
        inputs = []
        shapes = {}
        for w, key, fp8 in zip(gathered_tensor_list, name_list, runtime_is_float8_list, strict=True):
            if fp8 and key.endswith((".experts.gate_up_proj", ".experts.down_proj")):
                if w.ndim != 3 or w.shape[1] % 128 or w.shape[2] % 128:
                    raise ValueError(f"Expected block-aligned [experts, N, K] for {key}, got {w.shape}")
                shapes[key] = tuple(w.shape)
                w = w.flatten(0, 1)
            inputs.append(w)
        tensors, keys = super()._to_float8(inputs, name_list, runtime_is_float8_list, dtype)
        for i, key in enumerate(keys):
            base = key.removesuffix("_scale_inv")
            if base in shapes:
                e, n, k = shapes[base]
                tensors[i] = tensors[i].reshape((e, n, k) if key == base else (e, n // 128, k // 128))
        return tensors, keys

    def hf_tensor_to_canonical(self, name: str, loaded_tensor: torch.Tensor) -> torch.Tensor:
        if "fused_w1w3.weight" in name and "mtp" not in name:
            # hf: num_experts, 2 * expert_dim, hidden_size
            # xtuner: num_experts * 2 * expert_dim, hidden_size
            # num_experts * 2 * expert_dim, hidden_size
            loaded_tensor = loaded_tensor.flatten(0, 1)

        elif "fused_w2.weight" in name and "mtp" not in name:
            # hf: num_experts, hidden_size, expert_dim
            # xtuner: num_experts * hidden_size, expert_dim
            loaded_tensor = loaded_tensor.flatten(0, 1)

        return loaded_tensor

    def param_to_safetensor(
        self,
        safetensor: torch.Tensor,
        hf_param_name: str,
    ):
        if "mtp" in hf_param_name:
            return safetensor

        assert isinstance(hf_param_name, str)
        if "gate_up_proj" in hf_param_name:
            # xtuner: num_experts * 2 * expert_dim, hidden_size
            # hf: num_experts, 2 * expert_dim, hidden_size
            num_experts = self.config.n_routed_experts
            hidden_size = safetensor.size(1)
            safetensor = safetensor.reshape(
                num_experts, -1, hidden_size
            ).contiguous()  # num_experts, 2 * expert_dim, hidden_size
        elif "down_proj" in hf_param_name and "shared_expert" not in hf_param_name:
            # xtuner: num_experts * hidden_size, expert_dim
            # hf: num_experts, hidden_size, expert_dim
            num_experts = self.config.n_routed_experts
            expert_dim = safetensor.size(1)
            safetensor = safetensor.reshape(num_experts, -1, expert_dim).contiguous()
        return safetensor

    @property
    @override
    def default_compile_cfg(self) -> dict[str, TorchCompileOption]:
        if use_moe_ep_compile_cfg(self.config):
            return MOE_EP_COMPILE_CFG
        else:
            return MOE_NON_EP_COMPILE_CFG


class Qwen3_5_VLTextMoEConfig(MoEConfig):
    with_shared_expert_gate: bool = True
    rms_norm_type: Literal["default", "zero_centered"] = "zero_centered"

    @computed_field
    def layers_type(self) -> list[Literal["full_attention", "linear_attention"]]:
        return ["linear_attention" if bool((i + 1) % 4) else "full_attention" for i in range(self.num_hidden_layers)]

    canonical_shared_gate: bool = False
    canonical_expert_ep: bool = False
    canonical_d256_attention: bool = False
    canonical_full_attn_out: bool = False
    canonical_gdn_state_v_first: bool = False
    canonical_gdn_out_proj: bool = False
    canonical_silu_norm: bool = False
    canonical_router_projection: bool = False
    canonical_head: bool = False
    canonical_offset_norm: bool = False

    def build(self) -> Qwen3_5_VLTextMoE:
        model = Qwen3_5_VLTextMoE(self)
        if self.canonical_expert_ep:
            from functools import partial

            from lmdeploy.pytorch.kernels.cuda.clamped_swiglu import fused_clamped_swiglu
            from xtuner.v1.module.decoder_layer.moe_decoder_layer import MoEDecoderLayer

            if self.ep_size <= 1:
                raise ValueError("Qwen canonical expert EP requires an EP mesh")
            for layer in model.modules():
                if isinstance(layer, MoEDecoderLayer):
                    layer.dispatcher.canonical_combine = True
                    layer.experts.moe_act = partial(fused_clamped_swiglu, limit=float("inf"))
        if self.canonical_shared_gate:
            from xtuner.v1.module.decoder_layer.moe_decoder_layer import MoEDecoderLayer
            for layer in model.modules():
                if isinstance(layer, MoEDecoderLayer) and layer.with_shared_expert_gate:
                    if not hasattr(layer.shared_expert_gate, "canonical"):
                        raise NotImplementedError("Shared gate requires a BF16 canonical-capable linear")
                    layer.shared_expert_gate.canonical = True
        if self.canonical_d256_attention:
            from xtuner.v1.module.attention.mha import MultiHeadAttention
            from xtuner.v1.ops.flash_attn.gpu import causal_d256_attention

            for module in model.modules():
                if isinstance(module, MultiHeadAttention):
                    if module.head_dim != 256 or module.with_sink or module.window_size != (-1,-1):
                        raise ValueError("Unqualified Qwen attention for canonical D256")
                    module.attn_impl_func = causal_d256_attention
        if self.canonical_full_attn_out:
            from xtuner.v1.module.attention.mha import MultiHeadAttention

            for module in model.modules():
                if isinstance(module, MultiHeadAttention):
                    if not hasattr(module.o_proj, "canonical"):
                        raise NotImplementedError("Qwen fixed full-attention output requires a canonical-capable linear")
                    module.o_proj.canonical = True
        if self.canonical_silu_norm or self.canonical_gdn_out_proj or self.canonical_gdn_state_v_first:
            from functools import partial

            from xtuner.v1.module.attention.gated_deltanet import GatedDeltaNet

            for module in model.modules():
                if isinstance(module, GatedDeltaNet):
                    module.norm.canonical_silu_norm = self.canonical_silu_norm
                    module.out_proj.canonical = self.canonical_gdn_out_proj
                    if self.canonical_gdn_state_v_first:
                        # Match the indexed LM state layout without replacing the XT autograd op.
                        from xtuner.v1.ops.fla_compat import fla_state_layout_kwargs

                        fn = module.chunk_gated_delta_rule
                        layout = (
                            {"transpose_state_layout": True}
                            if fn.__module__.startswith("xtuner.")
                            else fla_state_layout_kwargs(fn, True)
                        )
                        module.chunk_gated_delta_rule = partial(fn, **layout)
        if self.canonical_router_projection:
            from xtuner.v1.module.decoder_layer.moe_decoder_layer import MoEGate

            for module in model.modules():
                if isinstance(module, MoEGate):
                    module.canonical_projection = True
        if self.canonical_head:
            model.lm_head.canonical_projection = True
        if self.canonical_offset_norm:
            from xtuner.v1.module.rms_norm import RMSNorm
            from xtuner.v1.ops.rms_norm import canonical_zero_centered_rms_norm

            for module in model.modules():
                if isinstance(module, RMSNorm) and module.zero_centered:
                    module.rms_norm_fn = canonical_zero_centered_rms_norm
        return model


class Qwen3_5_VLTextMoE35BA3BConfig(Qwen3_5_VLTextMoEConfig):
    vocab_size: int = 248320
    max_position_embeddings: int = 262144
    # Qwen3 Model(dense and moe)'s pad_token_id is not set, so we need to set it to None.
    # If this pad_token_id is not set, the embedding module will not act specially for pad token.
    # Note: Qwen3 Model's pad_token_id may be different from Qwen tokenizer's pad_token_id.
    pad_token_id: int | None = None
    eos_token_id: int = 248044
    num_hidden_layers: int = 40
    max_window_layers: int = 40
    hidden_size: int = 2048
    intermediate_size: int = 0  # not used
    rms_norm_eps: float = 1e-6
    hidden_act: str = "silu"
    attention: MHAConfig = MHAConfig(
        with_gate=True,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=256,
        qk_norm=True,
        rms_norm_eps=1e-6,
        rms_norm_type="zero_centered",
        sliding_window=1024,
    )
    linear_attention: GatedDeltaNetConfig = GatedDeltaNetConfig(
        num_value_heads=32,
        num_key_heads=16,
        key_head_dim=128,
        value_head_dim=128,
        conv_kernel_dim=4,
        hidden_act="silu",
        rms_norm_eps=1e-6,
    )
    tie_word_embeddings: bool = False
    n_routed_experts: int = 256
    n_shared_experts: int = 1
    num_experts_per_tok: int = 8
    first_k_dense_replace: int = 0
    hidden_factor: float = 1.0
    moe_intermediate_size: int = 512
    router: GreedyRouterConfig = GreedyRouterConfig(
        scoring_func="softmax",
        norm_topk_prob=True,
        router_scaling_factor=1.0,
    )
    rope_parameters_cfg: RopeParametersConfig = Field(
        default_factory=lambda: RopeParametersConfig(
            rope_theta=10000000.0,
            rope_type="qwen3_vl",
            mrope_section=[11, 11, 10],
            partial_rotary_factor=0.25,
        )
    )
    balancing_loss_cfg: BalancingLossConfig | None = BalancingLossConfig()
    z_loss_cfg: ZLossConfig | None = None

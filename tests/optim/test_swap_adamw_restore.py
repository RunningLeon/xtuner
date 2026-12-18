"""SwapAdamW checkpoint aliases must describe the state consumed by step."""

import copy

import pytest
import torch

from xtuner.v1.optim.swap_adamw import SwapAdamW


@pytest.mark.skipif(not torch.cuda.is_available(), reason="SwapAdamW needs CUDA")
@pytest.mark.parametrize("amsgrad", [False, True])
def test_restore_keeps_cpu_moments_and_matches_continuous_adamw(amsgrad: bool) -> None:
    torch.manual_seed(142)
    original = torch.nn.Parameter(torch.randn(17, 65, device="cuda"))
    reference = torch.nn.Parameter(original.detach().clone())
    kwargs = dict(lr=0.003, betas=(0.8, 0.91), weight_decay=0.07, foreach=False, amsgrad=amsgrad)
    optimizer = SwapAdamW([original], **kwargs)
    reference_optimizer = torch.optim.AdamW([reference], **kwargs)
    for _ in range(2):
        gradient = torch.randn_like(original)
        for param, opt in ((original, optimizer), (reference, reference_optimizer)):
            param.grad = gradient.clone()
            opt.step()
    checkpoint = copy.deepcopy(optimizer.state_dict())
    restored = torch.nn.Parameter(original.detach().clone())
    resumed = SwapAdamW([restored], lr=0.1, foreach=False, amsgrad=amsgrad)
    events = []
    resumed.register_load_state_dict_pre_hook(lambda *_: events.append("pre"))
    resumed.register_load_state_dict_post_hook(lambda *_: events.append("post"))
    resumed.load_state_dict(checkpoint)
    assert events == ["pre", "post"]
    assert resumed._param_to_group_map[restored] is resumed.param_groups[0]
    for key in resumed._state_keys:
        value = resumed.state[restored][key]
        assert value is resumed._param_to_cpu_states_map[restored][key]
        if value is not None:
            assert value.device.type == "cpu" and value.is_pinned()
    gradient = torch.randn_like(original)
    for param, opt in ((original, optimizer), (reference, reference_optimizer), (restored, resumed)):
        param.grad = gradient.clone()
        opt.step()
    assert torch.equal(original, reference)
    assert torch.equal(original, restored)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="SwapAdamW needs CUDA")
def test_args_only_restore_resets_moments_and_rebinds_groups() -> None:
    param = torch.nn.Parameter(torch.ones(16, device="cuda"))
    optimizer = SwapAdamW([param], lr=0.01, foreach=False)
    param.grad = torch.ones_like(param)
    optimizer.step()
    checkpoint = optimizer.state_dict()
    checkpoint["state"] = {}
    checkpoint["param_groups"][0]["lr"] = 0.02
    optimizer.load_state_dict(checkpoint)
    assert optimizer.state[param]["exp_avg"].count_nonzero() == 0
    assert optimizer.state[param]["step"].item() == 0
    assert optimizer._param_to_group_map[param]["lr"] == 0.02


@pytest.mark.skipif(not torch.cuda.is_available(), reason="SwapAdamW needs CUDA")
@pytest.mark.parametrize("fp8_wrapper", [False, True])
def test_direct_pinned_initialization_preserves_strided_adam(fp8_wrapper: bool) -> None:
    from xtuner.v1.float8.fsdp_utils import WeightWithDynamicTilewiseFloat8CastTensor

    raw = torch.randn(128, 256, device="cuda").t()
    reference = torch.nn.Parameter(raw.clone())
    if fp8_wrapper:
        raw = WeightWithDynamicTilewiseFloat8CastTensor(raw, torch.float8_e4m3fn, tuple(raw.shape))
    param = torch.nn.Parameter(raw)
    optimizer = SwapAdamW([param], lr=0.001, foreach=False)
    expected = torch.optim.AdamW([reference], lr=0.001, foreach=False)
    for key in ("exp_avg", "exp_avg_sq"):
        state = optimizer.state[param][key]
        assert type(state) is torch.Tensor and state.device.type == "cpu" and state.is_pinned()
        assert state.stride() == param.stride() and state.count_nonzero() == 0
    for _ in range(2):
        gradient = torch.randn_like(reference)
        param.grad = gradient.clone()
        reference.grad = gradient.clone()
        optimizer.step()
        expected.step()
        actual = param._tensor if fp8_wrapper else param
        assert torch.equal(actual, reference)

"""CPU fake-dispatch checks, NOT a SparseMLA numerical comparison."""
import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from xtuner.v1.ops.sparse_mla.flash_mla_cudnn import _flash_mla_cudnn_forward


@pytest.mark.parametrize('deterministic', [False, True])
def test_nope_custom_op_forward_backward_schema(deterministic):
    # Exercise the registered custom-op/autograd ABI without pretending CPU
    # tensors can execute the CUDA-only public sparse-attention wrapper.
    with FakeTensorMode():
        q = torch.empty(17, 64, 512, dtype=torch.bfloat16, requires_grad=True)
        kv = torch.empty(65, 1, 512, dtype=torch.bfloat16, requires_grad=True)
        indices = torch.empty(17, 1, 512, dtype=torch.int32)
        out, lse, _ = _flash_mla_cudnn_forward(q, kv, indices, .0625, 512, deterministic)
        assert out.shape == q.shape and out.dtype == q.dtype
        assert lse.shape == q.shape[:-1] and lse.dtype == torch.float32
        dq, dkv = torch.autograd.grad(out.sum(), (q, kv))
        assert dq.shape == q.shape and dq.dtype == q.dtype
        assert dkv.shape == kv.shape and dkv.dtype == kv.dtype

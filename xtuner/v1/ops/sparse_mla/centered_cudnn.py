"""Isolated SM90 NoPE backward: independent row center + one native cuDNN main (dQ and dKV).
CuTe SM90 constructor/ABI adapted from NVIDIA cuDNN Frontend _interface_sm90.py:
Copyright (c) 2025, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
Copyright (c) 2026, Jerry Chen. SPDX-License-Identifier: MIT
No edits to installed cuDNN. Scope: no sink, H64/D512 BF16, canonical unique valid indices.
"""
import torch,triton,triton.language as tl
_cache={}
def native_main(q,kv,grad,lse2,center,dq,partial,ids,length,scale):
    import cutlass,cutlass.cute as cute
    from cudnn.deepseek_sparse_attention.utils.runtime import resolve_stream
    from cudnn.deepseek_sparse_attention.utils.tensor_conversion import to_cute_tensor
    from cudnn.deepseek_sparse_attention.sparse_attention_backward.dsa_bwd_sm90 import FlashAttentionDSABackwardSm90
    stream=resolve_stream(None)
    args=(q[None],kv[None,:,None],grad[None],lse2[None],center[None],dq[None],partial,ids[None],length[None])
    key=(q.device.index,ids.size(1),float(scale))
    if key not in _cache:
        src=FlashAttentionDSABackwardSm90(cutlass.BFloat16,512,512,64,tile_m=64,tile_n=64,KV_stage=1,PdS_stage=1,SdP_swapAB=False,dKV_swapAB=False,dQ_swapAB=False,num_threads=256,have_topk_length=True,max_topk=ids.size(1))
        _cache[key]=cute.compile(src,*map(to_cute_tensor,args),float(scale),stream,options='--enable-tvm-ffi')
    _cache[key](*args,float(scale),stream)
def joint(q,kv,idx,grad,scale,mode):
    from xtuner.v1.ops.sparse_mla.cudnn_dsa import _compact_cudnn_topk_indices
    from xtuner.v1.ops.sparse_mla.ordered_cudnn import _merge_query_partials,_unpack_dkv
    S,H,D=q.shape;N=len(kv);B=idx.size(-1)
    assert S>0 and N>0 and H==64 and D==512 and kv.shape[1:]==(1,D) and q.shape==grad.shape and q.dtype==kv.dtype==grad.dtype==torch.bfloat16 and idx.dtype==torch.int32 and idx.shape[:2]==(S,1)
    assert all(t.is_contiguous() for t in (q,kv,idx,grad))
    rounded=triton.cdiv(N,64)*64;block=16
    # Give each main call real rounded storage for all 64 query-stat rows. Starting at
    # a 16-row boundary remains aligned. The main reads stats for valid query rows only.
    center=torch.zeros((S+64,H),device=q.device,dtype=torch.float32);lse2=torch.full_like(center,float('inf'))
    compact,length=_compact_cudnn_topk_indices(idx[:,0])
    if mode == "gather":
        from .dsa_gather_center import stats
    else:
        from .dsa_bmm_center import stats
    stats(q,kv,compact,length,grad,scale,center,lse2)
    banks=torch.nn.functional.pad(kv[:,0],(0,0,0,rounded-N)).repeat(block,1)
    partial=torch.empty((1,1,block*rounded*D),device=q.device,dtype=torch.float32)
    total=torch.zeros((rounded,D),device=q.device,dtype=torch.float32)

    # Native producer starts at ceil(length/64)-1. Supply one addressable
    # dummy only for empty rows; their +inf LSE enforces exactly zero mass.
    launch_length=length.clamp_min(1)
    offset=torch.arange(block,device=q.device,dtype=torch.int32)[:,None]*rounded
    dq=torch.empty_like(q);dk=torch.empty_like(kv)
    for row in range(0,S,block):
        n=min(block,S-row);partial.zero_()
        # cuDNN wants length aligned to 16B. row starts at a multiple of 16.
        native_main(q[row:row+n],banks,grad[row:row+n],lse2[row:row+64],center[row:row+64],dq[row:row+n],partial,compact[row:row+n]+offset[:n],launch_length[row:row+n],scale)
        _merge_query_partials[(triton.cdiv(total.numel(),256),)](partial,total,total.numel(),n,256)
    _unpack_dkv[(triton.cdiv(N*D,256),)](total,dk,N*D,256)
    return dq,dk

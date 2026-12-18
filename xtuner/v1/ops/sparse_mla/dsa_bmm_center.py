"""Training-side alternative to indirect Triton gather+MMA: bounded, compacted batched cuBLAS.
BF16 inputs with explicit FP32 outputs; no BF16 dP/score/center round-trip.
Independent row/head domain, no TF32-enabled FP32 GEMM. Fixed 16-query workspace."""
import torch, triton
def stats(q,kv,compact,length,grad,scale,center,lse):
    # compact already holds legal indices (all padding clamped to zero). Tile
    # along selected keys as well as queries to cap memory even when topk grows.
    for row in range(0,len(q),16):
        u=grad[row:row+16];x=q[row:row+16];cnt=length[row:row+16]
        val=torch.zeros_like(x[:,:,0],dtype=torch.float32);z=torch.zeros_like(val)
        mx=torch.full_like(val,-1.e30)
        for off in range(0,compact.shape[1],256):
            ids=compact[row:row+16,off:off+256];k=kv[ids.long(),0]
            mask=torch.arange(off,off+ids.size(1),device=q.device)[None,:]<cnt[:,None]
            logits=torch.bmm(x,k.transpose(1,2),out_dtype=torch.float32)*scale
            dp=torch.bmm(u,k.transpose(1,2),out_dtype=torch.float32)
            logits.masked_fill_(~mask[:,None,:],-1.e30)
            new=torch.maximum(mx,logits.amax(-1));p=(logits-new[:,:,None]).exp_().masked_fill_(~mask[:,None,:],0)
            prev=(mx-new).exp_();z=z*prev+p.sum(-1);val=val*prev+(p*dp).sum(-1);mx=new
        den=z.clamp_min(1.)
        center[row:row+len(x)].copy_(val/den)
        lse[row:row+len(x)].copy_(torch.where(z>0,(mx+den.log())*1.4426950408889634,float('inf')))

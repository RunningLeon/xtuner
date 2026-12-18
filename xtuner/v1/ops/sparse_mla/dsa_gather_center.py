"""Indirect row mapping through framework gather, contiguous FP32-centered MMA in Triton.
One bounded workspace shared by successive 16-query blocks. No dynamic host readback."""
import torch,triton,triton.language as tl
@triton.jit
def _contig(Q,Bank,U,Counts,C,L,scale:tl.constexpr,H:tl.constexpr,B:tl.constexpr,D:tl.constexpr,CH:tl.constexpr,CK:tl.constexpr):
 r=tl.program_id(0); hh=tl.program_id(1)*CH+tl.arange(0,CH);j=tl.arange(0,CK);d=tl.arange(0,D)
 q=tl.load(Q+(r*H+hh[:,None])*D+d[None,:]);u=tl.load(U+(r*H+hh[:,None])*D+d[None,:])
 count=tl.load(Counts+r);mx=tl.full((CH,),-1.e30,tl.float32);z=tl.full((CH,),0.,tl.float32);val=tl.full((CH,),0.,tl.float32)
 for tid in range(0,tl.cdiv(count,CK)):
    ix=tid*CK+j
    k=tl.load(Bank+((r*B+ix[:,None])*D+d[None,:]),mask=ix[:,None]<B,other=0.)
    logits=tl.where(ix[None,:]<count,tl.dot(q,tl.trans(k))*scale,-1.e30)
    dp=tl.dot(u,tl.trans(k));new=tl.maximum(mx,tl.max(logits,1));p=tl.where(ix[None,:]<count,tl.exp(logits-new[:,None]),0.)
    fac=tl.exp(mx-new);val=val*fac+tl.sum(p*dp,1);z=z*fac+tl.sum(p,1);mx=new
 tl.store(C+r*H+hh,val/tl.maximum(z,1.));tl.store(L+r*H+hh,tl.where(z>0,(mx+tl.log(tl.maximum(z,1.)))*1.4426950408889634,float('inf')))
def stats(q,kv,ids,count,u,scale,center,lse):
 B=ids.size(1);H,D=q.shape[1:]
 for r in range(0,len(q),16):
    idx=ids[r:r+16];g=kv[idx.long(),0];x=q[r:r+16]
    _contig[(len(x),H//16)](x,g,u[r:r+16],count[r:r+16],center[r:r+16],lse[r:r+16],scale,H,B,D,16,32,num_warps=8,num_stages=1)

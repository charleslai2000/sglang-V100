"""Stable, single-shape private suffix launch for NCU."""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..", "python")))
from sglang.srt.layers.attention.tilelang_fa_v100._kernels_paged_decode import _decode_partial_kernel, _min_tokens_per_split

p=argparse.ArgumentParser(); p.add_argument('--suffix',type=int,default=8192);p.add_argument('--splits',type=int,default=1);p.add_argument('--block-m',type=int,default=32);p.add_argument('--threads',type=int,default=256);p.add_argument('--block-n',type=int,default=64);a=p.parse_args()
assert torch.cuda.get_device_capability()==(7,0)
rows,heads,hkv,dim,page,shared=32,16,4,128,256,8192
npref,npriv=shared//page,a.suffix//page;width=npref+npriv;npages=npref+rows*npriv+8
k=torch.randn(npages,page,hkv,dim,device='cuda',dtype=torch.float16);v=torch.randn_like(k);q=torch.randn(rows,heads,dim,device='cuda',dtype=torch.float16)
table=torch.empty(rows,width,device='cuda',dtype=torch.int32)
for r in range(rows):
 table[r,:npref]=torch.arange(npref,device='cuda',dtype=torch.int32);table[r,npref:]=torch.arange(npref+r*npriv,npref+(r+1)*npriv,device='cuda',dtype=torch.int32)
seq=torch.full((rows,),a.suffix,device='cuda',dtype=torch.int32);start=torch.full((rows,),shared,device='cuda',dtype=torch.int32);lut=torch.empty(256,device='cuda',dtype=torch.float16)
kern=_decode_partial_kernel(rows,heads,hkv,dim,page,width,npages,a.splits,a.block_m,a.block_n,a.threads,False,False,_min_tokens_per_split())
args=(q,k,v,lut,table,seq,start,dim**-0.5,1.,1.)
for _ in range(4): kern(*args)
torch.cuda.synchronize()
print({'suffix':a.suffix,'splits':a.splits,'block_m':a.block_m,'threads':a.threads,'block_n':a.block_n},flush=True)
for _ in range(8): kern(*args)
torch.cuda.synchronize()

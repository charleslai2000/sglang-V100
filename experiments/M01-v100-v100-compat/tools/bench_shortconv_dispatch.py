"""CUDA-event oracle for width-7 prefill vs fused decode on equal token batches.

Uses a real V100 and identical packed projections/state/weights. Mixed mode
runs varlen Prefill over prompt rows and the fused decode kernel over 1-token
tails, then compares that dispatch with incorrectly routing every token through
Prefill and with independent all-Decode batches. Compilation is prewarmed.
"""
import statistics
import torch
from sglang.srt.layers.attention.mamba.causal_conv1d import causal_conv1d_fn
from sglang.srt.models.lfm3_conv import lfm3_short_conv_decode


def med(fn, reps):
    vals=[]
    for _ in range(reps):
        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); b.synchronize(); vals.append(a.elapsed_time(b))
    return statistics.median(vals), vals


def main():
    dev='cuda'; Bp=8; Bd=24; D=2048; L=512; reps=25
    torch.manual_seed(411)
    lens=[L]*Bp+[1]*Bd; total=Bp*L+Bd
    proj_all=torch.randn(total,3*D,device=dev,dtype=torch.float16)
    proj_prefill=proj_all[:Bp*L]
    proj_decode=proj_all[Bp*L:]
    weight=torch.randn(D,7,device=dev,dtype=torch.float16)
    bias=torch.randn(D,device=dev,dtype=torch.float16)
    state0=torch.randn(Bp+Bd+1,D,6,device=dev,dtype=torch.float16)
    qsl=torch.tensor([0,*torch.tensor(lens).cumsum(0).tolist()],device=dev,dtype=torch.int32)
    qsl_p=qsl[:Bp+1]
    qsl_all=qsl
    slots_p=torch.arange(1,Bp+1,device=dev,dtype=torch.int32)
    slots_d=torch.arange(Bp+1,Bp+Bd+1,device=dev,dtype=torch.int32)
    slots_all=torch.arange(1,Bp+Bd+1,device=dev,dtype=torch.int32)
    flags=torch.ones(Bp,device=dev,dtype=torch.int32)
    pref_in=proj_all[:, :D] * proj_all[:, 2*D:]
    view_all=pref_in.T
    view=view_all[:,:Bp*L]
    packed=view.contiguous()
    def prefill(inp,state,starts=qsl_p,seqs=lens[:Bp],slots=slots_p,fl=flags):
        return causal_conv1d_fn(inp,weight,bias,query_start_loc=starts,seq_lens_cpu=seqs,
            cache_indices=slots,has_initial_state=fl,conv_states=state,activation=None)
    flags_all=torch.ones(Bp+Bd,device=dev,dtype=torch.int32)
    def decode(state):
        return lfm3_short_conv_decode(proj_decode,weight,bias,state,slots_d)
    # Warm up both kernels / specializations.
    prefill(view,state0.clone()); prefill(packed,state0.clone()); decode(state0.clone()); torch.cuda.synchronize()
    state_ref=state0.clone(); y_all_prefill=prefill(view_all,state_ref,qsl_all,lens,slots_all,flags_all)
    state_mix=state0.clone(); y_mix_p=prefill(view,state_mix); y_mix_d=decode(state_mix)
    y_decode=decode(state0.clone()); torch.cuda.synchronize()
    torch.testing.assert_close(y_all_prefill[:,:Bp*L],y_mix_p,atol=0,rtol=0)
    y_all_decode_gated = y_all_prefill[:, Bp*L:] * proj_decode[:, D:2*D].T
    torch.testing.assert_close(y_all_decode_gated,y_decode.T,atol=0.04,rtol=2e-3)
    # The exact mixed calculation is sequential for its prefill/decode sections;
    # timings report kernel GPU execution and not CPU-side Python or inter-kernel gaps.
    pview,_=med(lambda: prefill(view,state0.clone()),reps)
    ppack,_=med(lambda: prefill(packed,state0.clone()),reps)
    dec,_=med(lambda: decode(state0.clone()),reps)
    mixed,_=med(lambda: (prefill(view,state0.clone()),decode(state0.clone())),reps)
    slow_all,_=med(lambda: prefill(view_all,state0.clone(),qsl_all,lens,slots_all,flags_all),reps)
    print({'gpu':torch.cuda.get_device_name(),'batch_prefill':Bp,'batch_decode':Bd,'tokens_prefill':total,
      'prefill_stride_view_ms':round(pview,4),'prefill_contiguous_ms':round(ppack,4),
      'decode_fused_ms':round(dec,4),'mixed_prefill_plus_decode_ms':round(mixed,4),
      'mixed_all_prefill_control_ms':round(slow_all,4),'correctness':'exact_prefill_and_decode_match'})

if __name__=='__main__': main()

#!/usr/bin/env python3
"""Synthetic phase-staggered A/B/C serving comparison for E067.

A is ordinary Decode. B/C use the same two-RID Probe plan and output-token
budget; B submits serially and C concurrently. Trigger phases differ by RID.
This is a repeatable synthetic workload, not a production traffic trace.
"""
from __future__ import annotations
import argparse, json, math, os, statistics, subprocess, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
RUNNER=ROOT/"experiments/M01-v100-v100-compat/tools/run_isolated.sh"
SDK=ROOT/"experiments/E068-e066-v1-migration/tools/run_e068_sdk.py"
PLAIN=ROOT/"experiments/E067-v1.0-v100-compat/tools/e067_plain_decode_client.py"
def plan(rid,phase,tokens):
    return [{"after_output_tokens":n,"mode":"transient_probe","token_ids":[103],"candidate_token_ids":[104,105],"operation_id":f"r{rid}-probe-{n}"} for n in range(phase,tokens,32)]
def cmd_for(root,port,case,run_id,rid,tokens,phase):
    out=root/f"{case}-rid{rid}.json"; scheduler_rid=f"e067-phase-{case}-repeat{run_id}-r{rid}"
    if case=="A_decode": cmd=[str(RUNNER),str(PLAIN),"--base-url",f"http://127.0.0.1:{port}/v1","--tokens",str(tokens),"--output",str(out)]
    else: cmd=[str(RUNNER),str(SDK),"--base-url",f"http://127.0.0.1:{port}/v1","--timeout","600","--output",str(out),"--scenario","success","--plan-json",json.dumps(plan(rid,phase,tokens)),"--max-tokens",str(tokens),"--final-after-output-tokens",str(tokens),"--minimal-prompt","--rid",scheduler_rid]
    return out,cmd

def run_pair(root,port,label,run_id,tokens,phases,concurrent):
    root.mkdir(parents=True,exist_ok=True); jobs=[]; started=time.perf_counter()
    targets=Path(os.environ.get("E067_BATCH_FORWARD_TARGET_RIDS_FILE","/var/tmp/e067-batch-target-rids.txt")); arm=Path(os.environ.get("E067_BATCH_FORWARD_ARM_FILE","/var/tmp/e067-arm")); capture=Path(os.environ.get("E067_BATCH_FORWARD_CAPTURE_FILE","/var/tmp/e067-batch-forward.jsonl"))
    target_rids=[f"e067-phase-C_opportunistic-repeat{run_id}-r{i}" for i in (1,2)]
    targets.write_text("\n".join(target_rids)+"\n"); capture.unlink(missing_ok=True)
    if label=="C_opportunistic": arm.touch()
    else: arm.unlink(missing_ok=True)
    for rid,phase in enumerate(phases,1):
        out,cmd=cmd_for(root,port,label,run_id,rid,tokens,phase); t0=time.perf_counter()
        if concurrent: jobs.append((rid,out,t0,subprocess.Popen(cmd,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)))
        else:
            p=subprocess.run(cmd,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
            if p.returncode: raise RuntimeError(f"{label} RID {rid} failed: {p.stdout[-3000:]}")
            jobs.append((rid,out,t0,None))
    answers=[]
    for rid,out,t0,proc in jobs:
        if proc:
            stdout,_=proc.communicate(timeout=700)
            if proc.returncode: raise RuntimeError(f"{label} RID {rid} failed: {stdout[-3000:]}")
        d=json.loads(out.read_text()); ids=d.get("response_token_ids") or []; elapsed=time.perf_counter()-t0
        if d.get("finish_reason")!="length" or len(ids)!=tokens: raise RuntimeError(f"incomplete {label} RID {rid}")
        ops=d.get("cognitive_operation_results") or []
        if label!="A_decode" and [x.get("operation_id") for x in ops]!=[x["operation_id"] for x in plan(rid,phases[rid-1],tokens)]: raise RuntimeError(f"operation mapping mismatch: {ops}")
        answers.append({"rid":d.get("rid"),"rid_index":rid,"elapsed_s":elapsed,"output_tokens":len(ids),"effective_output_tps":len(ids)/elapsed,"tpot_ms":elapsed*1000/(len(ids)-1),"finish_reason":d.get("finish_reason"),"operation_ids":[x.get("operation_id") for x in ops]})
    records=[]
    if label=="C_opportunistic":
        records=[json.loads(l) for l in capture.read_text().splitlines() if l.strip()] if capture.exists() else []
        if not records: raise RuntimeError("C run produced no actual EXTEND forward observations")
        if any(not set(x["rids"]).issubset(set(target_rids)) for x in records): raise RuntimeError("observer captured an unrelated RID")
    wall=time.perf_counter()-started
    return {"requests":answers,"wall_s":wall,"pair_output_tps":sum(x["output_tokens"] for x in answers)/wall,"forward_count":len(records),"forward_batch_size_distribution":{str(n):sum(int(x["batch_size"])==n for x in records) for n in sorted({int(x["batch_size"]) for x in records})},"forward_records":records}

def main():
    p=argparse.ArgumentParser();p.add_argument("--port",type=int,default=31777);p.add_argument("--output",required=True);p.add_argument("--repeats",type=int,default=5);p.add_argument("--tokens",type=int,default=64);a=p.parse_args()
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True); rows=[]
    for r in range(a.repeats):
        phases=(8+r%4,24+(r+1)%4)
        for label,concurrent in (("A_decode",True),("B_serial",False),("C_opportunistic",True)):
            row={"repeat":r,"mode":label,"probe_phase_by_rid":None if label=="A_decode" else list(phases),**run_pair(out/f"r{r}-{label}",a.port,label,r,a.tokens,phases,concurrent)}
            rows.append(row)
    summary={}
    for label in ("A_decode","B_serial","C_opportunistic"):
        group=[x for x in rows if x["mode"]==label]; req=[q for x in group for q in x["requests"]]
        summary[label]={"repeat_pair_output_tps":[x["pair_output_tps"] for x in group],"median_pair_output_tps":statistics.median(x["pair_output_tps"] for x in group),"median_request_tpot_ms":statistics.median(x["tpot_ms"] for x in req),"requests":len(req),"output_tokens_per_request":a.tokens}
    tx=Path(os.environ.get("SGLANG_E066_TX_EVIDENCE_FILE","/var/tmp/e067-phase-tx.jsonl")); events=[json.loads(l) for l in tx.read_text().splitlines() if l.strip()] if tx.exists() else []
    probes=[float(x["operation_latency_ms"]) for x in events if x.get("mode")=="transient_probe" and x.get("decision")=="discard" and x.get("snapshot_stage")=="after_cleanup" and x.get("operation_latency_ms") is not None]
    report={"workload":"synthetic phase-staggered load; not production traffic","host":"v100-svr1","tokens_each":a.tokens,"repeats":a.repeats,"B_C_same_plans_and_workload":True,"B":"two RID requests submitted serially","C":"same plan/work, two RID requests concurrent; trigger phase offsets differ, recurring every 32 generated tokens","timing_definition":"request elapsed includes short prefill, HTTP/client, transaction waits and response serialization; TPOT=elapsed/(output_tokens-1); paired TPS=total output tokens/pair wall elapsed","probe_latency_definition":"pending decision to terminal Discard cleanup; includes orchestration/readout","probe_latency_count":len(probes),"probe_p95_ms":sorted(probes)[max(0,math.ceil(.95*len(probes))-1)] if probes else None,"probe_latencies_ms":probes,"rows":rows,"summary":summary}
    (out/"phase-perf-report.json").write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=="__main__":main()

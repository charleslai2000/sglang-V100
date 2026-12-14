#!/usr/bin/env python3
"""Synthetic phase-staggered A/B/C serving comparison for E067.

A is two ordinary Decode requests. B/C use the exact same pair of per-RID
operation plans and output-token budget; B submits requests serially, C submits
them concurrently. RID 1 and RID 2 have different Probe phases (8 vs 24 tokens,
then each repeats 32 tokens later), avoiding synchronized operation triggers.
"""
from __future__ import annotations
import argparse, json, math, os, statistics, subprocess, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RUNNER = ROOT / "experiments/M01-v100-v100-compat/tools/run_isolated.sh"
SDK = ROOT / "experiments/E068-e066-v1-migration/tools/run_e068_sdk.py"
PLAIN = ROOT / "experiments/E067-v1.0-v100-compat/tools/e067_plain_decode_client.py"

def plan(rid: int, phase: int, tokens: int):
    rows=[]
    for boundary in range(phase, tokens, 32):
        rows.append({"after_output_tokens":boundary,"mode":"transient_probe","token_ids":[103],"candidate_token_ids":[104,105],"operation_id":f"r{rid}-probe-{boundary}"})
    return rows

def cmd_for(root: Path, port: int, case: str, run_id: int, rid: int, tokens: int, phase: int):
    out=root/f"{case}-rid{rid}.json"
    scheduler_rid=f"e067-phase-{case}-repeat{run_id}-r{rid}"
    if case.startswith("A"):
        cmd=[str(RUNNER),str(PLAIN),"--base-url",f"http://127.0.0.1:{port}/v1","--tokens",str(tokens),"--output",str(out)]
    else:
        p=plan(rid,phase,tokens)
        cmd=[str(RUNNER),str(SDK),"--base-url",f"http://127.0.0.1:{port}/v1","--timeout","600","--output",str(out),"--scenario","success","--plan-json",json.dumps(p),"--max-tokens",str(tokens),"--final-after-output-tokens",str(tokens),"--minimal-prompt","--rid",scheduler_rid]
    return out,cmd

def run_pair(root,port,label,run_id,tokens,phases,concurrent):
    jobs=[]
    started=time.perf_counter()
    if label in ("B_serial", "C_opportunistic"):
        targets=Path(os.environ.get("E067_BATCH_FORWARD_TARGET_RIDS_FILE", "/var/tmp/e067-batch-target-rids.txt"))
        arm=Path(os.environ.get("E067_BATCH_FORWARD_ARM_FILE", "/var/tmp/e067-arm"))
        capture=Path(os.environ.get("E067_BATCH_FORWARD_CAPTURE_FILE", "/var/tmp/e067-batch-forward.jsonl"))
        targets.write_text("\n".join(f"e067-phase-{label}-repeat{run_id}-r{i}" for i in (1,2))+"\n")
        capture.unlink(missing_ok=True)
        arm.touch()
    for rid,phase in enumerate(phases,1):
        out,cmd=cmd_for(root,port,label,run_id,rid,tokens,phase)
        t0=time.perf_counter()
        if concurrent:
            proc=subprocess.Popen(cmd,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
            jobs.append((rid,out,t0,proc))
        else:
            p=subprocess.run(cmd,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
            if p.returncode: raise RuntimeError(f"{label} RID {rid} failed: {p.stdout[-3000:]}")
            jobs.append((rid,out,t0,None))
    answers=[]
    for rid,out,t0,proc in jobs:
        if proc:
            stdout,_=proc.communicate(timeout=700)
            if proc.returncode: raise RuntimeError(f"{label} RID {rid} failed: {stdout[-3000:]}")
        data=json.loads(out.read_text()); ids=data.get("response_token_ids") or []
        elapsed=time.perf_counter()-t0
        if data.get("finish_reason")!="length" or len(ids)!=tokens: raise RuntimeError(f"incomplete {label} RID {rid}: {data}")
        ops=data.get("cognitive_operation_results") or []
        if label.startswith(("B","C")) and [x.get("operation_id") for x in ops] != [x["operation_id"] for x in plan(rid,phases[rid-1],tokens)]: raise RuntimeError(f"operation set mismatch for {label} RID {rid}: {ops}")
        answers.append({"rid":data.get("rid"),"rid_index":rid,"elapsed_s":elapsed,"output_tokens":len(ids),"effective_output_tps":len(ids)/elapsed,"tpot_ms":elapsed*1000/max(1,len(ids)-1),"finish_reason":data.get("finish_reason"),"operation_ids":[x.get("operation_id") for x in ops]})
    return {"requests":answers,"wall_s":time.perf_counter()-started,"pair_output_tps":sum(x["output_tokens"] for x in answers)/(time.perf_counter()-started)}

def main():
    p=argparse.ArgumentParser();p.add_argument("--port",type=int,default=31777);p.add_argument("--output",required=True);p.add_argument("--repeats",type=int,default=5);p.add_argument("--tokens",type=int,default=64);a=p.parse_args()
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True);rows=[]
    for r in range(a.repeats):
        phases=(8+(r%4),24+((r+1)%4))
        for label in ("A_decode", "B_serial", "C_opportunistic"):
            (out/f"r{r}-{label}").mkdir(parents=True, exist_ok=True)
        for label,concurrent in (("A_decode",True),("B_serial",False),("C_opportunistic",True)):
            row={"repeat":r,"mode":label,"probe_phase_by_rid":list(phases) if label!="A_decode" else None,**run_pair(out/f"r{r}-{label}",a.port,label,r,a.tokens,phases,concurrent)}
            if label == "C_opportunistic":
                capture=Path(os.environ.get("E067_BATCH_FORWARD_CAPTURE_FILE", "/var/tmp/e067-batch-forward.jsonl"))
                records=[json.loads(line) for line in capture.read_text().splitlines() if line.strip()] if capture.exists() else []
                row["forward_count"] = len(records)
                row["forward_batch_size_distribution"] = {str(n):sum(int(x["batch_size"])==n for x in records) for n in sorted({int(x["batch_size"]) for x in records})}
                row["forward_records"] = records
            rows.append(row)
    summary={}
    for label in ("A_decode","B_serial","C_opportunistic"):
        group=[x for x in rows if x["mode"]==label]; per=[q for x in group for q in x["requests"]]
        summary[label]={"repeat_pair_output_tps": [x["pair_output_tps"] for x in group],"median_pair_output_tps":statistics.median(x["pair_output_tps"] for x in group),"median_request_tpot_ms":statistics.median(x["tpot_ms"] for x in per),"requests":len(per),"output_tokens_per_request":a.tokens}
    tx_path=Path(os.environ.get("SGLANG_E066_TX_EVIDENCE_FILE", "/var/tmp/e067-phase-tx.jsonl"))
    tx_rows=[json.loads(line) for line in tx_path.read_text().splitlines() if line.strip()] if tx_path.exists() else []
    op_events=[x for x in tx_rows if x.get("mode")=="transient_probe" and x.get("decision")=="discard" and x.get("snapshot_stage")=="after_cleanup" and x.get("operation_latency_ms") is not None]
    probe_latencies=[float(x["operation_latency_ms"]) for x in op_events]
    report={"workload":"synthetic representative phase-staggered load; not production trace","host":"v100-svr1","tokens_each":a.tokens,"repeats":a.repeats,"B_C_same_plans_and_workload":True,"B_submission":"two RIDs run serially","C_submission":"two RIDs run concurrently; per-RID Probe phases staggered (roughly every 32 generated tokens)","timing":"effective output TPS uses measured request wall time including short prompt prefill, HTTP/client overhead, operation pauses and serialization; TPOT=(request wall time)/(output tokens-1)","probe_p95_ms": sorted(probe_latencies)[max(0,math.ceil(.95*len(probe_latencies))-1)] if probe_latencies else None,"probe_latency_count":len(probe_latencies),"probe_latency_definition":"pending decision snapshot to terminal Discard cleanup snapshot; includes scheduler wait/readout/decision path","probe_events":probe_latencies,"rows":rows,"summary":summary}
    (out/"phase-perf-report.json").write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=="__main__":main()

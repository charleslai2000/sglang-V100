#!/usr/bin/env python3
"""Reconcile paired A/B/C load reports with scheduler transaction ledgers."""
from __future__ import annotations
import argparse, json, statistics
from collections import Counter
from pathlib import Path


def percentile(values, q):
    v=sorted(values)
    return v[max(0,min(len(v)-1,int((len(v)-1)*q+0.5)))] if v else None


def main():
    p=argparse.ArgumentParser(); p.add_argument('--run-dir',required=True); p.add_argument('--output',required=True); a=p.parse_args()
    root=Path(a.run_dir); conditions={}
    for mode in 'ABC':
        reports=[]; ledgers=[]
        for repeat in range(3):
            d=root/f'{mode}-r{repeat}'
            report_path=d/'load-report.json'
            report=json.loads(report_path.read_text())
            summary=json.loads((d/'condition-summary.json').read_text())
            report['_condition_summary']=summary
            reports.append(report)
            ledger=Path(report.get('scheduler_ledger', d/'transactions.jsonl'))
            rows=[json.loads(x) for x in ledger.read_text().splitlines() if x.strip()] if ledger.exists() else []
            ledgers.append(rows)
        repeats=[]
        for i,(report,rows) in enumerate(zip(reports,ledgers)):
            observed_ids={op for result in report['results'] for op in result.get('observed_operation_ids', [])}
            ops=[r for r in rows if r.get('operation_id') in observed_ids and r.get('snapshot_stage')=='decision' and r.get('decision')=='pending']
            batches=Counter(int(x.get('execution_batch_size',1)) for x in ops)
            reasons=Counter(x.get('ready_dispatch_reason','immediate') for x in ops)
            pending=Counter(x.get('snapshot_stage') for x in rows)
            resource=[r for r in rows if r.get('event')=='resource_peak']
            planned=report.get('planned_probe_count',0)
            observed=sum(x.get('observed_probes',0) for x in report['results'])
            lat=[float(x['probe_end_to_end_ms']) for x in ops if x.get('probe_end_to_end_ms') is not None]
            ready_sec=[float(x.get('ready_wait_seconds',0)) for x in ops]
            waits=[int(x.get('ready_wait_decode_steps',0)) for x in ops]
            expected=planned if mode!='A' else 0
            if mode!='A' and (observed!=expected or len(ops)!=expected):
                raise RuntimeError(f'{mode} repeat {i}: result/ledger coverage {observed}/{len(ops)}/{expected}')
            if mode=='A' and (planned or ops): raise RuntimeError('A must be pure Decode')
            metric=report['_condition_summary']
            repeats.append({'repeat':i,'seed':report['seed'],'effective_output_tps':metric['effective_output_tps'],
             'request_tpot_ms_mean':metric['request_tpot_ms_mean'],
             'planned_operations':planned,'observed_operations':observed,'operation_ledger_rows':len(ops),
             'batch_size_distribution':dict(batches),'dispatch_reason_distribution':dict(reasons),
             'batch_full8_rate':sum(n for size,n in batches.items() if size>=8)/len(ops) if ops else 0,
             'timeout_rate':reasons.get('timeout',0)/len(ops) if ops else 0,
             'no_decode_early_rate':sum(reasons.get(k,0) for k in ('idle','same_step'))/len(ops) if ops else 0,
             'ready_wait_steps':{'mean':statistics.fmean(waits) if waits else 0,'p50':percentile(waits,.5),'p95':percentile(waits,.95),'max':max(waits,default=0)},
             'ready_wait_ms':{'p50':percentile([x*1000 for x in ready_sec],.5),'p95':percentile([x*1000 for x in ready_sec],.95)},
             'probe_end_to_end_ms':{'p50':percentile(lat,.5),'p95':percentile(lat,.95),'max':max(lat,default=0)},
             'resource_peak':resource[-1] if resource else None,
             'resource_peak_missing':not bool(resource),
             'transaction_capacity_limit':8,'maximum_configured_wait_steps':16,
             'temporary_row_peak_observed':len({x.get('transaction_req_row') for x in ops if x.get('transaction_req_row') is not None}),
             'temporary_state_slots_observed':len({x.get('transaction_mamba_slot') for x in ops if x.get('transaction_mamba_slot') is not None})})
        tps=[r['effective_output_tps'] for r in repeats]; tpot=[r['request_tpot_ms_mean'] for r in repeats]
        conditions[mode]={'median_effective_output_tps':statistics.median(tps),'median_request_tpot_ms':statistics.median(tpot),'repeats':repeats}
    payload={'source_run_dir':str(root),'configuration':{'C':32,'T':8,'max_transaction_batch':8,'max_wait_decode_steps':16,'artificial_pending_hold_ms':0,'plans_identical_per_repeat':True},'conditions':conditions}
    Path(a.output).write_text(json.dumps(payload,indent=2)); print(json.dumps(payload,indent=2))

if __name__=='__main__': main()

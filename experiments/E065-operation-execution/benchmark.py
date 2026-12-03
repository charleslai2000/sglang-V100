#!/usr/bin/env python3
"""Run E065 A/B/C with existing V100 ForwardPassMetrics and Prometheus telemetry."""
import argparse, concurrent.futures, json, os, statistics, sys, threading, time
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT/'python'),str(ROOT/'experiments/E059-three-tier-eval/tools'),str(ROOT/'experiments/E064-reason-loop/tools')]
import harness
from telemetry import MetricsSampler, SpanCollector
import run_experiment
from sglang.srt.entrypoints.operation_protocol import parse_and_validate

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--port',type=int,required=True);ap.add_argument('--mode',choices=['A_ordinary','B_xgrammar_basic','C_xgrammar_schema'],required=True);ap.add_argument('--runs',type=int,default=1);ap.add_argument('--concurrency',type=int,choices=[1,32],default=1);ap.add_argument('--out',required=True);a=ap.parse_args()
    # Measure the same exact E065 request family with existing GPU spans and metrics.
    system=(ROOT/'experiments/prompts/system-01.md').read_text();user=(ROOT/'experiments/prompts/user-01.md').read_text()
    sample=json.loads((HERE/'operations.json').read_text())[0]
    import re
    refs=sorted(set(re.findall(r'FR-[1-9][0-9]*',user)));types={'FR-212':'CognitiveTask','FR-224':'CognitiveOperation','FR-225':'CognitiveOperation','FR-226':'CognitiveOperation','FR-227':'CognitiveOperation','FR-228':'CognitiveOperation','FR-213':'Observation'}
    from sglang.srt.entrypoints.operation_protocol import OperationExecuteRequest,build_grammar
    req=OperationExecuteRequest(operation_id='frozen-user-01',context={},output_type=sample['output_type'],root_frame_type=sample['output_type'],frames=[{'ref':r,'type':types.get(r,'Frame'),'elements':{}} for r in refs],candidate_frames=refs,allowed_frame_types=sample['allowed_frame_types'])
    grammar=None if a.mode=='A_ordinary' else build_grammar(req,include_schema_constraints=a.mode=='C_xgrammar_schema')
    port=a.port; collector=SpanCollector('ipc:///tmp/e064b-fpm').start();metrics=MetricsSampler(port).start();time.sleep(.5);start=time.monotonic();
    rid_prefix=f'e065-{a.concurrency}-{a.mode}'
    system_file=ROOT/'experiments/prompts/system-01.md';user_file=ROOT/'experiments/prompts/user-01.md'
    def send(index):
        payload={'model':'default','rid':f'{rid_prefix}-{index}','messages':[{'role':'system','content':system},{'role':'user','content':user}], 'temperature':0,'top_p':1,'max_completion_tokens':512,'repetition_penalty':1.0,'seed':6500+index,'tool_choice':'none','reasoning_effort':'none','chat_template_kwargs':{'thinking':False,'enable_thinking':False},'logprobs':True,'top_logprobs':0,'return_meta_info':True,'return_token_ids':True,'return_flat_raw_output_top_logprobs':True,'return_flat_raw_top_logprobs_b64':False}
        if grammar is not None:payload['ebnf']=grammar
        status,response,wall=run_experiment.post(f'http://127.0.0.1:{port}/v1/chat/completions',payload,900)
        choice=(response.get('choices') or [{}])[0]
        text=(choice.get('message') or {}).get('content') or ''
        try:parsed=parse_and_validate(text,req);parse_error=None
        except Exception as exc:parsed=None;parse_error=f'{type(exc).__name__}: {exc}'
        return {'status':status,'response':response,'wall_ms':wall,'raw_output':text,'output_token_ids':choice.get('response_token_ids'),'logprobs':choice.get('logprobs'),'finish_reason':choice.get('finish_reason'),'parsed':parsed,'parse_error':parse_error,'rid':payload['rid']}
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.concurrency) as pool: outcomes=list(pool.map(send,range(a.runs)))
    metrics.stop();collector.stop()
    end=time.monotonic();spans=[s for s in collector.spans if start<=s['t']<=end]
    run_path=Path(a.out+'.jsonl');run_path.parent.mkdir(parents=True,exist_ok=True)
    with run_path.open('w',encoding='utf-8') as f:
        for row in outcomes:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    report={'mode':a.mode,'concurrency':a.concurrency,'runs':a.runs,'http_statuses':[x['status'] for x in outcomes],'wall_ms':[x['wall_ms'] for x in outcomes],'parsed':sum(x['parsed'] is not None for x in outcomes),'parse_errors':[x['parse_error'] for x in outcomes],'span_count':len(spans),'gpu_ms':sum(x['gpu_ms'] for x in spans),'metrics':metrics.envelope(),'telemetry_window_s':end-start,'raw_runs':str(run_path)}
    Path(a.out+'.telemetry.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()

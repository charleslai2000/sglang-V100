#!/usr/bin/env python3
import argparse, json, time
from pathlib import Path
from openai import OpenAI
p=argparse.ArgumentParser(); p.add_argument('--base-url',required=True); p.add_argument('--tokens',type=int,required=True); p.add_argument('--timeout',type=float,default=300); p.add_argument('--output',required=True); p.add_argument('--rid'); p.add_argument('--user-text',default='x'); a=p.parse_args()
t=time.perf_counter(); response=OpenAI(base_url=a.base_url,api_key='not-required',timeout=a.timeout,max_retries=0).chat.completions.create(model='lfm3',messages=[{'role':'system','content':''},{'role':'user','content':a.user_text}],max_tokens=a.tokens,temperature=0,extra_body={'return_token_ids':True,'return_prompt_token_ids':True,**({'rid':a.rid} if a.rid else {})}); elapsed=time.perf_counter()-t
choice=response.choices[0]; ids=list(choice.response_token_ids or []); payload={'elapsed_s':elapsed,'finish_reason':choice.finish_reason,'response_token_ids':ids,'usage':response.usage.model_dump() if response.usage else None}; Path(a.output).write_text(json.dumps(payload)); print(json.dumps(payload))
if choice.finish_reason!='length' or len(ids)!=a.tokens: raise SystemExit('incomplete response')

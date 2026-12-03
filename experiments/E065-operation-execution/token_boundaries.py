#!/usr/bin/env python3
"""Align E065 completion token IDs with protocol landmark text spans."""
import json, sys
from pathlib import Path
from transformers import AutoTokenizer

ROOT=Path(__file__).resolve().parents[2]
MODEL=Path('/var/tmp/lfm3')

def main():
    tokenizer=AutoTokenizer.from_pretrained(MODEL,trust_remote_code=True)
    src=Path(sys.argv[1]);out=Path(sys.argv[2])
    rows=[]
    for line_no,line in enumerate(src.read_text().splitlines(),1):
        rec=json.loads(line);text=rec.get('raw_output','');ids=rec.get('output_token_ids') or []
        encoded=tokenizer(text,add_special_tokens=False,return_offsets_mapping=True)
        offsets=encoded['offset_mapping'];reencoded=encoded['input_ids']
        aligned=(list(reencoded)==list(ids))
        # The service emits one leading special delimiter ID omitted by standalone
        # text tokenization; record that measured offset explicitly, never shift silently.
        alignment_offset = 1 if len(ids) == len(reencoded) + 2 and ids[0] in tokenizer.all_special_ids else 0
        aligned_with_delimiter = list(ids[alignment_offset:-1]) == list(reencoded) if alignment_offset else aligned
        marks=[]
        for i,(start,end) in enumerate(offsets):
            token=text[start:end]
            if any(key in token for key in ('[FR-N',' | ','[Cognitions]','[Reasoning]','[Attitudes]','[Provenance','[Category]','[Target]','[Scoped]','[Holder]','[Retract]')):
                marks.append({'token_index':i,'char_start':start,'char_end':end,'text':token})
        rows.append({'line':line_no,'rid':rec.get('rid'),'mode':rec.get('mode'),'finish_reason':rec.get('finish_reason'),'ids_count':len(ids),'offset_count':len(offsets),'reencoded_ids_match':aligned,'service_text_ids_alignment_offset':alignment_offset,'aligned_after_delimiters':aligned_with_delimiter,'landmarks':marks})
    out.write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'records':len(rows),'all_id_aligned':all(x['aligned_after_delimiters'] for x in rows),'out':str(out)},indent=2))
if __name__=='__main__':main()

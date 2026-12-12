import json
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from sglang.srt.entrypoints.engine import Engine

MODEL_PATH = "/var/tmp/lfm3"
CASES = ("The capital of France is", "2+2 equals")


def main():
    tok = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    engine = Engine(
        model_path=MODEL_PATH,
        trust_remote_code=True,
        dtype="float16",
        attention_backend="triton",
        tp_size=1,
        max_total_tokens=4096,
        max_running_requests=1,
        max_mamba_cache_size=256,
        mem_fraction_static=0.72,
        disable_radix_cache=True,
        disable_cuda_graph=True,
        disable_prefill_cuda_graph=True,
        disable_decode_cuda_graph=True,
    )
    records = []
    try:
        for prompt in CASES:
            prompt_ids = tok(prompt, return_tensors="pt").input_ids[0].tolist()
            first = engine.generate(
                input_ids=prompt_ids,
                sampling_params={"temperature": 0, "top_p": 1, "top_k": 1, "max_new_tokens": 16},
                return_logprob=True,
                logprob_start_len=0,
                top_logprobs_num=10,
            )
            out_ids = first["output_ids"]
            forced_records = []
            for n in range(0, min(4, len(out_ids))):
                prefix = prompt_ids + out_ids[:n]
                forced = engine.generate(
                    input_ids=prefix,
                    sampling_params={"temperature": 0, "top_p": 1, "top_k": 1, "max_new_tokens": 1},
                    return_logprob=True,
                    logprob_start_len=0,
                    top_logprobs_num=10,
                )
                forced_records.append({"prefix_generated_count": n, "next_output": forced})
            records.append({"prompt": prompt, "prompt_ids": prompt_ids, "sglang": first, "forced_prefill": forced_records})
    finally:
        engine.shutdown()

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, torch_dtype=torch.float16, trust_remote_code=True
    ).to("cuda").eval()
    try:
        for record in records:
            full = record["prompt_ids"] + record["sglang"]["output_ids"]
            ids = torch.tensor([full], device="cuda")
            with torch.inference_mode():
                logits = model(input_ids=ids, use_cache=False).logits[0].float()
            rows = []
            for i in range(len(record["prompt_ids"]) - 1, min(len(full) - 1, len(record["prompt_ids"]) + 4)):
                probs = F.log_softmax(logits[i], dim=-1)
                topv, topi = probs.topk(10)
                rows.append({"context_length": i + 1, "target_id": full[i + 1], "argmax_id": int(topi[0]), "argmax_logprob": float(topv[0]), "target_logprob": float(probs[full[i + 1]]), "top10_ids": topi.cpu().tolist(), "top10_logprobs": topv.cpu().tolist()})
            record["hf_full_sequence_scores"] = rows
    finally:
        del model
        torch.cuda.empty_cache()
    print(json.dumps(records, ensure_ascii=False))


if __name__ == "__main__":
    main()

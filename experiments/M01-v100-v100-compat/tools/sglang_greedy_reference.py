import json
from sglang.srt.entrypoints.engine import Engine

MODEL_PATH = "/var/tmp/lfm3"


def main():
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
    try:
        for prompt in ("The capital of France is", "2+2 equals"):
            result = engine.generate(
                prompt=prompt,
                sampling_params={
                    "temperature": 0,
                    "top_p": 1,
                    "top_k": 1,
                    "max_new_tokens": 16,
                },
                return_logprob=True,
                logprob_start_len=0,
                top_logprobs_num=0,
            )
            print(json.dumps({"prompt": prompt, "result": result}, ensure_ascii=False))
    finally:
        engine.shutdown()


if __name__ == "__main__":
    main()

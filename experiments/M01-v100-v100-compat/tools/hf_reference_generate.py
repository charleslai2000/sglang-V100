import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_path = "/var/tmp/lfm3"
torch.manual_seed(1234)
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.float16,
    trust_remote_code=True,
).to("cuda").eval()
for text in (
    "The capital of France is",
    "2+2 equals",
):
    input_ids = tokenizer(text, return_tensors="pt").input_ids.to("cuda")
    with torch.inference_mode():
        out = model.generate(
            input_ids,
            do_sample=False,
            repetition_penalty=1.0,
            max_new_tokens=16,
            use_cache=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    new_ids = out[0, input_ids.shape[1] :].tolist()
    print(
        json.dumps(
            {
                "prompt": text,
                "prompt_ids": input_ids[0].tolist(),
                "new_ids": new_ids,
                "text": tokenizer.decode(new_ids),
            },
            ensure_ascii=False,
        )
    )

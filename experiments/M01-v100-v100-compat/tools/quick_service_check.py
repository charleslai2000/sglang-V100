import json
import os
import time
import urllib.error
import urllib.request

BASE = os.environ.get("SGLANG_BASE_URL", "http://127.0.0.1:31067")
MODEL = "lfm3-v1-v100"


def get(path):
    with urllib.request.urlopen(BASE + path, timeout=30) as response:
        return response.status, response.read().decode()


def chat(text, max_tokens=96):
    body = json.dumps(
        {
            "model": MODEL,
            "messages": [{"role": "user", "content": text}],
            "max_tokens": max_tokens,
            "temperature": 0,
            "top_p": 1,
        }
    ).encode()
    request = urllib.request.Request(
        BASE + "/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            result = json.loads(response.read())
    except urllib.error.HTTPError as exc:
        raise RuntimeError(exc.read().decode()) from exc
    elapsed = time.perf_counter() - start
    choice = result["choices"][0]
    print(
        json.dumps(
            {
                "prompt": text,
                "seconds": elapsed,
                "completion_tokens": result["usage"]["completion_tokens"],
                "finish_reason": choice["finish_reason"],
                "content": choice["message"]["content"],
            },
            ensure_ascii=False,
        )
    )
    return elapsed, result


if __name__ == "__main__":
    try:
        print("health", get("/health"))
    except urllib.error.HTTPError as e:
        print("health_status", e.code, e.read().decode())
    print("model", get("/get_model_info")[0])
    a = chat("What is 2+2? Answer with one short sentence.")
    b = chat("State your answer in one sentence: the capital of France is")
    print("MEASURED_SECONDS", a[0], b[0])

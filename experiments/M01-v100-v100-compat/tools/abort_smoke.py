import json
import threading
import time
import urllib.request

BASE = "http://127.0.0.1:31068"
RID = f"e067-abort-{time.time_ns()}"
state = {"first_chunk": None, "error": None}


def stream_request():
    payload = {
        "rid": RID,
        "text": "Write a detailed essay about the history of the Roman Empire.",
        "sampling_params": {"temperature": 0, "max_new_tokens": 4096},
        "stream": True,
    }
    request = urllib.request.Request(
        BASE + "/generate",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            state["first_chunk"] = response.readline().decode(errors="replace")
            # Continue reading to observe the server's terminal stream response.
            state["remaining"] = response.read().decode(errors="replace")[-2000:]
    except Exception as exc:
        state["error"] = repr(exc)


thread = threading.Thread(target=stream_request, daemon=True)
thread.start()
for _ in range(120):
    if state["first_chunk"] is not None or state["error"]:
        break
    time.sleep(0.1)
if state["first_chunk"] is None:
    raise RuntimeError(f"request did not stream: {state}")
abort = urllib.request.Request(
    BASE + "/abort_request",
    data=json.dumps({"rid": RID}).encode(),
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(abort, timeout=30) as response:
    abort_status = response.status
thread.join(timeout=60)
print(
    json.dumps(
        {
            "rid": RID,
            "first_chunk": state["first_chunk"],
            "abort_status": abort_status,
            "thread_alive_after_60s": thread.is_alive(),
            "stream_error": state["error"],
            "stream_tail": state.get("remaining", "")[-1000:],
        },
        ensure_ascii=False,
    )
)
if abort_status != 200:
    raise SystemExit(1)

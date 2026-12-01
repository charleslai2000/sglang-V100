"""E064 telemetry: server-side forward spans + /metrics sampler.

Same sources the rest of the harness uses (ForwardPassMetrics over ZMQ IPC and
the Prometheus endpoint), with the metric set widened to the HiCache lifecycle
counters so the four ledgers (compute / token / capacity / time) can be joined
per run. Nothing here touches model or kernel behaviour.
"""

import threading
import time

import zmq

from sglang.srt.observability.forward_pass_metrics import decode

METRIC_KEYS = (
    # occupancy and scheduling
    "sglang:num_running_reqs",
    "sglang:num_queue_reqs",
    "sglang:token_usage",
    "sglang:is_cuda_graph",
    "sglang:cuda_graph_passes_total",
    # device KV
    "sglang:num_used_tokens",
    "sglang:kv_used_tokens",
    "sglang:kv_evictable_tokens",
    "sglang:full_token_usage",
    "sglang:swa_token_usage",
    "sglang:swa_evictable_tokens",
    "sglang:mamba_usage",
    "sglang:mamba_evictable_tokens",
    "sglang:cache_hit_rate",
    "sglang:evicted_tokens_total",
    "sglang:eviction_duration_seconds",
    # host tier
    "sglang:hicache_host_used_tokens",
    "sglang:hicache_host_total_tokens",
    "sglang:hicache_host_mamba_used_states",
    "sglang:hicache_host_mamba_total_states",
    "sglang:hicache_backup_tokens_total",
    "sglang:hicache_backup_bytes_total",
    "sglang:hicache_backup_duration_seconds",
    "sglang:hicache_backup_dropped_tokens_total",
    "sglang:hicache_dropped_tokens_total",
    # storage tier
    "sglang:prefetched_tokens_total",
    "sglang:storage_prefetch_hit_tokens_total",
    "sglang:storage_prefetch_unfulfilled_tokens_total",
    "sglang:storage_prefetch_deferred_tokens_total",
    "sglang:prefetch_bandwidth",
    "sglang:prefetch_pgs",
    # streaming sessions
    "sglang:num_streaming_sessions",
    "sglang:streaming_session_held_tokens",
)


class MetricsSampler:
    """Poll /metrics during a window; gauges keep an envelope, counters a delta."""

    def __init__(self, port, interval=0.25):
        self.port = port
        self.interval = interval
        self.samples = []
        self._stop = False
        self._thread = None

    def _run(self):
        from harness import metrics

        while not self._stop:
            try:
                values = metrics(self.port)
            except Exception:  # noqa: BLE001 - a scrape may race shutdown
                values = {}
            sample = {}
            for key, value in values.items():
                base = key.split("{", 1)[0]
                if base in METRIC_KEYS:
                    sample[base] = value
            if sample:
                self.samples.append(sample)
            time.sleep(self.interval)

    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._stop = True
        if self._thread:
            self._thread.join(timeout=5)

    def envelope(self):
        out = {}
        for key in METRIC_KEYS:
            values = [s[key] for s in self.samples if key in s]
            if not values:
                continue
            if key.endswith("_total"):
                out[key] = {
                    "n": len(values),
                    "first": values[0],
                    "last": values[-1],
                    "delta": values[-1] - values[0],
                }
            else:
                out[key] = {
                    "n": len(values),
                    "mean": round(sum(values) / len(values), 4),
                    "max": max(values),
                    "min": min(values),
                }
        return out


class SpanCollector:
    """One ForwardPassMetrics message per forward (GPU time + batch shape)."""

    def __init__(self, endpoint):
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.SUB)
        self.socket.setsockopt(zmq.SUBSCRIBE, b"")
        self.socket.setsockopt(zmq.RCVTIMEO, 50)
        self.socket.connect(endpoint + ".0")
        self.spans = []
        self._stop = False
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop:
            try:
                _, _, payload = self.socket.recv_multipart()
            except zmq.Again:
                continue
            message = decode(payload)
            scheduled = message.scheduled_requests
            if (
                scheduled.num_prefill_requests == 0
                and scheduled.num_decode_requests == 0
            ):
                continue
            self.spans.append(
                {
                    "t": time.monotonic(),
                    "counter_id": message.counter_id,
                    "gpu_ms": round(message.wall_time * 1000.0, 3),
                    "prefill_reqs": scheduled.num_prefill_requests,
                    "prefill_tokens": scheduled.sum_prefill_tokens,
                    "decode_reqs": scheduled.num_decode_requests,
                    "decode_kv_tokens": scheduled.sum_decode_kv_tokens,
                    "queued_prefill": message.queued_requests.num_prefill_requests,
                    "queued_decode": message.queued_requests.num_decode_requests,
                }
            )

    def start(self):
        self._thread.start()
        time.sleep(1.0)
        return self

    def stop(self):
        self._stop = True
        self._thread.join(timeout=5)
        self.socket.close(linger=0)
        self.context.term()

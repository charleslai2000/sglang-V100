# E058 — Micro-Extend Attention（1–10 token）

基线 `c84d702989`（E057）。资源与生产配置不变：`--mem-fraction-static 0.82
--max-mamba-cache-size 2048 --swa-full-tokens-ratio 0.2 --hicache-host-memory-fraction 0.2
--page-size 256`，FULL 654,080 / SWA 130,816 / conv 2,048，峰值 15,217 MiB。

## 结论

1. **E057 曾把 `max_extend_len <= 10` 排除在 TileLang 之外**，这类请求仍走 Triton，
   在 32K 热前缀上每次 TTFT ≈ 1.0 s。本轮让 micro-extend 也走 TileLang 分派后，
   **32K 热前缀 5–10 token 追加：1,017 ms → 95 ms（10.8×）**，4K：171 → 76 ms（2.3×），
   16K：531 → 84 ms（6.4×）。
2. **Grouped split-KV（`_kernels_paged_verify` + `linear_verify=True`）已完整接线并验收**，
   但端到端与"普通 TileLang paged 内核"打平（0.87–1.08×，噪声内），因此
   **默认不启用**（`SGLANG_TL_VERIFY=0`）：它作为 kernel 快 2–7 倍，却只是 75–260 ms
   请求里的 1–4 ms，且启动要多花约 45 s JIT。
3. 剩余瓶颈已不在 attention：热 micro-extend 的 trace 显示 **GPU 空闲 58%**，
   host 派发 608 ms；kernel 侧 decode attention 26.9%、GEMM 23.8%、prefill 19.0%。

## 实现

`python/sglang/srt/layers/attention/triton_backend.py`

- `_tl_dispatch_blocker()` 返回拒绝原因字符串（`window`/`spec`/`custom-mask`/…），
  `SGLANG_TL_PREFILL_DEBUG=1` 时逐层打印，调试分派不再靠猜。
- 分派**只看单请求最大 extend 长度** `forward_metadata.max_extend_len`，不看批次均值：
  - `> 10` → `_tl_prefill_forward`（E057 长 prefill 路径，bucket 1/2/4/8/16/32）；
  - `<= 10` 且 `SGLANG_TL_VERIFY=1` → `_tl_verify_forward`（grouped split-KV）；
  - `<= 10` 且默认 → `_tl_prefill_forward`（普通 paged 内核，同样按 bucket 分派）。
- 两条路径共用同一份 per-forward metadata（页表宽度 144、`qsl`/`seq`/`pref` padding、
  bucket），**每层用 `pool.get_kv_buffer(layer.layer_id)` 取自己的 KV** 并构造零拷贝四维
  view（`get_kv_buffer` 内部 `_wait_for_layer` 保留异步恢复等待）。
- split-KV 参数沿用已有算法：`block_N=64`、`threads=256`、`min_tokens_per_split=128`、
  `max_splits=ceil(80/(bucket*heads_kv*gqa_ctas))`（LFM3 即 `ceil(80/(bucket*4))`），
  FP32 LSE 合并、causal mask、padding 行零长由 kernel 自身保证。
- 未触碰 Scheduler、Conv State、SWA 路径。

## 正确性

**Kernel 级**（`tools/tl_verify_oracle.py`，FP32 Reference，page=256、D128、GQA 16/4，
非页对齐前缀 300/511/777/1024/1300/2048/4096/6000，变长批次）：

| batch | extend | 前缀 | max\|Δref\| | max\|Δ普通TL\| | 阈值 | 结果 |
|---|---|---|---|---|---|---|
| 1 | [1] | 300 | 1.8e-4 | 2.4e-4 | 6.9e-3 | PASS |
| 1 | [10] | 777 | 1.1e-4 | 1.2e-4 | 5.2e-3 | PASS |
| 1 | [5] | 4096 | 4e-5 | 6e-5 | 2.3e-3 | PASS |
| 2 | [1,10] | 300,1024 | 1.3e-4 | 2.4e-4 | 7.1e-3 | PASS |
| 4 | [10,5,1,8] | 777…4096 | 1.1e-4 | 1.2e-4 | 5.0e-3 | PASS |
| 8 | [1,2,3,4,5,8,10,7] | 300…6000 | 1.6e-4 | 2.4e-4 | 6.3e-3 | PASS |

最坏用掉阈值的 2.6%。

**模型级**（4K 前缀 + 5/8/10 token，`tools/e058_probe.py`）：三路径 greedy 16 token
**逐 token 完全一致**；首 token 相对概率偏差 5e-5 / 6.5e-4 / 3.7e-4，16 token
mean\|Δlogprob\| 0.0026–0.0046；同模式重复执行自噪声 **0.0**（确定性）。

**候选概率**（`/v1/score`，`tools/e058_score.py`）：6 个候选 label mass 相对偏差
0.9%–1.3%（候选本身是 1e-6 量级尾部）；argmax 仅在两个相差 0.26% 的候选间翻转，
其余一致。

**缓存一致性**：36 个热前缀单元格全部 `cached_tokens == prefix`、
`prompt_tokens == prefix + extend`（例：4106 = 4096 + 10）。

## 三路径性能（L1 常驻热前缀，TTFT，ms）

`tools/e058_hot.py`；Triton = `SGLANG_TL_PREFILL=0`，普通 TileLang =
`SGLANG_TL_PREFILL=1 SGLANG_TL_VERIFY=0`（默认），split-KV = `... SGLANG_TL_VERIFY=1`。

| prefix | ext | bs | Triton | 普通 TL | split-KV | 默认/Triton |
|---|---|---|---|---|---|---|
| 4K | 5 | 1 | 171.1 | 78.6 | 75.4 | 2.18× |
| 4K | 10 | 8 | 636.3 | 185.1 | 175.2 | 3.44× |
| 16K | 5 | 1 | 530.9 | 86.0 | 84.1 | 6.17× |
| 16K | 10 | 8 | 2171.7 | 189.4 | 188.5 | 11.5× |
| 32K | 5 | 1 | 1016.6 | 95.4 | 93.6 | 10.7× |
| 32K | 10 | 8 | 3273.7 | 258.3 | 264.4 | 12.7× |

全 36 格：普通 TL 相对 Triton **2.0×–13.8×**；split-KV 相对普通 TL **0.87×–1.08×**（噪声）。

**Kernel 级**（`tools/tl_verify_bench.py`，同数据同 shape，µs）：

| prefix | ext | bs | Triton | 普通 TL | split-KV |
|---|---|---|---|---|---|
| 4K | 10 | 1 | 18,973 | 806 | 287 |
| 16K | 10 | 1 | 74,027 | 1,789 | 339 |
| 32K | 10 | 1 | 147,171 | 2,983 | 426 |
| 32K | 10 | 8 | 532,697 | 5,515 | 4,095 |

## 热 micro-extend trace（4× 热请求：4K/32K 交替，各 8 个 decode token）

`evidence/e058_budget_hot.json`，trace 生成方式：`/start_profile` → 4 次热请求 →
`/stop_profile` → `benchmark/perf_telemetry/op_budget.py`。

| 项 | 值 |
|---|---|
| envelope | 1.003 s |
| GPU busy / idle | **41.9% / 583 ms（58%）** |
| host 派发 | 608 ms |
| `attn.decode_kernel` | 113.5 ms (26.9%)，308 次 |
| `gemm.cutlass` | 100.5 ms (23.8%)，1,132 次 |
| `attn.prefill_kernel`（含 micro-extend） | 80.3 ms (19.0%)，20 次 |
| `gemv` | 62.4 ms (14.8%) |
| `elementwise` / `norm` | 30.8 / 13.2 ms |

**剩余瓶颈**：请求被 host 派发与 decode 路径支配（GPU 空转 58%），micro-extend
已不是瓶颈；继续压 TTFT 需要减少每步 launch 数或合并 gemv/elementwise，而不是再改
attention 内核。

## 复现

```bash
# 默认（推荐）：micro-extend 走普通 TileLang paged 内核
SGLANG_TL_PREFILL=1 python -m sglang.launch_server ... --page-size 256
# A/B：0=纯 Triton，SGLANG_TL_VERIFY=1=grouped split-KV
SGLANG_TL_PREFILL=0 ...
SGLANG_TL_PREFILL=1 SGLANG_TL_VERIFY=1 ...

python tools/e058_hot.py <label> <port>          # 3 prefix × 3 ext × 4 batch
python tools/e058_probe.py <label> <port> 4096   # greedy/logprob 三路径
python tools/e058_score.py <label> <port>        # /v1/score 候选概率
python tools/tl_verify_oracle.py                 # FP32 reference 对拍
python tools/tl_verify_bench.py                  # kernel 级三路径计时
```

## 未做

- SWA 层仍走 Triton（窗口语义未验证，E057 起即如此）。
- Decode / Target-Verify 路径未改。
- bs > 8 的 micro-extend 未单独测（bucket 表到 8；更大批次按 16/32 bucket 走普通内核）。

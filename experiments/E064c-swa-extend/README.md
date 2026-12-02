# E064-C 滑动窗口 Extend 快速路径（SWA Extend fast path）

## 问题

E064-B 的窗口分解显示：全热服务里 5 个 sliding-attention（SWA）层的 extend
前向占 extend 窗口内核时间的 70%（`attn.prefill_triton`），其中 **1-token
微 extend 每层 10.4 ms**，而同一批层在 decode 里只要 0.12 ms——同一件注意力
计算，只是因为走了通用 extend 内核（整段前缀 + 新 KV 全部物化）而慢了 80 倍。

同时 32K/50% b32 纯 decode 约有 1/3 的请求丢失私有后缀（`cached 0.83`），
需要定位是哪一路（FULL / SWA / Conv+Mamba）把匹配边界截断。

## 方法

### 1. 窗口 rail（1-token 与分块两条路径）

`TritonAttnBackend.forward_extend` 在写入本轮 KV 之后：

* **1-token extend**：为每个新 token 建一行窗口索引（最近 `min(seq, 256)`
  个 slot，含当前 token），复用 decode 的 split-KV 内核
  （`decode_attention_fwd`），工作缓冲跨层复用。
* **多 token extend**：把窗口 rail 变成 TileLang paged kernel 的页表：
  rail 起点按页对齐，只物化「窗口 + 新 KV」需要的页（分块 2048 时约 10 页，
  而整段上下文要 128 页），rail 内前缀重基址为 `pref - start`。
  内核的 `sliding_window_size` 保持 `window - 1`，即 256 个 key = HF 语义。

两者都保留 EXTEND ForwardMode、不改 Scheduler、不改 KV 所有权；不满足条件
（SWA 池/FP16/causal/无 sinks/无 spec/无 host lens）时返回原 Triton 路径。

### 2. 关键修正（都是为了不让快速路径变成新瓶颈）

| 缺陷 | 后果 | 修正 |
|---|---|---|
| `req_to_token` 用批内序号索引 | 读到全 0 行 → 全 0 输出 | 用 `req_pool_indices` 映射 |
| 每次调用 `pin_memory=True` 新分配 | 每次 page-lock + 流同步（6–18 ms/前向） | 复用 pinned 暂存缓冲 |
| paged kernel 按 `batch` 编译 | 每个新 bs 一次编译（≈15 s）落进服务步 | batch 分桶 (1,2,4,8,16,32) + 首次编译一次预热 |
| 页表宽度随 extend 长度变化 | 每个新宽度一次编译 | 固定宽度 = 窗口页 + 一块页 + 1 |
| 矩形 gather 用 ragged 视图 | `view(bs,width)` 崩溃 | 列裁剪矩形 gather + 页对齐校验 |

### 3. 缓存匹配截断定位

`SGLANG_E064C_TRACE_CACHE=1` 在 `unified_radix_cache.py` 记录 insert
（各组件 clamp、有效长度、页对齐长度、捐出 checkpoint）与 match
（`dev/full/host/swa_host` 命中、`swa_branching_seqlen`、
`mamba_branching_seqlen`、best node），按 rid 汇总
（`tools/cache_trace.py`）。

## 正确性

* 单测：`test/registered/unit/layers/attention/test_swa_extend_fast_path.py`
  （18 例，CPU）：rail 逐 token、互不重叠、窗口长度 = `min(seq,256)`、
  前缀重基址、页表只覆盖窗口、分桶、阻断条件。
* 逐层数值 A/B：`SGLANG_TL_SWA_EXTEND_VERIFY=1` 同时跑参考内核与快速路径，
  按层比较 `max|Δ|`（见 results.md）。
* 端到端：三层（L1/L2/L3）同一工作负载的 cached/重算账目一致。

## 结果

见 `results.md`。E064-D 的独立验收、根因和边界保留结果记录在
`E064d-cache-boundary.md`。

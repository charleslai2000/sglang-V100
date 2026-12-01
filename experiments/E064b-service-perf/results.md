# E064-B 结果：基础服务性能

基线 `b1c172f01a`。所有数字来自本机单卡 V100-SXM2-16GB、FP16、E054 冻结配置
（`mem-fraction-static 0.82`、page 256、FULL 654,080 tokens、CUDA Graph、
`SGLANG_TL_PREFILL/DECODE/SHARED_DECODE` 全开），b32、实际上下文 16K/32K、
共享前缀 50%/75%。

## 1. 结论

1. **纯 Decode（b32，历史全命中）**：16K/50% 19.58 ms/步（1410 tok/s）、16K/75%
   15.43 ms/步（1707）、32K/75% 21.60 ms/步（1258）。每步 796 个内核、GPU 98.4% 忙，
   **Decode 已经饱和，没有空闲可捡**；预算里最大三项是私有后缀注意力 9.47 ms
   （43.8%）、GEMM 6.03 ms（27.9%，其中 LM Head 0.67 ms = 3.1%）、共享前缀注意力
   3.08 ms（14.3%）。
2. **全热服务（c32，每轮 0 新输入）**：1139–1347 tok/s（16K）、906–964（32K/75%）。
   它的时间不在 Decode 上，而在 **1-token 微 Extend：每前向 79–97 ms 窗口，其中只有
   74 ms 是内核，而 5 个滑动窗口层用 Triton extend 内核吃掉 52 ms（70%）**，
   单层 10.4 ms、grid=(8,16)、占用率 20%——同一批层的 decode 内核只要 0.12 ms。
   这是当前最大的单点浪费。
3. **稳态轮换（c32，每轮 256–1024 新 token）**：383–456 tok/s（16K）、358（32K/75%）。
   瓶颈是分块 Extend 本身（310–342 ms/前向，GPU 64.8% 忙、forward 内 35% 空闲）。
4. **Extend 元数据优化**：页表 gather + host 侧 padding 计划把每前向上下文构建从
   **3.26–3.47 ms / 2 次 device 同步** 降到 **0.55 ms / 0 次**（−84%）；交付层面
   只在延迟敏感的短轮路径可分辨：bs=1、每轮 32 新 token、16K 历史时 Extend 窗口
   55.92 → 54.90 ms（**−1.0 ms / −1.8%**）；吞吐形状上均为噪声内（中位 +0.3%）。
5. **三层缓存增量成本**：16K/50% 下 L1/L2/L3 的每前向 Decode 时间完全一致
   （19.58/19.58/19.59 ms），吞吐差在 ±1% 内；L3 由于 store 复用了前缀，
   warm 反而快 1.2%。
6. **私有后缀 Attention 的硬件证据（NCU，b32/32K）**：DRAM 33.5%、SM 20.1%、
   HMMA 张量管线 9.9%、L1TEX 50.4%、L2 11.8%、活跃 warp 20.7%、
   `waves_per_multiprocessor 0.80`、104 寄存器/线程。把所有行指向同一页后
   DRAM 掉到 0.01%、耗时 7.13 → 5.86 ms：**这个内核既不是带宽瓶颈也不是算力瓶颈，
   而是"网格不足一波 + M 维 4 行塞进 32 行 tile"**。下一轮降耗要加并行度
   （M 维打包多请求/多层、调整 split 或 block_m），不是提带宽。
7. **发现一个基准陷阱（已量化，未在 P3.3 修）**：32K/50%、b32 时混合缓存无法同时
   钉住 32 条私有后缀——10–11 行丢后缀，重提交时各重算 16,384 token
   （cached 0.83–0.86，147,456 token 重算）。b8 相同形状 0 重算；32K/75% b32 0 重算。
   与 KV 容量（`mem-fraction 0.82/0.86`）、mamba 池（2048/4096）、预热波大小
   （8/32）、重复提交（4 轮）都无关；donation 探针显示 32 条请求都成功捐出
   32,768-token 检查点，所以丢失发生在匹配侧而不是插入侧。

## 2. 基准修正

E061 的构造被完整复用（同一条公共前缀只算一次、每行独有后缀、先 warm 后计时），
并补上三项可核验的口径：

| 项 | 校验方式 | 结果 |
|---|---|---|
| 实际上下文 | 客户端每请求 `prompt_tokens` | 16,385 / 32,769（目标 +1），warm/rotate 每轮递增 |
| 物理共享 | `/metrics` `kv_used_tokens` 对 `batch × ctx` | 16K/50% 0.531、16K/75% 0.289、32K/50% 0.523、32K/75% 0.281（= 1 − 共享比） |
| 缓存命中 | 客户端 `cached_tokens / prompt_tokens` | 16K 0.9998–0.9999、32K/75% 0.9855–1.0、32K/50% 0.8593（见 §7） |
| 账目三分 | 发送 / 新 prefill / 历史重算 | rotate 发送 586,855、新 prefill 62,663（= 发送，重算 0）；decode 重算 = `新 prefill − 1×行数` |

两处测量陷阱已修掉，写进 `bench.py`：

- 会话首轮 prompt 长度恰好等于已 warm 长度时，服务端会重算最后一个 chunk
  （8,192 prompt → cached 6,144），所以首轮带 8 个新 token（生产请求总带新输入）。
- 纯 Decode 行必须用 `--decode-fresh 1`，否则「纯 Decode」里混进成段 prefill。

## 3. 三个负载的实测

### 3.1 纯 Decode（b32，`--decode-fresh 1`，输出 8,192 token）

| 形状 | cached | 新 prefill | 重算 | Decode ms/步 | tok/s | GPU 忙 |
|---|---|---|---|---|---|---|
| 16K/50% | 0.9999 | 32 | 0 | **19.58** | 1410–1425 | 94–100% |
| 16K/75% | 0.9999 | 32 | 0 | **15.43** | 1707–1736 | 92–100% |
| 32K/50% | 0.8593 | 147,488 | 147,456 | **29.98** | 199（含 32 s prefill） | 98% |
| 32K/75% | 1.0000 | 32 | 0 | **21.60** | 1258–1264 | 92% |

32K/50% 的 tok/s 不是纯 Decode：wall 41.1 s 里 32.3 s 是那 10 行的重算 prefill。
纯 Decode 成本看 ms/步（29.98），它和 32K/75% 的 21.60 一起说明 32K 下每步的
注意力随上下文线性增长，而 16K 到 32K 的增幅（19.58 → 29.98，+53%）超过
2 倍的 KV（因 32K/50% 每行有 32K 全上下文，16K/50% 只有 16K）。

### 3.2 全热服务（c32 streaming session，每轮 0 新输入，4 轮）

| 形状 | cached | 重算 | tok/s | 微 Extend 窗口 | 微 Extend 内核 | Decode ms/步 |
|---|---|---|---|---|---|---|
| 16K/50% | 0.9998 | 0 | **1139–1154** | 79.3 ms（bs 6.4） | 见 §4.2 | 19.64 |
| 16K/75% | 0.9998 | 0 | **1334–1347** | 75.8 ms（bs 6.1） | | 15.50 |
| 32K/50% | 0.9610 | 0（16.4 万 token 已在 warm 阶段重算） | **164–178** | 88.4 ms（bs 6.2） | | 30.02 |
| 32K/75% | 0.9999 | 0 | **906–964** | 98.9 ms（bs 5.8） | | 23.17 |

每轮 `cached = prompt − 1`（252/252 轮），即服务端只算 1 个 logit token。
**这个负载的成本结构是"每轮一个微 Extend + 少量 Decode 步"**：16K/50% 的
1585 ms 微 Extend 对 4949 ms Decode，而微 Extend 只推进 1 个 token/请求。

### 3.3 稳态轮换（c32，每轮 256–1024 新 token，4 轮）

| 形状 | 发送 token | 新 prefill | 重算 | tok/s | Extend 窗口 | Extend ms/前向 | GPU 忙 |
|---|---|---|---|---|---|---|---|
| 16K/50% | 586,855 | 62,663 | 0 | **429** | 14.0 s / 21.4 s | 342 | 98.1% |
| 16K/75% | 586,855 | 62,663 | 0 | **456** | 12.6 s / 17.9 s | 313 | 96.5% |
| 32K/50% | 1,111,143 | 242,887 | 0 | **127** | 55.3 s / 64.3 s | 423 | 98.5% |
| 32K/75% | 1,111,143 | 62,663 | 0 | **358** | 15.8 s / 22.9 s | 393 | 96.7% |

`新 prefill = 发送`，重算为 0：轮换负载下所有历史都命中，新增输入就是客户端发的量。
这条是"分离历史重算 / 真实新输入 / 有效输出"的直接验证。

## 4. 精细时间预算

### 4.1 纯 Decode（32K/75%，Trace 24 步，`evidence/profiles/traces/`）

窗口 21.95 ms/步，内核合计 21.60 ms → **GPU 98.4% 忙**，796 个内核/步，
宿主标注 8.5–9.5 ms/步（被上一步的 GPU 工作掩盖）。

| 成分 | ms/步 | 占比 |
|---|---|---|
| 私有后缀 Decode（TileLang `main_kernel`，6 层） | **9.47** | 43.8% |
| GEMM（cutlass + volta） | **6.03** | 27.9% |
| 　其中 LM Head（每步最长 GEMM） | 0.667 | 3.1% |
| 共享前缀 Decode（`shared_prefix_kernel`，6 层） | **3.08** | 14.3% |
| 滑动窗口层 Decode（`_fwd_grouped_kernel_stage1`，5 层） | 0.60 | 2.8% |
| elementwise / copy / cat | 0.63 | 2.9% |
| RMSNorm | 0.40 | 1.9% |
| 短卷积（13 层） | 0.10 | 0.4% |
| 其他 | 0.13 | 0.6% |

LM Head 的 0.667 ms 与理论吻合（32×65,536×2,048×2 = 8.6 GFLOP，约 13 TFLOP/s 有效），
所以它已接近该形状的下限，不是可捡的收益。

### 4.2 微 Extend（16K/50% 全热 Trace，5 个 Extend 窗口）

Extend 窗口合计 504.7 ms，其中内核 327.3 ms → **GPU 64.8% 忙，窗口内 35% 空闲**。

| 窗口 | 全窗口 | 内核 | 其中 SWA 层 Triton | 其中 FULL 层 TileLang | 其中 GEMM |
|---|---|---|---|---|---|
| bs=1, 1 token | 71.3 ms | 34.3 ms | **20.2 ms**（5 层） | 7.5 ms（6 层） | 2.9 ms |
| bs=8, 1 token/请求 | 110.0 ms | 74.3 ms | **52.0 ms**（5 层） | 14.9 ms（6 层） | 5.5 ms |

- SWA 层在 extend 里走 Triton `_fwd_kernel`：**10.4 ms/层**，`grid=(8,16,1)`、
  256 线程、32 KB 共享内存、占用率 20%、寄存器 32。
- 同一批层在 Decode 里走 `_fwd_grouped_kernel_stage1`：**0.12 ms/层**（32 请求）。
- 用 `SGLANG_E064B_DEBUG_EXTEND=1` 逐层核对过：SWA 层确实只读窗口
  （`kv_lens=[255]×bs`），FULL 层读全量（`kv_lens=[16519]×bs`）。所以 10.4 ms
  不是"读了太多 KV"，而是**这个内核在这个形状上本身低效**（128 个 block 铺不满
  80 个 SM 的一个波，而单块内又是串行循环）。这是下一轮 SM70 内核工作最值得做的点：
  1-token Extend 与 Decode 做的是同一件事，应该复用 Decode 那套 split-KV 内核
  （或把 M 维打包），而不是走通用 extend 内核。

### 4.3 分块 Extend（16K/50% rotate Trace）

Extend 窗口 300–365 ms、内核 ~64% 忙；`_fwd_kernel` 每层 31 ms（2048 query × 255 key
的窗口注意力，属固有 O(n·w) 成本），TileLang FULL 层走 `main_kernel`。
宿主侧每前向只有 0.55 ms 元数据 + 派发，所以分块 Extend 的瓶颈是内核本身与
派发串行，不是元数据。

### 4.4 缓存管理成本

- `/metrics` 采样显示 rotate（32K/50%）期间 `kv_used` 从 548,864 涨到 616,192，
  `evicted_tokens_total` 仅 +256/次，即稳态几乎不驱逐；
- 三层对比（§6）显示 host/disk 层的写穿成本在当前形状下不可分辨；
- Trace 里缓存管理相关内核（`CatArrayBatchedCopy`、copy 类）合计 0.63 ms/步（2.9%）。

## 5. Extend 路径优化

### 5.1 改动

`triton_backend.py`，`_tl_prefill_page_table` / `_tl_prefill_build_ctx`：

1. **只 gather 页首 slot**：`req_to_token[req_idx[:,None], (arange(pages)*page_size)[None,:]]`，
   每前向 b32/32K 从 32×128×256 = 104 万次读取降到 4,096 次；页 id 仍是 `slot // page_size`。
2. **页数取自 host**：`forward_batch.seq_lens_cpu`；没有 host lens 时退回 device 回读
   （保证不会静默退出 TileLang 路径）。
3. **padding 计划在 host 拼好**：`qsl`/`seq`/`prefix` 由 `extend_seq_lens_cpu` 与
   `seq_lens_cpu` 算出（`prefix = seq − extend`），pinned 暂存 + 异步 H2D，
   替掉原来的 `full`+`scatter`+`zeros`+逐段拷贝。
4. **去掉两次 device 标量回读**：页 id 由构造保证 < 池页数（页数取自同一池的 K buffer），
   一次性证明该不变量后不再逐前向 `table.max().item()`；`SGLANG_TL_PREFILL_VERIFY_PAGES=1`
   可恢复逐前向校验并做逐字段等价断言。
5. **注意力输出原地写**：`paged_forward(..., out=o.view(-1, heads, dim))`，
   省掉每层一次 `[tokens, heads, dim]` 分配与等长拷贝。

旧实现保留为 `*_legacy`，`SGLANG_TL_PREFILL_LEGACY_CTX=1` 在同一二进制里切换。

### 5.2 直接测量（16K/50%，b32，64-token 轮，稳态）

| 路径 | ctx 构建 | 取页表 | padding 计划 | device 同步 |
|---|---|---|---|---|
| legacy | **3,261–3,468 µs** | 3,086–3,295 µs | 170–173 µs | **2.01 / 前向** |
| 现在 | **550 µs** | 378 µs | 171 µs | **0** |

32K/50% 同口径为 3,497.6 → 529.9 µs。

### 5.3 服务层 A/B（legacy vs 现在，同一二进制）

| 形状 | 负载 | legacy tok/s | 现在 tok/s | Δ |
|---|---|---|---|---|
| 16K/50% | decode | 1424.7 | 1410.0 | −1.0% |
| 16K/50% | warm | 1140.9 | 1153.8 | +1.1% |
| 16K/50% | rotate | 426.7 | 429.4 | +0.6% |
| 16K/75% | decode | 1735.6 | 1706.7 | −1.7% |
| 16K/75% | warm | 1334.2 | 1347.4 | +1.0% |
| 16K/75% | rotate | 446.7 | 456.4 | +2.2% |
| 32K/50% | decode | 199.2 | 199.2 | 0.0% |
| 32K/50% | warm | 164.5 | 177.7 | +8.0% |
| 32K/50% | rotate | 126.9 | 127.3 | +0.3% |
| 32K/75% | decode | 1264.2 | 1258.4 | −0.5% |
| 32K/75% | warm | 963.8 | 906.2 | −6.0% |
| 32K/75% | rotate | 358.8 | 358.2 | −0.2% |

中位 +0.3%，两端 ±6–8% 属运行间波动（吞吐形状下 2.7 ms 只占 Extend 窗口 300–430 ms
的 0.6–0.9%，低于分辨率）。**唯一可分辨的是延迟敏感路径**：bs=1、每轮 32 新 token、
16K 历史、每轮 1 个输出 token（24 轮）：

| 指标 | legacy | 现在 | Δ |
|---|---|---|---|
| Extend 窗口 mean / p50 | 55.92 / 55.87 ms | 54.90 / 55.01 ms | **−1.0 ms（−1.8%）** |
| 客户端每轮 p50 | 70.8 ms | 69.6 ms | −1.2 ms（−1.7%） |

结论：保留该改动——每前向严格更少的宿主工作、0 次硬同步，服务层在吞吐形状下
等于噪声、在交互路径上是可复现的小幅改善。

### 5.4 正确性

- **元数据逐字段等价**：`SGLANG_TL_PREFILL_VERIFY_PAGES=1` 下 288 个真实前向批次
  （chunked prefill、micro-extend、bs=30/31/32 的 padding 行）全字段
  `torch.equal`，0 处不一致。
- **单测** `test/registered/unit/layers/attention/test_tl_prefill_extend_ctx.py`
  （8 例，CPU）：新页表/计划与 legacy 逐字段相等、页 id 单调、
  新路径 0 次同步而 legacy 2 次、缺 host lens 时保留 device 计划、
  页数超表宽时正确禁用。
- 端到端 token 级跨 run 比对不可用（同负载两次 legacy 之间就有 18 个 greedy 翻转，
  chunk 调度随缓存状态变化），因此不作为正确性口径。

## 6. 三层缓存增量成本（16K/50%，同构造）

| Tier | decode tok/s | warm tok/s | rotate tok/s | Decode ms/步 | GPU 忙 |
|---|---|---|---|---|---|
| L1 | 1236–1425 | 1139 | 383-429 | 19.58 | 89–100% |
| L2 | 1422 | 1122 | 429 | 19.58 | 90–94% |
| L3 | 1410 | 1154 | 429 | 19.59 | 97–99% |

每前向 Decode 时间三层完全一致 → **host/disk 层在当前形状下没有可测的稳态开销**；
L1 的 decode 1236 是该 run 的波动（同形状 L2/L3 为 1410–1422，Decode ms/步相同）。
L3 的 store 复用上次写入的前缀，warm 阶段重算量从 352 降到 ~0 量级，属预期。

## 7. 私有后缀 Attention 的硬件利用率（NCU）

`tools/suffix_ncu.py` 驱动生产内核（E061 grouped split-KV，block_m=32、256 线程、
page 256、b32、32K）：

| 指标 | 私有页（真实形状） | 所有行指向同一页 |
|---|---|---|
| 内核时长 | 7.13 ms | 5.86 ms |
| DRAM 吞吐 | 33.5% | 0.01% |
| SM 吞吐 | 20.1% | 24.5% |
| HMMA 张量管线活跃 | 9.9% | 12.2% |
| L1TEX 吞吐 | 50.4% | 61.5% |
| L2 吞吐 | 11.8% | 10.4% |
| 活跃 warp | 20.7% | 20.8% |
| 指令/周期/SMSP | 0.22 | 0.27 |
| 寄存器/线程 | 104 | 104 |
| 占用限制 | 寄存器 2 块、共享 2 块、warp 8 块 | 同 |
| 每 SM 波数 | **0.80** | 0.80 |

读法：

- 把 DRAM 流量抽掉（同一页）后耗时只降 18%（7.13 → 5.86 ms），
  说明**不是带宽瓶颈**——这与 E061 的实测 306 GB/s 一致，但把它钉到了
  "33% DRAM、20% SM、0.8 个波"这一组数上；
- `waves_per_multiprocessor = 0.80` 意味着**整个网格铺不满 80 个 SM 的一个波**，
  活跃 warp 20.7%、HMMA 9.9% 都是这个原因；
- 4 个真实 GQA 行被塞进 block_m=32 的 tile，M 维有 8 倍张量核浪费。
- 下一轮的杠杆是**并行度**：M 维打包多请求/多层、加大 split 或换 block_m，
  而不是继续优化访存。

## 8. 剩余瓶颈（按真实代价排序）

1. **微 Extend（1-token/请求）的 SWA 层 Triton 内核**：52/74 ms 内核时间、
   10.4 ms/层、20% 占用，同一批层 Decode 只要 0.12 ms。全热服务的 34% wall 花在这里。
   建议：1-token Extend 复用 Decode 的 split-KV 内核（它们做的是同一件事）。
2. **分块 Extend 的派发串行**：窗口 300–430 ms、GPU 64.8% 忙、forward 内 35% 空闲；
   prefill 侧的批处理/图化属调度架构改动（P4）。
3. **私有后缀 Decode 内核**：43.8% 的 Decode 内核时间，0.8 个波、HMMA 9.9%（§7）。
4. **32K/50% b32 的后缀驻留**（§1.7）：混合缓存在该形状下钉不住 32 条私有后缀，
   这是缓存行为问题，需要单独一轮定位（donation 正常，问题在匹配侧）。

## 9. 证据与复现

```
evidence/
  legacy-<shape>-L1.json            4 形状 × 3 负载（legacy ctx builder）
  opt-<shape>-L1.json               同上（现在）
  opt-16K50-L2.json / -L3.json      三层对比
  analysis.md / analysis.json       全部表格（tools/analyze.py 生成）
  profiles/traces/*.trace.json.gz   decode 32K/75%、warm 16K/50%、rotate 16K/50%
  profiles/ncu/suffix-32K-*.txt     私有后缀内核 NCU
```

```bash
export PYTHONPATH=/var/tmp/stubs:$PWD/python
export E059_PYTHON=/data/t011/repos/marlin_v100-g002/source/.venv/bin/python
export E059_MODEL=/var/tmp/lfm3
/data/t011/venv/sglang/bin/python experiments/E064b-service-perf/tools/run.py \
  --label opt-16K50-L1 --port 31100 --tier L1 --ctx 16384 --shared-frac 0.5 \
  --batch 32 --decode-tokens 256 --tokens-per-turn 64 --turns 4 \
  --new-min 256 --new-max 1024 --workloads decode,warm,rotate --warm-concurrency 8 \
  --out experiments/E064b-service-perf/evidence/opt-16K50-L1.json
python experiments/E064b-service-perf/tools/analyze.py \
  --trace experiments/E064b-service-perf/evidence/profiles/traces/e064b-opt-32K75-L1-decode-TP-0.trace.json.gz
```

诊断开关（默认关，仅只读）：`SGLANG_E064B_DEBUG_EXTEND=1`（逐层 Extend 读的 KV 长度、
grid、模式）、`SGLANG_E064B_TRACE_MAMBA=1`（每个完成请求捐给树的检查点长度）、
`SGLANG_TL_PREFILL_DEBUG=1`（每 64 次 Extend 打印 ctx 构建成本）、
`SGLANG_TL_PREFILL_VERIFY_PAGES=1`（逐前向校验 + 等价断言）。

# E064 结果

单卡 V100-SXM2-16GB（SM70）、LFM3 FP16、b32、计算栈同 E057–E063（TileLang
prefill / decode / 共享前缀 decode 全开）。32 个逻辑会话，推理预算每会话 480 token，
分段 32–84 token，统一 warm 后再计时。完整表格见 `evidence/report.md`，四本账
数据库由 `tools/ledgers.py --sqlite` 生成。

## 1. 四组吞吐（reason 阶段，不含 warm）

| 形状 | A 连续 | B 重提交 | C 流式会话 | D 连续+评分探针 |
|---|---|---|---|---|
| 16K / 50% 共享 | **1800.8** | 487.6 (27.1%) | 634.7 (35.2%) | 1524.0 |
| 32K / 50% 共享 | **1628.3** | 505.6 (31.1%) | 604.3 (37.1%) | 1343.9 |
| 32K / 75% 共享 | **1490.0** | 476.6 (32.0%) | 543.8 (36.5%) | 1249.8 |

单位 tok/s；括号为相对 A 的比例。四组都是 15,360 生成 token。

## 2. 逐阶段 GPU 预算（32K/50%，单位 ms）

| 变体 | extend | micro-extend | decode | GPU 忙碌 | 每 decode 步 | 空闲 |
|---|---|---|---|---|---|---|
| A | 3234.5 (36.1%) | 0 | 5729.4 (63.9%) | 95.1% | 11.96 | 4.9% |
| B | 17728.3 (63.6%) | 424.1 (1.5%) | 9704.2 (34.8%) | 91.7% | 19.80 | 8.3% |
| C | 3237.3 (13.8%) | 10732.8 (45.7%) | 9539.7 (40.6%) | 92.5% | 19.63 | 7.5% |
| D | 4857.5 (44.7%) | 0 | 6008.1 (55.3%) | 95.1% | 12.54 | 4.9% |

decode 的内核时间三组一致（Trace 实测 11.8 ms/步、793–796 个内核），差别全在窗口
内的空隙：A 饱和，B/C 因每轮进出而出现 ~7.7 ms/步 的管线停顿。

## 3. 重复计算

- **B**：续写轮把历史尾部重新 prefill，32,830 token，等于**推理输出的 213.7%**；
  平均 **130.3 token/轮**（≤1 个 256-token 页的页内残留 + 1），耗时 17.7 s extend，
  是 B 全部 GPU 时间的 63.6%。
- **C**：252 轮续写只有 **252 token** 新 prefill（每轮 1 token，即取 logits 的那一个），
  **252/252 轮完整继承上下文**（`cached = prompt − 1`），零重复。
- 根因：radix 复用按页对齐，重提交时上一轮输出不足一页无法命中；会话槽位直接借用
  自己的 KV 记录，位置精确到 token，不受页对齐影响。

## 4. 每轮开销与分段长度

同一负载只改分段长度（252 轮 → 65 轮）：

| 变体 | 32–84 token | 128–256 token | 每多一轮的代价 |
|---|---|---|---|
| B | 505.6 tok/s (30.38 s) | 977.8 tok/s (15.71 s) | **78 ms** |
| C | 604.3 tok/s (25.42 s) | 1068.8 tok/s (14.37 s) | **59 ms** |

C 的 59 ms/轮 是纯「进出一轮」的成本：一次 1 token×1–4 请求的 **micro-extend 前向
约 42 ms**（FPM 实测 193 次，均值 60 ms 含 profiling 开销），而同样 1 token 走
decode 图只要 11.8 ms。本模型 24 层里 5 层滑窗 + 13 层 conv，启动日志明确
`Disable prefill CUDA graph because some layers do not apply Standard GQA`，
所以这条 1-token extend 无法进图。

## 5. 评分探针（D）

32 次 `/v1/score`，每次 8 个 token 作为 label 在完整前缀末尾打分：单次 1374.6 ms
（32 路并发，含排队），总计让 wall 从 9.43 s → 11.43 s（+2.0 s），extend GPU +1.6 s。
前缀命中缓存（探针只新增 8 token 计算），日志概率为真实值（随机 token −11～−15）。

## 6. 三层缓存边际开销（C，32K/50%）

| tier | tok/s | 新 prefill token | 说明 |
|---|---|---|---|
| L1 | 604.3 | 16,636 | device-only 基线 |
| L2 | 546.1 (−9.6%) | 16,636 | 开启 host 层：本工作集从未被驱逐，无复用收益，只付写穿成本 |
| L3（store 已有前缀） | 630.8 (+4.4%) | 8,444 (−49%) | 共享前缀在盘上，warm 直接命中 L3 |

L2 的 −9.6% 是单次运行实测，工作集未发生驱逐，因此它是纯开销上界。

## 7. 正确性

- **B vs C 续写一致性**：3 种形状 × 32 会话 × 15,360 token，**greedy 翻转 0**；
  平均 |Δlogprob| 4.8e-4–5.4e-4，最大 0.023–0.039（差异来自重 prefill 与增量累积的
  fp 非确定性，非状态复用错误）。
- C 每轮 `cached = prompt − 1`，252/252 轮完整继承。
- 单测：`test_streaming_session_row_budget.py` 4 passed；`op_budget` 1 passed；
  共享前缀 decode 6 passed；`mem_cache/test_registry.py` 20 passed。

## 8. 本轮修复

1. **streaming session 续写被自己的行占满而挂死**（`scheduler.py`）：32 会话 ×
   `max_running_requests 32` 时第二轮永不调度，180 s 超时；修复后 22.0 s 完成。
2. **storage prefetch 查询会话虚拟节点崩溃**（`unified_radix_cache.py`）：L3 +
   流式会话时调度器 `KeyError: <_VirtualNode>` 直接死掉；修复后 32/32 轮 0 错误。

## 9. 标量读取与同步

Trace 定量（C，24 个调度迭代的窗口）：

| 事件 | 次数 | 宿主时间 |
|---|---|---|
| `aten::item` + `aten::_local_scalar_dense` | 704 | 192.8 ms |
| `cudaStreamSynchronize` | 26 | 190.1 ms |
| `aten::nonzero` | 2 | 0.3 ms |
| `aten::tolist` | 0 | — |

1,408 个标量读取事件里 **1,408 个都落在 `scheduler.process_batch_result`**（约 29 次/步），
是结果后处理（采样/停止判断/logprob）的 D2H 同步，不在前向里。但 A 关掉 logprob
后只有 +1.1%（1628.3 → 1645.6 tok/s），说明这些同步被 GPU 工作掩盖，不是 A 的关键
路径；B/C 的停顿来自 extend 路径本身，不是这些 `.item()`。

## 10. 剩余瓶颈

1. **每轮 59 ms 的 extend 路径固定成本**（C 的 45.7% GPU 时间）：1-token 续写走的是
   非图 extend 前向，本模型无法做 prefill CUDA graph。要让续写复用 decode 图，需要
   把「一轮结束后的第一个 token」按 decode 调度——属于调度架构改动，本轮未做。
2. **B 的页内尾损失**：每轮最多重算 255 token，实测均值 130.3 token/轮；对必须重
   提交的调用方，应改用流式会话（等价于 C），或把分段拉到 ≥256 token（页对齐）。
3. **B/C 的 decode 窗口空隙**：19.6 ms 窗口 / 11.8 ms 内核；轮次进出打乱了管线。
4. **探针延迟** 1.3–1.5 s/次：32 路并发排队所致，与计算量（8 token）无关。
5. **`process_batch_result` 的 29 次/步标量读取**：当前不影响 A 的吞吐（关掉 logprob
   只快 1.1%），但它是 B/C 窗口空隙的候选来源；要优化需把停止/采样判断改成批量
   设备端判断。

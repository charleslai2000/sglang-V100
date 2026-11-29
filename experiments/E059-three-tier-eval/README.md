# E059 — 三级缓存综合性能评估与优化

基线 `a64ca286ef`（E058）。**FP16 资源冻结**、TileLang 开启、grouped split-KV 关闭
（`SGLANG_TL_PREFILL=1 SGLANG_TL_VERIFY=0`，E058 默认值）。

生产配置不变：`--mem-fraction-static 0.82 --max-mamba-cache-size 2048
--swa-full-tokens-ratio 0.2 --page-size 256 --context-length 36864
--max-running-requests 32`；FULL 654,080 / SWA 130,816 / conv 2,048 tokens，
冷启动峰值 15,211–15,789 MiB。

## 结论

| 负载 | L1 | L1+L2 | L1+L2+L3 | 边际收益 |
|---|---|---|---|---|
| C-8（800 req） | 290.6 tok/s，命中 0.780 | 314.8（+8.3%），0.812 | **360.0（+23.9%）**，0.858 | L2 +8.3%，L3 +14.3% |
| T010（800 req，1.58M 工作集） | 9.34 tok/s，命中 0% | 9.38（+0.4%），0% | **16.44（+76%）**，48.6% | L2 +0.4%，L3 +75% |

1. **L2 的收益完全由容量决定，且在容量边界上是不连续的**：T010 工作集 48 个 32K
   前缀；设备 20 槽 + 宿主(f=0.6) 26 槽 = 46 槽 < 48 → **0% 命中、0% 收益**；
   宿主 f=1.0 → 34 槽，合计 54 > 48 → 命中 2.15M tokens、**+44% TPS**（见 A/B）。
2. **GPU 从不是空闲的**：三种配置在 T010 下 `utilization.gpu` 中位数 99%、
   p10 95–96%、空闲占比 ≤0.2%。缓存不足的代价是**冗余计算**（L1/L2 各重算 26.27M
   token），不是等 IO。
3. **L3 恢复远便宜于重算**：32K 前缀由 L3 恢复 167 ms、由 L2 恢复 314 ms，冷重算
   3,878 ms（16K：1.25 s vs 235 ms 级）；L3 因此把 800 请求的墙上时间从 5,480 s
   压到 3,115 s。
4. **L3 重启代价是新发现的实现缺陷**：L1 启动 61 s、L2 71 s、**L3 841 s**，其中
   769 s 落在 extent 后端构造（`Creating storage backend 'extent'` →
   `ExtentFileBackend: file=...` 两条日志之间），且随存储内容增长（较小存储时 281 s）。
   已排除权重内容哈希（同一存储上单独测得 `checkpoint_identity` = 10.2 s）。

## 工作负载

- **C-8**：`benchmark/hicache/bench_multiturn.py` 40 clients × 20 rounds，
  1K 输入 + 1K 子问题、256 输出、Poisson 8 rps、`--max-parallel 64`、seed 42。
  离线环境无 ShareGPT，payload 由本地 LFM3 tokenizer + seed 确定性生成
  （`tools/c8.py`，benchmark 本体未改）。800/800 三个配置全部完成、零失败。
- **T010**：长上下文 800 请求、48 个互异 32K 前缀 + 64 token 问题 + 64 输出，
  工作集 1,575,936 tokens（≈2.4× 设备），4 并发闭环（`tools/t010.py`）。
  这是参考 T010 协议（36.5K 上下文、3.5M 工作集、800 请求）在本机
  （31 GiB RAM / 16 GiB GPU）上的缩放版：800 请求不变，工作集按内存等比缩放。

## 结果

### C-8（800 请求全部完成）

| 指标 | L1 | L1+L2 | L1+L2+L3 |
|---|---|---|---|
| Output tok/s | 290.64 | 314.84 | **360.03** |
| Input tok/s | 14,967.9 | 16,214.4 | 18,541.7 |
| Request/s | 1.135 | 1.230 | 1.406 |
| 命中率 | 0.780 | 0.812 | **0.858** |
| Median TTFT | 5.08 s | 4.81 s | 4.76 s |
| P99 TTFT | 89.5 s | 79.6 s | **58.4 s** |
| Median / P99 TPOT | 52 / 194 ms | 53 / 191 ms | 51 / **144 ms** |

命中来源（`/metrics` 增量）：L1 `device_hit` 8.23M / `input` 2.32M；
L2 `device_hit` 7.83M + `host_hit` 0.74M / `input` 1.98M；
L3 命中合计 0.858。驱逐：L1 1.62M、L2 2.02M tokens。

### T010（800 请求全部完成）

| 指标 | L1 | L1+L2 | L1+L2+L3 |
|---|---|---|---|
| 墙上时间 | 5,480 s | 5,460 s | **3,115 s** |
| Output tok/s | 9.34 | 9.38 | **16.44** |
| Request/s | 0.146 | 0.147 | 0.257 |
| prompt / cached tokens | 26.27M / 0 | 26.27M / 0 | 26.27M / **12.78M** |
| 重算比例 | **100%** | **100%** | 48.6% |
| 命中分层 | — | — | host 4.99M + storage 7.78M |
| Median TTFT | 16.94 s | 16.86 s | **7.17 s** |
| P90 TTFT | 26.22 s | 26.14 s | **14.09 s** |
| Median TPOT | 166.9 ms | 166.3 ms | **126.7 ms** |
| 失败 | 0 | 0 | 0 |

## 瓶颈定位

**纯 Decode 计算地板**（`tools/decode_probe.py`，暖前缀）：

| 上下文 | bs=1 | bs=8 | bs=32 |
|---|---|---|---|
| 1K | 118.8 tok/s (7.05 ms) | 527.2 (8.75) | 960.0 (16.45) |
| 8K | 99.4 (8.51) | 402.5 (13.49) | 623.1 (32.22) |
| 32K | 46.0 (13.60) | 90.2 (45.10) | 27.2（排队污染，不用） |

T010 每请求 64 输出 token ⇒ 32K 下 decode ≈ 0.87 s，而 L1 每请求 6.85 s
⇒ **87% 的时间是 32K 重算 prefill**，decode 只占 13%。L3 下每请求 3.9 s，
其中 restore ≈ 0.2–0.7 s、decode 0.87 s，其余为排队。

**恢复 vs 重算成本**（`tools/restore_probe.py`，L3 实例）：

| 长度 | 冷重算 | L2 恢复 | L3 恢复 |
|---|---|---|---|
| 4K | 663 ms | 100 ms | 110 ms |
| 16K | 2,358 ms | 196 ms | 106 ms |
| 32K | 3,878 ms | 314 ms | 167 ms |

（该探针的 `cached` 计数受前序用例影响，仅用于量级对比；分层结论与 T010 聚合一致。）

**GPU 空闲与重叠**：`tools/ab.py` 内 `UtilSampler` 在 T010 运行期间每 100 ms 采样
`utilization.gpu`：三种宿主容量配置均为 median 99%、p10 95–96%、空闲占比
0.001–0.002。即 T010 属下**没有任何 GPU 空闲可回收**，L3 的收益全部来自减少重算；
真正的空闲只出现在 C-8 这类短请求负载的 P99 尾部（P99 TTFT 89 s → 58 s）。

**容量压力**：L3 实例单次 T010 里 extent 后端持续回收
（`evicting 22 LRU live refs ... circular allocation`），说明 20 GB 存储在 1.58M
token 工作集下已满负荷，但未出现恢复失败（`errors` 全 0）。

## 已实现优化：宿主层容量规则（A/B 实测）

`tools/ab.py`，同一 T010 工作集（48×32K），200 请求：

| 宿主 `--hicache-host-memory-fraction` | 宿主池 tokens | 设备+宿主槽位 | Output tok/s | 墙上时间 | 命中分层 |
|---|---|---|---|---|---|
| 0.6 | 664,576 | 46 | 9.36 | 1,367 s | 0 |
| 0.8 | 907,008 | 47 | 9.36 | 1,368 s | 0 |
| **1.0** | **1,137,000** | **54** | **13.52 (+44%)** | **947 s (−31%)** | host 2.15M |

结论与采纳：**L2/L3 的宿主池必须按"设备槽位 + 宿主槽位 ≥ 工作集前缀数"来定尺寸**，
而不是按默认 ratio 或固定 fraction。命中率对容量是**阶跃**的：0.8 与 0.6 完全相同
（47 vs 46 槽，都小于 48），1.0 才跨过边界。生产启停脚本见
`tools/harness.py::TIERS`，其中 `E059_HOST_FRACTION` 即该参数。

未采纳的候选（因不在关键路径，或证据不支持）：
- `--hicache-storage-prefetch-policy best_effort`：T010 属满负荷工作集，
  放弃等待只会把 restore 换成重算（本配置下重算贵 10–20×），不做 A/B 之外的推广。
- 扩大 GPU 缓存预算：被任务边界禁止，且实测 GPU 已 99% 占用。

## 剩余性能空间

1. **L3 重启 841 s**（最大单点）：769 s 在 extent 后端构造内，随存储规模增长；
   需定位其逐条元数据校验/回放开销（权重哈希已排除，实测 10.2 s）。
2. **L1/L2 的 100% 重算**：工作集 48 前缀 > 46/47 槽。除加大宿主池外，
   只有调度/驱逐策略改变（LRU 之外的保护）才能缓解 —— 属新算法，需裁决。
3. **C-8 P99 TTFT 58 s**：仍由排队主导（8 rps 报价 > 1.4 req/s 服务能力）。
4. **32K decode 45 ms/step（bs=8）**：KV 带宽上限，与缓存层无关。

## 工具与可复现性

`experiments/E059-three-tier-eval/tools/` **不再依赖 /var/tmp 脚本**：

| 文件 | 作用 |
|---|---|
| `harness.py` | 启动/停服（含整棵进程树与显存回收）、三层配置、请求与遥测、payload |
| `c8.py` | C-8 离线 payload 版（沿用 benchmark 本体） |
| `t010.py` | T010 长上下文 800 请求驱动 |
| `sweep.py` | 一层一启动跑两负载 + `/metrics` 增量 |
| `ab.py` | A/B（宿主容量 / 预取策略）+ GPU 利用率采样 |
| `decode_probe.py` | 纯 decode 计算地板 |
| `restore_probe.py` | 冷/设备/宿主/存储四条取回路径 |
| `analyze.py` | 汇总成报告表格 |

```bash
export E059_L3_DIR=/data/t011/tmp/e059_l3 E059_HOST_FRACTION=1.0
python tools/sweep.py L1 L2 L3          # 三层 × 两负载
python tools/ab.py                      # 宿主容量 A/B
python tools/analyze.py
```

## 证据

`evidence/`：`e059_c8_{L1,L2,L3}.jsonl`、`e059_t010_{L1,L2,L3}.jsonl`(+summary)、
`e059_ab.json` 与 `e059_ab_B_{06,08,10}_summary.json`、`e059_decode_L3P.json`、
`e059_restore_L3P.json`、`e059_sweep.json`（每层每负载的 `/metrics` 增量）。

Trace：`/start_profile` 在 L3 上采集的窗口因 `/stop_profile` 连接被重置丢失
（该实例 120 请求 791 s、storage 命中 496K tokens）；本轮 GPU 侧结论改用
100 ms NVML 利用率采样 + `/metrics` 增量 + 纯 decode 地板，三者相互独立。

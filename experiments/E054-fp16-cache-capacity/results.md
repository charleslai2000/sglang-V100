# E054 results — FULL KV 容量 164K → 654K token（3.98×）

LFM3-1.7B FP16，V100-SXM2-16GB，page=256，Extent L3，`write_through`，
`--hicache-host-memory-fraction 0.2`（CPU 侧 3.2 GiB，不影响设备容量）。

## 1. 容量扫描（`evidence/e054_sweep_*.json`）

| mamba slots | ratio | mem-frac | FULL tokens | SWA tokens | conv |
|---|---|---|---|---|---|
| auto 9,482 | 0.8 | 0.60 | 164,352 | 131,328 | 2.82 GB |
| 2,048 | 0.8 | 0.60 | 280,320 | 224,256 | 0.61 GB |
| 1,024 | 0.8 | 0.60 | 296,192 | 236,800 | 0.30 GB |
| 512 | 0.8 | 0.60 | 304,128 | 243,200 | 0.15 GB |
| 2,048 | 0.4 | 0.60 | 350,208 | 140,032 | 0.61 GB |
| 2,048 | 0.2 | 0.60 | 400,384 | 79,872 | 0.61 GB |
| 2,048 | 0.1 | 0.60 | 431,104 | 43,008 | 0.61 GB |
| 2,048 | 0.2 | 0.70 | 515,840 | 103,168 | 0.61 GB |
| 2,048 | 0.2 | 0.78 | 608,000 | 121,600 | 0.61 GB |
| **2,048** | **0.2** | **0.82** | **654,080** | **130,816** | **0.61 GB** |

每一步都是单调收益，且没有一步牺牲命中率：ratio 缩的是 SWA 池的**名义**冗余
（SWA 每请求只需窗口+页 = 512 token，c32 下限 16,384，仍留 8×），mamba 缩的是
远超工作集的 checkpoint 冗余（2,048 = 32 活跃 + 1,024 页级 checkpoint = 16 个
16K 前缀或 8 个 32K 前缀的完整覆盖）。

## 2. 生产配置显存分解（实测峰值）

`--mem-fraction-static 0.82 --max-mamba-cache-size 2048 --swa-full-tokens-ratio 0.2`

| 组成 | 大小 |
|---|---|
| 权重（Lfm3ForCausalLM fp16） | 3.27 GB（3.05 GiB） |
| FULL KV 654,080 × 12,288 B | 8.03 GB（7.48 GiB） |
| SWA KV 130,816 × 10,240 B | 1.34 GB（1.25 GiB） |
| Conv/SSM 2,048 slots × 311 KB | 0.61 GB（0.57 GiB） |
| CUDA graph + workspace + JIT + ctx | ≈ 2.5 GiB |
| **冷启动峰值（JIT + graph capture 全程）** | **15,217 MiB** |
| **c32/8K 持续负载峰值** | **15,399 MiB** |
| **c32/16K 持续负载峰值** | **15,405 MiB**（余 979 MiB） |

冷启动峰值即稳态峰值：warmup 已覆盖必要 JIT 形状与 graph capture（decode
bs∈{1,2,4,8,12,16,24,32}），因此 JIT headroom 可以按 979 MiB 收敛而不是默认
40% 静态 slack（原先闲置 4.6 GiB）。

## 3. 正确性与压力

| 场景 | 结果 |
|---|---|
| c32 × 8K 唯一前缀 | 32/32 OK，252 s，设备常驻 262,144 token，无 OOM/Retract |
| c32 × 16K 唯一前缀 | 32/32 OK，760 s，设备常驻 **524,288 token**，无 OOM/Retract |
| 真 16K 输入 | `prompt_tokens=16384`（不截断），L3 恢复 14,336 |
| 真 32K 输入 | `prompt_tokens=32768`（不截断），L3 恢复 30,720 |
| c32 解码 | 32/32 OK，**350.9 tok/s**，TPOT 45.2 ms（聚合），无异常 |

## 4. 性能（L3 全前缀恢复，三层命中口径）

| 长度 | TTFT | TPOT | 恢复量（storage） |
|---|---|---|---|
| 1K | 79.2 ms | 7.09 ms | 1,024 |
| 8K | 300.3 ms | 8.61 ms | 8,192 |
| 16K | 534.6 ms | 10.28 ms | 16,384 |
| 32K | 1,024.6 ms | 13.72 ms | 32,768 |

TPOT 随上下文的增长来自 KV 读带宽，与容量参数无关（与 E047/E050 同量级）。

热前缀扩展（4K 已缓存前缀 + k token Extend，各 5 次）：

| 新增 token | TTFT 中位 | 最小 | cached |
|---|---|---|---|
| 5 | 172.1 ms | 170.8 ms | 4,096 |
| 8 | 171.6 ms | 170.7 ms | 4,096 |
| 10 | 173.1 ms | 171.1 ms | 4,096 |

5/8/10 token 的 Extend 延迟差 < 2 ms（1.2%），说明热前缀路径与新增长度解耦。

**L3 首触差异（诚实口径）**：同一前缀的**首次**恢复要读冷页，实测
3,178–3,214 ms（16K/32K 分别为 6.3 s / 12.7 s）；一旦页进入 page cache，
8K 恢复降到 **529–540 ms**（连续 5 次，`evidence/e054_matrix_rep5.json`）。
该差异只取决于 page cache 命中，不属于配置差异，报告不混用两套数字。

## 5. 40 路上下文常驻所需资源（测算，不实现解耦调度）

每请求字节账（FULL 12,288 B/token，SWA ratio 0.2 → 2,048 B/token，conv 311 KB/256 token）：

| 上下文 | FULL+SWA | conv checkpoints | 合计/请求 | 40 路合计 |
|---|---|---|---|---|
| 16K | 234.9 MB | 19.9 MB | 254.8 MB | **10.2 GB** |
| 32K | 469.8 MB | 39.8 MB | 509.6 MB | **20.4 GB** |

- 本配置 FULL 池 654,080 token ≈ **39.9 × 16,384**，即“32 路 Decode + 8 路轮换驻留”
  在 16K 上下文下正好落在容量内（32×16,384 = 524,288 实测常驻 + 8×16,384 余量）。
- 40 路 × 32K 需要 1,310,720 token（约 20.4 GB KV），**单卡 16GB 不可达**，
  需要约 2 张 V100 或更短上下文；这是容量上限而非参数问题。
- Conv slot：40 路 × 16K = 40×64 = 2,560 页级 checkpoint > 当前 2,048。
  若要 40 路全驻留并把 conv 也全缓存，建议 `--max-mamba-cache-size 2560`
  （+0.16 GB，代价约 1.1 万 FULL token → 约 643K）；当前 2,048 已覆盖 32 路
  活跃 + 16 个 16K 前缀的完整 checkpoint 链。

## 6. 推荐生产配置

```
--mem-fraction-static 0.82 --max-mamba-cache-size 2048 --swa-full-tokens-ratio 0.2
--hicache-host-memory-fraction 0.2 --page-size 256
--context-length 36864 --max-running-requests 32 --cuda-graph-max-bs-decode 32
```

余量 979 MiB（峰值实测），不再保留默认 40% 静态 slack。若以后要 40 路 16K
全驻留，把 mamba 提到 2,560 并把 `--mem-fraction-static` 提到 0.83（需重测峰值）。

## 7. E053 遥测遗漏补齐（本轮修复）

- 序列化：`SchedulerReqTimeStats.__getstate__` 是白名单，之前只在基类里补字段，
  调度端的 per-request 对象被丢弃 → 现在在调度端状态里携带；
  `meta_info["hicache"]` 已可用（`/generate` 与流式均验证）。
- 逐请求只构建一次：一个请求会按 decode step 多次输出，原来每步都 pop 一次
  trace，导致最后一次（即用户看到的那次）拿到空事实 → 现在对象按请求缓存。
- 缓存模式的阶段时延：在 `prefetch_from_storage` 补 query 起止与匹配记录，
  于是 `stage_latency_seconds` 出现 `storage_query` / `prefetch_to_ready`。
- 实测样本：`completed_pools={'swa':1,'mamba':1,'kv':16}`、
  `restored_tokens=4096`、`storage_query=0.18 ms`、`prefetch_to_ready=35.4 ms`
  （`evidence/e054_telemetry3.jsonl`）。

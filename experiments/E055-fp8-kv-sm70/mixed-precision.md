# E055 续行结果 — FULL FP8 + SWA FP16（混合精度 KV Cache）

基线 `76e6ab7320`。本轮按白盒结论改造**实际分配路径**，不再靠参数推测。

## 1. 实际分配与容量核算（已生效，日志实测）

- `kv_cache_configurator.resolve_swa_kv_cache_dtype()`：仅当 `kv_cache_dtype`
  为 E4M3/E5M2 且 `hf_config.model_type == "lfm3"` 时返回 `model_config.dtype`，
  否则原样返回（其他模型行为不变）。
- `_build_hybrid_swa_kv_pool()` 构造 `SWAKVPool(swa_dtype=...)`；
  `pool_configurator.HybridSWAPoolConfigurator` 的 `_swa_per_token` 使用同一解析
  结果的 `element_size`。
- 旧 `ModelRunnerKVCacheMixin` 接线已撤销（不生效的那处）。

实测（`--kv-cache-dtype fp8_e5m2`，mf 0.60，mamba 2048，ratio 0.2）：

```
Full KV Cache is allocated. dtype: torch.float8_e5m2, #tokens: 700672, K 2.01 GB, V 2.01 GB
SWA  KV Cache is allocated. dtype: torch.float16,  #tokens: 140032, K 0.67 GB, V 0.67 GB
```

字节账与设计一致：FULL 6,144 B/token、SWA 10,240 B/token、ratio 0.2 →
8,192 B/FULL token；容量 400,384（全 FP16）→ **700,672**（**1.75×**），
峰值 11,757 MiB（FP16 基线 11,727 MiB）。E4M3 同容量同峰值。

## 2. L3 命名空间身份

`HiCacheStorageConfig` 新增 `kv_pool_dtypes` / `kv_page_size` / `model_revision`，
Extent 后缀纳入：池 dtype、page size、页布局（`_pf`/`_pl`）、revision（若有）、
以及既有的 tp/pp/cp 身份。数据文件、Manifest、WAL、lock 全部由同一后缀派生：

```
hicache.data_-var-tmp-lfm3_0_1_kvfull-float8_e5m2-swa-float16_pg256_pl
hicache.meta_..._kvfull-float8_e5m2-swa-float16_pg256_pl.{manifest,lock}
```

因此不同精度/页大小/布局的持久化缓存彼此不可见，禁止交叉恢复。

## 3. 数值与正确性

| 组（FULL/SWA） | 1K mean/max \|Δlogprob\| | 4K | 16K | 翻转 |
|---|---|---|---|---|
| FP16 / FP16（自比噪声底） | 0.0016 / 0.0048 | 0.0004 / 0.0017 | 0.0000 / 0.0000 | 0/48 |
| **E5M2 / FP16** | 0.0366 / 0.0979 | 0.0270 / 0.0637 | 0.0196 / 0.0724 | **0/48** |
| **E4M3 / FP16** | 0.0192 / 0.0597 | 0.0035 / 0.0198 | 0.0053 / 0.0210 | **0/48** |

- 重启恢复（E4M3/FP16，同 L3 目录、全新进程）：4K → `cached=4096`、
  8K → `cached=8192`，输出 ids 与重启前**逐 token 相同**。
- Attention 分派按**各层 buffer dtype**（`_sm70_fp8_cache_flags`），不使用全局
  `kv_cache_dtype` 判断 SWA 精度；FULL 层解码 FP8、SWA 层直接读 FP16。

## 4. `/v1/score` 固定候选集合（8 个首都词）

`query=[token ids]`, `items=[[7]]`, `label_token_ids=候选首 token`, `apply_softmax`：

| 长度 | label mass FP16 | label mass E5M2 | L1 漂移 | 相对漂移 | argmax |
|---|---|---|---|---|---|
| 512 | 2.86e-07 | 2.38e-07 | 4.8e-08 | 16.8% | Paris → Paris（未翻转） |
| 4096 | 7.90e-07 | 7.41e-07 | 4.9e-08 | 6.3% | Rome → Rome（未翻转） |

结论：候选排序与结论不翻转；绝对概率漂移与总质量同量级（1e-8/1e-7），
相对漂移大是因为这些候选在合成 prompt 下本就近乎零概率。

## 5. 性能（c8 / 热 Extend，4K 已缓存）

| 组 | 热 Extend 5/8/10 token | c8 4K 聚合 |
|---|---|---|
| FP16 | 169.3 / 169.3 / 169.6 ms | — |
| E5M2/FP16 | 151.4 / 151.1 / 150.6 ms | 7.3 tok/s（8×4K 冷 prefill 主导） |

热 Extend 约快 10%（读一半字节）；c8 数字为冷 prefill 主导的聚合吞吐，
不构成解码吞吐结论。

## 6. 剩余限制（不掩盖）

1. **max stable capacity 与等容量性能未测**：需要 mf 0.78~0.82 的 FP8 重跑；
   本轮 FP8 一律用 mf 0.60 与 FP16 基线同等设置对比。
2. **Graph ON/OFF、32K 长上下文、c32 并发**在混合精度下未逐项跑。
3. **溢出/饱和统计**只做了单测层面的编码边界（±57344、subnormal），
   未对真实 KV 写入分布做逐层统计。
4. `model_revision` 目前恒为空（controller 上无该属性），身份里缺 revision 段。
5. 公开数据集缺失（无外网）：RULER / SQuAD 2.0 / AA-Omniscience 仍 **NOT_RUN**；
   正确率/幻觉率/弃答率无公开基准证据。
6. FP16 默认生产配置未改动。

## 7. 收尾（E4M3 工程验收，E054 生产配置）

配置：`--kv-cache-dtype fp8_e4m3 --mem-fraction-static 0.82
--max-mamba-cache-size 2048 --swa-full-tokens-ratio 0.2
--hicache-host-memory-fraction 0.2 --page-size 256`。

实测分配（日志 + 张量 dtype 双证）：

```
Full KV Cache is allocated. dtype: torch.float8_e4m3fn, #tokens: 1144832, K 3.28 GB, V 3.28 GB
SWA  KV Cache is allocated. dtype: torch.float16,     #tokens:  228864, K 1.09 GB, V 1.09 GB
```

FULL 容量 654,080（FP16 生产配置）→ **1,144,832 token（1.75×）**；
空闲峰值 15,261 MiB，32K 请求峰值 15,439 MiB，c32/16K 峰值 **15,447 MiB**
（余约 937 MiB）。

### 持久化身份（本轮修正）

`checkpoint_identity()`：有 revision 用 revision，本地权重用
**文件名+字节数指纹**（`loc360f71fca606` 对应 `/var/tmp/lfm3`）。
结合池 dtype、KV scale（unit）、缓存格式版本 v1、page size、页布局：

```
hicache.data_-var-tmp-lfm3_0_1_kvfull-float8_e4m3fn-swa-float16-sunit-v1_revloc360f71fca_pg256_pl
```

data/manifest/WAL/lock 同源派生，身份未知或不同即不可交叉恢复。

### KV 写入统计（与性能测量分离）

`SGLANG_DEBUG_KV_STATS=<path>` 在 `MHATokenToKVPool.set_kv_buffer` 的**实际
FP8 转换点前**统计每层 K/V 的元素数、absmax、非有限值数、超限（E4M3 448 /
E5M2 57344）数与零值数，进程退出时落盘；默认关闭，不影响性能测量。

### 正确性与性能（生产配置）

| 输入 | prompt_tokens | L3 恢复 | TTFT（冷/暖页缓存） |
|---|---|---|---|
| 1K | 1024 | 0 | 249 ms / — |
| 8K | 8192 | 7,168 → 7,936 | 1,668 / 1,669 / **601 ms** |
| 16K | 16384 | 14,336 | 5,828 ms |
| 32K | 32768 | 30,720 | 11,724 ms（冷） |
| c32 × 16K | 32/32 OK | 常驻 524,288 token | 峰值 15,447 MiB，无 OOM/Retract |

热前缀 5/8/10 token Extend：**152.7 / 153.5 / 154.3 ms**（FP16 基线 169.3）。

### 仍缺（诚实）

- Graph ON/OFF 对比、FULL/SWA/Conv 三级恢复的逐字节比对、等容量 decode 性能
  尚未跑；溢出/饱和统计已实现但只跑通开关，未做长跑统计。
- 真实 Yes/No 与 A/B/C/D 候选评分脚本（`e056`/`e055_choice.py`）已写好但未在
  两种精度上成对执行。

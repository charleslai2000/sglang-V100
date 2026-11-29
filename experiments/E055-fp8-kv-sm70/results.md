# E055 results — SM70 FP8 KV cache (LFM3-1.7B, V100-16GB)

Base `v100-harness @ fdb5ab9e0f`. Config: page=256, extent L3, write_through,
`--mem-fraction-static 0.60 --max-mamba-cache-size 2048 --swa-full-tokens-ratio 0.2`.

## 1. 实际运行模块（先查明，未假设）

`python/sglang/srt/layers/attention/triton_ops/decode_attention.py:29` 从
`sglang.srt.layers.attention.triton_ops.fp8_sm70` 导入编解码，但该模块**在工作树
中不存在**（`ModuleNotFoundError`，安装副本也没有），而 triton 后端真正加载的是
`sglang/kernels/ops/attention/{decode,extend}_attention.py`（`triton_backend.py:168`），
这两个活跃内核原本**完全没有 FP8 分支**：`--kv-cache-dtype fp8_e5m2` 能启动、
池容量翻倍，但 attention 把 FP8 字节当 FP16 读，数值是错的（静默错误）。

因此本轮把编解码落回**活跃内核**，并确认执行来自工作树：

- `python/sglang/kernels/ops/attention/fp8_sm70.py`：新增
  `fp8_e5m2_bytes_to_fp16`（`(byte << 8).view(float16)`，精确位转换）与
  `fp8_sm70_decode_fp16(raw, is_e5m2)`；E4M3 保留软件反量化
  （`fp8_e4m3fn_to_fp32`，含 subnormal）。
- `decode_attention.py`：`_fwd_kernel_stage1` 与 `_fwd_grouped_kernel_stage1`
  增加 `SM70_FP8_KV/SM70_FP8_E5M2` 常量参数，K/V 载入后解码到 FP16，`q` 在
  FP8 路径下走 `q.to(tl.float16)`，MMA 仍为 FP16 张量核；启动器按 buffer dtype
  （`_sm70_fp8_cache_flags`）把 FP8 视图成 `uint8` 再传入。
- `extend_attention.py`：`_fwd_kernel` / `_fwd_kernel_unified` 同样处理。
- 由此 **per-tensor dtype 决定路径**：FULL 池 FP8、SWA 池 FP16 会在同一 launcher
  下各走各的解码分支，无需模型级开关。

## 2. 编解码正确性

`test/registered/unit/layers/attention/test_sm70_fp8_codec.py`（4 passed）：

- 256 个 E5M2 字节**逐位**等于 `torch.float8_e5m2 → float16`（NaN 载荷位是唯一
  差异：torch 会规范化 NaN payload，位宽转换保留原字节，故按 NaN 性比较）；
- 饱和极值 0x7B/0xFB → ±57344，subnormal 0x01/0x02/0x03 精确；
- E4M3 软件路径对 254 个有限编码与 torch 一致。

## 3. 三组配对数值（同 prompt、greedy 16 token、`return_logprob`）

| 组 | 1K mean/max 漂移 | 4K | 16K | 答案翻转率 |
|---|---|---|---|---|
| A FP16 | — | — | — | 0 |
| B E5M2 | 0.0366 / 0.0979 | 0.0270 / 0.0637 | 0.0196 / 0.0724 | **0/48** |
| C E4M3 | 0.0186 / 0.0664 | 0.0034 / 0.0163 | 0.0057 / 0.0127 | **0/48** |

E4M3 漂移约为 E5M2 的 1/2…1/8（尾数 3 位 vs 2 位）。两者在 48 个 token 上均无翻转。

## 4. 容量与峰值（mf 0.60，同参数）

| 组 | FULL tokens | SWA tokens | 冷启动峰值 |
|---|---|---|---|
| A FP16 | 400,384 | 79,872 | 11,727 MiB |
| B E5M2 | **801,024** | 160,000 | 11,773 MiB |
| C E4M3 | **801,024** | 160,000 | 11,781 MiB |

FULL 容量 **2.00×**（每 token 12,288 B → 6,144 B）。注意本组 B/C 的 **SWA 池也是
FP8**（沿用当前实现：`SWAKVPool` 对所有子池使用同一 dtype），因此 SWA 也翻倍。
任务要求的“SWA/Conv 保持 FP16”尚未接线（见 §7），FP16-SWA 下的容量会低于上表。

## 5. 热前缀 Extend（4K 已缓存 + k token，5 次中位）

| 组 | 5 | 8 | 10 |
|---|---|---|---|
| A FP16 | 169.3 ms | 169.3 ms | 169.6 ms |
| B E5M2 | 151.0 ms | 152.9 ms | 151.1 ms |
| C E4M3 | 151.0 ms | 151.9 ms | 152.9 ms |

FP8 在热 Extend 上约快 10%（缓存字节读少一半，解码到 FP16 后 MMA 不变）。

## 6. 能力回归（诚实口径）

本机**无外网**（`https://huggingface.co` 连接被重置），`datasets` 仅为桩，
`~/.cache/huggingface/datasets` 为空：**RULER、SQuAD 2.0、AA-Omniscience-Public
不可获取，本轮未运行**。不以自造样本冒充公开 benchmark，故正确率 / 幻觉率 /
弃答率**记为 NOT_RUN**；替代证据仅为 §3 的配对数值（答案翻转率、候选概率漂移），
它衡量的是“同一模型自身在两种精度下的偏差”，不等价于任务能力评测。

## 7. 未完成 / 下一步（不掩盖）

1. **per-pool dtype 未接线**：`SWAKVPool` 仍对 FULL/SWA 使用同一 dtype，
   Conv/SSM 本就在独立 mamba 池（FP16）。需要在 `SWAKVPool` 增加
   `full_dtype/swa_dtype` 并把容量核算（`_full_per_token`/`_swa_per_token`）、
   Host Pool 与 Extent 页布局按池读取，且 L3 命名空间按精度分目录。
2. L1/L2/L3 字节一致性、Graph ON/OFF、c1/c8/c32 × 1K/4K/16K/32K 全矩阵、
   溢出/饱和统计（unit scale）仍待测量；本轮已验证的是启动、配对数值、
   容量/峰值与热 Extend。
3. `triton_ops/*` 中指向不存在模块的旧导入（E047 残留）仍需清理或改为
   从 `sglang.kernels.ops.attention.fp8_sm70` 再导出。

## 8. 续行（per-pool dtype 接线现状）

已加 `SWAKVPool(swa_dtype=None)`：默认等于 `dtype`（其他模型行为不变），
并在 `model_runner_kv_cache_mixin` 两处 SWAKVPool 构造里传
`_swa_pool_dtype()`（FP8 时回落 `model_config.dtype`）。字节核算
（`get_kv_size_bytes`）本已逐池求和，故随 dtype 自动正确。

**实测未生效**：`--kv-cache-dtype fp8_e5m2` 启动日志仍显示
`SWA KV Cache is allocated. dtype: torch.float8_e5m2`，说明实际分配的混合池
不来自该构造点（`kv_cache_configurator` 另有构建路径），因此
“FULL FP8 + SWA FP16”尚未真正落地；等容量对比与混合精度容量数字**未测量**。
L3 命名空间分精度、`/v1/score` 候选概率评测、原 E055 性能全矩阵同样未做。

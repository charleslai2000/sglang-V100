# E064-E SM70 私有后缀 Decode 结果

## 结论

**OBSERVED：** 完成生产 TileLang kernel 参数分离与真实 V100 LFM3 FP16 b32 A/B；候选 split=8 在服务矩阵未形成一致的整机收益，故最终配置不保留 E064-E 调优覆盖，默认仍为 `suffix_splits=1, block_m=32, threads=256, block_n=64`。这不是对 split=8 的全局性能断言。E064-D 的 cache 修复保留。

硬件服务利用率来自 ForwardPassMetrics 的 duty_pct（GPU span / window），不是 NCU 硬件计数器。NCU 报告未命中目标 TileLang kernel，不能据此声称 DRAM/HMMA/occupancy 已测得。

## 单 kernel CUDA Event

真实形状：b32、GQA 16/4、D=128、page=256。每点 100 次测量；suffix buffer 有 8K 或 16K 私有 token，CUDA Event 分离 partial kernel 与 merge。

| 私有 suffix | split | partial ms | merge ms | 来源 |
|---:|---:|---:|---:|---|
| 8K | 1 | 1.777 | 0.029 | `repeat-8K.json` |
| 8K | 2 | 1.703 | 0.029 | `repeat-8K.json` |
| 8K | 4 | 1.749 | 0.029 | `repeat-8K.json` |
| 8K | 8 | 1.545 | 0.029 | `repeat-8K.json` |
| 16K | 1 | 3.364 | 0.027 | `repeat-16K.json` |
| 16K | 2 | 3.617 | 0.025 | `repeat-16K.json` |
| 16K | 4 | 3.675 | 0.026 | `repeat-16K.json` |
| 16K | 8 | 3.080 | 0.027 | `repeat-16K.json` |

Screen sweep 显示 `block_m=16, threads=64/128` 在 8K/16K 均较慢；`block_n=128` 8K partial 约 2.42 ms，劣于 64；`block_n=32` TileLang SM70 编译触发 `warp_col_tiles` assertion。无理由将其保留为支持候选。重复 kernel 数据显示 split=8 比 split=1 快约 13.0%（8K）、8.4%（16K），但未转化为稳定服务端收益。

## 完整服务 A/B

每次独立冷启动，CUDA Graph 开启，L1，decode workload 为 32 token，warm concurrency 8，rotate 3 轮、每轮新增 256–1024 tokens；FP16/E054 容量和 E064-D cache 代码相同。A=split 1，B=split 8。token/s 是该工具对 workload 统计的吞吐；decode_ms、micro_ms、gpu_ms 和 duty 是实际 forward-span 账本。多次样本避免用单次波动作结论。

| ctx/share | A/B | decode tok/s | warm tok/s | rotate tok/s | rotate decode ms | rotate GPU duty | cached / history recompute |
|---|---|---:|---:|---:|---:|---:|---|
| 16K/50% | split 1 | 914.3 | 1204.7 | 686.5 | 3893.6 | 95.9% | 0.9742 / 0 |
| 16K/50% | split 8 | 867.8 | 1202.3 | 689.6 | 3858.8 | 93.5% | 0.9742 / 0 |
| 16K/75% | split 1 | 556.5 | 1219.0 | 581.8 | 3115.9 | 94.8% | 0.9742 / 0 |
| 16K/75% | split 8 | 948.1 | 1425.5 | 753.9 | 3097.2 | 93.6% | 0.9742 / 0 |
| 16K/50% repeat 2 | split 1 | 890.4 | 1223.9 | 689.6 | 3889.8 | 93.9% | 0.9742 / 0 |
| 16K/50% repeat 2 | split 8 | 882.8 | 1211.8 | 687.2 | 3869.9 | 93.5% | 0.9742 / 0 |
| 16K/75% repeat 2 | split 1 | 1034.3 | 1059.3 | 745.6 | 3123.7 |  | 0.9742 / 0 |
| 16K/75% repeat 2 | split 8 | 957.0 | 1418.9 | 752.9 | 3090.2 |  | 0.9742 / 0 |
| 32K/50% | split 1 | 595.3 | 831.4 | 465.5 | 5853.1 | 94.9% | 0.9868 / 0 |
| 32K/50% | split 8 | 613.2 | 841.6 | 459.9 | 5802.9 | 95.8% | 0.9868 / 0 |
| 32K/75% | split 1 | 726.2 | 1064.8 | 526.9 | 4273.9 | 94.8% | 0.9868 / 0 |
| 32K/75% | split 8 | 726.2 | 1076.0 | 527.4 | 4236.6 | 94.5% | 0.9868 / 0 |

16K/50% 与 16K/75% 各重复一组配对。16K/50% 两次吞吐近乎中性；16K/75% split=8 warm 吞吐均较高，但 decode span 与 rotate 吞吐仅小幅改善，GPU-duty 指标在 repeat2 的遥测记录为空，因此不据 warm 单一吞吐改变默认。32K/50% decode 是 E064-D 的真实缓存恢复矩阵，A/B 均 history recompute=0，rotate 缓存率 0.9868；32K/75% 也均 0 重算，缓存率 0.9868。所有配置均保持 CUDA Graph，数值核验日志中 split=8 相对参考的 maxdiff 约 `6e-5` 至 `4.9e-4`。

rotate token/s 的变化可能受服务负载及请求调度噪声影响；以 decode-span 与 GPU duty 一并核对，split=8 对 32K/50%、32K/75% 基本中性；16K/75% 有较明显提升，但不能推广至 16K/50% 和 32K。故未设置默认 split>1。

## NCU / 硬件利用率限制

NCU 报告被归档为 `e064e_ncu_suffix_child.ncu-rep`。NCU 的 `--launch-count 1` 采到了 PyTorch 随机张量初始化 kernel；目标 TileLang JIT kernel 在 NCU 子进程重放/捕获路径没有被枚举（导入报告仅包含 `distribution_elementwise_grid_stride_kernel`）。因此没有目标 kernel 的 DRAM 带宽、HMMA、active warps、occupancy 或 CTA 限制读数。服务级 GPU duty 来自真实 forward telemetry；不把 profiler 超时采样当硬件计数。

## 最终实现及验证

- `_kernels_shared_decode.py` 增加独立 `suffix_block_n` 并纳入 kernel cache key；共享 prefix 参数未变。
- `triton_backend.py` 支持受限候选环境参数：`SGLANG_V100_SHARED_SUFFIX_SPLITS/BLOCK_M/THREADS/BLOCK_N`。记录的 12 次服务账本包含 Trace/validation 变量以外的 A/B 环境保持一致；默认 split=1。
- `py_compile`、`git diff --check`、共享 Decode 与 SWA Extend 相关测试通过（前一轮 532 passed、59 skipped、49 subtests passed）。kernel 的 split=8 输出与 split=1 生产路径在服务日志数值误差范围内。
- E064-D 32K/50% Trace ON/OFF 实测及原始账本见 `../E064c-swa-extend/E064d-cache-boundary.md`；本轮 32K/50% 轮换仍为 cached 0.9868，history recompute=0。

## 未解决的性能瓶颈

私有后缀 kernel 的服务耗时被完整模型中其他阶段（micro-extend、host scheduling、其余 decode attention/conv）共同决定；split-KV 单核并行收益在服务级不稳定。NCU 无目标 kernel 指标，硬件内核瓶颈归因仍 unresolved。

# E064-E SM70 私有后缀 Decode 筛选

## 问题

在 LFM3/V100 shared-prefix decode 中，为私有后缀独立选择 split-KV、`block_m`、threads 与 `block_n`，能否降低 FULL attention 与完整 Decode Forward 时间？不改变公共前缀参数、FP16、LSE merge 或 E064-D cache 行为。

## 实验对象与身份

代码基线 `v100-harness@23a0832641c5e86e715264909fe1c3007b993901`；Tesla V100-SXM2-16GB、LFM3 FP16、page 256、b32、四组各 8 rows、GQA 16/4、head_dim 128。使用生产 TileLang `_decode_partial_kernel` 及 shared merge。

## 变量与控制

先对私有后缀 8K、16K 测试 split=1/2/4/8 与 block_m/threads=(32,256),(16,64),(16,128)，公共前缀固定现行值。只在胜出 block_m/threads 下比较 suffix block_n=32/64/128。控制版本、输入 KV、Q、前缀/私有页、迭代与 CUDA Graph/服务配置一致。数值比较对照当前配置并检查完整 shared result。

## 测量步骤

1. 单 kernel stage 用 CUDA Event 预热后计时；保留完整前缀、suffix、merge 时间。
2. 对最佳候选运行 NCU，采集 DRAM/HMMA/SM、active warps/occupancy、Waves/SM、寄存器和 shared-memory CTA 限制。
3. 把候选接入 backend，并在 graph capture 前预编译所用配置；确认 CUDA Graph 与完整 Forward 的时间。
4. 真实验收 16K/32K × 50%/75% shared：b32 decode、c32 warm、c32 rotate（新增 256–1024 tokens），核对请求账本、缓存重算、pool invariant 和数值。

## 判据

仅保留在完整 Forward/服务端有净收益且数值语义一致的私有后缀配置。记录所有筛选失败项，不做无证据的全排列。E064-D 原始配置与收益作为对照。

## 状态

本轮实现与实测已完成。变量筛选、NCU 限制、A/B 结果与最终保留判定见 `results.md`。

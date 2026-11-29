# E054 — FP16 混合缓存容量优化（V100-16GB）

基线 `v100-harness @ 2d25ec333f`。固定 FP16 + CUDA Graph ON + Radix ON +
Extent L3 + page=256，只动已有参数：`--max-mamba-cache-size`、
`--swa-full-tokens-ratio`、`--mem-fraction-static`（SM70 JIT/graph 余量的
真实口径）。不引入 FP8、新调度架构或新缓存算法。

## 显存预算模型（实测）

设备侧可用 KV 预算 = `avail(pre-load) - slack(1 - mem_fraction_static) - 已驻留`。
每个 FULL token 的真实价格 = FULL cell + ratio × SWA cell
= 12,288 B + ratio × 10,240 B；每个 conv/ssm slot = 311 KB（`conv_state size`
实测 0.61 GB / 2,048 slots）。因此容量优化有三个正交旋钮：

1. `--max-mamba-cache-size`：conv/ssm slot 从 auto(9,482) 降到 2,048；
2. `--swa-full-tokens-ratio`：0.8 → 0.2，SWA 每 token 价格降到 2,048 B；
3. `--mem-fraction-static`：把原来 40% 的静态 slack 按真实峰值收回。

## 边界

- SWA 池必须满足窗口 + 页对齐 + 在途 prefill：窗口 256，page 256，故每请求
  下限 512 token；c32 活跃下限 16,384 token，生产配置给 130,816。
- Conv 池必须同时覆盖活跃请求（32）与其页级 checkpoint（每 256 token 一个）。
- 命中率不得用名义容量换：`evidence/e054_matrix_*.json` 与 hot-prefix
  benchmark 都以 L3 命中口径测量。

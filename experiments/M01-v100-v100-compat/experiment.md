# M01 — 官方 v1.0.0 在 V100 上的兼容性 PoC

## 问题与边界

以官方 SGLang `v1.0.0`（`168f85b3a1d85935da845cef2dd7fdd777329db1`）为基线，评估 Tesla V100 / SM70 能否在不升级驱动、不安装 CUDA 13 的约束下运行 LFM3 FP16，并识别相对当前 PyTorch 2.9.1+cu128 栈的最低必要适配。只做独立源码目录与隔离 Python 环境中的兼容性 PoC；不迁移 Cognitive Runtime/Micro-Extend，不改变主仓库正式源码及现有服务环境。允许在隔离 PoC 源码中做兼容适配，并在 `e067-v1.0-v100-compat` 独立分支提交、推送 WIP。

## 固定对象与变量

- GPU：Tesla V100-SXM2-16GB（SM70）；驱动 580.196.07；系统 CUDA 不变。
- 模型：现有 `/var/tmp/lfm3` LFM3 FP16 权重，只读复用。
- 源码：官方 tag `v1.0.0`，工作树在 `source/`。
- 对照：现有 SGLang V100 工作环境 PyTorch 2.9.1+cu128 / Triton 3.5.1 / FlashInfer 0.6.12 / sglang-kernel 0.4.3 的已存实测；PoC 优先验证 PyTorch 2.9.1+cu128，另验证 PyTorch 2.14.1+cu126 核心栈。不得安装 CUDA 13，也不得升级驱动。
- 配置：单卡 LFM3 FP16；具体 attention/cache/page-size/graph 参数在首次可运行启动前冻结，并在结果中与对应 E064/E046/E047 对照匹配或明确标注不可匹配项。

## 程序与测量

1. 检查官方依赖对 CUDA 13 的声明；只在隔离环境内选择 cu126 轮子和运行 LFM3 所需依赖，记录所有跳过/替代项及 ABI 后果。
2. 先验证 Torch SM70 架构、Triton kernel 实际执行、`sglang-kernel` import/可用算子，并查明 width-7 Short Conv 实际实现来源。必要兼容补丁仅落在 `source/`，逐项做正确性对照。
3. 使用相同权重和请求在 PoC 版本上做 SDK 推理与 HF 数值/输出对照；覆盖 prefix/cache 命中、CUDA Graph、正常完成、Abort 及 FULL/SWA/Mamba 混合缓存资源回收。
4. 测量加载峰值/稳态显存、KV 可用容量、短请求吞吐与 E064 代表性延迟/吞吐；只有配置、请求和遥测完整匹配时才作数值对照。
5. 保存命令、环境清单、GPU/驱动身份、运行日志与可复核脚本；分别标为 OBSERVED / INFERRED / UNRESOLVED。

## 验收条件

必须完成真实 V100 上官方源码路径的 LFM3 FP16 推理和上述正确性/缓存/资源回收检查；完成可比的性能与显存测量，或逐项说明由真实执行证据确定的不可比/阻断原因；给出软件栈、必要适配、兼容成本和迁移建议。源码检查、导入、编译或少量单测不能替代真实运行。所有改动仅在隔离实验树；主工作树/已验证环境不变。最终记录 commit SHA 与工作区状态。

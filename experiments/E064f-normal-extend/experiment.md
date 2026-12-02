# E064-F Normal Extend 优化

## 问题与范围

基于 `v100-harness@024aa225cbb14183f6cc8bdbb3e78cf09d468a1e`，在保留 E064-E 默认和 E054 FP16/KV 容量的前提下，优化 LFM3 SM70 FULL TileLang paged prefill 的 Normal Extend，并建立服务级最终性能基线。禁止重新搜索私有后缀参数。

## 变量与控制

对象 Tesla V100-SXM2-16GB / LFM3 FP16 / page 256 / L1 与已验证 C-8 L3 配置。采用实际 16K/32K 历史前缀、50%/75%共享与 256–1024 输入 tokens。固定 SWA Extend fast path、Decode 与 suffix 参数。比较 TileLang `(block_M, block_N, threads)`：基线 `(32,128,256)`，候选 `(32,64,128)`、`(32,64,256)`、`(64,64,128)`、`(64,64,256)`；chunk size 1024/2048/4096。仅完整服务有稳定净收益者才采纳。

## 方法

1. 读取 E064-C/D Trace 与 E064b FPM 账本，基于真实 forward span 分类 FULL/SWA Attention、GEMM、Conv、metadata 与 scheduler/CPU dispatch。
2. 用 E064b `run.py` 进行 b32 Decode、c32 Warm、Normal Rotate (1024in/256out) 与既有 64-output 高频 Rotate；核验请求账本、cache reuse、物理池占用、FPM budget。候选在 16K/32K 和共享比例矩阵筛选，正式测量关闭 VERIFY/DEBUG。
3. NCU 用 server initialized/JIT warm 后的 attach 与实际 TileLang kernel regex，记录启动命令、kernel 名称、SM/DRAM/active warp/occupancy 等；不采随机初始化 kernel。
4. 最终基线包含 L1 四种服务负载与 L3 C-8，记录冷启动资源、吞吐/延迟、细分耗时和实际缓存容量。

## 判据

数值与缓存语义不变；配置须在真实 Normal Extend 服务吞吐/墙钟与 GPU forward budget 中表现出稳定净改善，且不回退 Decode/Warm 或内存容量。否则保留 E064-E 默认与 chunk=2048。所有失败和未测指标如实记录。

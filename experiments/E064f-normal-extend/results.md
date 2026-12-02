# E064-F Normal Extend：结果与最终基线

## 结论

### OBSERVED

V100-SXM2-16GB / LFM3 FP16 的 32K、50%共享、b32、1024 输入/256 输出轮换中，TileLang `(M32,N64,128线程)` 的两次 clean 运行分别为 788.8 tok/s（20.77 s；4217/3997 ms Extend，P50 186.8/187.2 ms），对比两次默认 `(32,128,256)` 757.5/760.3 tok/s（21.63/21.55 s；4846/4859 ms，P50 225.7/225.6 ms）。该场景 Extend 占用下降约 13%，服务吞吐提高约 3.8%–4.1%。候选16K Decode为1113.0 tok/s，配对基线为1150.6；Warm为1476.0对1488.1 tok/s。Tile `(M32,N64,256)`与`(M64,N64,256)`在16K/50%轮换分别858.3、879.9 tok/s，均低于默认1135.4；M64/N64/128编译 layout infer conflict。真实 C-8 L3两组冷目录结果分别是 chunk2048 393.5 tok/s、chunk4096 421.2 tok/s；cache-hit及其他延迟指标有差异。

### INFERRED

32K/50% Normal Extend 中 M32/N64/128值得保留为场景化候选继续检验，但不能成为通用推荐。C-8 chunk4096有潜在收益信号，但当前 workload/cache 状态样本不足以归因于 chunk 配置。

### UNRESOLVED

16K/50%更重等长轮换候选记录受 JIT 编译/异常执行时长影响，不能支撑其净性能结论；chunk1024/2048/4096未完成同形状长Normal Extend全矩阵；长Normal Extend kernel级FULL/SWA/GEMM/Conv/metadata/CPU dispatch完整分解与对应NCU counter未测。默认仍为 `(M32,N128,256)`、chunk 2048。

**未采纳** chunk=4096：C-8 L3 在两组独立冷存储运行显示 throughput 较 chunk=2048 高约 7.0%/7.6%，但 cache hit 与调度分布有差异；单一 workload 且未完成 L1 配对 Normal Extend 矩阵。16K/50% chunk4096 仅1070.8 tok/s、Extend 3486 ms/12次；chunk1024 对应的高吞吐样本没有任何 Normal Extend，因此不能比较。32K/75% chunk4096样本也没有 Extend。chunk=2048 保持生产默认。

TileLang `(M32,N64,256)` 与 `(M64,N64,256)` 在16K/50%轮换分别858.3、879.9 tok/s，均低于默认1135.4；M64/N64/128 编译 layout infer conflict。没有发现足以改变默认的通用 tile/chunk 配置。

## 固定配置与运行方法

沿用 E064-E Decode 默认，无 suffix 参数搜索；所有正式服务运行关闭 `SGLANG_TL_VERIFY`、Prefill/SWA Extend debug 与 verify。固定 LFM3、本机V100、FP16、page=256、b32，池配额为 E054 FP16 配置，峰值服务显存 13,533 MiB。L1 矩阵使用 E064b `tools/run.py`；C-8 使用 E063 integrated harness。完整输入、shared fraction、输出长度、轮次、环境变量、账本与物理池记录位于 `evidence/*.json`。

测试集合：16K/50%、32K/75%各含 b32 Decode、c32 Warm、1024in/256out轮换；16K/50%与32K/50% 64-output 高频轮换。32K/50% Normal Extend 配置 A/B 固定相同 workload。所有有效轮换 ledger history-recompute=0；cache fraction 0.9697–1.0000。无历史 pinning、容量提升或缓存语义弱化。

## 正式服务基线

单位 tok/s；Normal Extend 的 FPM 时间是 CUDA graph forward 样本的聚合毫秒，不是端到端墙钟分项。`duty` 为 forward GPU 窗口 busy比例。

| 真实上下文 / 共享 | 场景 | 吞吐 | Extend forward 总时长/次数 | Micro Extend | Decode | Busy |
|---|---|---:|---:|---:|---:|---:|
| 16K / 50% | b32 Decode 64 output | 1460.2 | — | 258.7 ms | 4993.2 ms | 93.62% |
| 16K / 50% | c32 Warm | 1488.1 | — | 520.8 ms | 10063.7 ms | 96.14% |
| 16K / 50% | 1024in/256out rotate | 1135.4 | 3253.8 / 21 | 333.9 ms | 10365.7 ms | 96.70% |
| 32K / 75% | b32 Decode 64 output | 1282.0 | 275.5 / 1 | 399.8 ms | 5507.6 ms | — |
| 32K / 75% | c32 Warm | 1314.9 | 277.1 / 1 | 788.8 ms | 11096.7 ms | — |
| 32K / 75% | 1024in/256out rotate | 949.8 | 4831.5 / 20 | 462.0 ms | 11389.1 ms | — |
| 16K / 50% | 64-output 高频 rotate | 645.5 | 6333.2 / 41 | 273.8 ms | 5331.7 ms | — |
| 32K / 50% | 64-output 高频 rotate | 440.7 | 9369.3 / 40 | 427.7 ms | 7973.6 ms | — |
| 32K / 50% | 1024in/256out rotate，tile 默认 | 757.5–760.3 | 4846.5–4858.5 / 21 | 404.3–446.1 ms | 15663.8–15675.2 ms | 96.75%–? |
| 32K / 50% | 同场景 M32/N64/128 candidate | 788.8（两次） | 3997.4–4217.1 / 21–22 | 411.7–484.9 ms | 15661.9–15707.8 ms | 98.04% |

候选对照有一次并发/编译污染样本 (655.9 tok/s、37.47s)，不用于结论；上表只列两次 clean 候选和两次 clean 默认。首次启动前有 JIT 预热/环境波动，服务 ready 时间约71–79 s；启动耗时不是请求吞吐。C-8 冷启动见下文。

## Normal Extend 耗时预算与归因边界

### 真实长 Extend 的端到端 FPM

32K/50% 的1024in/256out rotation 中，默认 Extend forward 21个，总计4.85 s、均值231 ms、P50约226 ms、P90约265 ms；M32/N64/128候选两次合计4.00/4.22 s，均值约191/192 ms，P50约187 ms。forward窗口中同时含 FULL/SWA Attention、GEMM、Conv、norm/elementwise、metadata，以及运行时/调度工作；不能把其聚合时间全部归因给单一 prefill kernel。候选分别减少 Extend GPU/forward预算 13.4%/17.5%，但其他decode与micro变动且场景外端到端证据不稳定。

### Trace 只提供短 Extend 的 kernel breakdown

归档 `evidence/e064c-extend-64t.trace.json.gz` 是既有 E064-C 的64-token Extend（batch 8），**不是本轮 256–1024-token Normal Extend**。三个 EXTEND 窗口各约86.8–87.1 ms，kernel约26.55 ms（约30.5% busy）：FULL `attn.prefill` 14.9 ms、GEMM 8.2 ms、elementwise 1.46 ms、另一路 `attn.prefill_triton` 1.03 ms；SWA/Conv在这些窗口不是显著分项。跨全部 trace 统计的 Conv kernel累计约2.3 ms（0.5%），SWA 12.7 ms（2.6%），但混有Decode窗口，不能作为Normal Extend专属占比。trace 无法独立识别 metadata 与 scheduler/CPU dispatch，host_ms为0是 trace instrument 对host区间未覆盖，不代表没有派发开销。不要将短Extend kernel百分比外推成1024-token成本。

## Chunk 检验

* L1 16K/50% chunk4096 有真实轮换 Extend：1070.8 tok/s、墙钟15.30 s、12次 Extend共3485.9 ms；默认2048同形场景1135.4 tok/s、14.43 s、21次共3253.8 ms。由于调度到的 Extend 数及 batching 不同，不是严格配对，观测无增益。
* chunk1024 的16K/50%证据为1185.5 tok/s、6.91 s，但 ledger 0 Extend token/forward（只warm+decode）；不可作为Normal Extend结果。32K/75% chunk1024只有一条 Extend（152.4 ms）与一个短轮换样本，不足以筛选；32K/50%在固定池容量启动 OOM，16K配对亦遇池容量启动失败。
* chunk4096 的32K/75%样本为1282 tok/s、0 Extend forward/token，纯Decode命中场景，不是chunk比较。
* C-8 L3 使用E063 workload（40 sessions×20 turns，max parallel64），每次独立冷extent目录，峰值 FULL使用约652,800 tokens（池峰值约99.8%）、HiCache host约656K tokens；完整E054容量不变。chunk2048冷启87.1s、墙钟549.73s、393.5 output tok/s、1.537 req/s、cache-hit 0.7569、avg/p99 TTFT 6.712/34.858s、latency23.519s、TPOT65.91ms、storage-prefetch-hit 1.030M。chunk4096冷启83.1s、墙钟515.19s、421.2 output tok/s、1.645 req/s、cache-hit0.7558、TTFT6.154/29.469s、latency22.701s、TPOT64.89ms、storage hits1.699M。另一次同4096运行430.7 tok/s，而初次2048（不同冷热目录运行背景）384.0 tok/s；因会话/cache-hit/drop调度不同且重复有限，该结果仅是 C-8 候选信号，不足以指定生产chunk。完整记录 `c8-l3*.json`。

## NCU 真实目标采集

修正了早期 NCU 时序：使用 E064-E 的真实 TileLang kernel driver，确保分配/JIT/首次编译与 warmup 在采集前完成，launch `main_kernel` 且仅过滤目标函数；采集结果 `evidence/suffix-ncu-sm70-warm.ncu-rep`。命令语义为 `ncu --target-processes all --kernel-name-base function --kernel-name regex:main_kernel --launch-skip 4 --launch-count 1 --metrics ... profile_suffix.py ...`，前4次launch用于初始化/JIT/预热，第5次目标launch。报告唯一kernel为 `main_kernel`（grid 4×8×32，256线程），GPU时长1.774 ms。V100观测：DRAM吞吐约303.3 GB/s、读取量约537 MB、SM throughput 27.2% peak、active warps 24.6%、123寄存器/线程、47.1 KiB shared/block；寄存器/shared各限制到每SM 2 blocks，warps限值8，waves/SM 6.4。数据摘要与`.ncu-rep`为 `evidence/suffix-ncu-sm70-warm.json`及`suffix-ncu-sm70-warm.ncu-rep`。仅可用于本报告中suffix synthetic kernel 的结构校准，**不是 Normal Extend prefill kernel 的硬件 counter**；它使用1.77ms的suffix decode partial形状，与Normal Extend的attention形状不同。早期 attach 无进程、错误 `--target-processes`、函数过滤错误等失败没有报告数据。Normal Extend 目标 kernel NCU 当前未实测，架构瓶颈仍需真实长Extend profiling。

## 推荐配置与待解瓶颈

* 生产保留 TileLang prefill `(M32,N128,256线程)`、chunked prefill 2048；Decode suffix 保留 E064-E 默认。E064F变量默认关闭，未改变生产行为。
* `(M32,N64,128)` 可作为未来32K/50% Normal Extend候选继续复测，但不要作为全局默认：尚缺16K/32K多上下文、多shared fraction、完全匹配队列调度的重复A/B及其独立精度矩阵。
* 主要实测瓶颈：Decode占较长服务窗口的主要部分；Normal Extend聚合FPM下降可带来小幅32K/50%轮换服务改善，但scheduler/metadata/host breakdown尚缺。C-8性能受HiCache命中、extent恢复、调度及Extend共同影响，单个chunk跑分不能做因果归因。
* 要解决的关键测量空白是长Normal Extend trace/counter：需要在稳定、实际1024-token批次上分窗采样FULL/SWA Attention、GEMM、Conv、metadata及CPU调度，再按同一缓存状态和队列逐项A/B。现有64-token trace只可作短Extend参考。

## 有界回答

该轮未找到可安全提升为生产默认的 Normal Extend tile 或 chunk 配置。基于32K/50% 1024-token Extend的两次clean A/B，M32/N64/128带来局部、可重复的FPM改善及约4%服务吞吐提升；但16K Decode/Warm有轻微回退，其他tile候选回退，16K/32K完整配对及长Extend分解不齐，因此选择保留默认 `(32,128,256)` 和 chunk2048。C-8 chunk4096信号与单次长Extend证据尚不足采纳。NCU只测到真实suffix decode kernel，不测Normal Extend prefill kernel；这是结论的明确限制。

## 正确性、失败与复验

* 单测：Prefill Extend context、SWA Extend、SM70 shared-prefix decode 三组 32 passed；py_compile、git diff --check通过。
* NCU：旧 attach 使用方式未附加到目标；改用真实kernel launcher后成功过滤`main_kernel`。但并未采到Normal Extend kernel，因此依然不声称其SM利用率/DRAM/occupancy。
* Tile编译失败：M64/N64/128触发TileLang layout infer conflict；不记录为性能结果。M32/N64/256与M64/N64/256可运行但端到端回退。
* 32K/50% chunk1024/部分16K候选服务因固定SWA池容量启动失败；不增大内存规避。chunk4096某些证据因账本无Extend而作废，不拼接为有效样本。
* 所有正式采集关闭VERIFY/debug；每次 run 的 `boot`, `context`, `budget`, `physical`, `ledger` 原始证据在evidence目录中。仅采纳真实匹配场景数据，污染样本单独列出。

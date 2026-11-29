# E056 — LFM3 性能基线与瓶颈定位（进行中）

基线 `b95ed87993`。基准配置固定为 E054 FP16 生产配置（FULL 654,080 /
SWA 130,816 / conv 2,048 slot / graph ON / radix ON / max-running 32 /
page 256 / context 36864），E4M3 混合精度作为独立实验组。

## 已完成

### 1. checkpoint 身份改为内容 SHA-256

`hicache_storage.checkpoint_identity()` 现在：

- 远端：使用已解析的不可变 revision（前 12 位）；
- 本地：把每个 checkpoint 文件（`.safetensors/.bin/.json/.pt/.gguf`）的
  **字节内容**流式 SHA-256（文件名 + 内容一起入摘要），返回 `sha<16位>`；
- 仅凭文件名/大小不再构成身份。

实测：`/var/tmp/lfm3` → `shac8a83abb44013cba`（哈希 3.4 GB 约 19 s，一次性启动
开销）。运行期确认进入 Extent 身份：

```
hicache.data_-var-tmp-lfm3_0_1_kvfull-float16-swa-float16-sunit-v1_revshac8a83abb4_pg256_pl
```

回归用例 `test/registered/unit/mem_cache/test_checkpoint_identity.py`（4 passed）：
同名同大小不同内容必须不同身份、内容不变幂等、revision 优先、路径缺失为未知。

### 2. 工具入库

`tools/{e054_boot,e054_load,e055_probe,e055_choice}.py`：启动+NVML 峰值采样、
stress/matrix/capacity/hotprefix 负载、配对 logprob 漂移、Yes/No 与 A/B/C/D
候选评分（E055 遗留脚本一并归档）。

## 未完成（本轮未执行）

- 四类计算路径矩阵（Full Prefill 1K–32K、Normal Extend +256/1024/4096、
  Micro-Extend +5/8/10 × bs1/2/4/8、Decode bs1/8/16/32 × 前缀 1K–32K）；
- C-8 Agent 综合基线（40×20/800 req、Poisson 8 rps、seed 42、disable-auto-run）
  与 T010 长上下文负载；
- L1-only 三档中的综合基线（L1+L2/L1+L2+L3 留 E059）；
- perf_telemetry / DeviceTimer / FPM / hicache_request.v1 的四路径耗时分解；
- 瓶颈定位与可优化时间预算结论。

这些都需要长时间在役服务与多次复测，本轮上下文预算已用尽，未执行即不报告数字。

### 3. 首轮 A/B：chunked prefill 2048 → 8192（负结果，未采纳）

配置其余项同 E054 生产（mf 0.82 / mamba 2048 / ratio 0.2），单次测量：

| 长度 | 冷 prefill 基线(2048) | chunked 8192 | 变化 |
|---|---|---|---|
| 8K | 5,486 ms | 8,633 ms | **+57%** |
| 16K | 20,329 ms | 20,403 ms | ±0 |
| 32K | 77,964 ms | 77,154 ms | −1% |
| 峰值 | ~15,405 MiB | 15,931 MiB | +526 MiB |

结论：加大 chunk 既不缩短长上下文 prefill，又抬高显存峰值并劣化 8K。
**不采纳**，维持 `--chunked-prefill-size 2048`。这说明 32K prefill 的超线性
不是 chunk 切换开销，而是每 chunk 的注意力量随已缓存前缀线性增长
（O(n²/ chunk)），需从注意力内核或 prefix 复用侧解决，属新算法范畴。

证据：`e054_matrix_CH8K.json`。

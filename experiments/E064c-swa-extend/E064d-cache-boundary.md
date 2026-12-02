# E064-D 缓存窗口边界与 staging

## 实施

基于 `e99082d0c3`，保留 E064-C 的 SWA Extend 快速路径。

- `_match_prefix_helper` 返回实际调用 Validator 的 verdict 给 trace，避免诊断路径再次调用有状态 Validator。
- `_swa_h2d` 按数据用途隔离 pinned staging，并使用 CUDA Event 确认 H2D 已消费 host buffer 后才复用；复制未完成则分配另一缓冲，不同步 CUDA stream。
- TileLang SWA Extend 限定于已验证的 LFM3、SM70、page/window=256、16/4 heads 和 head_dim=128；其它配置回退。
- SWA 发布/驱逐、checkpoint 和 eviction 诊断由 `SGLANG_E064C_TRACE_CACHE=1` 控制，默认关闭。

## 根因与修复

E064-C 的失败发生于插入发布之后，不是 SWA 值从未分配：缓存复测的逐请求轨迹显示叶子在 publish 时 `SWA=True`，随后释放记录指向持有 Mamba checkpoint 的窗口节点。根本原因是 FULL eviction 的队列没有把 Mamba checkpoint 当作完整恢复边界；Full 驱逐会 cascade 删除同节点 SWA，SWA 容量紧张时 checkpoint 与窗口失配，32K/50% 请求只能退回共享前缀。

按组件统计确认 SWA 池有真实压力：请求 512 个 SWA token 时可用量约 2,304，实际释放 512。E064-D 调整 FULL victim priority：普通叶子优先，携带 Mamba checkpoint 的节点延后驱逐，但不是 pin；容量不足时仍可回收。SWA eviction 在已验证的 LFM3 page/window 几何下先遍历非 checkpoint 窗口，并在只剩边界时回退驱逐，确保 allocator progress。未更改 FULL/SWA/Mamba match gates、未 pin 全历史，也未增加池容量。

一次 insert-side 窗口裁剪实验因空闲不变式暴露 SWA allocator conservation 失败，已撤销，没有进入最终改动。

## 真实 GPU 验收

配置：V100-SXM2-16GB、LFM3 FP16、L1、32K/50%、b32、decode、同一 E064-B harness，`mem_fraction_static=0.82`、page 256、SWA ratio 0.2、Mamba cache 2048。

| 结果 | E064-C 基线 | E064-D Trace ON | E064-D Trace OFF |
|---|---:|---:|---:|
| 历史重算 tokens | 180,224 | **0** | **0** |
| cached fraction | 0.8281 | **1.0000** | **1.0000** |
| new prefill tokens | 180,256 | **32** | **32** |
| wall | 22.45 s | **1.72 s** | **1.67 s** |
| throughput | 45.6 tok/s | **595.3 tok/s** | **613.2 tok/s** |

Trace ON/OFF 的缓存账目完全相同；Trace OFF 吞吐比 Trace ON 高约 3%，表明诊断插桩没有参与无追踪性能结果。每个第二轮请求 cached 32,768 个历史 token。该矩阵的收益包含私有后缀从重算变为命中，不应解读为 attention kernel 的孤立提速。

数据副本：`evidence/e064d-cache-32K50-trace-on.json`、
`evidence/e064d-cache-32K50-trace-off.json`；原始结果在
`/var/tmp/e064c_cache_32K50.json`、`/var/tmp/e064c_cache_32K50_off.json`。
服务器日志 `/var/tmp/e059_srv_E064b_cache-32K50.log`（本轮日志在不同 run
间追加，按启动时间 02:38、02:53、03:01 分段）。GPU 进程按 harness 清理后为 0 MiB。

## 验证

- `test_swa_extend_fast_path.py`: 18 passed。
- `test_unified_radix_cache_core.py` + `test_unified_radix_cache_insert_walk.py`: 514 passed、59 skipped、49 subtests passed。
- `git diff --check`、受改动 Python 文件 `py_compile` 通过。
- 一次未通过的缓存核心测试是 64-token 窗口 fixture；修正为仅对已验证的 page=256/window=255 几何启用边界避让后，整组复跑通过。

## 限制

实测改善以固定 32K/50% b32 连续 warm/rotate 后的冷私有后缀 decode 为准。FULL + Conv + SWA 的联合边界仍受容量制约，必要时仍可淘汰；这不是永久保护承诺。E064-D 的单矩阵不替代 16K/32K 全热服务和轮换吞吐矩阵。此次验收不声称完成这些矩阵。

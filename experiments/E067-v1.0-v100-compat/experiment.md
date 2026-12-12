# E067：v1.0 V100 分页 Micro-Extend 所有权

## 问题与假设

验证事务式 Micro-Extend 在 `page_size=256` 下是否只释放事务新分配的 FULL 页，不释放 live request 的历史页或借用尾页；检查 Commit、Discard、真实 Abort、FULL-to-SWA 映射恢复及 LFM3 分数一致性。

## 对象与边界

- 对象：`experiments/M01-v100-v100-compat/source`，基于 E068 accepted commit `2bf07b664842852883c39f9843b9ffb5642cedb3` 的未提交实验改动。
- 硬件/服务：V100 16 GiB，LFM3 FP16，TP=1、PP=1、page size 256、非 overlap、Radix disabled、max running requests=2。
- 范围：当前单请求认知事务路径；不代表 Radix enabled、批量或生产替换支持。

## 控制输入与步骤

- 复用 E068 SDK、事务协议、服务调度和 E068 教师强制分数 Oracle；不改冻结 attention/kernel、生产 cache policy、driver 或 CUDA。
- SDK 场景包括 11-token 短提示与 4,462-token 长提示的 Append、Probe、CandidateScore、SequenceScore；额外用户文本场景产生 4,095 prompt token，首个 decode pending token 后 committed prefix=4,096，测试跨越 FULL 页边界的 3-token Append。
- `SGLANG_E066_HOLD_PENDING_MS=5000`；SDK 在 pending 状态触发已认证 Abort 路径（双请求）。启用 running-request、tree-cache sanity、KV page ownership/duplicate-free invariant。BUSY 阶段严格总内存检查设为默认关闭；一次开启它的 4,095-token chunk-prefill 失败摘要保存在 `evidence/e067-busy-mem-check-failure.txt`：观察到 `uncached=4096` 后 scheduler 退出。因此不将该 BUSY 检查作为通过证据。
- 分数 Oracle 必须与服务分时独占 GPU；长提示输入的每个评分位置及两种参考 chunk size 均须完整。

## 测量与证据

- SDK 输出：`evidence/e067-{short,page-boundary,window,pending-abort}-sdk.json`。
- 服务端逐事务证据原始文件：`/var/tmp/e067-paged-tx-evidence.jsonl`；仓库保留脱敏聚合终态 `evidence/e067-paged-transaction-summary.json`。
- Oracle：`evidence/e067-score-oracle-window.json`；原生 Decode 对照：`evidence/e067-native-regression.json`。
- 单元测试：`source/test/registered/unit/managers/test_micro_extend_paged_reservation.py`。

## 判定要求

Commit 只转移本事务写入的 suffix 页；Discard 与 Abort 只回收事务拥有的页；评分误差不超过固定 `0.02`；服务无 ownership / tree / scheduler fatal invariant；空闲时 FULL、SWA、Mamba 与请求池回到零活跃占用。仅在以上证据充分后，才考虑 E067 限定范围的接受；生产替换及未测拓扑不在本实验授权范围。

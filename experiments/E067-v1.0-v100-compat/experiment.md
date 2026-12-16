# E067：v1.0 V100 分页 Micro-Extend 所有权

## Owner decision — 2026-12-16

E067 dynamic batching PoC is **ACCEPTED WITH KNOWN NUMERICAL LIMITATIONS** within its approved experimental scope; production replacement remains **NO-GO**. The owner decision accepts the documented score/span limitations without changing the `0.02` tolerance. Existing numerical FAIL records and the unclassified historical Strict BUSY failure remain unchanged. E068 remains frozen and out of scope.

## 问题与假设

验证事务式 Micro-Extend 在 `page_size=256` 下是否只释放事务新分配的 FULL 页，不释放 live request 的历史页或借用尾页；检查 Commit、Discard、真实 Abort、FULL-to-SWA 映射恢复及 LFM3 分数一致性。

## 对象与边界

- 对象：正式仓库 `/data/workspace/3rdparty/sglang-1.0`，候选分支 `e067-v1.0-v100-compat`；E068 accepted commit `2bf07b664842852883c39f9843b9ffb5642cedb3`。
- 硬件/服务：V100 16 GiB，LFM3 FP16，TP=1、PP=1、page size 256、非 overlap、Radix disabled；正确性与性能覆盖 c2/c8/c32（max_mamba_cache_size=4/16/64）。
- 范围：验证分页事务、批量路径整改及 c2/c8/c32 合成性能对照；不代表 Radix enabled 或生产替换支持。

## 控制输入与步骤

- 复用 E068 SDK、事务协议、服务调度和 E068 教师强制分数 Oracle；不改冻结 attention/kernel、生产 cache policy、driver 或 CUDA。
- SDK 场景包括短提示与 4,462-token 长提示的 Append、Probe、CandidateScore、SequenceScore；额外用户文本场景产生 4,095 prompt token，首个 decode pending token 后 committed prefix=4,096，覆盖跨页 Append/Commit、Probe Discard 与真实 pending Abort。
- SDK pending Abort 在 live reservation 证据出现后执行；服务启用 running-request、tree-cache sanity、KV page ownership/duplicate-free invariant，strict BUSY memory check 开启。早先开启 strict check 的 chunk-prefill 失败保留于 `evidence/e067-busy-mem-check-failure.txt`；本轮 page-256 服务矩阵须单独记录，不能抹去该失败。
- 分数 Oracle 必须与服务分时独占 GPU；长提示输入的每个评分位置及两种参考 chunk size 均须完整。批量路径另要求真实两主 Req 持有者与两事务 holder 同时有效、ForwardObserver 行切片及逐行独立 Oracle。

## 测量与证据

- SDK 输出：`evidence/e067-{short,page-boundary,window,pending-abort}-sdk.json`。
- 服务端逐事务原始日志和 page-ID/mapping 快照保存在 `/data/tmp/e067-candidate-commitorder-tx.jsonl`；汇总指针与判读记录为 `/data/tmp/e067-latest-run-findings.json`。临时日志不是仓库验收物。
- Oracle：`evidence/e067-score-oracle-window.json`；原生 Decode 对照：`evidence/e067-native-regression.json`。
- 单元测试：`test/registered/unit/managers/test_micro_extend_paged_reservation.py`。

## 判定要求

Commit 只转移本事务写入的 suffix 页；Discard 与 Abort 只回收事务拥有的页；评分误差不超过固定 `0.02`；服务无 ownership / tree / scheduler fatal invariant；空闲时 FULL、SWA、Mamba 与请求池回到零活跃占用。仅在以上证据充分后，才考虑 E067 限定范围的接受；生产替换及未测拓扑不在本实验授权范围。

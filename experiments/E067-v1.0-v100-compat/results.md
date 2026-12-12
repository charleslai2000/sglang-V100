# E067 结果：v1.0 V100 分页 Micro-Extend 所有权

## 2026-12-12 最新候选复验

- 在 Commit 顺序修订后的候选源码上，V100 LFM3 FP16、page=256、TP1/PP1、非 overlap、Radix disabled、strict BUSY memory check=true 的完整 SDK 矩阵运行至 `ALL_SDK_CASES_COMPLETED`。34 条 transaction 记录：pending 17、commit 6、discard 8、aborted 3；服务日志未匹配到 Scheduler fatal、Full/Window Pool Mem Leak、StateCheckError 或 AssertionError。原始日志在 `/data/tmp/e067-candidate-commitorder-{tx.jsonl,server.log}`，汇总在 `/data/tmp/e067-latest-run-findings.json`。
- 实际跨页 Append/Commit span `[4096,4099)`，reservation FULL page `4352`→SWA page `1`；committed length `4096→4099`，reservation owned `true→false`。真实 Probe Discard span `[4096,4098)` 保持 committed `4096`，记录 FULL page `4352`→SWA page `7`。跨页 Abort 两次记录 page `4352` 对应 SWA page `4`/`8`，均 `finish_reason=abort`、无 completion token、committed length保持 `4096`。这些 tuple 是 live reservation 快照，不是物理页映射释放后的逐值恢复证明。
- 矩阵完成并等待 native retire 后，Prometheus usage 的 token/FULL/window/SWA/Mamba 均为 `0.0`；FULL/window available capacity 分别为 `790528/4096`。服务随后停止，V100 使用量回到 `0 MiB`。
- 最新 reservation 单测 `5 passed`；变更模块、SDK/harness `py_compile` 通过，根仓及源码子仓 `git diff --check` 通过。Invariant checker 测试仍因隔离环境缺少 `datasets` 未能收集。此前保留的 strict BUSY 失败记录仍有效；该次矩阵通过不追溯消除旧失败。
- 本轮矩阵未重新产生 E068 scoring Oracle 输入，沿用既有 E067 Oracle 证据而不将其说成本次复测。矩阵后的 idle 回收证据与本轮运行分别记录，未宣称针对每种 transaction 的物理页 before/after 映射都已逐值验证。

## OBSERVED

- PoC 修改保持在 E068 accepted 基线上：`micro_extend.py` 跟踪 borrowed-tail 页 FULL-to-SWA 映射并在 release 时恢复；`page_size>1` 时仅释放 suffix 中新拥有的整页；调度层仅在 native allocator 暴露 FULL-to-SWA mapping 时允许分页。reservation facade 同时兼容 `allocator` 与 `_allocator`。
- 真实 V100 LFM3 FP16 服务配置：page=256、TP1/PP1、非 overlap、Radix disabled。运行 19 个 controller RID，共 133 条事务记录：pending 67、commit 26、discard 36、aborted 4。所有记录的 repetition-penalty state 与 formal history 相等。
- **跨页 Commit**：SDK 真实提示 4,095 token；pending decode 使 committed prefix=4,096。Append 的 forward span `[4096,4099)`；pending 记录 `kv_committed_len=4096`、事务 reservation owned=true；Commit 后 `kv_committed_len=4099`、owned=false。详见 `evidence/e067-paged-transaction-summary.json`。
- **Abort**：4 个真实 pending 事务均有 pending→aborted 终态；Abort 前后 committed prefix 保持不变，SDK 返回 `finish_reason=abort`、无 completion tokens（`e067-pending-abort-sdk.json`）。
- **Discard**：Probe、CandidateScore、SequenceScore 的 36 个终态均为 discard；记录保留原 committed prefix，不转移 reservation 所有权。长提示多次跨窗口/页区域运行未出现 `KV page use-after-free`、duplicate-free、tree sanity、running-request、Scheduler fatal 或 cognitive operation 错误。
- **E068 scoring Oracle**：长提示 Probe、CandidateScore、SequenceScore 全部通过，固定 tolerance=0.02；最大绝对差分别为 `0.008503`、`0.009686`、`0.018997`，参考 chunk size 256/2048。Oracle `verdict=PASS`、errors=[]。
- **原生 Decode 回归**：两条服务 greedy 输出与基准 token 序列相同。
- **资源回收**：重启后服务 idle，Prometheus 指标 `num_running_reqs=0`，`token_usage/full_token_usage/window_token_usage/swa_token_usage=0`，FULL/window/SWA used tokens=0，Mamba used=0，pending/prealloc usage=0。
- **验证**：paged reservation 测试 `3 passed`；两个修改模块 `py_compile` 通过；PoC `git diff --check` 通过。真实事务 forward latency：n=66，min/median/max=`47.06/51.34/176.42 ms`；非人为 hold 的 decision 样本 n=15，min/median/max=`1.54/3.91/98.67 ms`。
- **WIP source commit**：`3b26b9e260c54b098d8dc12a46fea7f9f7cf484e` (`E067: support paged Micro-Extend ownership`)，已推送到 `origin/e067-v1.0-v100-compat`。标签 `e067-v1.0-v100-wip` 指向同一 SHA，明确不是 acceptance/tag，也不扩展 E068 接受范围。源码相对 E068 的完整 diff 保存在 `evidence/e067-diff-from-e068.patch`（SHA-256 `71ff0fbe681d853f6090335e895c90b4174cd3d3ce9eb17b6bee294b56a4dc76`）。

## 失败与偏差

- 初次 “pending-abort” 请求实际正常完成；修正了服务/SDK 共用事务证据文件并重新执行。之后 Abort 证据确认有效，旧结果不作为 Abort 证明。
- 曾在服务运行时启动 GPU teacher-forcing Oracle，Oracle OOM（仅约 430 MiB 可用）。该次运行失败且不作为任何数值结果；停止服务、GPU 独占后重跑 Oracle 得到上述有效结果。
- `SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY=1` 时，4,096-token chunk-prefill 在 allocator 中有 `uncached=4096`、尚未归属 request owner 的阶段触发 Full Pool Mem Leak，并导致服务 watchdog 退出。该失败已保留于运行记录；最终测试将该 BUSY 严格总内存检查设为默认关闭。KV 页 use-after-free/duplicate-free、tree sanity、running-request 检查仍开启；idle pool 通过独立指标和既有 idle 检查确认。因此本结果不声称 BUSY 总内存检查通过。
- 目前 `e067-page-boundary-sdk.json` 对应的第一请求为跨页 Commit 记录；同目录 SDK 文件可能被后续矩阵重写，权威的 boundary span/owner 证据是 transaction summary 中相同 RID 的服务端事务记录。

## INFERRED

- 在所测单请求、page=256 的配置中，跨页 Append 将 committed length 从 4,096 推进到 4,099，reservation 所有权转移信号一致；Probe/Score Discard 与 Abort 均不推进 live committed length。活跃 ownership/tree invariants 无报错，idle 池计数归零，与借用 live 页且只释放 transaction-owned 整页的实现相符。
- 此证据支持该受限路径下 FULL page 的事务所有权行为；并非对任意页边界、并发/批处理、Radix cache 或所有 FULL-to-SWA 映射情形的证明。

## UNRESOLVED

- 事务遥测未导出物理 page ID 列表；不能仅凭本结果断言每个物理尾页映射值逐项相等。映射恢复有 focused mock 单测覆盖，但需要更强的真实映射快照才能宣称物理映射逐值验证。
- BUSY 总内存断言的 chunk-prefill 暂态分类仍未修复；真实问题与检查误报的区别尚未通过专门分析解决。
- E067 改动仍未提交/推送；尚无候选 tag、harness commit/gitlink 或 clean worktree。当前结果是实验验证，不是合并或生产验收。

## 有界回答

在 V100 LFM3 FP16、TP1/PP1、非 overlap、Radix disabled、page size 256 的单请求范围内，真实 SDK/服务证据显示跨页 Append Commit、Probe/Score Discard、pending 双 Abort、评分一致性与 idle 资源回收均通过；严格 BUSY 总池检查失败并被明确排除，物理 FULL-to-SWA 页映射逐值不变量仍未有真实快照证据。故只能认定 **E067 有条件的实验性验证**，不能扩大 E068 page-size-1 接受范围，也不能声称生产替换可用。

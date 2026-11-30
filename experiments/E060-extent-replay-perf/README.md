# E060 — Extent L3 WAL 回放性能

## 摘要

E059 测得 L3 重启 841 s，其中 769 s 落在 extent 后端构造内，并随存储内容增长
（较小存储 281 s）。原因是 E059 用 SIGKILL 停服、没有 checkpoint，重启必须回放
未持久化的 WAL；旧 `replay_records` 对每条 `GROUP_COMMIT` / `DROP_SLOT` 扫描全部
staged 状态，回放代价随帧数平方增长。

本轮把回放改为索引驱动（反向索引 + 成员 id），并让 `_open_active_wal` 复用启动
恢复已解析的帧。磁盘格式、持久性规则和提交语义不变。

- 32.4 MB / 85,500 帧的 E059 形状 WAL：**1374.6 s → 13.7 s（100×）**，摘要一致。
- 20 GB 存储 + 32.4 MB WAL 的真实 `ExtentFileBackend` 启动：见
  [`evidence/backend_boot_ab_32m.json`](evidence/backend_boot_ab_32m.json)。
- 同一重建 fixture 上顺序恢复 metadata 后的真实 `sglang.launch_server` 配对启动：
  legacy 1765.7 s，current 103.1 s。两腿启动前 GPU 0 MiB，正常 stop 后各 3 MiB。
  见 [`evidence/server_boot_ab_paired.json`](evidence/server_boot_ab_paired.json)。
- 32K 上下文 Decode 单步 GPU span（DeviceTimer/FPM）：中位数 13.63 ms、
  P90 13.67 ms（31 个 span）。

## 结论范围（重要）

- E059 的 19 GB 现场 `/data/t011/tmp/e059_l3` 已按 E059 收尾要求删除，**未保留**。
  因此本轮 A/B 使用**重建的同形状 fixture**：稀疏 20 GB 数据文件 + 和 E059 相同
  帧混合的 WAL。它不是原始 Manifest/WAL，报告不把两者等同。
- fixture 的数据文件未写入任何页内容（`st_blocks = 0`），只用于启动耗时与恢复
  语义，不用于服务请求或命中率。
- `cache=0` 的 20 GB 空存储启动耗时为 85.1 s（含模型加载），说明 E059 的 841 s
  不是空存储构造的固定成本，与"随内容增长"一致。

## 实现（提交 `8e3f642d00`）

`python/sglang/srt/mem_cache/storage/extent/extent_metadata.py`

| 旧行为 | 现行为 |
|---|---|
| `GROUP_COMMIT` 遍历 `staged` 全部批次重建组快照 | `group_members:{group:{batch:[member_id]}}` + `batch_order` 直接取该组批次 |
| `DROP_SLOT` 遍历 `staged`/`installed`/`group_states` 三处全量过滤 | `slot_members` / `installed_by_slot` / `groups_by_slot` 只处理该槽 |
| 折叠阶段重新按成员对象比对 | 成员 id 唯一且保序，活跃位标记失效成员 |

保持不变：组快照时点语义、`GROUP_COMMIT` 重复/乱序拒绝、批内 `member_index`
连续性、`CLEAR` 语义、`DROP_SLOT` 代号严格递增、最终折叠顺序。

`python/sglang/srt/mem_cache/storage/extent/extent_file_backend.py` 与 WAL parser

- `ReplayResult.max_batch_id`：回放顺带记录已见最大 batch id。
- `_startup_metadata` 保存已解析的活动 segment 帧，`_open_active_wal` 直接复用，
  不再第二次 `pread` + 解析。
- 运行期 checkpoint 轮换会打开一个空 segment：保留 `_next_batch_id` 单调，
  不回落到 batch 1。
- `iter_segment_frames` 用 `memoryview` 切片；之前 `data[offset:]` 每帧复制整个
  剩余 WAL，是另一个二次复杂度来源。`decode_frame` 仍校验完整 CRC 并只复制当前
  frame 的有限 payload，不改变帧格式。

## 方法

| 工具 | 作用 |
|---|---|
| `tools/bench_replay.py` | 纯内存回放 A/B；`legacy_extent_metadata.py` 是 HEAD `0f59bc3b34` 的冻结副本 |
| `tools/backend_boot_ab.py` | 20 GB 稀疏数据文件 + WAL，真实 `ExtentFileBackend` 构造 A/B |
| `tools/server_boot_ab.py` | 同 fixture 顺序恢复后真实启动 server；legacy 侧用 `tools/legacy_replay_patch.py` 恢复旧回放、旧 parser 与重复活动 WAL 扫描，并记录资源清理 |
| `tools/diff_replay.py` | 随机帧流差分 fuzz，逐字段比对新旧回放结果 |
| `tools/decode_step_probe.py` | DeviceTimer/FPM GPU span 与 `/metrics` TPOT 对照 |
| `tools/summarize.py` | 由 evidence 生成下表 |

E059 harness 的停服改为先 SIGTERM 服务器进程树根、窗口内仍未退出才 SIGKILL，
使 backend `close()` 能写 checkpoint；这也是 E059 慢启动的直接诱因之一。

## 结果

| 测量 | legacy | current | 对照结论 |
|---|---:|---:|---|
| 纯回放，500 batch / 5,700 帧 | 8.75 s | 0.80 s | 10.9×，摘要一致 |
| 纯回放，2,000 batch / 22,800 帧 | 112.67 s | 3.88 s | 29.0×，摘要一致 |
| 纯回放，7,500 batch / 85,500 帧 / 32.4 MiB | 1,374.63 s | 13.68 s | 100.5×，摘要一致 |
| Extent backend，20 GB sparse data + 2.2 MiB WAL | 9.67 s | 2.18 s | 4.4×，50,000 entries / next batch id 相同 |
| Extent backend，20 GB sparse data + 33.0 MiB WAL | 1,374.13 s | 21.05 s | 65.3×，750,000 entries / next batch id 相同 |
| replay 相同、关闭活动帧复用 | — | 32.88 s vs 22.80 s | 帧复用节省约 10.1 s |
| replay/复用相同、仅换回旧 WAL parser | 239.15 s | 23.52 s | 10.2×，750,000 entries 相同 |
| 真实 server，20 GB / 85,500 帧同一 restored fixture | 1,765.7 s | 103.1 s | 配对顺序运行，stop 后两腿 GPU 均为 3 MiB |
| Decode GPU span，32K cached prefix | — | median 13.63 ms / P90 13.67 ms | DeviceTimer/FPM，31 spans |

已提交 commit `1e5450e0a0` 的信息把 227.71 s 与 21.05 s 直接并列，这是不严谨的：
227.71 s 来自启用 cProfile 的 run，不能与未插桩 wall time 相比。后续补做了
**无插桩**的同代码对照（`evidence/backend_parser_ab_32m.json`）：在同一 replay
与帧复用实现下，仅把 parser 换回旧实现即 23.52 s → 239.15 s，恢复条数
750,000 与 next batch id 7501 完全一致。profiling 记录仍保留在
`evidence/backend_current.prof.txt`（插桩总时长 37.64 s，不与 wall time 混用）。

## 最终配置

复测沿用 E059/E054 的单卡 V100 FP16 配置，不扩大 GPU KV 预算：

- GPU：Tesla V100-SXM2-16GB（SM70），TP=1；模型 `/var/tmp/lfm3`。
- `--mem-fraction-static 0.82`，`--max-mamba-cache-size 2048`，
  `--swa-full-tokens-ratio 0.2`，`--page-size 256`。
- `SGLANG_TL_PREFILL=1`、`SGLANG_TL_VERIFY=0`。
- L3：`--hicache-host-memory-fraction 0.6`，Extent `file_size=20G`、
  `extent_size=64M`；fixture 与 E059 LFM3 revision / KV dtype / layout identity 匹配。
- Host RAM 总量约 31 GiB；保留 fraction 0.6 与现有 10 GiB reserve，不扩大容量。

## 瓶颈与性能基线

cProfile 对最终 32.4 MB WAL 的**单独 profiling run**报告：`replay_records` 累计
25.53 s，`iter_segment_frames` 累计 7.94 s，`_restore_allocator` 累计 4.18 s；
Python `crc32c` 自身 7.14 s。cProfile 总时间 37.64 s 有插桩开销，不与未插桩
startup wall time 混用。当前主瓶颈已从全局扫描/重复读取转为线性的帧 CRC、payload
解码、成员索引构建和 allocator 恢复。

## 验证

| 项目 | 结果 |
|---|---|
| `test_extent_g1_metadata_unit.py` | 43 passed（含新增 DROP_SLOT 索引用例） |
| `test_extent_group_commit.py` | 10 passed |
| `test_extent_file_backend_unit.py` | 129 passed, 1 skipped |
| SIGKILL 恢复（无 close checkpoint） | 新进程重开后条目可读，页内容一致 |
| 恢复后 batch id 单调 | 恢复、checkpoint、再恢复三阶段保持单调 |
| 差分 fuzz | 两个 seed 各 400 cases、0 mismatch；见 `evidence/replay_diff_fuzz.json` 和 `evidence/replay_diff_fuzz_seed23.json` |

## 复现

```bash
export PYTHONPATH=/var/tmp/stubs:$PWD/python
PY=/data/t011/venv/sglang/bin/python
$PY experiments/E060-extent-replay-perf/tools/bench_replay.py --batches 7500 \
    --out experiments/E060-extent-replay-perf/evidence/synthetic_35mb.json
$PY experiments/E060-extent-replay-perf/tools/backend_boot_ab.py --batches 7500 \
    --dir /data/t011/tmp/e060-backend-ab-32m --profile \
    --out experiments/E060-extent-replay-perf/evidence/backend_boot_ab_32m.json
$PY experiments/E060-extent-replay-perf/tools/server_boot_ab.py --batches 7500 \
    --dir /data/t011/tmp/e060-server-ab --legs current,legacy \
    --out experiments/E060-extent-replay-perf/evidence/server_boot_ab_paired.json
$PY experiments/E060-extent-replay-perf/tools/summarize.py
```

fixture 目录由工具创建并用 `e060-fixture.json` 标记；工具拒绝清理没有该标记的
目录。测试后请删除 `/data/t011/tmp/e060-*`（每个含 20 GB 稀疏文件）。

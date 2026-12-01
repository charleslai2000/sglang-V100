# E064 — 真实推理循环的四组对照（A/B/C/D）

同一批 warmed 会话、同一个推理预算，只改变「循环如何续写」，用真实 GPU/HiCache
遥测区分：有效推理输出、真实新 prefill、历史尾部重复计算、探针计算、decode、
调度与 GPU 空闲。计算栈保持 E057–E063（TileLang prefill/decode/共享前缀 decode）
不变。

## 1. 负载设计

- 32 个逻辑会话，b32 GPU 常驻，共享前缀 = `--ctx × --shared-frac` 的前缀（同族
  会话前缀逐字节相同），每会话再拼 `--body-tokens` 私有 token。
- **统一 warm**：所有变体先用普通 `/generate` 把完整历史跑 1 token，使 KV 常驻
  （这是「正常知识加载」，单独记账，不混入推理循环）。
- 推理预算 `--gen 480`，分段 32–84 token（`--seg-min/--seg-max`）。

| 变体 | 续写方式 |
|---|---|
| A | 单次连续 `/generate`，不插探针 |
| B | 每 32–84 token 结束请求并**重新提交完整历史**（E063 harness 的模式） |
| C | 同样的分段，但走 **streaming session**：第一轮发历史，之后每轮发 0 token，服务端把上一轮输出接上（append-only，借用 FULL/SWA/Conv 状态） |
| D | A 的连续生成 + 完整前缀后 **`/v1/score` 评分探针**（5–10 token，无生成） |

不使用 `--enable-session-radix-cache`，不预置 P7 原生调度，不把 40 个逻辑会话
伪装成 40 路 GPU 常驻。

## 2. 四本账的口径

| 账 | 来源 | 定义 |
|---|---|---|
| token | 客户端逐请求记录 | 推理输出 = Σ`completion_tokens`；真实新 prefill = Σ(`prompt_tokens` − `cached_tokens`)；历史尾部重复 = 续写轮的新 prefill；探针 = 评分请求的 item token |
| compute | ForwardPassMetrics 每个 forward 一条 | `extend`（prefill 为主）/`micro`（≤16 token/req）/`mixed`/`decode` 的 GPU 毫秒与该阶段 token |
| time | 客户端 wall + FPM 区间 | 各阶段占 wall 的比例，GPU 空闲 = wall − Σ 内核执行 |
| capacity | `/metrics` 采样 | KV/host/L3 占用、命中、驱逐、备份、未满足预取、会话持有 token |

`op_budget` 的逐 forward 归因（E063 修正版）用于交叉验证：`step[...]` 标注是宿主
派发窗口，GPU 窗口是其中内核执行区间的并集。

## 3. 工具

| 文件 | 作用 |
|---|---|
| `tools/loop.py` | A/B/C/D 驱动，逐请求记录 prompt/cached/completion/logprob |
| `tools/run.py` | 起服务（L1/L2/L3）+ FPM span + `/metrics` 采样 + 运行变体，落一份 evidence |
| `tools/telemetry.py` | FPM span collector 与 `/metrics` 采样器（E064 自有，避免跨实验目录耦合） |
| `tools/ledgers.py` | 四本账计算、跨变体流对比、`--sqlite` 统一入库 |
| `tools/report.py` | 生成 `evidence/report.{md,json}` |
| `tools/trace_sqlite.py` | Kineto trace 入 SQLite，查询内核时间、step 窗口忙碌率、GPU 空闲间隔、CUDA runtime 同步调用栈 |
| `tools/stream_probe.py` | streaming session 诊断：逐轮 KV 继承、并发上限、挂起时 py-spy 抓栈 |
| `tools/run_matrix.sh` | 形状 × 变体矩阵批量运行 |

## 4. 修复：streaming session 续写被自己的行占满而挂死

32 个 streaming session、`--max-running-requests 32`：第一轮正常，第二轮全部挂死
（`num_running_reqs=0`、`num_queue_reqs=0`，请求停在 waiting queue 之外）。

- 定位过程：`--max-running-requests 48` 正常 → 与行预算有关；py-spy 显示调度器在
  `get_next_batch_to_run` 空转、会话轮次请求已到达调度器；`trace` 级临时日志显示
  `PREFILL_BREAK rows_avail=0` 之前就没有任何准入尝试。
- 根因：streaming session 从首轮起**长期持有自己的 KV 行**，续写轮是借用该行、不占
  新行；但 prefill 准入只看 `available_size()`。N 个会话 × `max_running_requests = N`
  时所有行都被会话持有，续写轮永远得不到调度（静默挂死，客户端无响应）。
- 修复：`Scheduler._waiting_held_rows()` 统计「将借用行的等待请求」，两处 prefill
  早退与逐请求行预算都把它计入；非会话负载不受影响（无 streaming cache 时返回 0）。
- 验证：32/32 会话 × 2 轮从 180 s 超时 → **22.0 s** 完成；单测
  `test/registered/unit/scheduler/test_streaming_session_row_budget.py` 4 passed。

## 5. 复现

```bash
export PYTHONPATH=/var/tmp/stubs:$PWD/python
export E059_PYTHON=/data/t011/repos/marlin_v100-g002/source/.venv/bin/python
export E059_MODEL=/var/tmp/lfm3
# 单个变体（新起服务、干净缓存）
/data/t011/venv/sglang/bin/python experiments/E064-reason-loop/tools/run.py \
  --variant C --label C-32K50-L1 --port 31003 --tier L1 \
  --sessions 32 --ctx 32768 --shared-frac 0.5 --gen 480 --keep-spans \
  --env="SGLANG_TL_DECODE=1;SGLANG_TL_SHARED_DECODE=1" \
  --out experiments/E064-reason-loop/evidence/C-32K50-L1.json
# 矩阵 + 报告
bash experiments/E064-reason-loop/tools/run_matrix.sh "32K:32768:0.5 16K:16384:0.5" "A B C D"
python experiments/E064-reason-loop/tools/report.py
python experiments/E064-reason-loop/tools/ledgers.py evidence/*.json --sqlite /var/tmp/e064.db
```

L3 需要可写的 `E059_L3_DIR`（`/data`、`/root` 不可写）与 `E059_L3_FILE=12G`（4G 会
触发 unified cache 驱逐 `KeyError`）。

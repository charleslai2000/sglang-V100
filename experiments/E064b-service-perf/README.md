# E064-B — 基础服务性能优化

基于 `b1c172f01a`（E064 四组结论与其两项修复），只做 P3.3：修正性能基准、优化现有
Extend 路径、精细性能诊断。不进入 P4，不开发 Operation 协议 / 原生 Probe / 32+8 调度。

计算栈与容量仍是 E054–E063 冻结值：FP16、`SGLANG_TL_PREFILL/DECODE/SHARED_DECODE`
全开、page 256、CUDA Graph、`mem-fraction-static 0.82`、b32。

## 1. 基准构造（复用 E061 已验证方法）

每个形状先 warm 两次再计时，构造完全复刻
`experiments/E061-longctx-decode/tools/probe.py`：

1. **shared**：把 `ctx × shared_frac` 的公共前缀单独 prefill 一次，使其在 device
   radix cache 中只存一份；
2. **history**：`batch=32` 个请求，每个是「公共前缀 + 独有后缀」，长度等于目标上下文；
   只有后缀是新 prefill；
3. **测量阶段**，三种负载：

| 负载 | 含义 | 每轮新增输入 |
|---|---|---|
| `decode` | b32 纯 Decode：每请求 ≤1 个新 token，然后连续生成 256 token | ≤1 |
| `warm` | c32 全热服务：streaming session，每轮发 0 token，服务端接上自己上一轮输出 | 0 |
| `rotate` | c32 稳态轮换：streaming session，每轮追加 256–1024 个新 token | 256–1024 |

**首轮必须带少量新 token**：实测当会话首轮 prompt 长度恰好等于已 warm 的长度时，服务端
会把最后一个 chunk 重新算（8192 prompt → cached 6144，而不是 8192）；生产请求总带新
输入，因此首轮发 8 个 token。这一现象由 `bench.py` 的注释记录，属于测量口径而非缺陷。

每个请求记录 `prompt_tokens` / `cached_tokens` / `completion_tokens` / 发送 token 数，
于是四本账可以直接分离：真实新增输入（客户端发送）、历史重算（`prompt − cached − sent`）、
有效输出（`completion`）、缓存命中（`cached / prompt`）。

物理共享用 `/metrics` 的 `kv_used_tokens` 对照 `batch × ctx`：前者应接近
`shared + Σ(每请求独有部分)`。

## 2. Extend 路径优化（`triton_backend.py`）

`_tl_prefill_page_table` / `_tl_prefill_build_ctx` 原来每次 extend 前向：

- 把整张 token 地址表 `req_to_token[req, :pages*page_size]` 拷成 int32 再切页首
  （b32/32K 是 32×128×256 = 104 万 int64），
- 调两次 device 标量回读：`seq_lens.max().item()` 与 `table.max().item()`，
  每次都要等整条流排空。

现在：

- **只 gather 页首 slot**：`req_to_token[req_idx[:,None], (arange(pages)*page_size)[None,:]]`，
  32×128 = 4096 元素，页面 id 仍是 `slot // page_size`；
- **页数来自 host**：`forward_batch.seq_lens_cpu`（本版本 extend 批次总会构建），
  没有 host lens 时才退回 device 回读；
- **padding 计划在 host 拼好再上传**：`qsl`/`seq`/`prefix` 由 `extend_seq_lens_cpu` 与
  `seq_lens_cpu` 直接算出（`prefix = seq − extend`），pinned 暂存 +
  异步 H2D，替代原来的 `torch.full` + scatter + `zeros` + 逐段拷贝；
- **页表校验成本为零**：页 id 是「本池 token slot ÷ page_size」，页数取自同一 pool 的
  K buffer，因此 `page < num_pages` 由构造保证；一次性证明该不变量
  （`token_to_kv_pool.size ≤ num_pages × page_size`）后不再每前向同步校验，
  `SGLANG_TL_PREFILL_VERIFY_PAGES=1` 可恢复逐前向校验（调试用），
  另有该开关下的**逐字段等价断言**（新页表/计划必须与旧实现完全相同）；
- **注意力输出原地写**：`paged_forward(..., out=o.view(-1, heads, dim))`，省掉一次
  `[tokens, heads, dim]` 分配与一次等长拷贝（2048-token chunk 时每层 8 MB × 6 层）。

旧实现保留为 `_tl_prefill_page_table_legacy` / `_tl_prefill_padding_plan_legacy`，
用 `SGLANG_TL_PREFILL_LEGACY_CTX=1` 切换，同一二进制内做 A/B。

### 实测（32K/50%，b32，steady state，来自 `TLPREFILL` 统计行）

| 路径 | ctx 构建 | 其中取页表 | 其中拼计划 | device 同步次数 |
|---|---|---|---|---|
| legacy | **3.50 ms** | 3.32 ms | 0.18 ms | 2 / 前向 |
| 现在 | **0.53 ms** | 0.36 ms | 0.17 ms | **0** |

### 正确性

- 元数据逐字段等价：288 个真实前向批次（含 chunked prefill、micro-extend、
  bs=30/31/32 的 padding 行）全字段 `torch.equal`，**0 处不一致**。
- 端到端：同负载两次 legacy 运行之间本身就有 18 个 greedy 翻转
  （mean |Δlogprob| 0.025，chunk 调度随缓存状态变化），新实现与 legacy 的差异
  是 15 个翻转 / 0.013——在噪声底内，且元数据已被逐字段证明相同。

## 3. 工具

| 文件 | 作用 |
|---|---|
| `tools/bench.py` | E061 构造 + 三种负载 + 请求级账本 |
| `tools/run.py` | 起服务、按负载分段收集 FPM span / `/metrics`、落证据 |
| `tools/analyze.py` | 负载表、每前向预算、物理共享、A/B 对比、Kineto 内核预算 |
| `tools/parity.py` | 两次运行的逐请求 token/logprob 对比 |
| `tools/run_matrix.sh` | 形状 × 负载批量运行（`E064B_ENV_SUFFIX` 传 A/B 开关） |
| `tools/suffix_ncu.py` | 私有后缀 decode kernel 的 NCU 驱动（硬件利用率） |

诊断开关（默认关、只读）：`SGLANG_E064B_DEBUG_EXTEND=1` 打印每次 Extend 逐层读的
KV 长度与 grid；`SGLANG_E064B_TRACE_MAMBA=1` 打印每个完成请求捐给树的检查点长度
（`ckpt=0` 表示什么都没缓存）；`SGLANG_TL_PREFILL_DEBUG=1` 每 64 次 Extend 打印
元数据构建成本；`SGLANG_TL_PREFILL_VERIFY_PAGES=1` 逐前向校验并做逐字段等价断言。

结果见 `results.md`。最重要的两条：1-token 微 Extend 的 5 个滑动窗口层用 Triton
extend 内核要 10.4 ms/层（同批层 Decode 只要 0.12 ms），占全热服务 wall 的 1/3；
32K/50% b32 时混合缓存钉不住全部 32 条私有后缀（b8 正常，32K/75% 正常）。

## 4. 复现

```bash
export PYTHONPATH=/var/tmp/stubs:$PWD/python
export E059_PYTHON=/data/t011/repos/marlin_v100-g002/source/.venv/bin/python
export E059_MODEL=/var/tmp/lfm3
# 全套证据：ab | tiers | latency | residency | profile | ncu
bash experiments/E064b-service-perf/tools/run_evidence.sh ab
# 单形状三负载
/data/t011/venv/sglang/bin/python experiments/E064b-service-perf/tools/run.py \
  --label opt-32K50-L1 --port 31100 --tier L1 --ctx 32768 --shared-frac 0.5 \
  --batch 32 --decode-tokens 256 --tokens-per-turn 64 --turns 4 \
  --new-min 256 --new-max 1024 --workloads decode,warm,rotate \
  --out experiments/E064b-service-perf/evidence/opt-32K50-L1.json
# A/B（legacy ctx builder vs 现在）
E064B_ENV_SUFFIX=";SGLANG_TL_PREFILL_LEGACY_CTX=1" \
  bash experiments/E064b-service-perf/tools/run_matrix.sh "16K:16384:0.5 32K:32768:0.5" legacy
bash experiments/E064b-service-perf/tools/run_matrix.sh "16K:16384:0.5 32K:32768:0.5" opt
python experiments/E064b-service-perf/tools/analyze.py
```

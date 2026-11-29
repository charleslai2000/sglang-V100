# E057 — TileLang FP16 Prefill（进行中）

基线 `8bd0f8c380`。

## 已完成

1. **环境**：`tools/setup-tilelang-sm70.sh` —— apt `libz3-4` + `/usr/local/lib/libz3.so`
   软链；`import tilelang` = 0.1.8，kernel 编译 ~4 s，V100（CC 7.0）正确执行。
   `z3-solver==4.15.4.0` 因 `files.pythonhosted.org` 下载停滞不可用。
2. **paged prefill 数值对拍**（`tools/tl_paged_prefill_oracle.py`）：
   `get_paged_kernel`（block_M=32 / block_N=128 / threads=256 / num_splits=1，
   page_block_size=256，D=128，heads=16/heads_kv=4，causal）对 FP32 SDPA 参考：

   - 离散物理页（`pages = (idx*7+5) % num_pages`）
   - 非对齐前缀（长度 600/1024/1300，前缀 512/0/1024）
   - 变长批次（extend 88/1024/276）
   - 结果：`max|Δ| = 0.048`，`mean|Δ| = 0.00063`（参考 absmax 0.991）→ **PASS**

   即该 kernel 在当前 page=256 语义下可直接用于 FULL Attention 计算。

## Oracle 收紧（本轮）

`tools/tl_paged_prefill_oracle.py` 修正后：

- **物理页不重叠**：`running` 按已分配页数递增（原来的 `+1` 会让相邻序列共享页）；
- **真正非页对齐前缀**：300、777（对 page=256 不整除），总长 600/1024/1300；
- **实际数值范围**：Q/K/V 取 O(1)（LFM3 post-RoPE 归一化后的量级），不再用 0.2/0.3 的宽松缩放；
- **紧阈值**：`2% × ref.absmax`（0.0127），而非固定 0.05。

结果：`max|Δ| = 0.00017`，`mean|Δ| = 1.3e-5`（ref absmax 0.636）→ **PASS**，
离散物理页 + 页错位前缀 + 变长批次下 kernel 数值正确。

## max_tokens 语义缺陷（本轮修复）

`_paged_adapter.paged_forward` 原先把**总 query token 数**当 `max_tokens` 传给
kernel，而 kernel 用它对**每一行**开 `ceildiv(max_tokens, block_M)` 个 tile，
于是变长批次会按 batch 倍数过开 tile 并读到别的序列的 Q 行。现改为
`max(query_start_loc[1:] - query_start_loc[:-1])`（最大单请求 Extend 长度），
并新增可选参数 `max_tokens_hint` 供调用方显式指定。

回归：`tools/tl_paged_forward_oracle.py` 走**生产适配层** `paged_forward`
（而非直接调 kernel），变长批次 extend = 88/1024/276、页错位前缀 300/777、
离散不重叠物理页 → `max|Δ| = 1.7e-4`、`mean = 1.3e-5`（ref absmax 0.636，
阈值 2%×absmax）→ PASS。修复前该路径不可用。

## 生产接线与 A/B（已完成）

`TritonAttnBackend.forward_extend` 在通用 kernel 之前分派（`SGLANG_TL_PREFILL=1` 开关）：

- `_tl_prefill_ready()`：仅 LFM3/SM70/FP16/causal/无 sink/无 score_mod/
  `sliding_window_size in (None,-1)`（FULL 层）/非投机/`is_extend()`；其余全部回落 Triton。
- `_tl_prefill_page_table()`：静态池按 token slot `// page_size` 取物理页，页表宽度固定
  `context_len/page_size = 144`；batch 向上匹配 `(1,2,4,8,16,32)`，padding 行
  `seq_len=prefix=0`、`qo_indptr` 重复末尾偏移（kernel 内 `T.If(bx*block_M < q_len)`
  保证零长行不读 Q）。
- `_tl_prefill_forward()`：K/V 用实际池的零拷贝四维 view（`[num_pages, 256, 4, 128]`），
  `max_tokens = forward_metadata.max_extend_len`，scale 用 `layer.scaling`。
- `_tl_prefill_warm_all()`：首次分派前编译全部 6 个 bucket，**3.5 s**（heads=16/
  kv=4/dim=128/pages=2556/width=144）；请求期日志中 `TileLang begins to compile` = **0**。

### 同配置 A/B（mf 0.82，唯一差异 `SGLANG_TL_PREFILL`）

| 长度 | Triton 冷 prefill | TileLang 冷 prefill | 加速 |
|---|---|---|---|
| 4K | 1,978 ms | **737 ms** | 2.68× |
| 16K | 6,328 ms | **2,368 ms** | 2.67× |
| 32K | 12,575 ms | **3,832 ms** | **3.28×** |

| 长度 | Triton L3 恢复(残留 prefill) | TileLang | 加速 |
|---|---|---|---|
| 4K | 1,621 ms | **401 ms** | 4.05× |
| 16K | 6,337 ms | **552 ms** | 11.5× |
| 32K | 12,652 ms | **737 ms** | **17.2×** |

峰值显存同等：15,395 MiB（BASE）vs 15,393 MiB（TL）。

### 正确性

Triton 与 TileLang 在同 prompt 上的 greedy 输出逐 token 一致（0/48 翻转），
`mean|Δlogprob| = 0.0007–0.0014`、`max = 0.0065` —— 与同配置 Triton 自身的
运行噪声底（0.0004–0.0016）同量级。

## 分派保护与每 Forward 元数据（本轮）

- `_tl_prefill_model_ok()`：仅 `hf_config.model_type == "lfm3"` 且 GPU CC == 7（SM70）；
- 仅静态物理池（`pool.page_size == self.page_size`）、FP16、`qk_head_dim == v_head_dim`、
  普通 causal、`custom_mask is None and mask_indptr is None`、非投机、`is_extend()`；
- `init_forward_metadata()` 清空 `_tl_prefill_ctx`；首次 FULL 层分派时构建页表与
  padding 计划（qsl/seq/prefix/4D view），**同 Forward 内 6 个 FULL 层复用**，
  消除逐层重建与 Host 同步；Micro-Extend / SWA / Decode / FP8 仍走 Triton。

## 跨层 KV 串用缺陷（已修复，推翻上一轮数字）

上一版把 `k4/v4`（具体层的物理池 view）放进了跨层共享的 `_tl_prefill_ctx`，
于是 6 个 FULL 层全部读第 2 层的 KV。修复：

- ctx 只保存 metadata：`heads/dim/heads_kv/num_pages/table/seq/qsl/pref`；
- 每层用 `pool.get_kv_buffer(layer.layer_id)` 取自己的 K/V（该接口内部
  `_wait_for_layer` 保留异步恢复等待语义），再构造零拷贝四维 view；
- 新增 `SGLANG_TL_PREFILL_DEBUG=1` 打印每层 K/V 指针。

实测 6 个 FULL 层指针互不相同（layer 2/6/10/14/18/22，k_ptr 与 v_ptr 各自独立）。
上一轮的 C-8 与算子预算数字均产自缺陷构建，**作废**，以下为本轮重测。

## 数值正确性（修复后）

同一输入下 Triton vs TileLang（64 token Extend，确保走 TileLang 分派）：

| 长度 | mean \|Δlogprob\| | max | 翻转 |
|---|---|---|---|
| 1K | 5.1e-4 | 1.8e-3 | 0/16 |
| 4K | 2.4e-4 | 6.6e-4 | 0/16 |
| 16K | 7.0e-4 | 2.6e-3 | 0/16 |

HF Transformers Oracle（`/var/tmp/lfm3_ref/*.npz`，TileLang ON，冷启动）：

| case | prompt | greedy ids | max logprob 偏差 |
|---|---|---|---|
| short | 12 | **一致** | 1.1e-2 |
| below_window | 200 | **一致** | 1.6e-4 |
| above_window | 300 | **一致** | 3.1e-4 |
| k1 | 1000 | **一致** | 3.0e-5 |
| k4 | 4096 | **一致** | 2.0e-5 |

Micro-Extend（`max_extend_len <= 10`）已强制回落 Triton：热扩展 5/8/10 token
复测 169.8 / 169.5 / 171.9 ms（与 Triton 基线 169.3/169.3/169.6 一致，无回归）。

## C-8 综合负载（L1-only，同 payload / seed / 缓存目录）

200 请求（40 clients × 5 rounds）：

| 指标 | Triton | TileLang | 收益 |
|---|---|---|---|
| Output tok/s | 242.08 | **686.11** | **2.83×** |
| Request/s | 0.946 | 2.68 | 2.83× |
| Median TTFT | 15.27 s | **3.23 s** | 4.7× |
| P99 TTFT | 52.00 s | **11.32 s** | 4.6× |
| Median TPOT | 58.4 ms | **29.7 ms** | 1.97× |
| P99 TPOT | 165 ms | **47.6 ms** | 3.5× |
| 命中率 | 0.674 | 0.657 | 同负载 |

800 请求（40 clients × 20 rounds，TileLang）：**完整跑完**，
output 193.47 tok/s、request 0.756/s、median TTFT 5.77 s、P90 65.98 s、
P99 116.29 s、median TPOT 62.4 ms。Triton 在同规模下 36 分钟仅完成 578/800
（上一轮记录，速率持续退化至 10 s/it）。

## 优化后算子预算（修复后，同负载）

| 项 | E056 Triton | 本轮 TileLang |
|---|---|---|
| envelope | 4.487 s | **1.636 s** |
| `attn.prefill_kernel` | 3,515 ms（90.6%） | **820 ms（67.1%）** |
| gemm.cutlass | 181 ms（4.7%） | 179 ms（14.7%） |
| gemm.volta | 46 ms | 45.6 ms |
| gemv | 38 ms | 37.9 ms |
| elementwise | 37 ms | 37.1 ms |
| GPU busy / idle | 86.4% / 608 ms | 74.7% / **415 ms** |
| host 派发 | 1,378 ms | 1,201 ms |

剩余瓶颈：prefill attention 仍 67.1%（820 ms），GEMM 14.7%（179 ms / 860 次 launch）。

## 未完成

`TritonAttnBackend.forward_extend` 的分派接线（KVLocPlan/`copy_page_table` 取物理页、
每 Forward 一次 metadata、零拷贝四维 view、seq_lens/qo_indptr/prefix_lens/scaling
传参）、A/B 开关、4K/16K/32K 与 Normal Extend 的耗时/TTFT 对比、C-8 综合负载、
PTX/SASS Tensor Core 确认 —— 本轮未执行（上下文预算耗尽）。生产路径仍走 Triton。

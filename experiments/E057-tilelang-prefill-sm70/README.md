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

## 未完成

`TritonAttnBackend.forward_extend` 的分派接线（KVLocPlan/`copy_page_table` 取物理页、
每 Forward 一次 metadata、零拷贝四维 view、seq_lens/qo_indptr/prefix_lens/scaling
传参）、A/B 开关、4K/16K/32K 与 Normal Extend 的耗时/TTFT 对比、C-8 综合负载、
PTX/SASS Tensor Core 确认 —— 本轮未执行（上下文预算耗尽）。生产路径仍走 Triton。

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

## 未完成

`TritonAttnBackend.forward_extend` 的分派接线（KVLocPlan/`copy_page_table` 取物理页、
每 Forward 一次 metadata、零拷贝四维 view、seq_lens/qo_indptr/prefix_lens/scaling
传参）、A/B 开关、4K/16K/32K 与 Normal Extend 的耗时/TTFT 对比、C-8 综合负载、
PTX/SASS Tensor Core 确认 —— 本轮未执行（上下文预算耗尽）。生产路径仍走 Triton。

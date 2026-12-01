# E064-C 结果

测量口径沿用 E064-B：`tools/bench.py` 的三负载（decode / warm / rotate），
L1 = 设备单层，`--batch 32 --decode-tokens 64 --tokens-per-turn 64 --turns 4
--warm-concurrency 8`，16K/32K 上下文 × 50%/75% 共享前缀。纯 decode 只认
FPM span 的 ms/步；吞吐取 wall 比值。

`off` = `SGLANG_TL_SWA_EXTEND=0`（原 Triton extend 路径），`on` = 快速路径，
同一二进制、同一固定配置（FP16、page 256、mem-fraction 0.82、SWA 比例 0.2）。

## 1. SWA Extend 快速路径（本轮主项）

| 形状 | 负载 | off tok/s | on tok/s | 变化 | extend off→on (ms) | extend p50 (ms) | micro off→on (ms) |
|---|---|---|---|---|---|---|---|
| 16K/50% | rotate | 424.2 | **643.0** | **+51.6%** | 12 772 → 6 609 | 329 → 162 | 512 → 280 |
| 16K/75% | decode | 1 211.8 | **1 374.5** | +13.4% | – | – | 426 → 260 |
| 16K/75% | warm | 1 306.5 | **1 442.3** | +10.4% | – | – | 1 628 → 1 105 |
| 16K/75% | rotate | 444.5 | **570.9** | +28.4% | 12 850 → 7 124 | 326 → 184 | 489 → 621 |
| 32K/50% | decode | 48.4 | **87.6** | +81.0% | 39 565 → 20 721 | 443 → 231 | 194 → 113 |
| 32K/50% | warm | 163.7 | **271.3** | +65.8% | 40 235 → 20 784 | 444 → 229 | 1 503 → 869 |
| 32K/50% | rotate | 142.8 | **230.6** | +61.5% | 48 285 → 26 466 | 432 → 232 | 101 → 120 |
| 32K/75% | decode | 918.4 | **970.6** | +5.7% | – | – | 498 → 383 |
| 32K/75% | warm | 990.6 | **1 092.3** | +10.3% | – | – | 1 831 → 1 280 |
| 32K/75% | rotate | 358.0 | **500.4** | +39.8% | 15 747 → 9 329 | 412 → 240 | 543 → 493 |

要点：

* extend 窗口内核时间约减半（1.5–1.9×），p50 每前向 443 → 231 ms（32K/50%）、
  329 → 162 ms（16K/50%）。
* **decode 每步不变**：32K/50% 1 885.0 → 1 884.8 ms、32K/75% 1 358.8 → 1 357.9、
  16K/75% 970.4 → 968.7 —— 快速路径只替换 extend，没有污染 decode 路径。
* 32K/50% 的吞吐提升最大，因为它的 extend 窗口最多（90 次/轮），且每次都是
  2048-token 分块；16K/75% decode 的收益只来自微 extend（1 token/轮/请求）。

### 逐层数值等价（`SGLANG_TL_SWA_EXTEND_VERIFY=1`）

同一前向既跑参考内核又跑快速路径，按层比较 `max|Δ|`（FP16 输出，用参考
`absmax` 归一）：

| 形状 | 负载 | 校验调用数 | 最差 max\|Δ\| | 最差 rel | bypass |
|---|---|---|---|---|---|
| 16K/50% | decode+warm+rotate（最终代码） | **2 337** | 2.4e-4 | **9.6e-4** | 0 |
| 16K/50% | rotate（分块路径首验） | 769 | 4.9e-4 | 8.5e-4 | 0 |

`bypass=0` 表示所有 SWA extend（1 token 到 2048 token、bs 1–32、共享前缀
16K/32K）都走了快速路径且都与参考内核一致；差异量级与 E064-B 元数据 A/B 的
FP16 归约噪声同阶。

### extend 长度扫描（bs 8，16K/50%，rotate，verify 开）

| 每次 extend 新 token | 走哪条路径 | 校验调用数 | 最差 max\|Δ\| | 最差 rel | bypass | 重算 |
|---|---|---|---|---|---|---|
| 5 | decode split-KV（rows=40 ≤ 64） | 225 | 2.4e-4 | 8.4e-4 | 0 | 0 |
| 10 | paged 窗口内核 | 225 | 2.4e-4 | 8.4e-4 | 0 | 0 |
| 256 | paged 窗口内核 | 225 | 4.9e-4 | 8.4e-4 | 0 | 0 |
| 1 024 | paged 窗口内核 | 257 | 2.4e-4 | 8.6e-4 | 0 | 0 |

窗口边界与变长批次由单测覆盖（`seq=256` 恰一窗、`seq=5000`、
变长 `[5000, 900]`、`[5000, 900] × [256, 40]`、`[2048] × [2048]`）。

### 三层一致性（16K/50%，rotate）

| 层 | tok/s | extend ms | extend p50 | cached | 重算 |
|---|---|---|---|---|---|
| L1 | 643.0 | 6 609 | 162 | 0.972 | 0 |
| L2 | 655.4 | 6 258 | 165 | 0.972 | 0 |
| L3 | 654.3 | 6 424 | 163 | 0.972 | 0 |

三层一致（±2%），cached 与重算账目完全相同 → 快速路径没有改变缓存/恢复语义。

### Trace 时间预算（`evidence/profiles/e064b-e064c-trace-on-rotate-TP-0.trace.json.gz`）

| 项 | 改前（E064-C 基线） | 改后 |
|---|---|---|
| `attn.prefill_triton`（旧 SWA extend 内核） | 932.8 ms = **44.0%** 内核时间 | **3.1 ms = 0.6%** |
| `attn.swa`（新窗口路径） | – | 12.7 ms / 105 次 = 0.12 ms/次 |
| 微 extend 窗口内 SWA 层（5 层） | 52.0 ms（10.4 ms/层） | **1.04 ms（0.21 ms/层）** |
| EXTEND 窗口占空比 | 64.8% GPU 忙 | 30.5%（窗口 87.0 ms / 内核 26.6 ms） |

微 extend 窗口已从「被 SWA 内核拖住」变成**宿主派发受限**：窗口 87 ms 里只有
26.6 ms 内核，其中 14.9 ms 是 6 个 FULL 层的 prefill。要进一步压这一半必须把
prefill 侧批处理/图化（E064-B 已列为 P4，未授权不碰）。

### 一次性预热成本

窗口版 TileLang 内核（`sliding_window_size=255`、`max_blocks=10`）编译很慢：
6 个 batch 桶共 **92.9 s**，全部发生在首次 extend（服务的 warm 阶段，不进
测量窗口）。若不做分桶，每个新 bs 会在**服务步内**编译一次（此前观测到单次
32.9 s 落在 rotate 窗口里，把 643 tok/s 拉低到 177 tok/s）。

## 2. 32K/50% b32 私有后缀丢失：定位结果

复现（`--tier L1`，decode 负载，32 请求 × 32 768 token，50% 共享前缀）：

* `cached 0.8281`、`new_prefill 180 256`、**重算 180 224 = 11 × 16 384**；
  warm/rotate 同形状为 0。
* `evicted_tokens_total` 全程只增 768 token（≈0），`kv_used_max 548 864`
  （FULL 池 654 080，使用率 83.9%）。

`SGLANG_E064C_TRACE_CACHE=1` 逐请求轨迹（`tools/cache_trace.py`）：

| 组 | 请求数 | insert 有效长度 | match dev | match full | SWA 分支 | MAMBA 分支 |
|---|---|---|---|---|---|---|
| 命中完整后缀 | 21 | 32 512–32 768 | 32 512 | 32 512 | 32 512 | 32 512 |
| 只命中共享前缀 | 11 | 32 512（MAMBA clamp 32 512） | **16 384** | 32 512 | 32 512 | 32 512 |

匹配遍历逐节点（`E064C walk`）：

```
命中组:   nodes=47 toks=32768 dev_nodes=47 dev_toks=32768 ok_nodes=9
          auxnone={'SWA': 29, 'MAMBA': 38}  tail=(751,256,dev=True, SWA=True)
丢失组:   nodes=46 toks=32512 dev_nodes=24 dev_toks=16384 ok_nodes=1
          noval=0  nohost=46  auxnone={'SWA': 44, 'MAMBA': 45}
          tail=(269,1792,dev=False, {'SWA': False, 'MAMBA': False})
```

结论（实测，不是推断）：

1. **不是 FULL**：`noval=0`，46 个节点全部持有 FULL 设备值；`full_kv_hit_length`
   走到 32 512。
2. **不是 Conv/Mamba**：`mamba_branching_seqlen=32 512`，两者都报告整条链可用；
   MAMBA 的 insert clamp 只是页对齐损失（32 768 → 32 512，256 token）。
3. **是 SWA 组件**：丢失组 44/46 个节点没有 SWA 设备值（`auxnone SWA`），
   SWA 校验器要求「自上一个缺口起连续 ≥ `sliding_window_size`」，
   连续缺口使 `device_prefix_len` 停在 16 384（共享前缀末尾）。
   命中组尾部节点 `SWA=True`，所以整条链都能过。
4. `--tier L1` 没有 host 后备（`nohost=46`），SWA 值一旦离开设备就不可恢复，
   于是 `req.prefix_len=16 384`，请求重算 16 384 token。
5. 用 `SGLANG_E064C_SWA_GATES=0` 关掉「SWA 门控前缀匹配」重跑：重算仍是
   180 224，**没有变化**，说明截断不是单纯的 `gates_prefix_match` 开关能消除的，
   而是 SWA 设备值本身在私有后缀上大面积缺失（池内被挤出/未保留到尾部窗口）。

影响面：这是 cache 所有权语义问题（SWA 组件在插入/淘汰时保留哪一段窗口），
不属于本轮 extend 快速路径的改动范围；修改它需要重新定义 SWA 组件在
`insert / evict / release` 三处的窗口保留契约，属于架构决策，本轮只做定位与
量化，不夹带未验证的语义改动（E064-B 的结论也是同样的边界）。

## 3. 改动清单（`python/sglang/srt/layers/attention/triton_backend.py`）

新增（`forward_extend` 内 SWA 分派，条件不满足即回原路径）：

* `_swa_extend_blocker`：SWA 池 / 因果 / 无 sinks / 无 spec / 非确定 / 非 DCP /
  `qk_head_dim == v_head_dim` / 无 logit cap / 无 custom mask / 有 host lens / FP16。
* `_swa_window_keys`：`sliding_window_size + 1` = 256（HF 语义，含当前 token）。
* `_swa_extend_rail`：每个新 token 一行窗口索引（互不重叠的扁平布局），
  `req_to_token` 用 `req_pool_indices` 行号索引，pinned 暂存缓冲复用。
* `_swa_extend_decode_forward`：复用 `decode_attention_fwd` 的 split-KV 内核
  （1-token / 少量新 token）。
* `_swa_extend_paged_ctx` / `_swa_extend_paged_forward`：分块 extend 走
  TileLang paged 内核，页表固定宽度、只覆盖「窗口 + 新 KV」的页，rail 起点
  按页对齐，前缀重基址为 `pref - start`，batch 分桶 + 首次预热。
* 开关：`SGLANG_TL_SWA_EXTEND`（默认 1）、`SGLANG_TL_SWA_EXTEND_DEBUG`、
  `SGLANG_TL_SWA_EXTEND_VERIFY`。

诊断（默认关，只读）：`SGLANG_E064C_TRACE_CACHE`（`unified_radix_cache.py`
insert/match 与 `unified_tree_core.py` 逐节点遍历）、
`SGLANG_E064C_SWA_GATES`（覆盖 `swa_gates_prefix_match`）。

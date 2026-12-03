# E065 认知内容结构化生成实验结果

## 冻结输入与硬件

- 基线 HEAD：`cc184f9efe37a0c0a0565d1f96c19778c9f82c8d`，分支 `v100-harness`。
- `system-01.md` SHA-256：`8400999ac91a725e0838390673cf494e02502e800f5241166cf0f1ef9508e8db`。
- `user-01.md` SHA-256：`f8c0ad292dea956661b8798e62e187474146d896a4091a3378b716164db547b6`。
- LFM3-1.7B `/var/tmp/lfm3`，V100-SXM2-16GB，FP16；Prompt 两文件原样分别作为 System 和首条 User；Thinking 关闭。固定 max 512 tokens，temp 0，三种模式同一请求。

## c1 结果

| 组 | 完成/结构 | 延迟 | GPU telemetry | 认知观察 |
|---|---|---:|---:|---|
| A 普通 | 512 token 截断，输出 `<cognitive_recruitment>...OperationRecruitment` 而非 CognitiveOutput，解析 0/1 | 3.83s | 512 spans，GPU 3.72s | 未执行目标 Overview |
| B 基础 Grammar | EOS，外层可解析，但 Retract 重复引用被 Validator 拒绝，0/1 | 1.61s | 178 spans，GPU 1.43s | 包含一条不相关冷却系统推断（误从 System 示例带入） |
| C Grammar+Schema | EOS，Parser/结构 Schema 通过，1/1 | 4.06s | 152 spans，GPU 3.28s | Cognitions 只有 Observation + 无依据的因果 Inference，没有嵌套 Attitudes；不算认知正确 |

最终 C 原始输出示例见 `c1-schema-acceptance.json.jsonl`：Observation 将四个命题合并在一个 Statement 中，表示 Wang Ning 相信 Li Ming 相信 P、希望实施且未决定参与；但没有任何 Attitude Frame 去标示主体/作用域。额外 Inference “通知可能导致李明相信已批准”无文本支持。结构/schema 合法率不等于认知正确率。

## c32 并发结果

每组 32 个 HTTP 200、32 个不同 rid，Prompt 在进程内固定为相同原文，Logprobs count 与 returned output token IDs count 均逐条匹配。所有请求均具有相同输出不构成串线证据（temperature 0、固定 prompt）；rid 不互换，c32 Schema 全部完成并解析。

| 组 | finish/解析 | 延迟 p50（请求墙钟） | GPU telemetry | 输出/token 情况 |
|---|---|---:|---|---|
| A 普通 | length 32/32；CognitiveOutput 解析 0/32 | 5.946s | 516 spans，GPU-sum 5.46s；运行数 max32、队列 max0 | 512 tokens ×32，模型延续 Recruitment 模板 |
| B 基础 Grammar | stop 32/32；严格语义 Schema 0/32（对 FR-222 等非既有 Cognition 的 Retract） | 10.103s | 217 spans，GPU-sum 2.84s；running max32、queue max16 | 仅 1 个唯一输出（确定性共享 prompt），有跨样例污染：凭空加入“filter blockage / cooling system”旧样例文本 |
| C Grammar+Schema | stop、Grammar/parser/schema 32/32 | 9.936s | 189 spans，GPU-sum 3.13s；running max32、queue max16 | 1 个唯一输出，32 个独立 rid；语义缺陷同 c1，未输出 Attitudes |

完整原始 c32 文本、response、IDs、逐 token Logprobs、finish reason 分别存 `c32-ordinary.json.jsonl`、`c32-basic.json.jsonl`、`c32-schema-final.json.jsonl`；对应 spans/metrics 为同名 `.telemetry.json`。c32 C 的 32 请求独立完成且 IDs/logprob 一致，但一次固定 deterministic 内容无法单独证明无任何服务层隔离 bug。

## 协议、约束及 token 边界

1. **Protocol 表达/解析反例**：FR-182 允许 filler group 内嵌 Frame，样例将 `[Provenance | ...]` 放在 Cognition Statement Frame 下。将其压平会丢失 Provenance 的附着关系。实现曾将该嵌套项误判为新 Cognitions filler，已改为解析成对应 Cognition 的子 Provenance；没有修改 CognitiveOutput 协议。
2. **Attitude**：FR-91 中 Holder 是 ReadOnly，且 FR-182 示例没有证明 `Holder` 可由模型提交。当前专用 Schema Grammar 不生成 Attitude，实测也未生成嵌套 Holder/Target；故“认知主体与嵌套作用域”验收失败。该边界应作为协议/运行时映射问题报告，不能偷偷把 Holder 改成可写，也不能伪造主体。
3. **语义泄漏**：B c32 在当前 User 及 System 示例下重复生成了来自其他实验文本的 filter/cooling-system Inference，C 在此特定输出中没有该误导内容，但产生自身无依据的因果判断。Grammar/Schema 无法保证内容事实性。
4. **完成 Token 边界**：已提供 `token_boundaries.py`，在 tokenizer offset mapping 基础上标记 Frame、Element、Provenance 等边界；`c32-schema-token-boundaries.json` 记录 32 条输出。**精确 token-ID 对齐失败**：响应 Token IDs (185) 和 standalone tokenizer 重编码 (183) 从位置 2 即分歧（响应有独立 `-`/`N`，重编码合并为 `-N`），所以边界文件只代表文本 tokenizer offsets，不能冒充生成时 token 归属/online Probe 的精确证据；需从服务端 token stream offsets 或准确 tokenizer special-prefix 上下文重建。
5. A/B/C 原始对照只有一个案例，内容固定、模型确定性；不能估计 generalization。Grammar 编译/Mask 独立耗时未由现有 API 暴露，端到端时延差包括生成长度、排队和缓存，不把差值冒充 Grammar overhead。

## 结论与未完成验收

真实 V100 三组及 c1/c32 均已运行，完整失败/成功样本已保存。当前只有 C 通过确定性 parser/schema；A/B 失败，所有模式均未满足复杂嵌套态度的认知验收。c32 Schema 端到端请求中位 9.936s，不能据单样本/混合请求算增量 Grammar 成本。Token 边界 offset 初步输出已保存但 IDs 对齐未通过。故本实验是**负结果/部分验收**，不能称认知结构化生成通过。

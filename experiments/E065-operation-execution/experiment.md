# E065 认知内容结构化生成实验

## 目标与范围

基于冻结基线 `cc184f9efe37a0c0a0565d1f96c19778c9f82c8d`，在现有 `/v1/chat/completions` 和 GrammarManager/XGrammar 上验证 CognitiveOutput 输出，不新增 Operation API、Probe、Append 或 Scheduler。原始 System/User 文件整体依次作为消息，不拆分或改写；Thinking 关闭。

## 三组

A 普通 Chat Completions 请求（无扩展、无 grammar）；B 通过 `cognitive_operation` opt-in，服务端应用基础 CognitiveOutput EBNF；C 同一 opt-in 与输入，仅使用 `constraint_level=schema` 加静态 Schema 限制。三组的 output_type 均显式指定为 `CognitiveReasoning`，不能依操作名称或 terminality 推断。分别记录语法、schema、解析/引用验证和独立认知断言，不把语法合法等同认知正确。最终验收还要求 c1/c32 及异构并发隔离、SDK/普通请求回归，以及由真实生成 Token IDs 证明的边界映射；只有阶段性运行或局部单测不构成接受。

## 输入

- System: `experiments/prompts/system-01.md`
- User: `experiments/prompts/user-01.md`（文件原样不更改）
- Contract: `operations.json` 对应 FR-212 `DiscourseUnderstanding`、非终结 operation FR-224 `EstablishDiscourseOverview`、Candidates FR-213、完整 Next 列表（含 FR-222）。不创建/推测缺失的 `user-02`。
- 哈希见报告。Model: `/var/tmp/lfm3` 上 LFM3-1.7B，冻结 V100-SXM2-16GB / FP16 配置。

## 记录与流程

驱动脚本 `run_experiment.py` 通过现有 OpenAI Chat Completions API发送原始提示，可选 concurrency 1/32；B/C 使用扩展传入同一 operation contract，A 不发送扩展。保存每个原始输出、生成 token IDs、logprobs、完成原因及延迟；需另检查服务响应实际提供字段。后处理报告对结构、Schema和认知断言分层计数。token 边界必须对应真实 generation IDs 与 detokenizer incremental path；若缺少逐增量 token/text 关联证据，则记为未验证，不推测边界。

## 风险与协议限制

Schema grammar 是 CognitiveOutput 固定协议子集，不是通用编译器。若语法无法表达规范规定的 Frame 树 / Markdown Statement / 嵌套 Attitude，保留原始反例并报告，不修改协议。

# E065 认知内容结构化生成实验

## 目标与范围

基于冻结基线 `cc184f9efe37a0c0a0565d1f96c19778c9f82c8d`，在现有 `/v1/chat/completions` 和 GrammarManager/XGrammar 上验证 CognitiveOutput 输出，不新增 Operation API、Probe、Append 或 Scheduler。原始 System/User 文件整体依次作为消息，不拆分或改写；Thinking 关闭。

## 三组

A 普通生成；B CognitiveOutput 基础语法 EBNF；C 同语法加协议静态 Schema 限制。分别记录语法、schema、解析/引用验证和独立认知断言，不把语法合法等同认知正确。

## 输入

- System: `experiments/prompts/system-01.md`
- User: `experiments/prompts/user-01.md`
- 哈希见报告。Model: `/var/tmp/lfm3` 上 LFM3-1.7B，冻结 V100-SXM2-16GB / FP16 配置。

## 记录与流程

驱动脚本 `run_experiment.py` 通过现有 OpenAI Chat Completions API发送原始消息，可选 concurrency 1/32，包含 token logprob 返回选项，并保存完整 JSONL。保存每个原始输出、生成 token IDs、logprobs、完成原因及延迟；需另检查服务响应实际提供字段。后处理报告对结构、Schema和认知断言分层计数。元素/Frame/推理单元 token 边界由 token IDs 与 tokenizer offset mapping 对齐；若接口不返完整 raw IDs，则实验记为不完整，不推测边界。

## 风险与协议限制

Schema grammar 是 CognitiveOutput 固定协议子集，不是通用编译器。若语法无法表达规范规定的 Frame 树 / Markdown Statement / 嵌套 Attitude，保留原始反例并报告，不修改协议。

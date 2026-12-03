# E065 最终整改结果与验收裁决

## 裁决

**未通过最终验收；不得提交或推送为有效实现。** 当前工作树保留未提交整改和负结果证据。协议单测通过不代表 FR-182 完整覆盖或在线服务通过。

## 协议与本地验证

- `operations.json` 使用原始 `user-01.md` 对应的 FR-224 非终结 operation，输出类型显式为 `CognitiveReasoning`；candidate 为 FR-213，Next 集合含 FR-222。System/User SHA-256 分别为 `8400999ac91a725e0838390673cf494e02502e800f5241166cf0f1ef9508e8db`、`f8c0ad292dea956661b8798e62e187474146d896a4091a3378b716164db547b6`。没有创建缺失的 `user-02`。
- Parser 已覆盖正式 Reasoning 样例、Outcomes 中 Cognition 下的嵌套 Provenance 和 fenced Markdown Statement；新增本地测试覆盖这些解析以及以实际递增 Token IDs 解码得到的文本边界映射。Holder 保持 ReadOnly，没有增设 Cardinality 或 FR-0 占位。
- 最后一次协议单测：`11 passed`（仅有仓库 pytest 配置的 `asyncio_mode` 未知选项警告）；相关 Python 模块 `py_compile` 和 `git diff --check` 通过。
- Grammar 已约束非重复 root Elements、Request Next 引用及只允许对已披露既有 Infon 作 Retract；局部 XGrammar 接受性测试通过。仍未证明该有限 Grammar 子集对 FR-182 的所有合法递归 Frame / filler group 完整且等价。

## 真实服务与 GPU 证据

- 使用 LFM3-1.7B `/var/tmp/lfm3`、V100、原始 prompt 运行过多轮真实 A/B/C c1。首次服务默认 FlashInfer 启动因本地 `flashinfer-sm70` 缺少 `fast_decode_plan` 失败；改用 Triton 后服务启动成功。一次较高内存配置在 Triton kernel 初始化时 OOM；降低为 context 8192、static fraction 0.65 后可服务。
- 普通 SDK Chat Completions smoke（无扩展）正常返回；早期 `max_tokens=8` 的请求按预期 length 截断，`reasoning_effort=none` 的 extra-body 请求返回 stop。该 smoke 不覆盖最新全部改动。
- 对照 A 仍生成 `<cognitive_recruitment>` 而非 CognitiveOutput，并达到 512 token 上限。修复后的 B/C 在一次 c1 中返回 HTTP 200 且通过本地 parser；但都以 `finish_reason=length` 截断。Observed output 中重复 Transition section，已据此修 Grammar 的 root section 唯一性；不能将先前通过结果算作终版验收。
- Latest 的 Token-boundary runtime 验证**未通过**：服务没有及时完成请求，GPU 进程卡在 decode，health 请求超时。此前实现也曾返回 512 个真实 Token IDs 而 tracker envelope 的 Token IDs / text boundaries / token boundaries 为空；问题定位到 tokenizer `decode` 参数兼容及请求路径 Token ID 传递，虽已调整兼容和 `return_output_ids` 选择，尚未在成功的最终在线请求中证明 token-boundary 输出与响应实际生成 ID 一致。最终尝试的驱动在 A 请求后等待 B 请求超时、未走到写入 JSONL 的步骤，因此 `remediated-token-boundaries-final2.jsonl` **不存在**；可核查的相关证据为已有 `remediated-final-c1.jsonl`、`remediated-grammar-final-c1.jsonl` 与服务日志 `/tmp/pi-background-terminal/bg_d8867a7c6e732f64.log`。
- 最后一轮确认属于本实验的服务与 scheduler 已终止，GPU 显存回到 0 MiB；未触碰其他服务。

## 未完成的验收项

1. 修复服务级 Token-ID 提交与边界观测，使实际请求成功，且每个文本边界可回溯到真实生成 ID 的 token 区间；当前不得声称边界已验收。
2. 终版服务重跑 SDK、普通请求回归及 A/B/C c1；随后执行 c32 与异构并发/隔离检查。未完成的矩阵不得以历史 run 补齐。
3. 依据 FR-182 正式样例继续证明 Grammar、递归 Parser 和 Validator 的完整契约覆盖；分别判断语法有效性、结构合法性和认知正确性。
4. `CognitiveOutcomes` 真实实验等待用户提供源任务材料；本轮不虚构任务。

历史 c1/c32 表格保留在后文，仅记录旧实现 / 旧合同，不构成本轮 remediation 验收证据。此前 c32 的结构通过与认知缺陷结论仍有效，但不可与当前运行拼接。

---

## 历史基线记录（非本轮整改证据）

以下数据来自旧任务合同和旧实现，仅供追溯，不代表最终整改：

## 冻结输入与硬件

- 历史基线 HEAD：`cc184f9efe37a0c0a0565d1f96c19778c9f82c8d`，分支 `v100-harness`。
- LFM3-1.7B `/var/tmp/lfm3`，V100-SXM2-16GB，FP16；旧轮统一 max 512 tokens、temp 0。

## 历史 c1 与 c32 观察

- 旧 c1：A 为非 CognitiveOutput；B 的 Retract 被 Validator 拒绝；C 曾通过结构 Schema，但缺少 Attitudes 并产生无依据推断。
- 旧 c32：A 解析 0/32；B 严格结构验证 0/32；C 结构验证 32/32、32 个独立 rid，但认知缺陷仍在。相关原始输出和 telemetry 文件见本目录 `c32-*.json.jsonl` 与 `.telemetry.json`。
- 旧文本重编码与服务生成 Token IDs 不一致，因此旧 `c32-schema-token-boundaries.json` 是文本 offsets，不是生成 token 边界证据。

## 历史协议限制

- FR-93 Holder 是 ReadOnly；缺少允许提交 Holder 的依据，不能借此伪造 Attribution。
- Grammar/Schema 合法不能保证认知内容正确或防止事实泄漏。
- A/B/C 单案例固定输入不提供泛化结论，也不允许将端到端延迟差异称为 Grammar overhead。

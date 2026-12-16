# E067-P01-D2-R2 offline audit

基线 `c4bd43d00e7f08dbe92fde44f67387dacaa0a6f4`。本审计只读取正式配对
`/var/tmp/e067-p01-d2-r1/20261216T164703Z-12b9e2a16b/`，没有启动 GPU、服务或新实验，
也没有修改其中的原始文件。完整四点逐候选数据、32 请求对账、batch 成员及覆盖结果见
[`four-position-audit.json`](four-position-audit.json)。

## 正式配对核对

- C0/C1 各 32 个唯一 measured RID；全部 prompt 相同、输出各 256 token，计划摘要相同。
- 唯一首分叉为 logical-026:69、logical-005:110、logical-001:174；其余 29 个输出完全一致。
- 从正式运行记录（排除 warmup）逐 RID 核验：每侧 8,160 条 Decode 与 8,160 条
  `prepare_for_decode_pending_accumulation`，每个 RID 各覆盖输出下标 1–255，逐下标一对一；
  prompt、历史及摘要、输入 token、position、采样参数、Forward 行/成员映射均无不匹配。
- 四个审查位置的共同历史、输入 token、position、sampling params 在 C0/C1 一致。
  logical-026:69 的 batch 成员不同（C0 size 25、C1 size 31）；其余三处成员相同。
  每侧的 row、batch size 和完整 logical-ID 成员在 JSON 中。
- pending 记录的 `pending_token` 与对应 Decode 输入及正式输出前缀一致。该调用点的
  `ScheduleBatch.input_ids` 尚未设置，因此记录的 `input_token_before/after` 为 null，未将其
  伪作实际输入观察。

## 四个位置的数值证据

|位置|C0 采样；raw Top2 → post-penalty Top2|C1 采样；raw Top2 → post-penalty Top2|候选历史与独立重放|全词表判定|
|---|---|---|---|---|
|logical-026:69|1317；12421=21.046875、1317=21.046875 → 同分；min-ID 规则选 1317|12421；12421=21.046875、1317=21.03125 → margin 0.015625，选 12421|两候选历史次数均 0、factor 1.0；C0 候选 margin 0|C0 缺 full tensor；raw 第二名等于胜者分数，隐藏并列候选可能改变 min-ID，`UNVERIFIED`。C1 full-vocab replay MATCH，max abs delta 9.536743e-7|
|logical-005:110|15340；raw 19352=21.109375、15340=20.078125 → post 15340=20.078125、14949=20.0625，margin 0.015625|14949；raw 19352=21.109375、14949=20.078125 → post 15340=20.078125、14949=20.078125；tie 选 min-ID 14949|19352 历史次数 1，1.1 penalty 后 19.190341；15340/14949 次数 0。C0 的 14949 raw 值由 identity penalty 的 post 分数还原为 20.0625|C0 raw 第二名与胜者相等，隐藏候选影响 tie 仍 `UNVERIFIED`。C1 full-vocab replay MATCH，max abs delta 9.536743e-7|
|logical-001:174|1629；2038=26.859375、1629=26.859375 → 同分；min-ID 选 1629|2038；2038=26.875、1629=26.859375 → margin 0.015625，选 2038|两候选历史次数均 0、factor 1.0；C0 候选 margin 0|C0 缺 full tensor；隐藏并列候选仍 `UNVERIFIED`。C1 full-vocab replay MATCH，max abs delta 9.536743e-7|
|logical-011:113|401；raw 267=22.578125、401=20.53125 → post 401=20.53125、267=20.525568，margin 0.005681992|401；raw/post 与 C0 一致|267 历史次数 6，1.1 penalty 后 20.525568；401 次数 0、factor 1.0，选 401|C0/C1 均有完整 tensor；独立 full-vocab replay 均 MATCH，max abs delta 4.768372e-7|

全词表状态只在完整 raw/post tensor 存在的位置验证。C0 的三个首分叉只有历史内 token
状态摘录及 Top2；这些摘录匹配历史重建，但不能排除历史外 token 存在错误 penalty。已知
候选的分数变化与采样结果一致，只能说明它们足以解释观测候选间的选择，不能将 C0 的
全词表 penalty 状态或唯一因果归因标为已验证。

## CPU 反例

`e067_d2_r2_audit.py --self-test` 对 history=`[0]` 的 logits `[10,9,8]` 注入历史外 token 1
的错误 repetition penalty：全向量对比检测到 max abs delta `0.81818199`。没有 full tensor
时状态保持 `UNVERIFIED`。同一测试确认 tie `[token 2038, token 1629]` 按最小 ID 选 1629。

## 原始证据索引

SHA-256（下列原始文件均在 `/var/tmp`，本提交不含原始 logits tensor）：

|文件|SHA-256|
|---|---|
|`service-C0/C0-r0.json`|`e9f4582c949db8c198eb91303cec27a8aa3ee7e76b1da0878305529353a225ce`|
|`service-C1/C1-r0.json`|`db29adb3187d0d412b4656941dcfd36ee83f71cf03f9dda972498691326f46f4`|
|`decode-C0.jsonl`|`5c418c94d07a8877650fce0559b6ee8260d655b5b48b1078c8c339d2cb2b4b05`|
|`decode-C1.jsonl`|`fe4648f31184a48d3813a1b18b233bd73b85063fa4041bd2022869cf37fab827`|
|C1 logical-026:69 tensor|`3c32b516a7801de432cd6bdeed63bd5bdaf258de0184134b680cb9c41659b157`|
|C1 logical-005:110 tensor|`447da35946de437d984f1693939c010f35de04a6899acdbc988715712503aedf`|
|C1 logical-001:174 tensor|`56519fcfeada525dc9437f120ab7fa4e4a50f2268f06650a3fe5376538b80415`|
|C0 logical-011:113 tensor|`9eccf79b45003c993ebff78354106a2f7848eefd750645aa0bdc9e4ce3dacec2`|
|C1 logical-011:113 tensor|`ce0a564a309faf88bb889a1aa5659b58bdc38a65e6c1bda905d7478153f6e76c`|

离线复算命令：

```bash
experiments/M01-v100-v100-compat/tools/run_isolated.sh \
  experiments/E067-v1.0-v100-compat/tools/e067_d2_r2_audit.py \
  /var/tmp/e067-p01-d2-r1/20261216T164703Z-12b9e2a16b \
  --output /tmp/d2-r2-audit.json
```

本封存不改变既有 P01 性能/数值裁决，不构成生产 GO。

审计 JSON：46,709 bytes，SHA-256
`239783c286eca530ef15937990508568842d5445e76686ef31905af10c095f68`。

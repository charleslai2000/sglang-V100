# E065 认知内容结构化生成实验

目标、范围、评估方法见 [experiment.md](experiment.md)，评测目标和判据见 [operations.json](operations.json)，完整实验结论见 [results.md](results.md)。驱动和 telemetry 工具为 [run_experiment.py](run_experiment.py) 与 [benchmark.py](benchmark.py)。

固定提示必须保持原始内容：`experiments/prompts/system-01.md` 和 `experiments/prompts/user-01.md`。本轮不新增服务 API，以现有 `/v1/chat/completions` 为唯一生成接口。

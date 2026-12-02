# E064-F Normal Extend

- [实验设计与控制](experiment.md)
- [结果、推荐配置与未解测量项](results.md)
- [真实服务/NCU/C-8 原始证据](evidence/)

结论：保留默认 TileLang prefill M32/N128/256 threads 与 chunked-prefill 2048；目前仅观测到 M32/N64/128 在单个32K/50% 1024-token Extend负载有候选收益，跨负载证据不足，不改变生产默认。
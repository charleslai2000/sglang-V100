# E064 four loop variants

Warmed history, 32 concurrent sessions, FP16 LFM3 on one V100, compute stack unchanged from E057-E063.

## Throughput and token ledgers

| run | var | wall s | reason tok/s | reason tok | new prefill tok | tail recompute tok | recompute/turn | full-inherit turns | decode ms | extend ms | GPU duty | errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A-16K50-L1 | A | 8.53 | 1800.8 | 15360 | 16384 | 0 | - | - | 5246.9 | 2848.5 | 94.91% | 0 |
| B-16K50-L1 | B | 31.5 | 487.6 | 15360 | 49214 | 32830 | 130.3 | 1/252 | 8379.4 | 19155.4 | 89.09% | 0 |
| C-16K50-L1 | C | 24.2 | 634.7 | 15360 | 16636 | 252 | 1.0 | 252/252 | 7642.4 | 2846.8 | 91.05% | 0 |
| D-16K50-L1 | D | 10.08 | 1524.0 | 15360 | 16384 | 0 | - | - | 5245.7 | 4641.0 | 98.08% | 0 |
| A-32K50-L1 | A | 9.43 | 1628.3 | 15360 | 16384 | 0 | - | - | 5729.4 | 3234.5 | 95.06% | 0 |
| B-32K50-L1 | B | 30.38 | 505.6 | 15360 | 49214 | 32830 | 130.3 | 1/252 | 9704.2 | 17728.3 | 91.69% | 0 |
| C-32K50-L1 | C | 25.42 | 604.3 | 15360 | 16636 | 252 | 1.0 | 252/252 | 9539.7 | 3237.3 | 92.49% | 0 |
| D-32K50-L1 | D | 11.43 | 1343.9 | 15360 | 16384 | 0 | - | - | 6008.1 | 4857.5 | 95.06% | 0 |
| A-32K50-L1-nologp | A | 9.33 | 1645.6 | 15360 | 16384 | 0 | - | - | 5758.9 | 3231.2 | 96.36% | 0 |
| B-32K50-L1-seg128-256 | B | 15.71 | 977.8 | 15360 | 26597 | 10213 | 157.1 | 0/65 | 7345.8 | 7478.7 | 94.74% | 0 |
| C-32K50-L1-seg128-256 | C | 14.37 | 1068.8 | 15360 | 16449 | 65 | 1.0 | 65/65 | 7269.5 | 3234.0 | 94.58% | 0 |
| C-32K50-L2 | C | 28.13 | 546.1 | 15360 | 16636 | 252 | 1.0 | 252/252 | 10159.1 | 3218.2 | 90.8% | 0 |
| C-32K50-L3 | C | 24.35 | 630.8 | 15360 | 8444 | 252 | 1.0 | 252/252 | 9686.1 | 1655.9 | 90.75% | 0 |
| A-32K75-L1 | A | 10.31 | 1490.0 | 15360 | 16384 | 0 | - | - | 6212.4 | 4065.3 | 99.69% | 0 |
| B-32K75-L1 | B | 32.23 | 476.6 | 15360 | 49214 | 32830 | 130.3 | 1/252 | 11697.3 | 17867.3 | 92.95% | 0 |
| C-32K75-L1 | C | 28.25 | 543.8 | 15360 | 16636 | 252 | 1.0 | 252/252 | 11558.0 | 3624.1 | 92.32% | 0 |
| D-32K75-L1 | D | 12.29 | 1249.8 | 15360 | 16384 | 0 | - | - | 6223.1 | 5441.6 | 94.91% | 0 |

## GPU phase budget

| run | extend ms | micro ms | mixed ms | decode ms | decode fwd | ms/decode fwd | decode bs | extend fwd | extend tok | ms/extend fwd | GPU idle |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A-16K50-L1 | 2848.5 (35.2%) | 0 (0.0%) | 0 (0.0%) | 5246.9 (64.8%) | 479 | 10.95 | 32.0 | 9 | 16384 | 316.5 | 434.6 (5.09%) |
| B-16K50-L1 | 19155.4 (68.3%) | 528.0 (1.9%) | 0 (0.0%) | 8379.4 (29.9%) | 490 | 17.1 | 30.8 | 209 | 49167 | 91.7 | 3437.3 (10.91%) |
| C-16K50-L1 | 2846.8 (12.9%) | 11543.8 (52.4%) | 0 (0.0%) | 7642.4 (34.7%) | 486 | 15.73 | 31.0 | 9 | 16384 | 316.3 | 2166.9 (8.95%) |
| D-16K50-L1 | 4641.0 (46.9%) | 0 (0.0%) | 0 (0.0%) | 5245.7 (53.1%) | 479 | 10.95 | 32.0 | 15 | 25856 | 309.4 | 193.3 (1.92%) |
| A-32K50-L1 | 3234.5 (36.1%) | 0 (0.0%) | 0 (0.0%) | 5729.4 (63.9%) | 479 | 11.96 | 32.0 | 9 | 16384 | 359.4 | 466.1 (4.94%) |
| B-32K50-L1 | 17728.3 (63.6%) | 424.1 (1.5%) | 0 (0.0%) | 9704.2 (34.8%) | 490 | 19.8 | 30.8 | 204 | 49143 | 86.9 | 2523.5 (8.31%) |
| C-32K50-L1 | 3237.3 (13.8%) | 10732.8 (45.7%) | 0 (0.0%) | 9539.7 (40.6%) | 486 | 19.63 | 31.0 | 9 | 16384 | 359.7 | 1910.2 (7.51%) |
| D-32K50-L1 | 4857.5 (44.7%) | 0 (0.0%) | 0 (0.0%) | 6008.1 (55.3%) | 479 | 12.54 | 32.0 | 14 | 23808 | 347.0 | 564.4 (4.94%) |
| A-32K50-L1-nologp | 3231.2 (35.9%) | 0 (0.0%) | 0 (0.0%) | 5758.9 (64.1%) | 479 | 12.02 | 32.0 | 9 | 16384 | 359.0 | 340.0 (3.64%) |
| B-32K50-L1-seg128-256 | 7478.7 (50.2%) | 59.4 (0.4%) | 0 (0.0%) | 7345.8 (49.4%) | 483 | 15.21 | 31.6 | 69 | 26592 | 108.4 | 826.2 (5.26%) |
| C-32K50-L1-seg128-256 | 3234.0 (23.8%) | 3087.2 (22.7%) | 0 (0.0%) | 7269.5 (53.5%) | 482 | 15.08 | 31.7 | 9 | 16384 | 359.3 | 779.3 (5.42%) |
| C-32K50-L2 | 3218.2 (12.6%) | 12164.9 (47.6%) | 0 (0.0%) | 10159.1 (39.8%) | 486 | 20.9 | 31.0 | 9 | 16384 | 357.6 | 2587.8 (9.2%) |
| C-32K50-L3 | 1655.9 (7.5%) | 10754.9 (48.7%) | 0 (0.0%) | 9686.1 (43.8%) | 486 | 19.93 | 31.0 | 5 | 8192 | 331.2 | 2253.1 (9.25%) |
| A-32K75-L1 | 4065.3 (39.6%) | 0 (0.0%) | 0 (0.0%) | 6212.4 (60.4%) | 479 | 12.97 | 32.0 | 10 | 18432 | 406.5 | 32.3 (0.31%) |
| B-32K75-L1 | 17867.3 (59.6%) | 393.5 (1.3%) | 0 (0.0%) | 11697.3 (39.0%) | 490 | 23.87 | 30.8 | 198 | 49158 | 90.2 | 2271.9 (7.05%) |
| C-32K75-L1 | 3624.1 (13.9%) | 10897.7 (41.8%) | 0 (0.0%) | 11558.0 (44.3%) | 486 | 23.78 | 31.0 | 9 | 16384 | 402.7 | 2170.3 (7.68%) |
| D-32K75-L1 | 5441.6 (46.7%) | 0 (0.0%) | 0 (0.0%) | 6223.1 (53.3%) | 479 | 12.99 | 32.0 | 14 | 23808 | 388.7 | 625.3 (5.09%) |

## Normal knowledge loading (warm-up)

| run | warm reqs | warm mean ms | warm max ms | warm new prefill tok |
|---|---|---|---|---|
| A-16K50-L1 | 32 | 3401.7 | 4345.5 | 24576 |
| B-16K50-L1 | 32 | 3311.3 | 4270.6 | 24576 |
| C-16K50-L1 | 32 | 3319.8 | 4267.8 | 24576 |
| D-16K50-L1 | 32 | 3323.6 | 4269.4 | 24576 |
| A-32K50-L1 | 32 | 5091.6 | 6162.3 | 32768 |
| B-32K50-L1 | 32 | 5137.1 | 6208.3 | 32768 |
| C-32K50-L1 | 32 | 5066.8 | 6130.2 | 32768 |
| D-32K50-L1 | 32 | 5075.8 | 6135.2 | 32768 |
| A-32K50-L1-nologp | 32 | 5208.9 | 6259.5 | 32768 |
| B-32K50-L1-seg128-256 | 32 | 5161.8 | 6222.3 | 32768 |
| C-32K50-L1-seg128-256 | 32 | 5073.4 | 6121.0 | 32768 |
| C-32K50-L2 | 32 | 5180.5 | 6273.5 | 32768 |
| C-32K50-L3 | 32 | 5048.7 | 5512.0 | 25856 |
| A-32K75-L1 | 32 | 7012.0 | 8179.9 | 40960 |
| B-32K75-L1 | 32 | 7175.4 | 8340.8 | 40960 |
| C-32K75-L1 | 32 | 7117.7 | 8269.6 | 40960 |
| D-32K75-L1 | 32 | 7194.0 | 8353.7 | 40960 |

## Score-only probe (variant D)

| run | probe reqs | probe tok | probe mean ms | probe p90 ms | errors |
|---|---|---|---|---|---|
| D-16K50-L1 | 32 | 256 | 1256.0 | 1540.7 | 0 |
| D-32K50-L1 | 32 | 256 | 1374.6 | 1680.1 | 0 |
| D-32K75-L1 | 32 | 256 | 1530.4 | 1869.4 | 0 |

## Capacity

| run | KV used max | cache hit | evicted tok | host used max | backup tok | prefetch hit tok | prefetch unfulfilled | session held tok |
|---|---|---|---|---|---|---|---|---|
| A-16K50-L1 | 40960.0 | 0.7299 | None | None | None | None | None | None |
| B-16K50-L1 | 40960.0 | 0.8951 | None | None | None | None | None | None |
| C-16K50-L1 | 40960.0 | 0.876 | None | None | None | None | None | 24576.0 |
| D-16K50-L1 | 40960.0 | 0.7661 | None | None | None | None | None | None |
| A-32K50-L1 | 49152.0 | 0.6986 | None | None | None | None | None | None |
| B-32K50-L1 | 49152.0 | 0.8573 | None | None | None | None | None | None |
| C-32K50-L1 | 49152.0 | 0.8501 | None | None | None | None | None | 24576.0 |
| D-32K50-L1 | 49152.0 | 0.7292 | None | None | None | None | None | None |
| A-32K50-L1-nologp | 49152.0 | 0.6986 | None | None | None | None | None | None |
| B-32K50-L1-seg128-256 | 49152.0 | 0.7795 | None | None | None | None | None | None |
| C-32K50-L1-seg128-256 | 49152.0 | 0.7691 | None | None | None | None | None | 24576.0 |
| C-32K50-L2 | 49152.0 | 0.8537 | None | 32768.0 | 71.0 | None | None | 24576.0 |
| C-32K50-L3 | 49152.0 | 0.8216 | None | 318208.0 | 41.0 | 286720.0 | 0.0 | 16384.0 |
| A-32K75-L1 | 57344.0 | 0.6571 | None | None | None | None | None | None |
| B-32K75-L1 | 57344.0 | 0.8345 | None | None | None | None | None | None |
| C-32K75-L1 | 57344.0 | 0.8237 | None | None | None | None | None | 24576.0 |
| D-32K75-L1 | 57344.0 | 0.6848 | None | None | None | None | None | None |

## Variant comparison

### 32K50
- Continuous decode (A): 1628.3 tok/s, 15360 reason tokens in 9.43 s; tail recompute 0 tokens.
- Re-submit per segment (B): 505.6 tok/s (31.1% of A); 49214 new-prefill tokens, of which 32830 are history tail recomputed on continuation (213.74% of the reason output).
- Streaming session (C): 604.3 tok/s (37.1% of A); sent 540672 new tokens, tail recompute 252 tokens, 252/252 continuations inherited the full context.
- Probe (D): 32 score requests, 1374.6 ms each, 1343.9 tok/s reason throughput.

### 16K50
- Continuous decode (A): 1800.8 tok/s, 15360 reason tokens in 8.53 s; tail recompute 0 tokens.
- Re-submit per segment (B): 487.6 tok/s (27.1% of A); 49214 new-prefill tokens, of which 32830 are history tail recomputed on continuation (213.74% of the reason output).
- Streaming session (C): 634.7 tok/s (35.2% of A); sent 278528 new tokens, tail recompute 252 tokens, 252/252 continuations inherited the full context.
- Probe (D): 32 score requests, 1256.0 ms each, 1524.0 tok/s reason throughput.

### 32K75
- Continuous decode (A): 1490.0 tok/s, 15360 reason tokens in 10.31 s; tail recompute 0 tokens.
- Re-submit per segment (B): 476.6 tok/s (32.0% of A); 49214 new-prefill tokens, of which 32830 are history tail recomputed on continuation (213.74% of the reason output).
- Streaming session (C): 543.8 tok/s (36.5% of A); sent 802816 new tokens, tail recompute 252 tokens, 252/252 continuations inherited the full context.
- Probe (D): 32 score requests, 1530.4 ms each, 1249.8 tok/s reason throughput.


## Turn cost and segment length

- B: 252 turns at 30.38 s (505.6 tok/s) vs 65 turns at 15.71 s (977.8 tok/s); **78 ms per extra turn**, 130.3 duplicate tokens per turn.
- C: 252 turns at 25.42 s (604.3 tok/s) vs 65 turns at 14.37 s (1068.8 tok/s); **59 ms per extra turn**, 1.0 duplicate tokens per turn.

## Continuation correctness (B vs C)

| a | b | sessions | tokens | greedy flips | mean |dlogprob| | max |dlogprob| |
|---|---|---|---|---|---|---|
| B-32K50-L1 | C-32K50-L1 | 32 | 15360 | 0 | 0.000484 | 0.023027 |
| B-16K50-L1 | C-16K50-L1 | 32 | 15360 | 0 | 0.000535 | 0.039486 |
| B-32K75-L1 | C-32K75-L1 | 32 | 15360 | 0 | 0.000523 | 0.036342 |

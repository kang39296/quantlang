# Parallel-sprint numerical results

Intervals are marginal, conditional on the fitted forecasts and held-out selections. AUROC and AP increase with better discrimination. Lower Brier and log loss indicate better probability forecasts. Each failure is one translated prompt whose FP16 answer was correct and whose quantized answer was wrong.

## A1 · Incremental confidence information

| source    | target    | method        | metric   |   estimate |   ci_low |   ci_high |
|:----------|:----------|:--------------|:---------|-----------:|---------:|----------:|
| Qwen NF4  | Qwen NF4  | P4 minus P2   | AUROC    |    -0.0003 |  -0.0008 |    0.0001 |
| Qwen NF4  | Qwen NF4  | P4 minus P2   | log_loss |     0.0001 |  -0.0002 |    0.0005 |
| Qwen NF4  | Qwen NF4  | P5 minus P4   | AUROC    |    -0.0002 |  -0.0013 |    0.0008 |
| Qwen NF4  | Qwen NF4  | P5 minus P4   | log_loss |     0.0000 |  -0.0009 |    0.0009 |
| Qwen NF4  | Qwen NF4  | P4 minus rank | AUROC    |    -0.0069 |  -0.0131 |   -0.0010 |
| Qwen FP4  | Qwen FP4  | P4 minus P2   | AUROC    |     0.0001 |  -0.0009 |    0.0011 |
| Qwen FP4  | Qwen FP4  | P4 minus P2   | log_loss |    -0.0008 |  -0.0019 |    0.0002 |
| Qwen FP4  | Qwen FP4  | P5 minus P4   | AUROC    |     0.0028 |   0.0002 |    0.0054 |
| Qwen FP4  | Qwen FP4  | P5 minus P4   | log_loss |    -0.0017 |  -0.0037 |    0.0003 |
| Qwen FP4  | Qwen FP4  | P4 minus rank | AUROC    |    -0.0067 |  -0.0130 |    0.0001 |
| Gemma NF4 | Gemma NF4 | P4 minus P2   | AUROC    |    -0.0017 |  -0.0047 |    0.0014 |
| Gemma NF4 | Gemma NF4 | P4 minus P2   | log_loss |     0.0021 |   0.0001 |    0.0042 |
| Gemma NF4 | Gemma NF4 | P5 minus P4   | AUROC    |    -0.0019 |  -0.0048 |    0.0016 |
| Gemma NF4 | Gemma NF4 | P5 minus P4   | log_loss |     0.0017 |  -0.0007 |    0.0037 |
| Gemma NF4 | Gemma NF4 | P4 minus rank | AUROC    |    -0.0293 |  -0.0666 |    0.0076 |
| Qwen NF4  | Gemma NF4 | P4 minus P2   | AUROC    |     0.0000 |  -0.0011 |    0.0012 |
| Qwen NF4  | Gemma NF4 | P4 minus P2   | log_loss |    -0.0012 |  -0.0024 |    0.0001 |
| Qwen NF4  | Gemma NF4 | P5 minus P4   | AUROC    |     0.0002 |  -0.0033 |    0.0037 |
| Qwen NF4  | Gemma NF4 | P5 minus P4   | log_loss |    -0.0054 |  -0.0096 |   -0.0014 |
| Qwen NF4  | Gemma NF4 | P4 minus rank | AUROC    |    -0.0075 |  -0.0262 |    0.0129 |
| Gemma NF4 | Qwen NF4  | P4 minus P2   | AUROC    |     0.0003 |  -0.0014 |    0.0019 |
| Gemma NF4 | Qwen NF4  | P4 minus P2   | log_loss |    -0.0008 |  -0.0019 |    0.0001 |
| Gemma NF4 | Qwen NF4  | P5 minus P4   | AUROC    |     0.0007 |  -0.0004 |    0.0020 |
| Gemma NF4 | Qwen NF4  | P5 minus P4   | log_loss |    -0.0023 |  -0.0032 |   -0.0015 |
| Gemma NF4 | Qwen NF4  | P4 minus rank | AUROC    |    -0.0598 |  -0.0735 |   -0.0455 |

P2 uses the FP16 margin with language and subject. P4 adds entropy, and P5 adds length. Rank orders by negative margin alone. [All absolute scores](forecast/A1_metrics.csv) · [All paired contrasts](forecast/A1_contrasts.csv)

## A3 · Unseen language and question IDs

| target    | language   |   n_rows |   events |   estimate |   ci_low |   ci_high |
|:----------|:-----------|---------:|---------:|-----------:|---------:|----------:|
| Qwen NF4  | pooled     |     5421 |      871 |     0.2582 |   0.2342 |    0.2843 |
| Qwen NF4  | en         |     1236 |      147 |     0.2277 |   0.1796 |    0.2743 |
| Qwen NF4  | es         |     1086 |      161 |     0.2676 |   0.2159 |    0.3128 |
| Qwen NF4  | ko         |      927 |      202 |     0.2189 |   0.1743 |    0.2589 |
| Qwen NF4  | vi         |     1013 |      188 |     0.2413 |   0.1931 |    0.2852 |
| Qwen NF4  | zh         |     1159 |      173 |     0.2669 |   0.2232 |    0.3118 |
| Gemma NF4 | pooled     |      881 |      299 |     0.1115 |   0.0761 |    0.1475 |
| Gemma NF4 | en         |      188 |       52 |     0.1309 |   0.0508 |    0.2097 |
| Gemma NF4 | es         |      193 |       70 |     0.0448 |  -0.0331 |    0.1213 |
| Gemma NF4 | ko         |      167 |       62 |     0.1161 |   0.0560 |    0.1930 |
| Gemma NF4 | vi         |      166 |       56 |     0.1273 |   0.0484 |    0.1990 |
| Gemma NF4 | zh         |      167 |       59 |     0.1387 |   0.0707 |    0.2020 |

Language-aware fits encode the unseen language as an unknown category. Each evaluation also holds out all test passage translations for that question ID. [Absolute results](forecast/A3_metrics.csv) · [Language-aware and language-independent contrasts](forecast/A3_contrasts.csv)

## A4 · Transfer risk calibration

| source    | target    | method          |   log_loss |   Brier |    ECE |   cal_intercept |   cal_slope |
|:----------|:----------|:----------------|-----------:|--------:|-------:|----------------:|------------:|
| Gemma NF4 | Qwen NF4  | language_platt  |     0.3870 |  0.1201 | 0.0151 |         -0.1162 |      0.9093 |
| Gemma NF4 | Qwen NF4  | pooled_nf4      |     0.3856 |  0.1195 | 0.0241 |         -0.0888 |      1.0412 |
| Gemma NF4 | Qwen NF4  | raw             |     0.4328 |  0.1372 | 0.1182 |         -0.8922 |      0.9063 |
| Gemma NF4 | Qwen NF4  | small_target_50 |     0.3917 |  0.1210 | 0.0232 |          0.4721 |      1.2699 |
| Gemma NF4 | Qwen NF4  | source_platt    |     0.4506 |  0.1401 | 0.1392 |         -0.5564 |      1.4822 |
| Gemma NF4 | Qwen NF4  | target_platt    |     0.3846 |  0.1195 | 0.0198 |          0.0001 |      0.9897 |
| Qwen NF4  | Gemma NF4 | language_platt  |     0.6452 |  0.2197 | 0.0496 |         -0.3713 |      0.4347 |
| Qwen NF4  | Gemma NF4 | pooled_nf4      |     0.6544 |  0.2232 | 0.1182 |          0.0861 |      0.5660 |
| Qwen NF4  | Gemma NF4 | raw             |     0.6828 |  0.2274 | 0.1366 |          0.0525 |      0.4757 |
| Qwen NF4  | Gemma NF4 | small_target_50 |     0.6114 |  0.2114 | 0.0274 |         -0.1368 |      0.9067 |
| Qwen NF4  | Gemma NF4 | source_platt    |     0.6775 |  0.2285 | 0.1367 |          0.1080 |      0.5182 |
| Qwen NF4  | Gemma NF4 | target_platt    |     0.6092 |  0.2105 | 0.0192 |         -0.0861 |      0.8938 |

Raw and source Platt use zero target labels. Small-target, target, language and pooled calibration require separately held-out target labels. [Reliability bins](forecast/A4_reliability.csv) · [Paired intervals](forecast/A4_contrasts.csv)

## A2 · Failure discovery at 20% review capacity

| comparison   | policy   |    N |   events |   selected |    found |   recall |   precision |   lift |   worst_recall |
|:-------------|:---------|-----:|---------:|-----------:|---------:|---------:|------------:|-------:|---------------:|
| Qwen NF4     | random   | 9695 |      871 |  1939.0000 | 181.0000 |   0.2078 |      0.0933 | 1.0390 |         0.1734 |
| Qwen NF4     | length   | 9695 |      871 |  1939.0000 | 185.0000 |   0.2124 |      0.0954 | 1.0620 |         0.0952 |
| Qwen NF4     | margin   | 9695 |      871 |  1939.0000 | 319.0000 |   0.3662 |      0.1645 | 1.8312 |         0.3218 |
| Qwen NF4     | entropy  | 9695 |      871 |  1939.0000 | 313.0000 |   0.3594 |      0.1614 | 1.7968 |         0.3366 |
| Qwen NF4     | learned  | 9695 |      871 |  1939.0000 | 326.0000 |   0.3743 |      0.1681 | 1.8714 |         0.3197 |
| Qwen FP4     | random   | 9695 |     1741 |  1939.0000 | 337.0000 |   0.1936 |      0.1738 | 0.9678 |         0.1812 |
| Qwen FP4     | length   | 9695 |     1741 |  1939.0000 | 344.0000 |   0.1976 |      0.1774 | 0.9879 |         0.1104 |
| Qwen FP4     | margin   | 9695 |     1741 |  1939.0000 | 411.0000 |   0.2361 |      0.2120 | 1.1804 |         0.2092 |
| Qwen FP4     | entropy  | 9695 |     1741 |  1939.0000 | 406.0000 |   0.2332 |      0.2094 | 1.1660 |         0.2168 |
| Qwen FP4     | learned  | 9695 |     1741 |  1939.0000 | 452.0000 |   0.2596 |      0.2331 | 1.2981 |         0.1875 |
| Gemma NF4    | random   | 2500 |      299 |   500.0000 |  59.0000 |   0.1973 |      0.1180 | 0.9866 |         0.1452 |
| Gemma NF4    | length   | 2500 |      299 |   500.0000 |  63.0000 |   0.2107 |      0.1260 | 1.0535 |         0.1731 |
| Gemma NF4    | margin   | 2500 |      299 |   500.0000 |  68.0000 |   0.2274 |      0.1360 | 1.1371 |         0.1286 |
| Gemma NF4    | entropy  | 2500 |      299 |   500.0000 |  66.0000 |   0.2207 |      0.1320 | 1.1037 |         0.1143 |
| Gemma NF4    | learned  | 2500 |      299 |   500.0000 |  67.0000 |   0.2241 |      0.1340 | 1.1204 |         0.1250 |

Selections rank all prompts using FP16 information. FP16 correctness is checked after selection. Label-filtered audit results and all five budgets are available in the [policy table](policy/policy_results.csv).

## A5–A6 · Precision fallback on all inputs at 20% capacity

| comparison   | policy           |    found |   harmed |   accuracy_pct |   net_pp |   net_pp_low |   net_pp_high |   gap_recovery_pct |   worst_accuracy_pct |   disparity_pp |
|:-------------|:-----------------|---------:|---------:|---------------:|---------:|-------------:|--------------:|-------------------:|---------------------:|---------------:|
| Qwen NF4     | random           | 181.0000 | 110.0000 |        53.6875 |   0.7323 |       0.3713 |        1.1039 |            24.7387 |              46.4673 |        15.4719 |
| Qwen NF4     | length           | 185.0000 | 130.0000 |        53.5224 |   0.5673 |       0.1238 |        1.0005 |            19.1638 |              46.4673 |        14.3373 |
| Qwen NF4     | margin           | 407.0000 | 244.0000 |        54.6364 |   1.6813 |       1.0521 |        2.3002 |            56.7944 |              47.3956 |        15.1625 |
| Qwen NF4     | entropy          | 392.0000 | 247.0000 |        54.4507 |   1.4956 |       0.8664 |        2.1145 |            50.5226 |              47.0861 |        15.3172 |
| Qwen NF4     | learned_global   | 381.0000 | 250.0000 |        54.3063 |   1.3512 |       0.7218 |        1.9495 |            45.6446 |              46.3125 |        15.8329 |
| Qwen NF4     | learned_language | 363.0000 | 248.0000 |        54.1413 |   1.1862 |       0.5982 |        1.7844 |            40.0697 |              46.3641 |        15.5750 |
| Qwen NF4     | language_quota   | 377.0000 | 256.0000 |        54.2032 |   1.2481 |       0.6395 |        1.8566 |            42.1603 |              46.1578 |        16.0392 |
| Qwen NF4     | oracle           | 871.0000 |   0.0000 |        61.9391 |   8.9840 |       8.2723 |        9.6648 |           303.4843 |              55.7504 |        12.7385 |
| Gemma NF4    | random           |  59.0000 |  51.0000 |        34.1600 |   0.3200 |      -0.6000 |        1.2800 |            22.8571 |              31.6000 |         5.6000 |
| Gemma NF4    | length           |  63.0000 |  61.0000 |        33.9200 |   0.0800 |      -1.1600 |        1.2800 |             5.7143 |              32.4000 |         3.2000 |
| Gemma NF4    | margin           |  91.0000 |  65.0000 |        34.8800 |   1.0400 |      -0.1200 |        2.2000 |            74.2857 |              33.0000 |         3.6000 |
| Gemma NF4    | entropy          |  83.0000 |  67.0000 |        34.4800 |   0.6400 |      -0.5600 |        1.8800 |            45.7143 |              33.6000 |         1.8000 |
| Gemma NF4    | learned_global   |  63.0000 |  81.0000 |        33.1200 |  -0.7200 |      -1.8800 |        0.4000 |           -51.4286 |              29.8000 |         5.2000 |
| Gemma NF4    | learned_language |  64.0000 |  73.0000 |        33.4800 |  -0.3600 |      -1.3610 |        0.6800 |           -25.7143 |              30.0000 |         6.0000 |
| Gemma NF4    | language_quota   |  59.0000 |  77.0000 |        33.1200 |  -0.7200 |      -1.8400 |        0.4010 |           -51.4286 |              30.0000 |         5.2000 |
| Gemma NF4    | oracle           | 299.0000 |   0.0000 |        45.8000 |  11.9600 |      10.3200 |       13.6400 |           854.2857 |              44.2000 |         4.2000 |

Net percentage points count both beneficial and harmful replacements. Oracle uses both precision outcomes. Gap recovery uses the signed observed overall accuracy gap and may exceed 100%. [All budgets and language outcomes](policy/policy_results.csv) · [Policy contrasts](policy/policy_contrasts.csv)

## B2 · Matched four-bit formats

| format        | metric           |   estimate |   ci_low |   ci_high |
|:--------------|:-----------------|-----------:|---------:|----------:|
| nf4           | correct_quant    |     0.5296 |   0.5124 |    0.5446 |
| nf4           | accuracy_drop_pp |     2.9603 |   1.9598 |    3.9195 |
| nf4           | centered_drift   |     2.4151 |   2.3728 |    2.4556 |
| nf4           | CW               |     0.0898 |   0.0827 |    0.0966 |
| nf4           | WC               |     0.0602 |   0.0546 |    0.0660 |
| nf4           | jsd              |     0.1069 |   0.1022 |    0.1117 |
| fp4           | correct_quant    |     0.4702 |   0.4547 |    0.4860 |
| fp4           | accuracy_drop_pp |     8.8912 |   7.4469 |   10.2733 |
| fp4           | centered_drift   |     3.7929 |   3.7299 |    3.8575 |
| fp4           | CW               |     0.1796 |   0.1697 |    0.1898 |
| fp4           | WC               |     0.0907 |   0.0832 |    0.0981 |
| fp4           | jsd              |     0.2240 |   0.2171 |    0.2307 |
| fp4_minus_nf4 | correct_quant    |    -0.0593 |  -0.0726 |   -0.0451 |
| fp4_minus_nf4 | accuracy_drop_pp |     5.9309 |   4.5072 |    7.2617 |
| fp4_minus_nf4 | centered_drift   |     1.3778 |   1.3151 |    1.4392 |
| fp4_minus_nf4 | CW               |     0.0897 |   0.0795 |    0.0988 |
| fp4_minus_nf4 | WC               |     0.0304 |   0.0222 |    0.0385 |
| fp4_minus_nf4 | jsd              |     0.1172 |   0.1102 |    0.1238 |

## B2 · Transfer across NF4 and FP4

| source                | target   |   rows |   events | metric   |   estimate |   ci_low |   ci_high |
|:----------------------|:---------|-------:|---------:|:---------|-----------:|---------:|----------:|
| nf4                   | nf4      |   5421 |      871 | AUROC    |     0.8168 |   0.8001 |    0.8332 |
| nf4                   | nf4      |   5421 |      871 | log_loss |     0.3508 |   0.3321 |    0.3697 |
| fp4                   | nf4      |   5421 |      871 | AUROC    |     0.8092 |   0.7920 |    0.8256 |
| fp4                   | nf4      |   5421 |      871 | log_loss |     0.4366 |   0.4240 |    0.4501 |
| transfer_minus_within | nf4      |   5421 |      871 | AUROC    |    -0.0076 |  -0.0156 |    0.0002 |
| transfer_minus_within | nf4      |   5421 |      871 | log_loss |     0.0858 |   0.0726 |    0.0990 |
| fp4                   | fp4      |   5421 |     1741 | AUROC    |     0.7404 |   0.7239 |    0.7564 |
| fp4                   | fp4      |   5421 |     1741 | log_loss |     0.5483 |   0.5322 |    0.5652 |
| nf4                   | fp4      |   5421 |     1741 | AUROC    |     0.7412 |   0.7241 |    0.7567 |
| nf4                   | fp4      |   5421 |     1741 | log_loss |     0.6750 |   0.6438 |    0.7068 |
| transfer_minus_within | fp4      |   5421 |     1741 | AUROC    |     0.0009 |  -0.0063 |    0.0078 |
| transfer_minus_within | fp4      |   5421 |     1741 | log_loss |     0.1267 |   0.1081 |    0.1450 |

[Calibration](severity/calibration.csv) · [Joint failures](severity/joint_failures.csv). FP16 was correct for 5,421 original Qwen prompts. 503 failed in both formats, 368 only in NF4, and 1,238 only in FP4.

The planned GPU experiments in the [A5000 protocol](gpu/PROTOCOL.md) have no reported results. The later independent test is in the [cross-lingual extension](../FINAL_EXTENSION_RESULTS.md).

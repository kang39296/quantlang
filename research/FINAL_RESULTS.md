# QuantLang final results

All bracketed intervals are marginal 95% intervals unless labeled otherwise. Resampling clusters are question IDs. Positive accuracy penalty indicates lower accuracy under quantization. JSD applies to softmax probabilities renormalized over A–D. The scope and decision thresholds were fixed in the [sprint plan](SPRINT_PLAN.md).

## Table 1. Multilingual weight-quantization sensitivity

C→W and W→C use the FP16-correct and FP16-wrong denominators, respectively. The overall penalty combines both transitions over all IDs. Intervals for both accuracy levels, unconditional transitions and paired English contrasts are in the source tables. [Sensitivity CSV](sprint_outputs/tables/sensitivity.csv) · [Paired contrasts](sprint_outputs/tables/language_contrasts.csv)

| Comparison   | Language   | IDs   | FP16 → 4-bit accuracy (%)   | Penalty (pp)        | JSD (nats)              | C→W / FP16 correct (%)   | W→C / FP16 wrong (%)   |
|:-------------|:-----------|:------|:----------------------------|:--------------------|:------------------------|:-------------------------|:-----------------------|
| Qwen NF4     | English    | 1939  | 63.74 → 60.91               | 2.84 [1.24, 4.38]   | 0.0873 [0.0795, 0.0953] | 11.9 [10.1, 13.8]        | 13.1 [10.7, 15.6]      |
| Qwen NF4     | Korean     | 1939  | 47.81 → 45.33               | 2.48 [0.62, 4.33]   | 0.1337 [0.1247, 0.1429] | 21.8 [19.2, 24.6]        | 15.2 [13.0, 17.4]      |
| Qwen NF4     | Vietnamese | 1939  | 52.24 → 48.68               | 3.56 [1.81, 5.36]   | 0.1197 [0.1111, 0.1285] | 18.6 [16.3, 20.9]        | 12.9 [10.9, 15.1]      |
| Qwen NF4     | Chinese    | 1939  | 59.77 → 55.91               | 3.87 [2.27, 5.62]   | 0.0931 [0.0857, 0.1010] | 14.9 [12.9, 16.9]        | 12.6 [10.3, 15.0]      |
| Qwen NF4     | Spanish    | 1939  | 56.01 → 53.95               | 2.06 [0.36, 3.82]   | 0.1006 [0.0920, 0.1091] | 14.8 [12.7, 17.0]        | 14.2 [11.8, 16.8]      |
| Qwen FP4     | English    | 1939  | 63.74 → 55.08               | 8.66 [6.50, 10.83]  | 0.1931 [0.1818, 0.2048] | 26.4 [23.9, 28.8]        | 22.5 [19.3, 25.6]      |
| Qwen FP4     | Korean     | 1939  | 47.81 → 39.87               | 7.94 [5.57, 10.37]  | 0.2556 [0.2435, 0.2681] | 39.7 [36.7, 43.0]        | 21.1 [18.8, 23.5]      |
| Qwen FP4     | Vietnamese | 1939  | 52.24 → 42.70               | 9.54 [7.07, 11.86]  | 0.2360 [0.2238, 0.2482] | 36.4 [33.6, 39.3]        | 19.9 [17.4, 22.4]      |
| Qwen FP4     | Chinese    | 1939  | 59.77 → 51.78               | 7.99 [5.78, 10.16]  | 0.2002 [0.1889, 0.2121] | 27.6 [25.0, 30.3]        | 21.2 [18.3, 24.1]      |
| Qwen FP4     | Spanish    | 1939  | 56.01 → 45.69               | 10.31 [7.94, 12.53] | 0.2352 [0.2227, 0.2477] | 33.0 [30.4, 35.7]        | 18.5 [15.8, 21.1]      |
| Gemma NF4    | English    | 500   | 37.60 → 36.20               | 1.40 [-2.60, 5.20]  | 0.1736 [0.1537, 0.1948] | 27.7 [21.3, 34.0]        | 14.4 [10.6, 18.3]      |
| Gemma NF4    | Korean     | 500   | 33.40 → 31.80               | 1.60 [-2.60, 5.60]  | 0.2173 [0.1964, 0.2392] | 37.1 [29.9, 44.3]        | 16.2 [12.3, 20.1]      |
| Gemma NF4    | Vietnamese | 500   | 33.20 → 33.40               | -0.20 [-4.40, 3.80] | 0.2182 [0.1957, 0.2411] | 33.7 [26.5, 41.0]        | 17.1 [13.2, 21.3]      |
| Gemma NF4    | Chinese    | 500   | 33.40 → 33.40               | 0.00 [-4.20, 4.40]  | 0.2185 [0.1977, 0.2415] | 35.3 [28.1, 42.5]        | 17.7 [14.1, 21.6]      |
| Gemma NF4    | Spanish    | 500   | 38.60 → 34.40               | 4.20 [0.20, 8.60]   | 0.2291 [0.2071, 0.2517] | 36.3 [29.5, 43.0]        | 16.0 [12.1, 20.2]      |

## Table 2. FP16 margins and confidence

Cells show median [10th, 90th percentile]. Gap units are logits. The gold gap compares the gold score to the highest score among incorrect candidates and can be negative. Qwen uses the same FP16 baseline for NF4 and FP4. The source includes means and intervals. [Baseline CSV](sprint_outputs/tables/baseline.csv)

| Checkpoint   | Language   | IDs   | Top-two gap        | Gold gap              | Entropy (nats)          | Max. probability        | Input tokens   |
|:-------------|:-----------|:------|:-------------------|:----------------------|:------------------------|:------------------------|:---------------|
| Qwen         | English    | 1939  | 9.75 [1.22, 17.33] | 5.94 [-12.19, 17.30]  | 0.0007 [0.0000, 0.6512] | 0.9999 [0.7214, 1.0000] | 110 [84, 180]  |
| Qwen         | Korean     | 1939  | 6.91 [1.24, 14.38] | -0.89 [-12.79, 13.91] | 0.0100 [0.0000, 0.6427] | 0.9988 [0.7282, 1.0000] | 136 [97, 241]  |
| Qwen         | Vietnamese | 1939  | 7.78 [1.16, 15.96] | 0.97 [-13.63, 15.55]  | 0.0045 [0.0000, 0.6341] | 0.9995 [0.7404, 1.0000] | 127 [93, 220]  |
| Qwen         | Chinese    | 1939  | 9.47 [1.18, 16.99] | 4.00 [-13.18, 16.81]  | 0.0010 [0.0000, 0.6473] | 0.9999 [0.7303, 1.0000] | 111 [87, 178]  |
| Qwen         | Spanish    | 1939  | 9.16 [1.28, 16.56] | 2.19 [-13.20, 16.30]  | 0.0013 [0.0000, 0.5960] | 0.9999 [0.7641, 1.0000] | 130 [94, 224]  |
| Gemma        | English    | 500   | 6.36 [0.90, 13.53] | -3.38 [-13.13, 12.13] | 0.0154 [0.0000, 0.6910] | 0.9980 [0.6785, 1.0000] | 94 [66, 166]   |
| Gemma        | Korean     | 500   | 5.52 [1.03, 12.57] | -4.39 [-13.29, 9.97]  | 0.0354 [0.0001, 0.6945] | 0.9948 [0.6972, 1.0000] | 109 [74, 202]  |
| Gemma        | Vietnamese | 500   | 7.14 [1.34, 13.73] | -5.53 [-14.22, 11.22] | 0.0079 [0.0000, 0.6308] | 0.9990 [0.7504, 1.0000] | 108 [74, 207]  |
| Gemma        | Chinese    | 500   | 6.53 [1.09, 12.63] | -5.45 [-13.32, 10.91] | 0.0143 [0.0001, 0.6585] | 0.9982 [0.7217, 1.0000] | 92 [68, 165]   |
| Gemma        | Spanish    | 500   | 6.70 [1.03, 13.22] | -3.23 [-13.54, 11.94] | 0.0120 [0.0000, 0.6755] | 0.9985 [0.7174, 1.0000] | 104 [72, 193]  |

## Table 3. Shared-margin strata and flips

Cells show percentage [95% CI] and contributing IDs. Flip uses all items in each shared FP16 top-two gap bin. C→W uses only the FP16-correct items in each bin. Lower endpoints are inclusive. Small cells can produce wide or discrete bootstrap intervals. [Strata CSV](sprint_outputs/tables/margin_strata.csv)

### Qwen NF4

| FP16 gap   | Outcome   | English                   | Korean                    | Vietnamese                | Chinese                   | Spanish                   |
|:-----------|:----------|:--------------------------|:--------------------------|:--------------------------|:--------------------------|:--------------------------|
| 0–0.5      | Flip      | 56.4 [46.1, 67.9] · n=78  | 55.7 [44.3, 67.1] · n=70  | 60.9 [50.6, 71.3] · n=87  | 63.0 [53.3, 72.8] · n=92  | 50.0 [38.8, 61.3] · n=80  |
| 0–0.5      | C→W       | 46.2 [26.9, 65.4] · n=26  | 61.9 [42.9, 81.0] · n=21  | 52.4 [33.3, 71.4] · n=21  | 60.7 [42.9, 78.6] · n=28  | 48.0 [28.0, 68.0] · n=25  |
| 0.5–1      | Flip      | 60.0 [49.4, 70.6] · n=85  | 55.8 [45.3, 65.1] · n=86  | 55.8 [45.3, 66.3] · n=86  | 50.0 [39.2, 60.8] · n=74  | 47.1 [35.7, 58.6] · n=70  |
| 0.5–1      | C→W       | 59.4 [43.7, 75.0] · n=32  | 51.7 [34.5, 69.0] · n=29  | 65.4 [46.2, 84.6] · n=26  | 54.5 [36.4, 72.8] · n=22  | 50.0 [30.8, 69.2] · n=26  |
| 1–2        | Flip      | 48.4 [39.7, 57.1] · n=126 | 44.1 [36.5, 51.8] · n=170 | 51.4 [43.8, 59.6] · n=146 | 40.0 [32.4, 48.3] · n=145 | 44.8 [37.1, 53.1] · n=143 |
| 1–2        | C→W       | 42.5 [27.5, 57.5] · n=40  | 50.0 [37.0, 63.0] · n=54  | 52.1 [37.5, 66.7] · n=48  | 38.6 [26.3, 50.9] · n=57  | 49.1 [36.4, 61.8] · n=55  |
| 2–4        | Flip      | 41.2 [34.6, 48.3] · n=211 | 40.2 [35.0, 45.8] · n=286 | 37.1 [31.8, 42.7] · n=286 | 40.5 [33.8, 47.1] · n=210 | 46.3 [40.1, 52.5] · n=242 |
| 2–4        | C→W       | 33.7 [23.9, 43.5] · n=92  | 36.0 [27.0, 45.0] · n=100 | 36.3 [27.5, 45.1] · n=102 | 36.6 [26.8, 47.6] · n=82  | 39.8 [30.1, 50.5] · n=93  |
| 4–8        | Flip      | 28.2 [23.2, 33.1] · n=323 | 31.4 [27.0, 35.8] · n=452 | 31.4 [27.0, 36.0] · n=392 | 27.4 [22.5, 32.2] · n=329 | 25.1 [20.2, 29.9] · n=331 |
| 4–8        | C→W       | 25.6 [19.2, 32.7] · n=156 | 30.6 [24.3, 37.6] · n=173 | 32.6 [25.7, 39.4] · n=175 | 29.2 [22.4, 36.0] · n=161 | 26.2 [19.0, 33.4] · n=126 |
| ≥8         | Flip      | 3.9 [2.9, 5.1] · n=1116   | 12.5 [10.3, 14.6] · n=875 | 7.9 [6.3, 9.7] · n=942    | 6.3 [4.9, 7.8] · n=1089   | 6.6 [5.2, 8.2] · n=1073   |
| ≥8         | C→W       | 3.1 [2.0, 4.4] · n=890    | 10.5 [8.0, 13.1] · n=550  | 6.4 [4.5, 8.4] · n=641    | 5.6 [4.1, 7.2] · n=809    | 5.1 [3.7, 6.7] · n=761    |

### Qwen FP4

| FP16 gap   | Outcome   | English                    | Korean                    | Vietnamese                | Chinese                    | Spanish                    |
|:-----------|:----------|:---------------------------|:--------------------------|:--------------------------|:---------------------------|:---------------------------|
| 0–0.5      | Flip      | 71.8 [61.5, 80.8] · n=78   | 67.1 [55.7, 77.1] · n=70  | 58.6 [48.3, 69.0] · n=87  | 65.2 [55.4, 75.0] · n=92   | 76.2 [66.2, 85.0] · n=80   |
| 0–0.5      | C→W       | 84.6 [69.2, 96.2] · n=26   | 57.1 [38.1, 76.2] · n=21  | 66.7 [42.9, 85.7] · n=21  | 57.1 [39.3, 75.0] · n=28   | 80.0 [64.0, 92.1] · n=25   |
| 0.5–1      | Flip      | 61.2 [50.6, 70.6] · n=85   | 59.3 [48.8, 68.6] · n=86  | 61.6 [51.2, 72.1] · n=86  | 70.3 [59.5, 81.1] · n=74   | 64.3 [52.9, 75.7] · n=70   |
| 0.5–1      | C→W       | 75.0 [59.4, 87.5] · n=32   | 65.5 [48.3, 82.8] · n=29  | 53.8 [34.6, 73.1] · n=26  | 63.6 [40.9, 81.8] · n=22   | 65.4 [46.2, 80.8] · n=26   |
| 1–2        | Flip      | 63.5 [54.8, 71.4] · n=126  | 61.2 [53.5, 68.2] · n=170 | 56.8 [48.6, 65.1] · n=146 | 60.0 [52.4, 69.0] · n=145  | 62.2 [54.5, 69.9] · n=143  |
| 1–2        | C→W       | 55.0 [40.0, 70.0] · n=40   | 55.6 [42.6, 68.5] · n=54  | 68.8 [56.2, 81.2] · n=48  | 50.9 [36.8, 64.9] · n=57   | 58.2 [45.5, 70.9] · n=55   |
| 2–4        | Flip      | 60.7 [54.0, 67.3] · n=211  | 57.7 [52.1, 63.3] · n=286 | 57.3 [51.4, 63.3] · n=286 | 62.4 [55.7, 68.6] · n=210  | 64.5 [58.7, 70.7] · n=242  |
| 2–4        | C→W       | 55.4 [44.6, 65.2] · n=92   | 51.0 [41.0, 61.0] · n=100 | 58.8 [49.0, 67.6] · n=102 | 65.9 [54.9, 75.6] · n=82   | 61.3 [51.6, 71.0] · n=93   |
| 4–8        | Flip      | 50.2 [44.9, 55.7] · n=323  | 52.7 [48.0, 57.5] · n=452 | 50.5 [45.2, 55.4] · n=392 | 51.1 [45.6, 56.5] · n=329  | 51.4 [45.6, 56.5] · n=331  |
| 4–8        | C→W       | 48.7 [40.4, 56.4] · n=156  | 56.6 [49.1, 63.6] · n=173 | 48.0 [40.6, 55.4] · n=175 | 49.7 [42.2, 57.1] · n=161  | 47.6 [38.9, 55.6] · n=126  |
| ≥8         | Flip      | 17.9 [15.7, 20.3] · n=1116 | 32.6 [29.4, 35.7] · n=875 | 27.6 [24.7, 30.6] · n=942 | 18.2 [15.9, 20.4] · n=1089 | 25.9 [23.2, 28.6] · n=1073 |
| ≥8         | C→W       | 14.7 [12.6, 17.1] · n=890  | 28.7 [24.9, 32.7] · n=550 | 25.6 [22.3, 28.9] · n=641 | 15.7 [13.2, 18.3] · n=809  | 22.6 [19.4, 25.6] · n=761  |

### Gemma NF4

| FP16 gap   | Outcome   | English                   | Korean                    | Vietnamese                | Chinese                   | Spanish                   |
|:-----------|:----------|:--------------------------|:--------------------------|:--------------------------|:--------------------------|:--------------------------|
| 0–0.5      | Flip      | 56.5 [34.8, 73.9] · n=23  | 71.4 [53.6, 85.7] · n=28  | 47.6 [28.6, 71.4] · n=21  | 61.5 [42.3, 80.8] · n=26  | 70.4 [51.9, 88.9] · n=27  |
| 0–0.5      | C→W       | 50.0 [16.7, 83.3] · n=6   | 55.6 [22.2, 88.9] · n=9   | 60.0 [20.0, 100.0] · n=5  | 66.7 [41.7, 91.7] · n=12  | 66.7 [0.0, 100.0] · n=3   |
| 0.5–1      | Flip      | 71.0 [54.8, 87.1] · n=31  | 45.0 [25.0, 65.0] · n=20  | 42.1 [21.1, 63.2] · n=19  | 47.4 [26.3, 68.4] · n=19  | 69.6 [52.2, 87.0] · n=23  |
| 0.5–1      | C→W       | 60.0 [20.0, 100.0] · n=5  | 60.0 [20.0, 100.0] · n=5  | 42.9 [14.3, 85.7] · n=7   | 44.4 [11.1, 77.8] · n=9   | 50.0 [0.0, 100.0] · n=4   |
| 1–2        | Flip      | 56.1 [41.5, 70.7] · n=41  | 58.2 [43.6, 70.9] · n=55  | 46.2 [30.8, 61.5] · n=39  | 76.1 [63.0, 87.0] · n=46  | 48.8 [34.9, 65.1] · n=43  |
| 1–2        | C→W       | 36.4 [9.1, 63.6] · n=11   | 66.7 [41.7, 91.7] · n=12  | 46.2 [23.1, 69.2] · n=13  | 80.0 [50.0, 100.0] · n=10 | 33.3 [8.3, 58.3] · n=12   |
| 2–4        | Flip      | 44.0 [33.3, 54.8] · n=84  | 57.1 [47.2, 67.0] · n=91  | 50.0 [38.9, 62.5] · n=72  | 57.4 [45.6, 69.1] · n=68  | 48.7 [38.2, 60.5] · n=76  |
| 2–4        | C→W       | 42.1 [21.1, 63.2] · n=19  | 54.2 [33.3, 75.0] · n=24  | 62.5 [37.5, 81.2] · n=16  | 58.8 [35.3, 82.4] · n=17  | 32.0 [16.0, 52.0] · n=25  |
| 4–8        | Flip      | 31.6 [22.8, 40.4] · n=114 | 43.3 [35.1, 51.5] · n=134 | 39.3 [31.1, 48.4] · n=122 | 40.0 [32.4, 48.3] · n=145 | 44.0 [34.5, 52.6] · n=116 |
| 4–8        | C→W       | 37.2 [23.3, 51.2] · n=43  | 43.1 [31.3, 56.9] · n=51  | 36.4 [21.2, 51.5] · n=33  | 35.0 [20.0, 50.0] · n=40  | 43.9 [29.3, 58.5] · n=41  |
| ≥8         | Flip      | 19.8 [14.5, 25.6] · n=207 | 20.9 [15.1, 27.3] · n=172 | 30.8 [24.7, 36.6] · n=227 | 22.4 [16.8, 28.1] · n=196 | 31.6 [25.1, 37.7] · n=215 |
| ≥8         | C→W       | 17.3 [10.6, 25.0] · n=104 | 16.7 [7.6, 25.8] · n=66   | 23.9 [15.2, 32.6] · n=92  | 19.0 [11.4, 27.8] · n=79  | 33.3 [24.1, 42.6] · n=108 |

## Table 4A. Paired numerical perturbations

Centered magnitude and relative change are measured in four-candidate logit units. Gold centered change subtracts the mean of the four quantized-minus-FP16 logit changes. Δ gold margin lets the strongest incorrect candidate change under quantization. Pairwise changes hold the baseline candidate pair fixed. [Sensitivity CSV](sprint_outputs/tables/sensitivity.csv) · [All six fixed A–D pair changes](sprint_outputs/tables/fixed_pair_changes.csv)

| Comparison   | Language   | RMS               | L2                | L∞                | Δ gold centered      | Δ gold vs. FP16 distractor   | Δ gold margin        | Δ FP16 winner vs. runner-up   |
|:-------------|:-----------|:------------------|:------------------|:------------------|:---------------------|:-----------------------------|:---------------------|:------------------------------|
| Qwen NF4     | English    | 2.18 [2.12, 2.24] | 4.37 [4.24, 4.49] | 3.30 [3.21, 3.40] | -1.06 [-1.18, -0.94] | -0.31 [-0.52, -0.11]         | -1.06 [-1.28, -0.86] | -2.08 [-2.27, -1.88]          |
| Qwen NF4     | Korean     | 2.61 [2.54, 2.68] | 5.22 [5.08, 5.36] | 3.96 [3.85, 4.07] | -1.10 [-1.25, -0.95] | 0.35 [0.09, 0.61]            | -0.37 [-0.63, -0.11] | -3.12 [-3.33, -2.91]          |
| Qwen NF4     | Vietnamese | 2.57 [2.50, 2.63] | 5.13 [5.00, 5.26] | 3.89 [3.78, 3.99] | -1.26 [-1.41, -1.12] | -0.13 [-0.38, 0.14]          | -0.90 [-1.15, -0.65] | -2.72 [-2.93, -2.51]          |
| Qwen NF4     | Chinese    | 2.41 [2.35, 2.48] | 4.82 [4.69, 4.95] | 3.63 [3.53, 3.74] | -1.29 [-1.43, -1.15] | -0.43 [-0.65, -0.18]         | -1.17 [-1.41, -0.93] | -2.65 [-2.85, -2.46]          |
| Qwen NF4     | Spanish    | 2.30 [2.24, 2.37] | 4.61 [4.48, 4.73] | 3.50 [3.40, 3.60] | -0.97 [-1.10, -0.84] | -0.06 [-0.30, 0.17]          | -0.76 [-0.99, -0.52] | -2.38 [-2.58, -2.19]          |
| Qwen FP4     | English    | 3.52 [3.43, 3.63] | 7.05 [6.85, 7.26] | 5.39 [5.23, 5.55] | -1.77 [-1.98, -1.57] | -0.52 [-0.88, -0.17]         | -2.21 [-2.57, -1.85] | -3.28 [-3.59, -2.98]          |
| Qwen FP4     | Korean     | 3.85 [3.75, 3.95] | 7.69 [7.49, 7.89] | 5.89 [5.73, 6.05] | -1.71 [-1.94, -1.48] | 0.22 [-0.15, 0.62]           | -1.40 [-1.78, -1.00] | -4.56 [-4.86, -4.24]          |
| Qwen FP4     | Vietnamese | 3.95 [3.84, 4.06] | 7.91 [7.68, 8.11] | 6.03 [5.86, 6.19] | -1.71 [-1.94, -1.48] | 0.13 [-0.24, 0.50]           | -1.75 [-2.14, -1.36] | -3.76 [-4.08, -3.43]          |
| Qwen FP4     | Chinese    | 3.64 [3.55, 3.74] | 7.29 [7.10, 7.48] | 5.53 [5.39, 5.68] | -1.92 [-2.13, -1.71] | -0.43 [-0.77, -0.08]         | -2.17 [-2.54, -1.80] | -3.82 [-4.13, -3.54]          |
| Qwen FP4     | Spanish    | 4.00 [3.89, 4.11] | 7.99 [7.78, 8.21] | 6.11 [5.94, 6.27] | -2.09 [-2.33, -1.87] | -0.34 [-0.73, 0.05]          | -2.39 [-2.80, -2.00] | -4.47 [-4.79, -4.15]          |
| Gemma NF4    | English    | 2.79 [2.65, 2.95] | 5.58 [5.29, 5.90] | 4.23 [4.00, 4.48] | -0.53 [-0.84, -0.24] | 1.20 [0.70, 1.70]            | 0.09 [-0.46, 0.62]   | -2.62 [-3.06, -2.16]          |
| Gemma NF4    | Korean     | 3.05 [2.91, 3.19] | 6.10 [5.82, 6.39] | 4.67 [4.45, 4.90] | -0.37 [-0.70, -0.05] | 2.11 [1.55, 2.67]            | 0.97 [0.43, 1.52]    | -3.54 [-3.93, -3.14]          |
| Gemma NF4    | Vietnamese | 3.46 [3.30, 3.63] | 6.92 [6.59, 7.27] | 5.32 [5.05, 5.58] | -0.41 [-0.80, -0.03] | 2.47 [1.82, 3.17]            | 1.36 [0.65, 2.04]    | -4.15 [-4.64, -3.66]          |
| Gemma NF4    | Chinese    | 3.12 [2.97, 3.27] | 6.23 [5.94, 6.55] | 4.73 [4.49, 4.98] | -0.51 [-0.85, -0.18] | 1.93 [1.35, 2.48]            | 0.58 [0.01, 1.15]    | -3.35 [-3.80, -2.91]          |
| Gemma NF4    | Spanish    | 3.31 [3.15, 3.48] | 6.62 [6.31, 6.97] | 5.07 [4.82, 5.34] | -1.01 [-1.39, -0.65] | 1.19 [0.56, 1.82]            | -0.21 [-0.88, 0.40]  | -3.95 [-4.44, -3.49]          |

## Table 4B. Language contrasts on same-question, same-margin-bin support

Differences subtract English within question ID. C→W uses the subset where both FP16 answers were correct. Gold direction is the signed gold–FP16-distractor change divided by √2 times centered L2, with zero direction assigned at zero drift. Holm adjustment covers the four language contrasts within each comparison and metric. Unrestricted contrasts, their direction metrics and the 500-ID Qwen sensitivity are in the source. [Paired contrasts CSV](sprint_outputs/tables/language_contrasts.csv)

| Comparison   | Language   | Same-bin IDs (%)   | RMS difference     | RMS Holm p   | Both-correct IDs   | C→W difference (pp)   | Gold direction difference   |
|:-------------|:-----------|:-------------------|:-------------------|:-------------|:-------------------|:----------------------|:----------------------------|
| Qwen NF4     | Spanish    | 1049 (54.1%)       | 0.11 [0.02, 0.20]  | 0.020        | 710                | 1.55 [-0.28, 3.38]    | 0.014 [-0.020, 0.048]       |
| Qwen NF4     | Korean     | 860 (44.4%)        | 0.53 [0.41, 0.67]  | 0.002        | 510                | 5.88 [2.75, 8.82]     | 0.019 [-0.026, 0.065]       |
| Qwen NF4     | Vietnamese | 934 (48.2%)        | 0.47 [0.36, 0.58]  | 0.002        | 586                | 4.44 [2.05, 6.83]     | -0.032 [-0.074, 0.006]      |
| Qwen NF4     | Chinese    | 1073 (55.3%)       | 0.29 [0.20, 0.37]  | 0.002        | 739                | 0.81 [-1.08, 2.71]    | -0.031 [-0.065, 0.002]      |
| Qwen FP4     | Spanish    | 1049 (54.1%)       | 0.69 [0.51, 0.86]  | 0.002        | 710                | 10.85 [7.32, 14.23]   | -0.057 [-0.097, -0.018]     |
| Qwen FP4     | Korean     | 860 (44.4%)        | 0.69 [0.48, 0.91]  | 0.002        | 510                | 16.27 [11.57, 20.98]  | -0.010 [-0.057, 0.038]      |
| Qwen FP4     | Vietnamese | 934 (48.2%)        | 0.59 [0.40, 0.78]  | 0.002        | 586                | 10.92 [6.83, 15.19]   | 0.005 [-0.038, 0.048]       |
| Qwen FP4     | Chinese    | 1073 (55.3%)       | 0.15 [-0.01, 0.30] | 0.057        | 739                | 3.52 [0.54, 6.63]     | -0.040 [-0.076, -0.000]     |
| Gemma NF4    | Spanish    | 197 (39.4%)        | 0.51 [0.21, 0.80]  | 0.002        | 72                 | 1.39 [-9.76, 12.50]   | -0.059 [-0.152, 0.032]      |
| Gemma NF4    | Korean     | 158 (31.6%)        | 0.05 [-0.26, 0.34] | 0.742        | 46                 | -6.52 [-17.39, 4.35]  | 0.120 [0.014, 0.225]        |
| Gemma NF4    | Vietnamese | 194 (38.8%)        | 0.36 [0.03, 0.68]  | 0.102        | 62                 | -3.23 [-14.52, 8.06]  | -0.004 [-0.098, 0.093]      |
| Gemma NF4    | Chinese    | 192 (38.4%)        | 0.17 [-0.14, 0.47] | 0.558        | 62                 | -3.23 [-12.90, 6.45]  | 0.065 [-0.025, 0.157]       |

## Table 5A. Grouped held-out forecasting

Models M0–M3 share identical folds and targets within each evaluation. M0 uses language and subject. M1 adds log input tokens to M0. M2 adds FP16 top-two margin and four-candidate entropy to M0. M3 adds length to M2. AUPRC is average precision. Transfer retrains on the source after excluding every held-out target question ID. [Metrics CSV](sprint_outputs/tables/forecast_metrics.csv) · [Fold assignments](sprint_outputs/tables/question_folds.csv) · [Held-out predictions](sprint_outputs/tables/forecast_predictions.csv)

| Evaluation           | Model   | FP16-correct rows   | C→W events (%)   | AUROC                   | AUPRC                   | Brier                   | log_loss                |
|:---------------------|:--------|:--------------------|:-----------------|:------------------------|:------------------------|:------------------------|:------------------------|
| Qwen NF4             | M0      | 5421                | 871 (16.1%)      | 0.5993 [0.5745, 0.6230] | 0.2143 [0.1928, 0.2400] | 0.1335 [0.1256, 0.1419] | 0.4349 [0.4148, 0.4565] |
| Qwen NF4             | M1      | 5421                | 871 (16.1%)      | 0.6007 [0.5758, 0.6241] | 0.2135 [0.1913, 0.2380] | 0.1336 [0.1257, 0.1421] | 0.4350 [0.4145, 0.4566] |
| Qwen NF4             | M2      | 5421                | 871 (16.1%)      | 0.8168 [0.8001, 0.8332] | 0.4190 [0.3836, 0.4596] | 0.1106 [0.1040, 0.1173] | 0.3508 [0.3321, 0.3697] |
| Qwen NF4             | M3      | 5421                | 871 (16.1%)      | 0.8166 [0.8001, 0.8331] | 0.4216 [0.3865, 0.4633] | 0.1105 [0.1040, 0.1173] | 0.3509 [0.3323, 0.3699] |
| Qwen FP4             | M0      | 5421                | 1741 (32.1%)     | 0.5997 [0.5809, 0.6187] | 0.4036 [0.3744, 0.4361] | 0.2130 [0.2067, 0.2195] | 0.6160 [0.6018, 0.6305] |
| Qwen FP4             | M1      | 5421                | 1741 (32.1%)     | 0.5994 [0.5809, 0.6184] | 0.4033 [0.3743, 0.4358] | 0.2131 [0.2068, 0.2196] | 0.6162 [0.6020, 0.6307] |
| Qwen FP4             | M2      | 5421                | 1741 (32.1%)     | 0.7404 [0.7239, 0.7564] | 0.5377 [0.5069, 0.5682] | 0.1848 [0.1781, 0.1915] | 0.5483 [0.5322, 0.5652] |
| Qwen FP4             | M3      | 5421                | 1741 (32.1%)     | 0.7432 [0.7270, 0.7594] | 0.5410 [0.5104, 0.5719] | 0.1842 [0.1777, 0.1909] | 0.5466 [0.5306, 0.5629] |
| Gemma NF4            | M0      | 881                 | 299 (33.9%)      | 0.5383 [0.4882, 0.5886] | 0.3931 [0.3323, 0.4668] | 0.2340 [0.2179, 0.2489] | 0.6664 [0.6302, 0.7013] |
| Gemma NF4            | M1      | 881                 | 299 (33.9%)      | 0.5360 [0.4861, 0.5862] | 0.3921 [0.3310, 0.4642] | 0.2341 [0.2180, 0.2490] | 0.6670 [0.6304, 0.7020] |
| Gemma NF4            | M2      | 881                 | 299 (33.9%)      | 0.6412 [0.5970, 0.6857] | 0.4820 [0.4135, 0.5579] | 0.2160 [0.2005, 0.2319] | 0.6251 [0.5879, 0.6645] |
| Gemma NF4            | M3      | 881                 | 299 (33.9%)      | 0.6393 [0.5949, 0.6841] | 0.4790 [0.4104, 0.5544] | 0.2166 [0.2010, 0.2324] | 0.6268 [0.5890, 0.6662] |
| Qwen NF4 → Gemma NF4 | M0      | 881                 | 299 (33.9%)      | 0.5303 [0.4802, 0.5824] | 0.3775 [0.3122, 0.4552] | 0.2578 [0.2294, 0.2851] | 0.7660 [0.6891, 0.8412] |
| Qwen NF4 → Gemma NF4 | M1      | 881                 | 299 (33.9%)      | 0.5317 [0.4828, 0.5834] | 0.3811 [0.3153, 0.4599] | 0.2600 [0.2311, 0.2879] | 0.7765 [0.6972, 0.8541] |
| Qwen NF4 → Gemma NF4 | M2      | 881                 | 299 (33.9%)      | 0.6629 [0.6193, 0.7079] | 0.4600 [0.3941, 0.5366] | 0.2284 [0.2055, 0.2517] | 0.6851 [0.6174, 0.7524] |
| Qwen NF4 → Gemma NF4 | M3      | 881                 | 299 (33.9%)      | 0.6631 [0.6197, 0.7071] | 0.4570 [0.3920, 0.5320] | 0.2275 [0.2050, 0.2505] | 0.6797 [0.6134, 0.7457] |
| Gemma NF4 → Qwen NF4 | M0      | 5421                | 871 (16.1%)      | 0.5184 [0.4915, 0.5449] | 0.1786 [0.1598, 0.2042] | 0.1861 [0.1801, 0.1924] | 0.5579 [0.5443, 0.5724] |
| Gemma NF4 → Qwen NF4 | M1      | 5421                | 871 (16.1%)      | 0.5200 [0.4934, 0.5464] | 0.1782 [0.1593, 0.2031] | 0.1873 [0.1813, 0.1936] | 0.5605 [0.5469, 0.5748] |
| Gemma NF4 → Qwen NF4 | M2      | 5421                | 871 (16.1%)      | 0.7639 [0.7439, 0.7834] | 0.3538 [0.3209, 0.3914] | 0.1354 [0.1291, 0.1419] | 0.4274 [0.4120, 0.4436] |
| Gemma NF4 → Qwen NF4 | M3      | 5421                | 871 (16.1%)      | 0.7646 [0.7447, 0.7839] | 0.3539 [0.3209, 0.3921] | 0.1345 [0.1283, 0.1412] | 0.4251 [0.4097, 0.4415] |

## Table 5B. Paired changes in predictive performance

Differences subtract the latter model. Positive AUROC/AUPRC and negative Brier/log-loss differences favor the former model. Intervals resample question IDs with fixed out-of-fold predictions. [Paired performance CSV](sprint_outputs/tables/forecast_contrasts.csv)

| Evaluation           | Contrast   | AUROC                     | AUPRC                     | Brier                      | log_loss                   |
|:---------------------|:-----------|:--------------------------|:--------------------------|:---------------------------|:---------------------------|
| Qwen NF4             | M2−M1      | 0.2161 [0.1937, 0.2413]   | 0.2055 [0.1771, 0.2383]   | -0.0230 [-0.0274, -0.0186] | -0.0842 [-0.0979, -0.0720] |
| Qwen NF4             | M3−M2      | -0.0002 [-0.0013, 0.0009] | 0.0026 [-0.0013, 0.0065]  | -0.0001 [-0.0004, 0.0003]  | 0.0000 [-0.0009, 0.0009]   |
| Qwen NF4             | M2−M0      | 0.2175 [0.1947, 0.2434]   | 0.2048 [0.1769, 0.2369]   | -0.0228 [-0.0273, -0.0186] | -0.0841 [-0.0977, -0.0719] |
| Qwen FP4             | M2−M1      | 0.1409 [0.1232, 0.1584]   | 0.1344 [0.1110, 0.1571]   | -0.0283 [-0.0329, -0.0234] | -0.0679 [-0.0786, -0.0563] |
| Qwen FP4             | M3−M2      | 0.0028 [0.0002, 0.0053]   | 0.0033 [-0.0021, 0.0089]  | -0.0006 [-0.0015, 0.0001]  | -0.0017 [-0.0036, 0.0003]  |
| Qwen FP4             | M2−M0      | 0.1406 [0.1229, 0.1579]   | 0.1341 [0.1109, 0.1565]   | -0.0282 [-0.0328, -0.0233] | -0.0677 [-0.0784, -0.0563] |
| Gemma NF4            | M2−M1      | 0.1051 [0.0686, 0.1455]   | 0.0899 [0.0534, 0.1300]   | -0.0181 [-0.0270, -0.0093] | -0.0419 [-0.0626, -0.0214] |
| Gemma NF4            | M3−M2      | -0.0019 [-0.0049, 0.0015] | -0.0030 [-0.0087, 0.0024] | 0.0006 [-0.0004, 0.0015]   | 0.0017 [-0.0006, 0.0039]   |
| Gemma NF4            | M2−M0      | 0.1029 [0.0655, 0.1443]   | 0.0889 [0.0520, 0.1290]   | -0.0180 [-0.0271, -0.0091] | -0.0413 [-0.0625, -0.0203] |
| Qwen NF4 → Gemma NF4 | M2−M1      | 0.1312 [0.0815, 0.1796]   | 0.0789 [0.0165, 0.1376]   | -0.0316 [-0.0463, -0.0166] | -0.0914 [-0.1333, -0.0485] |
| Qwen NF4 → Gemma NF4 | M3−M2      | 0.0002 [-0.0035, 0.0036]  | -0.0030 [-0.0096, 0.0028] | -0.0008 [-0.0022, 0.0005]  | -0.0054 [-0.0096, -0.0013] |
| Qwen NF4 → Gemma NF4 | M2−M0      | 0.1326 [0.0810, 0.1815]   | 0.0824 [0.0174, 0.1404]   | -0.0295 [-0.0438, -0.0146] | -0.0809 [-0.1221, -0.0399] |
| Gemma NF4 → Qwen NF4 | M2−M1      | 0.2439 [0.2225, 0.2649]   | 0.1756 [0.1535, 0.1989]   | -0.0519 [-0.0567, -0.0473] | -0.1330 [-0.1440, -0.1221] |
| Gemma NF4 → Qwen NF4 | M3−M2      | 0.0007 [-0.0005, 0.0020]  | 0.0001 [-0.0025, 0.0026]  | -0.0008 [-0.0012, -0.0005] | -0.0023 [-0.0031, -0.0014] |
| Gemma NF4 → Qwen NF4 | M2−M0      | 0.2455 [0.2240, 0.2664]   | 0.1752 [0.1533, 0.1986]   | -0.0507 [-0.0554, -0.0461] | -0.1305 [-0.1414, -0.1192] |

## Table 6A. Context-extension dose–response

Effects subtract original-prompt quantization outcomes and average languages and templates within question ID. Actual additions are nonpadding tokens. Qwen averages 300 IDs and Gemma 100. [Full dose, adjacent-dose and subgroup data](sprint_outputs/tables/context_contrasts.csv) · [Slopes per 100 actual tokens](sprint_outputs/tables/context_trends.csv)

| Comparison   | Target   | IDs   | Mean actual [min, max]   | ΔJSD (nats)               | ΔPenalty (pp)       | ΔCentered RMS        | ΔGold log-loss penalty (nats)   |
|:-------------|:---------|:------|:-------------------------|:--------------------------|:--------------------|:---------------------|:--------------------------------|
| Qwen NF4     | +32      | 300   | 29.1 [25, 33]            | 0.0174 [0.0032, 0.0317]   | 0.59 [-2.37, 3.37]  | 0.07 [-0.02, 0.17]   | -0.467 [-0.697, -0.261]         |
| Qwen NF4     | +64      | 300   | 65.9 [62, 73]            | 0.0169 [0.0016, 0.0322]   | -0.33 [-3.52, 2.81] | 0.07 [-0.03, 0.17]   | -0.560 [-0.831, -0.315]         |
| Qwen NF4     | +128     | 300   | 125.2 [121, 131]         | 0.0132 [-0.0018, 0.0286]  | 0.37 [-2.78, 3.52]  | 0.00 [-0.10, 0.11]   | -0.612 [-0.882, -0.361]         |
| Gemma NF4    | +32      | 100   | 27.8 [21, 33]            | 0.0141 [-0.0157, 0.0410]  | -0.44 [-6.33, 5.22] | -0.03 [-0.23, 0.16]  | -0.043 [-0.508, 0.407]          |
| Gemma NF4    | +64      | 100   | 60.6 [49, 66]            | -0.0003 [-0.0345, 0.0304] | -1.44 [-7.22, 3.89] | -0.20 [-0.42, 0.02]  | 0.109 [-0.391, 0.599]           |
| Gemma NF4    | +128     | 100   | 114.8 [101, 125]         | 0.0007 [-0.0380, 0.0375]  | -0.78 [-7.11, 5.22] | -0.24 [-0.49, -0.00] | 0.000 [-0.524, 0.530]           |

## Table 6B. Longest context by language and template

Language rows average templates and template rows average languages. These are descriptive cuts of the same paired data. [All language × template cells](sprint_outputs/tables/context_contrasts.csv) · [Matched 100-ID comparison](sprint_outputs/tables/paired_context.csv)

| Checkpoint   | Subgroup   | ΔJSD (nats)               |
|:-------------|:-----------|:--------------------------|
| Qwen NF4     | English    | 0.0304 [0.0085, 0.0517]   |
| Qwen NF4     | Korean     | -0.0050 [-0.0311, 0.0235] |
| Qwen NF4     | Vietnamese | 0.0144 [-0.0103, 0.0383]  |
| Qwen NF4     | Template 0 | 0.0109 [-0.0042, 0.0266]  |
| Qwen NF4     | Template 1 | 0.0181 [0.0010, 0.0351]   |
| Qwen NF4     | Template 2 | 0.0106 [-0.0060, 0.0268]  |
| Gemma NF4    | English    | -0.0070 [-0.0689, 0.0524] |
| Gemma NF4    | Korean     | 0.0224 [-0.0299, 0.0745]  |
| Gemma NF4    | Vietnamese | -0.0132 [-0.0740, 0.0455] |
| Gemma NF4    | Template 0 | -0.0085 [-0.0503, 0.0298] |
| Gemma NF4    | Template 1 | 0.0010 [-0.0381, 0.0386]  |
| Gemma NF4    | Template 2 | 0.0097 [-0.0327, 0.0512]  |

## Table 7A. Original length evidence and practical-bound sensitivity

Frozen adjusted associations are per doubling of input tokens, conditional on question, language and FP16 gold margin. The context and rewrite contrasts are prompt interventions with their own effect scales. The Qwen NF4 adjustment retains the unexecuted original rewriting slot with multiplicity input p=1. The revised human-reviewed contrast has an exploratory raw p-value. The 90% CI sensitivity checks ±0.005, ±0.010, ±0.020, ±0.050 and ±0.100 nats. None is adopted as a smallest effect of scientific interest. [Verified estimates and family inputs](sprint_outputs/tables/precision.csv) · [Bound grid](sprint_outputs/tables/equivalence.csv) · [Paired slope differences](sprint_outputs/tables/paired_length_slopes.csv) · [Duplicate-option sensitivity](sprint_outputs/tables/length_robustness.csv)

| Comparison   | Contrast                     | IDs   | JSD (nats) and 95% CI    | Raw p   | Frozen-family Holm p   | 90% CI            | Smallest tested containing bound   |
|:-------------|:-----------------------------|:------|:-------------------------|:--------|:-----------------------|:------------------|:-----------------------------------|
| Qwen NF4     | Adjusted length per doubling | 1939  | 0.0303 [-0.0192, 0.0798] | 0.230   | 0.461                  | [-0.0113, 0.0719] | ±0.100                             |
| Qwen FP4     | Adjusted length per doubling | 1939  | 0.0521 [-0.0114, 0.1155] | 0.108   | 0.108                  | [-0.0012, 0.1053] | None tested                        |
| Gemma NF4    | Adjusted length per doubling | 500   | 0.0192 [-0.1038, 0.1423] | 0.759   | 1.000                  | [-0.0839, 0.1224] | None tested                        |
| Qwen NF4     | Context +128 vs. original    | 300   | 0.0132 [-0.0018, 0.0286] | 0.088   | 0.265                  | [0.0007, 0.0259]  | ±0.050                             |
| Gemma NF4    | Context +128 vs. original    | 100   | 0.0007 [-0.0380, 0.0375] | 0.967   | 1.000                  | [-0.0320, 0.0318] | ±0.050                             |
| Qwen NF4     | Long vs. short rewrite       | 194   | 0.0124 [-0.0069, 0.0323] | 0.214   | Exploratory            | [-0.0038, 0.0291] | ±0.050                             |

## Table 7B. Planning precision by independent question ID

Projected total IDs use observed marginal 95% CI half-width times the inverse square-root scaling expected under the same sampling, dependence and design. Values are approximate planning scenarios. Observational designs may have different within-ID length variation on a larger corpus. [Precision projections CSV](sprint_outputs/tables/projected_ids.csv)

| Comparison   | Contrast                     | Observed IDs   | ±0.005 nats   | ±0.010 nats   | ±0.020 nats   |
|:-------------|:-----------------------------|:---------------|:--------------|:--------------|:--------------|
| Qwen NF4     | Adjusted length per doubling | 1939           | 190,297       | 47,575        | 11,894        |
| Qwen FP4     | Adjusted length per doubling | 1939           | 312,611       | 78,153        | 19,539        |
| Gemma NF4    | Adjusted length per doubling | 500            | 302,666       | 75,667        | 18,917        |
| Qwen NF4     | Context +128 vs. original    | 300            | 2,774         | 694           | 174           |
| Gemma NF4    | Context +128 vs. original    | 100            | 5,701         | 1,426         | 357           |
| Qwen NF4     | Long vs. short rewrite       | 194            | 2,993         | 749           | 188           |

## Figures and numerical sources

**Figure 1.** Original hypothesis and decision-fragility framework. Dashed arrows represent hypotheses. Solid paths in the right panel describe how the recorded logit gaps and score changes determine the final decision.

![Figure 1](sprint_outputs/figures/fig1-framework.png)

[Vector PDF](sprint_outputs/figures/fig1-framework.pdf)

**Figure 2.** Prediction flip rates and conditional correct-to-wrong rates across shared FP16 top-two margin bins. Points are offset within bins for legibility. Bars show marginal 95% question-ID bootstrap intervals.

![Figure 2](sprint_outputs/figures/fig2-margin-flips.png)

[Vector PDF](sprint_outputs/figures/fig2-margin-flips.pdf) · [Plot data](sprint_outputs/figures/fig2-margin-flips.csv)

**Figure 3.** Left panel shows model × language means and marginal 95% intervals for centered RMS and accuracy penalty. Right panel shows paired RMS differences vs. English for same-question rows in the same FP16 top-gap bin. The dashed line is the prespecified +0.25 RMS gate.

![Figure 3](sprint_outputs/figures/fig3-perturbation-accuracy.png)

[Vector PDF](sprint_outputs/figures/fig3-perturbation-accuracy.pdf) · [Plot data](sprint_outputs/figures/fig3-perturbation-accuracy.csv) · [Same-bin contrast data](sprint_outputs/figures/fig3-matched-rms.csv)

**Figure 4.** Paired held-out gains and 95% question-ID bootstrap intervals. The first three rows evaluate within-checkpoint models. Arrows indicate source-to-target transfer. The dashed lines show the decision thresholds for AUROC and log loss.

![Figure 4](sprint_outputs/figures/fig4-forecasting.png)

[Vector PDF](sprint_outputs/figures/fig4-forecasting.pdf) · [Plot data](sprint_outputs/figures/fig4-forecasting.csv)

**Figure 5.** Changes from original prompts at the three nominal doses, plotted against mean actual input-token additions. Points average languages and templates within each question. Bars show marginal paired 95% intervals.

![Figure 5](sprint_outputs/figures/fig5-context-doses.png)

[Vector PDF](sprint_outputs/figures/fig5-context-doses.pdf) · [Plot data](sprint_outputs/figures/fig5-context-doses.csv)

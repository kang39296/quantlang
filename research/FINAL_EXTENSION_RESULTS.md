# Cross-lingual extension: results (2026-12-08)

Protocol frozen before new outcomes: [PROTOCOL.md](extension/PROTOCOL.md) (SHA-256 alongside). Departures: [DEVIATIONS.md](extension/DEVIATIONS.md).
**MMLU rows are exploratory** (archived Global-MMLU-Lite scores). **Belebele rows are the independent test**: 881 aligned questions
(900 minus a 10-passage smoke set), five languages (en, es, ko, vi, zh), Qwen2.5-7B-Instruct (primary) and Gemma-3-4B-it
(secondary, bfloat16 reference). Dataset and checkpoint change together, so their separate effects are not identified.
Intervals are marginal 95% bootstrap intervals, clustered by question (MMLU) or passage (Belebele).

## Confirmatory criteria on Belebele

| Criterion | Qwen-7B (primary) | Gemma-4B |
|---|---|---|
| H1: NF4 lowers pairwise cross-language agreement | **Not met**: −0.8 pp [−1.8, +0.3] | Met: −1.8 pp [−3.4, −0.3] |
| H2: co-failure observed/expected > 1 given own FP16 confidence | Met, narrowly: 1.80 [1.02, 2.78], 23 pairs | Met: 1.42 [1.06, 1.83], 95 pairs |
| H3: frozen confidence predictor beats length (AUROC ≥ +0.02, log loss ≥ 0.005) | Met: +0.373 [0.322, 0.427]; 0.144 | Met: +0.297 [0.262, 0.334]; 0.088 |

Qwen-7B has 23 co-failing pairs, below any comfortable event count. Treat its H2 as preliminary.

## E1. Consistency and correctness (quantized − FP16, percentage points)

| Configuration | Questions | Accuracy Δ | Pairwise agreement FP16→Q | Agreement Δ | All-five agreement Δ | All-five correct Δ | New / resolved pair disagreement |
|---|--:|--:|--:|--:|--:|--:|--:|
| MMLU · Qwen-3B NF4 | 1939 | −3.0 [−3.9, −2.0] | 65.2→62.8 | −2.4 [−3.6, −1.2] | −4.0 [−6.1, −2.0] | −4.2 [−5.9, −2.7] | 14.2 / 11.8 |
| MMLU · Qwen-3B FP4 | 1939 | −8.9 [−10.3, −7.4] | 65.2→53.8 | −11.3 [−12.9, −9.8] | −15.8 [−18.1, −13.3] | −12.8 [−14.8, −10.8] | 25.8 / 14.5 |
| MMLU · Gemma-1B NF4 | 500 | −1.4 [−3.9, +1.2] | 56.3→56.7 | +0.4 [−2.3, +3.2] | +1.0 [−3.2, +5.2] | −0.6 [−3.2, +2.0] | 18.5 / 18.9 |
| Belebele · Qwen-7B NF4 | 881 | −0.9 [−1.6, −0.2] | 84.5→83.7 | −0.8 [−1.8, +0.3] | −2.3 [−4.4, −0.2] | −2.2 [−4.3, −0.1] | 4.9 / 4.1 |
| Belebele · Gemma-4B NF4 | 881 | −3.6 [−4.7, −2.5] | 73.0→71.1 | −1.8 [−3.4, −0.3] | −3.4 [−6.1, −0.8] | −4.3 [−6.6, −1.9] | 10.9 / 9.0 |

Net agreement loss is small under NF4 and tracks accuracy loss. Churn is much larger than the net change: pairs break and
re-form at similar rates. Agreement is not correctness: in several configurations "agree and wrong" rises while "agree and correct" falls.
Alignment check: gold letters agree across all five languages for every question (Global-MMLU and Belebele). On Global-MMLU,
the only numeric-option differences are trailing zeros ([audit](extension/mmlu_alignment.json)).

![Consistency changes](extension/figures/fig1_consistency.png)

## E2–E3. Shared failures

Failure = FP16 correct and quantized wrong. O/E = observed cross-language co-failing pairs over expectation.
C1 conditions on own-language margin, entropy, length, language and subject; C2 adds the other languages' FP16 confidence;
C3 adds how many other languages were FP16-correct; C4 is C2 plus gold and runner-up answer letters.

| Configuration | Failures / eligible | Co-failing pairs | O/E margin-stratified permutation (p) | C1 | C2 | C3 (post hoc) | C4 letters (post hoc) |
|---|--:|--:|--:|--:|--:|--:|--:|
| MMLU · Qwen-3B NF4 | 871 / 5421 | 364 | 1.45 (0.0001) | 1.42 [1.18, 1.67] | 1.44 [1.20, 1.69] | 1.66 [1.39, 1.95] | 1.29 [1.08, 1.51] |
| MMLU · Qwen-3B FP4 | 1741 / 5421 | 1116 | 1.28 (0.0001) | 1.26 [1.15, 1.38] | 1.23 [1.11, 1.34] | 1.28 [1.16, 1.40] | 1.15 [1.05, 1.25] |
| MMLU · Gemma-1B NF4 | 299 / 881 | 168 | 1.34 (0.0001) | 1.10 [0.84, 1.40] | 1.09 [0.84, 1.39] | 1.40 [1.07, 1.76] | 1.02 [0.82, 1.26] |
| Belebele · Qwen-7B NF4 | 126 / 3828 | 23 | 1.78 (0.0073) | 1.80 [1.02, 2.78] | 1.78 [1.01, 2.77] | 1.93 [1.11, 2.98] | 1.61 [0.90, 2.54] |
| Belebele · Gemma-4B NF4 | 317 / 3169 | 95 | 1.41 (0.0009) | 1.42 [1.06, 1.83] | 1.41 [1.05, 1.81] | 1.80 [1.36, 2.32] | 1.31 [0.97, 1.70] |

![Co-failure ratios](extension/figures/fig2_cofailure.png)

**Number of failing languages per question** (questions FP16-correct in all five), observed (expected under the post-hoc
permutation matched on language, number of eligible languages and margin quintile):

| Configuration | n | 0 | 1 | 2 | 3 | 4 | 5 |
|---|--:|--:|--:|--:|--:|--:|--:|
| MMLU · Qwen-3B NF4 | 547 | 382 (356) | 106 (139) | 37 (40) | 13 (10) | 6 (2) | 3 (0.2) |
| MMLU · Qwen-3B FP4 | 547 | 213 (164) | 160 (194) | 84 (120) | 42 (51) | 32 (15) | 16 (2) |
| MMLU · Gemma-1B NF4 | 56 | 32 (23) | 9 (21) | 7 (9) | 6 (3) | 2 (0.4) | 0 (0.0) |
| Belebele · Qwen-7B NF4 | 600 | 548 (546) | 46 (50) | 5 (4) | 1 (0.2) | 0 (0.0) | 0 (0.0) |
| Belebele · Gemma-4B NF4 | 416 | 341 (333) | 61 (71) | 10 (11) | 1 (1) | 3 (0.1) | 0 (0.0) |

Most failures still hit one language only. In the fixed-order runs the excess sits in a small tail of questions that break in four or five.

![Language-pair heatmap](extension/figures/fig3_pair_heatmap.png)

Heatmap cells show O/E (margin-stratified permutation) over the observed count. Qwen-7B cells hold 0–5 events; do not read them individually.

**Language effects within question** (conditional logit odds ratio against English, Holm p), with answer destinations:

| Configuration | es | ko | vi | zh | Same wrong option / chance | Same FP16 runner-up |
|---|--:|--:|--:|--:|--:|--:|
| MMLU · Qwen-3B NF4 | 0.97 (0.90) | 1.51 (0.35) | 1.45 (0.35) | 1.42 (0.26) | 73% / 42% | 61% |
| MMLU · Qwen-3B FP4 | 1.78 (0.001) | 2.01 (0.001) | 1.99 (<0.001) | 1.09 (0.48) | 60% / 38% | 60% |
| MMLU · Gemma-1B NF4 | 1.37 (1.0) | 1.09 (1.0) | 1.01 (1.0) | 1.29 (1.0) | 70% / 48% | 54% |
| Belebele · Qwen-7B NF4 | 1.41 (1.0) | 2.62 (1.0) | 1.45 (1.0) | 0.90 (1.0) | 65% / 41% | 35% |
| Belebele · Gemma-4B NF4 | 1.14 (1.0) | 1.14 (1.0) | 1.00 (1.0) | 1.02 (1.0) | 66% / 40% | 58% |

Language-specific odds beyond confidence appear only in the exploratory FP4 run.
Common support: per-language margin quantiles overlap widely ([example](extension/belebele/qwen7b/support.csv)); every configuration has a `support.csv`.
Quantization also shifts which letter is chosen, by up to 12 pp ([letter shifts](extension/posthoc_letter_shift.csv)), which is why C4 was added.

### Option-shuffle verification

**This test decides the shared-failure claim, and the claim does not pass it.** Each (question, language) got its own
option order, so a preference for a letter or position cannot align failures across translations. The rule was written
before any shuffled score existed: lower 95% bound of C1 O/E above 1.

| Belebele checkpoint | Failures / eligible | Co-failing pairs | C1 O/E, fixed order | C1 O/E, shuffled | Rule | Agreement Δ shuffled (pp) |
|---|--:|--:|--:|--:|---|--:|
| Qwen-7B | 115 / 3840 | 12 | 1.80 [1.02, 2.78] | 1.20 [0.58, 1.93] | not met | −1.0 [−2.0, +0.0] |
| Gemma-4B | 310 / 3146 | 70 | 1.42 [1.06, 1.83] | 1.22 [0.90, 1.56] | not met | −4.4 [−5.7, −3.1] |

Point estimates remain above 1, so this is not evidence of no shared failure; the study cannot establish it at this size.
Co-failing translations still pick the same wrong *content* more often than chance (59% / 34% for Gemma-4B, 58% / 35% for
Qwen-7B), a descriptive observation on few pairs.

Exploratory observation: Gemma-4B's NF4 agreement loss is −1.8 pp with fixed order and −4.4 pp with shuffled order.
Fixed option order may let a shared position preference inflate cross-language agreement and hide quantization effects.
The two orders were not compared with a prespecified test.

## Confidence forecasting on the independent benchmark

Predictors frozen on Qwen2.5-3B NF4 Global-MMLU, applied unchanged.

| Belebele checkpoint | Events / eligible | Length AUROC | Margin+entropy AUROC | Raw margin rank AUROC | Failures found in top 10% / 20% by margin rank |
|---|--:|--:|--:|--:|--:|
| Qwen-7B | 126 / 3828 | 0.566 | 0.939 | 0.940 | 76% / 91% |
| Gemma-4B | 317 / 3169 | 0.553 | 0.850 | 0.852 | 45% / 68% |

Entropy adds nothing to margin (|AUROC difference| ≤ 0.0002 on Belebele; ≤ 0.002 in the archived ablation,
[A1](parallel_sprint/forecast/A1_contrasts.csv)). A ranking by raw margin needs no training. Discovery figures are
conditional on knowing which FP16 answers were correct, and require FP16 inference first, so they save no computation.
Zero-shot probabilities are miscalibrated under the lower event rate (slope about 1.5 for Qwen-7B); recalibrated and
retrained results are in each `forecast/metrics.csv`.

## E5. Tokenization × quantization pilot (Qwen-7B, 100 questions, en/ko/vi, 300 rows)

Splitting long words leaves the text identical and adds 63 tokens on average.

| Metric | Split − canonical | 95% CI |
|---|--:|--:|
| FP16 accuracy | −3.0 pp | [−6.4, +0.3] |
| NF4 accuracy | −3.0 pp | [−6.2, 0.0] |
| Precision × tokenization interaction (accuracy) | 0.0 pp | [−3.4, +3.4] |
| FP16↔NF4 flip rate | +3.7 pp | [0.0, +7.5] |
| FP16↔NF4 candidate JSD | +0.015 nats | [−0.001, +0.032] |

Inconclusive. The pilot cannot separate segmentation from the added token count.

## Limitations

- Excess co-failure is observational. It can reflect anything shared by translations that the null model omits.
- Conditional nulls use fitted logistic probabilities held fixed in the bootstrap.
- One quantization family (bitsandbytes), four-choice single-token scoring, five languages, no generation tasks.
- Belebele changes dataset and checkpoint together; public passages may be in pretraining data.
- Many secondary intervals are marginal, with no family-wise correction outside the language contrasts.

## Reproduce

```bash
export PYTHONPATH=src
.venv/bin/python scripts/extension_analysis.py mmlu
# GPU (job directory with Belebele data and cached checkpoints): research/extension/run*.slurm
.venv/bin/python scripts/extension_analysis.py belebele research/extension/belebele/raw
for m in qwen7b gemma4b; do d=research/extension/belebele/$m
  PYTHONPATH=src:scripts .venv/bin/python scripts/parallel_external.py $d/scores.csv.gz --output $d/forecast; done
MPLBACKEND=Agg .venv/bin/python scripts/extension_figures.py
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 HF_HUB_OFFLINE=1 MPLBACKEND=Agg .venv/bin/python -m pytest -q
```

Figure source data: [fig1](extension/figures/fig1_consistency.csv), [fig2](extension/figures/fig2_cofailure.csv), [fig3](extension/figures/fig3_pair_heatmap.csv).
macOS Accelerate emits spurious matmul overflow warnings during these runs; outputs are finite.

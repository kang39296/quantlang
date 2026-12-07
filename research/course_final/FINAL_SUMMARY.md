# QuantLang course project — final experimental evidence

**Experimental phase closed.** The final CPU sprint reused the archived original-order scores and existing predictions. It measured a label-free answer-change endpoint, extended offline inspection results to Belebele, and reported both pooled and language-level discrimination. The prior ordering-bias NO-GO decisions stand. [Frozen analysis](PROTOCOL.md)

## What the course paper can conclude

1. **The original length hypothesis remains inconclusive.** On Global-MMLU, the Qwen NF4 adjusted change in four-candidate divergence per doubling of prompt length was +0.0303 nats (95% CI −0.0192 to +0.0798). The context dose estimates lacked a consistent monotone increase. The confidence intervals leave room for consequential length effects. [Original results](../FINAL_RESULTS.md)
2. **Reference confidence predicts harmful flips.** On reference-correct Global-MMLU inputs, replacing length with margin and entropy improved held-out AUROC by 0.216 for Qwen NF4 and 0.105 for Gemma NF4. The gain persisted in both checkpoint transfer directions. The separate entropy ablation showed little incremental value beyond margin. [Ablation and transfer](../parallel_sprint/FINAL_RESULTS.md)
3. **Independent benchmark validation favors a simple ranking.** On 881 aligned Belebele questions across five languages, frozen confidence scores yielded harmful-flip AUROC of 0.939 for Qwen2.5-7B and 0.850 for Gemma-3-4B, versus 0.566 and 0.553 for the trained length comparator. Raw margin yielded 0.940 and 0.852. Gemma used BF16 as its reference. The benchmark and checkpoint changed together, and transferred probabilities showed calibration error. [Independent validation](../FINAL_EXTENSION_RESULTS.md)

## Label-free answer-change prediction

A change is a different semantic choice after quantization. Harmful and beneficial flips change correctness. The third category changes a wrong answer to a different wrong answer. Predictors in this table use reference scores or input length, and any-change labels use the two model predictions. The existing learned score targets harmful flips and serves as a proxy ranking here.

| Dataset and checkpoint | All changes / inputs | Harmful / beneficial / other | Raw-margin AUROC [95% CI] | Raw-margin AUPRC | Length / entropy / learned AUROC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Global-MMLU Qwen 3B NF4 | 2,185 / 9,695 | 871 / 584 / 730 | 0.794 [0.783, 0.804] | 0.476 | 0.532 / 0.794 / 0.765 |
| Global-MMLU Qwen 3B FP4 | 3,872 / 9,695 | 1,741 / 879 / 1,252 | 0.728 [0.717, 0.739] | 0.591 | 0.526 / 0.730 / 0.662 |
| Global-MMLU Gemma 1B NF4 | 982 / 2,500 | 299 / 264 / 419 | 0.665 [0.641, 0.690] | 0.545 | 0.516 / 0.665 / 0.573 |
| Belebele Qwen 7B NF4 | 251 / 4,405 | 126 / 86 / 39 | 0.932 [0.918, 0.944] | 0.409 | 0.569 / 0.933 / 0.931 |
| Belebele Gemma 4B NF4 | 705 / 4,405 | 317 / 157 / 231 | 0.849 [0.833, 0.864] | 0.473 | 0.577 / 0.850 / 0.847 |

At the precision shown, entropy and raw margin gave similar rankings. The learned-minus-margin AUROC difference for answer changes was −0.0010 [−0.0028, +0.0007] for external Qwen and −0.0014 [−0.0029, +0.0001] for external Gemma. The archived Global-MMLU learned scores performed worse than raw margin on this endpoint. These proxy comparisons leave open the performance of a model trained specifically for answer changes. [Discrimination figure](figure_discrimination.pdf) · [Estimates, paired intervals and prevalence](forecast_metrics.csv) · [Transition rate intervals](transitions.csv)

## Practical inspection at a 20% budget

Recall counts harmful flips found. The full-pool ranking does not use correctness to select inputs. Reference-correct screening uses gold in its eligibility rule and has a smaller denominator. Random ordering is a reproducible hash rank. The full-pool and conditional Global-MMLU learned scores were originally trained within their respective archived pools. Both Belebele pools use the same frozen source scores. This is offline inspection and requires prior reference-model inference.

| Checkpoint | Full pool, raw margin | Full pool, random | Full pool, learned | Reference-correct pool, raw margin |
| --- | ---: | ---: | ---: | ---: |
| Global-MMLU Qwen 3B NF4 | 319/871 (36.6%) | 20.8% | 37.4% | 53.4% |
| Global-MMLU Qwen 3B FP4 | 411/1,741 (23.6%) | 19.4% | 26.0% | 36.8% |
| Global-MMLU Gemma 1B NF4 | 68/299 (22.7%) | 19.7% | 22.4% | 31.8% |
| Belebele Qwen 7B NF4 | 106/126 (84.1%) | 21.4% | 84.1% | 91.3% |
| Belebele Gemma 4B NF4 | 140/317 (44.2%) | 17.0% | 44.2% | 68.1% |

Belebele raw-margin full-pool recall intervals were 76.9–90.4% for Qwen and 38.3–50.0% for Gemma. Inspection yield varied substantially by checkpoint. The earlier NF4-only fallback simulation fell short of its cross-checkpoint gate. [Curves for 5%, 10%, 20%, 30% and 50%](figure_screening.pdf) · [Counts, realized budgets, and intervals](screening.csv) · [Earlier fallback evaluation](../parallel_sprint/policy/FINDINGS.md)

## Per-language results and robustness

| Belebele raw-margin any-change AUROC | English | Korean | Vietnamese | Chinese | Spanish | Macro | Pooled |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen 7B NF4 | 0.953 | 0.901 | 0.922 | 0.964 | 0.924 | 0.933 | 0.932 |
| Gemma 4B NF4 | 0.888 | 0.824 | 0.809 | 0.838 | 0.877 | 0.847 | 0.849 |

The source table reports AUROC, AUPRC, prevalence, event counts and intervals for all five languages and all cohorts, including the separate reference-correct harmful endpoint. Macro averages weight languages equally. Pooled metrics rank the merged rows, and macro prevalence averages language prevalences. Bootstrap draws preserve translated question clusters on Global-MMLU and passage clusters on Belebele. Intervals describe the archived predictions and selections. They exclude model refitting uncertainty. [Full language results](forecast_metrics.csv)

The study measures forced-choice answer transitions under weight quantization. The scope includes two benchmarks, five language versions, and a small set of checkpoints and formats. The earlier single-shuffle and balanced-permutation evidence remains checkpoint-dependent. A lower reference margin identifies decision instability, which may harm, improve, or leave correctness unchanged. For the presentation, pair the answer-change discrimination plot with the two inspection-pool curves to show both the utility and its limits. [Ordering review](../ordering/FINAL_REVIEW.md) · [Balanced follow-up archive](../ordering/balanced/RESULTS.md)

## Reproduce

From the repository root in the pinned CPU environment:

```bash
shasum -a 256 -c research/course_final/INPUTS.sha256
mkdir -p .cache/course-mpl
PYTHONPATH=src MPLBACKEND=Agg MPLCONFIGDIR="$PWD/.cache/course-mpl" \
  .venv/bin/python scripts/course_final.py
PYTHONPATH=src .venv/bin/python scripts/sprint_report.py --destination /tmp/quantlang-course-render
cmp research/MANUSCRIPT.md /tmp/quantlang-course-render/MANUSCRIPT.md
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  MPLBACKEND=Agg .venv/bin/python -m pytest -q
```

[Updated manuscript](../MANUSCRIPT.md) · [Presentation outline](../PRESENTATION.md) · [Discrimination figure data](figure_discrimination.csv) · [Inspection figure data](figure_screening.csv)

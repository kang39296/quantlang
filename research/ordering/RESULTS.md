# Does shared option order distort measured NF4 agreement loss?

**This page reports the CPU comparison (E1). The balanced experiment run afterwards supersedes it for attribution: [E2 results](balanced/RESULTS.md).**

The same 881 Belebele questions from 478 passages appear in both orderings and both precision conditions for each checkpoint. The analysis checks all five translations, preserves passage clusters, and remaps displayed predictions and gold labels to original answer identities. Positive loss means the reference score is higher than NF4. Positive interaction means the quantization loss is larger under independent shuffling. The intervals use 10,000 paired passage resamples.

| Checkpoint | Agreement loss, shared (pp) | Agreement loss, shuffled (pp) | Interaction (pp), 95% CI |
| --- | ---: | ---: | ---: |
| Qwen2.5-7B, FP16 reference | 0.82 [−0.23, 1.91] | 0.96 [0.00, 1.93] | +0.15 [−1.09, +1.38] |
| Gemma-3-4B, BF16 reference | 1.84 [0.27, 3.36] | 4.39 [3.10, 5.69] | +2.55 [+0.82, +4.32] |

The Gemma-minus-Qwen interaction was +2.41 pp [0.26, 4.55]. Gemma's point estimate exceeded 0.5, 1 and 2 pp. Its lower bound exceeded 0.5 pp and remained below 1 pp. Qwen's point estimate fell below all three thresholds and its interval included effects of either sign, including a positive 1 pp.

| Outcome | Qwen shared → shuffled loss (pp) | Qwen interaction [95% CI] | Gemma shared → shuffled loss (pp) | Gemma interaction [95% CI] |
| --- | ---: | ---: | ---: | ---: |
| Accuracy | 0.91 → 0.89 | −0.02 [−0.90, +0.82] | 3.63 → 3.25 | −0.39 [−1.63, +0.86] |
| All five correct | 2.16 → 2.27 | +0.11 [−2.42, +2.69] | 4.31 → 6.02 | +1.70 [−1.14, +4.51] |

| Checkpoint | Order | Newly disagreeing / resolved pairs | C→W / W→C prompts | Co-failures / jointly reference-correct pairs | Co-failure O/E [95% CI] |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen | Shared | 435 / 363 | 126 / 86 | 23 / 7,045 | 4.70 [2.92, 6.92] |
| Qwen | Shuffled | 390 / 305 | 115 / 76 | 12 / 7,055 | 2.98 [1.67, 4.61] |
| Gemma | Shared | 958 / 796 | 317 / 157 | 95 / 5,422 | 3.18 [2.55, 3.90] |
| Gemma | Shuffled | 1,037 / 650 | 310 / 167 | 70 / 5,258 | 2.35 [1.79, 2.97] |

The co-failure expectation in this table uses language-pair marginals within jointly correct pairs. It omits item-level confidence and can capture common difficulty. The shifted conditional rates were −0.16 pp [−0.35, +0.03] for Qwen and −0.42 pp [−1.05, +0.22] for Gemma. Under the earlier confidence-adjusted null, the shuffled ratios were 1.20 [0.58, 1.93] and 1.22 [0.90, 1.56], leaving content-linked excess unestablished. Gemma's agreement interaction accompanied a change in opposing disagreement counts with little evidence of an accuracy interaction. [Absolute rates, interactions and intervals](estimates.csv) · [Counts](counts.csv) · [Earlier confidence-adjusted results](../FINAL_EXTENSION_RESULTS.md)

![Agreement loss with clustered confidence intervals](interaction.png)

[Vector figure](interaction.pdf) · [Figure source data](figure_data.csv)

## Reproduce

From the repository root, with the archived raw JSONL files and the pinned CPU environment:

```bash
shasum -a 256 -c research/ordering/PROTOCOL.sha256
shasum -a 256 -c research/ordering/INPUTS.sha256
mkdir -p .cache/ordering-mpl
PYTHONPATH=src MPLBACKEND=Agg MPLCONFIGDIR="$PWD/.cache/ordering-mpl" \
  .venv/bin/python scripts/ordering_analysis.py
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q tests/test_ordering_analysis.py
```

# E2: balanced cyclic permutations

300 Belebele questions (163 passages), five languages, four cyclic orders, reference and NF4: 6,000 prompts per precision
per checkpoint. Intervals: 10,000 passage bootstrap draws. [Protocol](PROTOCOL.md), frozen before any cyclic score.
**Exploratory**: these questions were scored before in other orders, so independent confirmation has not been done.
Order ABCD reproduced the archived fixed-order run exactly (3,000 rows per checkpoint, zero score difference).

![Agreement loss by ordering](interaction.png)

## Primary: precision × ordering

| | Qwen2.5-7B (FP16 ref.) | Gemma-3-4B (BF16 ref.) |
|---|--:|--:|
| Agreement, reference: shared / independent (%) | 86.55 / 85.76 | 74.81 / 70.71 |
| Agreement, NF4: shared / independent (%) | 85.74 / 84.59 | 72.97 / 67.56 |
| NF4 loss, shared order (pp) | 0.81 [−0.13, 1.76] | 1.84 [0.40, 3.26] |
| NF4 loss, independent orders (pp) | 1.16 [0.27, 2.10] | 3.15 [1.91, 4.38] |
| **Interaction (pp)** | **0.36 [0.04, 0.68]** | **1.30 [0.55, 2.08]** |
| Interaction against order ABCD / BCDA / CDAB / DABC alone | 0.20 / 2.36 / −1.10 / −0.04 | 0.91 / 1.91 / 2.15 / 0.25 |
| NF4 loss measured under one shared order: ABCD / BCDA / CDAB / DABC | 0.97 / −1.20 / 2.27 / 1.20 | 2.23 / 1.23 / 1.00 / 2.90 |

Point estimate at least 0.5 pp: Gemma only. At least 1 pp: Gemma only. At least 2 pp: neither.
"Independent" averages all 16 order pairs, including the four matching ones. Against strictly different orders the
interaction is 4/3 as large (0.48 and 1.73 pp), which does not change the decision.

## Correctness and transitions

| | Qwen2.5-7B | Gemma-3-4B |
|---|--:|--:|
| Accuracy reference → NF4 (%) | 89.33 → 88.50 | 74.18 → 71.10 |
| Accuracy loss (pp; identical for both couplings by design) | 0.83 [0.23, 1.48] | 3.08 [2.12, 4.01] |
| All-five-correct loss, shared (pp) | 1.83 [−0.09, 3.79] | 4.50 [2.31, 6.67] |
| All-five-correct loss, independent (pp) | 2.26 [0.38, 4.21] | 4.75 [2.71, 6.85] |
| All-five-correct interaction (pp) | 0.43 [−0.29, 1.18] | 0.25 [−0.71, 1.22] |
| New / resolved disagreement, shared (% of pairs) | 4.06 / 3.25 | 10.53 / 8.69 |
| New / resolved disagreement, independent (% of pairs) | 4.17 / 3.01 | 10.46 / 7.31 |
| Correct-to-wrong prompts of 6,000 | 145 | 410 |

## Why the interaction appears

| | Qwen2.5-7B | Gemma-3-4B |
|---|--:|--:|
| Answer changes between two orders, reference → NF4 (%) | 8.80 → 9.97 | 22.43 → 26.21 |
| Increase under NF4 (pp) | 1.17 [0.37, 2.03] | 3.78 [2.54, 5.02] |
| Shared-order inflation of agreement, reference (pp) | 0.79 [0.41, 1.27] | 4.10 [3.13, 5.20] |
| Shared-order inflation of agreement, NF4 (pp) | 1.15 [0.73, 1.66] | 5.40 [4.18, 6.74] |

Sharing an order inflates cross-language agreement already at reference precision. NF4 raises within-language order
sensitivity and the inflation with it; the interaction is that increase in inflation.

## Co-failure observed / expected (own-confidence null)

| Coupling | Qwen2.5-7B | Gemma-3-4B |
|---|--:|--:|
| Shared | 1.60 [0.89, 2.52] (21 observed) | 1.36 [1.10, 1.64] (125) |
| Independent | 1.35 [0.75, 2.10] (16) | 1.28 [1.02, 1.57] (96) |

Counts are summed over the four orders. Gemma's independent-order ratio stays above 1 here, unlike the single-shuffle
run (1.22 [0.90, 1.56]). Qwen does not. The shared-failure claim remains unestablished across checkpoints.

## Reproduce

```bash
shasum -a 256 -c research/ordering/balanced/PROTOCOL.sha256
# GPU: research/ordering/balanced/run-qwen.slurm, run-gemma.slurm (scripts/ext_gpu_worker.py --cyclic)
PYTHONPATH=src MPLBACKEND=Agg .venv/bin/python scripts/balanced_order_analysis.py
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q tests/test_balanced_order.py
```

Numbers: [estimates.csv](estimates.csv) (figure source: the `loss_agree_*` and `interaction` rows) · [checks.csv](checks.csv).
GPU time: 18.0 and 12.3 minutes (30.3 of the 45 allowed). No model downloads.

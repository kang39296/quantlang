# Screening and precision routing on aligned multilingual questions

The 20% primary comparison passed the gold-blind screening criterion on Qwen NF4 only. FP16 confidence concentrated correct-to-wrong failures most strongly when the evaluator already knew which FP16 answers were correct. The all-item setting exposed a substantially smaller gain in Gemma. The learned policy and the language allocation policies missed their prespecified routing gates.

## Offline screening

| Cohort | Format | Selected | C→W discovered/available | Learned recall | Precision | Lift | Worst-language recall | Margin recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| All questions | Qwen NF4 | 1,939 | 326/871 | 37.4% | 16.8% | 1.87 | 32.0% | 36.6% |
| All questions | Qwen FP4 | 1,939 | 452/1,741 | 26.0% | 23.3% | 1.30 | 18.8% | 23.6% |
| All questions | Gemma NF4 | 500 | 67/299 | 22.4% | 13.4% | 1.12 | 12.5% | 22.7% |
| FP16 correct | Qwen NF4 | 1,083 | 452/871 | 51.9% | 41.7% | 2.60 | 42.2% | 53.4% |
| FP16 correct | Qwen FP4 | 1,083 | 638/1,741 | 36.6% | 58.9% | 1.83 | 28.4% | 36.8% |
| FP16 correct | Gemma NF4 | 175 | 94/299 | 31.4% | 53.7% | 1.58 | 21.2% | 31.8% |

In all-item screening, the learned-minus-random recall differences were +16.6 pp [12.0, 21.3] for Qwen NF4, +6.6 [3.3, 9.6] for Qwen FP4 and +2.7 [−4.6, 10.2] for Gemma NF4. Learned-minus-margin differences were +0.8 [−3.3, 5.1], +2.4 [−0.9, 5.8] and −0.3 [−7.3, 7.2] pp. Simple margin ranking retained much of the observed screening utility without fitting a model. At the primary budget, a uniform random audit has expected recall near 20% and precision near the cohort prevalence (8.98%, 17.96% and 11.96% for all questions respectively). Failure counts in the tables use the realized deterministic random draw. Fold-specific integer quotas explain small differences from a whole-cohort 20% selection.

The all-question evaluator scores FP16 on every question, ranks each held-out fold without gold labels, and learns from prior labeled pairs. This can prioritize offline paired evaluation or manual investigation when FP16 outputs already exist. The baseline-correct cohort additionally needs gold labels to determine eligibility.

## NF4-first precision fallback

| Model | Ranker | Rescued | Harmed | Hybrid accuracy | Net gain (pp) [95% CI] | Worst-language accuracy | Max−min disparity (pp) |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen | Random | 181 | 110 | 53.69% | +0.73 [0.37, 1.10] | 46.47% | 15.47 |
| Qwen | NF4 margin | 407 | 244 | 54.64% | +1.68 [1.05, 2.30] | 47.40% | 15.16 |
| Qwen | Global learned | 381 | 250 | 54.31% | +1.35 [0.72, 1.95] | 46.31% | 15.83 |
| Qwen | Language-aware learned | 363 | 248 | 54.14% | +1.19 [0.60, 1.78] | 46.36% | 15.58 |
| Qwen | Per-language quota | 377 | 256 | 54.20% | +1.25 [0.64, 1.86] | 46.16% | 16.04 |
| Gemma | Random | 59 | 51 | 34.16% | +0.32 [−0.60, 1.28] | 31.60% | 5.60 |
| Gemma | NF4 margin | 91 | 65 | 34.88% | +1.04 [−0.12, 2.20] | 33.00% | 3.60 |
| Gemma | Global learned | 63 | 81 | 33.12% | −0.72 [−1.88, 0.40] | 29.80% | 5.20 |
| Gemma | Language-aware learned | 64 | 73 | 33.48% | −0.36 [−1.36, 0.68] | 30.00% | 6.00 |
| Gemma | Per-language quota | 59 | 77 | 33.12% | −0.72 [−1.84, 0.40] | 30.00% | 5.20 |

Every ranker here uses the same fallback capacity within each fold. Qwen NF4 and FP16 accuracies were 52.96% and 55.92%. NF4 margin routing recovered 56.8% [43.1, 72.4] of the overall gap. For Gemma, the baselines were 33.84% and 35.24%, and the recovery estimate was 74.3%. Gemma’s bootstrap gap crosses zero, making a ratio interval unreliable. An oracle with access to the true gain achieved 61.94% and 45.80% by prioritizing rescues and avoiding harmful reversals. That oracle can exceed always-FP16 accuracy.

The language-aware learned score changed worst-language accuracy against the global learned score by +0.05 pp [−0.67, 0.67] for Qwen and +0.20 [−1.40, 1.60] for Gemma. Its overall differences were −0.17 and +0.36 pp. Equal per-language quotas produced overall differences of −0.10 and 0.00 pp against the global learned score. The results provide little support for promoting a language-aware learned router. No feasible policy met the two-checkpoint runtime-pilot gate. These are accuracy simulations with batch capacity and precomputed paired predictions; model residency, switching overhead and latency require separate serving measurements.

## Artifacts and verification

The complete tables cover all budgets, policies, languages and both audit populations. Pointwise intervals use 2,000 paired question-ID draws with out-of-fold ranks and selections fixed. Learned policies share the baseline question-fold manifest. [Complete estimates](policy_results.csv) · [Paired contrasts](policy_contrasts.csv) · [Held-out scores](heldout_scores.parquet) · [Screening curves](audit_all.pdf) · [Fallback curves](routing.pdf) · [Protocol](PROTOCOL.md) · [Compute, hashes and provenance](run.json)

From the repository root run:

```bash
env PYTHONPATH=src VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg .venv/bin/python scripts/parallel_policy.py
env PYTHONPATH=src PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q tests/test_parallel_policy.py
```

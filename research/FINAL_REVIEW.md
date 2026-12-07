# QuantLang final research review

**Decision: GO for one independent confirmation of the FP16-confidence forecast.** The observed gain met the frozen magnitude and uncertainty criteria within both NF4 checkpoints and in both transfer directions. A stronger causal claim about token count or a universal language effect remains unsupported. The exploratory analysis plan was frozen before examining the new outcomes. [Plan](SPRINT_PLAN.md) · [Manuscript](MANUSCRIPT.md) · [Full results](FINAL_RESULTS.md)

## Original question and verified evidence

The original question was whether longer inputs increase quantization sensitivity and help explain language-dependent degradation. All six archived JSD estimates and 95% intervals reappeared from the measured scores. All intervals include zero. Qwen's NF4 adjusted per-doubling association was +0.0303 nats [−0.0192, 0.0798]. Its longest context contrast was +0.0132 [−0.0018, 0.0286]. The FP4 and Gemma adjusted slopes were +0.0521 [−0.0114, 0.1155] and +0.0192 [−0.1038, 0.1423]. Gemma's longest-context contrast was +0.0007 [−0.0380, 0.0375]. The revised human-reviewed rewriting contrast was +0.0124 [−0.0069, 0.0323]. Shared IDs, checkpoint and reference reuse, and related interventions make the positive point estimates dependent.

The contrast for the revised 194-ID rewriting study now stands outside the frozen Qwen NF4 family. The original unexecuted paraphrase slot retains p=1 as a multiplicity input. Qwen NF4 slope and context Holm p-values are 0.461 and 0.265 under this policy, versus 0.429 and 0.265 in the historical mixed table. The revised rewriting raw p-value is 0.214. All 776 final variants met their question-token targets and all 388 question/language rows achieved strict serialized ordering. The offline audit matched approved questions and options against the measured prompt text and verified stored prompt and token hashes. Six bilingual IDs were excluded by the review protocol. [Precision table](sprint_outputs/tables/precision.csv) · [Rewriting audit](sprint_outputs/paraphrase_audit.json)

### Fragility and numerical changes

- **Fragility.** Qwen NF4 flip rates were 50.0–63.0% below a 0.5-logit FP16 gap and 3.9–12.5% at gaps of at least 8. English and Korean median Qwen gaps were 9.75 and 6.91. For Gemma the English and Korean medians were 6.36 and 5.52, and flips still occurred on 19.8–31.6% of items in the ≥8 bin. Shared bins reduce a source of compositional differences. Gemma's low-gap cells have about 20–30 original IDs per language, with fewer among FP16-correct items. [Margin distributions](sprint_outputs/tables/baseline.csv) · [Flip strata](sprint_outputs/tables/margin_strata.csv)
- **Magnitude.** On same-question same-bin support, Qwen NF4 Korean and Vietnamese RMS exceeded English by +0.534 [0.411, 0.669] and +0.468 [0.357, 0.583]. Both Holm p-values were 0.002. Gemma's Korean contrast was +0.047 [−0.260, 0.336], and Vietnamese +0.361 [0.032, 0.682] had Holm p=0.102. Spanish met the RMS threshold on Gemma (+0.509 [0.213, 0.798]) and fell below it on Qwen (+0.110 [0.021, 0.200]). The matched 500-ID Qwen analysis retains positive Korean and Vietnamese contrasts, as does FP4. The differences are checkpoint-dependent. [Within-ID contrasts](sprint_outputs/tables/language_contrasts.csv)
- **Direction and recovery.** Qwen NF4 same-bin Korean and Vietnamese C→W excesses were +5.88 pp [2.75, 8.82] and +4.44 pp [2.05, 6.83] for jointly baseline-correct translations. Gemma had only 46 and 62 eligible IDs for those comparisons. Its intervals included zero and point estimates pointed in the other direction. Normalized fixed-pair gold projections lacked a consistent language effect across checkpoints. The strongest quantized distractor can differ from the FP16 distractor, so the observed gold margin is more than a fixed-pair comparison. C→W and W→C both contribute to accuracy penalty. Qwen NF4 penalties were 2.06–3.87 pp and all four overall non-English-minus-English contrasts included zero. Qwen FP4 penalties were 7.94–10.31 pp. Candidate drift, distribution divergence and accuracy require distinct interpretations. [Sensitivity and transitions](sprint_outputs/tables/sensitivity.csv) · [Accuracy and perturbation figure](sprint_outputs/figures/fig3-perturbation-accuracy.pdf)

### Forecasting and transfer

The table shows improvements when FP16 top-two margin and entropy (M2) replace log input length (M1) as additions to language and subject. Positive log-loss reduction favors M2. All four required NF4 comparisons exceed the planned +0.02 AUROC and +0.005 log-loss gains and have paired intervals excluding zero.

| Evaluation | FP16-correct rows | C→W | AUROC increase [95% CI] | Log-loss reduction [95% CI] |
| --- | ---: | ---: | ---: | ---: |
| Qwen NF4 | 5,421 | 871 (16.1%) | 0.216 [0.194, 0.241] | 0.084 [0.072, 0.098] |
| Gemma NF4 | 881 | 299 (33.9%) | 0.105 [0.069, 0.146] | 0.042 [0.021, 0.063] |
| Qwen NF4 → Gemma NF4 | 881 | 299 (33.9%) | 0.131 [0.081, 0.180] | 0.091 [0.048, 0.133] |
| Gemma NF4 → Qwen NF4 | 5,421 | 871 (16.1%) | 0.244 [0.222, 0.265] | 0.133 [0.122, 0.144] |
| Qwen FP4 | 5,421 | 1,741 (32.1%) | 0.141 [0.123, 0.158] | 0.068 [0.056, 0.079] |

M2 also improved on language and subject alone. For Qwen NF4, held-out AUROC/AUPRC rose from 0.601/0.214 with length to 0.817/0.419 with FP16 confidence. For Gemma NF4 they rose from 0.536/0.392 to 0.641/0.482. Adding length to M2 changed AUROC by −0.0019 to +0.0028 across all settings. Transfer loss remained above the corresponding within-checkpoint M2 loss. The classification target is conditional on a gold-verified FP16 answer and features require an FP16 scoring pass. Intervals hold predictions and folds fixed. [All metrics and paired contrasts](FINAL_RESULTS.md#table-5a-grouped-held-out-forecasting)

### Realized doses and precision

- Qwen actual mean additions were 29.1, 65.9 and 125.2 tokens. The ΔJSD estimates were +0.0174, +0.0169 and +0.0132 nats. The adjacent-dose intervals included zero. For Gemma, actual additions averaged 27.8, 60.6 and 114.8 and the ΔJSD estimates were +0.0141, −0.0003 and +0.0007 nats. The dose estimates do not support a monotonic rise in perturbation. Accuracy-penalty changes across all pooled doses included zero. At the longest Qwen dose, the English JSD contrast was +0.0304 and Korean −0.0050. Templates and language composition matter, with subgroup intervals too wide for a stable ranking. [Dose contrasts](sprint_outputs/tables/context_contrasts.csv) · [Actual-token slopes](sprint_outputs/tables/context_trends.csv)
- None of the six 90% intervals fit within ±0.020 nats. At ±0.050, both longest-context contrasts and the revised rewriting contrast fit. Only the Qwen NF4 slope fit within ±0.100 among the three slopes. No practical equivalence margin was adopted. At the 0.010-nat 95% half-width target the approximate total ID requirements are 47,575 (Qwen NF4 slope), 78,153 (Qwen FP4 slope), 75,667 (Gemma NF4 slope), 694 (Qwen context), 1,426 (Gemma context), and 749 (rewriting) under observed design and variance. These projections depend on answer and length variation on any larger sample. [Bound grid](sprint_outputs/tables/equivalence.csv) · [Sample-size scenarios](sprint_outputs/tables/projected_ids.csv)
- Symmetric duplicate-option exclusion preserved the main JSD slope pattern. A positive secondary centered-drift slope was visible for Qwen FP4 (+0.724 [0.213, 1.236] RMS units per doubling). The paired JSD slope difference between FP4 and NF4 was +0.0217 [−0.0449, 0.0887]. Across matched 500 IDs the Gemma–Qwen NF4 slope difference was −0.0244 [−0.1603, 0.1114]. The matched 100-ID context difference was −0.0352 [−0.0799, 0.0085]. [Slope robustness](sprint_outputs/tables/length_robustness.csv) · [Paired slope differences](sprint_outputs/tables/paired_length_slopes.csv) · [Matched context](sprint_outputs/tables/paired_context.csv)

## Scientific contribution and remaining gaps

The strongest result is the size and reproducibility of held-out confidence gains relative to length and language/subject baselines within the observed setting. The fact that small margins can permit flips follows from argmax geometry. The empirical contribution is the size of incremental forecasting gains, their behavior under question-grouped transfer, and the mismatch between accuracy loss and candidate drift. Published work already examines multilingual quantization differences, token-length disparities, and quantized context evaluation. Priority for this particular forecast and methodology remains unverified beyond the focused source review. [Multilingual quantization](https://aclanthology.org/2024.findings-emnlp.935/) · [Tokenization disparity](https://arxiv.org/abs/2305.15425) · [Long-context quantization](https://aclanthology.org/2025.emnlp-main.479/)

The data cannot identify a causal token-count effect. The prompts manipulate wording or context as well as length, and the models differ in architecture, size, training and language coverage. The support restriction trades away many IDs and leaves residual variation within margin bins. The conditions share one translated benchmark and four answer logits, with no measurements of unconstrained generation or internal mechanisms. Transfer within this benchmark gives limited external evidence. Baseline-correct filtering requires labels, and predicting operational risk without labels would require a different target and validation design.

### Prespecified gates

| Gate | Decision |
| --- | --- |
| Cross-checkpoint RMS language difference | Failed. No language reached the common magnitude, support and corrected p-value criteria in both NF4 checkpoints. |
| FP16 confidence over length | **Passed.** Both within-checkpoint and both directed transfer comparisons reached both predictive thresholds. |
| Length added to FP16 confidence | Failed. One transfer log-loss gain passed the loss component only. |
| Negative-result contribution | Failed. There is no justified equivalence bound and the original intervals allow material effects. |
| Reproducible language × fragility interaction | Failed. The Gemma jointly correct support was too sparse and directions were inconsistent. |

### Next experiment

Preregister one external validation on a second multilingual multiple-choice benchmark and an unseen checkpoint. Freeze the translated question IDs, FP16/NF4 protocol, two predictive thresholds and question-level assessment before scoring. Use the existing NF4 fits as source forecasts and reserve disjoint question IDs for any target recalibration and for final evaluation. Compare the length baseline, FP16 margin alone, and margin plus entropy to determine whether the transfer requires more than a monotonic gap score. Report paired AUROC and log-loss improvements, reliability by language, prevalence, and calibration drift. This confirmation directly targets the finding that passed the sprint gate.

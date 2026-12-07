# QuantLang presentation outline

## 1. Question and result

Does input length explain multilingual quantization sensitivity? Introduce the two checkpoints and the main outcome. FP16 confidence forecasted failures on held-out questions. The causal role of input length remains open.

## 2. Motivation

Low-bit weights change model scores, potentially affecting languages differently. Tokenizers can require different token counts for translations. Use one example of a close decision and a wide-margin decision to connect score movement to error risk.

## 3. Original hypothesis and alternative

Present the original proposed chain from length to distribution divergence to accuracy penalty. Contrast it with the baseline-gap and directional-perturbation framework. [Figure 1](sprint_outputs/figures/fig1-framework.pdf)

## 4. Experimental setup

Show the paired five-language Global-MMLU study, Qwen 1,939 IDs, Gemma 500 overlapping IDs, NF4 and Qwen FP4. Explain four-candidate scoring and the question as the unit of resampling.

## 5. Original multilingual outcomes

Compare Qwen NF4 accuracy penalties of 2.06–3.87 pp with FP4 penalties of 7.94–10.31 pp. Show differing JSD across languages and the uncertainty on accuracy contrasts against English. [Table 1](FINAL_RESULTS.md#table-1-multilingual-weight-quantization-sensitivity)

## 6. The original length hypothesis remains inconclusive

Show the six verified intervals, emphasizing the Qwen NF4 slope of +0.0303 [−0.0192, 0.0798] nats per doubling. Explain dependence among estimates, the frozen testing family and the exploratory revised rewrite. [Precision table](FINAL_RESULTS.md#table-7a-original-length-evidence-and-practical-bound-sensitivity)

## 7. Baseline fragility

Show shared margin bins and report Qwen NF4 flips at gaps below 0.5 and at least 8. Explain why the expected gap relationship needs a stronger empirical test. [Figure 2](sprint_outputs/figures/fig2-margin-flips.pdf)

## 8. Perturbation magnitude and direction

Compare Qwen Korean and Vietnamese same-bin RMS differences with the Gemma estimates. Explain C→W, W→C and changes in the strongest challenger. Show why larger mean drift does not guarantee a larger accuracy penalty. [Figure 3](sprint_outputs/figures/fig3-perturbation-accuracy.pdf)

## 9. Forecasting design and leakage prevention

Diagram the five folds by question ID. List M0–M3 and keep all translations in one fold. Explain source-to-target transfer exclusion, baseline-correct conditioning, and the four evaluation metrics.

## 10. Confidence versus length

Show AUROC gains of +0.216 for Qwen NF4, +0.105 for Gemma NF4, and +0.131/+0.244 across directions. Discuss log-loss gains, limited absolute calibration, and the small effects from adding length. [Figure 4](sprint_outputs/figures/fig4-forecasting.pdf)

## 11. Context-extension doses and rewriting

Plot actual token additions and changes in JSD and accuracy penalty. Explain the lack of a monotonic JSD increase and show the final human-reviewed 194-ID rewrite result. [Figure 5](sprint_outputs/figures/fig5-context-doses.pdf)

## 12. Precision and scope

Show the ±0.020-nat scenario and approximate ID requirements for tighter intervals. Discuss four-candidate scores, two checkpoints, one benchmark, sparse overlap, group-conditional intervals, and FP16 scoring and label requirements.

## 13. Research decision

Recommend GO for an independent validation of FP16-confidence forecasting on another multilingual benchmark and unseen checkpoint. Retain the causal length question as inconclusive. Distinguish the measured prediction gain from the familiar decision-boundary relationship. [Final review](FINAL_REVIEW.md)

## Course-project closeout

Use the final comparison to show that reference margin forecasts answer changes without gold. Explain why an answer change can improve correctness, harm it, or move between two wrong options. Show the independent Belebele results, then contrast full-pool inspection recall at 20% for Qwen (84.1%) and Gemma (44.2%). Use the separate gold-filtered curves to illustrate how eligibility changes the audit task. Close with the inconclusive length hypothesis, checkpoint variation, and the need for a reference inference pass. [Evidence summary](course_final/FINAL_SUMMARY.md) · [Screening figure](course_final/figure_screening.pdf)

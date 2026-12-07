# Extension review and recommendation (2026-12-08)

## Decision: narrative D, confidence forecasting with independent validation

| Narrative | Verdict | Reason |
|---|---|---|
| A. Quantization-induced cross-lingual inconsistency | Too weak for a headline | NF4 agreement change is small (−0.8 to −2.4 pp; none in Gemma-1B), the primary independent criterion failed, and it largely accompanies accuracy loss. FP4's −11 pp comes with −9 pp accuracy, one checkpoint. |
| B. Language-specific failures beyond confidence | Not supported | Within-question language odds are significant only in the exploratory FP4 run. |
| B′. Shared failures beyond confidence | Not established | Passed H2 on both Belebele checkpoints, then failed the option-shuffle test on both. |
| C. Tokenization × quantization | Inconclusive | Interaction 0.0 pp [−3.4, +3.4] on 100 questions. |
| **D. Confidence-based forecasting** | **Supported** | Frozen predictors transfer to a new benchmark and two new checkpoints: AUROC 0.94 and 0.85 against 0.56 and 0.55 for length. |

## Novelty, stated plainly

- **D is a validation result, with limited novelty.** Margins predicting quantization flips is established
  ([Dutta et al., 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/e0e956681b04ac126679e8c7dd706b2e-Abstract-Conference.html);
  [Wu et al., preprint](https://arxiv.org/abs/2608.06564v5)), and [Hua et al. at COLM 2026](https://proceedings.colm.cc/paper_files/paper/2026/hash/1bd8a2967508c5cf068ac204151b6ecd-Abstract-Conference.html) link response flips to normalized choice entropy on social-bias tasks. What this project adds is a
  multilingual, cross-benchmark transfer measurement with frozen predictors, and the finding that raw margin suffices.
- **The option-order result is the most distinctive item.** Two targeted searches found no study of cross-lingual answer
  agreement or co-failure under quantization. That is weak evidence of a gap, not proof of priority. The result is a
  caution: aligned option order produced an apparent shared-failure effect that did not survive randomization.
  It rests on two checkpoints, one benchmark and few events.
- [Marchisio et al., 2024](https://aclanthology.org/2024.findings-emnlp.935/) already covers uneven degradation across languages.

## Venue assessment

I do not think the current evidence supports a rank-A main-conference submission. A short paper, workshop paper, or a
carefully scoped rank-B submission is realistic, framed as: *what survives independent testing when forecasting
multilingual quantization failures*. The negative results (length, entropy, shared failures) belong in the paper.

## Likely reviewer objections

1. Margin predicting flips is expected. Answer: transfer, calibration and screening yield are measured; no discovery claim.
2. Screening needs FP16 inference, so what does it save? Nothing at serving time; it only prioritizes offline auditing.
3. Dataset and checkpoint shift are confounded. True; the original checkpoints were not on the GPU server.
4. Four-choice single-token scoring only, one quantizer family.
5. The shuffle test is underpowered (12 and 70 pairs). True; it blocks the claim without refuting it.

## Paired ordering follow-up

A CPU comparison gave +0.15 pp (Qwen) and +2.55 pp (Gemma). A balanced four-order experiment then gave 0.36 pp [0.04, 0.68] and 1.30 pp [0.55, 2.08], below the pre-set bar of 1 pp in both checkpoints. The ordering direction is closed (NO-GO). The venue recommendation remains a short, workshop, or tightly scoped rank-B paper focused on independent confidence validation. [Ordering review](ordering/FINAL_REVIEW.md)

## Process notes

- E4 used 881 questions rather than the suggested 200–300, fixed in the protocol before inference.
- Qwen2.5-7B had earlier served as this project's paraphrase-drafting model; it had not been evaluated on this task.
- Gemma-3-4B failed in FP16 and was run with a bfloat16 reference.
- The option-shuffle test and nulls labelled post hoc were not in the original plan ([DEVIATIONS.md](extension/DEVIATIONS.md)).
- GPU allocation: four jobs, 48 minutes in total (0.8 GPU-hour). No downloads. Peak allocated memory 15.3 GB.
- Tests: 186 passed.

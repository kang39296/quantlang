# Forecasting multilingual quantization failures from reference answer confidence

*QuantLang research draft · 7 December 2026*

## Abstract

We reanalyzed paired, four-choice Global-MMLU scores to compare input length with FP16 decision confidence as predictors of degradation after 4-bit weight quantization. The data cover five languages, 1,939 original question IDs for Qwen2.5-3B-Instruct and 500 for Gemma-3-1B-IT, with FP4 as an additional Qwen comparison. Recomputed frozen length–divergence associations and original-versus-longest context contrasts remain imprecise. In exploratory question-grouped evaluation, replacing log input length with FP16 margin and entropy improved correct-to-wrong prediction AUROC by 0.216 for Qwen NF4 and 0.105 for Gemma NF4, and reduced log loss by 0.084 and 0.042. Improvements persisted in both checkpoint transfer directions when each test question was excluded from training. Adding length to confidence failed the joint predictive improvement criterion. Paired comparisons revealed checkpoint-dependent language differences in candidate-logit drift, including after shared-margin restriction. In a subsequent test with criteria fixed in advance, the confidence forecast transferred to Belebele and two further checkpoints, where raw margin ranking sufficed; apparent cross-lingual co-failure was not established once option order was randomized per language. The causal role of token count remains unresolved.

## Introduction

Quantization can change answer scores without changing which candidate ranks first. Smaller score changes can alter a close call. Conversely, perturbations with similar magnitudes can have different effects depending on which candidate scores they raise or lower. Consequently, the probability distribution over the candidates, the accuracy penalty, and the probability that a baseline-correct decision fails quantify different aspects of sensitivity.

QuantLang initially asked whether language-dependent differences in serialized input length could explain quantization sensitivity. Translations vary in token count and may also vary in difficulty for the checkpoint. We reanalyze existing experiments with two complementary goals. We reassess the precision of the original evidence. We also test whether answer confidence measured before quantization forecasts failures on held-out questions more accurately than input length does. Figure 1 summarizes the two accounts. [Framework figure](sprint_outputs/figures/fig1-framework.pdf)

## Related work

Marchisio et al. studied multilingual quantization with automatic and human evaluation and found variability across languages and tasks. Petrov et al. documented cross-language differences in tokenized lengths. Those studies motivate comparing tokenization and performance on aligned multilingual inputs. [Marchisio et al., 2024](https://aclanthology.org/2024.findings-emnlp.935/) · [Petrov et al., 2023](https://arxiv.org/abs/2305.15425)

Dettmers et al. introduced NormalFloat4 in QLoRA. QuantLang uses NF4 for weight storage during inference. Singh et al. provide Global-MMLU and document translation and culture-related limitations of multilingual benchmarks. Mekala et al. analyze quantized models on long-context tasks. The interventions here extend short multiple-choice prompts by tens to roughly a hundred tokens. [Dettmers et al., 2023](https://arxiv.org/abs/2305.14314) · [Singh et al., 2025](https://aclanthology.org/2025.acl-long.919/) · [Mekala et al., 2025](https://aclanthology.org/2025.emnlp-main.479/)

The cited work establishes the motivation and scope. Priority claims about multilingual forecasting from FP16 confidence require a broader literature review.


Prior paired studies link low decision confidence to quantization-induced response changes, including normalized choice entropy on social-bias tasks. Answer position sensitivity in multiple-choice evaluation and permutation averaging under simulated weight quantization are also established subjects. The contribution evaluated here is transfer of the failure ranking, including comparison against the raw gap, with an answer-ordering robustness check. [Hua et al., 2026](https://proceedings.colm.cc/paper_files/paper/2026/hash/1bd8a2967508c5cf068ac204151b6ecd-Abstract-Conference.html) · [Pezeshkpour and Hruschka, 2024](https://aclanthology.org/2024.findings-naacl.130/) · [Khan et al., 2026 preprint](https://arxiv.org/abs/2611.14413v1)

## Contributions

1. An independent test of reference-precision decision confidence as a forecast of quantization failures: predictors frozen on Global-MMLU transfer to Belebele and two further checkpoints (AUROC 0.94 and 0.85, against about 0.56 for input length).
2. A simplification: a ranking by the raw top-two margin matches the learned margin-and-entropy predictor, so neither training nor entropy is needed for ranking.
3. A measurement caution for cross-lingual quantization studies: with aligned option order, translations appear to fail together beyond what their confidence predicts, but this excess is not established once option order is randomized per language.

## Research questions

1. Does input length retain an association with four-candidate distribution divergence after adjusting for question identity, language and FP16 margin? How does the divergence respond to realized context doses?
2. How do baseline confidence and paired perturbation magnitude and direction differ by language, including on same-question, shared-margin support?
3. Do FP16 top-two margin and entropy improve correct-to-wrong prediction over language, subject and input length on held-out IDs? Do the improvements transfer between the observed checkpoints?
4. Does the frozen confidence forecast transfer to an independent multilingual benchmark and further checkpoints?
5. Does quantization reduce cross-lingual answer agreement, or break the same questions across languages beyond what baseline confidence predicts?

## Methodology

### Archived evaluation and preprocessing

We use English, Korean, Vietnamese, Chinese and Spanish from the aligned culturally agnostic Global-MMLU test subset. The project preserved paired IDs and option order, with a 100-ID feasibility pilot separate from the original-input analysis. The 1,939-ID Qwen sample and 500-ID Gemma sample were frozen in the original project. The Gemma sample is a subset of the Qwen IDs. The reference is the unquantized checkpoint loaded in FP16. Quantized weights use bitsandbytes NF4 or FP4 with FP16 compute and double quantization disabled. The checked-in bundles retain four final-position candidate logits per prompt. Exact prompt and token identities match the FP16 and quantized scores. All sprint results were computed from the archives. [Frozen configuration](../configs/main.frozen.json) · [Artifact provenance](sprint_outputs/provenance.json)

Let z and q be the FP16 and quantized A–D logits. We normalize each four-vector using softmax. JSD is the Jensen–Shannon divergence between these conditional distributions in natural-log units. Signed gold log-loss penalty is log p_FP16(gold) minus log p_quantized(gold). Accuracy penalty is FP16 accuracy minus quantized accuracy, in percentage points. It equals the unconditional correct-to-wrong rate minus the unconditional wrong-to-correct rate, with the same scaling.

### Baseline decisions and perturbations

FP16 confidence is measured by top-two gap, gold gap against the strongest incorrect candidate, entropy and maximum candidate probability. Flip and correct-to-wrong rates are estimated in common top-two bins with edges 0, 0.5, 1, 2, 4, 8 and infinity. Language differences pair the same question with English and restrict to a shared gap bin as a support sensitivity. The paired conditional failure contrast additionally requires both FP16 predictions to be correct.

We center q − z by subtracting its candidate mean and compute RMS, L2 and L∞. Signed changes compare the gold score to its baseline strongest distractor and to its strongest quantized distractor. We also measure the score change between the baseline winner and runner-up. The signed projection along the gold-versus-baseline-distractor direction divides the fixed-pair logit change by √2 times the centered L2 norm. The margin against the strongest quantized distractor accounts for challenger switches. A flip occurs if a challenger overtakes the FP16 winner after its relative score change, subject to the recorded tie-breaking rule. The measures describe the A–D candidate scores at one position.

### Forecasting

The target is a quantized mistake among FP16-correct items. M0 uses language and subject. M1 adds log input length. M2 adds FP16 top-two gap and four-candidate entropy to M0. M3 adds length to M2. A fixed L2 regularized logistic model (C=1) uses fold-local one-hot encoding and standardization. One set of five folds assigns unique IDs before baseline-correct filtering. All translations for an ID are assigned together. NF4 transfer fits on the source checkpoint after withholding all IDs in the corresponding target fold. No quantized features enter the predictor. AUROC, average precision, Brier score and log loss are pooled over out-of-fold predictions. Conditional paired intervals resample the question IDs while holding the fitted predictions fixed.

### Length and interventions

The original FE-D JSD slope adjusts for question and language fixed effects and the signed FP16 gold gap. We reproduce the question-clustered t interval and express the coefficient per doubling. Neutral context extension uses three template families in English, Korean and Vietnamese at nominal +32, +64 and +128 doses. We pair each condition to its original and calculate actual added tokens. Intervals resample ID-level averages, preserving the languages and templates within each ID. The revised rewriting analysis holds options and gold labels fixed across variants and compares long and short wording on 194 bilingual IDs. Recorded human review, hard question-token targets and strict serialized ordering apply to the final version. Its design amendment followed earlier outcomes, so it is exploratory.

We retain the frozen Qwen NF4 multiplicity adjustment for two executed JSD tests and one unexecuted original paraphrase slot, with p=1 used solely in the adjustment. FP4 and Gemma are separate validation families. The post-hoc sprint analyses follow a plan frozen before running the new analyses. The main exploratory language decision controls the four language contrasts per checkpoint. Other exploratory intervals are pointwise unless stated. [Analysis plan](SPRINT_PLAN.md)

## Results

### Original length evidence

The verified estimates and intervals reproduce the six archived JSD summaries. All six 95% intervals include zero. The positive estimates share data, designs or checkpoints. The context effect and per-doubling regression effects use different intervention and association scales.

| Comparison   | Contrast                     | IDs   | JSD (nats) and 95% CI    | Raw p   | Frozen-family Holm p   | 90% CI            | Smallest tested containing bound   |
|:-------------|:-----------------------------|:------|:-------------------------|:--------|:-----------------------|:------------------|:-----------------------------------|
| Qwen NF4     | Adjusted length per doubling | 1939  | 0.0303 [-0.0192, 0.0798] | 0.230   | 0.461                  | [-0.0113, 0.0719] | ±0.100                             |
| Qwen FP4     | Adjusted length per doubling | 1939  | 0.0521 [-0.0114, 0.1155] | 0.108   | 0.108                  | [-0.0012, 0.1053] | None tested                        |
| Gemma NF4    | Adjusted length per doubling | 500   | 0.0192 [-0.1038, 0.1423] | 0.759   | 1.000                  | [-0.0839, 0.1224] | None tested                        |
| Qwen NF4     | Context +128 vs. original    | 300   | 0.0132 [-0.0018, 0.0286] | 0.088   | 0.265                  | [0.0007, 0.0259]  | ±0.050                             |
| Gemma NF4    | Context +128 vs. original    | 100   | 0.0007 [-0.0380, 0.0375] | 0.967   | 1.000                  | [-0.0320, 0.0318] | ±0.050                             |
| Qwen NF4     | Long vs. short rewrite       | 194   | 0.0124 [-0.0069, 0.0323] | 0.214   | Exploratory            | [-0.0038, 0.0291] | ±0.050                             |

At the ±0.020-nat bound, none of the six 90% intervals is contained. At ±0.050 nats, both longest-context contrasts and the revised rewriting contrast are contained. These are sensitivity scenarios. Under the 0.010-nat target half-width, approximate required sizes are 47,575–78,153 independent IDs for the three adjusted slopes and 694–1,426 for the three intervention contrasts. Removing the archived duplicate-option IDs leaves the original slope conclusions unchanged. The secondary FP4 centered-RMS association is +0.724 logit units per doubling [0.213, 1.236]. [Precision and robustness tables](FINAL_RESULTS.md#table-7a-original-length-evidence-and-practical-bound-sensitivity)

### Fragility, magnitude and direction

Qwen NF4 accuracy penalties range from 2.06 to 3.87 pp. All four paired non-English minus English accuracy-penalty intervals include zero. Korean and Vietnamese have larger candidate drift and lower median FP16 top-two margins than English on Qwen. Across languages Qwen NF4 flip rates range from 50.0% to 63.0% at gaps below 0.5 and from 3.9% to 12.5% at gaps of 8 or higher. Gemma has fewer IDs in low-gap strata and relatively high flip rates at gaps of 8 or higher (19.8% to 31.6%). [Shared-bin figure](sprint_outputs/figures/fig2-margin-flips.pdf) · [Complete baseline and strata tables](FINAL_RESULTS.md#table-2-fp16-margins-and-confidence)

On same-question, same-margin-bin support, the Korean–English and Vietnamese–English RMS differences for Qwen NF4 are +0.534 [0.411, 0.669] and +0.468 [0.357, 0.583] logit units. The Gemma differences are +0.047 [−0.260, 0.336] and +0.361 [0.032, 0.682], with Holm-adjusted p=0.742 and 0.102. The Spanish difference reaches +0.509 [0.213, 0.798] for Gemma and +0.110 [0.021, 0.200] for full-sample Qwen. None passes the frozen cross-checkpoint magnitude gate. In the Qwen subset with Gemma's 500 IDs, the positive RMS differences for Korean and Vietnamese persist at +0.536 and +0.600. The margin restriction produces different eligible subsets for each comparison.

In Qwen NF4, same-bin Korean and Vietnamese on jointly baseline-correct IDs have C→W excesses of 5.88 pp [2.75, 8.82] and 4.44 pp [2.05, 6.83]. Their Gemma counterparts have 46 and 62 eligible IDs, with wide intervals and opposite point signs. Signed relative changes and normalized gold projections vary with checkpoint and support. For instance, the mean fixed-pair gold change in English is −0.310 for Qwen NF4 and +1.201 for Gemma NF4, while the mean change against the strongest quantized distractor is −1.060 and +0.088. Average direction relative to a fixed baseline rival can therefore differ from the change in the actual gold margin. Candidate-level magnitude differences remain detectable in selected cells. Their relationship to aggregate failure depends on baseline gaps, the perturbation direction and recovery transitions. [Perturbation figure](sprint_outputs/figures/fig3-perturbation-accuracy.pdf) · [Magnitude and direction tables](FINAL_RESULTS.md#table-4a-paired-numerical-perturbations)

### Held-out forecasting

FP16 confidence outperformed length and the language-and-subject baseline within both NF4 checkpoints and in both transfer directions. For Qwen NF4, AUROC rose from 0.601 to 0.817 and average precision from 0.214 to 0.419. For Gemma NF4, AUROC rose from 0.536 to 0.641 and average precision from 0.392 to 0.482. The test-event rates were 16.1% (871/5,421) and 33.9% (299/881). FP4 had 32.1% events (1,741/5,421) and showed a +0.141 AUROC gain. The four required NF4 evaluations each met the joint improvement gate. Absolute transfer calibration remained limited. M2 log loss for Gemma-to-Qwen was 0.427, compared with 0.351 for within-Qwen M2, and Qwen-to-Gemma was 0.685, compared with 0.625 within Gemma.

| Evaluation           | Contrast   | AUROC                   | AUPRC                   | Brier                      | log_loss                   |
|:---------------------|:-----------|:------------------------|:------------------------|:---------------------------|:---------------------------|
| Qwen NF4             | M2−M1      | 0.2161 [0.1937, 0.2413] | 0.2055 [0.1771, 0.2383] | -0.0230 [-0.0274, -0.0186] | -0.0842 [-0.0979, -0.0720] |
| Qwen FP4             | M2−M1      | 0.1409 [0.1232, 0.1584] | 0.1344 [0.1110, 0.1571] | -0.0283 [-0.0329, -0.0234] | -0.0679 [-0.0786, -0.0563] |
| Gemma NF4            | M2−M1      | 0.1051 [0.0686, 0.1455] | 0.0899 [0.0534, 0.1300] | -0.0181 [-0.0270, -0.0093] | -0.0419 [-0.0626, -0.0214] |
| Qwen NF4 → Gemma NF4 | M2−M1      | 0.1312 [0.0815, 0.1796] | 0.0789 [0.0165, 0.1376] | -0.0316 [-0.0463, -0.0166] | -0.0914 [-0.1333, -0.0485] |
| Gemma NF4 → Qwen NF4 | M2−M1      | 0.2439 [0.2225, 0.2649] | 0.1756 [0.1535, 0.1989] | -0.0519 [-0.0567, -0.0473] | -0.1330 [-0.1440, -0.1221] |

Adding length to M2 yielded AUROC differences between −0.0019 and +0.0028 across all evaluations. Its log-loss changes ranged from −0.0054 to +0.0017. One transfer log-loss gain passed the loss component alone. None reached the joint AUROC/log-loss criterion for incremental length. [Forecast figure](sprint_outputs/figures/fig4-forecasting.pdf) · [All models and contrasts](FINAL_RESULTS.md#table-5a-grouped-held-out-forecasting)

### Context and rewriting

Qwen's mean additions were 29.1, 65.9 and 125.2 tokens. JSD changes were +0.0174, +0.0169 and +0.0132 nats. Both adjacent-dose intervals include zero, while marginal intervals for the first two original-versus-dose contrasts exclude it. Gemma's mean additions were 27.8, 60.6 and 114.8 tokens. Its +64 minus +32 JSD change was −0.0144 [−0.0287, −0.0009], an exploratory comparison. The aggregate curves do not show monotonically increasing perturbation. The longest-dose Qwen contrast varied by language (English +0.0304, Korean −0.0050, Vietnamese +0.0144 nats), with heterogeneous subgroup patterns and wide intervals for Gemma. These contrasts can reflect text and position changes as well as length.

| Comparison   | Target   | IDs   | Mean actual [min, max]   | ΔJSD (nats)               | ΔPenalty (pp)       | ΔCentered RMS        | ΔGold log-loss penalty (nats)   |
|:-------------|:---------|:------|:-------------------------|:--------------------------|:--------------------|:---------------------|:--------------------------------|
| Qwen NF4     | +32      | 300   | 29.1 [25, 33]            | 0.0174 [0.0032, 0.0317]   | 0.59 [-2.37, 3.37]  | 0.07 [-0.02, 0.17]   | -0.467 [-0.697, -0.261]         |
| Qwen NF4     | +64      | 300   | 65.9 [62, 73]            | 0.0169 [0.0016, 0.0322]   | -0.33 [-3.52, 2.81] | 0.07 [-0.03, 0.17]   | -0.560 [-0.831, -0.315]         |
| Qwen NF4     | +128     | 300   | 125.2 [121, 131]         | 0.0132 [-0.0018, 0.0286]  | 0.37 [-2.78, 3.52]  | 0.00 [-0.10, 0.11]   | -0.612 [-0.882, -0.361]         |
| Gemma NF4    | +32      | 100   | 27.8 [21, 33]            | 0.0141 [-0.0157, 0.0410]  | -0.44 [-6.33, 5.22] | -0.03 [-0.23, 0.16]  | -0.043 [-0.508, 0.407]          |
| Gemma NF4    | +64      | 100   | 60.6 [49, 66]            | -0.0003 [-0.0345, 0.0304] | -1.44 [-7.22, 3.89] | -0.20 [-0.42, 0.02]  | 0.109 [-0.391, 0.599]           |
| Gemma NF4    | +128     | 100   | 114.8 [101, 125]         | 0.0007 [-0.0380, 0.0375]  | -0.78 [-7.11, 5.22] | -0.24 [-0.49, -0.00] | 0.000 [-0.524, 0.530]           |

The offline rewriting audit verified the approved sample and exclusions, gold labels, hard question-token targets and serialized ordering. Mean long-minus-short additions were 20.70 English and 32.60 Korean tokens. The JSD contrast was +0.0124 [−0.0069, 0.0323] nats and the accuracy-penalty contrast was −2.32 [−6.70, 2.06] pp. [Dose figure](sprint_outputs/figures/fig5-context-doses.pdf) · [Rewriting audit](sprint_outputs/paraphrase_audit.json)

### Independent validation and cross-lingual structure

We scored 881 aligned Belebele questions in five languages with Qwen2.5-7B-Instruct (primary) and Gemma-3-4B-IT (bfloat16 reference) in full precision and NF4, under criteria fixed before inference. Dataset and checkpoint changed together. The frozen confidence predictor improved AUROC over length by 0.373 [0.322, 0.427] and 0.297 [0.262, 0.334]; raw margin ranking reached the same discrimination. Zero-shot probabilities were not well calibrated.

Cross-language pairwise answer agreement fell by 0.8 points [−0.3, 1.8] for Qwen and 1.8 points [0.3, 3.4] for Gemma, so the agreement criterion was met for one checkpoint of two. With the original option order, co-failures exceeded the own-confidence expectation (observed/expected 1.80 [1.02, 2.78] and 1.42 [1.06, 1.83]). After independently shuffling option order per language, a verification added after an answer-letter control, the ratios were 1.20 [0.58, 1.93] and 1.22 [0.90, 1.56]. The shuffled confidence-adjusted intervals include a ratio of one. A 100-question tokenization pilot gave no precision-by-segmentation interaction estimate of useful precision (0.0 points [−3.4, 3.4]). Full tables: [extension results](FINAL_EXTENSION_RESULTS.md).


### Paired effect of answer ordering

We estimated the change in the reference-minus-NF4 semantic agreement penalty between the original shared ordering and independent shuffling. The analysis pairs 881 questions across both conditions and resamples their 478 passages. Extra agreement loss under shuffling was 0.15 percentage points [−1.09, 1.38] for Qwen2.5-7B and 2.55 points [0.82, 4.32] for Gemma-3-4B. This exploratory comparison used one shuffled order per translation. Its marginal position frequencies can differ from the original ordering, which limits attribution to cross-language sharing. We therefore scored 300 of these questions under four cyclic orders and compared languages that share an order with all order combinations, which holds each language's order distribution fixed. The extra loss under independent ordering was 0.36 points [0.04, 0.68] for Qwen and 1.30 points [0.55, 2.08] for Gemma, below our one-point bar in both checkpoints jointly. Sharing an order inflated agreement at reference precision (0.8 and 4.1 points), and NF4 increased within-language order sensitivity (1.2 and 3.8 points). The questions were reused, so these results are exploratory. [Paired ordering analysis](ordering/RESULTS.md) · [Balanced permutations](ordering/balanced/RESULTS.md)

### Full-pool answer changes and offline inspection

We evaluated the reference-to-quantized semantic answer change on all archived original-order inputs. Low reference margin achieved AUROC 0.665–0.794 on the three Global-MMLU conditions, and 0.932 and 0.849 on Belebele Qwen and Gemma. The model decisions identify this endpoint without gold labels. On Belebele Qwen, 251 changes comprised 126 harmful, 86 beneficial, and 39 wrong-to-different-wrong transitions. On Gemma those counts were 317, 157, and 231. The learned comparator used existing scores trained for harmful flips. It achieved very similar discrimination to raw margin on Belebele.

With 20% of all inputs inspected, raw margin found 106 of 126 harmful flips on Belebele Qwen (84.1%) and 140 of 317 on Gemma (44.2%). Under gold-filtered, reference-correct eligibility, the same budget fraction found 91.3% and 68.1%. Both inspection protocols require reference scores. We used question- or passage-clustered intervals and preserved archived train/test boundaries. The complete analysis reports pooled and macro averages and results for all five languages. [Final course-project results](course_final/FINAL_SUMMARY.md)

## Discussion

The incremental held-out performance gives a quantitative result beyond the expected relationship between a small gap and a possible flip. Confidence improves rankings and probability losses under identical question-grouped splits and transfers across two observed checkpoints, despite differing baseline performance and event prevalence. The forecast uses a signal highly proximal to the decision boundary. Its role is risk prediction once FP16 candidate scores are available. The study does not establish how quantization produces the observed perturbations or why specific languages have different score distributions.

The risk signal also clarifies why global accuracy can obscure instability. Larger drift or higher C→W can be accompanied by W→C recoveries. Mean candidate JSD and mean accuracy penalty consequently provide different information. Within a single checkpoint, comparisons on aligned question IDs and shared margin bins reduce some differences in baseline conditions. Their persistence in selected languages supports a descriptive role for perturbation magnitude. The differing language patterns, normalized directions and sparse Gemma support bound the strength of a general multilingual mechanism.

Prompt length remains a distinct question. Short extensions move scores relative to originals in some settings, but successive extensions of the tested templates do not produce a consistent rise in JSD. The frozen slopes and their intervals are compatible with some positive associations. Neither these intervals nor the exploratory forecasting comparison supports a practical equivalence conclusion about token count.

## Limitations

The two checkpoints differ in architecture, size, training and language coverage. This comparison has one benchmark, one four-choice scoring boundary, five language versions, a shared English instruction and two weight formats. JSD, entropy and numerical perturbations describe four measured candidate logits. The archives cannot measure full-vocabulary divergence, generation quality or internal mechanisms. Matching on broad bins leaves residual gap and subject mix variation. Requiring joint FP16 correctness selects a checkpoint-dependent subset, and the overlap groups vary across language pairs. Publisher labels and human rewrite decisions cannot ensure every translated item is equivalent.

The predictive target is conditional on a known-correct FP16 baseline, and the feature extraction requires scoring the FP16 checkpoint. The estimates do not measure an unsupervised risk policy when gold labels are unavailable. Bootstrap intervals condition on the fixed folds and fitted scores. Transfer excludes each test ID from training, while train and test draws remain from one benchmark family and use checkpoint-dependent eligible cohorts. Absolute risk calibration needs separate evaluation. These limitations describe the original analysis; the later Belebele test adds one benchmark and two checkpoints, with dataset and checkpoint shift confounded. Longer prompts, generation tasks and other quantization families remain outside the observed scope.


## Conclusion

The frozen confidence predictor transferred from Global-MMLU to Belebele, and raw reference margin matched its discrimination on both validation checkpoints. Token-length effects and cross-language co-failure beyond confidence remain uncertain. Answer ordering changed the measured agreement loss by a small, checkpoint-dependent amount. The most defensible contribution is a scoped validation of reference-confidence ranking for offline multilingual quantization audits. [External validation](FINAL_EXTENSION_RESULTS.md) · [Ordering review](ordering/FINAL_REVIEW.md)

# Input Token Length and Language-Dependent Quantization Sensitivity in LLMs

This project investigates whether longer input token sequences are associated with greater sensitivity to 4-bit weight quantization. We use the culturally agnostic (CA) subset of the Global-MMLU test split and evaluate Qwen2.5-3B-Instruct and Gemma-3-1B-IT.

**Current finding:** The primary Jensen–Shannon divergence (JSD) analyses do not establish a consistent increase in quantization sensitivity with input length. However, the confidence intervals also allow positive effects, so the results do not establish equivalence or the absence of an effect.

## Research Background and Evolution

### Original proposal

The initial proposal, *Understanding Language-Dependent Quantization Sensitivity in LLMs*, was motivated by prior observations that low-bit quantization may affect languages differently and that equivalent content can require different numbers of tokens across languages.

The original hypothesis was that longer token sequences might be more susceptible to quantization errors, potentially explaining why some non-English languages experience greater performance degradation. The proposed setup used Qwen2.5-3B-Instruct, FP16 and NF4, and paired English and Korean Global-MMLU questions, with Vietnamese as an optional extension. The proposed experiments included language-level comparisons, token-length matching, within-language paraphrasing, and optional layer-wise hidden-state analysis.

### Why the research direction changed

The original motivation remains relevant, but the initial hypothesis is not a sufficient theoretical explanation. In a Transformer, increasing the number of input tokens does not increase the number of layers traversed by each token. Attention allows perturbations to propagate between tokens, but there is no guarantee that quantization errors grow monotonically with sequence length.

Moreover, accuracy degradation is not identical to the magnitude of quantization-induced output changes. A model with a small FP16 correct-answer margin may change its predicted answer after a relatively small logit perturbation, whereas a model with a large margin may retain its prediction despite a larger perturbation. Language-level differences in baseline competence, tokenization, translation, and training data further complicate the interpretation.

The revised objective is therefore to **test whether input token length provides a meaningful explanation for quantization sensitivity, rather than assume that it does**. The study separates changes in the output distribution from downstream accuracy degradation and considers baseline margin as an additional explanatory variable.

### Changes in the experimental design

| Aspect | Initial proposal | Current design | Rationale |
|---|---|---|---|
| Research question | Can longer token sequences explain greater quantization degradation in certain languages? | Is input length associated with quantization sensitivity after accounting for question identity, language, and FP16 margin? Do length interventions show consistent effects? | Avoid assuming that the proposed explanation is correct. |
| Theoretical motivation | Possible accumulation of quantization errors in longer sequences | Empirical analysis of output perturbation and task performance | Sequence length is not equivalent to Transformer depth. |
| Languages | English and Korean; optional Vietnamese | English, Korean, Vietnamese, Chinese, and Spanish | Broaden linguistic and tokenization diversity without assuming that script determines token length. |
| Dataset | Paired Global-MMLU questions | Paired culturally agnostic Global-MMLU test items, with separate pilot and main sets | Reduce cultural confounding and preserve question-level correspondence. |
| Models | Qwen2.5-3B-Instruct | Qwen2.5-3B-Instruct and Gemma-3-1B-IT | Check whether observations extend to another checkpoint within local GPU constraints; this does not isolate tokenizer effects. |
| Quantization | FP16 vs. NF4 | FP16 vs. NF4, with FP4 validation | Check whether findings depend on the 4-bit representation without introducing calibration-dataset selection. |
| Metrics | Accuracy and correct-answer log probability | Accuracy, correct-answer log probability, JSD, baseline margin, and centered logit drift | Distinguish task degradation, distribution changes, and decision-boundary sensitivity. |
| Observational analysis | Token-count correlation and cross-language length matching | Question and language fixed-effects regression, with FP16 correct-answer margin adjustment | Retain paired question comparisons and account for measured explanatory variables. |
| Length interventions | Within-language paraphrasing | Neutral context extension and question rewriting | Examine length changes using two complementary interventions with different confounders. |
| Internal representations | Optional layer-wise hidden-state analysis | Output-level analysis prioritized; hidden-state analysis not part of the reported completed experiments | Internal representation divergence alone would not establish the proposed mechanism. |
| Statistical analysis | Primarily descriptive comparisons | Paired confidence intervals, fixed-effects regression, bootstrap contrasts, and Holm correction | Quantify uncertainty and account for multiple testing. |
| Computing environment | Google Colab | Local RTX 4060 Laptop GPU | Run the experiments locally under the available memory constraints. |

### Revision of the question-rewriting experiment

The earlier exploratory rewriting experiment retained 142 paired English–Korean question IDs. Its variants were generated and reviewed by AI, without human semantic verification. In that earlier version, 417 of 568 short/long variants (73.4%) fell outside the intended token-length ranges, and the intended short–original–long ordering was not consistently achieved. These issues weakened the intended length intervention.

The current version uses 194 paired IDs that have undergone final human review, with short and extended questions targeting 70–85% and 130–160% of the original question token length, respectively. The current mean long–short input-length differences are 20.70 tokens in English and 32.60 tokens in Korean, compared with 9.70 and 15.04 in the earlier version.

The revised results below supersede the earlier 142-ID results. Because the design was revised after inspecting earlier results, the rewriting experiment remains exploratory. Human review improves quality control but does not establish perfect semantic equivalence or isolate token count from wording changes.

### Current research questions

1. Does 4-bit weight quantization affect task accuracy and answer distributions differently across languages?
2. Is input token length associated with quantization sensitivity after accounting for question identity, language, and FP16 correct-answer margin?
3. Does quantization sensitivity change when neutral context is added or questions are rewritten to alter their length?
4. Are the observed relationships consistent across model checkpoints and 4-bit quantization formats?

The paper should be framed as an empirical assessment of the token-length hypothesis. A positive result is not required for the study to be informative, and the current inconclusive results must not be presented as proof that input length has no effect.

## Completed Experiments

All experiments except the cross-model validation use Qwen. NF4 is compared against FP16, while FP4 is used for quantization-format validation. Accuracy and output-distribution changes are measured using the scores of the four answer candidates (A/B/C/D).

| Experiment | Data and conditions | Comparison |
|---|---|---|
| Pilot | 100 IDs × en/ko/vi/zh/es, FP16/NF4 | GPU memory usage and throughput on the RTX 4060 Laptop |
| Cross-language comparison | 1,939 IDs × 5 languages, FP16/NF4 | Language-level differences in accuracy, correct-answer log probability, and output distributions |
| Length analysis | The same 1,939 IDs | Association with input length, adjusting for question and language fixed effects and FP16 correct-answer margin |
| Context extension | 300 IDs × en/ko/vi, target additions of +32/+64/+128 tokens × 3 context types | Effects of adding neutral context while preserving questions and answer choices |
| Question rewriting (exploratory) | 194 IDs with final human review × en/ko, original/short/long questions | Comparison of short questions targeting 70–85% and long questions targeting 130–160% of original question token length |
| Quantization-format validation | 1,939 main-experiment IDs × 5 languages, FP16/FP4 | Whether NF4 findings extend to another 4-bit format |
| Cross-model validation | Gemma, 500 original-question IDs × 5 languages and 100 context-extension IDs × en/ko/vi | FP16/NF4 comparisons and length/context effects in another model |

## Data Sources and Input Construction

| Input | Source and construction | Frozen artifacts |
|---|---|---|
| Original questions, choices, answers, and translations | Downloaded from [Cohere Labs Global-MMLU](https://huggingface.co/datasets/CohereLabs/Global-MMLU), revision `0e619dbeb34206cd48705a1a0ea7fb21cae09993`. The study uses the existing en/ko/vi/zh/es test translations and CA annotations. | [Aligned data](data/aligned.parquet), [data audit](manifests/data_audit.json), [ID splits](manifests/splits.json) |
| Context-extension passages | Synthetic passages authored by the Codex assistant for this experiment, describing a room, a walk, and a desk in en/ko/vi. Whole-sentence prefixes were selected near +32/+64/+128 serialized tokens using pilot inputs. These passages were intended to be unrelated to the questions; they did not undergo independent human review. Gemma uses the same frozen text as Qwen. | [Passage construction](src/quantlang/interventions.py), [frozen passages](manifests/context-texts-Qwen2.5-3B-Instruct.json), [realized lengths](results/tables/context_actual_lengths.csv) |
| Short and long rewritten questions | Global-MMLU questions rewritten using local Qwen2.5-7B-Instruct in NF4, followed by AI editing and adversarial review, then final human review. The generator edits the question wording; these variants are study-specific synthetic inputs. | [Generator settings](configs/paraphrase-generator.frozen.json), [rewriting policy](configs/paraphrase-revision.frozen.json), [final worklist](manifests/paraphrase_review.csv), [human-review record](manifests/paraphrase-human-review-status.json) |

The five languages share 2,039 eligible IDs after excluding answer-label inconsistencies and missing choices symmetrically; 100 IDs form the pilot and 1,939 form the main set. Subsamples are selected proportionally by subject using fixed seeds and stable IDs, without selecting for model performance.

For question rewriting, the original 200-ID worklist retained **194 paired IDs**, giving 388 language-specific questions and **776 short/long variants**. Human-approved source corrections affect 19 language-specific rows and apply to the rewriting baseline, short, and long conditions together; the canonical main-study data are unchanged. Six IDs with unresolved source issues are excluded in both languages without replacements. The final variants satisfy the question-token bounds and serialized `short < original < long` ordering. See the [approval](manifests/paraphrase-approved.json), [source corrections](manifests/paraphrase-source-corrections.json), [exclusions](results/tables/paraphrase-exclusions.csv), and [input validation](results/tables/paraphrase-input-validation.csv).

The generator checkpoint revision is `a09a35458c702b33eeacc393d103063234e8bc28`; the revised generation policy fixes greedy decoding and seed 42. The final text and review decisions are included in the repository, so continuing the study does not require generating or reviewing those inputs again. The reported rewriting results remain exploratory because the revision followed inspection of earlier results.

## Experimental Results

Accuracy drop is defined as `FP16 accuracy − quantized accuracy`, measured in percentage points (pp). JSD measures the difference between the distributions over the four answer candidates, in nats. The intervals below are paired 95% confidence intervals at the question-ID level.

### Cross-Language FP16/NF4 Comparison

| Language | FP16 accuracy (%) | NF4 accuracy (%) | Accuracy drop (pp, 95% CI) | JSD (nats, 95% CI) |
|---|---:|---:|---|---|
| English | 63.74 | 60.91 | 2.84 [1.24, 4.38] | 0.0873 [0.0795, 0.0953] |
| Korean | 47.81 | 45.33 | 2.48 [0.62, 4.33] | 0.1337 [0.1247, 0.1429] |
| Vietnamese | 52.24 | 48.68 | 3.56 [1.81, 5.36] | 0.1197 [0.1111, 0.1285] |
| Chinese | 59.77 | 55.91 | 3.87 [2.27, 5.62] | 0.0931 [0.0857, 0.1010] |
| Spanish | 56.01 | 53.95 | 2.06 [0.36, 3.82] | 0.1006 [0.0920, 0.1091] |

Accuracy decreased in all five languages. However, all four paired confidence intervals comparing non-English accuracy drops against the English accuracy drop included zero. We therefore did not establish additional accuracy degradation in non-English languages.

JSD was higher in Korean, Vietnamese, and Spanish than in English. Mean correct-answer conditional log loss decreased in all five languages. Thus, changes in output distributions, accuracy, and log loss did not necessarily move in the same direction. The decrease in log loss does not by itself establish improved calibration.

### Input Length, Context, Model, and Quantization-Format Comparisons

| Analysis | Number of question IDs | JSD estimate [95% CI] (nats) | Raw p-value | Holm-adjusted p-value |
|---|---:|---|---:|---:|
| Qwen NF4: adjusted effect per doubling of input length | 1,939 | 0.0303 [-0.0192, 0.0798] | 0.230 | 0.429 |
| Qwen NF4: longest context − original | 300 | 0.0132 [-0.0018, 0.0286] | 0.088 | 0.265 |
| Qwen NF4: long − short rewritten question | 194 | 0.0124 [-0.0069, 0.0323] | 0.214 | 0.429 |
| Qwen FP4: adjusted effect per doubling of input length | 1,939 | 0.0521 [-0.0114, 0.1155] | 0.108 | 0.108 |
| Gemma NF4: adjusted effect per doubling of input length | 500 | 0.0192 [-0.1038, 0.1423] | 0.759 | 1.000 |
| Gemma NF4: longest context − original | 100 | 0.0007 [-0.0380, 0.0375] | 0.967 | 1.000 |

Length coefficients are adjusted for question and language fixed effects and FP16 correct-answer margin. Context and rewriting contrasts use 2,000 paired bootstrap resamples of ID-level mean differences. Holm correction treats the three Qwen NF4 tests, FP4, and Gemma as separate testing families.

All primary JSD confidence intervals include zero. **We did not obtain sufficient evidence that longer inputs consistently increase quantization sensitivity.** Positive effects remain compatible with the confidence intervals, so the absence of an effect cannot be established.

The long-minus-short difference in accuracy drop for rewritten questions, averaged across the two languages, was **−2.32 pp [−6.70, 2.06]**. The actual mean input-length differences were 20.70 tokens in English and 32.60 tokens in Korean.

FP4 accuracy drops ranged from **7.94–10.31 pp** across languages, exceeding those of NF4. The supplementary centered logit drift metric showed a positive association of **0.7243 [0.2126, 1.2360] RMS logit units per doubling of input length**. This supplementary finding should not replace the primary JSD results.

### Pilot Resource Measurements

The pilot processed 500 inputs per precision (FP16 and NF4). Peak total GPU memory usage observed at two-second sampling intervals was **6,697/3,423 MiB** for FP16/NF4, respectively. Forward inference throughput was **17.38/10.03 inputs per second**, respectively.

## Limitations

Context extension and question rewriting change input content and token positions as well as length. They cannot identify the causal effect of token count alone. Regression adjustment likewise establishes conditional associations rather than causal effects. Question rewriting is exploratory because its design was revised after earlier results were inspected.

The results are limited to the two evaluated model checkpoints, dataset, weight-quantization formats, and input-length range. Cross-model differences cannot be attributed exclusively to tokenizers, because the models also differ in size, architecture, and training. Wide confidence intervals limit the strength of conclusions about small or moderate length effects.

## Handover: Recommended Next Steps

### Continue from the recorded experiments

The repository includes the aligned dataset, exact serialized prompts and token IDs, frozen configurations, final review decisions, processed pairs, tables, figures, and JSON/JSONL execution records. **All 58,719 unique measured scores** are also provided as five lossless compressed Parquet bundles in [results/handover](results/handover/), with row counts and SHA-256 checksums in the [bundle manifest](results/handover/manifest.json). The bundles preserve every raw column and value, including candidate scores, input identities, timing, memory measurements, and run IDs. They replace thousands of small shards for transfer; no inference is run during packing or restoration.

From a fresh clone, use Python 3.10 (the recorded environment) and create the project-local environment, then verify and restore the measured scores:

```bash
python3.10 -m venv .venv
bash scripts/bootstrap.sh
.venv/bin/python scripts/handover_artifacts.py verify
.venv/bin/python scripts/handover_artifacts.py restore
env -u PYTHONPATH PYTHONNOUSERSITE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q
```

Verification and restoration need no GPU or checkpoint. Restoration adds only absent records, checks overlapping records for exact agreement, and refuses conflicting values. Existing inference uses the same record and token identities to skip completed inputs. See the [clean-copy verification](results/handover/verification.json). Preserve the original [environment record](manifests/environment-initial.json); `preflight` records the receiving machine separately. Bootstrap installs the pinned full dependency list in [requirements.lock.txt](requirements.lock.txt) and installs this project separately with `-e .`; [requirements.txt](requirements.txt) lists the direct dependencies.

For analysis that validates the reviewed text against its tokenizer, download only the pinned Qwen tokenizer files, then run the relevant analysis. This example recomputes the rewriting analysis from saved scores:

```bash
.venv/bin/python scripts/download_model.py --tokenizer-only
HF_HUB_OFFLINE=1 scripts/quantlang analyze --scope paraphrase --review-mode human
```

Other analysis entry points are `scripts/quantlang analyze --scope main --precision nf4`, `--scope main --precision fp4`, and `--scope context`. For Gemma, add `--model google/gemma-3-1b-it` and use `--split second --scope main` or `--split second_context --scope context`. The saved processed pairs support further exploratory analysis without checkpoint downloads.

New inference requires the pinned checkpoint. Download Qwen with `.venv/bin/python scripts/download_model.py`; add `--model google/gemma-3-1b-it` for Gemma, using your own Hugging Face access where required. Checkpoints, caches, virtual environments, credentials, per-input raw shards, and intermediate authoring files are excluded from Git. **Do not rerun historical authoring/review scripts to continue from the final approved inputs.** The frozen proposal files contain historical pending/access states; [research-status.json](results/research-status.json) and the final approval/results artifacts describe completed work.

### Proposed follow-up analyses

The following are proposed follow-up tasks, not completed experiments. The existing results should be preserved; additional analyses should be clearly distinguished from the original and revised experimental runs.

| Priority | Task | Purpose |
|---|---|---|
| High | Audit the current 194-ID rewriting manifest, human-review records, realized token lengths, answer preservation, and short–original–long ordering. | Verify that the revised intervention achieved its intended design and that the reported results correspond to the reviewed dataset. Do not assume that every target was met without checking. |
| High | Examine centered logit drift and baseline-margin-stratified prediction transitions across languages, using existing scores where available. | Investigate why output-distribution changes and accuracy degradation do not follow the same pattern. Treat additional analyses as exploratory. |
| High | Assess statistical precision using existing confidence intervals and a power or precision analysis at the question-ID level. | Determine whether expanding context-extension or cross-model samples would materially improve the evidence, rather than merely seeking significance. |
| Medium | Check dose–response patterns across all realized context lengths and context types, not just the longest-versus-original contrast. | Assess whether results are consistent across length levels and templates. |
| Medium | Review duplicate or ambiguous answer choices and compare results under explicitly defined, symmetric exclusions. | Evaluate sensitivity to translation and dataset-quality issues without selecting examples based on model performance. |
| Medium | Verify the statistical pipeline and the reproducibility of the reported tables and figures. | Ensure matching by question ID, paired resampling, metric definitions, multiple-testing families, and reported numbers are correct. |
| Lower | Expand model, benchmark, or quantization-format coverage if resources permit and the main analyses are sound. | Improve external validity without conflating changes in model architecture, scale, and tokenizer. |

Before running any new confirmatory experiment, define the hypothesis, inclusion criteria, sample size, primary metric, and analysis method. Record post-result design changes explicitly. Do not discard unfavorable results, selectively choose models or languages, or interpret non-significant findings as evidence of equivalence. Prioritize a reproducible and appropriately qualified paper over obtaining a statistically significant positive result.

## Results and Artifacts

- [Detailed numerical tables](results/tables/)
- [Result figures](results/figures/)
- [Measured-score bundles and checksums](results/handover/manifest.json)
- [Exact input manifests](manifests/)
- [Processed paired observations](results/processed/)
- [Execution metadata and GPU telemetry](results/logs/)

The relative links above are intended for use from the project repository. This README summarizes the reported results; the underlying experiment artifacts should be consulted to verify the analyses before paper submission.

# Extension protocol (frozen 2026-12-08, before any new outcome was computed)

## Status of the data
E1–E3 on the archived Global-MMLU-Lite scores are **exploratory**: those scores were already analysed for other questions.
E4 on Belebele is the **independent test**. No Belebele score existed when this file was hashed.

## Definitions
Unit: question ID with all five languages (en, es, ko, vi, zh). F[q,l] = FP16 correct and quantized wrong. Eligible = FP16 correct.

**E1.** Per question: mean pairwise answer agreement (10 pairs), all-five agreement, all-five correct, agreement split into
agree-correct and agree-wrong. Quantized minus FP16, paired. Pair-level new disagreement (agree FP16, disagree quantized)
and resolved disagreement (reverse). 2,000 cluster bootstrap replicates, seed 42, marginal 95% intervals.

**E2.** Co-failure = a language pair both failing on one question, both eligible. Observed/expected (O/E) against
(a) permutation of F within language among eligible rows (10,000 draws, preserves rates and eligibility),
(b) permutation within language × FP16-margin quintile.
Also: number of failing languages per question among questions eligible in all five; per-pair O/E and Jaccard.

**E3.** Conditional-independence null with expected co-failure sum p[a]p[b], p from out-of-fold logistic regression
(five folds by cluster, C=1). C1: language, subject, FP16 margin, entropy, log tokens.
C2: C1 plus the mean FP16 margin and entropy of the same question in the other languages.
Cluster bootstrap on O/E conditional on fitted p. Language effects: conditional logit stratified by question
(language + margin + entropy + log tokens), English reference, Holm over four contrasts.
Margin-only versus margin+entropy: reuse the completed A1 ablation. No causal claims.

## E4 independent validation
Belebele c8e56b6fb6e58e7000e648ffb8828375ac7c059b, five languages joined on (link, question number); drop rows whose gold
differs across languages and questions that duplicate a Global-MMLU question. Passages ordered by SHA-256 of the link.
First 10 passages are a smoke test and excluded. All remaining questions are scored: the 200–300 suggestion is exceeded
deliberately, fixed now, because the runtime is small and co-failure counts are rare events. Cluster = passage.
Checkpoints already cached on the server, no download: Qwen2.5-7B-Instruct (primary), Gemma-3-4B-it (secondary).
Neither is a source checkpoint, so dataset and checkpoint shift are **confounded** (the original checkpoints are not cached).
FP16 and NF4 (no double quant, FP16 compute, SDPA, batch 1, no KV cache), A–D scoring, existing serializer.

Confirmatory criteria, per checkpoint:
- H1: NF4 minus FP16 mean pairwise agreement < 0 with the interval excluding 0.
- H2: co-failure O/E under C1 > 1 with the lower interval bound > 1.
- H3: frozen Qwen2.5-3B source predictor P4 versus P1: AUROC gain ≥ 0.020 and log-loss reduction ≥ 0.005, both intervals excluding 0.
Fewer than 50 events: report as preliminary.

## E5 pilot (exploratory)
Qwen2.5-7B only; first 100 external questions; en, ko, vi. Alternative tokenization: split every whitespace-delimited word of
four or more characters inside the user message at its midpoint and encode the pieces separately; template tokens and the
final "Answer:" onward stay canonical. Require exact decode equality and identical answer-token IDs.
Outcome: (NF4−FP16 accuracy, alternative) minus (same, canonical), and the same difference for candidate JSD.

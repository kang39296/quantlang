# Deviations from PROTOCOL.md

1. **Gemma-3-4B precision.** Job 3102 produced non-finite FP16 candidate logits on the first Gemma prompt, before any Gemma
   outcome existed. Gemma was rerun with a bfloat16 reference and bfloat16 NF4 compute. Its "FP16" labels mean this
   bfloat16 reference. Qwen-7B is unchanged and remains the primary test.
2. **Post-hoc nulls.** After seeing the archived (not Belebele) results, the language-only permutation was found to ignore
   question easiness. Nulls matched on the number of FP16-correct languages were added, labelled `posthoc_`.
   Confirmatory criteria (H1–H3) are unchanged.
3. **Added verification: option shuffle** (decided after the C4 letter control, written before any shuffled score existed).
   Same Belebele questions, checkpoints and precision settings as above, but each (question, language) gets its own
   deterministic permutation of the four options, so letter preferences cannot align failures across languages.
   Decision rule: content-level shared failure is supported for a checkpoint if co-failure O/E under C1 has a lower 95%
   bound above 1. Predictions are mapped back to the original option identity before analysis. No other criterion is added.

# Balanced cyclic-permutation experiment (E2), frozen 2026-12-08 before any cyclic score existed

## Why this runs although the CPU screen in ../PROTOCOL.md closed the direction
That screen required both checkpoints to show at least 1 pp. It was written after the marginal agreement losses were known,
so its outcome was already determined. Its comparison also changes the answer-position distribution together with the
coupling across languages, so it cannot estimate the quantity in question. The user's plan asks for E2 when E1 is
promising: Gemma's +2.55 pp [0.82, 4.32] is large, Qwen's interval does not exclude 1 pp, and the cost fits the cap.
This is a second, disclosed decision. The earlier files are unchanged.

## Design
Belebele, passages in the existing SHA-256 order after the 10 smoke passages; take whole passages until at least 300
questions (fixed now; above the suggested 100–200 for precision, within 45 GPU-minutes). Five languages. Four cyclic
orders ABCD, BCDA, CDAB, DABC (position i shows original option order[i]). Qwen2.5-7B (FP16 reference), Gemma-3-4B
(BF16 reference), each against NF4. Hard Slurm limits 28 and 17 minutes.
All questions were scored before in other orders, so this is **exploratory follow-up, not independent confirmation**.

## Estimands (predictions mapped to original option identity)
Shared agreement: both languages under the same order, averaged over four orders and ten language pairs.
Independent agreement: averaged over all 16 order combinations. Identical per-language marginals by construction.
**Primary:** I = (reference − NF4)independent − (reference − NF4)shared.
Per-order I_k replaces the shared term with order k alone.
Secondary: accuracy loss (same in both conditions by construction), all-five correctness, new and resolved disagreement,
inflation (shared − independent agreement) per precision, order sensitivity (share of the six order pairs with a changed
answer) per precision, co-failure observed/expected under the C1 own-confidence null for both couplings.
10,000 passage bootstrap draws, seed 42; marginal 95% intervals. Order 0 must reproduce the archived fixed-order scores.

## Decision (fixed now)
**GO** only if, for **both** checkpoints, I ≥ 1.0 pp, its 95% interval excludes 0, and I_k > 0 for all four k,
and the verified literature does not already report this comparison. Otherwise **NO-GO**: finalize the
confidence-forecasting paper. Sensitivity thresholds 0.5 and 2.0 pp are reported and do not change the decision.

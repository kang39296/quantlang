import numpy as np
import pandas as pd
from scipy.special import logsumexp

SCORES = ["score_a", "score_b", "score_c", "score_d"]


def paired_metrics(reference, quantized):
    keys = ["dataset_revision", "sample_id", "language", "model_revision", "condition", "template_id", "prompt_hash", "protocol_version"]
    if reference.duplicated(keys).any() or quantized.duplicated(keys).any():
        raise ValueError("Duplicate pairing keys")
    frame = reference.merge(quantized, on=keys, suffixes=("_fp16", "_quant"), validate="one_to_one")
    if frame.empty:
        return frame
    if "token_hash" in reference and "token_hash" in quantized:
        if not frame.token_hash_fp16.notna().all() or not frame.token_hash_fp16.eq(frame.token_hash_quant).all():
            raise ValueError("Token identity changed across precision")
    z = frame[[c+"_fp16" for c in SCORES]].to_numpy(dtype=np.float32)
    q = frame[[c+"_quant" for c in SCORES]].to_numpy(dtype=np.float32)
    # Postprocessing deliberately float32 CPU. CI/OLS aggregation uses float64.
    lp = z - logsumexp(z, axis=1, keepdims=True)
    lq = q - logsumexp(q, axis=1, keepdims=True)
    lm = np.logaddexp(lp, lq) - np.float32(np.log(2))
    # Renormalization is restricted to the four answer candidates.
    pp, pq = np.exp(lp), np.exp(lq)
    frame["jsd"] = np.maximum(0, 0.5 * (np.sum(pp*(lp-lm), axis=1) + np.sum(pq*(lq-lm), axis=1)))
    correct = frame.answer_fp16.map(dict(zip("ABCD", range(4)))).to_numpy()
    if not np.array_equal(frame.answer_fp16, frame.answer_quant):
        raise ValueError("Gold labels changed across precision")
    frame["D"] = lp[np.arange(len(z)), correct] - lq[np.arange(len(z)), correct]
    delta = q-z
    frame["centered_drift"] = np.sqrt(np.mean((delta-delta.mean(1, keepdims=True))**2, axis=1))
    wrong = z.copy()
    wrong[np.arange(len(z)), correct] = -np.inf
    frame["margin"] = z[np.arange(len(z)), correct] - wrong.max(1)
    ordered = np.sort(z, axis=1)
    frame["top_gap"] = ordered[:, -1] - ordered[:, -2]
    a, b = frame.correct_fp16.astype(bool), frame.correct_quant.astype(bool)
    frame["accuracy_drop_pp"] = 100*(a.astype(int)-b.astype(int))
    frame["flip"] = frame.prediction_fp16.ne(frame.prediction_quant).astype(float)
    for label, mask in [("CC", a & b), ("CW", a & ~b), ("WC", ~a & b), ("WW", ~a & ~b)]:
        frame[label] = mask.astype(int)
    frame["input_tokens"] = frame.input_tokens_fp16
    frame["subject"] = frame.subject_fp16
    frame["model"] = frame.model_fp16
    frame["quantizer"] = frame.precision_quant
    if (frame.jsd > np.log(2)+1e-6).any():
        raise AssertionError("JSD out of bounds")
    if not np.array_equal(frame.accuracy_drop_pp.to_numpy(), 100*(frame.CW-frame.WC).to_numpy()):
        raise AssertionError("Degradation sign inconsistent")
    return frame

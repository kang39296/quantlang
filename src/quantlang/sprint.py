"""Archived-score analyses for the frozen QuantLang sprint."""
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import logsumexp

from .metrics import SCORES, paired_metrics
from .statistics import bootstrap_mean, fixed_effects, holm

SEED = 42
REPS = 2000
PAIR_KEYS = ["sample_id", "language"]
PROMPT_KEYS = PAIR_KEYS + [
    "dataset_revision", "model_revision", "protocol_version", "condition",
    "template_id", "prompt_hash", "token_hash", "subject", "answer", "input_tokens",
]
GAP_EDGES = [0, 0.5, 1, 2, 4, 8, np.inf]
GAP_LABELS = ["0–0.5", "0.5–1", "1–2", "2–4", "4–8", "≥8"]
DOSE = {"original": 0, "context_32": 32, "context_64": 64, "context_128": 128}
CONTEXT_METRICS = ["jsd", "accuracy_drop_pp", "centered_drift", "D"]
BASELINE_METRICS = ["top_gap", "margin", "entropy", "max_probability", "input_tokens"]
DRIFT_METRICS = [
    "centered_drift", "drift_l2", "drift_linf", "gold_centered_change",
    "gold_pair_change", "gold_margin_change", "top_pair_change", "gold_direction",
    "top_direction", "jsd", "D", "CW", "WC", "flip", "accuracy_drop_pp",
]


def exact_pairs(prompts, reference, quantized):
    """Select exact frozen identities, then recompute archival candidate metrics."""
    selected = []
    for scores in (reference, quantized):
        matched = prompts[PROMPT_KEYS].merge(
            scores, on=PROMPT_KEYS, how="left", validate="one_to_one", indicator=True
        )
        if not matched["_merge"].eq("both").all():
            raise ValueError("Measured scores do not cover all frozen prompt identities")
        z = matched[SCORES].to_numpy(dtype=float)
        if not np.isfinite(z).all() or not matched.answer.isin(list("ABCD")).all():
            raise ValueError("Invalid candidate logits or gold labels")
        prediction = np.asarray(list("ABCD"))[z.argmax(axis=1)]
        if not np.array_equal(prediction, matched.prediction) or not np.array_equal(
            prediction == matched.answer, matched.correct
        ):
            raise ValueError("Stored decisions disagree with candidate logits")
        if not matched.input_tokens.gt(0).all():
            raise ValueError("Invalid recorded prompt length")
        selected.append(matched.drop(columns="_merge"))
    paired = paired_metrics(*selected)
    if len(paired) != len(prompts):
        raise ValueError("Incomplete FP16/quantized pairing")
    return paired


def decision_features(frame):
    """Use four candidate logits and fixed rankings from FP16."""
    z = frame[[f"{c}_fp16" for c in SCORES]].to_numpy(dtype=float)
    q = frame[[f"{c}_quant" for c in SCORES]].to_numpy(dtype=float)
    gold = frame.answer_fp16.map(dict(zip("ABCD", range(4)))).to_numpy()
    row = np.arange(len(frame))
    order = np.argsort(-z, axis=1, kind="stable")
    winner, runner = order[:, 0], order[:, 1]
    distractor = np.where(winner == gold, runner, winner)
    delta = q - z
    centered = delta - delta.mean(axis=1, keepdims=True)
    l2 = np.linalg.norm(centered, axis=1)
    logp = z - logsumexp(z, axis=1, keepdims=True)
    p = np.exp(logp)
    gold_pair = delta[row, gold] - delta[row, distractor]
    top_pair = delta[row, winner] - delta[row, runner]
    q_wrong = q.copy()
    q_wrong[row, gold] = -np.inf
    result = frame.assign(
        entropy=-(p * logp).sum(axis=1),
        max_probability=p.max(axis=1),
        drift_l2=l2,
        drift_linf=np.abs(centered).max(axis=1),
        gold_centered_change=centered[row, gold],
        gold_pair_change=gold_pair,
        gold_margin_change=q[row, gold] - q_wrong.max(axis=1) - frame.margin,
        top_pair_change=top_pair,
        gold_direction=np.divide(gold_pair, np.sqrt(2) * l2, out=np.zeros_like(l2), where=l2 > 0),
        top_direction=np.divide(top_pair, np.sqrt(2) * l2, out=np.zeros_like(l2), where=l2 > 0),
        log_tokens=np.log(frame.input_tokens.astype(float)),
        gap_bin=pd.cut(frame.top_gap, GAP_EDGES, labels=GAP_LABELS, right=False),
    )
    # All six fixed contrasts use A−B, A−C, A−D, B−C, B−D, C−D.
    for i, j in [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]:
        result[f"pair_{'abcd'[i]}{'abcd'[j]}_change"] = delta[:, i] - delta[:, j]
    return result


def mean_records(frame, columns, reps=REPS, *, p_values=False):
    """Average repeated rows by ID and reuse draws for all columns."""
    if frame.empty:
        return [
            {"metric": c, "estimate": np.nan, "ci_low": np.nan, "ci_high": np.nan,
             "N_ids": 0, "N_rows": 0, **({"p_raw": np.nan} if p_values else {})}
            for c in columns
        ]
    by_id = frame.groupby("sample_id", sort=True)[columns].mean()
    means, limits, draws = bootstrap_mean(by_id, reps=reps, seed=SEED)
    records = []
    for i, column in enumerate(columns):
        rec = dict(metric=column, estimate=means[i], ci_low=limits[0, i], ci_high=limits[1, i],
                   N_ids=len(by_id), N_rows=len(frame))
        if p_values:
            rec["p_raw"] = (1 + (np.abs(draws[:, i] - means[i]) >= abs(means[i])).sum()) / (reps + 1)
        records.append(rec)
    return records


def baseline_and_strata(frame, reps=REPS):
    baseline, bins, summary = [], [], []
    for language, part in frame.groupby("language"):
        records = mean_records(part, BASELINE_METRICS, reps)
        for rec in records:
            q10, q50, q90 = part[rec["metric"]].quantile([.1, .5, .9])
            baseline.append(dict(language=language, p10=q10, median=q50, p90=q90, **rec))
        records = mean_records(part, ["correct_fp16", "correct_quant", *DRIFT_METRICS], reps)
        records += mean_records(part[part.correct_fp16], ["CW"], reps)
        records[-1]["metric"] = "cw_given_correct"
        records += mean_records(part[~part.correct_fp16], ["WC"], reps)
        records[-1]["metric"] = "wc_given_wrong"
        summary.extend(dict(language=language, **rec) for rec in records)
        for label in GAP_LABELS:
            cell = part[part.gap_bin.eq(label)]
            records = mean_records(cell, ["flip"], reps)
            records += mean_records(cell[cell.correct_fp16], ["CW"], reps)
            records[-1]["metric"] = "cw_given_correct"
            bins.extend(dict(language=language, gap_bin=label, **rec) for rec in records)
    return {"baseline": pd.DataFrame(baseline), "margin_strata": pd.DataFrame(bins),
            "sensitivity": pd.DataFrame(summary)}


def language_contrasts(frame, reps=REPS):
    """Contrast same questions, then restrict to overlapping FP16 margin strata."""
    metrics = ["top_gap", "entropy", *DRIFT_METRICS]
    cols = ["sample_id", "gap_bin", "correct_fp16", *metrics]
    english = frame.loc[frame.language.eq("en"), cols]
    rows = []
    for language, part in frame.loc[frame.language.ne("en")].groupby("language"):
        x = part[cols].merge(english, on="sample_id", suffixes=("", "_en"), validate="one_to_one")
        if len(x) != len(english) or len(x) != len(part):
            raise ValueError("Language contrasts require complete aligned blocks")
        same = x.gap_bin.eq(x.gap_bin_en)
        correct = x.correct_fp16 & x.correct_fp16_en
        delta = pd.DataFrame({c: x[c] - x[f"{c}_en"] for c in metrics})
        delta["sample_id"] = x.sample_id
        for label, mask in [("all", x.sample_id.notna()), ("same_bin", same)]:
            results = mean_records(delta[mask], metrics, reps, p_values=True)
            results += mean_records(delta[mask & correct], ["CW"], reps, p_values=True)
            results[-1]["metric"] = "cw_given_both_correct"
            rows.extend(dict(language=language, support=label, N_aligned=len(x), **r) for r in results)
    # Control four language contrasts per outcome and support definition.
    out = pd.DataFrame(rows)
    out["family"] = out.support + "_" + out.metric
    return holm(out)


def context_deltas(frame):
    """Pair each template/dose with the original and its adjacent dose."""
    frame = frame.assign(dose=frame.condition.map(DOSE))
    original = frame[frame.dose.eq(0)][PAIR_KEYS + ["input_tokens", "answer_fp16", *CONTEXT_METRICS]]
    extended = frame[frame.dose.gt(0)].copy()
    merged = extended.merge(original, on=PAIR_KEYS, suffixes=("", "_original"), validate="many_to_one")
    if len(merged) != len(extended) or merged.dose.isna().any() or len(original) * 9 != len(extended):
        raise ValueError("Incomplete context blocks")
    if not merged.answer_fp16.eq(merged.answer_fp16_original).all():
        raise ValueError("Context conditions changed the gold label")
    if merged.groupby(PAIR_KEYS + ["template_id"]).dose.nunique().ne(3).any():
        raise ValueError("An expected template dose is missing")
    out = merged[PAIR_KEYS + ["template_id", "dose"]].copy()
    out["actual_tokens"] = merged.input_tokens - merged.input_tokens_original
    if out.actual_tokens.le(0).any():
        raise ValueError("Context treatment must add actual tokens")
    if "actual_added_tokens_fp16" in merged and not out.actual_tokens.eq(merged.actual_added_tokens_fp16).all():
        raise ValueError("Recomputed context additions differ from archival metadata")
    for metric in CONTEXT_METRICS:
        out[metric] = merged[metric] - merged[f"{metric}_original"]
    return out


def context_summaries(deltas, reps=REPS):
    grouping = PAIR_KEYS + ["template_id"]
    ordered = deltas.sort_values(grouping + ["dose"]).copy()
    metrics = ["actual_tokens", *CONTEXT_METRICS]
    records = []
    for style in ["original", "adjacent"]:
        values = ordered.copy()
        if style == "adjacent":
            previous = ordered.groupby(grouping)[metrics].shift().fillna(0)
            values[metrics] -= previous
        for levels in [[], ["language"], ["template_id"], ["language", "template_id"]]:
            for keys, data in values.groupby(["dose", *levels], sort=True):
                dose, *names = keys
                label = {"language": "all", "template_id": "all", **dict(zip(levels, names))}
                rows = mean_records(data, metrics, reps)
                for row in rows:
                    records.append(dict(contrast=style, dose=dose, **label,
                                        actual_min=data.actual_tokens.min(),
                                        actual_max=data.actual_tokens.max(), **row))
    # Adding a zero original point leaves the per-block slope unchanged by baseline subtraction.
    slopes = []
    for key, part in ordered.groupby(grouping):
        x = np.r_[0, part.actual_tokens]
        xc = x - x.mean()
        y = np.vstack([np.zeros(len(CONTEXT_METRICS)), part[CONTEXT_METRICS]])
        slopes.append(dict(zip(grouping, key), **dict(zip(CONTEXT_METRICS, 100 * (xc @ y) / (xc @ xc)))))
    slope_data = pd.DataFrame(slopes)
    trend = []
    for levels in [[], ["language"], ["template_id"], ["language", "template_id"]]:
        groups = slope_data.groupby(levels) if levels else [((), slope_data)]
        for key, part in groups:
            names = key if isinstance(key, tuple) else (key,)
            label = {"language": "all", "template_id": "all", **dict(zip(levels, names))}
            trend.extend(dict(**label, **r) for r in mean_records(part, CONTEXT_METRICS, reps))
    return pd.DataFrame(records), pd.DataFrame(trend)


def slope_evidence(frame):
    regression, _ = fixed_effects(frame, outcomes=("jsd", "centered_drift"))
    result = regression.query("specification == 'D' and term == 'log_tokens'").copy()
    half90 = stats.t.ppf(.95, result.cluster_df) * result.se_cluster * np.log(2)
    return result.assign(
        estimate=result.effect_per_doubling,
        ci_low=result.doubling_ci_low,
        ci_high=result.doubling_ci_high,
        ci90_low=result.effect_per_doubling - half90,
        ci90_high=result.effect_per_doubling + half90,
    )


def contrast_evidence(values, reps=REPS):
    values = np.asarray(values, dtype=float)
    estimate, ci95, draws = bootstrap_mean(values, reps=reps, seed=SEED)
    ci90 = np.quantile(draws[:, 0], [.05, .95])
    p = (1 + (np.abs(draws[:, 0] - estimate[0]) >= abs(estimate[0])).sum()) / (reps + 1)
    return dict(estimate=estimate[0], ci_low=ci95[0, 0], ci_high=ci95[1, 0],
                ci90_low=ci90[0], ci90_high=ci90[1], N_ids=len(values), p_raw=p)

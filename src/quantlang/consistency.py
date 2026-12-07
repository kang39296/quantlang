"""Cross-lingual consistency and co-failure structure of paired FP16/quantized decisions.

Input: one row per (sample_id, language) with cluster, subject, answer, input_tokens,
pred_fp, pred_q and the four FP16 candidate scores z_a..z_d.
"""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.special import softmax, xlogy
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

LANGUAGES = ["en", "es", "ko", "vi", "zh"]
PAIRS = list(combinations(range(5), 2))
REPS, SEED = 2000, 42


def prepare(frame):
    f = frame.sort_values(["sample_id", "language"]).reset_index(drop=True)
    if not (len(f) == 5 * f.sample_id.nunique() and f.language.tolist() == LANGUAGES * (len(f) // 5)):
        raise ValueError("Every question needs exactly the five languages")
    if not f.groupby("sample_id")[["answer", "cluster"]].nunique().eq(1).all().all():
        raise ValueError("Gold answer or cluster differs across translations")
    z = f[["z_a", "z_b", "z_c", "z_d"]].to_numpy(float)
    ordered, prob = np.sort(z, axis=1), softmax(z, axis=1)
    f["top_gap"] = ordered[:, -1] - ordered[:, -2]
    f["entropy"] = -xlogy(prob, prob).sum(1)
    f["log_tokens"] = np.log(f.input_tokens)
    f["runner_up"] = np.array(list("ABCD"))[np.argsort(-z, axis=1, kind="stable")[:, 1]]
    f["eligible"] = f.pred_fp.eq(f.answer)
    f["fail"] = f.eligible & f.pred_q.ne(f.answer)
    return f


def wide(f, column):
    return f[column].to_numpy().reshape(-1, 5)


def cluster_weights(clusters, reps=REPS):
    """Question-level multiplicities from resampling clusters; row 0 is the observed data."""
    _, idx = np.unique(clusters, return_inverse=True)
    n = idx.max() + 1
    rng = np.random.default_rng(SEED)
    draws = [np.ones(n, int)] + [np.bincount(rng.integers(n, size=n), minlength=n) for _ in range(reps)]
    return np.vstack(draws)[:, idx]


def interval(draws):
    low, high = np.nanquantile(draws[1:], [.025, .975])
    return dict(estimate=draws[0], ci_low=low, ci_high=high)


def ratio(weights, num, den):
    with np.errstate(divide="ignore", invalid="ignore"):
        return (weights @ num.astype(float)) / (weights @ den.astype(float))


def consistency(f, weights):
    """E1: paired quantized-minus-FP16 agreement and correctness."""
    gold = wide(f, "answer")[:, 0]
    per = {}
    for key in ["pred_fp", "pred_q"]:
        p = wide(f, key)
        same = np.stack([p[:, a] == p[:, b] for a, b in PAIRS], 1)
        right = np.stack([(p[:, a] == gold) & (p[:, b] == gold) for a, b in PAIRS], 1)
        per[key] = dict(pairwise_agreement=same.mean(1), all_agreement=same.all(1),
                        all_correct=(p == gold[:, None]).all(1), accuracy=(p == gold[:, None]).mean(1),
                        agree_correct=right.mean(1), agree_wrong=(same & ~right).mean(1), same=same)
    ones = np.ones(len(gold))
    rows = []
    for name in ["accuracy", "pairwise_agreement", "all_agreement", "all_correct", "agree_correct", "agree_wrong"]:
        a, b = per["pred_fp"][name].astype(float), per["pred_q"][name].astype(float)
        rows.append(dict(metric=name, fp16=a.mean(), quantized=b.mean(), n_questions=len(gold),
                         **interval(ratio(weights, b - a, ones))))
    a, b = per["pred_fp"]["same"], per["pred_q"]["same"]
    for name, values in [("new_disagreement", (a & ~b).mean(1)), ("resolved_disagreement", (~a & b).mean(1))]:
        rows.append(dict(metric=name, n_questions=len(gold), **interval(ratio(weights, values, ones))))
    return pd.DataFrame(rows)


def cofailures(fail):
    k = fail.sum(1)
    return k * (k - 1) / 2


def permutation_null(f, strata, draws=10000):
    """Shuffle failures among eligible rows within strata; return null failure tensors (draw, question, language)."""
    rng = np.random.default_rng(SEED)
    fail = f.fail.to_numpy()
    out = np.zeros((draws, len(f)), bool)
    for idx in f[f.eligible].groupby(strata, observed=True).indices.values():
        rows = np.flatnonzero(f.eligible)[idx]
        out[:, rows] = rng.permuted(np.tile(fail[rows], (draws, 1)), axis=1)
    return out.reshape(draws, -1, 5)


def overlap(f, draws=10000):
    """E2: observed co-failure against permutation baselines."""
    quintile = f[f.eligible].groupby("language").top_gap.transform(
        lambda x: pd.qcut(x.rank(method="first"), 5, labels=False))
    g = f.assign(quintile=quintile.reindex(f.index).fillna(-1),
                 n_eligible=f.groupby("sample_id").eligible.transform("sum"))
    observed = wide(f, "fail")
    eligible = wide(f, "eligible")
    full = eligible.all(1)
    summary, pairs, counts = [], [], []
    for name, strata in [("language", ["language"]), ("language_x_margin_quintile", ["language", "quintile"]),
                         # Post hoc: match question easiness, which the two nulls above ignore.
                         ("posthoc_language_x_n_eligible", ["language", "n_eligible"]),
                         ("posthoc_language_x_n_eligible_x_margin", ["language", "n_eligible", "quintile"])]:
        null = permutation_null(g, strata, draws)
        k = null.sum(2)
        total = (k * (k - 1) / 2).sum(1)
        obs = cofailures(observed).sum()
        summary.append(dict(null=name, observed=obs, expected=total.mean(), ratio=obs / total.mean(),
                            null_low=np.quantile(total, .025), null_high=np.quantile(total, .975),
                            p_upper=(1 + (total >= obs).sum()) / (draws + 1)))
        for a, b in PAIRS:
            both = observed[:, a] & observed[:, b]
            either = (observed[:, a] | observed[:, b]) & eligible[:, a] & eligible[:, b]
            expected = (null[:, :, a] & null[:, :, b]).sum(1).mean()
            pairs.append(dict(null=name, a=LANGUAGES[a], b=LANGUAGES[b], observed=both.sum(), expected=expected,
                              ratio=both.sum() / expected if expected else np.nan,
                              jaccard=both.sum() / either.sum() if either.sum() else np.nan))
        obs_k = observed[full].sum(1)
        for n in range(6):
            counts.append(dict(null=name, failing_languages=n, questions_all_eligible=int(full.sum()),
                               observed=int((obs_k == n).sum()), expected=(k[:, full] == n).sum(1).mean()))
    return pd.DataFrame(summary), pd.DataFrame(pairs), pd.DataFrame(counts)


def failure_probabilities(f, cross_language, easiness=False, letters=False):
    """Out-of-fold P(failure | FP16 information) on eligible rows, folds disjoint by cluster."""
    numeric = ["top_gap", "entropy", "log_tokens"]
    f = f.copy()
    if cross_language:
        for column in ["top_gap", "entropy"]:
            f["other_" + column] = (f.groupby("sample_id")[column].transform("sum") - f[column]) / 4
        numeric += ["other_top_gap", "other_entropy"]
    if easiness:
        f["other_eligible"] = f.groupby("sample_id").eligible.transform("sum") - f.eligible
        numeric += ["other_eligible"]
    cats = ["language", "subject"] + (["answer", "runner_up"] if letters else [])
    data = f[f.eligible]
    p = pd.Series(0.0, index=f.index)
    for train, test in GroupKFold(5).split(data, groups=data.cluster):
        model = make_pipeline(
            ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore"), cats),
                               ("n", StandardScaler(), numeric)]),
            LogisticRegression(C=1, max_iter=2000))
        model.fit(data.iloc[train][cats + numeric], data.iloc[train].fail)
        p.loc[data.index[test]] = model.predict_proba(data.iloc[test][cats + numeric])[:, 1]
    return p.to_numpy().reshape(-1, 5)


def adjusted_overlap(f, weights):
    """E3: observed co-failure over its expectation under conditional independence."""
    observed = cofailures(wide(f, "fail"))
    rows = []
    for name, cross, easy, letters in [("C1_own_confidence", False, False, False),
                                       ("C2_plus_other_language_confidence", True, False, False),
                                       ("posthoc_C3_plus_other_language_correctness", True, True, False),
                                       ("posthoc_C4_C2_plus_answer_letters", True, False, True)]:
        p = failure_probabilities(f, cross, easy, letters)
        expected = (p.sum(1) ** 2 - (p ** 2).sum(1)) / 2
        rows.append(dict(null=name, observed=observed.sum(), expected=expected.sum(),
                         calibration_total=p.sum() / f.fail.sum(), **interval(ratio(weights, observed, expected))))
    return pd.DataFrame(rows)


def same_wrong_answer(f):
    """Among co-failing pairs: identical wrong option, against different-question pairs with the same gold."""
    fail, pred, gold = wide(f, "fail"), wide(f, "pred_q"), wide(f, "answer")[:, 0]
    runner = wide(f, "runner_up")
    hits, runner_hits, total, chance = 0, 0, 0, 0.0
    for a, b in PAIRS:
        both = fail[:, a] & fail[:, b]
        hits += (pred[both, a] == pred[both, b]).sum()
        runner_hits += (runner[both, a] == runner[both, b]).sum()
        total += both.sum()
        for g in "ABCD":
            m = gold == g
            n = (both & m).sum()
            if n:
                pa = pd.Series(pred[m & fail[:, a], a]).value_counts(normalize=True)
                pb = pd.Series(pred[m & fail[:, b], b]).value_counts(normalize=True)
                chance += n * pa.mul(pb, fill_value=0).sum()
    return pd.DataFrame([dict(cofailing_pairs=int(total), same_wrong=hits / total if total else np.nan,
                              same_wrong_chance=chance / total if total else np.nan,
                              same_fp16_runner_up=runner_hits / total if total else np.nan)])


def language_effects(f):
    """E3: within-question language odds of failure given own FP16 confidence."""
    from statsmodels.discrete.conditional_models import ConditionalLogit
    from statsmodels.stats.multitest import multipletests

    data = f[f.eligible]
    data = data[data.groupby("sample_id").fail.transform("nunique").eq(2)]
    x = pd.DataFrame({code: data.language.eq(code).astype(float) for code in LANGUAGES[1:]})
    for column in ["top_gap", "entropy", "log_tokens"]:
        x[column] = (data[column] - data[column].mean()) / data[column].std()
    fit = ConditionalLogit(data.fail.astype(int), x, groups=data.sample_id).fit(disp=0)
    out = pd.DataFrame(dict(term=x.columns, log_odds=fit.params.to_numpy(), se=fit.bse.to_numpy(),
                            p=fit.pvalues.to_numpy()))
    out["odds_ratio"] = np.exp(out.log_odds)
    out["or_low"] = np.exp(out.log_odds - 1.96 * out.se)
    out["or_high"] = np.exp(out.log_odds + 1.96 * out.se)
    langs = out.term.isin(LANGUAGES)
    out.loc[langs, "p_holm"] = multipletests(out.p[langs], method="holm")[1]
    return out.assign(informative_questions=data.sample_id.nunique())


def support(f):
    g = f[f.eligible].groupby("language")
    return pd.DataFrame(dict(eligible=g.size(), failures=g.fail.sum(), gap_q05=g.top_gap.quantile(.05),
                             gap_median=g.top_gap.median(), gap_q95=g.top_gap.quantile(.95),
                             tokens_median=g.input_tokens.median())).reset_index()


def analyse(frame, out):
    out.mkdir(parents=True, exist_ok=True)
    f = prepare(frame)
    weights = cluster_weights(wide(f, "cluster")[:, 0])
    consistency(f, weights).to_csv(out / "consistency.csv", index=False)
    summary, pairs, counts = overlap(f)
    summary.to_csv(out / "overlap_permutation.csv", index=False)
    pairs.to_csv(out / "overlap_pairs.csv", index=False)
    counts.to_csv(out / "failing_languages.csv", index=False)
    adjusted_overlap(f, weights).to_csv(out / "overlap_adjusted.csv", index=False)
    same_wrong_answer(f).to_csv(out / "same_wrong.csv", index=False)
    language_effects(f).to_csv(out / "language_effects.csv", index=False)
    support(f).to_csv(out / "support.csv", index=False)

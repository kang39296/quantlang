"""Question-grouped forecasts using FP16 information available before quantization."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .sprint import REPS, SEED

CATEGORIES = ["language", "subject"]
FEATURES = {
    "M0": [],
    "M1": ["log_tokens"],
    "M2": ["top_gap", "entropy"],
    "M3": ["top_gap", "entropy", "log_tokens"],
}
METRICS = ["AUROC", "AUPRC", "Brier", "log_loss"]
CONTRASTS = [("M2", "M1"), ("M3", "M2"), ("M2", "M0")]


def question_folds(frames):
    ids = np.unique(np.concatenate([f.sample_id.unique() for f in frames]))
    assignments = pd.Series(-1, index=ids, name="fold")
    for fold, (_, test) in enumerate(GroupKFold(n_splits=5).split(ids, groups=ids)):
        assignments.iloc[test] = fold
    return assignments


def forecast(source, target, assignments):
    """Exclude all target-fold question IDs from source training, across checkpoints."""
    source = source.loc[source.correct_fp16].copy()
    target = target.loc[target.correct_fp16].copy()
    source["fold"] = source.sample_id.map(assignments)
    target["fold"] = target.sample_id.map(assignments)
    if source.fold.isna().any() or target.fold.isna().any():
        raise ValueError("Every question must have a frozen fold assignment")
    scored = []
    for fold, test in target.groupby("fold"):
        train = source[source.fold.ne(fold)]
        if set(train.sample_id) & set(test.sample_id):
            raise ValueError("Source training and target evaluation share a question")
        out = test[["sample_id", "language", "fold", "CW"]].copy()
        out["source_train_ids"] = train.sample_id.nunique()
        out["source_train_rows"] = len(train)
        out["source_train_events"] = int(train.CW.sum())
        for name, numeric in FEATURES.items():
            preprocess = ColumnTransformer([
                ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORIES),
                ("numeric", StandardScaler(), numeric),
            ])
            model = make_pipeline(preprocess, LogisticRegression(C=1, max_iter=1000, solver="lbfgs"))
            cols = CATEGORIES + numeric
            model.fit(train[cols], train.CW)
            out[name] = model.predict_proba(test[cols])[:, 1]
        scored.append(out)
    return pd.concat(scored, ignore_index=True).sort_values(["sample_id", "language"])


def score_draws(y, p, clusters, weights):
    """Weighted ROC/PR areas and losses for bootstrap question multiplicities.

    Collapse equal probabilities into one threshold, including duplicate predictions
    from the language-and-subject-only model.
    """
    order = np.argsort(-p, kind="stable")
    y, p, clusters = y[order], p[order], clusters[order]
    edges = np.r_[0, np.flatnonzero(p[1:] != p[:-1]) + 1]
    brier = np.bincount(clusters, weights=(y - p) ** 2, minlength=weights.shape[1])
    p = np.clip(p, np.finfo(float).eps, 1 - np.finfo(float).eps)
    losses = -(y * np.log(p) + (1 - y) * np.log1p(-p))
    loss = np.bincount(clusters, weights=losses, minlength=weights.shape[1])
    counts = np.bincount(clusters, minlength=weights.shape[1])
    result = []
    for first in range(0, len(weights), 64):
        w = weights[first:first + 64]
        row_w = w[:, clusters]
        positive = np.add.reduceat(row_w * y, edges, axis=1)
        negative = np.add.reduceat(row_w * (1 - y), edges, axis=1)
        cum_pos = positive.cumsum(axis=1)
        cum_neg = negative.cumsum(axis=1)
        positives, negatives = cum_pos[:, -1], cum_neg[:, -1]
        denom = cum_pos + cum_neg
        precision = np.divide(cum_pos, denom, out=np.zeros_like(denom, dtype=float), where=denom > 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            auc = (negative * (cum_pos - .5 * positive)).sum(axis=1) / (positives * negatives)
            ap = (positive * precision).sum(axis=1) / positives
        n = (w * counts).sum(axis=1)
        result.append(np.column_stack((auc, ap, (w * brier).sum(axis=1) / n,
                                       (w * loss).sum(axis=1) / n)))
    return np.vstack(result)


def forecast_metrics(scored, reps=REPS):
    _, ids = np.unique(scored.sample_id, return_inverse=True)
    n_ids = ids.max() + 1
    rng = np.random.default_rng(SEED)
    weights = np.ones((reps + 1, n_ids), dtype=np.int32)
    for i in range(1, len(weights)):
        weights[i] = np.bincount(rng.integers(n_ids, size=n_ids), minlength=n_ids)
    results = {name: score_draws(scored.CW.to_numpy(), scored[name].to_numpy(), ids, weights)
               for name in FEATURES}
    meta = dict(N_ids=n_ids, N_rows=len(scored), events=int(scored.CW.sum()), prevalence=scored.CW.mean())
    rows = []
    for name, draws in results.items():
        rows.extend(metric_rows(draws, **meta, model=name))
    contrasts = []
    for new, old in CONTRASTS:
        contrasts.extend(metric_rows(results[new] - results[old], **meta, contrast=f"{new}−{old}"))
    return pd.DataFrame(rows), pd.DataFrame(contrasts)


def metric_rows(draws, **meta):
    intervals = np.nanquantile(draws[1:], [.025, .975], axis=0)
    return [dict(**meta, metric=metric, estimate=draws[0, i],
                 ci_low=intervals[0, i], ci_high=intervals[1, i]) for i, metric in enumerate(METRICS)]
